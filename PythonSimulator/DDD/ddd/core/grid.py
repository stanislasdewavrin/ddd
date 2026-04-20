"""Grilles : support discret de la trame.

Ce module définit l'interface abstraite :class:`Grid` et deux
implémentations concrètes :

* :class:`CubicGrid` — grille cubique régulière, coordinence z = 2·d
  (z = 4 en 2D, z = 6 en 3D). Implémentation vectorisée par
  ``numpy.roll`` — la plus rapide et la plus simple.

* :class:`TetrahedralGrid` — graphe à coordinence z = 4 inspiré du
  réseau diamant (§12.3 du document théorique). Deux sous-réseaux
  A et B entrelacés ; chaque nœud A connecté à 4 nœuds B et
  réciproquement. Implémentation par liste d'arêtes.

Toute nouvelle topologie se branche en héritant de :class:`Grid`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple

import numpy as np


# ----------------------------------------------------------------------
# Interface abstraite
# ----------------------------------------------------------------------


class Grid(ABC):
    """Support spatial discret de la trame.

    Une grille fournit :

    * un ensemble de N nœuds, chacun portant une réserve locale R_i ;
    * une relation de voisinage locale ;
    * un opérateur vectorisé ``compute_net_flux`` qui calcule, pour
      chaque nœud i, la somme des flux entrants moins les flux sortants
      selon la règle §10.3 du document :

          F_{i→j} = min(F_max, α · max(0, δ_i − δ_j))
          net_flux_i = Σ_j (F_{j→i} − F_{i→j})

      Ce calcul étant vectorisé, la topologie détaillée reste cachée
      aux couches supérieures.
    """

    # Attributs requis dans les sous-classes.
    name: str = "abstract"
    dimension: int = 3         # 2 ou 3
    coordination: int = 0      # z, nombre de voisins par nœud

    # ------------------------------------------------------------------
    # Méthodes à implémenter
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def n_nodes(self) -> int:
        """Nombre total de nœuds de la grille."""

    @property
    @abstractmethod
    def native_shape(self) -> Tuple[int, ...]:
        """Forme 'native' d'un champ sur cette grille.

        Pour une grille cubique 3D de taille N, c'est ``(N, N, N)``.
        Pour un graphe général, c'est ``(n_nodes,)``.
        """

    @abstractmethod
    def allocate_field(self, value: float = 0.0) -> np.ndarray:
        """Alloue un champ plein de ``value`` ayant la forme native."""

    @abstractmethod
    def compute_net_flux(
        self,
        delta: np.ndarray,
        alpha: float,
        F_max: float,
    ) -> np.ndarray:
        """Flux net (règle §10.3) vectorisé sur toute la grille.

        Returns
        -------
        ndarray, même forme que ``delta``.
            Pour chaque nœud i : Σ_j (F_{j→i} − F_{i→j}).
            Cette quantité est exactement zero-sum à la précision
            machine (cf. §5.1 du document).
        """

    @abstractmethod
    def positions(self) -> np.ndarray:
        """Positions 3D des nœuds, forme ``(n_nodes, 3)``.

        Sert à la visualisation et au calcul de distances radiales.
        """

    def compute_mono_flux(
        self,
        delta: np.ndarray,
        alpha: float,
        F_max: float,
    ) -> np.ndarray:
        """Flux net en **règle mono-transfert** (§17).

        À chaque tick, chaque nœud i choisit UN unique voisin cible j* :
        celui pour lequel ``δ_j − δ_i`` est maximal (c'est-à-dire le
        voisin le plus déficient par rapport à lui). Il y verse alors
        la quantité ``min(F_max, α · (δ_j* − δ_i))`` si ce gap est
        positif, rien sinon.

        Cette règle est intrinsèquement **asymétrique et directionnelle**
        (une seule direction active par nœud et par tick), ce qui permet
        l'émergence d'une asymétrie locale A_i et, par effet collectif,
        du magnétisme §17.

        Conservation : chaque transfert t retiré à i est ajouté à un
        j* existant → somme globale strictement nulle.

        Implémentation par défaut : parcours d'adjacence CSR, O(N·z̄).
        Les sous-classes à topologie régulière peuvent redéfinir pour
        une version plus rapide (vectorisée).
        """
        adj_ptr, adj_idx = self._adjacency_csr()
        n = self.n_nodes
        net = np.zeros(n, dtype=np.float64)
        delta_flat = delta.ravel()
        for i in range(n):
            start, end = adj_ptr[i], adj_ptr[i + 1]
            if end == start:
                continue
            neighbors = adj_idx[start:end]
            gaps = delta_flat[neighbors] - delta_flat[i]
            k = int(np.argmax(gaps))
            best = float(gaps[k])
            if best <= 0.0:
                continue
            t = min(F_max, alpha * best)
            j_star = int(neighbors[k])
            net[i] -= t
            net[j_star] += t
        return net.reshape(delta.shape)

    def _adjacency_csr(self) -> Tuple[np.ndarray, np.ndarray]:
        """Table d'adjacence au format CSR (ptr, idx).

        Construite à la demande depuis :meth:`edges`. Mise en cache.
        """
        if getattr(self, "_cached_csr", None) is None:
            i_e, j_e = self.edges()
            # Rendre symétrique
            i_sym = np.concatenate([i_e, j_e])
            j_sym = np.concatenate([j_e, i_e])
            # Trier par source pour CSR
            order = np.argsort(i_sym, kind="stable")
            i_sorted = i_sym[order]
            j_sorted = j_sym[order]
            n = self.n_nodes
            ptr = np.zeros(n + 1, dtype=np.int64)
            np.add.at(ptr, i_sorted + 1, 1)
            np.cumsum(ptr, out=ptr)
            self._cached_csr = (ptr, j_sorted.astype(np.int64))
        return self._cached_csr

    # ------------------------------------------------------------------
    # Utilitaires communs
    # ------------------------------------------------------------------

    def center_indices(self) -> Tuple[int, ...]:
        """Indice(s) 'centre' pour placer une source ponctuelle.

        Par défaut, le centre du tableau natif.
        """
        return tuple(s // 2 for s in self.native_shape)

    def edges(self) -> Tuple[np.ndarray, np.ndarray]:
        """Liste d'arêtes uniques (i, j) avec i < j, pour la visualisation
        du graphe sous-jacent.

        Par défaut, les sous-classes exposant ``_i_edges/_j_edges`` les
        renvoient dédupliquées ; sinon les sous-classes redéfinissent
        cette méthode.
        """
        if hasattr(self, "_i_edges") and hasattr(self, "_j_edges"):
            # Dédupliquer (i, j) et (j, i)
            pairs = np.stack([self._i_edges, self._j_edges], axis=1)
            pairs = np.sort(pairs, axis=1)
            pairs = np.unique(pairs, axis=0)
            return pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64)
        raise NotImplementedError(
            f"{type(self).__name__} must implement .edges() for graph view."
        )

    def radial_distance(self, origin: np.ndarray | None = None) -> np.ndarray:
        """Distance euclidienne de chaque nœud à ``origin``.

        Si ``origin`` est ``None``, utilise le centre géométrique.
        Retour : ndarray de forme ``native_shape``.
        """
        pos = self.positions()              # (n_nodes, 3)
        if origin is None:
            origin = pos.mean(axis=0)
        dist_flat = np.linalg.norm(pos - origin, axis=1)
        return dist_flat.reshape(self.native_shape)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(dim={self.dimension}, "
            f"shape={self.native_shape}, z={self.coordination})"
        )


# ----------------------------------------------------------------------
# Grille cubique (2D ou 3D)
# ----------------------------------------------------------------------


class CubicGrid(Grid):
    """Grille cubique régulière, 2D ou 3D, avec bords périodiques.

    En 3D : chaque nœud a 6 voisins (±x, ±y, ±z) → z = 6.
    En 2D : chaque nœud a 4 voisins (±x, ±y) → z = 4.

    La périodicité est un choix par défaut qui conserve exactement le
    budget total (pas de perte aux bords). Pour des bords réfléchissants
    ou absorbants, il suffit de remplacer les ``np.roll`` par des
    opérations avec masque.
    """

    name = "cubic"

    def __init__(self, size: int, dimension: int = 3) -> None:
        if dimension not in (2, 3):
            raise ValueError("Cubic grid supports dimension 2 or 3.")
        if size < 3:
            raise ValueError("Grid size must be at least 3.")
        self.size = int(size)
        self.dimension = int(dimension)
        self.coordination = 2 * self.dimension

    # -------------- propriétés --------------

    @property
    def n_nodes(self) -> int:
        return self.size ** self.dimension

    @property
    def native_shape(self) -> Tuple[int, ...]:
        return (self.size,) * self.dimension

    # -------------- allocation --------------

    def allocate_field(self, value: float = 0.0) -> np.ndarray:
        return np.full(self.native_shape, value, dtype=np.float64)

    # -------------- flux vectorisé --------------

    def compute_net_flux(
        self,
        delta: np.ndarray,
        alpha: float,
        F_max: float,
    ) -> np.ndarray:
        """Flux net de redistribution par ``numpy.roll`` le long de chaque axe.

        Physique : le flux **relaxe** les écarts de déficit. Un nœud
        plus déficient que son voisin reçoit de la réserve du voisin,
        ce qui *étale* le déficit (§10.3, "Le modèle tend donc à
        étaler le déficit").

        Pour chaque paire de voisins (i, j) :
            quantité transférée = min(F_max, α · max(0, δ_i − δ_j))
            R_i gagne cette quantité, R_j la perd.

        Convention de signe : nous alignons strictement le sens physique
        (diffusion de la réserve) et maintenons la conservation exacte.
        Le résultat net est zero-sum par construction.
        """
        net = np.zeros_like(delta)
        for axis in range(self.dimension):
            for shift in (+1, -1):
                neighbor_delta = np.roll(delta, shift=shift, axis=axis)
                # Écart de déficit : si δ_i > δ_voisin, i est plus
                # déficient et va donc *recevoir* du voisin.
                gap = delta - neighbor_delta
                transfer = np.minimum(F_max, alpha * np.maximum(gap, 0.0))
                # i gagne 'transfer' ; le voisin dans la direction
                # 'shift' perd la même quantité.
                net += transfer
                net -= np.roll(transfer, shift=-shift, axis=axis)
        return net

    # -------------- flux mono-transfert (vectorisé) --------------

    def compute_mono_flux(
        self,
        delta: np.ndarray,
        alpha: float,
        F_max: float,
    ) -> np.ndarray:
        """Règle mono-transfert §17 — version vectorisée par ``numpy.roll``.

        Pour chaque nœud i :

        * on calcule les ``2·d`` gaps ``δ_voisin − δ_i`` ;
        * la direction choisie ``d*`` est celle du plus grand gap ;
        * si ce gap est positif, on transfère ``min(F_max, α·gap)``
          **du nœud i** vers son voisin dans la direction ``d*``,
          et rien sinon.

        Conservation exacte : chaque nœud perd ``t_i`` et un unique
        voisin reçoit exactement ``t_i`` → Σ net = 0.

        Complexité : O(N · z) arithmétique, entièrement vectorisé.
        """
        # Liste des 2·d directions : (axis, shift) tel que
        #   neighbor = np.roll(delta, shift=shift, axis=axis)
        # donne, pour chaque nœud, la valeur du voisin dans cette direction.
        directions = []
        for axis in range(self.dimension):
            directions.append((axis, -1))  # voisin en +axis
            directions.append((axis, +1))  # voisin en -axis

        # Stack des gaps (forme : (2·d, N, ..., N))
        gaps = np.stack(
            [
                np.roll(delta, shift=shift, axis=axis) - delta
                for axis, shift in directions
            ],
            axis=0,
        )

        # Direction du voisin le plus déficient pour chaque nœud.
        d_star = np.argmax(gaps, axis=0)                    # shape native
        best_gap = np.take_along_axis(
            gaps, d_star[np.newaxis, ...], axis=0
        )[0]                                                 # shape native

        # Quantité transférée (0 si aucun voisin n'est plus déficient).
        transfer = np.where(
            best_gap > 0.0,
            np.minimum(F_max, alpha * best_gap),
            0.0,
        )

        # Chaque nœud i perd `transfer[i]` via la direction d*(i).
        net = -transfer.astype(delta.dtype, copy=True)

        # Le voisin d* reçoit `transfer[i]` : pour le savoir, on masque
        # les transferts par direction et on fait un roll inverse (le
        # sens "shift" servait à lire le voisin ; ici il faut écrire
        # vers lui, d'où -shift).
        for d, (axis, shift) in enumerate(directions):
            mask = (d_star == d) & (transfer > 0.0)
            if not mask.any():
                continue
            amount = np.where(mask, transfer, 0.0)
            net += np.roll(amount, shift=-shift, axis=axis)

        return net

    # -------------- positions 3D --------------

    def positions(self) -> np.ndarray:
        """Positions cartésiennes (ndarray ``(n_nodes, 3)``).

        Pour la 2D, la 3e coordonnée vaut 0.
        """
        if self.dimension == 2:
            i, j = np.meshgrid(
                np.arange(self.size),
                np.arange(self.size),
                indexing="ij",
            )
            pos = np.stack(
                [i.ravel(), j.ravel(), np.zeros(self.n_nodes)], axis=1
            )
        else:
            i, j, k = np.meshgrid(
                np.arange(self.size),
                np.arange(self.size),
                np.arange(self.size),
                indexing="ij",
            )
            pos = np.stack([i.ravel(), j.ravel(), k.ravel()], axis=1)
        return pos.astype(np.float64)

    # -------------- arêtes pour visualisation graphe --------------

    def edges(self) -> Tuple[np.ndarray, np.ndarray]:
        """Liste d'arêtes uniques (i, j) avec i < j (sans wrap-around).

        Pour la visualisation, on ignore les arêtes périodiques qui
        donneraient des lignes traversant la boîte : elles apportent
        peu d'info visuelle à l'échelle micro.
        """
        N = self.size
        if self.dimension == 2:
            iy, ix = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
            flat = lambda y, x: y * N + x
            src, dst = [], []
            # voisins +x (x < N-1)
            mask = ix < N - 1
            src.append(flat(iy[mask], ix[mask]))
            dst.append(flat(iy[mask], ix[mask] + 1))
            # voisins +y (y < N-1)
            mask = iy < N - 1
            src.append(flat(iy[mask], ix[mask]))
            dst.append(flat(iy[mask] + 1, ix[mask]))
        else:
            ix, iy, iz = np.meshgrid(
                np.arange(N), np.arange(N), np.arange(N), indexing="ij"
            )
            flat = lambda x, y, z: (x * N + y) * N + z
            src, dst = [], []
            mask = ix < N - 1
            src.append(flat(ix[mask], iy[mask], iz[mask]))
            dst.append(flat(ix[mask] + 1, iy[mask], iz[mask]))
            mask = iy < N - 1
            src.append(flat(ix[mask], iy[mask], iz[mask]))
            dst.append(flat(ix[mask], iy[mask] + 1, iz[mask]))
            mask = iz < N - 1
            src.append(flat(ix[mask], iy[mask], iz[mask]))
            dst.append(flat(ix[mask], iy[mask], iz[mask] + 1))
        i_edges = np.concatenate(src).astype(np.int64)
        j_edges = np.concatenate(dst).astype(np.int64)
        return i_edges, j_edges


# ----------------------------------------------------------------------
# Grille tétraédrique (z = 4, inspirée du réseau diamant)
# ----------------------------------------------------------------------


class TetrahedralGrid(Grid):
    """Graphe à coordinence z = 4 inspiré du réseau diamant (§12.3).

    Construction :
        * deux sous-réseaux A et B de taille N×N×N ;
        * chaque nœud A[i,j,k] est connecté aux 4 nœuds B suivants
          (indices modulo N — conditions de bord périodiques) :

              B[i, j, k]
              B[i-1, j, k]
              B[i, j-1, k]
              B[i, j, k-1]

        * par symétrie, chaque B est connecté à 4 A → z = 4 exactement.

    Ce graphe préserve la propriété essentielle utilisée par la théorie
    (coordinence z = 4 homogène) tout en restant simple à coder et à
    visualiser. Pour une construction exacte en réseau diamant physique,
    il suffit d'ajuster les positions 3D dans :meth:`positions`.

    Les champs sont stockés comme vecteurs 1D de longueur ``2·N³`` ;
    les N³ premiers indices correspondent à A, les suivants à B.
    """

    name = "tetrahedral"
    coordination = 4
    dimension = 3

    def __init__(self, size: int) -> None:
        if size < 2:
            raise ValueError("Tetrahedral grid size must be at least 2.")
        self.size = int(size)
        # Pré-calcul de la liste d'arêtes (i, j) sous forme de deux
        # tableaux d'indices plats. Ce pré-calcul ne dépend pas du tick
        # et accélère ``compute_net_flux``.
        self._i_edges, self._j_edges = self._build_edge_arrays()

    # -------------- propriétés --------------

    @property
    def n_nodes(self) -> int:
        return 2 * self.size ** 3

    @property
    def native_shape(self) -> Tuple[int, ...]:
        return (self.n_nodes,)

    # -------------- construction de la topologie --------------

    def _a_index(self, i: int, j: int, k: int) -> int:
        N = self.size
        return ((i % N) * N + (j % N)) * N + (k % N)

    def _b_index(self, i: int, j: int, k: int) -> int:
        N = self.size
        return N ** 3 + self._a_index(i, j, k)

    def _build_edge_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        N = self.size
        # Pour chaque nœud A[i,j,k] on crée 4 arêtes vers les 4 B
        # voisins. On génère tout par produits cartésiens numpy.
        i, j, k = np.meshgrid(
            np.arange(N), np.arange(N), np.arange(N), indexing="ij"
        )
        a_idx = ((i * N) + j) * N + k          # indice A plat
        offset_b = N ** 3
        # 4 voisins B de chaque A
        offsets = [(0, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 0, -1)]
        i_list, j_list = [], []
        for dx, dy, dz in offsets:
            b_idx = (
                (((i + dx) % N) * N + ((j + dy) % N)) * N + ((k + dz) % N)
            ) + offset_b
            i_list.append(a_idx.ravel())
            j_list.append(b_idx.ravel())
        i_edges = np.concatenate(i_list)
        j_edges = np.concatenate(j_list)
        return i_edges.astype(np.int64), j_edges.astype(np.int64)

    # -------------- allocation --------------

    def allocate_field(self, value: float = 0.0) -> np.ndarray:
        return np.full(self.n_nodes, value, dtype=np.float64)

    # -------------- flux vectorisé --------------

    def compute_net_flux(
        self,
        delta: np.ndarray,
        alpha: float,
        F_max: float,
    ) -> np.ndarray:
        """Flux net par parcours d'arêtes, vectorisé avec ``np.add.at``.

        Même convention que :class:`CubicGrid` : le nœud le plus
        déficient d'une arête *reçoit* de la réserve du moins
        déficient (diffusion qui étale le déficit, §10.3).

        Pour chaque arête (i, j), on calcule :
            gap = δ_i − δ_j                (peut être négatif)
            transfer_to_i = min(F_max, α·gap)  si gap ≥ 0 (i est plus
                           déficient, reçoit du voisin j)
            transfer_to_i = -min(F_max, α·|gap|)  si gap < 0
                           (j est plus déficient, reçoit de i)

        Le résultat est zero-sum par construction : ce qui est ajouté
        à i est exactement retiré à j.
        """
        i = self._i_edges
        j = self._j_edges
        gap = delta[i] - delta[j]

        transfer_to_i = np.where(
            gap >= 0.0,
            np.minimum(F_max, alpha * gap),            # i reçoit
            -np.minimum(F_max, alpha * (-gap)),         # i donne
        )

        net = np.zeros_like(delta)
        # i gagne transfer_to_i, j perd la même quantité.
        np.add.at(net, i, +transfer_to_i)
        np.add.at(net, j, -transfer_to_i)
        return net

    # -------------- positions 3D --------------

    def positions(self) -> np.ndarray:
        """Positions 3D — sous-réseaux FCC interpénétrés (structure diamant).

        Pour obtenir des tétraèdres **réguliers** (les 6 angles inter-
        liaisons tous égaux à arccos(-1/3) ≈ 109.47°), il faut que A
        soit un réseau **FCC** (cubique à faces centrées), pas cubique
        simple. C'est la structure exacte du diamant / Si cristallin.

        Construction
        ------------
        Le sous-réseau A est engendré par les trois vecteurs primitifs
        FCC (de longueur √2, 60° deux-à-deux) ::

            a = (1, 1, 0)    b = (1, 0, 1)    c = (0, 1, 1)

        A[i, j, k] = i·a + j·b + k·c. Le sous-réseau B est décalé
        uniformément de ``D = (a + b + c) / 4 = (½, ½, ½)``.

        Vérification — les 4 liaisons depuis A[i,j,k] ::

            bond₀ = D         − 0       = ( ½,  ½,  ½)
            bond₁ = D         − a       = (-½, -½,  ½)
            bond₂ = D         − b       = (-½,  ½, -½)
            bond₃ = D         − c       = ( ½, -½, -½)

        Toutes de norme √(3)/2. Leurs **6 produits scalaires** valent
        tous −¼, donc les 6 angles valent tous arccos(-1/3) — c'est
        bien le tétraèdre régulier.

        Préservation de la topologie
        ----------------------------
        L'adjacence (qui-est-connecté-à-qui) ne change pas : seule
        l'incorporation géométrique est modifiée. :meth:`edges` et
        :meth:`compute_net_flux` continuent de fonctionner sans
        modification, le flux réparti reste conservatif.
        """
        N = self.size
        # Vecteurs primitifs FCC (longueur √2, angles mutuels de 60°).
        a = np.array([1.0, 1.0, 0.0])
        b = np.array([1.0, 0.0, 1.0])
        c = np.array([0.0, 1.0, 1.0])
        # Décalage B = A + (a+b+c)/4 = (0.5, 0.5, 0.5) — voir docstring.
        d_offset = (a + b + c) / 4.0

        i, j, k = np.meshgrid(
            np.arange(N), np.arange(N), np.arange(N), indexing="ij"
        )
        # P_A(i,j,k) = i·a + j·b + k·c — combinaison des vecteurs FCC.
        # (i_flat, j_flat, k_flat) : shape (N³,). On construit la
        # matrice (N³, 3) sans boucle Python.
        ii = i.ravel().astype(np.float64)
        jj = j.ravel().astype(np.float64)
        kk = k.ravel().astype(np.float64)
        pos_a = (
            ii[:, None] * a[None, :]
            + jj[:, None] * b[None, :]
            + kk[:, None] * c[None, :]
        )
        pos_b = pos_a + d_offset[None, :]
        return np.concatenate([pos_a, pos_b], axis=0)

    def center_indices(self) -> Tuple[int, ...]:
        """Indice plat du nœud A le plus central."""
        N = self.size
        c = N // 2
        return (((c * N) + c) * N + c,)


# ----------------------------------------------------------------------
# Grille aléatoire (points dispersés + triangulation de Delaunay)
# ----------------------------------------------------------------------


class RandomGrid(Grid):
    """Nuage de points aléatoires en 3D, chacun relié à ses voisins
    immédiats par triangulation de Delaunay.

    Utile pour tester la robustesse de la théorie à une topologie
    "naturelle" (cristal irrégulier, verre amorphe). La coordinence
    locale varie entre nœuds mais la moyenne reste proche de z ≈ 14
    (caractéristique d'un pavage tétraédrique 3D).

    Parameters
    ----------
    size : int
        Paramètre linéaire : le nuage contient ``size**3`` points
        répartis uniformément dans un cube de côté ``size``.
    seed : int, default 0
        Graine pour la reproductibilité du tirage aléatoire.
    """

    name = "random"
    dimension = 3

    def __init__(self, size: int, seed: int = 0) -> None:
        if size < 3:
            raise ValueError("Random grid size must be at least 3.")
        self.size = int(size)
        self.seed = int(seed)
        self._n = self.size ** 3
        rng = np.random.default_rng(self.seed)
        self._positions = rng.uniform(
            0.0, float(self.size), size=(self._n, 3)
        ).astype(np.float64)

        # Triangulation de Delaunay 3D → arêtes naturelles
        try:
            from scipy.spatial import Delaunay
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "RandomGrid nécessite scipy (scipy.spatial.Delaunay)."
            ) from exc
        tri = Delaunay(self._positions)
        # Chaque simplex est un tétraèdre (4 indices) → 6 arêtes
        simplices = tri.simplices  # (n_tet, 4)
        pairs = np.concatenate(
            [
                simplices[:, [0, 1]], simplices[:, [0, 2]], simplices[:, [0, 3]],
                simplices[:, [1, 2]], simplices[:, [1, 3]], simplices[:, [2, 3]],
            ],
            axis=0,
        )
        pairs = np.sort(pairs, axis=1)
        pairs = np.unique(pairs, axis=0)
        # On construit les arêtes dans les deux sens pour que
        # compute_net_flux parcoure chaque paire une seule fois —
        # même stratégie que TetrahedralGrid.
        self._i_edges = pairs[:, 0].astype(np.int64)
        self._j_edges = pairs[:, 1].astype(np.int64)
        # Coordinence moyenne
        deg = np.bincount(
            np.concatenate([self._i_edges, self._j_edges]),
            minlength=self._n,
        )
        self.coordination = int(round(float(deg.mean())))

    # -------------- propriétés --------------

    @property
    def n_nodes(self) -> int:
        return self._n

    @property
    def native_shape(self) -> Tuple[int, ...]:
        return (self._n,)

    # -------------- allocation --------------

    def allocate_field(self, value: float = 0.0) -> np.ndarray:
        return np.full(self._n, value, dtype=np.float64)

    # -------------- flux --------------

    def compute_net_flux(
        self,
        delta: np.ndarray,
        alpha: float,
        F_max: float,
    ) -> np.ndarray:
        """Identique en principe à TetrahedralGrid : parcours d'arêtes."""
        i = self._i_edges
        j = self._j_edges
        gap = delta[i] - delta[j]
        transfer_to_i = np.where(
            gap >= 0.0,
            np.minimum(F_max, alpha * gap),
            -np.minimum(F_max, alpha * (-gap)),
        )
        net = np.zeros_like(delta)
        np.add.at(net, i, +transfer_to_i)
        np.add.at(net, j, -transfer_to_i)
        return net

    # -------------- positions / centre --------------

    def positions(self) -> np.ndarray:
        return self._positions

    def center_indices(self) -> Tuple[int, ...]:
        """Nœud le plus proche du centre géométrique."""
        center = np.array([self.size / 2.0] * 3)
        distances = np.linalg.norm(self._positions - center, axis=1)
        return (int(np.argmin(distances)),)


# ----------------------------------------------------------------------
# Fabrique pour l'UI
# ----------------------------------------------------------------------


def make_grid(
    topology: str,
    size: int,
    dimension: int = 3,
    **kwargs,
) -> Grid:
    """Crée une grille à partir de son nom, pratique pour l'UI.

    Parameters
    ----------
    topology : {"cubic", "tetrahedral", "random"}
    size : int
        Taille linéaire de la grille.
    dimension : int, default 3
        Uniquement pertinent pour la grille cubique (2 ou 3).
    **kwargs
        Paramètres additionnels spécifiques à une topologie (p.ex. seed
        pour RandomGrid).
    """
    topology = topology.lower()
    if topology == "cubic":
        return CubicGrid(size=size, dimension=dimension)
    if topology == "tetrahedral":
        return TetrahedralGrid(size=size)
    if topology == "random":
        return RandomGrid(size=size, seed=kwargs.get("seed", 0))
    raise ValueError(f"Unknown topology: {topology!r}")
