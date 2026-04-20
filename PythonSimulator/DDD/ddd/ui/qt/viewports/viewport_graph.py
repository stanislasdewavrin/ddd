"""Viewport "graphe" — nœuds + liens, échelle micro.

Objectif
--------
À l'échelle **microscopique**, on veut voir la structure sous-jacente :
les nœuds comme sprites et les voisinages comme lignes. Les nœuds sont
colorés par la valeur locale du champ (δ, χ ou R). Les arêtes sont
grises pour rester lisibles.

Rendu
-----
* Nœuds : ``pv.PolyData`` en ``style="points_gaussian"`` — 1 splat
  gaussien par nœud, shader VTK dédié (``vtkPointGaussianMapper``). On
  évite ``render_points_as_spheres`` qui est silencieusement non-
  fonctionnel sur certains drivers Windows.
* Arêtes : mesh de lignes ``pv.PolyData`` construit à partir de la
  liste retournée par ``grid.edges()``.

Les deux meshes sont créés une fois dans :meth:`setup` puis simplement
re-scalés à chaque frame via ``point_cloud["field"] = new_values``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np
import pyvista as pv
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget,
)
from pyvistaqt import QtInteractor

from ddd.ui.qt.viewports.base import Viewport

if TYPE_CHECKING:
    from ddd.core import Simulator


class ViewportGraph(Viewport):
    """Vue micro : nœuds colorés + arêtes du graphe sous-jacent."""

    title = "Micro (graphe)"

    MAX_NODES_WITH_EDGES = 200_000  # au-delà, on masque les arêtes par défaut

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        # ----- Contrôles -----
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Champ :"))
        self.field_combo = QComboBox()
        self.field_combo.addItems(["delta", "chi", "R"])
        self.field_combo.setCurrentText("delta")
        self.field_combo.currentTextChanged.connect(self._on_field_changed)
        controls.addWidget(self.field_combo)

        self.show_edges = QCheckBox("Arêtes")
        self.show_edges.setChecked(True)
        self.show_edges.toggled.connect(self._on_edges_toggled)
        controls.addWidget(self.show_edges)

        # Mode d'affichage des nœuds :
        #   * ``Sphères``  : splats opaques (vue brute du champ).
        #   * ``Anomalies``: α ∝ |δ_i − moyenne(voisins)| (Laplacien
        #     discret). Idéal sur les modèles lisses (Newton, GR) où
        #     δ est non-nul partout.
        #   * ``Flèches``  : glyphes directionnels orientés par −∇δ
        #     (direction du flux) avec persistance temporelle. Les
        #     nœuds inactifs ont une flèche quasi-nulle (invisible).
        controls.addWidget(QLabel("Mode :"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(
            ["Sphères", "Particules", "Anomalies", "Flèches (flux)"]
        )
        self.mode_combo.setToolTip(
            "Sphères    : splats opaques, colormap turbo.\n"
            "Particules : rendu additif sur fond violet — les nœuds "
            "brillent comme une nébuleuse, les zones denses saturent "
            "en blanc par accumulation.\n"
            "Anomalies  : atténue les nœuds dont δ suit la moyenne de "
            "leurs voisins — révèle sources, fronts et défauts.\n"
            "Flèches    : glyphes orientés par la direction du flux "
            "δ (−∇δ), avec persistance temporelle."
        )
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        controls.addWidget(self.mode_combo)

        controls.addWidget(QLabel("Taille des nœuds :"))
        self.point_slider = QSlider(Qt.Orientation.Horizontal)
        # Range réduite : au-delà de 20, les splats font >0.5·nn_dist
        # et saturent le fill-rate GPU (crash driver Windows / TDR).
        self.point_slider.setRange(2, 20)
        self.point_slider.setValue(10)
        self.point_slider.setFixedWidth(120)
        self.point_slider.valueChanged.connect(self._on_point_size_changed)
        controls.addWidget(self.point_slider)

        controls.addStretch()

        # ----- Viewport 3D -----
        self.plotter = QtInteractor(self)
        self.plotter.set_background("#1a1a1a", top="#2a2a2a")
        self.plotter.add_axes(interactive=False)

        # ----- Layout -----
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addLayout(controls)
        layout.addWidget(self.plotter.interactor)

        # État
        self.node_mesh: Optional[pv.PolyData] = None
        self._node_source: Optional[pv.PolyData] = None  # nœuds bruts (avant glyph)
        self._node_render_mode: str = "gaussian"         # "gaussian", "glyph" ou "arrows"
        self.edge_mesh: Optional[pv.PolyData] = None
        self.node_actor = None
        self.edge_actor = None
        self._field_name = "delta"
        self._point_size = 10
        self._clim: Optional[tuple] = None
        # Mode d'affichage courant : "spheres", "anomalies" ou "arrows".
        # ``_fade_at_equilibrium`` reste l'implémentation effective
        # de l'atténuation résidu-voisins (activée en mode "anomalies").
        self._mode = "spheres"
        self._fade_at_equilibrium = False
        self._last_state = None  # référence pour recalculer l'alpha au toggle
        self._nn_dist = 0.0      # distance typique plus-proches-voisins (setup)
        # Arêtes du graphe pour le résidu et le gradient de δ.
        # On les met en cache au ``setup`` : l'adjacence ne change pas
        # entre frames, seul δ évolue.
        self._edges_i: Optional[np.ndarray] = None
        self._edges_j: Optional[np.ndarray] = None
        self._edge_count: Optional[np.ndarray] = None     # degré de chaque nœud
        self._edge_unit_vecs: Optional[np.ndarray] = None  # (E, 3) vecteurs unitaires i→j
        # Positions cache + flow vector (mode flèches).
        self._positions: Optional[np.ndarray] = None       # (n, 3)
        self._flow_ema: Optional[np.ndarray] = None        # (n, 3) EMA de −∇δ
        self._flow_lambda = 0.85                           # persistance EMA
        self._flow_source: Optional[pv.PolyData] = None
        self._flow_glyph_mesh: Optional[pv.PolyData] = None
        self._arrow_geom: Optional[pv.PolyData] = None     # triangle unité

    # ------------------------------------------------------------------
    # API viewport
    # ------------------------------------------------------------------

    def setup(self, sim: "Simulator") -> None:
        self.plotter.clear()
        self.plotter.add_axes(interactive=False)
        self._apply_background_for_mode()

        positions = np.asarray(sim.grid.positions(), dtype=np.float64)
        field = self._extract(sim.state).ravel().astype(np.float64)
        n = positions.shape[0]

        # Diagonale de la bbox, utile pour dimensionner les sphères.
        bbox_min = positions.min(axis=0)
        bbox_max = positions.max(axis=0)
        bbox_diag = float(np.linalg.norm(bbox_max - bbox_min))
        if bbox_diag < 1e-12:
            bbox_diag = 1.0

        # Amplitude colorimétrique : évite un clim dégénéré quand tout
        # le champ vaut zéro au premier frame.
        fmin, fmax = float(field.min()), float(field.max())
        if fmax - fmin < 1e-12:
            fmax = fmin + 1e-6
        self._clim = (fmin, fmax)

        # -------------------------------------------------------------
        # 1) Arêtes (rendues EN PREMIER pour être en dessous des nœuds)
        # -------------------------------------------------------------
        try:
            i_edges, j_edges = sim.grid.edges()
        except NotImplementedError:
            i_edges, j_edges = np.array([], dtype=np.int64), np.array([], dtype=np.int64)

        # Cache de l'adjacence pour le résidu local ET le gradient de δ.
        # Les arêtes sont non-dirigées : chaque nœud apparaît à la fois
        # comme extrémité ``i`` et ``j``. On précalcule aussi le vecteur
        # unitaire i→j pour le calcul du flux à chaque frame.
        self._positions = positions  # référence, pas de copie
        if len(i_edges) > 0:
            self._edges_i = np.asarray(i_edges, dtype=np.int64)
            self._edges_j = np.asarray(j_edges, dtype=np.int64)
            self._edge_count = (
                np.bincount(self._edges_i, minlength=n)
                + np.bincount(self._edges_j, minlength=n)
            ).astype(np.float64)
            # Vecteurs unitaires i→j pour le calcul de ∇δ local.
            edge_vecs = positions[self._edges_j] - positions[self._edges_i]
            edge_norms = np.linalg.norm(edge_vecs, axis=1, keepdims=True)
            edge_norms = np.maximum(edge_norms, 1e-12)
            self._edge_unit_vecs = edge_vecs / edge_norms
        else:
            self._edges_i = None
            self._edges_j = None
            self._edge_count = None
            self._edge_unit_vecs = None

        # Reset du flow EMA : nouveau graphe ⇒ on repart à zéro.
        self._flow_ema = np.zeros((n, 3), dtype=np.float64)

        if len(i_edges) > 0:
            # PyVista lines format : [2, i0, j0, 2, i1, j1, ...]
            n_e = len(i_edges)
            cells = np.empty(3 * n_e, dtype=np.int64)
            cells[0::3] = 2
            cells[1::3] = i_edges
            cells[2::3] = j_edges
            self.edge_mesh = pv.PolyData()
            self.edge_mesh.points = positions
            self.edge_mesh.lines = cells
        else:
            self.edge_mesh = None

        show_edges = self.show_edges.isChecked()
        if sim.grid.n_nodes > self.MAX_NODES_WITH_EDGES:
            show_edges = False
            self.show_edges.setChecked(False)

        if show_edges and self.edge_mesh is not None:
            self.edge_actor = self.plotter.add_mesh(
                self.edge_mesh,
                color="#c8c8c8",
                line_width=1,
                opacity=0.35,
                lighting=False,
            )

        # -------------------------------------------------------------
        # 2) Distance typique inter-voisins (dimensionnement des glyphes)
        # -------------------------------------------------------------
        try:
            from scipy.spatial import cKDTree
            tree = cKDTree(positions)
            sample_n = min(500, n)
            sample_idx = np.linspace(0, n - 1, sample_n, dtype=np.int64)
            dists, _ = tree.query(positions[sample_idx], k=2)
            nn_dist = float(np.median(dists[:, 1]))
        except Exception:
            nn_dist = bbox_diag / max(n ** (1 / 3), 1.0)
        if nn_dist <= 1e-12:
            nn_dist = bbox_diag / 100.0
        self._nn_dist = nn_dist

        # -------------------------------------------------------------
        # 3) Dispatch selon le mode d'affichage
        # -------------------------------------------------------------
        if self._mode == "arrows":
            self._setup_arrows(sim, positions, field, n)
            splat_scale = 0.0  # pas utilisé en mode flèches, pour le log
        else:
            splat_scale = self._setup_spheres(sim, positions, field, n)

        self._last_state = sim.state

        # -------------------------------------------------------------
        # 3) Cadre de la boîte englobante
        # -------------------------------------------------------------
        try:
            outline = pv.PolyData(positions).outline()
            self.plotter.add_mesh(outline, color="#555555", line_width=1)
        except Exception:
            pass

        # Log diagnostic
        src_cells = self._node_source.n_cells if self._node_source is not None else 0
        print(
            f"[ViewportGraph] n_nodes={n} n_cells={src_cells} "
            f"n_edges={len(i_edges)} mode={self._mode}/{self._node_render_mode} "
            f"nn_dist={nn_dist:.3g} splat_scale={splat_scale:.3g} "
            f"field=[{fmin:.3g}, {fmax:.3g}] bbox_diag={bbox_diag:.3g}"
        )

        self.plotter.reset_camera()
        try:
            self.plotter.reset_camera_clipping_range()
        except Exception:
            pass
        self.plotter.render()

    def update_frame(self, sim: "Simulator") -> None:
        if self.node_mesh is None or self._node_source is None:
            self.setup(sim)
            return

        field = self._extract(sim.state).ravel()
        if self._node_source.n_points != field.size:
            self.setup(sim)
            return

        # Mise à jour du champ scalaire sur le mesh source. En modes
        # sphères/anomalies, c'est directement le mesh rendu. En mode
        # flèches, on re-glyphe plus bas à partir des nouveaux vecteurs.
        n = self._node_source.n_points
        self._node_source["field"] = field
        if self._fade_at_equilibrium:
            alpha = self._compute_alpha(sim.state, n)
            self._node_source["alpha"] = alpha

        if self._mode == "arrows":
            self._update_arrows(sim, field, n)
        elif self._node_render_mode == "glyph" and self.node_mesh is not self._node_source:
            # (Legacy) si on retombait sur les glyphes 3D triangulés, il
            # faudrait répliquer le scalaire sur chaque sommet.
            n_per_glyph = self.node_mesh.n_points // n
            self.node_mesh["field"] = np.repeat(field, n_per_glyph)
            if self._fade_at_equilibrium:
                self.node_mesh["alpha"] = np.repeat(
                    self._node_source["alpha"], n_per_glyph
                )

        # Ajuste les bornes de couleur (expansion progressive)
        fmin, fmax = float(field.min()), float(field.max()) + 1e-9
        if self._clim is None:
            self._clim = (fmin, fmax)
        else:
            self._clim = (min(self._clim[0], fmin), max(self._clim[1], fmax))
        if self.node_actor is not None:
            try:
                self.node_actor.mapper.scalar_range = self._clim
            except Exception:
                pass

        self._last_state = sim.state
        self.plotter.render()

    # ------------------------------------------------------------------
    # Setup par mode (sphères vs flèches)
    # ------------------------------------------------------------------

    def _setup_spheres(self, sim, positions, field, n) -> float:
        """Rendu par splats gaussiens (spheres / anomalies / galaxy).

        Trois variantes partagent ce pipeline :

        * **spheres**   : splats turbo opaques, vue brute du champ.
        * **anomalies** : splats turbo + alpha par nœud (résidu Laplacien).
        * **galaxy**    : rendu additif (``emissive=True``), colormap
          magma, sur fond violet. Les pixels sombres additionnent zéro
          → fondu naturel vers le fond ; les zones denses saturent
          au blanc par accumulation, comme une nébuleuse.
        """
        splat_scale = self._splat_scale_from_slider()
        is_galaxy = (self._mode == "galaxy")

        source = pv.PolyData(positions)
        if source.n_cells != n:
            verts = np.empty(2 * n, dtype=np.int64)
            verts[0::2] = 1
            verts[1::2] = np.arange(n, dtype=np.int64)
            source.verts = verts
        source["field"] = field
        if self._fade_at_equilibrium:
            source["alpha"] = self._compute_alpha(sim.state, n)
        self._node_source = source
        self.node_mesh = source  # rendu direct, pas de glyph intermédiaire

        mesh_kwargs = dict(
            style="points_gaussian",
            render_points_as_spheres=False,
            point_size=splat_scale,
            scalars="field",
            clim=self._clim,
            show_scalar_bar=True,
            scalar_bar_args={"title": self._field_name},
            lighting=False,
        )
        if is_galaxy:
            # Blending additif + palette chaude "magma" : dark end quasi
            # noir → les nœuds faibles n'apportent rien (invisibles), les
            # zones chaudes s'accumulent en blanc/rose comme une galaxie.
            mesh_kwargs["emissive"] = True
            mesh_kwargs["cmap"] = "magma"
        else:
            # Rendu standard : turbo opaque (+ alpha par nœud en mode
            # anomalies).
            mesh_kwargs["emissive"] = False
            mesh_kwargs["cmap"] = "turbo"
            if self._fade_at_equilibrium:
                mesh_kwargs["opacity"] = "alpha"
                mesh_kwargs["use_transparency"] = False

        self.node_actor = self.plotter.add_mesh(self.node_mesh, **mesh_kwargs)
        self._node_render_mode = "gaussian"

        # Depth peeling pour les splats gaussiens NON-additifs : le bord
        # en falloff alpha compose incorrectement dans l'ordre des
        # points (raies radiales). En mode "galaxy" le blending est
        # additif donc commutatif : pas besoin de tri par profondeur.
        try:
            if is_galaxy:
                self.plotter.disable_depth_peeling()
            else:
                self.plotter.enable_depth_peeling(number_of_peels=2)
        except Exception:
            pass
        return splat_scale

    def _apply_background_for_mode(self) -> None:
        """Applique la couleur de fond appropriée au mode courant.

        * Par défaut : gris foncé neutre (meilleur pour turbo / colormaps
          froides comme magma+clim strict).
        * En mode "galaxy" : dégradé violet profond, référence visuelle
          pour le rendu additif (sur fond noir pur on perdrait le côté
          "espace profond", sur gris les particules magma seraient
          délavées).
        """
        try:
            if self._mode == "galaxy":
                # Dégradé du violet profond (bas) vers un magenta sombre
                # (haut) — évoque une nébuleuse en fond de champ.
                self.plotter.set_background("#0a0318", top="#2a0f45")
            else:
                self.plotter.set_background("#1a1a1a", top="#2a2a2a")
        except Exception:
            pass

    def _setup_arrows(self, sim, positions, field, n) -> None:
        """Rendu en glyphes triangulaires orientés par le flux ``−∇δ``.

        Chaque nœud devient une flèche pointant dans la direction où
        δ décroît le plus vite (= direction du flux de drainage). La
        taille de la flèche est proportionnelle à la magnitude du flux
        lissé, ce qui fait quasiment disparaître les nœuds inactifs.
        """
        # Initialise le flow EMA à la valeur instantanée pour que la
        # première frame ne soit pas "vide" pendant l'établissement.
        delta = np.asarray(sim.state.delta(), dtype=np.float64).ravel()
        raw_flow = self._compute_flow(delta, n)
        self._flow_ema = raw_flow.copy()

        # Géométrie du glyphe : un TRIANGLE PLAT pointant +X. 3 sommets,
        # 1 face — la primitive la plus légère possible pour OpenGL.
        # Pas de normales lissées, pas de face cachée à culler, et une
        # résolution bien plus économique que ``pv.Arrow`` (qui empile
        # shaft + tip = ~30 triangles par glyphe). La pointe est à
        # x = 1, la base carrée à x = 0 avec largeur 0.6 — mêmes
        # proportions visuelles qu'une flèche trapue.
        self._arrow_geom = self._make_triangle_glyph()

        # Source : un point par nœud + vecteur flow + scalaire field.
        source = pv.PolyData(positions)
        if source.n_cells != n:
            verts = np.empty(2 * n, dtype=np.int64)
            verts[0::2] = 1
            verts[1::2] = np.arange(n, dtype=np.int64)
            source.verts = verts
        source["field"] = field
        source["flow"] = self._flow_ema
        source["flow_mag"] = np.linalg.norm(self._flow_ema, axis=1)
        self._node_source = source
        self._flow_source = source

        # Échelle absolue des flèches : on veut qu'une flèche de
        # magnitude "typique" (P95 du flow) mesure ~0.8·nn_dist pour
        # rester lisible sans recouvrement massif.
        glyph_scale = self._arrow_world_scale()

        glyph_mesh = source.glyph(
            geom=self._arrow_geom,
            orient="flow",
            scale="flow_mag",
            factor=glyph_scale,
            progress_bar=False,
        )
        self._flow_glyph_mesh = glyph_mesh
        self.node_mesh = glyph_mesh

        self.node_actor = self.plotter.add_mesh(
            glyph_mesh,
            scalars="field",
            cmap="turbo",
            clim=self._clim,
            show_scalar_bar=True,
            scalar_bar_args={"title": self._field_name},
            lighting=False,      # triangles plats : couleur scalaire pure
            smooth_shading=False,
            show_edges=False,
            reset_camera=False,  # setup() gère le cadrage global
        )
        # Les triangles sont plats : pas de face arrière à culler, on
        # veut les voir depuis les deux côtés.
        try:
            self.node_actor.GetProperty().SetBackfaceCulling(False)
        except Exception:
            pass
        self._node_render_mode = "arrows"

    def _update_arrows(self, sim, field, n) -> None:
        """Recalcule le flux, met à jour le glyph mesh."""
        delta = np.asarray(sim.state.delta(), dtype=np.float64).ravel()
        raw_flow = self._compute_flow(delta, n)

        # EMA : garde une "mémoire" des derniers transferts.
        # flow_ema(t+1) = λ·flow_ema(t) + (1−λ)·raw_flow(t+1)
        if self._flow_ema is None or self._flow_ema.shape != raw_flow.shape:
            self._flow_ema = raw_flow.copy()
        else:
            lam = self._flow_lambda
            self._flow_ema = lam * self._flow_ema + (1.0 - lam) * raw_flow

        self._flow_source["flow"] = self._flow_ema
        self._flow_source["flow_mag"] = np.linalg.norm(self._flow_ema, axis=1)
        self._flow_source["field"] = field

        # Re-glyph : VTK ne permet pas de mettre à jour l'orientation
        # sans reconstruire le mesh. On remplace l'actor en place.
        glyph_mesh = self._flow_source.glyph(
            geom=self._arrow_geom,
            orient="flow",
            scale="flow_mag",
            factor=self._arrow_world_scale(),
            progress_bar=False,
        )
        self._flow_glyph_mesh = glyph_mesh
        self.node_mesh = glyph_mesh

        # ON NE RECREE PAS L'ACTOR : on swap directement les données du
        # mapper existant. Deux raisons :
        #
        # * ``remove_actor`` + ``add_mesh(show_scalar_bar=True)`` à chaque
        #   frame fait clignoter la scalar bar (elle est détruite et
        #   reconstruite 60 fois par seconde).
        # * ``add_mesh`` réaligne aussi la caméra par défaut, ce qui
        #   annule les zoom/pan utilisateur.
        #
        # ``SetInputData`` remplace l'input du mapper en place — la
        # scalar bar reste, la caméra reste, seul le mesh affiché change.
        if self.node_actor is not None:
            try:
                mapper = self.node_actor.GetMapper()
                mapper.SetInputData(glyph_mesh)
                mapper.Modified()
                return
            except Exception:
                pass
        # Fallback (rare) : aucun actor existant, on recrée.
        self.node_actor = self.plotter.add_mesh(
            glyph_mesh,
            scalars="field",
            cmap="turbo",
            clim=self._clim,
            show_scalar_bar=False,      # scalar bar déjà créée au setup
            lighting=False,
            smooth_shading=False,
            show_edges=False,
            reset_camera=False,
        )
        try:
            self.node_actor.GetProperty().SetBackfaceCulling(False)
        except Exception:
            pass

    def _compute_flow(self, delta: np.ndarray, n: int) -> np.ndarray:
        """Gradient discret ``−∇δ`` par nœud → direction du flux.

        Pour chaque arête (i, j) on a une contribution commune
        ``(δ_i − δ_j) · unit(i→j)`` qui est ajoutée au vecteur flux
        des **deux** extrémités. Après bincount par composante et
        division par le degré, on obtient le vecteur flux moyen par
        nœud, orienté dans la direction où δ décroît (flux quittant
        les zones "riches" vers les zones drainées).
        """
        if (
            self._edges_i is None
            or self._edges_j is None
            or self._edge_unit_vecs is None
            or self._edge_count is None
            or self._edge_count.shape[0] != n
        ):
            return np.zeros((n, 3), dtype=np.float64)

        i_e = self._edges_i
        j_e = self._edges_j
        diff = (delta[i_e] - delta[j_e]).astype(np.float64)     # (E,)
        contrib = diff[:, None] * self._edge_unit_vecs          # (E, 3)

        flow = np.zeros((n, 3), dtype=np.float64)
        for d in range(3):
            flow[:, d] = (
                np.bincount(i_e, weights=contrib[:, d], minlength=n)
                + np.bincount(j_e, weights=contrib[:, d], minlength=n)
            )
        safe_count = np.where(self._edge_count > 0, self._edge_count, 1.0)
        flow /= safe_count[:, None]
        return flow

    @staticmethod
    def _make_triangle_glyph() -> pv.PolyData:
        """Construit le glyphe minimal : 1 triangle plat pointant +X.

        Géométrie (proportion 1:1, aspect trapu) ::

              (0, +0.5)
                 *
                 | \\_
                 |   \\_
                 |     *(1, 0)    -->  +X (direction du flux)
                 |   _/
                 | _/
                 *
              (0, -0.5)

        Trois sommets, une face triangulaire, aucune normale explicite —
        VTK les déduit du winding. C'est la primitive la plus économique
        possible pour OpenGL (1 draw-call par batch, aucun tesselation).
        Pour N nœuds on génère ~N triangles au lieu de ~30·N avec
        :func:`pv.Arrow`, ce qui divise par ~30 le budget triangles.

        L'aspect 1:1 (largeur = longueur) donne un glyphe trapu, lisible
        à petite taille et reconnaissable comme "flèche" sans paraître
        étiré. La pointe est à (1, 0, 0) pour que ``orient="flow"``
        aligne cet axe sur la direction du flux.
        """
        pts = np.array(
            [
                [0.0,  0.5, 0.0],   # base, haut
                [0.0, -0.5, 0.0],   # base, bas
                [1.0,  0.0, 0.0],   # pointe (direction +X)
            ],
            dtype=np.float32,
        )
        # Format VTK faces : [N_vertices, v0, v1, v2, ...]
        faces = np.array([3, 0, 1, 2], dtype=np.int64)
        return pv.PolyData(pts, faces=faces)

    def _arrow_world_scale(self) -> float:
        """Facteur ``factor`` passé à ``source.glyph()`` en mode flèches.

        Calibré pour que la flèche la plus intense mesure une fraction
        ``k`` de la distance inter-voisins. La normalisation se fait sur
        le **max** des magnitudes (pas sur un centile) :

        * ``P95`` marche bien quand la majorité des nœuds ont un flux
          comparable (fronts diffus), mais si seuls quelques nœuds sont
          actifs (source ponctuelle → 6 voisins Dirac sur 100k nœuds),
          P95 ≈ 0 et le facteur explose : on se retrouve avec des
          spikes géantes qui dépassent la bbox.
        * ``max`` borne la flèche la plus forte à une longueur fixe
          ``k·nn_dist``, peu importe le nombre de nœuds actifs. Les
          nœuds intermédiaires sont proportionnels (0.5·max → flèche
          moitié longueur), et les nœuds au repos sont invisibles.

        Slider 10 ⇒ la flèche la plus intense mesure ≈ 0.8·nn_dist.
        """
        if self._flow_ema is None or self._flow_ema.size == 0:
            return 0.0
        mags = np.linalg.norm(self._flow_ema, axis=1)
        ref = float(mags.max())
        if ref < 1e-12:
            return 0.0  # aucun flux notable → flèches invisibles
        k = 0.8 * (self._point_size / 10.0)
        return (k * self._nn_dist) / ref

    # ------------------------------------------------------------------
    # Callbacks des contrôles
    # ------------------------------------------------------------------

    def _on_field_changed(self, name: str) -> None:
        self._field_name = name
        self._clim = None
        self.node_mesh = None
        self._node_source = None  # force un setup complet au prochain update

    def _on_edges_toggled(self, checked: bool) -> None:
        if self.edge_actor is not None:
            self.plotter.remove_actor(self.edge_actor, render=False)
            self.edge_actor = None
        if checked and self.edge_mesh is not None:
            self.edge_actor = self.plotter.add_mesh(
                self.edge_mesh,
                color="#c8c8c8",
                line_width=1,
                opacity=0.35,
                lighting=False,
            )
        self.plotter.render()

    def _on_mode_changed(self, label: str) -> None:
        """Change le mode de rendu des nœuds.

        Le choix du mode affecte trois choses :

        * ``self._mode`` (routing dans :meth:`setup` / :meth:`update_frame`),
        * ``self._fade_at_equilibrium`` (branche le calcul d'alpha résidu),
        * le depth peeling du plotter (utile uniquement pour les nœuds
          semi-transparents du mode "anomalies").

        Le type d'actor change entre les modes (splat gaussien vs. glyph
        de flèches), donc on invalide complètement le mesh courant pour
        forcer un rebuild au prochain :meth:`update_frame`.
        """
        mapping = {
            "Sphères":        ("spheres",   False),
            "Particules":     ("galaxy",    False),
            "Anomalies":      ("anomalies", True),
            "Flèches (flux)": ("arrows",    False),
        }
        self._mode, self._fade_at_equilibrium = mapping.get(
            label, ("spheres", False)
        )

        # Fond : neutre gris foncé par défaut, violet profond en mode
        # "galaxy" pour maximiser le contraste avec les sprites additifs.
        self._apply_background_for_mode()

        # Depth peeling :
        # * "Sphères"   : splats gaussiens avec bord en falloff alpha.
        # * "Anomalies" : en plus de la gaussienne, alpha par nœud.
        # * "Flèches"   : triangles opaques → pas besoin.
        # * "Galaxy"    : blending additif, commutatif par nature → pas
        #   besoin de tri par profondeur. L'activer abîmerait même le
        #   rendu (les passes successives écraseraient l'accumulation).
        try:
            if self._mode in ("arrows", "galaxy"):
                self.plotter.disable_depth_peeling()
            else:
                self.plotter.enable_depth_peeling(number_of_peels=2)
        except Exception:
            pass

        # Nettoyage de l'actor courant : les modes n'ont pas le même
        # type de mapper (points_gaussian vs. polygonal triangulé) et on
        # ne peut pas muter le pipeline VTK en place.
        if self.node_actor is not None:
            try:
                self.plotter.remove_actor(self.node_actor, render=False)
            except Exception:
                pass
            self.node_actor = None

        # Reset du flow EMA : en sortant du mode flèches on repart propre
        # si on y revient plus tard.
        if self._flow_ema is not None:
            self._flow_ema = np.zeros_like(self._flow_ema)

        # Invalide le mesh pour déclencher un setup complet au prochain
        # update_frame (ou immédiatement si l'on a un _last_state).
        self.node_mesh = None
        self._node_source = None
        self._flow_source = None
        self._flow_glyph_mesh = None
        self.plotter.render()

    def _on_point_size_changed(self, value: int) -> None:
        """Change la taille des splats — effet IMMÉDIAT, même en pause.

        En mode Gaussian splat, la taille visuelle est pilotée par
        ``vtkPointGaussianMapper.SetScaleFactor`` (coordonnées monde).
        On pousse la nouvelle valeur sur le mapper existant plutôt que
        d'invalider le mesh : ça marche aussi quand la simu est en
        pause (où ``update_frame`` n'est jamais appelé, donc aucun
        rebuild ne se déclencherait).
        """
        self._point_size = int(value)
        if (
            self._node_render_mode == "gaussian"
            and self.node_actor is not None
            and self._nn_dist > 0.0
        ):
            try:
                mapper = self.node_actor.GetMapper()
                mapper.SetScaleFactor(self._splat_scale_from_slider())
                self.plotter.render()
                return
            except Exception:
                pass
        # Fallback : force un setup complet au prochain update_frame.
        self.node_mesh = None
        self._node_source = None

    def _splat_scale_from_slider(self) -> float:
        """Convertit la valeur du slider en ``scale_factor`` monde.

        Mapping linéaire saturant : slider 2 → 0.05·nn_dist (points fins)
        slider 10 → 0.30·nn_dist (référence), slider 20 → 0.50·nn_dist
        (splats touchants). **Plafond dur** à 0.5·nn_dist : au-delà les
        splats se chevauchent tellement, surtout combinés au depth
        peeling du mode fondu, que le fill-rate GPU sature et le driver
        Windows peut déclencher un TDR (timeout-detect-recover) qui tue
        le contexte OpenGL et fait planter l'application.
        """
        t = (self._point_size - 2) / 18.0                # 0 → 1 sur 2..20
        t = max(0.0, min(1.0, t))                        # clamp robuste
        scale = 0.05 + (0.50 - 0.05) * t                 # 0.05..0.5
        return self._nn_dist * scale

    # ------------------------------------------------------------------
    # Utilitaires
    # ------------------------------------------------------------------

    def _extract(self, state) -> np.ndarray:
        if self._field_name == "chi":
            return state.chi()
        if self._field_name == "R":
            return state.R
        return state.delta()

    def _compute_alpha(self, state, n: int) -> np.ndarray:
        """Opacité par nœud — règle **résidu local** (Laplacien discret).

        Motivation
        ----------
        La règle "naïve" ``α ∝ |δ|`` échoue sur les profils lisses et
        monotones (Newton / Schwarzschild : δ varie en 1/r et chaque
        nœud a une déviation non-nulle → aucun nœud ne s'efface). On
        veut mettre en avant les **anomalies** : un nœud qui s'écarte
        de ses voisins, pas un nœud qui est loin de l'équilibre absolu.

        Règle
        -----
        Pour chaque nœud i, soit ``μ_i`` la moyenne de δ sur son
        voisinage (1-ring du graphe). On pose

            residual_i = |δ_i − μ_i|

        qui est une approximation du Laplacien discret ∇²δ à un facteur
        degré près. Propriétés :

        * Sur un profil lisse (Newton : 1/r), ∇²δ ≈ 0 partout sauf à
          la source (équation de Poisson : ∇²(1/r) = −4π δ_Dirac). Seul
          le pic central reste visible, le champ étalé s'efface.
        * Sur un front propagatif, les résidus piquent sur le front.
        * À l'équilibre strict (δ uniforme), tous les résidus valent 0
          → tout est transparent.

        Normalisation par le 99ᵉ centile (pas le max : robuste aux
        outliers isolés comme un nœud source très pointu ; pas le P95
        non plus parce qu'on veut laisser les vraies anomalies saturer).

        Fallback : si l'adjacence n'est pas disponible (pas d'arêtes
        dans la grille), on retombe sur ``|δ| / P95(|δ|)``.
        """
        if not self._fade_at_equilibrium:
            return np.ones(n, dtype=np.float64)

        try:
            delta = np.asarray(state.delta(), dtype=np.float64).ravel()
        except Exception:
            return np.ones(n, dtype=np.float64)

        if delta.size != n:
            return np.ones(n, dtype=np.float64)

        # ------------------------------------------------------------------
        # Résidu local = |δ_i − moyenne(δ_j), j voisin de i|
        # ------------------------------------------------------------------
        if (
            self._edges_i is not None
            and self._edges_j is not None
            and self._edge_count is not None
            and self._edge_count.shape[0] == n
        ):
            i_e = self._edges_i
            j_e = self._edges_j
            # Somme de δ sur les voisins pour chaque nœud (arête non-
            # dirigée : on contribue à i via δ_j, à j via δ_i).
            sum_neigh = (
                np.bincount(i_e, weights=delta[j_e], minlength=n)
                + np.bincount(j_e, weights=delta[i_e], minlength=n)
            )
            # Nœuds isolés : on évite la division par zéro en prenant
            # leur propre δ comme "moyenne" (résidu = 0 → transparent).
            safe_count = np.where(self._edge_count > 0, self._edge_count, 1.0)
            mean_neigh = sum_neigh / safe_count
            mean_neigh = np.where(self._edge_count > 0, mean_neigh, delta)
            residual = np.abs(delta - mean_neigh)
        else:
            # Pas d'arêtes connues : on retombe sur |δ| brut.
            residual = np.abs(delta)

        # Normalisation robuste par le 99ᵉ centile : laisse les
        # anomalies marquées (5 % du graphe environ) saturer à α = 1.
        ref = float(np.percentile(residual, 99))
        if ref < 1e-12:
            # Champ parfaitement lisse (ou uniforme) : tout transparent.
            return np.zeros(n, dtype=np.float64)

        # γ = 0.5 (√) : rehausse les résidus modérés sans écraser les
        # pics. clip(0, 1) pour les valeurs > P99.
        alpha = np.sqrt(np.clip(residual / ref, 0.0, 1.0))
        return alpha.astype(np.float64)

    def closeEvent(self, event):
        self.plotter.close()
        super().closeEvent(event)
