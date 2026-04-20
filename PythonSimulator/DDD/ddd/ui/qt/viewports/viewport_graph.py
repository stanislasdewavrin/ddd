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
            ["Sphères", "Particules", "Anomalies", "Flèches (flux)",
             "Champ (EM)"]
        )
        self.mode_combo.setToolTip(
            "Sphères    : splats opaques, colormap turbo.\n"
            "Particules : rendu additif sur fond violet — les nœuds "
            "brillent comme une nébuleuse, les zones denses saturent "
            "en blanc par accumulation.\n"
            "Anomalies  : atténue les nœuds dont δ suit la moyenne de "
            "leurs voisins — révèle sources, fronts et défauts.\n"
            "Flèches    : glyphes orientés par la direction du flux "
            "δ (−∇δ), avec persistance temporelle.\n"
            "Champ (EM) : streamlines du rotationnel du flux — analogue "
            "aux lignes de champ magnétique. F est interpolé sur une "
            "grille régulière, curl(F) calculé par vtkGradientFilter, "
            "les lignes de champ sont tracées et colorées par |curl|. "
            "L'animation vient de la recomputation à chaque tick : les "
            "lignes se déforment naturellement avec l'évolution du flux."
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
        # vtkGlyph3DMapper en mode flèches : permet l'instanciation
        # matérielle OpenGL (le triangle reste sur GPU, seul les
        # attributs par-instance sont réuploadés).
        self._arrow_mapper = None
        # ------- État du mode "Champ (EM)" : streamlines de curl(F) -----
        # Pipeline : F_nodes → IDW interp → F_grid (vtkImageData) →
        # vtkGradientFilter → Vorticity → vtkStreamTracer → lignes
        # polygonales → mapper/actor. Les handles sont conservés pour
        # pouvoir réémettre ``Modified()`` à chaque frame sans
        # reconstruire tout le pipeline.
        self._em_image = None           # vtkImageData (grille régulière)
        self._em_res = 0                # résolution (cube)
        self._em_interp_idx = None      # (n_grid, k) indices k-NN sur nœuds
        self._em_interp_w = None        # (n_grid, k) poids IDW
        self._em_grad_filter = None     # vtkGradientFilter (curl)
        self._em_tracer = None          # vtkStreamTracer
        self._em_mapper = None          # vtkPolyDataMapper
        self._em_actor = None           # vtkActor
        self._gl_info_printed = False
        # Référence à la simu courante — mise à jour à chaque setup /
        # update_frame. Permet de déclencher un refresh immédiat depuis
        # les callbacks UI (changement de mode, slider, champ) même
        # quand la simu est en pause (pas de tick QTimer).
        self._sim: Optional["Simulator"] = None
        # Caméra : fittée UNE SEULE FOIS sur la bbox initiale. Les
        # setup() suivants (mode, scénario, paramètres) préservent la
        # position utilisateur (zoom, orbite) au lieu de la reset.
        # Le main_window remet ce flag à False sur ``grid_changed``
        # pour re-fitter quand la bbox change réellement.
        self._camera_fitted = False

    # ------------------------------------------------------------------
    # API viewport
    # ------------------------------------------------------------------

    def setup(self, sim: "Simulator") -> None:
        self._sim = sim
        self.plotter.clear()
        self.plotter.add_axes(interactive=False)
        self._apply_background_for_mode()
        # Reset du mapper flèche : l'actor précédent a été détruit par
        # clear(), donc le mapper associé n'est plus valide.
        self._arrow_mapper = None

        positions = np.asarray(sim.grid.positions(), dtype=np.float64)
        field = self._extract(sim.state).ravel().astype(np.float64)
        n = positions.shape[0]

        # Détection changement de grille : si le nombre de nœuds
        # change, on force un re-fit caméra (la bbox est différente).
        # Les autres setup() (mode, scénario, params) préservent la
        # position utilisateur.
        if self._positions is None or self._positions.shape != positions.shape:
            self._camera_fitted = False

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
        elif self._mode == "em_field":
            self._setup_em_field(sim, positions, field, n)
            splat_scale = 0.0  # pas utilisé en mode streamlines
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

        # Caméra : reset UNIQUEMENT au premier setup (ou après un
        # grid_changed qui remet ``_camera_fitted = False``). Les
        # setup() déclenchés par un changement de mode, scénario ou
        # paramètre doivent préserver le zoom / l'orientation que
        # l'utilisateur a mis en place à la souris.
        if not self._camera_fitted:
            self.plotter.reset_camera()
            self._camera_fitted = True
        # Dans tous les cas on ajuste le clipping range : les actors
        # peuvent avoir changé de taille (bbox différente), il faut que
        # rien ne soit clippé près/loin. C'est un ajustement scalaire
        # qui ne déplace pas la caméra.
        try:
            self.plotter.reset_camera_clipping_range()
        except Exception:
            pass
        self.plotter.render()

        # Diagnostic OpenGL (après le premier render, pour être sûr que
        # le contexte est bien courant et qu'on ne perturbe pas la
        # construction de la scène). Permet de confirmer qu'on est bien
        # sur un rendu matériel (NVIDIA / AMD / Intel HD) et pas sur un
        # fallback logiciel (Mesa llvmpipe, swrast). N'imprime qu'une
        # seule fois par instance.
        self._print_gl_info_once()

    def update_frame(self, sim: "Simulator") -> None:
        self._sim = sim

        # Mode "Champ (EM)" : pipeline entièrement différent (streamlines
        # via vtkStreamTracer + vtkGradientFilter), aucun ``_node_source``
        # conventionnel. On court-circuite ici.
        if self._mode == "em_field":
            if self._em_image is None or self._em_tracer is None:
                self.setup(sim)
                return
            self._update_em_field(sim)
            return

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
        # Mise à jour IN-PLACE du buffer de ``field`` : on ne remplace
        # pas l'objet vtkDataArray, on ré-écrit ses valeurs. L'intérêt :
        # le mapper garde sa référence interne à cet objet (lookup par
        # pointeur, pas par nom à chaque render) et notre ``Modified()``
        # ciblé est forcément propagé au bon endroit. PyVista's
        # ``__setitem__`` en remplacement full peut casser cette chaîne
        # sur certaines versions VTK.
        try:
            field_arr = self._node_source.point_data["field"]
            if field_arr.shape == field.shape:
                field_arr[:] = field.astype(field_arr.dtype, copy=False)
                vtk_field = self._node_source.GetPointData().GetArray("field")
                if vtk_field is not None:
                    vtk_field.Modified()
            else:
                # Shape mismatch : fallback sur l'assignation classique.
                self._node_source["field"] = field
        except (KeyError, AttributeError):
            self._node_source["field"] = field

        # Mise à jour de l'array ``alpha`` en parallèle. En modes
        # sphères/particules il reste à 1.0 (pas d'effet visuel), mais
        # son upload via ``opacity="alpha"`` (activé dans ``_setup_spheres``)
        # est ce qui déclenche le refresh du pipeline Gaussian sur chaque
        # frame. Sans ce 2ᵉ attribut par-point qui bouge, VTK considère
        # que rien n'a changé et garde le VBO GPU en cache.
        if self._fade_at_equilibrium:
            alpha = self._compute_alpha(sim.state, n).astype(np.float32)
        else:
            alpha = np.ones(n, dtype=np.float32)
        try:
            alpha_arr = self._node_source.point_data["alpha"]
            if alpha_arr.shape == alpha.shape:
                alpha_arr[:] = alpha.astype(alpha_arr.dtype, copy=False)
                vtk_alpha = self._node_source.GetPointData().GetArray("alpha")
                if vtk_alpha is not None:
                    vtk_alpha.Modified()
            else:
                self._node_source["alpha"] = alpha
        except (KeyError, AttributeError):
            self._node_source["alpha"] = alpha

        # Mode galaxy : parcours de TOUS les points et mise à jour de
        # la taille par point à partir de la valeur courante du champ.
        # C'est l'opération explicite qui garantit l'update visuel :
        # taille + intensité (en additif, gros splat = plus d'accumu-
        # lation lumineuse) suivent directement la valeur au nœud.
        if self._mode == "galaxy":
            splat_size = self._compute_splat_size(field).astype(np.float32)
            try:
                size_arr = self._node_source.point_data["splat_size"]
                if size_arr.shape == splat_size.shape:
                    size_arr[:] = splat_size.astype(size_arr.dtype, copy=False)
                    vtk_size = self._node_source.GetPointData().GetArray("splat_size")
                    if vtk_size is not None:
                        vtk_size.Modified()
                else:
                    self._node_source["splat_size"] = splat_size
            except (KeyError, AttributeError):
                self._node_source["splat_size"] = splat_size

        # Invalidation VTK multi-niveaux (ceinture + bretelles).
        try:
            self._node_source.GetPointData().Modified()
            self._node_source.Modified()
        except Exception:
            pass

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

        # Bornes de couleur : monotone-croissant pour une référence
        # visuelle stable. On NE fige PAS le clim sur la plage physique
        # du champ en mode galaxy : avec un rendu additif + magma, un
        # champ à δ≈0.01 mappe à magma(0.01/0.995)≈noir ⇒ écran vide.
        # L'auto-fit sur le max courant garantit qu'on voit toujours
        # quelque chose.
        fmin, fmax = float(field.min()), float(field.max()) + 1e-9
        if self._clim is None:
            self._clim = (fmin, fmax)
        else:
            self._clim = (min(self._clim[0], fmin), max(self._clim[1], fmax))
        if self.node_actor is not None:
            try:
                mapper = self.node_actor.mapper
                mapper.scalar_range = self._clim
                # Idem : force le mapper à ré-évaluer son pipeline au
                # prochain draw, sinon le cache GPU peut rester sur les
                # anciennes couleurs. On invalide aussi l'input explicite-
                # ment : c'est ce qui déclenche le ré-upload du VBO GPU
                # des scalaires sur certains pilotes (sans ça, le Point-
                # Gaussian render continue d'utiliser les premières
                # valeurs du setup).
                input_data = mapper.GetInput()
                if input_data is not None:
                    input_data.Modified()
                mapper.Modified()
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
        # On crée ``alpha`` à chaque setup, même en modes où il n'a pas
        # de rôle visuel (sphères / particules). Sa mise à jour chaque
        # frame est le déclencheur qui force VTK à ré-uploader les
        # scalaires (cf. commentaire dans ``update_frame``). À 1.0
        # partout, il n'altère pas le rendu.
        if self._fade_at_equilibrium:
            source["alpha"] = self._compute_alpha(sim.state, n)
        else:
            source["alpha"] = np.ones(n, dtype=np.float32)
        # Mode galaxy : taille par point calculée à partir du champ
        # normalisé. On parcourt littéralement les n points à chaque
        # frame pour mettre cette valeur à jour (cf. update_frame). Le
        # ``vtkPointGaussianMapper`` lit cet array via ``SetScaleArray``
        # et applique ``size_i = scale_factor * splat_size[i]``.
        if is_galaxy:
            source["splat_size"] = self._compute_splat_size(field).astype(np.float32)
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

        # ``opacity="alpha"`` UNIQUEMENT en mode anomalies, où il a un
        # vrai rôle sémantique (atténuer les nœuds à résidu nul). En
        # sphères et galaxy, le brancher avec alpha=1.0 partout écrasait
        # visiblement le rendu sur certains pilotes — écran vide. Le
        # refresh du VBO est forcé par les Modified() cascade + la ré-
        # assignation de l'input mapper dans update_frame.
        if self._fade_at_equilibrium:
            mesh_kwargs["opacity"] = "alpha"
            mesh_kwargs["use_transparency"] = False

        self.node_actor = self.plotter.add_mesh(self.node_mesh, **mesh_kwargs)
        self._node_render_mode = "gaussian"

        # Force explicitement le ScaleFactor sur le mapper : PyVista
        # transmet bien ``point_size=splat_scale`` à ``add_mesh``, mais
        # pour ``vtkPointGaussianMapper`` l'initialisation via ce kwarg
        # n'est pas toujours appliquée (bug de timing côté PyVista sur
        # certains builds). Sans ce ``SetScaleFactor`` explicite après
        # coup, les splats apparaissent à la taille par défaut VTK (≈
        # quelques pixels) et deviennent invisibles, obligeant l'utili-
        # sateur à bouger le slider pour voir quoi que ce soit.
        try:
            self.node_actor.mapper.SetScaleFactor(splat_scale)
        except Exception:
            pass

        # Mode galaxy : taille PAR POINT via ``SetScaleArray``. Chaque
        # sprite a size_i = splat_scale · splat_size[i], où splat_size
        # est dans [0, 1] et reflète la valeur normalisée du champ au
        # nœud i. Un nœud intact (δ=0) a un sprite de taille 0
        # (invisible, ce qui donne l'effet "galaxie" sur le fond sombre) ;
        # un nœud saturé a la taille pleine du slider. En additif, un
        # gros splat accumule plus → intensité visuelle aussi ∝ taille.
        if is_galaxy:
            try:
                self.node_actor.mapper.SetScaleArray("splat_size")
            except Exception:
                pass

        # NOTE: on a tenté un ``SetScaleArray("field")`` en mode galaxy
        # pour faire varier la taille des splats avec δ, mais c'était
        # contre-productif : au premier frame δ=0 partout (réserve
        # intacte), donc TOUS les sprites avaient une taille 0 → écran
        # vide. Et même en régime établi, seuls quelques nœuds saturent
        # à δ≈R₀−R_min, la plupart oscillent autour de δ≈0.01 — leurs
        # sprites deviennent quasi invisibles. Le feedback visuel "δ
        # monte → sprite plus gros" n'apparaît que localement autour des
        # masses. Le clim fixe sur la plage physique du champ (activé
        # dans update_frame) donne déjà une variation d'INTENSITÉ claire
        # via la magma colormap, sans les inconvénients de la taille
        # variable.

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
        """Rendu GPU-instancié — triangles orientés via ``vtkGlyph3DMapper``.

        Stratégie perf
        --------------
        Au lieu de générer un mesh de N triangles sur CPU à chaque frame
        (ce que fait ``pv.PolyData.glyph()``), on utilise l'instanciation
        matérielle d'OpenGL via ``vtkGlyph3DMapper`` :

        * Le triangle source (3 sommets, 1 face) est uploadé **une seule
          fois** sur le GPU.
        * Chaque frame, on met à jour UNIQUEMENT les attributs par
          instance (position, orient, scale, scalar) — ~5·N floats —
          sans régénérer la géométrie.
        * Le GPU dessine N instances du triangle en un seul draw call,
          le vertex shader transforme chaque instance par le
          (position + orient + scale) correspondant.

        Pour N=100k nœuds :
        * ``source.glyph()``     : ~15 ms CPU/frame (construction du mesh
                                     + upload 300k sommets sur GPU).
        * ``vtkGlyph3DMapper`` : ~0.5 ms CPU/frame (juste les
                                     attributs), rendu en parallèle sur
                                     tous les cœurs GPU.
        """
        import vtk

        # Initialise le flow EMA pour la première frame.
        delta = np.asarray(sim.state.delta(), dtype=np.float64).ravel()
        raw_flow = self._compute_flow(delta, n)
        self._flow_ema = raw_flow.copy()

        # Géométrie source : un triangle plat +X (3 sommets, 1 face).
        # Uploadé une seule fois sur le GPU.
        self._arrow_geom = self._make_triangle_glyph()

        # Source : un point par nœud + vecteur flow + scalaire field.
        # ``float32`` pour minimiser la bande passante CPU→GPU (la
        # précision float64 de numpy est inutile côté rendu).
        source = pv.PolyData(positions)
        if source.n_cells != n:
            verts = np.empty(2 * n, dtype=np.int64)
            verts[0::2] = 1
            verts[1::2] = np.arange(n, dtype=np.int64)
            source.verts = verts
        source["field"] = field.astype(np.float32)
        source["flow"] = self._flow_ema.astype(np.float32)
        source["flow_mag"] = np.linalg.norm(
            self._flow_ema, axis=1
        ).astype(np.float32)
        self._node_source = source
        self._flow_source = source

        # ``vtkGlyph3DMapper`` : instanciation GPU native.
        mapper = vtk.vtkGlyph3DMapper()
        mapper.SetInputData(source)
        mapper.SetSourceData(self._arrow_geom)
        mapper.SetOrientationArray("flow")
        mapper.SetOrientationModeToDirection()  # +X du glyphe → vecteur
        mapper.SetScaleArray("flow_mag")
        mapper.SetScaleModeToScaleByMagnitude()
        mapper.SetScaleFactor(self._arrow_world_scale())
        mapper.SetScalarModeToUsePointFieldData()
        mapper.SelectColorArray("field")
        mapper.SetScalarVisibility(True)

        # LUT turbo — buildée depuis matplotlib pour compat large.
        lut = self._build_turbo_lut(self._clim)
        mapper.SetLookupTable(lut)
        mapper.SetUseLookupTableScalarRange(True)

        # Actor nu (pas d'add_mesh PyVista — on reste au niveau VTK
        # pour éviter que PyVista recrée la scalar bar à chaque appel).
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.LightingOff()
        prop.SetBackfaceCulling(False)

        self.plotter.renderer.AddActor(actor)
        self.node_actor = actor
        self._arrow_mapper = mapper
        self._node_render_mode = "arrows"

        # Scalar bar pilotée par le LUT du glyph mapper. Créée une seule
        # fois ici → plus de clignotement.
        try:
            self.plotter.add_scalar_bar(
                title=self._field_name,
                mapper=mapper,
                interactive=False,
            )
        except Exception:
            pass

    def _update_arrows(self, sim, field, n) -> None:
        """Met à jour les attributs par-instance — zéro mesh regénéré.

        Pipeline ultra-léger :
          1. Recalcule le flux (CPU, ~1 ms).
          2. EMA pour la persistance (~0.1 ms).
          3. Écrit les nouveaux tableaux dans le ``PolyData`` source.
          4. ``mapper.Modified()`` → VTK réuploade uniquement les
             attributs changés au prochain draw, le GPU fait le reste.
        """
        delta = np.asarray(sim.state.delta(), dtype=np.float64).ravel()
        raw_flow = self._compute_flow(delta, n)

        # EMA : flow_ema(t+1) = λ·flow_ema(t) + (1−λ)·raw_flow(t+1)
        if self._flow_ema is None or self._flow_ema.shape != raw_flow.shape:
            self._flow_ema = raw_flow.copy()
        else:
            lam = self._flow_lambda
            self._flow_ema = lam * self._flow_ema + (1.0 - lam) * raw_flow

        # Écrit les attributs par-instance — downcastés en float32 pour
        # minimiser la bande passante CPU→GPU.
        self._flow_source["flow"] = self._flow_ema.astype(np.float32)
        self._flow_source["flow_mag"] = np.linalg.norm(
            self._flow_ema, axis=1
        ).astype(np.float32)
        self._flow_source["field"] = field.astype(np.float32)

        if self._arrow_mapper is not None:
            # Ajuste l'échelle globale si le slider a bougé. Ça ne coûte
            # qu'un uniform sur le GPU (pas de réupload).
            self._arrow_mapper.SetScaleFactor(self._arrow_world_scale())
            self._arrow_mapper.Modified()

    def _print_gl_info_once(self) -> None:
        """Imprime les infos OpenGL une seule fois par instance.

        Permet de distinguer :

        * **Rendu matériel** (ce qu'on veut) : ``GL_VENDOR`` = NVIDIA /
          AMD / Intel, ``GL_RENDERER`` = nom de la carte.
        * **Rendu logiciel** (catastrophe perf) : ``GL_VENDOR`` = Mesa /
          Brian Paul, ``GL_RENDERER`` = "llvmpipe" ou "softpipe".

        Important : on marque ``_gl_info_printed = True`` **avant** tout
        appel VTK, pour que même si la fonction lève, on ne retente pas
        à chaque frame (risque de perturber le pipeline de rendu).
        """
        if self._gl_info_printed:
            return
        self._gl_info_printed = True  # un seul essai, quoi qu'il arrive
        try:
            ren_win = self.plotter.ren_win
            if ren_win is None:
                return
            caps = ren_win.ReportCapabilities()
            for ln in caps.splitlines():
                ln = ln.strip()
                if any(k in ln for k in (
                    "OpenGL vendor", "OpenGL renderer", "OpenGL version",
                )):
                    print(f"[ViewportGraph/GL] {ln}")
        except Exception as exc:
            print(f"[ViewportGraph/GL] diagnostic indisponible ({exc})")

    @staticmethod
    def _build_turbo_lut(clim):
        """Construit un ``vtkLookupTable`` avec le colormap turbo.

        PyVista a plusieurs helpers (``pv.LookupTable(cmap="turbo")``)
        mais leur surface d'API varie entre versions. On passe par
        matplotlib pour une construction stable et explicite.
        """
        import vtk
        import matplotlib.cm as cm

        lut = vtk.vtkLookupTable()
        lut.SetNumberOfTableValues(256)
        lut.Build()
        cmap = cm.get_cmap("turbo")
        for i in range(256):
            r, g, b, _ = cmap(i / 255.0)
            lut.SetTableValue(i, r, g, b, 1.0)
        if clim is not None:
            lut.SetRange(float(clim[0]), float(clim[1]))
        return lut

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
            "Champ (EM)":     ("em_field",  False),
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
        # * "Champ EM"  : lignes/tubes opaques → pas besoin.
        try:
            if self._mode in ("arrows", "galaxy", "em_field"):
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
        # Idem pour l'actor dédié du mode EM (il vit en parallèle dans
        # certains cas transitoires).
        if self._em_actor is not None:
            try:
                self.plotter.renderer.RemoveActor(self._em_actor)
            except Exception:
                pass
            self._em_actor = None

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
        self._arrow_mapper = None
        # Reset du pipeline EM pour forcer une reconstruction propre.
        self._em_image = None
        self._em_grad_filter = None
        self._em_tracer = None
        self._em_mapper = None
        self._em_interp_idx = None
        self._em_interp_w = None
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
        # Mode gaussian (sphères / particules / anomalies) : on pousse
        # directement le scale factor sur le mapper, rendu instantané.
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
        # Mode flèches : même traitement sur vtkGlyph3DMapper. Le scale
        # factor est un uniform GPU — zéro réupload de géométrie.
        if (
            self._node_render_mode == "arrows"
            and self._arrow_mapper is not None
            and self._nn_dist > 0.0
        ):
            try:
                self._arrow_mapper.SetScaleFactor(self._arrow_world_scale())
                self._arrow_mapper.Modified()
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

    def _compute_splat_size(self, field: np.ndarray) -> np.ndarray:
        """Taille relative par point (∈ [0, 1]) à partir du champ courant.

        Appelée à chaque frame en mode galaxy. On parcourt l'ensemble du
        tableau ``field`` et on retourne une taille normalisée par point :

            splat_size_i = (field_i − f_min) / (f_max − f_min)

        * Nœud intact (δ=0) → 0 → sprite invisible (galaxie).
        * Nœud saturé       → 1 → sprite à la taille max du slider.
        * Nœuds intermédiaires → taille proportionnelle.

        Couplée au rendu additif emissive, la taille pilote aussi
        l'intensité visuelle : un gros splat contribue plus de pixels
        émissifs au framebuffer, donc plus d'accumulation lumineuse.
        """
        field = np.asarray(field, dtype=np.float64).ravel()
        f_min = float(field.min())
        f_max = float(field.max())
        span = f_max - f_min
        if span < 1e-12:
            # Champ uniforme (setup initial, δ=0 partout) : on affiche
            # quand même TOUS les sprites à 50% pour repérer la grille.
            return np.full(field.shape[0], 0.5, dtype=np.float64)
        return np.clip((field - f_min) / span, 0.0, 1.0)

    def _fixed_clim_for_field(self, state) -> tuple:
        """Bornes physiques stables pour la colormap en mode galaxy.

        En mode "Particules" (galaxy, rendu additif + colormap magma),
        un clim auto-fit frame par frame mappe systématiquement le pic
        courant sur ``magma(1.0)`` ≈ blanc, quelle que soit la valeur
        ABSOLUE du pic. Conséquence visuelle : un drain naissant (δ ≈
        0.01) et un drain saturé (δ ≈ R₀−R_min) apparaissent identiques,
        donnant l'impression fallacieuse que les sprites ne pulsent pas.

        Avec un clim fixe basé sur la plage physique du champ, la
        couleur suit la valeur absolue : un δ petit est dim (noir/violet
        sombre), un δ proche de R₀−R_min sature au blanc chaud. Les
        masses pulsent en suivant l'évolution réelle de δ.
        """
        params = state.params
        if self._field_name == "chi":
            # χ ∈ [0, 1] — on inverse visuellement : un nœud "intact"
            # (χ≈1, pas drainé) est sombre, un nœud vidé (χ≈0) serait
            # blanc. Le clim naturel reste [0, 1] ; l'inversion, si
            # voulue, se ferait côté colormap.
            return (0.0, 1.0)
        if self._field_name == "R":
            # R ∈ [R_min, R₀] — la plage physique exacte.
            return (float(params.R_min), float(params.R0))
        # delta ∈ [0, R₀ − R_min] — clampé par la saturation R ≥ R_min.
        return (0.0, float(params.R0 - params.R_min))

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
