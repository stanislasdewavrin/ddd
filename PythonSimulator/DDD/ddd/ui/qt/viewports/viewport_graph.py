"""Viewport "graphe" — nœuds + liens, échelle micro.

Objectif
--------
À l'échelle **microscopique**, on veut voir la structure sous-jacente :
les nœuds comme sphères et les voisinages comme lignes. Les nœuds sont
colorés par la valeur locale du champ (δ, χ ou R). Les arêtes sont
grises pour rester lisibles.

Rendu
-----
* Nœuds : nuage de points ``pv.PolyData`` avec ``render_points_as_spheres``.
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

        # Fondu à l'équilibre : les nœuds où |δ| ≈ 0 deviennent presque
        # transparents, ce qui permet de voir à travers les couches visibles
        # vers les phénomènes internes (ondes, vortex, défauts…).
        self.fade_eq = QCheckBox("Fondu à l'équilibre")
        self.fade_eq.setChecked(False)
        self.fade_eq.setToolTip(
            "Atténue l'opacité des nœuds proches de R = R₀ pour voir "
            "à travers le volume."
        )
        self.fade_eq.toggled.connect(self._on_fade_toggled)
        controls.addWidget(self.fade_eq)

        controls.addWidget(QLabel("Taille des nœuds :"))
        self.point_slider = QSlider(Qt.Orientation.Horizontal)
        self.point_slider.setRange(2, 30)
        self.point_slider.setValue(12)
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
        self._node_render_mode: str = "glyph"            # "glyph" ou "points"
        self.edge_mesh: Optional[pv.PolyData] = None
        self.node_actor = None
        self.edge_actor = None
        self._field_name = "delta"
        self._point_size = 12
        self._clim: Optional[tuple] = None
        self._fade_at_equilibrium = False
        self._last_state = None  # référence pour recalculer l'alpha au toggle

    # ------------------------------------------------------------------
    # API viewport
    # ------------------------------------------------------------------

    def setup(self, sim: "Simulator") -> None:
        self.plotter.clear()
        self.plotter.add_axes(interactive=False)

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
        # 2) Nœuds en POINT SPRITES VTK (render_points_as_spheres)
        # -------------------------------------------------------------
        # Rendu le plus performant : 1 GL_POINT par nœud, le shader VTK
        # dessine un disque sphère-shadé. Respecte point_size en PIXELS,
        # donc la taille à l'écran ne dépend pas de la densité du graphe.
        # IMPORTANT : laisser le lighting par défaut (le shader impostor
        # a besoin des normales Phong pour dessiner la bosse sphérique).
        source = pv.PolyData(positions)
        # Cellules VTK_VERTEX explicites : une par nœud, format
        # [1, i0, 1, i1, ...]. PyVista est censé les créer
        # automatiquement via ``pv.PolyData(positions)``, mais selon
        # la version de VTK et la régularité de la grille (cubic 3D,
        # notamment), elles peuvent manquer — et sans cellules,
        # ``style="points"`` ne rend RIEN, même si les scalaires sont
        # présents. Ce garde-fou évite le bug "la boîte s'affiche mais
        # pas les nœuds".
        if source.n_cells != n:
            verts = np.empty(2 * n, dtype=np.int64)
            verts[0::2] = 1
            verts[1::2] = np.arange(n, dtype=np.int64)
            source.verts = verts
        source["field"] = field
        self._node_source = source
        self.node_mesh = source

        # Arguments de base pour le rendu des nœuds.
        mesh_kwargs = dict(
            style="points",
            scalars="field",
            cmap="cool",
            point_size=self._point_size,
            render_points_as_spheres=True,
            clim=self._clim,
            show_scalar_bar=True,
            scalar_bar_args={"title": self._field_name},
        )

        # Opacité par nœud uniquement quand le fondu à l'équilibre est
        # activé. Sinon on laisse l'opacité globale à 1 : PyVista normalise
        # un tableau d'alpha homogène par (v - min)/(max - min), ce qui
        # donne NaN si tous les alphas valent 1.0 et rend les nœuds
        # invisibles. On évite ce piège en n'injectant le tableau alpha
        # que quand il y a vraiment une variation utile.
        if self._fade_at_equilibrium:
            source["alpha"] = self._compute_alpha(sim.state, n)
            mesh_kwargs["opacity"] = "alpha"
            mesh_kwargs["use_transparency"] = False

        self.node_actor = self.plotter.add_mesh(self.node_mesh, **mesh_kwargs)
        self._node_render_mode = "points"

        # Depth peeling : rend correctement l'ordre Z des nœuds
        # semi-transparents (sinon artefacts de blending aléatoires).
        if self._fade_at_equilibrium:
            try:
                self.plotter.enable_depth_peeling(number_of_peels=4)
            except Exception:
                pass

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
        print(
            f"[ViewportGraph] n_nodes={n} n_cells={source.n_cells} "
            f"n_edges={len(i_edges)} mode={self._node_render_mode} "
            f"field=[{fmin:.3g}, {fmax:.3g}] bbox_diag={bbox_diag:.3g} "
            f"fade={self._fade_at_equilibrium}"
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

        # Mise à jour du champ scalaire sur le mesh des nœuds.
        self._node_source["field"] = field
        # Alpha par nœud : on ne met à jour l'array que si le fondu est
        # actif (sinon on n'a pas passé opacity="alpha" à add_mesh et
        # toucher à l'array ne sert à rien).
        if self._fade_at_equilibrium:
            alpha = self._compute_alpha(sim.state, self._node_source.n_points)
            self._node_source["alpha"] = alpha
        else:
            alpha = None

        if self._node_render_mode == "glyph":
            # En mode glyph, chaque nœud source est dupliqué sur les
            # sommets d'une sphère. On réplique le scalaire du nœud
            # source sur tous les sommets de sa sphère.
            n_per_glyph = self.node_mesh.n_points // self._node_source.n_points
            self.node_mesh["field"] = np.repeat(field, n_per_glyph)
            if alpha is not None:
                self.node_mesh["alpha"] = np.repeat(alpha, n_per_glyph)
        else:
            self.node_mesh["field"] = field
            if alpha is not None:
                self.node_mesh["alpha"] = alpha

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

    def _on_fade_toggled(self, checked: bool) -> None:
        """Active/désactive le fondu à l'équilibre.

        L'opacité par-nœud n'est attachée au mesh qu'à la création de
        l'actor (passée via ``opacity="alpha"``). On ne peut pas
        simplement l'activer/désactiver sur un actor existant — on force
        donc un rebuild complet au prochain :meth:`update_frame` en
        invalidant le mesh courant.
        """
        self._fade_at_equilibrium = checked

        # Active/désactive le depth peeling pour un bon z-ordering
        # des points semi-transparents.
        try:
            if checked:
                self.plotter.enable_depth_peeling(number_of_peels=4)
            else:
                self.plotter.disable_depth_peeling()
        except Exception:
            pass

        # Force un setup complet au prochain update_frame : on a besoin
        # de recréer l'actor avec (ou sans) le paramètre opacity="alpha".
        self.node_mesh = None
        self._node_source = None
        self.plotter.render()

    def _on_point_size_changed(self, value: int) -> None:
        self._point_size = int(value)
        # En mode glyph, la taille est bakée dans la géométrie des sphères :
        # on force un rebuild complet au prochain update_frame. En mode
        # points plats, on peut re-seter la taille directement.
        if self._node_render_mode == "glyph":
            self.node_mesh = None
            self._node_source = None
        elif self.node_actor is not None:
            try:
                self.node_actor.GetProperty().SetPointSize(self._point_size)
                self.plotter.render()
            except Exception:
                pass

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
        """Opacité par nœud.

        Si le fondu à l'équilibre est désactivé, renvoie un tableau de 1.
        Sinon, utilise ``|δ| = |R - R₀|`` comme indicateur d'activité :
        un nœud au repos (δ ≈ 0) devient presque transparent, laissant
        voir à travers lui les phénomènes internes. La transformation
        est une racine carrée (γ = 0.5) pour mettre en valeur les
        petites déviations sans écraser les grandes.

        Parameters
        ----------
        state:
            État courant du simulateur.
        n:
            Nombre de nœuds attendus (sécurité).
        """
        if not self._fade_at_equilibrium:
            return np.ones(n, dtype=np.float64)

        try:
            delta = np.asarray(state.delta(), dtype=np.float64).ravel()
        except Exception:
            return np.ones(n, dtype=np.float64)

        if delta.size != n:
            return np.ones(n, dtype=np.float64)

        dev = np.abs(delta)
        dev_max = float(dev.max())
        if dev_max < 1e-12:
            # Tout le champ est à l'équilibre : on laisse faiblement visible.
            return np.full(n, 0.05, dtype=np.float64)

        # γ = 0.5 : √ rehausse les faibles déviations.
        alpha = np.sqrt(dev / dev_max)
        # Plancher à 3 % pour ne pas faire disparaître complètement
        # le "fond" du graphe.
        return np.clip(alpha, 0.03, 1.0)

    def closeEvent(self, event):
        self.plotter.close()
        super().closeEvent(event)
