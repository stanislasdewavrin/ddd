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
        self.edge_mesh: Optional[pv.PolyData] = None
        self.node_actor = None
        self.edge_actor = None
        self._field_name = "delta"
        self._point_size = 12
        self._clim: Optional[tuple] = None

    # ------------------------------------------------------------------
    # API viewport
    # ------------------------------------------------------------------

    def setup(self, sim: "Simulator") -> None:
        self.plotter.clear()
        self.plotter.add_axes(interactive=False)

        positions = np.asarray(sim.grid.positions(), dtype=np.float64)
        field = self._extract(sim.state).ravel().astype(np.float64)
        n = positions.shape[0]

        # Nuage de points (nœuds).
        # IMPORTANT : on déclare explicitement les cellules `verts` pour
        # que chaque point soit bien rendu comme un sommet indépendant.
        # Format PyVista : [1, i0, 1, i1, 1, i2, ...].
        verts = np.empty(2 * n, dtype=np.int64)
        verts[0::2] = 1
        verts[1::2] = np.arange(n, dtype=np.int64)

        self.node_mesh = pv.PolyData()
        self.node_mesh.points = positions
        self.node_mesh.verts = verts
        self.node_mesh["field"] = field

        # Amplitude colorimétrique : évite un clim dégénéré quand tout
        # le champ vaut zéro au premier frame.
        fmin, fmax = float(field.min()), float(field.max())
        if fmax - fmin < 1e-12:
            fmax = fmin + 1e-6
        self._clim = (fmin, fmax)

        # On rend les nœuds comme de PETITS CERCLES PLATS (pas des sphères
        # 3D). Deux raisons :
        #   1) avec un cmap « viridis » sur fond sombre, le côté ombré d'une
        #      sphère à δ≈0 devient quasi noir → on ne voit plus rien.
        #   2) un cercle plat coloré directement par le cmap (lighting=False,
        #      ambient=1) reste visible même au minimum du colormap.
        # La combinaison render_points_as_spheres=True + lighting=False donne
        # un joli disque rond, contrairement à render_points_as_spheres=False
        # qui produit des carrés pixelisés dans VTK.
        self.node_actor = self.plotter.add_mesh(
            self.node_mesh,
            style="points",                 # force le rendu en points
            scalars="field",
            cmap="plasma",                  # plus lisible sur fond sombre
            point_size=self._point_size,
            render_points_as_spheres=True,
            lighting=False,                 # couleur cmap directe, sans ombre
            ambient=1.0,
            diffuse=0.0,
            specular=0.0,
            clim=self._clim,
            scalar_bar_args={"title": self._field_name},
        )

        # Arêtes (lignes)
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

        # Masquer les arêtes par défaut si le graphe est trop dense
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

        # Cadre de la boîte englobante pour toujours voir OÙ on regarde,
        # même si les points sont très petits ou très sombres.
        try:
            outline = pv.PolyData(positions).outline()
            self.plotter.add_mesh(outline, color="#555555", line_width=1)
        except Exception:
            pass

        # Calibre la caméra et les plans de clipping sur le bbox complet.
        # `reset_camera` seul ne suffit pas : si le widget n'est pas encore
        # mappé à l'écran, les plans de clipping restent par défaut et
        # peuvent rogner tous les points. On force donc les deux.
        self.plotter.reset_camera()
        try:
            self.plotter.reset_camera_clipping_range()
        except Exception:
            pass
        self.plotter.render()

    def update_frame(self, sim: "Simulator") -> None:
        if self.node_mesh is None:
            self.setup(sim)
            return

        field = self._extract(sim.state).ravel()
        if self.node_mesh.n_points != field.size:
            self.setup(sim)
            return

        self.node_mesh["field"] = field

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

        self.plotter.render()

    # ------------------------------------------------------------------
    # Callbacks des contrôles
    # ------------------------------------------------------------------

    def _on_field_changed(self, name: str) -> None:
        self._field_name = name
        self._clim = None
        self.node_mesh = None  # force un setup complet au prochain update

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

    def _on_point_size_changed(self, value: int) -> None:
        self._point_size = int(value)
        if self.node_actor is not None:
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

    def closeEvent(self, event):
        self.plotter.close()
        super().closeEvent(event)
