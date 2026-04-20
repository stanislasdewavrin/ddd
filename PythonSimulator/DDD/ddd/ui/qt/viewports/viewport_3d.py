"""Viewport 3D : iso-surfaces PyVista avec mise à jour à chaque frame.

PyVista / VTK permet d'afficher une grille 3D avec des iso-surfaces
(surfaces de niveau) qui révèlent la structure spatiale du puits de
déficit autour d'une source.

Stratégie de rafraîchissement :
    1. Au setup, on crée une pv.ImageData de la bonne taille et on
       stocke les valeurs scalaires sous un nom ("field").
    2. À chaque frame, on met à jour ``grid["field"]`` et on recalcule
       les iso-surfaces par ``grid.contour(...)``. Le contour est un
       nouveau mesh, qu'on remplace via remove_actor/add_mesh.
       Sur 41³ nœuds, cela tient largement dans 33 ms.

La rotation/zoom souris fonctionne nativement grâce à
:class:`pyvistaqt.QtInteractor`.

Pour les grilles non-cubiques (tetrahedral), on bascule en nuage de
points colorés (PolyData).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np
import pyvista as pv
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget,
)
from pyvistaqt import QtInteractor

from ddd.ui.qt.viewports.base import Viewport

if TYPE_CHECKING:
    from ddd.core import Simulator


class Viewport3D(Viewport):
    """Iso-surfaces 3D temps réel."""

    title = "3D"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        # --- Barre de contrôle (au-dessus du viewport) -------------
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Champ :"))
        self.field_combo = QComboBox()
        self.field_combo.addItems(["delta", "chi", "R"])
        self.field_combo.setCurrentText("delta")
        self.field_combo.currentTextChanged.connect(self._on_field_changed)
        controls.addWidget(self.field_combo)

        controls.addWidget(QLabel("Iso-surfaces :"))
        self.n_iso_slider = QSlider(Qt.Orientation.Horizontal)
        self.n_iso_slider.setRange(2, 12)
        self.n_iso_slider.setValue(5)
        self.n_iso_slider.setFixedWidth(120)
        self.n_iso_slider.valueChanged.connect(self._on_iso_changed)
        controls.addWidget(self.n_iso_slider)
        self.n_iso_label = QLabel("5")
        controls.addWidget(self.n_iso_label)

        controls.addWidget(QLabel("Opacité :"))
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(10, 100)
        self.opacity_slider.setValue(60)
        self.opacity_slider.setFixedWidth(120)
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)
        controls.addWidget(self.opacity_slider)
        controls.addStretch()

        # --- Viewport PyVista --------------------------------------
        self.plotter = QtInteractor(self)
        self.plotter.set_background("#1a1a1a", top="#2a2a2a")
        self.plotter.add_axes(interactive=False)

        # --- Layout principal --------------------------------------
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addLayout(controls)
        layout.addWidget(self.plotter.interactor)

        # État graphique
        self.image_data: Optional[pv.ImageData] = None
        self.point_cloud: Optional[pv.PolyData] = None
        self.actor = None
        self._field_name = "delta"
        self._n_iso = 5
        self._opacity = 0.6
        self._clim: Optional[tuple[float, float]] = None

    # ------------------------------------------------------------------
    # Setup / update
    # ------------------------------------------------------------------

    def setup(self, sim: "Simulator") -> None:
        """Crée la géométrie adaptée à la grille."""
        self.plotter.clear()
        self.plotter.add_axes(interactive=False)
        grid = sim.grid
        field = self._extract(sim.state)

        if field.ndim == 3:
            # Cas cubique 3D : ImageData régulière
            nx, ny, nz = field.shape
            self.image_data = pv.ImageData(
                dimensions=(nx, ny, nz),
                spacing=(1, 1, 1),
                origin=(0, 0, 0),
            )
            self.image_data["field"] = field.flatten(order="F")
            self.point_cloud = None
        else:
            # Graphe : nuage de points
            pos = grid.positions()
            self.point_cloud = pv.PolyData(pos)
            self.point_cloud["field"] = field.ravel()
            self.image_data = None

        self._clim = (float(field.min()), float(field.max()) + 1e-9)
        self._rebuild_actor()
        self.plotter.reset_camera()

    def update_frame(self, sim: "Simulator") -> None:
        """Met à jour les valeurs scalaires et recalcule les iso-surfaces."""
        field = self._extract(sim.state)

        # Ajuste dynamiquement les bornes de couleur
        fmin, fmax = float(field.min()), float(field.max()) + 1e-9
        # Lissage : on ne rétrécit pas brutalement, on laisse 5% de marge
        self._clim = (
            min(self._clim[0], fmin) if self._clim else fmin,
            max(self._clim[1], fmax) if self._clim else fmax,
        )

        if self.image_data is not None:
            self.image_data["field"] = field.flatten(order="F")
            self._rebuild_actor()
        elif self.point_cloud is not None:
            self.point_cloud["field"] = field.ravel()
            # Pour un nuage de points, pas besoin de rebuild : les
            # couleurs se mettent à jour automatiquement.
            self.plotter.render()

    # ------------------------------------------------------------------
    # Utilitaires
    # ------------------------------------------------------------------

    def _extract(self, state) -> np.ndarray:
        if self._field_name == "chi":
            return state.chi()
        if self._field_name == "R":
            return state.R
        return state.delta()

    def _rebuild_actor(self) -> None:
        """Remplace l'acteur iso-surface (le seul moyen sûr de mettre
        à jour la géométrie dérivée de la grille)."""
        if self.actor is not None:
            self.plotter.remove_actor(self.actor, render=False)
            self.actor = None

        if self.image_data is not None:
            field = self.image_data["field"]
            fmin, fmax = float(field.min()), float(field.max())
            if fmax - fmin < 1e-12:
                # Champ uniforme (début de simulation) : rien à afficher
                self.plotter.render()
                return
            # Iso-valeurs réparties entre le 60ᵉ percentile et le max
            # (cf. la vue Plotly) pour bien voir le pic central.
            q_lo = float(np.quantile(field, 0.60))
            q_hi = float(np.quantile(field, 0.999))
            if q_hi - q_lo < 1e-12:
                q_lo, q_hi = fmin, fmax
            iso_values = np.linspace(q_lo, q_hi, self._n_iso)
            contour = self.image_data.contour(isosurfaces=iso_values.tolist())
            if contour.n_points > 0:
                self.actor = self.plotter.add_mesh(
                    contour,
                    scalars="field",
                    cmap="viridis",
                    opacity=self._opacity,
                    show_scalar_bar=True,
                    scalar_bar_args={"title": self._field_name},
                    clim=self._clim,
                )
        elif self.point_cloud is not None:
            self.actor = self.plotter.add_mesh(
                self.point_cloud,
                scalars="field",
                cmap="viridis",
                point_size=5,
                render_points_as_spheres=True,
                clim=self._clim,
                scalar_bar_args={"title": self._field_name},
            )
        self.plotter.render()

    # ------------------------------------------------------------------
    # Callbacks des contrôles
    # ------------------------------------------------------------------

    def _on_field_changed(self, name: str) -> None:
        self._field_name = name
        self._clim = None  # force le recalcul
        # Le prochain update_frame() va reconstruire

    def _on_iso_changed(self, value: int) -> None:
        self._n_iso = int(value)
        self.n_iso_label.setText(str(value))

    def _on_opacity_changed(self, value: int) -> None:
        self._opacity = value / 100.0

    def closeEvent(self, event):
        """Libère les ressources VTK proprement."""
        self.plotter.close()
        super().closeEvent(event)
