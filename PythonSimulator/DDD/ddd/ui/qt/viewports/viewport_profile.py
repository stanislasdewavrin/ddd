"""Viewport profil radial : δ(r) ou χ(r) avec fit log-log temps réel.

Utile pour observer en direct l'émergence du profil 1/r prédit par
la théorie (§12). On affiche la courbe simulée + la droite de fit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ddd.ui.qt.viewports.base import Viewport

if TYPE_CHECKING:
    from ddd.core import Simulator


class ViewportProfile(Viewport):
    """Profil radial moyen + fit log-log (échelle macroscopique)."""

    title = "Profil radial"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Champ :"))
        self.field_combo = QComboBox()
        self.field_combo.addItems(["delta", "chi"])
        self.field_combo.currentTextChanged.connect(self._on_field_changed)
        controls.addWidget(self.field_combo)
        controls.addStretch()

        self.figure = Figure(figsize=(5, 4), facecolor="#1a1a1a")
        self.canvas = FigureCanvasQTAgg(self.figure)
        # Axe à position fixe (évite que `tight_layout` ou des clears
        # successifs rognent progressivement la zone de tracé).
        self.ax = self.figure.add_axes((0.12, 0.14, 0.82, 0.76))
        self._style_axes()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addLayout(controls)
        layout.addWidget(self.canvas)

        self.line_data = None
        self.line_fit = None
        self._field_name = "delta"
        self._n_bins = 40
        self._r_max = 0.0

    # ------------------------------------------------------------------
    # API viewport
    # ------------------------------------------------------------------

    def setup(self, sim: "Simulator") -> None:
        self.ax.clear()
        self._style_axes()
        self.line_data, = self.ax.plot(
            [], [], "o-", color="#4a9eff", markersize=4,
            label=f"{self._field_name}(r)",
        )
        self.line_fit, = self.ax.plot(
            [], [], "--", color="#ff6b6b", label="fit A/r",
        )
        self.ax.set_xlabel("r (nœuds)", color="white")
        self.ax.set_ylabel(self._field_name, color="white")
        # X en log (r > 0 toujours). Y en **symlog** pour δ : matplotlib
        # autoscale_view lève `ValueError: Data has no positive values`
        # sur une échelle log pure quand δ vaut 0 partout (tick 0, avant
        # que la source ait injecté quoi que ce soit). Symlog est linéaire
        # autour de 0 et logarithmique au-delà — visuellement équivalent
        # à log pour les valeurs physiques d'intérêt (δ ≫ linthresh).
        self.ax.set_xscale("log")
        if self._field_name == "delta":
            self.ax.set_yscale("symlog", linthresh=1e-8)
        else:
            self.ax.set_yscale("linear")
        self.ax.legend(facecolor="#1a1a1a", edgecolor="white", labelcolor="white")

        # Garde le rayon max pour fixer une fois pour toutes l'échelle
        self._r_max = float(sim.grid.radial_distance().max())
        # Pas de `tight_layout` : la position de l'axe est fixée une
        # fois pour toutes dans `__init__`, ce qui évite qu'elle
        # rétrécisse à chaque reconstruction de la grille.
        self.canvas.draw_idle()

    def update_frame(self, sim: "Simulator") -> None:
        if self.line_data is None:
            self.setup(sim)
        field = self._extract(sim.state).ravel()
        r = sim.grid.radial_distance().ravel()
        r_max = r.max()
        bins = np.linspace(0.0, r_max, self._n_bins + 1)
        centers = 0.5 * (bins[:-1] + bins[1:])
        prof = np.full(self._n_bins, np.nan)
        for b in range(self._n_bins):
            mask = (r >= bins[b]) & (r < bins[b + 1])
            if mask.any():
                prof[b] = field[mask].mean()

        # Mise à jour des données (rapide, pas de re-création d'objets)
        self.line_data.set_data(centers, prof)

        # Fit log-log dans une fenêtre intermédiaire
        title = f"Profil radial de {self._field_name} (tick={sim.state.tick})"
        if self._field_name == "delta":
            r_lo, r_hi = 2.0, 0.4 * r_max
            mask = (centers >= r_lo) & (centers <= r_hi) & (prof > 1e-9) & np.isfinite(prof)
            if mask.sum() >= 3:
                slope, intercept = np.polyfit(
                    np.log(centers[mask]), np.log(prof[mask]), 1
                )
                fit_x = centers[mask]
                fit_y = np.exp(intercept) * fit_x ** slope
                self.line_fit.set_data(fit_x, fit_y)
                title += f"  —  pente log-log ≈ {slope:.3f} (attendu −1)"
            else:
                self.line_fit.set_data([], [])
        else:
            self.line_fit.set_data([], [])

        self.ax.set_title(title, color="white")
        # Recalcule les limites
        self.ax.relim()
        self.ax.autoscale_view()
        self.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Utilitaires
    # ------------------------------------------------------------------

    def _extract(self, state):
        return state.delta() if self._field_name == "delta" else state.chi()

    def _on_field_changed(self, name: str) -> None:
        self._field_name = name
        self.line_data = None  # force setup au prochain frame

    def _style_axes(self) -> None:
        self.ax.set_facecolor("#1a1a1a")
        self.ax.tick_params(colors="white")
        for spine in self.ax.spines.values():
            spine.set_color("white")
        self.ax.grid(True, color="#333", linestyle="--", linewidth=0.5)
