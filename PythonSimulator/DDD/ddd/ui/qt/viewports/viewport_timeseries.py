"""Viewport séries temporelles : R_centre(t), R_total(t), drainage cumulé.

Reproduit le tableau 6a du §5.1 — vue idéale pour tester les invariants
de conservation en direct.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtWidgets import QVBoxLayout, QWidget

from ddd.ui.qt.viewports.base import Viewport

if TYPE_CHECKING:
    from ddd.core import Simulator


class ViewportTimeseries(Viewport):
    """Séries temporelles R_centre, R_total, drainage et clip cumulés."""

    title = "Séries temporelles"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self.figure = Figure(figsize=(5, 5), facecolor="#1a1a1a")
        self.canvas = FigureCanvasQTAgg(self.figure)
        # Deux axes à positions fixes : évite la dérive de layout à
        # chaque reconstruction de la grille.
        self.ax_top = self.figure.add_axes((0.12, 0.56, 0.84, 0.36))
        self.ax_bot = self.figure.add_axes((0.12, 0.10, 0.84, 0.36))

        for ax in (self.ax_top, self.ax_bot):
            ax.set_facecolor("#1a1a1a")
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_color("white")
            ax.grid(True, color="#333", linestyle="--", linewidth=0.5)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addWidget(self.canvas)

        self.l_center = None
        self.l_total = None
        self.l_drained = None
        self.l_clipped = None

    # ------------------------------------------------------------------
    # API viewport
    # ------------------------------------------------------------------

    def setup(self, sim: "Simulator") -> None:
        self.ax_top.clear()
        self.ax_bot.clear()
        for ax in (self.ax_top, self.ax_bot):
            ax.set_facecolor("#1a1a1a")
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_color("white")
            ax.grid(True, color="#333", linestyle="--", linewidth=0.5)

        self.l_center, = self.ax_top.plot([], [], color="#4a9eff", label="R_centre")
        self.l_drained, = self.ax_top.plot(
            [], [], color="#ff6b6b", label="Σ drainage", linestyle="--"
        )
        self.ax_top.set_title("Réserve au nœud central + drainage cumulé", color="white")
        self.ax_top.legend(facecolor="#1a1a1a", edgecolor="white", labelcolor="white")

        self.l_total, = self.ax_bot.plot([], [], color="#50c878", label="R_total")
        self.l_clipped, = self.ax_bot.plot(
            [], [], color="#ffa500", label="Σ clip", linestyle="--"
        )
        self.ax_bot.set_title(
            "Conservation globale + perte par saturation R_min", color="white"
        )
        self.ax_bot.set_xlabel("tick", color="white")
        self.ax_bot.legend(facecolor="#1a1a1a", edgecolor="white", labelcolor="white")

        # Pas de `tight_layout` : positions fixées dans `__init__`.
        self.canvas.draw_idle()

    def update_frame(self, sim: "Simulator") -> None:
        if self.l_center is None:
            self.setup(sim)
        d = sim.diagnostics
        ticks = np.array(d.ticks)
        if ticks.size == 0:
            return
        R_center = np.array(d.R_center)
        R_total = np.array(d.R_total)
        drained = np.cumsum(d.drained_total)
        clipped = np.cumsum(d.clipped_total)

        self.l_center.set_data(ticks, R_center)
        self.l_drained.set_data(ticks, drained)
        self.l_total.set_data(ticks, R_total)
        self.l_clipped.set_data(ticks, clipped)

        self.ax_top.relim()
        self.ax_top.autoscale_view()
        self.ax_bot.relim()
        self.ax_bot.autoscale_view()
        self.canvas.draw_idle()
