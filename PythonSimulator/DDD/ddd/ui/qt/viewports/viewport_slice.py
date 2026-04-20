"""Viewport 2D : tranche centrale du champ (heatmap matplotlib).

Matplotlib est embarqué dans Qt via ``FigureCanvasQTAgg``. Pour un
rafraîchissement fluide, on garde un seul ``AxesImage`` que l'on met
à jour via ``set_data`` plutôt que de redessiner toute la figure.

Layout
------
La figure utilise **deux axes à positions fixes** :

* ``self.ax``  : la heatmap, centrée dans l'espace disponible ;
* ``self.cax`` : une barre de couleur ancrée à droite de la fenêtre.

On n'appelle **jamais** ``tight_layout()`` ni ``colorbar(ax=self.ax)``
(qui redimensionne implicitement ``self.ax``). Cela évite le bug de
"viewport qui rétrécit à chaque reconstruction de la grille".
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ddd.ui.qt.viewports.base import Viewport

if TYPE_CHECKING:
    from ddd.core import Simulator


# Positions fixes des axes (coordonnées normalisées figure) :
#   [left, bottom, width, height]
# La heatmap occupe ~70 % de la largeur, centrée horizontalement ;
# la barre de couleur est ancrée à droite.
_AX_POS = (0.12, 0.10, 0.68, 0.82)    # heatmap centrée
_CAX_POS = (0.86, 0.10, 0.035, 0.82)  # colorbar ancrée à droite


class ViewportSlice(Viewport):
    """Tranche 2D (heatmap) du champ sélectionné."""

    title = "Tranche 2D"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        # ----- Contrôles -----
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Champ :"))
        self.field_combo = QComboBox()
        self.field_combo.addItems(["chi", "delta", "R"])
        self.field_combo.setCurrentText("chi")
        self.field_combo.currentTextChanged.connect(self._on_field_changed)
        controls.addWidget(self.field_combo)
        controls.addStretch()

        # ----- Figure Matplotlib -----
        self.figure = Figure(figsize=(5, 5), facecolor="#1a1a1a")
        self.canvas = FigureCanvasQTAgg(self.figure)

        # On crée les deux axes UNE SEULE FOIS, à des positions fixes.
        # Toutes les reconstructions ultérieures se contentent de les
        # vider (`clear`) puis de redessiner leur contenu. Cela évite que
        # l'axe principal soit « rogné » à chaque appel à `colorbar()`.
        self.ax = self.figure.add_axes(_AX_POS)
        self.cax = self.figure.add_axes(_CAX_POS)
        self._style_axes()

        # ----- Layout -----
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addLayout(controls)
        layout.addWidget(self.canvas)

        self.image = None
        self.cbar = None
        self._field_name = "chi"

    # ------------------------------------------------------------------
    # API viewport
    # ------------------------------------------------------------------

    def setup(self, sim: "Simulator") -> None:
        # Vide les deux axes sans les détruire (préserve leur position
        # fixe). On ne recrée JAMAIS les axes après __init__.
        self.ax.clear()
        self.cax.clear()
        # Réaffirme les positions au cas où un backend les aurait
        # réajustées entre-temps.
        self.ax.set_position(_AX_POS)
        self.cax.set_position(_CAX_POS)
        self._style_axes()

        data = self._slice(sim)
        self.image = self.ax.imshow(
            data.T, origin="lower", cmap="viridis",
            interpolation="nearest", aspect="equal",
        )
        # Colorbar dessinée dans l'axe dédié (cax), PAS avec ax=self.ax,
        # sinon Matplotlib redimensionne self.ax pour faire la place.
        self.cbar = self.figure.colorbar(self.image, cax=self.cax)
        self.cbar.ax.tick_params(colors="white")
        self.cbar.outline.set_edgecolor("white")

        self.ax.set_title(
            f"{self._field_name} — tranche centrale", color="white"
        )
        self.ax.set_xlabel("x", color="white")
        self.ax.set_ylabel("y", color="white")
        self.canvas.draw_idle()

    def update_frame(self, sim: "Simulator") -> None:
        data = self._slice(sim)
        if self.image is None:
            self.setup(sim)
            return
        # Vérifie la compatibilité de forme (la grille a pu changer)
        if self.image.get_array().shape != data.T.shape:
            self.setup(sim)
            return
        self.image.set_data(data.T)
        # Recalibre dynamiquement les bornes de couleur
        vmin, vmax = float(data.min()), float(data.max())
        if vmax - vmin < 1e-12:
            vmax = vmin + 1e-12
        self.image.set_clim(vmin, vmax)
        self.ax.set_title(
            f"{self._field_name} — tranche (tick={sim.state.tick})",
            color="white",
        )
        self.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Utilitaires
    # ------------------------------------------------------------------

    def _style_axes(self) -> None:
        """Applique le thème sombre aux deux axes après un clear."""
        self.ax.set_facecolor("#1a1a1a")
        self.ax.tick_params(colors="white")
        for spine in self.ax.spines.values():
            spine.set_color("white")
        self.cax.set_facecolor("#1a1a1a")
        self.cax.tick_params(colors="white")
        for spine in self.cax.spines.values():
            spine.set_color("white")

    def _slice(self, sim) -> np.ndarray:
        state = sim.state
        if self._field_name == "chi":
            f = state.chi()
        elif self._field_name == "R":
            f = state.R
        else:
            f = state.delta()
        if f.ndim == 2:
            return f
        if f.ndim == 3:
            k = f.shape[2] // 2
            return f[:, :, k]
        # Graphe : projection grossière par arrondi des positions
        pos = sim.grid.positions()
        x = np.round(pos[:, 0]).astype(int)
        y = np.round(pos[:, 1]).astype(int)
        n = int(max(x.max(), y.max())) + 1
        img = np.zeros((n, n))
        cnt = np.zeros((n, n))
        np.add.at(img, (x, y), f.ravel())
        np.add.at(cnt, (x, y), 1)
        mask = cnt > 0
        img[mask] /= cnt[mask]
        return img

    def _on_field_changed(self, name: str) -> None:
        self._field_name = name
        # On remet à zéro pour forcer un redraw complet au prochain tick
        self.image = None
