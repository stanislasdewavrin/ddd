"""Vue 2D : tranche centrale du champ χ (ou δ, R, au choix).

Pour une grille 3D cubique, on affiche la tranche ``k = N/2``.
Pour une grille 2D cubique, on affiche directement.
Pour un graphe (tetrahedral), on projette sur le plan (x, y) par
interpolation d'un nuage de points.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from ddd.visualizers.base import Visualizer


class Slice2D(Visualizer):
    """Heatmap 2D d'une tranche centrale de la grille.

    Parameters
    ----------
    field_name : {"chi", "delta", "R"}, default "chi"
        Champ à visualiser.
    """

    name = "slice_2d"
    scale = "mesoscopic"
    dim = 2

    def __init__(self, field_name: str = "chi") -> None:
        if field_name not in ("chi", "delta", "R"):
            raise ValueError("field_name must be 'chi', 'delta' or 'R'.")
        self.field_name = field_name

    def _get_field(self, state) -> np.ndarray:
        if self.field_name == "chi":
            return state.chi()
        if self.field_name == "delta":
            return state.delta()
        return state.R

    def render(self, state, grid, scenario):
        field = self._get_field(state)

        # Cas cubique : tableau nD naturel
        if field.ndim == 2:
            z = field
        elif field.ndim == 3:
            k = field.shape[2] // 2
            z = field[:, :, k]
        else:
            # Graphe : on projette en regroupant par (x, y) arrondis
            pos = grid.positions()
            x = np.round(pos[:, 0]).astype(int)
            y = np.round(pos[:, 1]).astype(int)
            n = max(x.max(), y.max()) + 1
            z = np.full((n, n), np.nan)
            counts = np.zeros_like(z)
            for i in range(field.size):
                z_val = z[x[i], y[i]]
                f_val = field[i]
                if np.isnan(z_val):
                    z[x[i], y[i]] = f_val
                else:
                    z[x[i], y[i]] = z_val + f_val
                counts[x[i], y[i]] += 1
            mask = counts > 0
            z[mask] /= counts[mask]

        fig = go.Figure(
            data=go.Heatmap(
                z=z.T,  # convention : x horizontal, y vertical
                colorscale="Viridis",
                colorbar=dict(title=self.field_name),
            )
        )
        fig.update_layout(
            title=f"{self.field_name} — tranche centrale (tick={state.tick})",
            xaxis_title="x",
            yaxis_title="y",
            width=600,
            height=560,
            yaxis=dict(scaleanchor="x", scaleratio=1),
        )
        return fig
