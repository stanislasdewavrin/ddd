"""Vue microscopique : nœuds individuels et flux locaux par tick.

À cette échelle, on s'intéresse aux règles élémentaires (§10.3) :
on affiche un agrandissement d'une petite région autour d'un point
d'intérêt (par défaut, le centre), et on superpose des flèches
indiquant l'amplitude et le signe des flux F_{i→j} sortants.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from ddd.visualizers.base import Visualizer


class Microscopic(Visualizer):
    """Zoom local : nœuds + flèches de flux par arête.

    Parameters
    ----------
    window : int, default 7
        Demi-côté de la fenêtre carrée affichée autour du centre.
    """

    name = "microscopic"
    scale = "microscopic"
    dim = 2

    def __init__(self, window: int = 7) -> None:
        self.window = int(window)

    def render(self, state, grid, scenario):
        chi = state.chi()
        delta = state.delta()
        params = state.params

        # On se restreint à une tranche 2D (centre en z pour la 3D)
        if chi.ndim == 3:
            k = chi.shape[2] // 2
            chi2d = chi[:, :, k]
            delta2d = delta[:, :, k]
        elif chi.ndim == 2:
            chi2d = chi
            delta2d = delta
        else:
            # Graphe : on dessine simplement les nœuds en 2D
            pos = grid.positions()
            return go.Figure(
                data=go.Scatter(
                    x=pos[:, 0], y=pos[:, 1],
                    mode="markers",
                    marker=dict(size=4, color=chi, colorscale="Viridis"),
                ),
                layout=dict(
                    title="Microscopique (graphe)",
                    width=600, height=560,
                ),
            )

        nx, ny = chi2d.shape
        cx, cy = nx // 2, ny // 2
        w = self.window
        x0, x1 = max(0, cx - w), min(nx, cx + w + 1)
        y0, y1 = max(0, cy - w), min(ny, cy + w + 1)

        # Flèches de flux sortantes par arête (4 voisins)
        # F_{i→j} = min(F_max, α · max(0, δ_i − δ_j))
        arrows_x = []
        arrows_y = []
        arrows_u = []
        arrows_v = []
        for i in range(x0, x1):
            for j in range(y0, y1):
                d_ij = delta2d[i, j]
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ni, nj = i + di, j + dj
                    if 0 <= ni < nx and 0 <= nj < ny:
                        flow = min(
                            params.F_max,
                            params.alpha * max(0.0, d_ij - delta2d[ni, nj]),
                        )
                        if flow > 1e-9:
                            arrows_x.append(i)
                            arrows_y.append(j)
                            arrows_u.append(di * flow)
                            arrows_v.append(dj * flow)

        # Heatmap de fond : χ
        fig = go.Figure()
        fig.add_trace(
            go.Heatmap(
                z=chi2d[x0:x1, y0:y1].T,
                x=np.arange(x0, x1),
                y=np.arange(y0, y1),
                colorscale="Viridis",
                colorbar=dict(title="χ"),
            )
        )
        # Flèches : chaque flux est un segment annoté
        # plotly n'a pas de quiver natif simple — on dessine des
        # segments avec scatter mode="lines".
        if arrows_x:
            arrow_scale = 5.0  # facteur d'amplification visuelle
            line_x, line_y = [], []
            for x, y, u, v in zip(arrows_x, arrows_y, arrows_u, arrows_v):
                line_x += [x, x + arrow_scale * u, None]
                line_y += [y, y + arrow_scale * v, None]
            fig.add_trace(
                go.Scatter(
                    x=line_x, y=line_y,
                    mode="lines",
                    line=dict(color="white", width=1.5),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        fig.update_layout(
            title=f"Microscopique : χ + flux F (tick={state.tick})",
            xaxis_title="i",
            yaxis_title="j",
            width=600, height=560,
            yaxis=dict(scaleanchor="x", scaleratio=1),
        )
        return fig
