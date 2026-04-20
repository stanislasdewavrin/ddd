"""Vue 3D : volume rendering / iso-surfaces du champ χ (ou δ).

Pour une grille 3D cubique, on utilise les iso-surfaces plotly —
visualisation rapide et interactive, idéale pour observer la
formation d'un puits de déficit autour d'une source.

Pour une grille tétraédrique, on affiche un nuage de points colorés.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from ddd.visualizers.base import Visualizer


class Volume3D(Visualizer):
    """Iso-surfaces 3D d'un champ choisi.

    Parameters
    ----------
    field_name : {"chi", "delta", "R"}, default "delta"
        Champ à visualiser. Pour observer le puits de trame autour
        d'une masse, δ est le plus parlant.
    n_surfaces : int, default 5
        Nombre d'iso-surfaces à afficher.
    opacity : float, default 0.6
    """

    name = "volume_3d"
    scale = "mesoscopic"
    dim = 3

    def __init__(
        self,
        field_name: str = "delta",
        n_surfaces: int = 5,
        opacity: float = 0.6,
    ) -> None:
        if field_name not in ("chi", "delta", "R"):
            raise ValueError("field_name must be 'chi', 'delta' or 'R'.")
        self.field_name = field_name
        self.n_surfaces = int(n_surfaces)
        self.opacity = float(opacity)

    def _get_field(self, state) -> np.ndarray:
        if self.field_name == "chi":
            return state.chi()
        if self.field_name == "delta":
            return state.delta()
        return state.R

    def render(self, state, grid, scenario):
        field = self._get_field(state)

        # Cas cubique 3D : iso-surface plotly
        if field.ndim == 3:
            nx, ny, nz = field.shape
            xs, ys, zs = np.meshgrid(
                np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"
            )
            fig = go.Figure(
                data=go.Isosurface(
                    x=xs.ravel(),
                    y=ys.ravel(),
                    z=zs.ravel(),
                    value=field.ravel(),
                    isomin=float(np.quantile(field, 0.60)),
                    isomax=float(np.quantile(field, 0.999)),
                    surface_count=self.n_surfaces,
                    opacity=self.opacity,
                    colorscale="Viridis",
                    colorbar=dict(title=self.field_name),
                )
            )
        # Cas 2D : on relève en 3D en utilisant le champ comme hauteur
        elif field.ndim == 2:
            fig = go.Figure(
                data=go.Surface(
                    z=field,
                    colorscale="Viridis",
                    colorbar=dict(title=self.field_name),
                )
            )
        # Cas graphe : nuage de points
        else:
            pos = grid.positions()
            fig = go.Figure(
                data=go.Scatter3d(
                    x=pos[:, 0],
                    y=pos[:, 1],
                    z=pos[:, 2],
                    mode="markers",
                    marker=dict(
                        size=2,
                        color=field,
                        colorscale="Viridis",
                        opacity=0.6,
                        colorbar=dict(title=self.field_name),
                    ),
                )
            )

        fig.update_layout(
            title=f"{self.field_name} — 3D (tick={state.tick})",
            width=700,
            height=620,
            scene=dict(
                xaxis_title="x", yaxis_title="y", zaxis_title="z",
                aspectmode="cube",
            ),
        )
        return fig
