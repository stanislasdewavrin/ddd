"""Vue mésoscopique : profil stationnaire et séries temporelles.

À l'échelle mésoscopique, on observe les structures persistantes
(§2.5) : profils stationnaires de χ, R_centre(t), drainage et clip
cumulés, etc. C'est essentiellement la reproduction du tableau 6a
du document.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ddd.visualizers.base import Visualizer


class Mesoscopic(Visualizer):
    """Évolution temporelle au centre + bilan global.

    Affiche en deux panneaux :
    1. R_centre(t) et somme des drainages cumulés
    2. R_total(t) et clip cumulé (perte par saturation)
    """

    name = "mesoscopic"
    scale = "mesoscopic"
    dim = 2

    def render(self, state, grid, scenario):
        # Le simulateur stocke ses diagnostics ailleurs ; on les récupère
        # via un attribut passé à l'instance par l'UI.
        diag = getattr(self, "_diagnostics", None)
        if diag is None:
            # Pas de diagnostics disponibles : on affiche juste l'état
            return self._fallback(state)

        ticks = np.array(diag["tick"])
        R_total = np.array(diag["R_total"])
        R_center = np.array(diag["R_center"])
        drained = np.cumsum(diag["drained_total"])
        clipped = np.cumsum(diag["clipped_total"])

        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=(
                "R au nœud central et drainage cumulé",
                "R total et clip cumulé (perte par saturation R_min)",
            ),
            vertical_spacing=0.18,
        )
        fig.add_trace(
            go.Scatter(x=ticks, y=R_center, name="R_centre", line=dict(color="royalblue")),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(x=ticks, y=drained, name="Σ drainage", line=dict(color="firebrick"), yaxis="y2"),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(x=ticks, y=R_total, name="R_total", line=dict(color="darkgreen")),
            row=2, col=1,
        )
        fig.add_trace(
            go.Scatter(x=ticks, y=clipped, name="Σ clip", line=dict(color="orange"), yaxis="y4"),
            row=2, col=1,
        )
        fig.update_layout(
            height=620, width=720,
            title=f"Mésoscopique : bilan tick par tick (tick={state.tick})",
            showlegend=True,
        )
        fig.update_xaxes(title_text="tick", row=2, col=1)
        return fig

    def _fallback(self, state):
        return go.Figure(layout=dict(title="Aucun diagnostic disponible"))
