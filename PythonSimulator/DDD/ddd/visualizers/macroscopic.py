"""Vue macroscopique : lois effectives continues.

À l'échelle macroscopique (§2.6), la trame discrète doit reproduire :

* un profil de déficit δ(r) ∼ A/r en 3D (§12) ;
* une correspondance faible χ(r) ≈ 1 − 2GM/(c²r) (§12.1) ;
* une déviation photonique Δθ ≈ 4GM/(c²b) (§15).

Ce visualizer trace le profil radial observé, superpose le
fit log-log (exposant attendu = −1 en 3D, cf. tableau §12.2), et
permet de comparer avec un modèle newtonien de référence si on
lui passe un second état.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from ddd.visualizers.base import Visualizer


class Macroscopic(Visualizer):
    """Profil radial de δ (ou χ) avec fit log-log et référence Newton.

    Parameters
    ----------
    field_name : {"delta", "chi"}, default "delta"
    n_bins : int, default 40
        Nombre de bins radiaux pour le moyennage azimutal.
    r_min_fit : float, default 2.0
        Distance minimale pour le fit log-log (éviter l'artefact de
        discrétisation au voisinage immédiat du centre — cf. §12.2).
    """

    name = "macroscopic"
    scale = "macroscopic"
    dim = 2

    def __init__(
        self,
        field_name: str = "delta",
        n_bins: int = 40,
        r_min_fit: float = 2.0,
    ) -> None:
        if field_name not in ("delta", "chi"):
            raise ValueError("field_name must be 'delta' or 'chi'.")
        self.field_name = field_name
        self.n_bins = int(n_bins)
        self.r_min_fit = float(r_min_fit)
        self._reference_state = None  # optionnel, posé par l'UI

    def _get_field(self, state) -> np.ndarray:
        return state.delta() if self.field_name == "delta" else state.chi()

    def _radial_profile(self, field: np.ndarray, grid) -> tuple[np.ndarray, np.ndarray]:
        """Moyenne le champ par coquilles radiales."""
        r = grid.radial_distance().ravel()
        f = field.ravel()
        r_max = r.max()
        bins = np.linspace(0.0, r_max, self.n_bins + 1)
        centers = 0.5 * (bins[:-1] + bins[1:])
        profile = np.full(self.n_bins, np.nan)
        for b in range(self.n_bins):
            mask = (r >= bins[b]) & (r < bins[b + 1])
            if mask.any():
                profile[b] = f[mask].mean()
        return centers, profile

    def render(self, state, grid, scenario):
        field = self._get_field(state)
        r, prof = self._radial_profile(field, grid)

        # Fit log-log pour le déficit (attendu : pente −1 en 3D)
        fit_text = ""
        if self.field_name == "delta":
            mask = (r >= self.r_min_fit) & np.isfinite(prof) & (prof > 0.0)
            if mask.sum() >= 3:
                slope, intercept = np.polyfit(
                    np.log(r[mask]), np.log(prof[mask]), 1
                )
                fit_text = f"pente log-log ≈ {slope:.3f} (attendu −1 en 3D)"
                # Droite d'ajustement pour visualisation
                r_fit = r[mask]
                prof_fit = np.exp(intercept) * r_fit ** slope

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=r, y=prof,
                mode="markers+lines",
                name=f"{self.field_name}(r) simulé",
                line=dict(color="royalblue"),
                marker=dict(size=5),
            )
        )
        if self.field_name == "delta" and fit_text:
            fig.add_trace(
                go.Scatter(
                    x=r_fit, y=prof_fit,
                    mode="lines",
                    name="fit A/r",
                    line=dict(color="firebrick", dash="dash"),
                )
            )

        # Référence Newton si disponible
        if self._reference_state is not None:
            ref = self._get_field(self._reference_state)
            r_ref, prof_ref = self._radial_profile(ref, grid)
            fig.add_trace(
                go.Scatter(
                    x=r_ref, y=prof_ref,
                    mode="lines",
                    name="référence Newton",
                    line=dict(color="green", dash="dot"),
                )
            )

        fig.update_layout(
            title=(
                f"Macroscopique : profil radial de {self.field_name} "
                f"(tick={state.tick}) — {fit_text}"
            ),
            xaxis_title="r (nœuds)",
            yaxis_title=self.field_name,
            xaxis_type="log",
            yaxis_type="log" if self.field_name == "delta" else "linear",
            width=700, height=520,
        )
        return fig
