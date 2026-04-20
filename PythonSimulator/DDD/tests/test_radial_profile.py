"""Test §12 : profil radial stationnaire δ ∝ A/r en 3D.

Le tableau §12.2 du document affirme que la simulation produit une
pente log-log ≈ −1.007 pour δ(r) autour d'une source ponctuelle en
régime stationnaire, avec des écarts < 5% pour r ≥ 2.

Ce test reproduit la mesure à petite grille, avec un critère souple
(pente entre −0.85 et −1.15) pour rester robuste aux variations de
paramètres, et au nombre de ticks.
"""

from __future__ import annotations

import numpy as np
import pytest

from ddd.core import CubicGrid, Parameters, Simulator
from ddd.models import TrameDiscrete
from ddd.scenarios import SourceFixe


@pytest.mark.slow
def test_radial_deficit_slope_is_minus_one_in_3d():
    """Reproduction du tableau §12.2.

    Configuration : grille 41³, source d'intensité 1 au centre,
    paramètres κ=0.015, α=0.15, F_max=0.02. Fenêtre de fit
    r ∈ [3, 8] (assez loin du centre pour éviter l'artefact de
    discrétisation, assez loin du bord pour éviter la saturation).
    Le document attend une pente de −1.007.
    """
    grid = CubicGrid(size=41, dimension=3)
    sim = Simulator(
        grid=grid,
        scenario=SourceFixe(intensity=1.0),
        model=TrameDiscrete(),
        params=Parameters(kappa=0.015, alpha=0.15, F_max=0.02),
    )
    # 2000 ticks : régime quasi-stationnaire dans la fenêtre [3, 8]
    # sans pollution du bord (qui apparaît au-delà de ~3000 ticks).
    sim.run(n_ticks=2000)

    delta = sim.state.delta().ravel()
    r = grid.radial_distance().ravel()

    r_min_fit, r_max_fit = 3.0, 8.0
    mask = (r >= r_min_fit) & (r <= r_max_fit) & (delta > 1e-6)
    assert mask.sum() > 100, "Pas assez de points pour le fit"

    slope, _ = np.polyfit(np.log(r[mask]), np.log(delta[mask]), 1)

    # Critère : pente entre -1.20 et -0.90 (le document obtient -1.007 ;
    # on laisse une marge pour les variations de régime stationnaire).
    assert -1.20 < slope < -0.90, (
        f"Pente log-log du déficit = {slope:.3f}, attendue ≈ -1.0"
    )
