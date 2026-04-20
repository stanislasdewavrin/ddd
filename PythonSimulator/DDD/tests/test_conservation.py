"""Test §5.1 : le flux de redistribution est exactement zero-sum.

Cet invariant est structurel : pour toute distribution δ, la somme
sur la grille de ``grid.compute_net_flux(delta, α, F_max)`` doit être
exactement nulle à la précision machine (≈ 10⁻¹⁵).

On vérifie aussi que, hors clip et hors drainage, la somme totale
de R reste exactement conservée tick par tick.
"""

from __future__ import annotations

import numpy as np
import pytest

from ddd.core import CubicGrid, RandomGrid, TetrahedralGrid, Parameters
from ddd.core.rules import mono_flux, net_flux


# ----------------------------------------------------------------------
# Flux zero-sum sur une distribution quelconque
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "grid",
    [
        CubicGrid(size=11, dimension=2),
        CubicGrid(size=9, dimension=3),
        TetrahedralGrid(size=5),
    ],
)
def test_net_flux_is_zero_sum(grid):
    rng = np.random.default_rng(42)
    # Distribution aléatoire de δ ∈ [0, 1]
    delta = rng.uniform(0.0, 1.0, size=grid.native_shape).astype(np.float64)
    params = Parameters()

    net = net_flux(delta, grid, params)

    # La somme doit être exactement nulle (précision machine).
    assert abs(net.sum()) < 1e-12, f"Σ net_flux = {net.sum():.2e}"


# ----------------------------------------------------------------------
# Flux mono-transfert (§17) aussi zero-sum par construction
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "grid",
    [
        CubicGrid(size=11, dimension=2),
        CubicGrid(size=9, dimension=3),
        TetrahedralGrid(size=5),
        RandomGrid(size=5, seed=7),
    ],
)
def test_mono_flux_is_zero_sum(grid):
    """La règle mono-transfert §17 est exactement conservative :
    chaque nœud retire `t` à lui-même et l'ajoute à un voisin unique."""
    rng = np.random.default_rng(42)
    delta = rng.uniform(0.0, 1.0, size=grid.native_shape).astype(np.float64)
    params = Parameters()

    net = mono_flux(delta, grid, params)

    assert abs(net.sum()) < 1e-12, f"Σ mono_flux = {net.sum():.2e}"


# ----------------------------------------------------------------------
# Conservation tick par tick sans clip ni drainage
# ----------------------------------------------------------------------


def test_reserve_conserved_without_drain_or_clip():
    """Si l'excitation est nulle et que R reste strictement entre
    R_min et R0, la somme totale Σ R est exactement conservée."""
    from ddd.core import Simulator
    from ddd.models import TrameDiscrete
    from ddd.scenarios import SourceFixe

    grid = CubicGrid(size=11, dimension=3)
    # Source d'intensité nulle : pas de drainage
    scenario = SourceFixe(intensity=0.0)
    model = TrameDiscrete()
    sim = Simulator(grid=grid, scenario=scenario, model=model)

    # On injecte manuellement une petite asymétrie pour déclencher
    # des flux réels, tout en restant à distance confortable de R_min.
    rng = np.random.default_rng(0)
    sim.state.R += rng.uniform(-0.1, 0.1, size=grid.native_shape)
    sim.state.R = np.clip(sim.state.R, 0.5, 0.99)  # loin de R_min
    R_initial = sim.state.total_reserve()

    sim.run(n_ticks=30)
    R_final = sim.state.total_reserve()

    # Sans clip ni drainage effectif, la conservation est exacte.
    assert abs(R_final - R_initial) < 1e-10, (
        f"Écart: {R_final - R_initial:.3e}"
    )
