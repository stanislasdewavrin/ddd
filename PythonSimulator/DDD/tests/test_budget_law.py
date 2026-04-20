"""Test §6 : loi de budget T² + I² = χ.

Cette identité est exacte par construction : T = √χ · sin φ,
I = √χ · cos φ, donc T² + I² = χ · (sin² + cos²) = χ.
Le test vérifie que l'implémentation respecte cette identité à
la précision machine, pour tout (χ, φ) ∈ [0, 1] × [0, π/2].
"""

from __future__ import annotations

import numpy as np

from ddd.core import CubicGrid, Parameters
from ddd.core.fields import FieldState, initial_state


def test_budget_law_identity():
    grid = CubicGrid(size=13, dimension=3)
    params = Parameters()

    rng = np.random.default_rng(1)
    # χ aléatoire dans [0, 1] → on remonte à R en inversant
    chi = rng.uniform(0.0, 1.0, size=grid.native_shape)
    R = params.R_min + chi * (params.R0 - params.R_min)
    phi = rng.uniform(0.0, np.pi / 2.0, size=grid.native_shape)

    state = FieldState(R=R, phi=phi, params=params)

    budget = state.budget()  # T² + I²
    chi_computed = state.chi()

    err = np.max(np.abs(budget - chi_computed))
    assert err < 1e-14, f"Écart max T²+I² vs χ : {err:.2e}"


def test_initial_state_has_full_reserve():
    grid = CubicGrid(size=9, dimension=3)
    params = Parameters()
    state = initial_state(grid, params)
    assert np.allclose(state.R, params.R0)
    assert np.allclose(state.chi(), 1.0)
    assert np.allclose(state.delta(), 0.0)
