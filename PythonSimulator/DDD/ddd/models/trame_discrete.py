"""Le modèle de la trame discrète (Dewavrin, avril 2026).

Implémentation fidèle des sections 4, 5, 6, 10 du document théorique.

À chaque tick, l'enchaînement est :

1. Calcul de χ et δ à partir de R                (§4.1)
2. Drainage local par l'excitation               (§10.2)
3. Flux de redistribution entre voisins          (§10.3)
4. Mise à jour de R, puis clipping sur [R_min, R₀] (§10.1)
5. (Optionnel) Relaxation de φ vers φ_eq         (§14)

La contrainte T² + I² = χ est automatiquement respectée par la
construction du champ cinématique (§7).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import numpy as np

from ddd.core.fields import FieldState
from ddd.core.rules import drainage, mono_flux, net_flux, relax_phi
from ddd.models.base import Model

if TYPE_CHECKING:
    from ddd.core.grid import Grid


class TrameDiscrete(Model):
    """Modèle procédural de la trame discrète.

    Parameters
    ----------
    evolve_phi : bool, default False
        Si True, applique la relaxation de l'angle cinématique φ
        vers un équilibre φ_eq. Si False, φ reste constant (régime
        photonique propre §15.1).
    phi_eq : float, default π/2
        Valeur d'équilibre pour la relaxation de φ.
    transfer_mode : {"multi", "mono"}, default "multi"
        Règle de redistribution entre voisins :

        * ``"multi"`` (§10.3) : chaque paire de voisins échange
          indépendamment ``min(F_max, α·|δ_i − δ_j|)``. Diffusion
          isotrope par construction.
        * ``"mono"`` (§17) : chaque nœud choisit à chaque tick UN
          seul voisin (le plus déficient relativement à lui) et ne
          transfère que dans cette direction. Asymétrie locale
          A_i ≠ 0, fondement du magnétisme.
    """

    name = "trame_discrete"

    def __init__(
        self,
        evolve_phi: bool = False,
        phi_eq: float = np.pi / 2.0,
        transfer_mode: str = "multi",
    ) -> None:
        self.evolve_phi = bool(evolve_phi)
        self.phi_eq = float(phi_eq)
        self.transfer_mode = str(transfer_mode)

    # ------------------------------------------------------------------
    # Règle de mise à jour
    # ------------------------------------------------------------------

    def update_step(
        self,
        state: FieldState,
        excitation: np.ndarray,
        grid: "Grid",
    ) -> Tuple[FieldState, float, float]:
        params = state.params

        chi = state.chi()
        delta = state.delta()

        # §10.2 : drainage proportionnel à κ · E · χ²
        drain = drainage(excitation, chi, params)

        # Flux net de redistribution, zero-sum par construction.
        # Dispatch selon le mode (§10.3 multi ou §17 mono).
        if self.transfer_mode == "mono":
            flux = mono_flux(delta, grid, params)
        else:
            flux = net_flux(delta, grid, params)

        # Mise à jour explicite de la réserve
        R_unclipped = state.R - drain + flux

        # §10.1 : saturation sur [R_min, R0]
        R_new = np.clip(R_unclipped, params.R_min, params.R0)
        clipped = float(np.sum(R_unclipped - R_new))

        # §14 (optionnel) : relaxation de φ
        if self.evolve_phi:
            phi_new = relax_phi(state.phi, self.phi_eq, params)
        else:
            phi_new = state.phi

        new_state = FieldState(
            R=R_new,
            phi=phi_new,
            params=params,
            tick=state.tick,  # incrémenté par le simulateur
        )
        return new_state, float(drain.sum()), clipped
