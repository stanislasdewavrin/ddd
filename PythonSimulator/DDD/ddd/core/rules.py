"""Règles locales : drainage, redistribution, saturation.

Toutes les règles sont des fonctions pures qui prennent l'état des
champs et un champ d'excitation en entrée, et renvoient l'état des
champs au tick suivant. Elles ne sont pas couplées à un modèle
particulier — c'est l'objet :class:`~trame.models.base.Model` qui les
orchestre.

Chaque fonction porte le numéro de section du document théorique
correspondant.
"""

from __future__ import annotations

import numpy as np

from ddd.core.fields import FieldState, Parameters
from ddd.core.grid import Grid


# ----------------------------------------------------------------------
# Drainage : §10.2  D_i = κ · E_i · χ_i²
# ----------------------------------------------------------------------


def drainage(
    excitation: np.ndarray, chi: np.ndarray, params: Parameters
) -> np.ndarray:
    """Quantité retirée à R_i à chaque tick par la présence d'excitation.

    Plus un nœud est déjà drainé (χ proche de 0), moins le drainage
    supplémentaire est efficace : le facteur χ² protège la trame contre
    une vidange infinie.
    """
    return params.kappa * excitation * (chi ** 2)


# ----------------------------------------------------------------------
# Flux de redistribution : §10.3
# ----------------------------------------------------------------------


def net_flux(
    delta: np.ndarray, grid: Grid, params: Parameters
) -> np.ndarray:
    """Flux net entrant (positif) ou sortant (négatif) par nœud.

    Délègue à la grille pour la vectorisation par topologie.
    Le résultat est exactement zero-sum à la précision machine ;
    cf. test_conservation.py.
    """
    return grid.compute_net_flux(delta, params.alpha, params.F_max)


# ----------------------------------------------------------------------
# Flux mono-transfert : §17
# ----------------------------------------------------------------------


def mono_flux(
    delta: np.ndarray, grid: Grid, params: Parameters
) -> np.ndarray:
    """Flux net sous la règle **mono-transfert** (§17).

    À chaque tick, chaque nœud ne transfère qu'à UN seul voisin
    (le plus déficient par rapport à lui). Directionnel et asymétrique,
    cette règle fait émerger l'asymétrie locale A_i à l'origine du
    magnétisme §17.

    Délègue à la grille pour l'implémentation vectorisée spécifique
    à la topologie (CubicGrid) ou l'implémentation de base
    (adjacence CSR) pour les graphes irréguliers.
    """
    return grid.compute_mono_flux(delta, params.alpha, params.F_max)


# ----------------------------------------------------------------------
# Mise à jour explicite de R : §10.3
# ----------------------------------------------------------------------


def update_reserve(
    state: FieldState, excitation: np.ndarray, grid: Grid
) -> tuple[np.ndarray, float]:
    """Calcule R(t+1) à partir de R(t), de l'excitation, et de la grille.

    Returns
    -------
    R_new : ndarray
        Nouvelle réserve, après drainage, redistribution et clipping.
    clipped_amount : float
        Quantité totale "perdue" par le clipping R_min (§10.1).
        C'est la seule source de non-conservation globale.
    """
    params = state.params
    chi = state.chi()
    delta = state.delta()

    drain = drainage(excitation, chi, params)
    flux = net_flux(delta, grid, params)

    R_new_unclipped = state.R - drain + flux

    # Clipping symétrique : la réserve reste dans [R_min, R0].
    R_new = np.clip(R_new_unclipped, params.R_min, params.R0)
    clipped_amount = float(np.sum(R_new_unclipped - R_new))
    # clipped_amount > 0 : on a "rogné" en bas (saturation).
    # clipped_amount < 0 : on a "rogné" en haut (rare, si trop de flux entrant).
    return R_new, clipped_amount


# ----------------------------------------------------------------------
# Relaxation de φ : §14   dφ/dt = (1/τ_ret) · (φ_eq − φ)
# ----------------------------------------------------------------------


def relax_phi(
    phi: np.ndarray, phi_eq: np.ndarray | float, params: Parameters
) -> np.ndarray:
    """Relaxation exponentielle de l'angle cinématique φ vers φ_eq.

    Schéma d'Euler explicite avec dt = 1 tick.
    """
    return phi + (1.0 / params.tau_ret) * (phi_eq - phi)
