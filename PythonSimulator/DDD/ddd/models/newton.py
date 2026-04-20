"""Modèle de référence : potentiel newtonien statique en 1/r (3D).

Ce modèle ne décrit PAS la trame discrète : il calcule directement un
potentiel gravitationnel newtonien à partir de la distribution
d'excitation, sans dynamique tick par tick. Il est inclus uniquement
à titre de **référence de comparaison** pour les visualizers macro
(profil radial, déviation photonique).

Usage typique : afficher côte-à-côte le profil χ(r) prédit par la
trame discrète et le potentiel newtonien −GM/r pour la même
distribution de masse (§12.1, "correspondance faible" du document).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import numpy as np

from ddd.core.fields import FieldState
from ddd.models.base import Model

if TYPE_CHECKING:
    from ddd.core.grid import Grid


class NewtonReference(Model):
    """Potentiel Φ(r) = −G·M/r évalué statiquement sur la grille.

    Parameters
    ----------
    G : float, default 1.0
        Constante de couplage (unités naturelles de la trame).
    softening : float, default 1.0
        Régularisation au cœur — évite la divergence à r = 0.
        On calcule Φ = −G·M / sqrt(r² + softening²).

    Notes
    -----
    Pour que ce modèle reste compatible avec l'interface
    :class:`~trame.models.base.Model`, on encode le potentiel dans le
    champ R de l'état renvoyé (par la transformation
    R = R0·(1 + 2Φ/c²), cf. §12.1) — c'est arbitraire mais pratique
    pour que les mêmes visualizers fonctionnent.

    Ce modèle n'évolue pas dans le temps : chaque appel à
    :meth:`update_step` renvoie le même état statique.
    """

    name = "newton_reference"

    def __init__(self, G: float = 1.0, softening: float = 1.0) -> None:
        self.G = float(G)
        self.softening = float(softening)

    def update_step(
        self,
        state: FieldState,
        excitation: np.ndarray,
        grid: "Grid",
    ) -> Tuple[FieldState, float, float]:
        params = state.params
        # Masse totale = somme des intensités d'excitation
        M = float(excitation.sum())
        # Distance à la source (nœud le plus excité)
        # Pour un seul nœud excité, c'est équivalent au centre.
        flat_exc = excitation.ravel()
        if flat_exc.any():
            src_flat_idx = int(np.argmax(flat_exc))
            positions = grid.positions()
            origin = positions[src_flat_idx]
            r = grid.radial_distance(origin=origin)
        else:
            r = grid.radial_distance()

        # Potentiel newtonien régularisé
        phi_newton = -self.G * M / np.sqrt(r ** 2 + self.softening ** 2)

        # Correspondance faible : χ ≈ 1 + 2Φ/c²  (§12.1, c=1 en unités
        # naturelles de la trame)
        chi_predicted = 1.0 + 2.0 * phi_newton
        chi_predicted = np.clip(chi_predicted, 0.0, 1.0)

        # Remontée à R par la définition χ = (R − R_min)/(R0 − R_min)
        R_new = params.R_min + chi_predicted * (params.R0 - params.R_min)

        new_state = FieldState(
            R=R_new,
            phi=state.phi,
            params=params,
            tick=state.tick,
        )
        return new_state, 0.0, 0.0
