"""Masse en orbite circulaire simple autour du centre de la grille.

Une excitation ponctuelle décrit un cercle dans un plan défini par deux
axes orthogonaux (par défaut x-y). C'est la configuration minimale pour
observer un **sillage hélicoïdal** dans la trame et tester l'asymétrie
locale A_i (§9.2) en régime tournant — précurseur discret du magnétisme
d'un courant circulaire et de la gravito-magnétique (champ de Lense-
Thirring à la limite continue).

Position (en nœuds, par rapport au centre) ::

    dx(t) = radius · cos(ω · t)
    dy(t) = radius · sin(ω · t)

avec ω = ``angular_velocity`` rad/tick (doit rester petit pour ne pas
dépasser la vitesse causale 1 nœud/tick : ``ω · radius < 1``).
"""

from __future__ import annotations

import math

import numpy as np

from ddd.scenarios.base import Scenario


class MasseOrbiteSimple(Scenario):
    """Une source ponctuelle en orbite circulaire autour du centre.

    Parameters
    ----------
    intensity : float, default 1.0
        Intensité E de la source.
    radius : int, default 5
        Rayon de l'orbite, en nœuds. La grille étant discrète, la
        source est placée sur le nœud entier le plus proche à chaque
        tick (petites irrégularités d'échantillonnage attendues aux
        petits rayons).
    angular_velocity : float, default 0.05
        Vitesse angulaire en radians par tick. La vitesse tangentielle
        est ``radius · angular_velocity`` nœuds/tick — doit rester
        strictement inférieure à 1 (vitesse causale native).
    axis1 : int, default 0
        Premier axe du plan orbital (0=x, 1=y, 2=z).
    axis2 : int, default 1
        Deuxième axe du plan orbital (orthogonal à ``axis1``).
    """

    name = "masse_orbite_simple"

    def __init__(
        self,
        intensity: float = 1.0,
        radius: int = 5,
        angular_velocity: float = 0.05,
        axis1: int = 0,
        axis2: int = 1,
    ) -> None:
        if radius < 0:
            raise ValueError("radius doit être ≥ 0 (en nœuds).")
        if axis1 == axis2:
            raise ValueError("axis1 et axis2 doivent être distincts.")
        # Vitesse tangentielle = radius · ω. Au-delà de 1 nœud/tick on
        # dépasse la vitesse causale : on laisse passer mais on avertit.
        v_tangent = abs(radius * angular_velocity)
        if v_tangent >= 1.0:
            import warnings
            warnings.warn(
                f"[MasseOrbiteSimple] vitesse tangentielle {v_tangent:.3g}"
                " ≥ 1 nœud/tick : dépasse la vitesse causale native.",
                stacklevel=2,
            )
        self.intensity = float(intensity)
        self.radius = int(radius)
        self.angular_velocity = float(angular_velocity)
        self.axis1 = int(axis1)
        self.axis2 = int(axis2)

    def excitation_field(self, grid, tick: int) -> np.ndarray:
        E = grid.allocate_field(0.0)
        center = list(grid.center_indices())

        theta = self.angular_velocity * tick
        d1 = int(round(self.radius * math.cos(theta)))
        d2 = int(round(self.radius * math.sin(theta)))

        # On ne sait indexer proprement qu'une grille cubique (ndim >= 2).
        # Pour un graphe tetrahedral 1D, on retombe sur un seul point
        # central (l'orbite n'a pas de sens en 1D).
        if E.ndim == 1:
            E[center[0]] = self.intensity
            return E

        if self.axis1 < len(center):
            center[self.axis1] = (center[self.axis1] + d1) % E.shape[self.axis1]
        if self.axis2 < len(center):
            center[self.axis2] = (center[self.axis2] + d2) % E.shape[self.axis2]

        E[tuple(center)] = self.intensity
        return E
