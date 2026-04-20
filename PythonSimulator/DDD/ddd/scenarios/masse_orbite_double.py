"""Système binaire : deux masses en orbite l'une autour de l'autre.

Les deux excitations ponctuelles sont diamétralement opposées et
tournent autour du centre à la même vitesse angulaire. C'est le
pendant discret d'un système binaire compact (deux pulsars, deux
trous noirs) — configuration de choix pour observer des interférences
de sillage et, à terme, un précurseur numérique des ondes de gravité
par émission quadrupolaire.

Positions (en nœuds, par rapport au centre) ::

    masse 1 : (+ radius · cos(ω·t), + radius · sin(ω·t))
    masse 2 : (− radius · cos(ω·t), − radius · sin(ω·t))

Séparation = 2·radius en permanence.
"""

from __future__ import annotations

import math

import numpy as np

from ddd.scenarios.base import Scenario


class MasseOrbiteDouble(Scenario):
    """Deux sources ponctuelles en orbite circulaire autour du centre.

    Les deux masses tournent en phase opposée (déphasage π) et
    maintiennent donc une séparation constante ``2 · radius`` nœuds.
    Les intensités sont identiques ; pour un système à masses
    déséquilibrées on pourrait introduire ``ratio`` plus tard.

    Parameters
    ----------
    intensity : float, default 1.0
        Intensité E de chacune des deux sources.
    radius : int, default 5
        Demi-séparation, en nœuds. Chaque masse évolue sur un cercle
        de rayon ``radius`` centré sur la grille.
    angular_velocity : float, default 0.05
        Vitesse angulaire commune en radians par tick. Vitesse
        tangentielle = ``radius · angular_velocity`` — doit rester
        strictement inférieure à 1 nœud/tick.
    axis1 : int, default 0
        Premier axe du plan orbital (0=x, 1=y, 2=z).
    axis2 : int, default 1
        Deuxième axe du plan orbital (orthogonal à ``axis1``).
    """

    name = "masse_orbite_double"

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
        v_tangent = abs(radius * angular_velocity)
        if v_tangent >= 1.0:
            import warnings
            warnings.warn(
                f"[MasseOrbiteDouble] vitesse tangentielle {v_tangent:.3g}"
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

        # Graphe tetrahedral 1D : orbite indéfinie → on retombe sur une
        # source unique au centre (mode dégradé).
        if E.ndim == 1:
            E[center[0]] = self.intensity
            return E

        theta = self.angular_velocity * tick
        d1 = int(round(self.radius * math.cos(theta)))
        d2 = int(round(self.radius * math.sin(theta)))

        # Masse 1 en (+d1, +d2)
        pos1 = list(center)
        if self.axis1 < len(pos1):
            pos1[self.axis1] = (pos1[self.axis1] + d1) % E.shape[self.axis1]
        if self.axis2 < len(pos1):
            pos1[self.axis2] = (pos1[self.axis2] + d2) % E.shape[self.axis2]
        E[tuple(pos1)] = self.intensity

        # Masse 2 en (−d1, −d2) — diamétralement opposée.
        pos2 = list(center)
        if self.axis1 < len(pos2):
            pos2[self.axis1] = (pos2[self.axis1] - d1) % E.shape[self.axis1]
        if self.axis2 < len(pos2):
            pos2[self.axis2] = (pos2[self.axis2] - d2) % E.shape[self.axis2]
        # Si les deux positions se superposent (radius=0), on additionne
        # naturellement (c'est déjà ce que fait l'assignation : la 2ème
        # écrase la 1ère, effet bénin pour ce cas dégénéré).
        E[tuple(pos2)] = self.intensity

        return E
