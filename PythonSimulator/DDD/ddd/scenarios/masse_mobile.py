"""Source mobile : une excitation ponctuelle se déplace à vitesse
constante le long d'un axe.

Ce scénario permet d'observer l'apparition d'un sillage dans la trame
et d'approcher la notion d'asymétrie locale A_i (§9.2) qui donne une
direction effective de propagation. C'est la configuration minimale
pour tester qualitativement le magnétisme émergent par mono-transfert
(§17 et appendice).
"""

from __future__ import annotations

import numpy as np

from ddd.scenarios.base import Scenario


class MasseMobile(Scenario):
    """Source ponctuelle se déplaçant à vitesse ``velocity`` nœuds/tick.

    Parameters
    ----------
    intensity : float, default 1.0
        Intensité E de la source.
    velocity : float, default 0.2
        Vitesse en nœuds par tick, le long de l'axe ``axis``.
        Doit rester petite devant 1 (vitesse causale native).
    axis : int, default 0
        Axe du déplacement (0 = x, 1 = y, 2 = z si 3D).
    start_offset : int, default 0
        Décalage initial par rapport au centre, en nœuds.
    """

    name = "masse_mobile"

    def __init__(
        self,
        intensity: float = 1.0,
        velocity: float = 0.2,
        axis: int = 0,
        start_offset: int = 0,
    ) -> None:
        if not 0.0 <= velocity < 1.0:
            raise ValueError("velocity doit être dans [0, 1) (unité: 1 nœud/tick).")
        self.intensity = float(intensity)
        self.velocity = float(velocity)
        self.axis = int(axis)
        self.start_offset = int(start_offset)

    def excitation_field(self, grid, tick: int) -> np.ndarray:
        E = grid.allocate_field(0.0)
        center = list(grid.center_indices())
        # Position arrondie le long de l'axe — la grille est discrète,
        # donc on place l'excitation sur le nœud le plus proche.
        displacement = int(round(self.start_offset + self.velocity * tick))
        # On suppose ici une grille cubique (E a une forme native
        # multi-dimensionnelle). Pour un graphe général, le scénario
        # devrait implémenter sa propre logique d'indexation.
        if self.axis < len(center):
            center[self.axis] = (center[self.axis] + displacement) % E.shape[
                self.axis
            ]
        idx = tuple(center)
        # Si la grille est 1D (tetrahedral), on place simplement sur
        # le premier indice central ; la version mobile réaliste sur
        # graphe tetrahedral reste à implémenter.
        if E.ndim == 1:
            E[idx[0]] = self.intensity
        else:
            E[idx] = self.intensity
        return E
