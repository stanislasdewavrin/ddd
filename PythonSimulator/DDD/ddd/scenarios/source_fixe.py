"""Source ponctuelle fixe au centre de la grille.

Ce scénario reproduit exactement la configuration du §5.1 et du §12.2
du document : un unique nœud excité, de manière continue, au centre.
Il sert à observer la formation d'un profil stationnaire en 1/r (3D)
ou en ln(R_max/r) (2D), et à valider la "gravité émergente" (§11).
"""

from __future__ import annotations

import numpy as np

from ddd.scenarios.base import Scenario


class SourceFixe(Scenario):
    """Un seul nœud excité, d'intensité constante, au centre.

    Parameters
    ----------
    intensity : float, default 1.0
        Valeur E placée sur le nœud central. Le drainage effectif
        est ``κ · intensity · χ²`` (cf. §10.2).
    """

    name = "source_fixe"

    def __init__(self, intensity: float = 1.0) -> None:
        self.intensity = float(intensity)

    def excitation_field(self, grid, tick: int) -> np.ndarray:
        # Invariant dans le temps : on pourrait cacher cette allocation,
        # mais un champ neuf à chaque tick évite tout effet de bord.
        E = grid.allocate_field(0.0)
        E[grid.center_indices()] = self.intensity
        return E
