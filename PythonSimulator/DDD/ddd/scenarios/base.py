"""Interface abstraite des scénarios.

Un scénario décrit **où et quand la trame est excitée**. Il ne porte
aucune dynamique propre : à chaque tick, la boucle de simulation lui
demande simplement un champ d'excitation E_i défini sur la grille.

Ce champ est ensuite consommé par la règle de drainage (§10.2) :
    D_i = κ · E_i · χ_i²
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ddd.core.grid import Grid


class Scenario(ABC):
    """Source d'excitation sur la trame.

    Les sous-classes doivent définir :

    * ``name`` : identifiant court utilisé par l'UI.
    * ``excitation_field(grid, tick)`` : champ E de la forme native
      de la grille, exprimant l'intensité locale de l'excitation
      au tick courant.

    Le champ E est sans dimension ; son intensité est relative à
    ``kappa`` (§10.2). Une valeur E = 1 sur un nœud et 0 ailleurs
    correspond à une source ponctuelle d'intensité unité.
    """

    name: str = "abstract"

    @abstractmethod
    def excitation_field(self, grid: "Grid", tick: int) -> np.ndarray:
        """Retourne le champ d'excitation au tick courant."""

    # ------------------------------------------------------------------
    # API optionnelle : description, paramètres
    # ------------------------------------------------------------------

    def describe(self) -> str:
        """Description textuelle courte affichée dans l'UI."""
        return self.__doc__ or self.name

    def parameters(self) -> dict:
        """Dictionnaire des paramètres utilisateur (pour l'UI).

        Par défaut, renvoie tout les attributs simples de l'instance
        (float / int / bool). Les sous-classes peuvent redéfinir.
        """
        out = {}
        for key, value in vars(self).items():
            if key.startswith("_"):
                continue
            if isinstance(value, (int, float, bool, str)):
                out[key] = value
        return out
