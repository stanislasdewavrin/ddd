"""Interface abstraite des modèles.

Un :class:`Model` décrit **comment l'état des champs évolue d'un tick
au suivant**, étant donné un champ d'excitation fourni par un scénario.

L'interface est réduite au minimum — une seule méthode,
:meth:`update_step` — ce qui rend l'ajout de modèles alternatifs
(Newton, Schwarzschild faible, autres théories discrètes) trivial.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Tuple

import numpy as np

from ddd.core.fields import FieldState

if TYPE_CHECKING:
    from ddd.core.grid import Grid


class Model(ABC):
    """Règle de mise à jour tick par tick.

    Les sous-classes doivent implémenter :

    * ``update_step(state, excitation, grid)`` →
      ``(new_state, drained_total, clipped_total)``

    où ``drained_total`` et ``clipped_total`` sont des scalaires
    utilisés pour les diagnostics globaux.
    """

    name: str = "abstract"

    @abstractmethod
    def update_step(
        self,
        state: FieldState,
        excitation: np.ndarray,
        grid: "Grid",
    ) -> Tuple[FieldState, float, float]:
        """Avance d'un tick et renvoie le nouvel état."""

    def describe(self) -> str:
        return self.__doc__ or self.name
