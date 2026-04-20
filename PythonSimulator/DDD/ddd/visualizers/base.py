"""Interface abstraite des visualizers.

Un :class:`Visualizer` transforme l'état courant des champs en une
figure affichable par Streamlit. L'API est volontairement minimale :
une méthode :meth:`render` renvoie une figure (matplotlib ou plotly).

L'attribut de classe ``scale`` sert à regrouper les visualizers par
échelle dans l'UI :

* ``"microscopic"`` : nœuds individuels, flux par tick
* ``"mesoscopic"``  : profils stationnaires, sillages
* ``"macroscopic"`` : lois effectives continues (χ(r), déviation
                      photonique)

L'attribut ``dim`` précise si le visualizer est 2D ou 3D.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ddd.core.fields import FieldState
    from ddd.core.grid import Grid
    from ddd.scenarios.base import Scenario


class Visualizer(ABC):
    """Rendu d'un état des champs en une figure.

    Les sous-classes doivent définir :

    * ``name`` : identifiant court pour l'UI.
    * ``scale`` : "microscopic" / "mesoscopic" / "macroscopic".
    * ``dim`` : 2 ou 3 (dimension de la figure, pas de la grille).
    * ``render(state, grid, scenario)`` : renvoie une figure.
    """

    name: str = "abstract"
    scale: str = "mesoscopic"
    dim: int = 2

    @abstractmethod
    def render(
        self,
        state: "FieldState",
        grid: "Grid",
        scenario: "Scenario",
    ) -> Any:
        """Produit une figure. Le type de retour dépend de la librairie
        (matplotlib.Figure, plotly.graph_objects.Figure, etc.)."""

    def describe(self) -> str:
        return self.__doc__ or self.name
