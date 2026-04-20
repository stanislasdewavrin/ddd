"""Scénarios : sources d'excitation et conditions initiales.

Pour ajouter un nouveau scénario, créer une classe qui hérite de
:class:`trame.scenarios.base.Scenario` et la rendre disponible ici.
"""

from ddd.scenarios.base import Scenario
from ddd.scenarios.source_fixe import SourceFixe
from ddd.scenarios.masse_mobile import MasseMobile

# Registre des scénarios disponibles pour l'UI.
# Clé = nom court affiché ; valeur = classe.
SCENARIOS = {
    "source_fixe": SourceFixe,
    "masse_mobile": MasseMobile,
}

__all__ = ["Scenario", "SourceFixe", "MasseMobile", "SCENARIOS"]
