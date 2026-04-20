"""Modèles physiques : la trame discrète + modèles de comparaison."""

from ddd.models.base import Model
from ddd.models.trame_discrete import TrameDiscrete
from ddd.models.newton import NewtonReference
from ddd.models.general_relativity import GeneralRelativityReference

# Registre des modèles disponibles pour l'UI.
MODELS = {
    "trame_discrete": TrameDiscrete,
    "newton_reference": NewtonReference,
    "general_relativity": GeneralRelativityReference,
}

__all__ = [
    "Model",
    "TrameDiscrete",
    "NewtonReference",
    "GeneralRelativityReference",
    "MODELS",
]
