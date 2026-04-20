"""Interface abstraite des viewports temps réel.

Un viewport Qt est un QWidget qui affiche une vue du simulateur et se
met à jour à chaque frame. L'API est simple :

* ``setup(sim)`` : appelée une fois à la construction et à chaque
  reset/changement de grille. Crée les acteurs graphiques persistants.
* ``update(sim)`` : appelée à chaque tick. Ne remplace PAS les acteurs :
  elle met à jour les données (scalaires, données de lignes, etc.).

Cette contrainte "pas de recréation d'acteurs" est ce qui permet
l'animation fluide à 30-60 fps.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

from PyQt6.QtWidgets import QWidget

if TYPE_CHECKING:
    from ddd.core import Simulator


class Viewport(QWidget):
    """Base QWidget pour tout viewport temps réel."""

    title: str = "Viewport"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

    @abstractmethod
    def setup(self, sim: "Simulator") -> None:
        """Crée les acteurs graphiques persistants pour ce simulateur.
        Appelée au démarrage et chaque fois que la grille change."""

    @abstractmethod
    def update_frame(self, sim: "Simulator") -> None:
        """Rafraîchit les données affichées. Doit être rapide (~10 ms)."""
