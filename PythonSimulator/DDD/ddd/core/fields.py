"""Structures de données pour les champs et les paramètres.

On distingue deux secteurs (§4 du document) :

* **Champ thermodynamique de trame** : réserve locale R, déficit δ,
  capacité normalisée χ.
* **Champ cinématique** : partage T (translationnel) et I (interne)
  paramétré par l'angle φ ; contrainte T² + I² = χ (§6).

Ces champs sont stockés dans une :class:`FieldState` qui vit sur une
:class:`~trame.core.grid.Grid`. La forme des tableaux suit la
``native_shape`` de la grille.

Les paramètres numériques du modèle (R₀, R_min, κ, α, F_max) sont
regroupés dans :class:`Parameters`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ddd.core.grid import Grid


# ----------------------------------------------------------------------
# Paramètres
# ----------------------------------------------------------------------


@dataclass
class Parameters:
    """Paramètres numériques du modèle de trame.

    Les valeurs par défaut sont celles du §5.1 du document
    (tableau 6a, N = 213 nœuds) :

        R0 = 1.0, Rmin = 0.005, κ = 0.015, α = 0.15, F_max = 0.02.

    Attributes
    ----------
    R0 : float
        Réserve intacte maximale (par convention, 1.0).
    R_min : float
        Seuil de saturation minimal. Un nœud ne peut pas être drainé
        en deçà de cette valeur (§10.1 : saturation et régularisation).
    kappa : float
        Constante de drainage : D_i = κ · E_i · χ_i² (§10.2).
    alpha : float
        Coefficient de redistribution : F_{i→j} ∝ α · (δ_i − δ_j)
        (§10.3).
    F_max : float
        Plafond du flux par arête et par tick.
    tau_ret : float
        Temps de retenue inertielle : dφ/dt = (1/τ_ret)·(φ_eq − φ)
        (§14). Non utilisé par la dynamique thermodynamique seule.
    """

    R0: float = 1.0
    R_min: float = 0.005
    kappa: float = 0.015
    alpha: float = 0.15
    F_max: float = 0.02
    tau_ret: float = 10.0

    def validate(self) -> None:
        """Vérifications de cohérence élémentaires."""
        if not (0.0 < self.R_min < self.R0):
            raise ValueError("Expected 0 < R_min < R0.")
        if self.kappa < 0 or self.alpha < 0 or self.F_max < 0:
            raise ValueError("kappa, alpha, F_max must be non-negative.")


# ----------------------------------------------------------------------
# État complet des champs
# ----------------------------------------------------------------------


@dataclass
class FieldState:
    """État instantané des champs sur une grille donnée.

    Tous les tableaux ont la ``native_shape`` de la grille sous-jacente.

    Attributes
    ----------
    R : np.ndarray
        Réserve locale de trame (§4.1).
    phi : np.ndarray
        Angle de partage cinématique (§7). Non évolué par défaut ; un
        modèle peut le faire évoluer.
    tick : int
        Compteur de mises à jour élémentaires.
    params : Parameters
        Paramètres numériques utilisés à l'allocation.
    """

    R: np.ndarray
    phi: np.ndarray
    params: Parameters
    tick: int = 0

    # ------------------------------------------------------------------
    # Champs dérivés
    # ------------------------------------------------------------------
    # Ces champs ne sont pas stockés : ils se recalculent à partir de R.
    # Les méthodes restent vectorisées et n'effectuent qu'une seule
    # traversée des données.

    def delta(self) -> np.ndarray:
        """Déficit local δ_i = R₀ − R_i (§4.1)."""
        return self.params.R0 - self.R

    def chi(self) -> np.ndarray:
        """Capacité normalisée χ_i ∈ [0, 1] (§4.1).

            χ_i = (R_i − R_min) / (R₀ − R_min)
        """
        span = self.params.R0 - self.params.R_min
        return (self.R - self.params.R_min) / span

    def T(self) -> np.ndarray:
        """Composante translationnelle T = √χ · sin φ (§7)."""
        return np.sqrt(np.clip(self.chi(), 0.0, 1.0)) * np.sin(self.phi)

    def I(self) -> np.ndarray:  # noqa: E743 (nom court utile ici)
        """Composante interne I = √χ · cos φ (§7)."""
        return np.sqrt(np.clip(self.chi(), 0.0, 1.0)) * np.cos(self.phi)

    def budget(self) -> np.ndarray:
        """T² + I² — doit être identiquement égal à χ (§6). Utile pour
        les tests d'invariance."""
        return self.T() ** 2 + self.I() ** 2

    # ------------------------------------------------------------------
    # Utilitaires
    # ------------------------------------------------------------------

    def total_reserve(self) -> float:
        """Σ R_i (§5, conservation globale hors clip)."""
        return float(self.R.sum())

    def copy(self) -> "FieldState":
        return FieldState(
            R=self.R.copy(),
            phi=self.phi.copy(),
            params=self.params,
            tick=self.tick,
        )


# ----------------------------------------------------------------------
# Allocation initiale
# ----------------------------------------------------------------------


def initial_state(grid: "Grid", params: Parameters) -> FieldState:
    """Trame intacte, sans excitation : R = R₀ partout, φ = π/2.

    φ = π/2 → régime de propagation libre (T = √χ, I = 0), le plus
    naturel avant toute excitation (§7.1).
    """
    params.validate()
    return FieldState(
        R=grid.allocate_field(params.R0),
        phi=grid.allocate_field(np.pi / 2.0),
        params=params,
        tick=0,
    )
