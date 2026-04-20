"""Modèle de référence : Relativité Générale (métrique de Schwarzschild).

Ce modèle ne décrit PAS la trame discrète : il calcule statiquement la
solution de Schwarzschild (métrique exacte, statique, à symétrie
sphérique, dans le vide) pour la distribution d'excitation passée par
le scénario. Il est inclus à titre de **référence de comparaison** pour
les visualizers macro (profil radial, déviation photonique), au même
titre que :class:`~ddd.models.newton.NewtonReference`.

Comparaison aux autres modèles
------------------------------
* **Newton** : χ ≈ 1 + 2Φ/c² = 1 − 2GM/r — développement limité au
  premier ordre. Diverge linéairement à r → 0, pas d'horizon.
* **Schwarzschild (ce modèle)** : χ_GR = 1 − r_s/r avec r_s = 2GM/c².
  Coïncide avec Newton pour r ≫ r_s ; présente un **horizon des
  événements** à r = r_s où χ → 0 ; reste identiquement nul à
  l'intérieur (région non stationnaire, métrique signature-inversée).
* **Trame discrète** : solution dynamique tick par tick.

Relation métrique — champ simulé
--------------------------------
Dans Schwarzschild (signature −,+,+,+) :

    ds² = −(1 − r_s/r) c² dt² + (1 − r_s/r)⁻¹ dr² + r² dΩ²

On identifie ``χ`` au coefficient temporel ``|g_00|/c² = 1 − r_s/r``,
qui est exactement la dilatation du temps (au carré) mesurée à
l'infini. Le champ ``R`` est ensuite remonté par la définition
``χ = (R − R_min)/(R0 − R_min)`` de la trame (§12.1).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import numpy as np

from ddd.core.fields import FieldState
from ddd.models.base import Model

if TYPE_CHECKING:
    from ddd.core.grid import Grid


class GeneralRelativityReference(Model):
    """Métrique de Schwarzschild évaluée statiquement sur la grille.

    Parameters
    ----------
    G : float, default 1.0
        Constante de couplage (unités naturelles, c = 1).
    softening : float, default 1.0
        Régularisation au cœur : on évalue ``1 − r_s / sqrt(r² + ε²)``
        pour éviter la singularité à r = 0 et éviter une discontinuité
        brutale à l'horizon numérique.

    Notes
    -----
    Le champ ``χ`` est clipé dans ``[0, 1]`` :

    * χ = 0 à l'horizon et au-delà (r ≤ r_s) — dans la région
      intérieure, la métrique de Schwarzschild n'est plus statique et
      la quantité ``1 − r_s/r`` devient négative, ce qui n'a pas
      d'interprétation directe en termes de dilatation temporelle.
    * χ = 1 à l'infini (limite plate).

    Ce modèle n'évolue pas dans le temps : chaque appel à
    :meth:`update_step` renvoie le même état statique.
    """

    name = "general_relativity"

    def __init__(self, G: float = 1.0, softening: float = 1.0) -> None:
        self.G = float(G)
        self.softening = float(softening)

    # ------------------------------------------------------------------
    # API Model
    # ------------------------------------------------------------------

    def update_step(
        self,
        state: FieldState,
        excitation: np.ndarray,
        grid: "Grid",
    ) -> Tuple[FieldState, float, float]:
        params = state.params
        # Masse totale = somme des intensités d'excitation (même
        # convention que NewtonReference pour pouvoir les superposer).
        M = float(excitation.sum())

        # Localisation de la source : nœud le plus excité, sinon centre
        # géométrique de la grille.
        flat_exc = excitation.ravel()
        if flat_exc.any():
            src_flat_idx = int(np.argmax(flat_exc))
            positions = grid.positions()
            origin = positions[src_flat_idx]
            r = grid.radial_distance(origin=origin)
        else:
            r = grid.radial_distance()

        # Rayon de Schwarzschild (c = 1 en unités naturelles de la trame).
        r_s = 2.0 * self.G * M

        # Régularisation : r_eff = sqrt(r² + ε²). Évite la divergence à
        # r = 0 ; pour r ≫ ε on retrouve r. À M = 0, r_s = 0 et χ = 1
        # partout (espace plat), aucune division par zéro.
        r_eff = np.sqrt(r * r + self.softening * self.softening)

        # Coefficient temporel de Schwarzschild : 1 − r_s/r.
        # Clipé à [0, 1] :
        #   - au-dessus de 1 : impossible (r_s ≥ 0)
        #   - en-dessous de 0 (r < r_s) : à l'intérieur de l'horizon,
        #     la métrique statique ne tient plus. On impose χ = 0, ce
        #     qui correspond à "temps figé" vu de l'infini et reste
        #     cohérent avec la définition du champ R de la trame.
        chi_predicted = 1.0 - r_s / r_eff
        chi_predicted = np.clip(chi_predicted, 0.0, 1.0)

        # Remontée à R par la définition χ = (R − R_min)/(R0 − R_min).
        R_new = params.R_min + chi_predicted * (params.R0 - params.R_min)

        new_state = FieldState(
            R=R_new,
            phi=state.phi,
            params=params,
            tick=state.tick,
        )
        return new_state, 0.0, 0.0
