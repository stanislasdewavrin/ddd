"""Boucle de simulation : assemble grille, scénario, modèle, tick par tick.

Le simulateur ne contient aucune règle physique : il se contente
d'orchestrer les composants en leur passant l'état courant et de
collecter quelques diagnostics. Toute la physique vit dans le modèle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, List, Optional

import numpy as np

from ddd.core.fields import FieldState, Parameters, initial_state
from ddd.core.grid import Grid

if TYPE_CHECKING:
    from ddd.models.base import Model
    from ddd.scenarios.base import Scenario


@dataclass
class Diagnostics:
    """Quantités globales calculées à chaque tick.

    Utiles pour les tests d'invariance et la visualisation des
    séries temporelles (cf. tableau 6a du document).
    """

    ticks: List[int] = field(default_factory=list)
    R_total: List[float] = field(default_factory=list)
    R_center: List[float] = field(default_factory=list)
    drained_total: List[float] = field(default_factory=list)
    clipped_total: List[float] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "tick": np.array(self.ticks),
            "R_total": np.array(self.R_total),
            "R_center": np.array(self.R_center),
            "drained_total": np.array(self.drained_total),
            "clipped_total": np.array(self.clipped_total),
        }


class Simulator:
    """Orchestre la boucle tick par tick.

    Exemple
    -------
    >>> from ddd.core import make_grid, Parameters, Simulator
    >>> from ddd.scenarios import SourceFixe
    >>> from ddd.models import TrameDiscrete
    >>> grid = make_grid("cubic", size=21)
    >>> sim = Simulator(grid, SourceFixe(intensity=1.0), TrameDiscrete(),
    ...                 params=Parameters())
    >>> sim.run(n_ticks=100)
    >>> sim.state.R.shape
    (21, 21, 21)
    """

    def __init__(
        self,
        grid: Grid,
        scenario: "Scenario",
        model: "Model",
        params: Optional[Parameters] = None,
    ) -> None:
        self.grid = grid
        self.scenario = scenario
        self.model = model
        self.params = params or Parameters()
        self.state: FieldState = initial_state(self.grid, self.params)
        self.diagnostics = Diagnostics()
        self._record_diagnostics(drained=0.0, clipped=0.0)

    # ------------------------------------------------------------------
    # Avancement
    # ------------------------------------------------------------------

    def step(self) -> None:
        """Avance d'un tick : délègue au modèle."""
        excitation = self.scenario.excitation_field(
            self.grid, self.state.tick
        )
        new_state, drained, clipped = self.model.update_step(
            self.state, excitation, self.grid
        )
        new_state.tick = self.state.tick + 1
        self.state = new_state
        self._record_diagnostics(drained=drained, clipped=clipped)

    def run(
        self,
        n_ticks: int,
        callback: Optional[Callable[["Simulator", int], None]] = None,
    ) -> None:
        """Avance de ``n_ticks`` pas. ``callback(sim, tick)`` appelé après
        chaque pas, utile pour l'UI."""
        for _ in range(n_ticks):
            self.step()
            if callback is not None:
                callback(self, self.state.tick)

    def reset(self) -> None:
        """Remet la trame à son état initial intact."""
        self.state = initial_state(self.grid, self.params)
        self.diagnostics = Diagnostics()
        self._record_diagnostics(drained=0.0, clipped=0.0)

    # ------------------------------------------------------------------
    # Diagnostics internes
    # ------------------------------------------------------------------

    def _record_diagnostics(self, drained: float, clipped: float) -> None:
        d = self.diagnostics
        d.ticks.append(self.state.tick)
        d.R_total.append(self.state.total_reserve())
        # Réserve au centre — utile pour reproduire le tableau 6a.
        center = self.grid.center_indices()
        d.R_center.append(float(self.state.R[center]))
        d.drained_total.append(float(drained))
        d.clipped_total.append(float(clipped))
