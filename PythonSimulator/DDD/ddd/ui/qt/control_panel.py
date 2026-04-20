"""Panneau de contrôle live : grille, scénario, modèle, paramètres.

Ce widget est docké à gauche de la :class:`MainWindow`. Il émet des
signaux lorsqu'un réglage change, pour que la fenêtre principale puisse
réagir en conséquence :

* :attr:`grid_changed` — une nouvelle :class:`Simulator` a été construite
  (reconstruction de la grille / du modèle / du scénario).
* :attr:`scenario_changed` — le scénario courant a été remplacé.
* :attr:`model_changed` — le modèle physique courant a été remplacé.
* :attr:`params_changed` — un paramètre thermodynamique a été modifié
  **en place** : la prochaine frame appliquera la nouvelle valeur sans
  reset de la trame (idéal pour voir les effets instantanément).

Les plages des spin-boxes restent délibérément larges pour favoriser
l'exploration.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ddd.core.fields import Parameters
from ddd.core.grid import make_grid
from ddd.core.simulator import Simulator
from ddd.models import MODELS
from ddd.scenarios import SCENARIOS

if TYPE_CHECKING:
    from ddd.models.base import Model
    from ddd.scenarios.base import Scenario


class ControlPanel(QWidget):
    """Panneau latéral : réglages live de la simulation."""

    grid_changed = pyqtSignal(object)          # new Simulator
    scenario_changed = pyqtSignal(object)      # new Scenario
    model_changed = pyqtSignal(object)         # new Model
    params_changed = pyqtSignal()              # Parameters modifiés en place
    focus_viewport = pyqtSignal(str)           # demande à MainWindow de
                                               #   focaliser un onglet par titre

    def __init__(self, sim: Simulator, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.sim = sim
        self._updating = False  # évite les boucles de signaux

        # Widgets dynamiques (paramètres scénario)
        self._scenario_param_widgets: Dict[str, QWidget] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        layout.addWidget(self._build_presets_group())
        layout.addWidget(self._build_grid_group())
        layout.addWidget(self._build_scenario_group())
        layout.addWidget(self._build_model_group())
        layout.addWidget(self._build_params_group())
        layout.addStretch()

        # Synchronise les widgets avec l'état initial du simulateur
        self._sync_from_sim()

    # ------------------------------------------------------------------
    # Construction des groupes
    # ------------------------------------------------------------------

    def _build_presets_group(self) -> QGroupBox:
        """Boutons raccourcis pour basculer rapidement d'échelle.

        * **Micro** (aléatoire ou tétraèdre) — grille 7, vue nœuds + liens.
        * **Meso** — grille cubique 21, vue tranche 2D (heatmap).
        * **Macro** — grille cubique 51, vue profil radial.
        """
        box = QGroupBox("Échelle d'observation")
        outer = QVBoxLayout(box)

        # Ligne 1 : Micro avec choix de topologie
        row_micro = QHBoxLayout()
        row_micro.addWidget(QLabel("Micro"))
        self.preset_micro_rand_btn = QPushButton("aléatoire")
        self.preset_micro_rand_btn.setToolTip(
            "Nuage de points aléatoires reliés à leurs voisins immédiats "
            "(triangulation de Delaunay)."
        )
        self.preset_micro_rand_btn.clicked.connect(
            lambda: self._apply_preset(
                topology="random", size=7, dimension=3, viewport="Micro (graphe)"
            )
        )
        row_micro.addWidget(self.preset_micro_rand_btn)

        self.preset_micro_tet_btn = QPushButton("tétraèdre")
        self.preset_micro_tet_btn.setToolTip(
            "Réseau tétraédrique 3D organisé (type diamant, z = 4)."
        )
        self.preset_micro_tet_btn.clicked.connect(
            lambda: self._apply_preset(
                topology="tetrahedral", size=7, dimension=3,
                viewport="Micro (graphe)",
            )
        )
        row_micro.addWidget(self.preset_micro_tet_btn)
        row_micro.addStretch()
        outer.addLayout(row_micro)

        # Ligne 2 : Meso + Macro
        row_macro = QHBoxLayout()
        self.preset_meso_btn = QPushButton("Méso  (cubique 21³, tranche 2D)")
        self.preset_meso_btn.clicked.connect(
            lambda: self._apply_preset(
                topology="cubic", size=21, dimension=3, viewport="Tranche 2D"
            )
        )
        row_macro.addWidget(self.preset_meso_btn)
        outer.addLayout(row_macro)

        row_macro2 = QHBoxLayout()
        self.preset_macro_btn = QPushButton(
            "Macro (cubique 51³, profil radial)"
        )
        self.preset_macro_btn.clicked.connect(
            lambda: self._apply_preset(
                topology="cubic", size=51, dimension=3,
                viewport="Profil radial",
            )
        )
        row_macro2.addWidget(self.preset_macro_btn)
        outer.addLayout(row_macro2)

        # Cosmétique : mettre en évidence les presets (bleu accent)
        preset_style = (
            "QPushButton { background-color: #2c3e50; color: white; "
            "padding: 6px 10px; border-radius: 4px; border: 1px solid #34495e; }"
            "QPushButton:hover { background-color: #34495e; }"
        )
        for b in (
            self.preset_micro_rand_btn,
            self.preset_micro_tet_btn,
            self.preset_meso_btn,
            self.preset_macro_btn,
        ):
            b.setStyleSheet(preset_style)

        return box

    def _apply_preset(
        self, topology: str, size: int, dimension: int, viewport: str
    ) -> None:
        """Applique un preset d'échelle : topologie + taille + onglet cible."""
        # Met à jour les widgets (sans déclencher de rebuild tant qu'on
        # n'a pas appelé `_on_apply_grid` manuellement).
        self._updating = True
        try:
            i = self.topology_combo.findText(topology)
            if i >= 0:
                self.topology_combo.setCurrentIndex(i)
            self.dimension_spin.setValue(int(dimension))
            self.size_spin.setValue(int(size))
            self._refresh_n_nodes()
        finally:
            self._updating = False

        # Reconstruit la grille avec les nouveaux réglages.
        self._on_apply_grid()
        # Demande à MainWindow de focaliser l'onglet adéquat.
        self.focus_viewport.emit(viewport)

    def _build_grid_group(self) -> QGroupBox:
        box = QGroupBox("Grille")
        form = QFormLayout(box)

        self.topology_combo = QComboBox()
        self.topology_combo.addItems(["cubic", "tetrahedral", "random"])
        self.topology_combo.setToolTip(
            "cubic       : grille régulière (z = 2·d, bords périodiques).\n"
            "tetrahedral : réseau diamant (z = 4).\n"
            "random      : nuage de points + triangulation de Delaunay "
            "(z ≈ 14)."
        )
        form.addRow("Topologie", self.topology_combo)

        self.dimension_spin = QSpinBox()
        self.dimension_spin.setRange(2, 3)
        self.dimension_spin.setValue(3)
        form.addRow("Dimension", self.dimension_spin)

        self.size_spin = QSpinBox()
        # Plage large : 5 → 301 (≈ 27 M nœuds en 3D) ; au-delà la
        # simulation cesse d'être temps réel mais l'UI n'interdit rien.
        self.size_spin.setRange(5, 301)
        self.size_spin.setSingleStep(2)
        self.size_spin.setValue(31)
        self.size_spin.setToolTip(
            "Taille linéaire de la grille (en nœuds).\n"
            "Mémoire : N³ × 16 octets en 3D. 31³ ≈ 0,5 Mo, 101³ ≈ 16 Mo.\n"
            "Au-delà de ~81³, le temps réel devient difficile."
        )
        form.addRow("Taille (N)", self.size_spin)

        self.n_nodes_label = QLabel("")
        self.n_nodes_label.setStyleSheet("color: #4a9eff; font-weight: bold;")
        form.addRow("Nœuds", self.n_nodes_label)

        self.apply_grid_btn = QPushButton("Reconstruire la grille")
        self.apply_grid_btn.clicked.connect(self._on_apply_grid)
        form.addRow(self.apply_grid_btn)

        self.topology_combo.currentTextChanged.connect(self._refresh_n_nodes)
        self.dimension_spin.valueChanged.connect(self._refresh_n_nodes)
        self.size_spin.valueChanged.connect(self._refresh_n_nodes)

        return box

    def _build_scenario_group(self) -> QGroupBox:
        box = QGroupBox("Scénario")
        self._scenario_layout = QVBoxLayout(box)

        top = QFormLayout()
        self.scenario_combo = QComboBox()
        self.scenario_combo.addItems(sorted(SCENARIOS.keys()))
        self.scenario_combo.currentTextChanged.connect(self._on_scenario_selected)
        top.addRow("Type", self.scenario_combo)
        self._scenario_layout.addLayout(top)

        # Sous-formulaire dynamique pour les paramètres
        self.scenario_params_box = QGroupBox("Paramètres")
        self.scenario_params_form = QFormLayout(self.scenario_params_box)
        self._scenario_layout.addWidget(self.scenario_params_box)

        return box

    def _build_model_group(self) -> QGroupBox:
        box = QGroupBox("Modèle physique")
        form = QFormLayout(box)

        self.model_combo = QComboBox()
        self.model_combo.addItems(sorted(MODELS.keys()))
        self.model_combo.currentTextChanged.connect(self._on_model_selected)
        form.addRow("Type", self.model_combo)

        # Règle de transfert : multi (§10.3) vs mono (§17)
        self.transfer_combo = QComboBox()
        self.transfer_combo.addItems(["multi", "mono"])
        self.transfer_combo.setToolTip(
            "multi (§10.3) : chaque paire de voisins échange à chaque tick.\n"
            "mono  (§17)  : chaque nœud choisit UN seul voisin par tick, "
            "direction de plus fort déficit.\n"
            "Seul mono permet l'émergence d'une asymétrie locale A_i."
        )
        self.transfer_combo.currentTextChanged.connect(
            self._on_transfer_mode_changed
        )
        form.addRow("Règle de transfert", self.transfer_combo)

        self.evolve_phi_btn = QPushButton("φ figé (π/2)")
        self.evolve_phi_btn.setCheckable(True)
        self.evolve_phi_btn.toggled.connect(self._on_evolve_phi_toggled)
        form.addRow(self.evolve_phi_btn)

        return box

    def _build_params_group(self) -> QGroupBox:
        box = QGroupBox("Paramètres physiques (modifiables live)")
        form = QFormLayout(box)

        self.R0_spin = self._dspin(0.1, 10.0, 0.1, 3)
        form.addRow("R₀ (réserve intacte)", self.R0_spin)

        self.Rmin_spin = self._dspin(0.0, 0.5, 0.005, 4)
        form.addRow("R_min (saturation)", self.Rmin_spin)

        self.kappa_spin = self._dspin(0.0, 1.0, 0.001, 4)
        form.addRow("κ (drainage)", self.kappa_spin)

        self.alpha_spin = self._dspin(0.0, 1.0, 0.01, 3)
        form.addRow("α (redistribution)", self.alpha_spin)

        self.Fmax_spin = self._dspin(0.0, 1.0, 0.001, 4)
        form.addRow("F_max (plafond flux)", self.Fmax_spin)

        self.tauret_spin = self._dspin(0.1, 1000.0, 0.5, 2)
        form.addRow("τ_ret (rétention φ)", self.tauret_spin)

        for w in (
            self.R0_spin, self.Rmin_spin, self.kappa_spin,
            self.alpha_spin, self.Fmax_spin, self.tauret_spin,
        ):
            w.valueChanged.connect(self._on_param_changed)

        hint = QLabel(
            "Les paramètres s'appliquent à la prochaine frame, sans reset."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #888; font-size: 10px;")
        form.addRow(hint)

        return box

    # ------------------------------------------------------------------
    # Factory utilitaire
    # ------------------------------------------------------------------

    def _dspin(self, lo: float, hi: float, step: float, decimals: int) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(decimals)
        return s

    # ------------------------------------------------------------------
    # Synchronisation d'état
    # ------------------------------------------------------------------

    def _sync_from_sim(self) -> None:
        """Met les widgets dans l'état du simulateur sans déclencher les
        signaux de retour."""
        self._updating = True
        try:
            # --- Grille -------------------------------------------------
            topo = getattr(self.sim.grid, "name", "cubic")
            idx = self.topology_combo.findText(topo)
            if idx >= 0:
                self.topology_combo.setCurrentIndex(idx)
            dim = getattr(self.sim.grid, "dimension", 3)
            self.dimension_spin.setValue(int(dim))
            size = getattr(self.sim.grid, "size", 0)
            if size:
                self.size_spin.setValue(int(size))
            self._refresh_n_nodes()

            # --- Scénario ----------------------------------------------
            scen_key = self._current_scenario_key()
            if scen_key:
                i = self.scenario_combo.findText(scen_key)
                if i >= 0:
                    self.scenario_combo.setCurrentIndex(i)
            self._populate_scenario_params(self.sim.scenario)

            # --- Modèle ------------------------------------------------
            mod_key = self._current_model_key()
            if mod_key:
                i = self.model_combo.findText(mod_key)
                if i >= 0:
                    self.model_combo.setCurrentIndex(i)
            evolve = bool(getattr(self.sim.model, "evolve_phi", False))
            self.evolve_phi_btn.setChecked(evolve)
            self._update_phi_btn_text(evolve)

            # Mode de transfert (multi / mono)
            mode = getattr(self.sim.model, "transfer_mode", "multi")
            i = self.transfer_combo.findText(mode)
            if i >= 0:
                self.transfer_combo.setCurrentIndex(i)
            self.transfer_combo.setEnabled(
                hasattr(self.sim.model, "transfer_mode")
            )

            # --- Paramètres --------------------------------------------
            p = self.sim.params
            self.R0_spin.setValue(p.R0)
            self.Rmin_spin.setValue(p.R_min)
            self.kappa_spin.setValue(p.kappa)
            self.alpha_spin.setValue(p.alpha)
            self.Fmax_spin.setValue(p.F_max)
            self.tauret_spin.setValue(p.tau_ret)
        finally:
            self._updating = False

    def _current_scenario_key(self) -> Optional[str]:
        for k, cls in SCENARIOS.items():
            if isinstance(self.sim.scenario, cls):
                return k
        return None

    def _current_model_key(self) -> Optional[str]:
        for k, cls in MODELS.items():
            if isinstance(self.sim.model, cls):
                return k
        return None

    def _refresh_n_nodes(self) -> None:
        topo = self.topology_combo.currentText()
        size = self.size_spin.value()
        dim = self.dimension_spin.value()
        try:
            g = make_grid(topo, size=size, dimension=dim)
            self.n_nodes_label.setText(f"{g.n_nodes:,}".replace(",", " "))
        except Exception as exc:  # pragma: no cover (UI defensive)
            self.n_nodes_label.setText(f"— ({exc})")
        # Dimension n'a de sens que pour "cubic"
        self.dimension_spin.setEnabled(topo == "cubic")

    # ------------------------------------------------------------------
    # Callbacks grille
    # ------------------------------------------------------------------

    def _on_apply_grid(self) -> None:
        """Reconstruit entièrement un Simulator avec la nouvelle grille."""
        topo = self.topology_combo.currentText()
        size = int(self.size_spin.value())
        dim = int(self.dimension_spin.value())
        grid = make_grid(topo, size=size, dimension=dim)

        # On garde le scénario, le modèle et les paramètres actuels
        new_sim = Simulator(
            grid=grid,
            scenario=self.sim.scenario,
            model=self.sim.model,
            params=self.sim.params,
        )
        self.sim = new_sim
        self.grid_changed.emit(new_sim)
        self._refresh_n_nodes()

    # ------------------------------------------------------------------
    # Callbacks scénario
    # ------------------------------------------------------------------

    def _on_scenario_selected(self, name: str) -> None:
        if self._updating:
            return
        cls = SCENARIOS.get(name)
        if cls is None:
            return
        # Instancie avec les valeurs par défaut de la classe
        scenario = cls()
        self.sim.scenario = scenario
        self._populate_scenario_params(scenario)
        self.scenario_changed.emit(scenario)

    def _populate_scenario_params(self, scenario) -> None:
        """Construit dynamiquement un formulaire pour les paramètres du
        scénario courant."""
        # Vide l'ancien formulaire
        while self.scenario_params_form.rowCount() > 0:
            self.scenario_params_form.removeRow(0)
        self._scenario_param_widgets.clear()

        params = scenario.parameters() if scenario else {}
        if not params:
            self.scenario_params_form.addRow(QLabel("(aucun paramètre)"))
            return

        for key, value in params.items():
            widget: QWidget
            if isinstance(value, bool):
                # QCheckBox plutôt que spinbox
                from PyQt6.QtWidgets import QCheckBox
                widget = QCheckBox()
                widget.setChecked(value)
                widget.toggled.connect(
                    lambda v, k=key: self._apply_scenario_param(k, v)
                )
            elif isinstance(value, int) and not isinstance(value, bool):
                widget = QSpinBox()
                widget.setRange(-1000, 1000)
                widget.setValue(value)
                widget.valueChanged.connect(
                    lambda v, k=key: self._apply_scenario_param(k, v)
                )
            elif isinstance(value, float):
                widget = QDoubleSpinBox()
                widget.setRange(-1e6, 1e6)
                widget.setDecimals(4)
                widget.setSingleStep(0.05)
                widget.setValue(value)
                widget.valueChanged.connect(
                    lambda v, k=key: self._apply_scenario_param(k, v)
                )
            else:
                widget = QLabel(str(value))
            self.scenario_params_form.addRow(key, widget)
            self._scenario_param_widgets[key] = widget

    def _apply_scenario_param(self, key: str, value) -> None:
        if self._updating:
            return
        # Modifie le scénario en place (les scénarios sont des objets
        # légers : on peut aussi en reconstruire un si besoin).
        setattr(self.sim.scenario, key, value)
        self.scenario_changed.emit(self.sim.scenario)

    # ------------------------------------------------------------------
    # Callbacks modèle
    # ------------------------------------------------------------------

    def _on_model_selected(self, name: str) -> None:
        if self._updating:
            return
        cls = MODELS.get(name)
        if cls is None:
            return
        model = cls()
        self.sim.model = model
        # Met à jour l'état des contrôles dépendants du modèle :
        # les modèles de référence statiques (Newton, GR) n'ont ni
        # ``evolve_phi`` ni ``transfer_mode``, il faut donc griser
        # les widgets correspondants pour éviter une UI trompeuse.
        evolve = bool(getattr(model, "evolve_phi", False))
        self._updating = True
        try:
            self.evolve_phi_btn.setChecked(evolve)
            self._update_phi_btn_text(evolve)
            self.evolve_phi_btn.setEnabled(hasattr(model, "evolve_phi"))

            mode = getattr(model, "transfer_mode", "multi")
            idx = self.transfer_combo.findText(mode)
            if idx >= 0:
                self.transfer_combo.setCurrentIndex(idx)
            self.transfer_combo.setEnabled(hasattr(model, "transfer_mode"))
        finally:
            self._updating = False
        self.model_changed.emit(model)

    def _on_evolve_phi_toggled(self, checked: bool) -> None:
        if self._updating:
            return
        if hasattr(self.sim.model, "evolve_phi"):
            self.sim.model.evolve_phi = bool(checked)
        self._update_phi_btn_text(checked)

    def _on_transfer_mode_changed(self, mode: str) -> None:
        """Bascule mono/multi en direct, sans reset de la simulation."""
        if self._updating:
            return
        if hasattr(self.sim.model, "transfer_mode"):
            self.sim.model.transfer_mode = str(mode)
        # On ne réémet pas model_changed : on modifie l'instance en place.

    def _update_phi_btn_text(self, checked: bool) -> None:
        self.evolve_phi_btn.setText(
            "φ évolue (dynamique inertielle)" if checked else "φ figé (π/2)"
        )

    # ------------------------------------------------------------------
    # Callbacks paramètres physiques
    # ------------------------------------------------------------------

    def _on_param_changed(self, _value: float) -> None:
        if self._updating:
            return
        p = self.sim.params
        p.R0 = self.R0_spin.value()
        p.R_min = self.Rmin_spin.value()
        p.kappa = self.kappa_spin.value()
        p.alpha = self.alpha_spin.value()
        p.F_max = self.Fmax_spin.value()
        p.tau_ret = self.tauret_spin.value()
        try:
            p.validate()
        except ValueError:
            # On laisse passer : l'utilisateur est au milieu d'un réglage
            # et la prochaine saisie corrigera.
            return
        self.params_changed.emit()
