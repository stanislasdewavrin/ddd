"""Fenêtre principale Qt : orchestration de la boucle temps réel.

Design
------
* Un seul ``QTimer`` à ~120 fps pilote toute la simulation.
* À chaque tick, le :class:`Simulator` avance de N pas (``steps_per_frame``)
  puis chaque viewport actif appelle ``update_frame(sim)``.
* Les viewports sont regroupés dans un ``QTabWidget`` pour basculer entre
  vues 2D/3D/séries temporelles sans fermer la fenêtre.
* Le panneau de contrôle latéral (:class:`ControlPanel`) permet d'ajuster
  les paramètres **en direct**, sans interrompre la simulation.

Commandes clavier
-----------------
* ``Espace`` : play / pause
* ``S``      : un seul pas
* ``R``      : reset
* ``1-4``    : bascule entre onglets
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QAction, QFont, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QDockWidget,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QSlider,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ddd.core.simulator import Simulator
from ddd.ui.qt.control_panel import ControlPanel
from ddd.ui.qt.viewports import (
    Viewport,
    Viewport3D,
    ViewportGraph,
    ViewportProfile,
    ViewportSlice,
    ViewportTimeseries,
)

if TYPE_CHECKING:
    pass


class MainWindow(QMainWindow):
    """Fenêtre principale pilotée par un QTimer temps réel."""

    def __init__(self, sim: Simulator) -> None:
        super().__init__()
        self.sim = sim

        # Paramètres d'animation (doivent exister AVANT _build_toolbar)
        self.steps_per_frame = 1

        self.setWindowTitle("DDD — Discret Drainage Dynamic — explorateur temps réel")
        self.resize(1600, 950)

        # ------------------------------------------------------------------
        # Zone centrale : barre de lecture (gros boutons) + onglets
        # ------------------------------------------------------------------
        central = QWidget(self)
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)

        # Barre de lecture en haut (gros bouton PLAY bien visible)
        central_layout.addWidget(self._build_playbar())

        # Onglets des viewports (ordre par échelle : micro → macro)
        self.tabs = QTabWidget(self)
        self.viewports: List[Viewport] = []
        self._add_viewport(ViewportGraph())       # échelle micro : nœuds + liens
        self._add_viewport(ViewportSlice())       # échelle méso : tranche 2D
        self._add_viewport(Viewport3D())          # échelle méso : volume
        self._add_viewport(ViewportProfile())     # échelle macro : profil radial
        self._add_viewport(ViewportTimeseries())  # global : séries temporelles
        self.tabs.currentChanged.connect(self._on_tab_changed)
        central_layout.addWidget(self.tabs, stretch=1)

        self.setCentralWidget(central)

        # ------------------------------------------------------------------
        # Panneau de contrôle (dock latéral)
        # ------------------------------------------------------------------
        self.control_panel = ControlPanel(self.sim, self)
        self.control_panel.grid_changed.connect(self._on_grid_changed)
        self.control_panel.scenario_changed.connect(self._on_scenario_changed)
        self.control_panel.model_changed.connect(self._on_model_changed)
        self.control_panel.params_changed.connect(self._on_params_changed)
        self.control_panel.focus_viewport.connect(self._on_focus_viewport)

        dock = QDockWidget("Contrôles", self)
        dock.setWidget(self.control_panel)
        dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea
            | Qt.DockWidgetArea.RightDockWidgetArea
        )
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
        )
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)

        # ------------------------------------------------------------------
        # Raccourcis clavier globaux
        # ------------------------------------------------------------------
        self._install_shortcuts()

        # ------------------------------------------------------------------
        # Barre d'état
        # ------------------------------------------------------------------
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self._status_label = QLabel("Prêt.")
        self.status.addPermanentWidget(self._status_label)

        # ------------------------------------------------------------------
        # Timer temps réel
        # ------------------------------------------------------------------
        self.timer = QTimer(self)
        # QTimer est en millisecondes (précision entière). 8 ms = 125 Hz,
        # aussi proche de 120 fps qu'on peut sans passer à Qt::PreciseTimer
        # + timer natif haute résolution.
        self.timer.setInterval(8)  # ~125 fps (8.33 ms ≈ 120 Hz)
        self.timer.timeout.connect(self._frame)

        # Setup initial des viewports : on diffère APRÈS le premier affichage,
        # sinon PyVista/VTK peut crasher (contexte OpenGL pas encore prêt).
        QTimer.singleShot(0, self._setup_all_viewports)
        self._refresh_status()

    # ------------------------------------------------------------------
    # Construction UI
    # ------------------------------------------------------------------

    def _add_viewport(self, vp: Viewport) -> None:
        self.viewports.append(vp)
        self.tabs.addTab(vp, vp.title)

    def _build_playbar(self) -> QWidget:
        """Barre de lecture avec un GROS bouton PLAY vert bien visible."""
        bar = QFrame()
        bar.setObjectName("PlayBar")
        bar.setStyleSheet(
            "QFrame#PlayBar { background-color: #262626; "
            "border-bottom: 1px solid #444; }"
        )
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(14)

        # -------- GROS BOUTON PLAY / PAUSE --------
        self.play_btn = QPushButton("▶  PLAY")
        self.play_btn.setCheckable(True)
        self.play_btn.setMinimumHeight(56)
        self.play_btn.setMinimumWidth(220)
        self.play_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        play_font = QFont()
        play_font.setPointSize(16)
        play_font.setBold(True)
        self.play_btn.setFont(play_font)
        self.play_btn.setObjectName("PlayButton")
        self.play_btn.setStyleSheet(
            """
            QPushButton#PlayButton {
                background-color: #2ecc71;
                color: white;
                border: 2px solid #27ae60;
                border-radius: 8px;
                padding: 8px 24px;
            }
            QPushButton#PlayButton:hover {
                background-color: #27ae60;
            }
            QPushButton#PlayButton:checked {
                background-color: #e67e22;
                border: 2px solid #d35400;
            }
            QPushButton#PlayButton:checked:hover {
                background-color: #d35400;
            }
            """
        )
        self.play_btn.toggled.connect(self._on_play_toggled)
        layout.addWidget(self.play_btn)

        # -------- STEP --------
        self.step_btn = QPushButton("⏭  Step")
        self.step_btn.setMinimumHeight(56)
        self.step_btn.setMinimumWidth(110)
        self.step_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        step_font = QFont()
        step_font.setPointSize(12)
        self.step_btn.setFont(step_font)
        self.step_btn.clicked.connect(self._on_step)
        layout.addWidget(self.step_btn)

        # -------- RESET --------
        self.reset_btn = QPushButton("⟲  Reset")
        self.reset_btn.setMinimumHeight(56)
        self.reset_btn.setMinimumWidth(110)
        self.reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_btn.setFont(step_font)
        self.reset_btn.clicked.connect(self._on_reset)
        layout.addWidget(self.reset_btn)

        # -------- Séparateur --------
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setStyleSheet("color: #444;")
        layout.addWidget(sep)

        # -------- Vitesse --------
        speed_label_title = QLabel("Vitesse (pas/frame)")
        speed_label_title.setStyleSheet("color: #e0e0e0; font-size: 12px;")
        layout.addWidget(speed_label_title)

        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(1, 50)
        self.speed_slider.setValue(self.steps_per_frame)
        self.speed_slider.setMinimumWidth(180)
        self.speed_slider.valueChanged.connect(self._on_speed_changed)
        layout.addWidget(self.speed_slider)

        self.speed_label = QLabel(str(self.steps_per_frame))
        self.speed_label.setMinimumWidth(30)
        self.speed_label.setStyleSheet(
            "color: #4a9eff; font-size: 14px; font-weight: bold;"
        )
        layout.addWidget(self.speed_label)

        layout.addStretch(1)
        return bar

    def _install_shortcuts(self) -> None:
        """Raccourcis clavier pour play/pause/step/reset."""
        sc_play = QShortcut(QKeySequence(Qt.Key.Key_Space), self)
        sc_play.activated.connect(lambda: self.play_btn.toggle())
        sc_step = QShortcut(QKeySequence("S"), self)
        sc_step.activated.connect(self._on_step)
        sc_reset = QShortcut(QKeySequence("R"), self)
        sc_reset.activated.connect(self._on_reset)

    # ------------------------------------------------------------------
    # Cycle de vie simulateur
    # ------------------------------------------------------------------

    def _setup_all_viewports(self) -> None:
        for vp in self.viewports:
            try:
                vp.setup(self.sim)
            except Exception as exc:  # pragma: no cover
                import traceback
                print(
                    f"[Viewport {vp.title}] erreur setup : {exc}\n"
                    + traceback.format_exc()
                )

    def _update_all_viewports(self) -> None:
        # Optimisation future : ne rafraîchir que l'onglet visible.
        # Pour l'instant on rafraîchit tout pour garder les vues cohérentes.
        current = self.tabs.currentWidget()
        if isinstance(current, Viewport):
            try:
                current.update_frame(self.sim)
            except Exception as exc:  # pragma: no cover
                import traceback
                print(
                    f"[Viewport {current.title}] erreur update : {exc}\n"
                    + traceback.format_exc()
                )

    def _frame(self) -> None:
        """Appelée par le QTimer : avance la sim + rafraîchit la vue."""
        for _ in range(self.steps_per_frame):
            self.sim.step()
        self._update_all_viewports()
        self._refresh_status()

    def _refresh_status(self) -> None:
        d = self.sim.diagnostics
        tick = self.sim.state.tick
        r_total = d.R_total[-1] if d.R_total else float(self.sim.state.R.sum())
        r_center = d.R_center[-1] if d.R_center else 0.0
        self._status_label.setText(
            f"tick = {tick:6d}   |   R_total = {r_total:12.4f}   "
            f"|   R_centre = {r_center:8.5f}   |   {len(d.ticks)} échantillons"
        )

    # ------------------------------------------------------------------
    # Callbacks de la toolbar
    # ------------------------------------------------------------------

    def _on_play_toggled(self, checked: bool) -> None:
        if checked:
            self.play_btn.setText("⏸  PAUSE")
            self.timer.start()
        else:
            self.play_btn.setText("▶  PLAY")
            self.timer.stop()

    def _on_step(self) -> None:
        self.sim.step()
        self._update_all_viewports()
        self._refresh_status()

    def _on_reset(self) -> None:
        was_running = self.timer.isActive()
        if was_running:
            self.timer.stop()
        self.sim.reset()
        self._setup_all_viewports()
        self._refresh_status()
        if was_running:
            self.timer.start()

    def _on_speed_changed(self, value: int) -> None:
        self.steps_per_frame = int(value)
        self.speed_label.setText(str(value))

    def _on_tab_changed(self, _index: int) -> None:
        # Rafraîchit le viewport qui vient d'être affiché pour
        # éviter d'afficher un écran vide si on le découvre en cours de
        # simulation.
        self._update_all_viewports()

    # ------------------------------------------------------------------
    # Callbacks du panneau de contrôle
    # ------------------------------------------------------------------

    def _on_grid_changed(self, new_sim: Simulator) -> None:
        """La topologie ou la taille a changé : nouvelle simulation."""
        was_running = self.timer.isActive()
        if was_running:
            self.timer.stop()
        self.sim = new_sim
        self._setup_all_viewports()
        self._refresh_status()
        if was_running:
            self.timer.start()

    def _on_scenario_changed(self, scenario) -> None:
        self.sim.scenario = scenario
        # Pas de re-setup (la grille ne change pas) mais on rafraîchit
        # le viewport pour que l'effet du nouveau scénario soit visible
        # immédiatement même en pause.
        self._update_all_viewports()
        self._refresh_status()

    def _on_model_changed(self, model) -> None:
        self.sim.model = model
        # Idem : modèle physique différent → on rafraîchit pour
        # recalculer le champ affiché sans attendre le prochain tick.
        self._update_all_viewports()
        self._refresh_status()

    def _on_params_changed(self) -> None:
        """Les paramètres physiques (κ, α, F_max, R_min...) ont changé."""
        # Les paramètres sont partagés par référence via sim.state.params,
        # donc le core les utilise déjà. On force quand même un refresh
        # visuel pour que l'utilisateur voie l'effet immédiatement en
        # pause (sinon il faut attendre la prochaine frame de la timer).
        self._update_all_viewports()

    def _on_focus_viewport(self, title: str) -> None:
        """Sélectionne l'onglet dont le titre correspond (match partiel)."""
        for idx in range(self.tabs.count()):
            if self.tabs.tabText(idx).startswith(title[:5]):
                self.tabs.setCurrentIndex(idx)
                return
        # Fallback : match exact
        for idx in range(self.tabs.count()):
            if self.tabs.tabText(idx) == title:
                self.tabs.setCurrentIndex(idx)
                return

    # ------------------------------------------------------------------
    # Arrêt propre
    # ------------------------------------------------------------------

    def closeEvent(self, event):
        """Libère proprement le contexte OpenGL des viewports PyVista.

        Les warnings ``wglMakeCurrent failed in Clean(), error: 6`` sur
        Windows viennent du fait que Qt détruit le widget natif (et donc
        son HWND) avant que VTK n'ait pu faire son cleanup. VTK tente
        alors un ``wglMakeCurrent`` sur une handle invalide et journalise
        l'erreur.

        Ordre correct :
          1. Stopper le ``QTimer`` — sinon il peut déclencher ``render()``
             pendant qu'on libère le contexte.
          2. Appeler ``plotter.close()`` sur chaque viewport tant que
             leur widget natif existe encore (cleanup VTK avec HWND
             valide).
          3. Laisser Qt faire son ``closeEvent`` par défaut.
        """
        try:
            self.timer.stop()
        except Exception:
            pass

        for vp in self.viewports:
            plotter = getattr(vp, "plotter", None)
            if plotter is None:
                continue
            try:
                plotter.close()
            except Exception:
                pass
            # Certaines versions de pyvistaqt exposent ``Finalize`` sur
            # le render window : on le déclenche aussi pour relâcher les
            # ressources GL avant destruction Qt.
            try:
                render_window = plotter.ren_win
                if render_window is not None:
                    render_window.Finalize()
            except Exception:
                pass

        super().closeEvent(event)
