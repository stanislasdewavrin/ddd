"""Point d'entrée de l'application Qt desktop.

Lance la :class:`MainWindow` avec une configuration raisonnable par
défaut : grille cubique 31³, source fixe au centre, modèle trame
discrète, 30 fps.

Utilisation
-----------
Depuis la racine du projet, après activation du venv ::

    python -m trame.ui.desktop

Ou via le script de lancement :

    launch.bat  (Windows)
    launch.sh   (Mac/Linux)
"""

from __future__ import annotations

import os
import sys
import traceback

# ----- Critique : force qtpy / pyvistaqt à utiliser PyQt6, sinon ils
# peuvent tomber sur un autre binding Qt installé dans l'environnement
# et crasher à l'ouverture de la fenêtre 3D.
os.environ.setdefault("QT_API", "pyqt6")

# Import PyQt6 AVANT pyvista pour que VTK pioche le bon binding Qt.
from PyQt6.QtWidgets import QApplication, QMessageBox

from ddd.core.fields import Parameters
from ddd.core.grid import make_grid
from ddd.core.simulator import Simulator
from ddd.models import TrameDiscrete
from ddd.scenarios import SourceFixe
from ddd.ui.qt.main_window import MainWindow


def _print_diagnostics() -> None:
    """Affiche les versions pour faciliter le debug de crashes."""
    import platform
    print(f"Python        : {platform.python_version()} ({sys.executable})")
    print(f"Plateforme    : {platform.platform()}")
    for name in ("numpy", "PyQt6.QtCore", "pyvista", "pyvistaqt", "matplotlib"):
        try:
            mod = __import__(name, fromlist=["*"])
            ver = getattr(mod, "__version__", getattr(mod, "PYQT_VERSION_STR", "?"))
            print(f"  {name:16s} : {ver}")
        except Exception as exc:
            print(f"  {name:16s} : ABSENT ({exc})")
    print()


def build_default_simulator() -> Simulator:
    """Construit une simulation de démarrage raisonnable."""
    grid = make_grid("cubic", size=31, dimension=3)
    scenario = SourceFixe(intensity=1.0)
    model = TrameDiscrete(evolve_phi=False)
    params = Parameters()
    return Simulator(grid=grid, scenario=scenario, model=model, params=params)


def main() -> int:
    # Diagnostic : on imprime la version des paquets critiques pour
    # faciliter le debug en cas d'écran noir / crash silencieux.
    _print_diagnostics()

    # Hook d'exceptions : toute erreur non rattrapée remonte dans la
    # console + une QMessageBox (sinon PyQt6 quitte silencieusement).
    def _excepthook(etype, value, tb):
        msg = "".join(traceback.format_exception(etype, value, tb))
        print("\n===== ERREUR NON RATTRAPÉE =====\n" + msg, file=sys.stderr)
        try:
            QMessageBox.critical(None, "DDD — erreur", msg)
        except Exception:
            pass
        sys.__excepthook__(etype, value, tb)

    sys.excepthook = _excepthook

    app = QApplication(sys.argv)
    app.setApplicationName("DDD")
    app.setOrganizationName("DDD")

    # Thème sombre complet — on force le BLANC partout pour éviter les
    # textes illisibles (listes déroulantes, menus, spin-boxes...)
    app.setStyleSheet(
        """
        /* ----- Conteneurs ----- */
        QMainWindow, QWidget { background-color: #202020; color: #ffffff; }
        QDialog { background-color: #202020; color: #ffffff; }
        QDockWidget { color: #ffffff; }
        QDockWidget::title {
            background-color: #2a2a2a;
            color: #ffffff;
            padding: 4px;
        }

        /* ----- Groupes ----- */
        QGroupBox {
            color: #ffffff;
            border: 1px solid #444;
            border-radius: 4px;
            margin-top: 10px;
            padding-top: 10px;
            font-weight: bold;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 4px;
            color: #ffffff;
        }

        /* ----- Labels ----- */
        QLabel { color: #ffffff; background: transparent; }

        /* ----- Barres diverses ----- */
        QStatusBar { background-color: #2a2a2a; color: #ffffff; }
        QStatusBar QLabel { color: #ffffff; }

        /* ----- Onglets ----- */
        QTabWidget::pane { border: 1px solid #444; background: #1a1a1a; }
        QTabBar::tab {
            background: #2a2a2a;
            color: #ffffff;
            padding: 8px 16px;
            border: 1px solid #444;
            font-size: 13px;
        }
        QTabBar::tab:selected {
            background: #3a3a3a;
            border-bottom: 2px solid #4a9eff;
            color: #ffffff;
        }
        QTabBar::tab:hover { background: #333; }

        /* ----- Champs d'entrée ----- */
        QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
            background-color: #2a2a2a;
            color: #ffffff;
            border: 1px solid #555;
            border-radius: 3px;
            padding: 4px 6px;
            min-height: 20px;
            selection-background-color: #4a9eff;
            selection-color: #ffffff;
        }
        QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {
            border-color: #777;
        }
        QComboBox::drop-down {
            subcontrol-origin: padding;
            subcontrol-position: top right;
            width: 20px;
            border-left: 1px solid #555;
        }
        QComboBox::down-arrow {
            image: none;
            border-left: 4px solid transparent;
            border-right: 4px solid transparent;
            border-top: 5px solid #ffffff;
            width: 0; height: 0;
            margin-right: 6px;
        }
        /* La liste déroulante (popup) de QComboBox : forcer fond sombre
           ET texte blanc, sinon Windows met texte noir sur fond gris. */
        QComboBox QAbstractItemView {
            background-color: #2a2a2a;
            color: #ffffff;
            selection-background-color: #4a9eff;
            selection-color: #ffffff;
            border: 1px solid #555;
            outline: 0;
        }
        QComboBox QAbstractItemView::item {
            color: #ffffff;
            background-color: #2a2a2a;
            padding: 4px 8px;
            min-height: 22px;
        }
        QComboBox QAbstractItemView::item:selected,
        QComboBox QAbstractItemView::item:hover {
            background-color: #4a9eff;
            color: #ffffff;
        }

        /* Spin-box arrows */
        QSpinBox::up-button, QDoubleSpinBox::up-button,
        QSpinBox::down-button, QDoubleSpinBox::down-button {
            background: #3a3a3a;
            border: 1px solid #555;
            width: 18px;
        }
        QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
        QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {
            background: #4a4a4a;
        }
        QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
            border-left: 4px solid transparent;
            border-right: 4px solid transparent;
            border-bottom: 5px solid #ffffff;
            width: 0; height: 0;
        }
        QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
            border-left: 4px solid transparent;
            border-right: 4px solid transparent;
            border-top: 5px solid #ffffff;
            width: 0; height: 0;
        }

        /* ----- Menus déroulants génériques ----- */
        QMenu {
            background-color: #2a2a2a;
            color: #ffffff;
            border: 1px solid #555;
        }
        QMenu::item { padding: 6px 24px; color: #ffffff; }
        QMenu::item:selected {
            background-color: #4a9eff;
            color: #ffffff;
        }

        /* ----- Boutons standards ----- */
        QPushButton {
            background-color: #3a3a3a;
            color: #ffffff;
            border: 1px solid #555;
            border-radius: 3px;
            padding: 6px 14px;
            min-height: 20px;
        }
        QPushButton:hover { background-color: #4a4a4a; border-color: #777; }
        QPushButton:pressed { background-color: #2a2a2a; }
        QPushButton:checked {
            background-color: #4a9eff;
            color: #ffffff;
            border-color: #2a7ed9;
        }
        QPushButton:disabled { color: #777; background-color: #2a2a2a; }

        /* ----- Cases à cocher ----- */
        QCheckBox { color: #ffffff; spacing: 6px; }
        QCheckBox::indicator {
            width: 16px; height: 16px;
            border: 1px solid #666;
            border-radius: 2px;
            background: #2a2a2a;
        }
        QCheckBox::indicator:checked { background: #4a9eff; }

        /* ----- Sliders ----- */
        QSlider::groove:horizontal {
            background: #444;
            height: 6px;
            border-radius: 3px;
        }
        QSlider::handle:horizontal {
            background: #4a9eff;
            width: 16px;
            margin: -6px 0;
            border-radius: 8px;
        }
        QSlider::handle:horizontal:hover { background: #6bb3ff; }

        /* ----- ToolTips ----- */
        QToolTip {
            background-color: #2a2a2a;
            color: #ffffff;
            border: 1px solid #555;
        }

        /* ----- Scrollbars ----- */
        QScrollBar:vertical, QScrollBar:horizontal {
            background: #2a2a2a; border: none;
        }
        QScrollBar::handle { background: #555; border-radius: 4px; }
        QScrollBar::handle:hover { background: #777; }
        QScrollBar::add-line, QScrollBar::sub-line { background: none; }
        """
    )

    sim = build_default_simulator()
    window = MainWindow(sim)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
