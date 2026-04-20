"""Application desktop temps réel basée sur PyQt6 + PyVista.

Conçue pour l'**exploration interactive** : la simulation tourne en
boucle continue (QTimer ~120 Hz), chaque viewport se redessine à chaque
frame, et tous les paramètres (κ, α, F_max, intensité de la source...)
peuvent être modifiés à chaud sans interrompre la simulation.

Lancement : ``python -m trame.ui.desktop`` ou ``./launch.sh``.
"""
