"""DDD — Discret Drainage Dynamic : simulateur open source.

Plateforme de test numérique pour la **Théorie de la Trame Discrète**
(Stanislas Dewavrin, avril 2026). L'acronyme DDD — *Discret Drainage
Dynamic* — désigne le simulateur en tant qu'outil : il exécute tick par
tick la dynamique locale de drainage / redistribution / saturation
sur une trame relationnelle discrète.

Sous-modules :
    core         — grille, champs, règles locales, boucle de simulation.
    scenarios    — sources d'excitation (masse fixe, masse mobile, ...).
    models       — trame discrète (le cadre) + modèles de comparaison.
    visualizers  — vues 2D, 3D, micro / méso / macro.
    ui           — application Qt (desktop) + Streamlit (web).
"""

__version__ = "0.2.0"
