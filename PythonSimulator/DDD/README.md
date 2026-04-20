# DDD — Discret Drainage Dynamic

**Simulateur open source pour la Théorie de la Trame Discrète**
(Stanislas Dewavrin, version intégrée avril 2026).

L'acronyme **DDD** — *Discret Drainage Dynamic* — désigne le cadre
numérique : on exécute tick par tick la dynamique locale de drainage /
redistribution / saturation sur une trame relationnelle discrète, et on
regarde ce qui émerge aux échelles méso et macro (profil radial, potentiel
newtonien effectif, sillage photonique, rotationnel magnétique, etc.).

---

## Objectifs de conception

Cette plateforme est pensée pour que **n'importe quel contributeur** puisse
facilement :

1. **Ajouter une méthode de visualisation** — créer une classe dans
   `ddd/visualizers/` qui hérite de `Visualizer`.
2. **Ajouter un scénario** — masse fixe, masse mobile, forme complexe,
   distribution de densité arbitraire — en héritant de `Scenario` dans
   `ddd/scenarios/`.
3. **Ajouter un modèle alternatif** pour comparaison (Newton, Schwarzschild
   faible, autre théorie discrète) — en héritant de `Model` dans
   `ddd/models/`.
4. **Changer la taille et la topologie de la grille** à la volée depuis l'UI.

L'architecture est volontairement orthogonale : les quatre axes
(grille / scénario / modèle / visualizer) se composent librement.

---

## Lancement rapide

Deux UI cohabitent, pour deux usages différents :

### 1. Explorateur temps réel (desktop) — *recommandé*

Une fenêtre native PyQt6 + PyVista : simulation qui tourne en continu,
iso-surfaces 3D interactives, tranche 2D, profil radial avec fit log-log
live, séries temporelles, vue micro (nœuds + arêtes). Paramètres physiques
modifiables à la volée sans reset.

**Windows** : double-clique sur `launch.bat`.
**macOS / Linux** : depuis un Terminal, `./launch.sh` (la première fois,
peut nécessiter `chmod +x launch.sh`).

Raccourcis clavier : `Espace` play/pause, `S` un pas, `R` reset.

### 2. Version navigateur (Streamlit)

Pratique pour partager un lien, pour des captures ou pour explorer des
scénarios en mode batch (on lance N ticks puis on regarde).

**Windows** : `launch-web.bat`.
**macOS / Linux** : `./launch-web.sh`.

### Lancement manuel

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt

python -m ddd.ui.desktop           # temps réel (PyQt6 + PyVista)
# OU
streamlit run ddd/ui/app.py        # version navigateur
```

## Lancer les tests

```bash
pytest tests/ -v
```

Les tests valident les invariants théoriques :
- conservation zero-sum des flux multi-transfert (§5.1) ;
- conservation zero-sum du flux mono-transfert (§17) ;
- loi de budget T² + I² = χ (§6) ;
- profil radial δ ~ A/r en 3D (§12).

---

## Architecture

```
ddd/
├── core/              # Grilles, champs, règles locales, boucle de simulation
│   ├── grid.py        # Grid (abstract), CubicGrid, TetrahedralGrid, RandomGrid
│   ├── fields.py      # Structure FieldState (R, chi, delta, T, I, phi)
│   ├── rules.py       # Règles locales : drainage, flux multi, flux mono, saturation
│   └── simulator.py   # Boucle de simulation
├── scenarios/         # Sources d'excitation et conditions initiales
│   ├── base.py        # Scenario (abstract)
│   ├── source_fixe.py # Masse ponctuelle fixe au centre
│   └── masse_mobile.py# Masse ponctuelle se déplaçant à vitesse constante
├── models/            # Le modèle de trame + modèles de comparaison
│   ├── base.py        # Model (abstract)
│   ├── trame_discrete.py # Le cadre de Dewavrin (multi ou mono-transfert)
│   └── newton.py      # Potentiel newtonien classique (pour comparaison)
├── visualizers/       # 2D, 3D, micro / méso / macro
│   ├── base.py        # Visualizer (abstract)
│   ├── view_2d.py     # Tranches 2D (heatmap)
│   ├── view_3d.py     # Volume / iso-surfaces
│   ├── microscopic.py # Nœuds individuels et flux par tick
│   ├── mesoscopic.py  # Profils stationnaires, sillages
│   └── macroscopic.py # χ(r), δ(r), potentiel émergent, déviation photonique
└── ui/
    ├── app.py         # Application Streamlit (version navigateur)
    ├── desktop.py     # Entry point Qt (explorateur temps réel)
    └── qt/            # Implémentation PyQt6 + PyVista
        ├── main_window.py   # Fenêtre + QTimer animation loop
        ├── control_panel.py # Dock latéral (paramètres live, presets d'échelle)
        └── viewports/       # Viewports temps réel
            ├── base.py              # Viewport (abstract)
            ├── viewport_graph.py    # Micro : nœuds + arêtes (PyVista)
            ├── viewport_slice.py    # Tranche 2D (matplotlib)
            ├── viewport_3d.py       # Iso-surfaces 3D (PyVista)
            ├── viewport_profile.py  # Profil radial + fit log-log live
            └── viewport_timeseries.py # R_centre / R_total / drainage
```

---

## Ajouter un scénario (exemple)

```python
# ddd/scenarios/double_masse.py
import numpy as np
from ddd.scenarios.base import Scenario

class DoubleMasseFixe(Scenario):
    """Deux masses ponctuelles fixes, séparées de `separation` nœuds."""

    name = "double_masse_fixe"

    def __init__(self, intensity: float = 1.0, separation: int = 10):
        self.intensity = intensity
        self.separation = separation

    def excitation_field(self, grid, tick: int) -> np.ndarray:
        E = grid.allocate_field(0.0)
        cx, cy, cz = grid.center_indices()
        s = self.separation // 2
        E[cx - s, cy, cz] = self.intensity
        E[cx + s, cy, cz] = self.intensity
        return E
```

Le fichier est automatiquement détecté par l'UI au redémarrage.

---

## Ajouter un visualizer (exemple)

```python
# ddd/visualizers/spectre.py
from ddd.visualizers.base import Visualizer

class SpectreRadial(Visualizer):
    """Transformée de Fourier du profil radial de δ."""
    name = "spectre_radial"
    scale = "macroscopic"

    def render(self, state, grid, scenario):
        # retourne une figure plotly / matplotlib
        ...
```

---

## Statut théorique

Ce simulateur implémente les sections **4, 5, 6, 7, 10, 11, 12, 17** du
document théorique avec fidélité mathématique (règle multi-transfert §10
et règle mono-transfert §17, conservation stricte, saturation, profil
radial de Gauss discret). Les sections 13–18 (masse comme auto-piégeage,
inertie, magnétisme émergent par rot(J), spin, fermions) sont présentes
comme **hooks d'extension** : l'architecture permet de les brancher, mais
leur implémentation complète relève d'un programme de recherche.

## Licence

MIT.
