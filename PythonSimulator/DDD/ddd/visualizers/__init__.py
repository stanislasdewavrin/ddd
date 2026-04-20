"""Visualizers : vues 2D, 3D, et échelles micro / méso / macro.

Chaque visualizer déclare son échelle via l'attribut `scale` :
    - "microscopic" : nœuds individuels, flux par tick
    - "mesoscopic"  : profils stationnaires, sillages
    - "macroscopic" : lois effectives continues (χ(r), déviation photonique)

Pour ajouter un visualizer, créer une classe qui hérite de
:class:`trame.visualizers.base.Visualizer` et l'enregistrer ici.
"""

from ddd.visualizers.base import Visualizer
from ddd.visualizers.view_2d import Slice2D
from ddd.visualizers.view_3d import Volume3D
from ddd.visualizers.microscopic import Microscopic
from ddd.visualizers.mesoscopic import Mesoscopic
from ddd.visualizers.macroscopic import Macroscopic

# Registre des visualizers disponibles pour l'UI.
VISUALIZERS = {
    "slice_2d": Slice2D,
    "volume_3d": Volume3D,
    "microscopic": Microscopic,
    "mesoscopic": Mesoscopic,
    "macroscopic": Macroscopic,
}

__all__ = [
    "Visualizer",
    "Slice2D",
    "Volume3D",
    "Microscopic",
    "Mesoscopic",
    "Macroscopic",
    "VISUALIZERS",
]
