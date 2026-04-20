"""Viewports temps réel : chacun expose .setup(sim) et .update(sim).

Contrairement aux visualizers Plotly (qui re-rendent une figure
complète), les viewports Qt maintiennent un état graphique persistant
et ne mettent à jour que ce qui change (données de mesh, scalaires,
lignes de plot) — essentiel pour tourner à 30 Hz avec des grilles 3D.
"""

from ddd.ui.qt.viewports.base import Viewport
from ddd.ui.qt.viewports.viewport_3d import Viewport3D
from ddd.ui.qt.viewports.viewport_graph import ViewportGraph
from ddd.ui.qt.viewports.viewport_slice import ViewportSlice
from ddd.ui.qt.viewports.viewport_profile import ViewportProfile
from ddd.ui.qt.viewports.viewport_timeseries import ViewportTimeseries

__all__ = [
    "Viewport",
    "Viewport3D",
    "ViewportGraph",
    "ViewportSlice",
    "ViewportProfile",
    "ViewportTimeseries",
]
