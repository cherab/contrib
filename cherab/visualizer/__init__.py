"""
A simple scenegraph visualiser for development purposes.

Converts all supported primitives and observers in the scene into meshes
using the trimesh library, and then visualises these with a range of
different viewers.
"""
from . import conversions
from .plot import plot_pyvista, plot_trimesh, plot_plotly

__all__ = ["conversions", "plot_pyvista", "plot_trimesh", "plot_plotly"]
