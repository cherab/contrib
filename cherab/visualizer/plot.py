"""
Use a plotting framework to visualise the scenegraph.
"""
import numpy as np
from trimesh import Scene, util as tmu
from .conversions import make_meshes


def plot_pyvista(world, **plot_kwargs):
    """
    Use pyvista to visualise the scenegraph ``world``.

    This creates a single mesh out of a concatenation of meshes of all the
    objects in world, and calls its plot() method. ``**plot_kwargs`` are any
    keyword arguments which can be passed to ``pyvista.PolyData.plot()``.

    To use in a Jupyter notebook, install trame_jupyter_extension and
    run the following code before calling this function:

    .. code-block:: python

        >>> import pyvista as pv
        >>> pv.global_theme.trame.jupyter_extension.enabled = True
        >>> pv.global_theme.jupyter_backend = 'client'

    :param world: the scenegraph to visualise
    :param plot_kwargs: keyword arguments passed to ``pyvista.PolyData.plot()``
    """
    try:
        import pyvista as pv
    except ImportError as e:
        raise ImportError("PyVista is required for this function.") from e
    meshes = make_meshes(world)
    concat = tmu.concatenate(meshes)
    pvmesh = pv.make_tri_mesh(concat.vertices, concat.faces)
    pvmesh.plot(**plot_kwargs)


def plot_trimesh(world):
    """
    Use trimesh to visualise the scenegraph ``world``.

    This function returns a Scene object: call ``scene.show()`` to
    display it.

    :param world: the scenegraph to visualise.
    :return: a Scene object which can be displayed.
    """
    meshes = make_meshes(world)
    scene = Scene(meshes)
    # scene.show() doesn't work once scene goes out of scope:
    # return the object and let the caller call show().
    return scene


def plot_plotly(world, show_faces=True, show_edges=False,
                mesh3d_plotkws=None, edge_plotkws=None,
                plot_kwargs=None, widget=False,
                concat_meshes=False):
    """
    Use plotly to visualise the scenegraph ``world``.

    This produces a Figure graph object which can be plotted with
    ``plotly.iplot`` or ``plotly.offline.iplot``. Alternatively,
    install `anywidget` and pass ``widget=True`` to return a
    FigureWidget object which will be displayed as cell output in a
    Jupyter notebook.

    :param show_faces: whether to plot the mesh faces.
    :param mesh3d_plotkws: dict of kwargs to pass to plotly's Mesh3d.
    :param show_edges: whether to plot the triangle edges.
    :param edge_plotkws: dict of kwargs to pass to plotly's Scatter3d.
    :param plot_kwargs: dict of kwargs to pass to plotly's Figure
    :param widget: return a FigureWidget instance. Requires `anywidget`.
    :param concat_meshes: whether to concatenate all meshes into a single
                   object to plot. Faster, but doesn't allow distinguishing
                   objects by different colours.
    """
    if mesh3d_plotkws is None:
        mesh3d_plotkws = {}
    if edge_plotkws is None:
        edge_plotkws = {}
    if plot_kwargs is None:
        plot_kwargs = {}
    try:
        import plotly.graph_objs as go
    except ImportError as e:
        raise ImportError("The plotly package is required") from e
    meshes = make_meshes(world)
    if concat_meshes:
        meshes = [tmu.concatenate(meshes)]
    figdata = []
    for mesh in meshes:
        if show_faces:
            x, y, z = mesh.vertices.T
            i, j, k = mesh.faces.T
            meshplot = go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, **mesh3d_plotkws)
            figdata.append(meshplot)
        if show_edges:
            padding = np.full_like(mesh.triangles[:, 0, :], np.nan)[:, None, :]
            padded = np.concatenate((mesh.triangles, padding), axis=1)
            xt, yt, zt = padded.reshape((padded.shape[0] * padded.shape[1], padded.shape[2])).T
            wireframe = go.Scatter3d(x=xt, y=yt, z=zt, mode='lines', line={'color': 'black'},
                                     showlegend=False, **edge_plotkws)
            figdata.append(wireframe)
    fig = go.Figure(data=figdata, **plot_kwargs)
    if widget:
        return go.FigureWidget(fig)
    return fig
