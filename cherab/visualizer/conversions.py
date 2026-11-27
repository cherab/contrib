"""
Functions to convert Cherab/raysect nodes to Trimesh instances.
"""
from functools import partial
import numpy as np
from trimesh import Trimesh, boolean as tmb, creation as tmc, util as tmu

from raysect.core.math import translate, rotate_basis
from raysect.core.scenegraph.utility import print_scenegraph
from raysect.primitive import (
    Mesh, Box, Sphere, Cylinder, Cone, Parabola, Torus, Union, Intersect, Subtract,
)
from raysect.primitive.csg import CSGPrimitive
from raysect.optical import World
from cherab.tools.observers import BolometerFoil

# Mitigate precision issues.
# FIXME: more general choice of scale: this is tested for bolometer foil masks
# which are 1um thick and a few mm wide.
_SCALE = 1000


def _print_csg_tree(obj):
    # CSG primitives aren't parented to the world. Create copies so we can use
    # print_scenegraph.
    print_world = World()
    newobj = obj.instance(name=obj.name, parent=print_world)
    if isinstance(newobj, CSGPrimitive):
        _rename_csgs(obj, newobj)
        _parent_csg(newobj)
    print_scenegraph(print_world)


def _parent_csg(csg):
    newa = csg.primitive_a.instance(parent=csg, name=csg.primitive_a.name)
    if isinstance(newa, CSGPrimitive):
        _rename_csgs(csg.primitive_a, newa)
        _parent_csg(newa)
    newb = csg.primitive_b.instance(parent=csg, name=csg.primitive_b.name)
    if isinstance(newb, CSGPrimitive):
        _rename_csgs(csg.primitive_b, newb)
        _parent_csg(newb)


def _print_csg_names(obj, level=0):
    if isinstance(obj.primitive_a, CSGPrimitive):
        _print_csg_names(obj.primitive_a, level+1)
    if isinstance(obj.primitive_b, CSGPrimitive):
        _print_csg_names(obj.primitive_b, level+1)


def _rename_csgs(csg, newcsg):
    newcsg.primitive_a.name = csg.primitive_a.name or "newa"
    newcsg.primitive_b.name = csg.primitive_b.name or "newb"
    if isinstance(csg.primitive_a, CSGPrimitive):
        _rename_csgs(csg.primitive_a, newcsg.primitive_a)
    if isinstance(csg.primitive_b, CSGPrimitive):
        _rename_csgs(csg.primitive_b, newcsg.primitive_b)


def _mesh_to_trimesh(mesh):
    # Raysect meshes may have normals included in the triangle data, making an Nx6
    # array. We only want the vertex indices, so the first 3 elements.
    tmesh = Trimesh(mesh.data.vertices, mesh.data.triangles[:, :3])
    transform = np.array([[mesh.to_root()[i, j] for j in range(4)] for i in range(4)])
    tmesh.apply_transform(transform)
    return tmesh


def _box_to_trimesh(box):
    lower, upper = box.lower, box.upper
    tmbox = tmc.box(bounds=[[lower.x, lower.y, lower.z], [upper.x, upper.y, upper.z]])
    transform = np.array([[box.to_root()[i, j] for j in range(4)] for i in range(4)])
    tmbox.apply_transform(transform)
    return tmbox


def _cone_to_trimesh(cone):
    # Raysect cone has its base at z=0 and the point at z=height.
    tmcone = tmc.cone(cone.radius * _SCALE, cone.height * _SCALE)
    tmcone = tmcone.apply_scale(1/_SCALE)
    # Trimesh cone is centered at z=0.
    rs_transform = cone.to_root() * translate(0, 0, cone.height/2)
    transform = np.array([[rs_transform[i, j] for j in range(4)] for i in range(4)])
    tmcone.apply_transform(transform)
    return tmcone


def _cylinder_to_trimesh(cylinder):
    # Raysect cylinder has vertical extent [0, height], trimesh is [-height/2, height/2].
    tmcylinder = tmc.cylinder(cylinder.radius * _SCALE, cylinder.height * _SCALE)
    tmcylinder = tmcylinder.apply_scale(1/_SCALE)
    # Trimesh cylinder is centered at z=0.
    rs_transform = cylinder.to_root() * translate(0, 0, cylinder.height/2)
    transform = np.array([[rs_transform[i, j] for j in range(4)] for i in range(4)]) # * _SCALE
    tmcylinder.apply_transform(transform)
    # print(f'Cylinder is volume: {tmcylinder.is_volume}')
    return tmcylinder


def _sphere_to_trimesh(sphere):
    tmsphere = tmc.sphere(radius=sphere.radius * _SCALE)
    tmsphere = tmsphere.apply_transform(1/_SCALE)
    transform = np.array([[sphere.to_root()[i, j] for j in range(4)] for i in range(4)])
    tmsphere.apply_transform(transform)
    return tmsphere


def _parabola_to_trimesh(parabola):
    def linestring(r, h):
        x = np.linspace(0, 1, 51) * r
        y = h * (1 - x**2)
        # Complete the cross section with a point at the origin.
        x = np.append(x, 0)
        y = np.append(y, 0)
        ls = np.stack((x, y), axis=1)
        return ls

    tmparabola = tmc.revolve(linestring(parabola.radius, parabola.height))
    transform = np.array([[parabola.to_root()[i, j] for j in range(4)] for i in range(4)])
    tmparabola.apply_transform(transform)
    return tmparabola


def _torus_to_trimesh(torus):
    tmtorus = tmc.torus(major_radius=torus.major_radius, minor_radius=torus.minor_radius)
    transform = np.array([[torus.to_root()[i, j] for j in range(4)] for i in range(4)])
    tmtorus.apply_transform(transform)
    return tmtorus


def _csg_to_trimesh(csg, operation):
    if operation not in ('difference', 'union', 'intersection'):
        raise ValueError("Operation must be one of 'difference', 'union' or 'intersection'.")
    # Raysect CSG sub-primitives have a special CSGParent object instead of the
    # actual CSG object. Temporarily parent them to the CSG so we can traverse down
    # the family tree and also apply transforms correctly.
    oldparent = csg.primitive_a.parent
    csg.primitive_a.parent = csg
    try:
        # FIXME: handle the case where a conversion isn't available?
        mesh_a = _get_conversion(csg.primitive_a)(csg.primitive_a)
    finally:
        csg.primitive_a.parent = oldparent
    oldparent = csg.primitive_b.parent
    csg.primitive_b.parent = csg
    try:
        mesh_b = _get_conversion(csg.primitive_b)(csg.primitive_b)
    finally:
        csg.primitive_b.parent = oldparent
    mesh_a = mesh_a.apply_scale(_SCALE)
    mesh_b = mesh_b.apply_scale(_SCALE)
    # FIXME: sometimes this produces a non-watertight mesh.
    # Skip the volume check to avoid it crashing: it still seems to produce reasonable plots.
    boolean_mesh = tmb.boolean_manifold([mesh_a, mesh_b], operation, check_volume=False)
    boolean_mesh = boolean_mesh.apply_scale(1/_SCALE)
    return boolean_mesh


def _bolometerfoil_to_trimesh(foil):
    # Basically a box plus an arrow for the line of sight.
    # BolometerFoil is slightly nicer than the base TargetedPixel as it has
    # ways to get the sightline and is a bit less general than TargetedPixel.
    # The foil itself is represented as a thin box.
    depth = 1e-6
    los_radius = min(foil.x_width, foil.y_width) / 4
    tmbox = tmc.box(extents=(foil.x_width, foil.y_width, depth))
    transform = np.array([[foil.to_root()[i, j] for j in range(4)] for i in range(4)])
    tmbox = tmbox.apply_transform(transform)
    # The line of sight is represented as a cylinder with its base on the foil.
    try:
        los_start, los_end, _ = foil.trace_sightline()
    except RuntimeError:
        # Just use double the sightline vector, so it definitely makes it past the slit.
        los_start = foil.centre_point
        los_end = los_start + foil.sightline_vector + foil.sightline_vector
    los_vector = los_start.vector_to(los_end)
    los_transform = (
        translate(*foil.centre_point)
        * rotate_basis(los_vector.normalise(), foil.basis_y.normalise())
        * translate(0, 0, los_vector.length / 2)  # trimesh cylinder goes from [-z/2 to +z/2]
    )
    tmlos = tmc.cylinder(radius=los_radius, height=los_vector.length)
    transform = np.array([[los_transform[i, j] for j in range(4)] for i in range(4)])
    tmlos = tmlos.apply_transform(transform)
    tmfoil = tmu.concatenate([tmbox, tmlos])
    return tmfoil


# Poor man's virtual method table.
def _get_conversion(node):
    if isinstance(node, Mesh):
        return _mesh_to_trimesh
    if isinstance(node, Box):
        return _box_to_trimesh
    if isinstance(node, Cone):
        return _cone_to_trimesh
    if isinstance(node, Cylinder):
        return _cylinder_to_trimesh
    if isinstance(node, Sphere):
        return _sphere_to_trimesh
    if isinstance(node, Parabola):
        return _parabola_to_trimesh
    if isinstance(node, Torus):
        return _torus_to_trimesh
    if isinstance(node, Union):
        return partial(_csg_to_trimesh, operation='union')
    if isinstance(node, Intersect):
        return partial(_csg_to_trimesh, operation='intersection')
    if isinstance(node, Subtract):
        return partial(_csg_to_trimesh, operation='difference')
    if isinstance(node, BolometerFoil):
        return _bolometerfoil_to_trimesh
    # TODO: more observers.
    # Fall back to returning nothing if we can't do a conversion.
    return None


def make_meshes(node):
    """
    Recursively convert scene nodes to trimesh meshes.

    :param node: a node in the scenegraph.
    :return: a list of Trimesh mesh instances for all supported nodes.
    """
    meshes = []
    for child in node.children:
        meshes.extend(make_meshes(child))
    conversion = _get_conversion(node)
    if conversion is not None:
        plotmesh = conversion(node)
        meshes.append(plotmesh)
    return meshes


def export_ply(world, filepath):
    """
    Export all the objects in the world as a single PLY mesh for viewing
    in an external program like Meshlab.

    :param world: the scenegraph to export
    :param filepath: path to save the PLY file at
    """
    meshes = make_meshes(world)
    concat = tmu.concatenate(meshes)
    concat.export(filepath)
