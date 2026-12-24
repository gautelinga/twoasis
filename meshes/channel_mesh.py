"""An unstructured triangle mesh of the channel [-L/2, L/2] x [-W/2, W/2], periodic along x (its
left and right edges carry the same nodes), for the Channel2D problem: channel_L<L>_W<W>_
res<res>.h5 (with _seed<seed> for a seed other than 0) in the current directory (run it in the
run's meshes/), the name Channel2D.meshfile_name reads."""
import argparse
import gmsh
import numpy as np
from feluga.dolfin_layout import write_mesh_arrays
from meshtools.gmsh_arrays import check_periodic, mesh_arrays


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-L", type=float, default=4.0, help="length (periodic)")
    parser.add_argument("-W", type=float, default=1.0, help="width")
    parser.add_argument("-res", type=float, default=0.04, help="cell size")
    parser.add_argument("-seed", type=int, default=0,
                        help="another mesh of about the same size: made at res*(1 + seed/200) "
                             "(gmsh's own random seed leaves the mesh as it is)")
    return parser.parse_args()


def write_periodic_mesh(L, name):
    """Mesh the current gmsh model, a 2D domain periodic along x over [-L/2, L/2], check that
    its two ends carry the same nodes, and write it to `name` (dolfin's HDF5 layout)."""
    gmsh.model.mesh.generate(2)
    nodes, cells = mesh_arrays(2)
    gmsh.finalize()
    check_periodic(nodes, 0, -L / 2, L / 2)
    write_mesh_arrays(name, nodes, cells)
    edges = np.linalg.norm(nodes[cells] - nodes[np.roll(cells, 1, axis=1)], axis=2)
    print(name, len(nodes), "vertices", len(cells), "cells, edges", edges.min(), "to", edges.max())


if __name__ == "__main__":
    a = parse_args()
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("channel")
    rect = gmsh.model.occ.addRectangle(-a.L / 2, -a.W / 2, 0, a.L, a.W)
    gmsh.model.occ.synchronize()
    eps = 1e-6
    left = gmsh.model.getEntitiesInBoundingBox(-a.L/2 - eps, -a.W/2 - eps, -eps, -a.L/2 + eps, a.W/2 + eps, eps, 1)
    right = gmsh.model.getEntitiesInBoundingBox(a.L/2 - eps, -a.W/2 - eps, -eps, a.L/2 + eps, a.W/2 + eps, eps, 1)
    T = [1, 0, 0, a.L, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    gmsh.model.mesh.setPeriodic(1, [right[0][1]], [left[0][1]], T)
    gmsh.model.mesh.setSize(gmsh.model.getEntities(0), a.res * (1 + a.seed / 200))
    name = "channel_L{}_W{}_res{}{}.h5".format(a.L, a.W, a.res,
                                              "_seed{}".format(a.seed) if a.seed else "")
    write_periodic_mesh(a.L, name)
