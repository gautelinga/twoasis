"""Mesh of a single pore throat for the SimplePore2D problem.

The domain is [-Lx/2, Lx/2] x [-Ly/2, Ly/2], periodic in y, with a circular
obstacle of radius rad centred on the periodic boundary at x = 0. Across the
periodic boundary the two half-disks form one obstacle, so the pore throat at
x = 0 has width Ly - 2*rad.

Writes lattice_Lx{Lx}_Ly{Ly}_r{rad}_dx{res}.h5 (the mesh) and .dat (one line
"x y r" per obstacle) to the current directory. Run it
inside meshes/, where SimplePore2D looks for them.
"""
import argparse

import gmsh
import numpy as np
from feluga.dolfin_layout import write_mesh_arrays
from meshtools.gmsh_arrays import check_periodic, mesh_arrays


def parse_args():
    parser = argparse.ArgumentParser(description="Generate a periodic 2D pore-throat mesh using gmsh.")
    parser.add_argument("-Lx", type=float, default=4.0, help="Length (x)")
    parser.add_argument("-Ly", type=float, default=2.0, help="Height (y), periodic")
    parser.add_argument("-rad", type=float, default=0.5, help="Obstacle radius")
    parser.add_argument("-res", type=float, default=0.05, help="Resolution")
    return parser.parse_args()


def make_mesh(Lx, Ly, rad, res):
    """(nodes, cells) of the mesh."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("lattice")
    occ = gmsh.model.occ
    box = occ.addRectangle(-Lx/2, -Ly/2, 0, Lx, Ly)
    disks = [occ.addDisk(0, y, 0, rad, rad) for y in (-Ly/2, Ly/2)]
    occ.cut([(2, box)], [(2, disk) for disk in disks])
    occ.synchronize()

    # Make each curve on the top boundary a periodic copy of the matching
    # curve on the bottom boundary.
    eps = 1e-6
    translate_y = [1, 0, 0, 0, 0, 1, 0, Ly, 0, 0, 1, 0, 0, 0, 0, 1]
    bottom = gmsh.model.getEntitiesInBoundingBox(
        -Lx/2-eps, -Ly/2-eps, -eps, Lx/2+eps, -Ly/2+eps, eps, 1)
    for _, curve in bottom:
        xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(1, curve)
        top = gmsh.model.getEntitiesInBoundingBox(
            xmin-eps, ymin+Ly-eps, -eps, xmax+eps, ymax+Ly+eps, eps, 1)
        gmsh.model.mesh.setPeriodic(1, [top[0][1]], [curve], translate_y)

    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", res)
    gmsh.model.mesh.generate(2)
    nodes, cells = mesh_arrays(2)
    gmsh.finalize()
    return nodes, cells


if __name__ == "__main__":
    args = parse_args()
    fname = "lattice_Lx{}_Ly{}_r{}_dx{}".format(args.Lx, args.Ly, args.rad, args.res)

    nodes, cells = make_mesh(args.Lx, args.Ly, args.rad, args.res)
    check_periodic(nodes, 1, -args.Ly / 2, args.Ly / 2)
    write_mesh_arrays(fname + ".h5", nodes, cells)
    np.savetxt(fname + ".dat", [[0., -args.Ly/2, args.rad], [0., args.Ly/2, args.rad]])
    print("Wrote {}.h5 ({} cells) and {}.dat".format(fname, len(cells), fname))
