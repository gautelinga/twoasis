"""An unstructured triangle mesh of a periodic 2D throat, for the Throat2D problem: walls y =
+-w(x)/2, w = Wt + (Wb - Wt)(1 + cos(2 pi x / L))/2 on -L/2 < x < L/2 (a pore body at x = 0,
throats at the ends, which carry the same nodes). gmsh's Delaunay algorithm, which leaves the
cells disordered everywhere: the default one lays a lattice. Writes throat_L<L>_Wb<Wb>_Wt<Wt>_
res<res>.h5 (with _seed<seed> for a seed other than 0) in the current directory (run it in the
run's meshes/), the name Throat2D.meshfile_name reads."""
import argparse
import gmsh
import numpy as np
from channel_mesh import write_periodic_mesh


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-L", type=float, default=4.0, help="length (periodic)")
    parser.add_argument("-Wb", type=float, default=1.0, help="width of the pore body")
    parser.add_argument("-Wt", type=float, default=0.4, help="width of the throat")
    parser.add_argument("-res", type=float, default=0.02, help="cell size")
    parser.add_argument("-seed", type=int, default=0,
                        help="another mesh of about the same size, as channel_mesh.py's")
    parser.add_argument("-n", type=int, default=400, help="spline points per wall")
    return parser.parse_args()


if __name__ == "__main__":
    a = parse_args()
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("throat")
    geo = gmsh.model.geo
    x = np.linspace(-a.L / 2, a.L / 2, a.n + 1)
    w = a.Wt + (a.Wb - a.Wt) * (1 + np.cos(2 * np.pi * x / a.L)) / 2
    top, bottom = ([geo.addPoint(xi, yi, 0, a.res * (1 + a.seed / 200)) for xi, yi in zip(x, y)]
                   for y in (w / 2, -w / 2))
    walls = geo.addSpline(top), geo.addSpline(bottom)
    right = geo.addLine(bottom[-1], top[-1])
    left = geo.addLine(bottom[0], top[0])
    geo.addPlaneSurface([geo.addCurveLoop([walls[1], right, -walls[0], -left])])
    geo.synchronize()
    T = [1, 0, 0, a.L, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    gmsh.model.mesh.setPeriodic(1, [right], [left], T)
    gmsh.option.setNumber("Mesh.Algorithm", 5)
    write_periodic_mesh(a.L, "throat_L{}_Wb{}_Wt{}_res{}{}.h5".format(
        a.L, a.Wb, a.Wt, a.res, "_seed{}".format(a.seed) if a.seed else ""))
