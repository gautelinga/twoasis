"""A plug of one fluid in a periodic 2D throat, driven by a body force F0 along it: Channel2D's
plug in a channel whose walls y = +-w(x)/2 narrow from a pore body of width Wb at x = 0 to throats
of width Wt at the periodic ends x = +-L/2, w = Wt + (Wb - Wt)(1 + cos(2 pi x / L))/2. The meshes
are gmsh's (cplstudy spurious/throat/throat_mesh.py; mesh_seed picks one). The plug starts as
Channel2D's: inside a stadium whose caps are arcs of radius Rb with apexes H from its centre; at a
contact angle the menisci then relax in the converging walls to their capillary equilibrium."""
__author__ = "Gaute Linga <gaute.linga@mn.uio.no>"
__date__ = "2026-12-15"
__copyright__ = ("Copyright (C) 2026 " + __author__ + "; based on Oasis, "
                 "Copyright (C) 2013 Mikael Mortensen <mikaem@math.uio.no>")
__license__ = "GNU Lesser GPL version 3 or any later version"

import numpy as np
from twoasis.backend import DirichletBC, Expression, extent, SubDomain

from twoasis.common.utilities import set_subfunction
from twoasis.problems.TPfracStep.shared import (
    comoving_stats, load_mesh, PeriodicBox, standard_stats, start_timestamps, wall_energy,
    write_tdata)
from twoasis.problems.TPfracStep.Channel2D import plug_position
from twoasis.problems import info_red


def width(x, L, Wb, Wt):
    return Wt + (Wb - Wt) * (1 + np.cos(2 * np.pi * x / L)) / 2


class Walls(SubDomain):
    """The walls: boundary points within tol of y = +-w(x)/2 (the facets' midpoints lie inside
    the curve by its sagitta, ~1e-5 here; the periodic ends' facets lie h/2 and more inside)."""
    def __init__(self, L, Wb, Wt, tol):
        self.L, self.Wb, self.Wt, self.tol = L, Wb, Wt, tol
        super().__init__()

    def inside(self, x, on_boundary):
        return on_boundary and abs(x[1]) > width(x[0], self.L, self.Wb, self.Wt) / 2 - self.tol


def meshfile_name(L, Wb, Wt, res, seed=0):
    return "meshes/throat_L{}_Wb{}_Wt{}_res{}{}.h5".format(
        float(L), float(Wb), float(Wt), float(res), "_seed{}".format(int(seed)) if seed else "")


def mesh(L, Wb, Wt, res, mesh_seed=0, **params):
    return load_mesh(meshfile_name(L, Wb, Wt, res, mesh_seed), periodic=(True, False))


def problem_parameters(NS_parameters, **NS_namespace):
    NS_parameters.update(
        T=1000.0,
        L=4.0, Wb=1.0, Wt=0.4, res=0.02, mesh_seed=0,
        H=1.4, Rb=1.0, plug_shift=0.0,
        dt=0.5,
        rho=[2595, 1898], mu=[1.0, 0.92], sigma=1.0, epsilon=0.04, M=1.6e-3,
        theta=np.pi / 3,
        F0=[0., 0.], g0=[0., 0.],
        velocity_degree=2, bdf_order=2, solver="BDF",
        velocity_pressure_solve="coupled", chns_solve="coupled",
        folder="throat2d_results", telemetry=True,
        plot_interval=1000000, stat_interval=1, timestamps_interval=1000000,
        save_step=1000000, checkpoint=1000000, print_intermediate_info=1000000,
    )


def constrained_domain(mesh, **params):
    xmin, xmax = (x[0] for x in extent(mesh))
    return PeriodicBox({0: (xmin, xmax)})


def mark_subdomains(subdomains, mesh, L, Wb, Wt, **NS_namespace):
    """Mark the walls 1 and add the channel's ends x0, x1 to the namespace."""
    lo, hi = extent(mesh)
    Walls(L, Wb, Wt, mesh.hmax() ** 2).mark(subdomains, 1)
    return dict(x0=lo[0], x1=hi[0])


def create_bcs(V, subdomains, **NS_namespace):
    bc_u_wall = DirichletBC(V, 0, subdomains, 1)
    return dict(u0=[bc_u_wall], u1=[bc_u_wall], p=[], phig=[])


def initialize(q_, q_1, q_2, x_1, x_2, bcs, epsilon, VV, x0, x1, H, Rb, plug_shift,
               **NS_namespace):
    set_subfunction(q_['phig'], 0, Expression(
        "tanh((sqrt(pow(x[1], 2) + pow(std::max(0.0, std::abs(x[0]-xc) - (H-Rb)), 2)) - Rb)"
        "/(sqrt(2)*epsilon))", epsilon=epsilon, Rb=Rb, H=H, xc=(x0 + x1) / 2 + plug_shift, degree=2))
    q_1['phig'].vector()[:] = q_['phig'].vector()
    q_2['phig'].vector()[:] = q_['phig'].vector()
    for ui in x_1:
        [bc.apply(x_1[ui]) for bc in bcs[ui]]
    for ui in x_2:
        [bc.apply(x_2[ui]) for bc in bcs[ui]]


def pre_solve_hook(**NS_namespace):
    return start_timestamps(
        ["F0", "g0", "mu", "rho", "sigma", "M", "theta", "epsilon", "dt", "res", "mesh_seed",
         "L", "Wb", "Wt", "H", "Rb", "plug_shift"], **NS_namespace)


def temporal_hook(q_, tstep, t, u_, phi_, rho_, sigma, epsilon, volume, statsfolder,
                  stat_interval, mesh, ds, x0, x1, angles, **NS_namespace):
    """Stats/tdata.dat as Channel2D's: tstep, t, u0m, u1m, phim, E_kin, E_int, E_pot, x_c, x_w,
    L_w, U_p, u_band, u_co, u_max, E_wall."""
    info_red("tstep = {}".format(tstep))
    if tstep % stat_interval == 0:
        write_tdata(statsfolder, tstep, t,
                    standard_stats(q_, u_, phi_, rho_, sigma, epsilon, volume, mesh)
                    + plug_position(q_, mesh, ds, x0, x1)
                    + comoving_stats(q_, u_, phi_, volume, mesh)
                    + ([wall_energy(phi_, sigma, angles, ds) / volume] if angles else []))
