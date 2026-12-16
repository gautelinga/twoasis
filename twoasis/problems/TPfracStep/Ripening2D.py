"""Ostwald ripening of two drops at rest: drops (phi = -1) of radii R1 < R2 side by side in a
box Lx x Ly with no-slip walls (no contact angle; the drops do not touch them). Bulk
Cahn-Hilliard diffusion carries the small drop's phase to the large one (Gibbs-Thomson); a
degenerate mobility (mobility_degeneracy) should slow it. Stats/tdata.dat: tstep t A1 A2 E_kin
u_max phi_mean, A1 and A2 the areas where phi < 0 in the box's left and right halves."""
__author__ = "Gaute Linga <gaute.linga@ntnu.no>"
__date__ = "2026-12-16"
__copyright__ = ("Copyright (C) 2026 " + __author__ + "; based on Oasis, "
                 "Copyright (C) 2013 Mikael Mortensen <mikaem@math.uio.no>")
__license__ = "GNU Lesser GPL version 3 or any later version"

from os import path

import numpy as np
from twoasis.backend import (
    assemble, conditional, DirichletBC, Expression, gt, lt, MPI, SpatialCoordinate, SubDomain)

from twoasis.common.utilities import set_subfunction
from twoasis.problems.TPfracStep.shared import append_row, rectangle_mesh, setup_stats


def mesh(Lx, Ly, res, **params):
    return rectangle_mesh(Lx, Ly, res)


def problem_parameters(NS_parameters, **NS_namespace):
    NS_parameters.update(
        T=400.0,
        dt=0.5,
        Lx=3.0, Ly=1.5, res=0.02,
        R1=0.25, R2=0.4, d=1.2,          # the drops' radii and the distance of their centres
        rho=[2595, 1898], mu=[1.0, 0.92], sigma=1.0, epsilon=0.04, M=1.6e-3,
        F0=[0., 0.], g0=[0., 0.],
        velocity_degree=2, bdf_order=2, solver="BDF",
        velocity_pressure_solve="coupled", chns_solve="coupled",
        folder="ripening2d_results", telemetry=True,
        plot_interval=1000000, stat_interval=1, timestamps_interval=1000000,
        save_step=1000000, checkpoint=1000000, print_intermediate_info=1000000,
    )


class Walls(SubDomain):
    def inside(self, x, on_boundary):
        return on_boundary


def mark_subdomains(subdomains, **NS_namespace):
    Walls().mark(subdomains, 1)
    return dict()


def contact_angles(**NS_namespace):
    return []


def create_bcs(V, subdomains, **NS_namespace):
    bc_u = DirichletBC(V, 0, subdomains, 1)
    return dict(u0=[bc_u], u1=[bc_u], p=[], phig=[])


def initialize(q_, q_1, q_2, epsilon, Lx, Ly, R1, R2, d, **NS_namespace):
    set_subfunction(q_['phig'], 0, Expression(
        "tanh(std::min(sqrt(pow(x[0]-x1, 2)+pow(x[1]-yc, 2))-R1,"
        " sqrt(pow(x[0]-x2, 2)+pow(x[1]-yc, 2))-R2)/(sqrt(2)*epsilon))",
        epsilon=epsilon, x1=Lx / 2 - d / 2, x2=Lx / 2 + d / 2, yc=Ly / 2, R1=R1, R2=R2,
        degree=2))
    q_1['phig'].vector()[:] = q_['phig'].vector()
    q_2['phig'].vector()[:] = q_['phig'].vector()


def pre_solve_hook(mesh, newfolder, Lx, **NS_namespace):
    X = SpatialCoordinate(mesh)
    left = conditional(lt(X[0], Lx / 2), 1., 0.)
    return dict(left=left, **setup_stats(mesh, newfolder))


def temporal_hook(q_, tstep, t, dx, u_, phi_, rho_, statsfolder, stat_interval, left, volume,
                  **NS_namespace):
    if tstep % stat_interval == 0:
        drop = conditional(lt(phi_, 0.), 1., 0.)
        m = {"quadrature_degree": 8}
        A1 = assemble(drop * left * dx(metadata=m))
        A2 = assemble(drop * (1 - left) * dx(metadata=m))
        speed2 = q_['u0'].vector().get_local()**2 + q_['u1'].vector().get_local()**2
        u_max = np.sqrt(MPI.max(MPI.comm_world, speed2.max() if speed2.size else 0.))
        E_kin = 0.5 * assemble(rho_ * (u_[0]**2 + u_[1]**2) * dx) / volume
        phi_mean = assemble(phi_ * dx) / volume
        if MPI.rank(MPI.comm_world) == 0:
            entries = [A1, A2, E_kin, u_max, phi_mean]
            append_row(path.join(statsfolder, "tdata.dat"), tstep,
                       ("{:d} {:.8f} " + " ".join("{:.10e}" for _ in entries) + "\n").format(
                           tstep, t, *entries))
