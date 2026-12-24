"""Building blocks shared by the TPfracStep problems."""
__author__ = "Gaute Linga <gaute.linga@ntnu.no>"
__date__ = "2026-11-02"
__copyright__ = "Copyright (C) 2026 " + __author__
__license__ = "GNU Lesser GPL version 3 or any later version"

from os import listdir, makedirs, path, remove, rename

import numpy as np
from twoasis.backend import (
    assemble, Constant, constant_on, cos, DirichletBC, div, dx, extent, Faces, Function,
    function_space, geometric_dimension, grad, inner, mark_walls, MPI, PeriodicBox, Point,
    read_mesh_file, read_function_h5, RectangleMesh, sin, SpatialCoordinate, sqrt,
    write_dof_tables, write_function_h5, write_mesh_h5)


from twoasis.common.dual import phase_on_flow_mesh
from twoasis.common.utilities import compute_ind, physical_pressure, subfunction, subspace

class PhysicalPressureBC(DirichletBC):
    """A Dirichlet condition on the physical pressure p + phi*g, `value` (a number)
    on the boundary given as for DirichletBC. With the capillary force -phi*grad(g)
    the solver's pressure p is the physical one minus phi*g, so its boundary value
    is value - phi*g: set by update_physical with phi*g at the pressure dofs
    (common.utilities.phi_g), which the main loop calls after each phase-field
    solve."""

    def __init__(self, Q, value, *args):
        self.physical = float(value)
        self.boundary_value = Function(Q)
        DirichletBC.__init__(self, Q, self.boundary_value, *args)

    def update_physical(self, phig):
        x = self.boundary_value.vector()
        x.set_local(self.physical - phig)
        x.apply('insert')


def rectangle_mesh(Lx, Ly, res, centred=False):
    """Structured triangle mesh of [0, Lx] x [0, Ly], or of [-Lx/2, Lx/2] x
    [-Ly/2, Ly/2] if centred, with cells of size about res."""
    x0, y0 = (-Lx / 2, -Ly / 2) if centred else (0., 0.)
    return RectangleMesh(Point(x0, y0), Point(x0 + Lx, y0 + Ly),
                         int(round(Lx / res)), int(round(Ly / res)))


def centred(L):
    """Bounds (-L/2, L/2) of an interval of length L centred at 0."""
    return (-L / 2, L / 2)


# load_mesh(fname, periodic=None): the mesh "mesh" of HDF5 file fname, `periodic` the
# axes the problem identifies (twoasis.backend.read_mesh_file).
load_mesh = read_mesh_file


def interface_energy(phi_, sigma, epsilon, dx):
    """The gradient and double-well parts of the interface free energy,
    integrated over the domain:

        sigma_bar*epsilon/2 * |grad(phi)|^2  and  sigma_bar/(4*epsilon) * (1 - phi^2)^2

    with sigma_bar = 3*sigma/(2*sqrt(2)), the scaling the solvers use, so that a
    flat interface at equilibrium has the energy sigma per unit area (half in
    each part). The walls' contact-angle energy is wall_energy's."""
    sigma_bar = 3 * sigma / (2 * np.sqrt(2))
    E_grad = 0.5 * sigma_bar * epsilon * assemble(inner(grad(phi_), grad(phi_)) * dx)
    E_dw = 0.25 * sigma_bar / epsilon * assemble((1 - phi_**2)**2 * dx)
    return E_grad, E_dw


def phase_moments(q_, mesh, dx, phase=-1):
    """Volume of the phase phi = phase (+1 or -1), measured with a smoothed
    indicator, and its centroid and mean velocity (one entry per dimension).
    A centroid along a periodic direction is meaningless once the phase
    crosses the periodic boundary."""
    ind_ = compute_ind(q_, phase)
    X = SpatialCoordinate(mesh)
    dim = geometric_dimension(mesh)
    vol = assemble(ind_ * dx)
    centroid = [assemble(ind_ * X[i] * dx) / vol for i in range(dim)]
    velocity = [assemble(ind_ * q_["u{}".format(i)] * dx) / vol for i in range(dim)]
    return vol, centroid, velocity


def hysing_quantities(q_, phi_, mesh, dx, axis=None):
    """The benchmark quantities of Hysing et al. (2009) for the bubble phi = -1, with
    the linear indicator 1 - c, c = (1 + phi)/2, of the diffuse-interface benchmarks:
    its area A (in 3D its volume), centroid along `axis` (default the last, the rise
    axis) and mean velocity along it, and its circularity 2*sqrt(pi*A)/P_b, P_b its
    perimeter by the co-area formula (the integral of |grad c|) -- in 3D its
    sphericity pi^(1/3) (6 A)^(2/3) / S_b, S_b its surface area by the same formula
    (Adelsberger et al.'s 3D benchmark). All processes must call it (it assembles)."""
    X = SpatialCoordinate(mesh)
    dim = geometric_dimension(mesh)
    axis = dim - 1 if axis is None else axis
    bubble = 0.5 * (1.0 - phi_)
    c = 0.5 * (1.0 + phi_)
    A = assemble(bubble * dx)
    centroid = assemble(X[axis] * bubble * dx) / A
    velocity = assemble(q_["u{}".format(axis)] * bubble * dx) / A
    surface = assemble(sqrt(inner(grad(c), grad(c))) * dx)
    shape = (2.0 * np.sqrt(np.pi * A) if dim == 2
             else np.pi ** (1. / 3.) * (6.0 * A) ** (2. / 3.)) / surface
    return A, centroid, velocity, shape


def makedirs_on_root(*folders):
    """Create folders (on rank 0 only) if they do not exist."""
    if MPI.rank(MPI.comm_world) == 0:
        for folder in folders:
            if not path.exists(folder):
                makedirs(folder)


def setup_stats(mesh, newfolder):
    """Create the folder newfolder/Stats (on rank 0) and measure the volume of
    the mesh. Returns dict(statsfolder=..., volume=...), to be returned (or
    merged into the dict returned) by a pre_solve_hook."""
    statsfolder = path.join(newfolder, "Stats")
    makedirs_on_root(statsfolder)
    volume = assemble(Constant(1.) * dx(domain=mesh))
    return dict(statsfolder=statsfolder, volume=volume)


def standard_stats(q_, u_, phi_, rho_, sigma, epsilon, volume, mesh):
    """The mean velocity components (u0m, u1m and, in 3D, u2m), the mean phase
    field phim and the energies per volume: kinetic E_kin, interface gradient
    E_int and double-well E_pot parts (see interface_energy). Returns them as a
    list in this order. All processes must call it (it assembles)."""
    dX = dx(domain=mesh)
    dim = geometric_dimension(mesh)
    um = [assemble(q_['u{}'.format(i)] * dX) / volume for i in range(dim)]
    phim = assemble(phi_ * dX) / volume
    E_kin = 0.5 * assemble(rho_ * sum(u_[i]**2 for i in range(dim)) * dX) / volume
    E_int, E_pot = (E / volume for E in interface_energy(phi_, sigma, epsilon, dX))
    return um + [phim, E_kin, E_int, E_pot]


def comoving_stats(q_, u_, phi_, volume, mesh, axis=0):
    """The flow in the frame moving with the phase phi = -1 along `axis`: its velocity U_p,
    the mean of u[axis] weighted by its smoothed indicator (compute_ind); u_band, the rms of
    u - U_p e_axis weighted by 1 - phi^2 (the interfaces); u_co, its rms over the domain; and
    u_max, its largest size at the velocity's nodes. Returns [U_p, u_band, u_co, u_max]. The
    squares are assembled expanded in U_p, so the forms do not change with it; round-off then
    bounds the rms values below at about 1e-8 |U_p|. All processes must call it (it
    assembles)."""
    dX = dx(domain=mesh)
    dim = geometric_dimension(mesh)
    ind_ = compute_ind(q_, -1)
    U_p = assemble(ind_ * u_[axis] * dX) / assemble(ind_ * dX)

    def rms(weight, total):
        uu, ua = (assemble(weight(f) * dX) for f in (sum(u_[i]**2 for i in range(dim)), u_[axis]))
        return np.sqrt(max(0., uu - 2 * U_p * ua + U_p**2 * total) / total)
    band = 1 - phi_**2
    speed2 = sum((q_['u{}'.format(i)].vector().get_local() - (U_p if i == axis else 0.))**2
                 for i in range(dim))
    u_max = np.sqrt(MPI.max(MPI.comm_world, speed2.max() if speed2.size else 0.))
    return [U_p, rms(lambda f: band * f, assemble(band * dX)), rms(lambda f: f, volume), u_max]


def plug_position(q_, mesh, ds, x0, x1, axis=0, perimeter=None):
    """Where the bubble or plug (phi = -1) is along `axis`, periodic over [x0, x1]: x_c in the
    bulk and x_w on the walls (marked 1; the middle of its contact lines when it spans the
    channel), each the circular mean of x over the period weighted by its indicator, so that a
    bubble across the periodic ends keeps one position (for a bubble short against the period,
    its centroid); and L_w, its wetted length on the walls: its wall area over the walls'
    `perimeter` (None: their area over the period). A position is nan where the bubble is absent
    (x_w: off the walls) or spread evenly over the period. Returns [x_c, x_w, L_w]. All
    processes must call it (it assembles)."""
    ind_ = compute_ind(q_, -1)
    k = 2 * np.pi / (x1 - x0)
    x = SpatialCoordinate(mesh)[axis]

    def circular_mean(measure):
        w = assemble(ind_ * measure)
        c, s = (assemble(ind_ * f(k * (x - x0)) * measure) for f in (cos, sin))
        if not w > 0 or np.hypot(c, s) <= 1e-9 * w:
            return np.nan
        return x0 + (np.arctan2(s, c) % (2 * np.pi)) / k
    if perimeter is None:
        perimeter = assemble(constant_on(1., mesh) * ds(1)) / (x1 - x0)
    return [circular_mean(dx(domain=mesh)), circular_mean(ds(1)),
            assemble(ind_ * ds(1)) / perimeter]


def wall_energy(phi_, sigma, angles, ds):
    """The walls' contact-angle energy, the sum over (theta, marker) in `angles` (the
    contact_angles the solver applies) of -sigma*cos(theta) * int (3*phi - phi^3)/4 ds(marker):
    the energy whose phi-derivative is the phase-field equation's wall term
    (add_contact_angles, f_w' = 3*(1 - phi^2)/4), so that it and interface_energy make the
    whole free energy. theta is measured through phi = +1; a Function in its place holds
    cos(theta) pointwise. All processes must call it (it assembles)."""
    return sum(-sigma * assemble((theta if isinstance(theta, Function) else np.cos(theta))
                                 * (3 * phi_ - phi_**3) / 4 * ds(mark))
               for theta, mark in angles)


def gravitational_energy(rho_, g0, volume, mesh):
    """The gravitational energy per volume, -rho g0.x, with g0 = None meaning no
    gravity. All processes must call it (it assembles)."""
    if g0 is None:
        return 0.
    X = SpatialCoordinate(mesh)
    dim = geometric_dimension(mesh)
    return assemble(-rho_ * sum(g0[i] * X[i] for i in range(dim)) * dx(domain=mesh)) / volume


# The statistics files appended to by this run.
_APPENDED = set()


def append_row(fname, tstep, line):
    """Append line, the row of time step tstep, to the statistics file fname (call
    on one process). A restart continues the file of the run it restarts, which
    may hold rows from tstep on, written after the checkpoint: the first row this
    run appends drops those, so that the file is one run's history. A file whose rows
    have another number of columns (written by code with other statistics) is moved
    aside to fname.<n>cols, n its columns, and this run starts fname anew."""
    if fname not in _APPENDED and path.exists(fname):
        with open(fname) as f:
            rows = f.readlines()
        keep = [r for r in rows if not r.split() or int(r.split()[0]) < tstep]
        widths = {len(r.split()) for r in keep if r.split()}
        if widths and widths != {len(line.split())}:
            aside = "{}.{}cols".format(fname, "-".join(str(w) for w in sorted(widths)))
            rename(fname, aside)
            print("Stats: {} has rows of {} columns, this run writes {}: moved to {}".format(
                fname, sorted(widths), len(line.split()), aside))
            keep, rows = [], []
        if len(keep) < len(rows):
            with open(fname, "w") as f:
                f.writelines(keep)
    _APPENDED.add(fname)
    with open(fname, "a") as f:
        f.write(line)


class DivergenceStats:
    """The L2 norms of the velocity's divergence and of its gradient on the flow mesh,
    appended as "tstep t |div u| |grad u|" to newfolder/Stats/divergence.dat (on rank
    0). Their ratio measures how far the velocity is from divergence free, which the
    velocity-pressure splitting error shows in long before the benchmark quantities do."""

    def __init__(self, u_, mesh, newfolder):
        self.fname = path.join(newfolder, "Stats", "divergence.dat")
        makedirs_on_root(path.dirname(self.fname))
        dX = dx(domain=mesh)
        self.forms = (div(u_)**2 * dX, inner(grad(u_), grad(u_)) * dX)

    def __call__(self, tstep, t):
        """Append the row of timestep tstep at time t. All processes must call it."""
        norms = [max(assemble(f), 0.)**0.5 for f in self.forms]
        if MPI.rank(MPI.comm_world) == 0:
            append_row(self.fname, tstep, "{:d} {:.8f} {:.8e} {:.8e}\n".format(tstep, t, *norms))


def write_tdata(statsfolder, tstep, t, entries):
    """Append the line "tstep t entries..." to statsfolder/tdata.dat (on rank 0),
    t with 8 decimals and each entry with 11 significant digits, so that small values
    (a velocity near rest) keep their digits (append_row)."""
    if MPI.rank(MPI.comm_world) == 0:
        append_row(path.join(statsfolder, "tdata.dat"), tstep,
                   ("{:d} {:.8f} " + " ".join("{:.10e}" for _ in entries) + "\n").format(
                       tstep, t, *entries))


def write_timestamps_info(timestampsfolder, mesh, params, velocity_degree, pressure_degree,
                          phase_field_degree, constrained_domain, subdomains,
                          wall_markers=(1,)):
    """Describe the files that write_timestamp adds to timestampsfolder:
    params.dat lists the given parameters (a dict), dolfin_params.dat the
    function spaces and the periodic directions, and mesh.h5 holds the mesh.
    boundaries.xdmf holds the marked boundary facets (subdomains, a
    BoundaryMarkers); dolfin_params.dat names those with wall_markers as the
    walls partrac's wall_upgrade uses."""
    from partractools import case
    periodic = getattr(constrained_domain, "periodic", [False] * 3)
    if MPI.rank(MPI.comm_world) == 0:
        with open(path.join(timestampsfolder, "params.dat"), "w") as ofile:
            for key, val in params.items():
                ofile.write("{}={}\n".format(key, val))
        case.write_params(path.join(timestampsfolder, "dolfin_params.dat"), dict(
            velocity_space="P{}".format(velocity_degree),
            pressure_space="P{}".format(pressure_degree),
            phase_field_space="P{}".format(phase_field_degree),
            timestamps="timestamps.dat", mesh="mesh.h5",
            **{"periodic_" + axis: periodic[i] for i, axis in enumerate("xyz")},
            rho=1.0))
    write_mesh_h5(path.join(timestampsfolder, "mesh.h5"), mesh)
    # Collective
    subdomains.write(path.join(timestampsfolder, "boundaries.xdmf"))
    if MPI.rank(MPI.comm_world) == 0:
        case.set_walls(path.join(timestampsfolder, "dolfin_params.dat"), "boundaries.xdmf",
                       wall_markers)


def start_timestamps(keys, tstep, t, q_, p_, mesh, u_, newfolder, velocity_degree,
                     pressure_degree, phase_field_degree, AssignedVectorFunction,
                     constrained_domain, subdomains, **NS_namespace):
    """A pre_solve_hook's set-up for Stats/ and Timestamps/: the statistics'
    folder and volume (setup_stats), Timestamps/ described with the parameters
    named in keys (write_timestamps_info), and the first timestamp. Returns the
    names temporal_hook uses (uv, timestampsfolder, statsfolder, volume)."""
    timestampsfolder = path.join(newfolder, "Timestamps")
    uv = AssignedVectorFunction(u_, name="u")
    makedirs_on_root(timestampsfolder)
    write_timestamps_info(timestampsfolder, mesh, {key: NS_namespace[key] for key in keys},
                          velocity_degree, pressure_degree, phase_field_degree,
                          constrained_domain, subdomains)
    write_timestamp(tstep, t, mesh, uv, q_, p_, timestampsfolder)
    return dict(uv=uv, timestampsfolder=timestampsfolder, **setup_stats(mesh, newfolder))


def read_phase_field(fname, mesh, q_):
    """The phase field stored as "phi" in the HDF5 file fname (e.g. a file
    written by write_timestamp)."""
    phi__ = Function(subspace(function_space(q_['phig']), 0))
    return read_function_h5(fname, phi__, "phi")


# The file holding the dof tables of a run's timestamps, by folder.
_STAMP_TABLES = {}


def write_timestamp(tstep, t, mesh, uv, q_, p_, timestampsfolder):
    """Write velocity, pressure and phase field to up_<tstep>.h5 and list the file
    in timestamps.dat, as its last step.

    The fields' dof tables are written once per run, to dofs_<first step>.h5 next
    to the files, and linked into each file (HDF5 external links, which readers
    follow): a file holds only its values.

    A restart writes the step it starts from again, and an earlier run may have
    listed later steps (a restart from an older checkpoint). Those steps belong
    to the other history: they are dropped from the list and their files
    deleted, so that the list is always one run's history."""
    uv()
    h5fname = "up_{}.h5".format(tstep)
    phi__ = phase_on_flow_mesh(q_)      # on the dual mesh, phi at the flow mesh's nodes
    phi__.rename("phi", "phi")
    from partractools import case
    P = physical_pressure(q_, Function(function_space(p_)))
    fields = {"u": uv, "p": P, "phi": phi__}
    tables = _STAMP_TABLES.get(timestampsfolder)
    if tables is None:
        tables = _STAMP_TABLES[timestampsfolder] = "dofs_{}.h5".format(tstep)
        for i, (name, f) in enumerate(fields.items()):
            write_dof_tables(path.join(timestampsfolder, tables), function_space(f), name,
                       mode="a" if i else "w")
    for i, (name, f) in enumerate(fields.items()):
        write_function_h5(path.join(timestampsfolder, h5fname), f, name,
                       mode="a" if i else "w", dofs=(tables, name))
    if MPI.rank(MPI.comm_world) == 0:
        stamps = path.join(timestampsfolder, "timestamps.dat")
        last = _STAMP_LAST.get(timestampsfolder)
        _STAMP_LAST[timestampsfolder] = tstep
        if last is not None and last < tstep:    # this process wrote the list's last line
            case.write_stamps(stamps, [("{:.6f}".format(t), h5fname)], mode="a")
            return
        listed = case.read_stamps(stamps) if path.exists(stamps) else []
        keep = [(nums, f) for nums, f in listed if _stamp_step(f) < tstep]
        if len(keep) == len(listed):
            case.write_stamps(stamps, [("{:.6f}".format(t), h5fname)], mode="a")
        else:
            later = [f for _, f in listed if _stamp_step(f) > tstep]
            later += [f for f in listdir(timestampsfolder)
                      if f.startswith("dofs_") and _stamp_step(f) > tstep]
            for f in later:
                if path.exists(path.join(timestampsfolder, f)):
                    remove(path.join(timestampsfolder, f))
            case.write_stamps(stamps, keep + [("{:.6f}".format(t), h5fname)], mode="w")


#: per Timestamps folder, the step this process last listed there (rank 0): a later step
#: is appended without reading the list again
_STAMP_LAST = {}


def _stamp_step(fname):
    """The time step of a file up_<tstep>.h5 or dofs_<tstep>.h5 that write_timestamp
    wrote."""
    return int(path.splitext(fname)[0].split("_")[-1])
