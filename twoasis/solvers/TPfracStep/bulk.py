"""The capillary coupling through a P1 chemical potential: everywhere ("p1") or in the bulk
only ("bulk"), chns_solver's coupling, for the coupled (monolithic.py) and the split (BDF.py)
CH-NS step.

With Pi_1 the P1 interpolation on the P2 space W of (phi, g) and D = smoothstep(|phi*|;
bulk_ramp) at the edge dofs (the only rows of I - Pi_1), rebuilt each step from the
extrapolated phase phi*,

    N = D (I - Pi_1)    ("bulk"),    N = I - Pi_1    ("p1"),    Pi = I - N:

P1 in the bulk, where g's mesh-scale modes are, which a P1 pressure cannot absorb and a
degenerate mobility does not damp; the full P2 coupling on the interface, where the capillary
force sits. The force takes Pi g, and the advection's test function Pi xi. Pi 1 = 1 for any
D, so phi's total stays exact, and the force and the advection stay each other's transpose.

- The coupled step has both in its matrix, C Pi and Pi^T T.
- The split step has the force on the right-hand side, from g - N g, and the advection in the
  phase field's matrix, to which it adds -N^T A_adv, A_adv the advection alone: with D = 0
  this adds exact zeros, and the step is the unprojected one to the last bit. The force has
  the new g and the advection the extrapolated velocity, so in the split step their exchange
  of energy balances only to the splitting's error, as without the projection.
"""
import numpy as np

from feluga.fast_interpolation import p1_interpolant, p2_edges
from feluga.ksp import matrix_of_rows
from twoasis.backend import as_backend_type, name as backend_name
from twoasis.common.utilities import _mat, _vec

COUPLINGS = ("p1", "bulk")


def smoothstep(x, a, b):
    """0 below a, 1 above b, C1 in between (3 t^2 - 2 t^3)."""
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class BulkProjection:
    """N and Pi (the module docstring) on the P2 space W, PETSc matrices with the layout of
    `Apf`, a matrix on W. `phig_s` is the Function on W that holds phi*. `update` sets their
    values for a step (their patterns, and those of the products with them, are fixed); for
    "p1" they are constant."""

    def __init__(self, coupling, W, Apf, phig_s, bulk_ramp, bcs_p=()):
        if backend_name != "dolfin":
            raise ValueError("chns_solver coupling {!r} is for the dolfin backend only (here {}): "
                             "a P1 phase field needs none".format(coupling, backend_name))
        if any(hasattr(bc, 'update_physical') for bc in bcs_p):
            raise ValueError("chns_solver coupling {!r} does not handle the physical pressure's "
                             "boundary rows yet".format(coupling))
        self.phig_s, self.ramp = phig_s, [float(x) for x in bulk_ramp]
        ends, phi_edge = p2_edges(W)
        self.Pi = p1_interpolant(W, ends)           # Pi_1
        self.N = self.Pi.copy()
        self.N.scale(-1.0)
        self.N.shift(1.0)                           # I - Pi_1
        self.work = self.N.createVecLeft()
        self.NtA = None                             # project_test's product
        self.bulk = coupling == "bulk"
        if self.bulk:
            self.E = self.N.copy()                  # I - Pi_1, kept
            # phi at the edge of each edge dof, of phi's and of g's; zero at the vertices
            self.S_edge = matrix_of_rows(phi_edge[:, None], np.ones((len(phi_edge), 1)),
                                         W.mesh().mpi_comm())
            self.dvec = self.N.createVecLeft()

    def update(self):
        """N and Pi for the step's phi*."""
        if not self.bulk:
            return
        from petsc4py import PETSc
        same = PETSc.Mat.Structure.SAME_NONZERO_PATTERN
        self.S_edge.mult(_vec(self.phig_s.vector()), self.dvec)
        a = self.dvec.getArray()
        a[:] = smoothstep(np.abs(a), *self.ramp)
        self.E.copy(self.N, same)
        self.N.diagonalScale(L=self.dvec)
        self.N.copy(self.Pi, same)
        self.Pi.scale(-1.0)
        self.Pi.shift(1.0)

    def apply(self, x, y):
        """y = Pi x, computed as x - N x (exact where D = 0); y's ghosts updated."""
        self.N.mult(_vec(x), self.work)
        y.zero()
        y.axpy(1.0, x)
        _vec(y).axpy(-1.0, self.work)
        as_backend_type(y).update_ghost_values()

    def project_test(self, A, A_adv):
        """A += (Pi^T - 1) A_adv = -N^T A_adv: A's advection, assembled in it with the test
        function xi and alone in A_adv (one matrix, reassembled each step), tested with Pi xi
        instead. An edge's cells hold its two vertices, so the product lies within the pattern
        of A."""
        from petsc4py import PETSc
        self.NtA = self.N.transposeMatMult(_mat(A_adv), result=self.NtA)
        _mat(A).axpy(-1.0, self.NtA, structure=PETSc.Mat.Structure.SUBSET_NONZERO_PATTERN)
