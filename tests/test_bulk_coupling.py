"""The coupled step's P1-interpolated coupling ("p1") and its bulk-only form ("bulk"),
chns_solver's coupling, on triangles and tetrahedra (schur_oracle.p1_interpolation,
edge_phi; monolithic.CoupledCHNS.bulk_pi).

- The operators, serial and on 2 ranks: Pi_1 keeps P1 fields and constants and gives an
  edge the mean of its vertices; S gives phi* at the edge dofs of both subspaces and zero
  at the vertices; in 2D both equal the per-cell loop they replaced, entry for entry.
- The limits, on a coarse 3D bubble: a ramp above every |phi*| (D = 0) is the full
  coupling, one below (D = 1) is "p1", to the last bit over three coupled steps.
Run as a script (`python test_bulk_coupling.py <dim>`) it checks the operators on the
ranks it was started with.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import QUIET, dolfin_only, load_tdata, require_mpi, run_concurrently, run_twoasis

HERE = Path(__file__).resolve().parent


def _space(dim):
    from dolfin import FiniteElement, FunctionSpace, MixedElement, UnitCubeMesh, UnitSquareMesh
    mesh = UnitSquareMesh(6, 5) if dim == 2 else UnitCubeMesh(3, 3, 2)
    P2 = FiniteElement("P", mesh.ufl_cell(), 2)
    return mesh, FunctionSpace(mesh, MixedElement([P2, P2]))


def _loop_operators(W, sizes):
    """Pi_1 and S as the per-cell loop built them before (triangles only), for comparison."""
    from petsc4py import PETSc
    Pi = PETSc.Mat().createAIJ(sizes, nnz=3, comm=PETSc.COMM_WORLD)
    S = PETSc.Mat().createAIJ(sizes, nnz=1, comm=PETSc.COMM_WORLD)
    for A in (Pi, S):
        A.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, False)
    ins = PETSc.InsertMode.INSERT_VALUES
    dms = [W.sub(i).dofmap() for i in (0, 1)]
    for c in range(W.mesh().num_cells()):
        gd = [[dm.local_to_global_index(int(i)) for i in dm.cell_dofs(c)] for dm in dms]
        for sub in (0, 1):
            for k in range(3):
                Pi.setValue(gd[sub][k], gd[sub][k], 1.0, addv=ins)
            for k in range(3):
                a, b = [m for m in range(3) if m != k]
                Pi.setValue(gd[sub][3 + k], gd[sub][a], 0.5, addv=ins)
                Pi.setValue(gd[sub][3 + k], gd[sub][b], 0.5, addv=ins)
            for k in range(3, 6):
                S.setValue(gd[sub][k], gd[0][k], 1.0, addv=ins)
    for A in (Pi, S):
        A.assemble()
    return Pi, S


def check_operators(dim):
    from dolfin import (Expression, FiniteElement, FunctionSpace, MixedElement, TestFunction,
                        TrialFunction, as_backend_type, assemble, dx, inner, interpolate)
    from twoasis.solvers.TPfracStep.schur_oracle import edge_phi, p1_interpolation
    mesh, W = _space(dim)
    sizes = as_backend_type(assemble(inner(TrialFunction(W), TestFunction(W)) * dx)).mat().getSizes()
    Pi, S = p1_interpolation(W, sizes), edge_phi(W, sizes)

    def vec(exprs, space=W):
        return as_backend_type(interpolate(Expression(exprs, degree=2), space).vector()).vec()

    def maxdiff(a, b):
        d = a.copy()
        d.axpy(-1.0, b)
        return d.norm(3)                                    # the max norm

    lin = ("1 + 2*x[0] - x[1]" + (" + 0.5*x[2]" if dim == 3 else ""), "3 - x[0] + 4*x[1]")
    quad = ("x[0]*x[0] + x[1]*" + ("x[2]" if dim == 3 else "x[1]"), "x[0]*x[1] - 2*x[1]*x[1]")
    x = vec(lin)
    y = x.duplicate()
    Pi.mult(x, y)
    assert maxdiff(y, x) < 1e-13, "Pi_1 changes a P1 field"
    one = vec(("1", "1"))
    Pi.mult(one, y)
    assert maxdiff(y, one) < 1e-14, "Pi_1 1 != 1"
    # a quadratic: Pi_1 f is f's P1 interpolant, interpolated back onto P2 (edge = vertex mean)
    P1 = FiniteElement("P", mesh.ufl_cell(), 1)
    W1 = FunctionSpace(mesh, MixedElement([P1, P1]))
    f1 = interpolate(Expression(quad, degree=2), W1)
    expected = as_backend_type(interpolate(f1, W).vector()).vec()
    x = vec(quad)
    Pi.mult(x, y)
    assert maxdiff(y, expected) < 1e-13, "Pi_1's edge rows are not the vertex means"
    # S: phi at the edge dofs, in both subspaces' rows; zero at the vertices (Pi_1's diagonal 1)
    x = vec((quad[0], "7"))                                 # g must not leak into S x
    S.mult(x, y)
    q = vec((quad[0], quad[0]))
    edge = Pi.getDiagonal()
    edge.scale(-1.0)
    edge.shift(1.0)                                         # 1 at the edge dofs, 0 at vertices
    q.pointwiseMult(q, edge)
    assert maxdiff(y, q) < 1e-13, "S is not phi at the edge dofs"
    if dim == 2:                                            # the loop's matrices, entry for entry
        Pl, Sl = _loop_operators(W, sizes)
        for new, old, name in ((Pi, Pl, "Pi_1"), (S, Sl, "S")):
            old.axpy(-1.0, new, structure=False)
            assert old.norm() == 0.0, name + " differs from the loop's"


@dolfin_only
@pytest.mark.parametrize("dim", [2, 3])
def test_operators_serial(dim):
    check_operators(dim)


@dolfin_only
@pytest.mark.parametrize("dim", [2, 3])
def test_operators_two_ranks(dim):
    require_mpi(2)
    # env: Python's copy, without what an MPI started in this process (the serial test) set
    # in the C environment, which would make the child's mpirun fail
    subprocess.run(["mpirun", "-np", "2", sys.executable, str(HERE / "test_bulk_coupling.py"),
                    str(dim)], check=True, timeout=600, env=dict(os.environ))


def test_bulk_limits_3d(tmp_path):
    """On tetrahedra: "bulk" with D = 0 is "full", with D = 1 is "p1", to the last bit over three
    coupled steps (statistics and outer iterations), with a degenerate mobility."""
    from twoasis.common import telemetry
    common = dict(QUIET, problem="Bubble3D", res=1 / 8, dt=0.002, T=0.006, solver="BDF",
                  velocity_degree=2, phase_field_degree=2, velocity_pressure_solve="coupled",
                  chns_solve="coupled", mobility_degeneracy=2, mobility_floor=3e-3, telemetry=True)
    sol = '{{"relative_tolerance":1e-10,"absolute_tolerance":1e-14,"coupling":"{}"{}}}'
    cases = {"full": sol.format("full", ""), "bulk0": sol.format("bulk", ',"bulk_ramp":[2,3]'),
             "p1": sol.format("p1", ""), "bulk1": sol.format("bulk", ',"bulk_ramp":[-2,-1]')}
    for name in cases:
        (tmp_path / name).mkdir()
    run_concurrently(*[lambda n=n, c=c: run_twoasis(tmp_path / n, chns_solver=c, **common)
                       for n, c in cases.items()])

    def its(n):
        return [r["solvers"]["chns"]["its"] for r in
                telemetry.read(str(tmp_path / n / "results" / "data" / "1" / "Stats" / "telemetry.jsonl"))]
    for a, b in (("full", "bulk0"), ("p1", "bulk1")):
        ta, tb = load_tdata(tmp_path / a), load_tdata(tmp_path / b)
        assert len(ta) == 3 and np.array_equal(ta, tb), (a, b, np.abs(ta - tb).max())
        assert its(a) == its(b), (a, b, its(a), its(b))
    assert not np.array_equal(load_tdata(tmp_path / "full"), load_tdata(tmp_path / "p1"))


if __name__ == "__main__":
    check_operators(int(sys.argv[1]))
