"""The coupled step's P1-interpolated coupling ("p1") and its bulk-only form ("bulk"),
chns_solver's coupling, on triangles and tetrahedra (bulk.py), in the coupled and the split step.

- The operators, serial and on 2 ranks: Pi_1 keeps P1 fields and constants and gives an
  edge the mean of its vertices; S gives phi* at the edge dofs of both subspaces and zero
  at the vertices; in 2D both equal the per-cell loop they replaced, entry for entry.
- The limits, on a coarse 3D bubble: a ramp above every |phi*| (D = 0) is the full
  coupling, one below (D = 1) is "p1", to the last bit over three coupled steps; the same
  for the split step, in 2D and 3D.
- The split step with "bulk": phi's total exact, the same result on two ranks, and "auto"
  through both steps.
Run as a script (`python test_bulk_coupling.py <dim>`) it checks the operators on the
ranks it was started with.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import COLS, QUIET, dolfin_only, load_tdata, require_mpi, run_concurrently, run_twoasis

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
    from dolfin import (Expression, FiniteElement, Function, FunctionSpace, MixedElement,
                        TestFunction, TrialFunction, as_backend_type, assemble, dx, inner,
                        interpolate)
    from twoasis.solvers.TPfracStep.bulk import BulkProjection
    mesh, W = _space(dim)
    A = assemble(inner(TrialFunction(W), TestFunction(W)) * dx)
    projection = BulkProjection("bulk", W, A, Function(W), [0.9, 0.97])
    Pi, S = projection.Pi, projection.S_edge                # Pi is Pi_1 until the first update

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
        Pl, Sl = _loop_operators(W, Pi.getSizes())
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


def test_coupling_needs_dolfin(tmp_path, monkeypatch):
    """The operators are dolfin's: on DOLFINx a coupling that needs them is refused."""
    pytest.importorskip("dolfinx")
    monkeypatch.setenv("TWOASIS_BACKEND", "dolfinx")
    with pytest.raises(AssertionError, match="dolfin backend only"):
        run_twoasis(tmp_path, **dict(QUIET, problem="Bubble2D", res=1 / 8, velocity_degree=2,
                                     phase_field_degree=2, mobility_degeneracy=2,
                                     chns_solve="coupled"))


@dolfin_only
def test_bulk_limits_3d(tmp_path):
    """On tetrahedra: "bulk" with D = 0 is "full", with D = 1 is "p1", to the last bit over three
    coupled steps (statistics and outer iterations), with a degenerate mobility."""
    from twoasis.common import telemetry
    common = dict(QUIET, problem="Bubble3D", res=1 / 8, dt=0.002, T=0.006, solver="BDF",
                  velocity_degree=2, phase_field_degree=2, velocity_pressure_solve="coupled",
                  chns_solve="coupled", mobility_degeneracy=2, mobility_floor=3e-3, telemetry=True)
    sol = '{{"relative_tolerance":1e-10,"absolute_tolerance":1e-14,"coupling":"{}"{}}}'
    cases = {"full": sol.format("full", ',"reference_full":true'), "bulk0": sol.format("bulk", ',"bulk_ramp":[2,3]'),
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


SPLIT = dict(QUIET, solver="BDF", velocity_degree=2, phase_field_degree=2, chns_solve="split",
             mobility_degeneracy=2, mobility_floor=3e-3, dt=0.001, T=0.003)


@dolfin_only
@pytest.mark.parametrize("problem", [dict(problem="Bubble2D", res=1 / 16),
                                     dict(problem="Bubble3D", res=1 / 8)],
                         ids=["2d", "3d"])
def test_split_limits(tmp_path, problem):
    """The split step: "bulk" with D = 0 is the unprojected step, with D = 1 is "p1", to the last
    bit; phi's total is exact for all; "bulk" on two ranks agrees with the serial run."""
    require_mpi(2)
    cases = {"full": '{"coupling":"full","reference_full":true}',
             "bulk0": '{"coupling":"bulk","bulk_ramp":[2,3]}',
             "p1": '{"coupling":"p1"}', "bulk1": '{"coupling":"bulk","bulk_ramp":[-2,-1]}',
             "bulk": "{}", "bulk_np2": "{}"}
    tight = dict(phase_field_krylov_solver='{"relative_tolerance":1e-12}')
    for name in cases:
        (tmp_path / name).mkdir()
    calls = [lambda n=n, c=c: run_twoasis(
        tmp_path / n, nprocs=2 if n.endswith("np2") else 1, chns_solver=c,
        **dict(SPLIT, **problem, **(tight if n in ("bulk", "bulk_np2") else {})))
        for n, c in cases.items()]
    run_concurrently(*calls[:4])
    run_concurrently(*calls[4:])
    phim = COLS["phim"] + (problem["problem"] == "Bubble3D")    # 3D: after u2m
    td = {n: load_tdata(tmp_path / n) for n in cases}
    for a, b in (("full", "bulk0"), ("p1", "bulk1")):
        assert len(td[a]) == 3 and np.array_equal(td[a], td[b]), (a, b, np.abs(td[a] - td[b]).max())
    assert not np.array_equal(td["full"], td["p1"])
    for n, a in td.items():
        assert np.isfinite(a).all() and np.ptp(a[:, phim]) < 1e-9, n
    scale = np.abs(td["bulk"]).max(axis=0) + 1e-12
    assert (np.abs(td["bulk"] - td["bulk_np2"]) <= 1e-5 * scale + 1e-9).all()


@dolfin_only
def test_auto_degenerate(tmp_path):
    """chns_solve="auto" with a degenerate mobility: "bulk" in both steps, through a switch."""
    from twoasis.common import telemetry
    run_twoasis(tmp_path, **dict(
        SPLIT, problem="Bubble2D", res=1 / 32, dt=0.0002, T=0.02, chns_solve="auto",
        dt_split_max=0.0004, telemetry=True,
        dt_adapt='{"tol_x": 1e-3, "rtol_u": 1e-2, "atol_u": 1e-4, "dt_max": 0.004}'))
    records = telemetry.read(str(tmp_path / "results" / "data" / "1" / "Stats" / "telemetry.jsonl"))
    modes = [r["mode"] for r in records]
    assert set(modes) == {"split", "coupled"}, modes
    td = load_tdata(tmp_path)
    assert np.isfinite(td).all() and np.ptp(td[:, COLS["phim"]]) < 1e-9


if __name__ == "__main__":
    check_operators(int(sys.argv[1]))
