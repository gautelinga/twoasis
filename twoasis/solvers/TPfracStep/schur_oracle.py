"""Diagnosis of the coupled CH-NS step's phase-field Schur approximation (monolithic.py),
with exact (LU) inner solves only: an oracle, not a solver. chns_solver keys:

- "spectrum": n > 0 computes, on the first coupled step, the n largest-magnitude
  eigenvalues of S Phat^-1, Phat = P or the candidate's block ("shenyang", "tangential";
  not "swap"), S P^-1 = I - L K^-1 U P^-1 (S the phase field's Schur complement, P the
  (phi, g) matrix, K the velocity-pressure block, U = (W C, B) and L = T the couplings)
  by SLEPc's Krylov-Schur on a shell, and writes them with each eigenvector's share on
  the interface band (|phi*| < 0.9) to "spectrum_file" (JSON, rank 0).
- "schur": the preconditioner's approximation:
    "P"           S ~ P (the default, monolithic.py's);
    "shenyang"    S ~ P - sum_i T_i diag(A_i)^-1 W C_i, the velocity response without the
                  pressure (Shen-Yang's added mobility, algebraically);
    "shenyang_hf" the same on g's part a P1 pressure cannot absorb, W C (I - Pi), Pi the P1
                  interpolation; "shenyang_hf2" also (I - Pi)^T on the phase field's rows;
    "tangential"  S ~ P + int D |grad phi*| (P_G grad g).(P_G grad xi), P_G = I - n n,
                  n = grad phi*/|grad phi*|, D = "schur_d": a mobility on the interface,
                  tangential to it;
    "swap"        the block lower-triangular [[S_flow, 0], [T, P]] with
                  S_flow ~ K - W C D_g A D_phi T: the phase field eliminated in the limit
                  of zero mobility, A the convex part of the free energy's Hessian
                  (sigma_bar eps K + sigma_bar/eps max(3 phi*^2 - 1, 0) M), D_g the lumped
                  g mass^-1, D_phi = (alpha0 M_L)^-1;
    "swapd"       the same with D_phi = (alpha0 M_L + d)^-1, d = diag(B_m D_g A), the
                  phase field's own relaxation in one step (B_m the mobility block).
  Every choice but "P" needs inner="lu".
Lumped masses: HRZ (the diagonal scaled to the subspace's total mass), since a P2 row sum
vanishes at the vertices."""

import json

import numpy as np


from twoasis.backend import as_backend_type, assemble, dx, split, TestFunctions, TrialFunctions, ufl
from twoasis.problems import info_red

SCHURS = ("P", "shenyang", "shenyang_hf", "shenyang_hf2", "tangential", "swap", "swapd")


def _mat(A):
    return as_backend_type(A).mat()


def _vec(x):
    return as_backend_type(x).vec()


def _p2_cells(W):
    """The P2 (phi, g) space W's local cells as global dof indices, one (cells, dofs) array a
    subspace, the edges of the reference simplex as local vertex pairs (FIAT's numbering: on
    a P2 cell the vertex dofs come first, local 0..dim, and edge e's dof is local dim+1+e), and
    W's owned range of global dofs."""
    import FIAT
    mesh = W.mesh()
    dim = mesh.topology().dim()
    if dim not in (2, 3) or any(W.sub(i).ufl_element().degree() != 2 for i in (0, 1)):
        raise ValueError("the P1 interpolation of the coupling: P2 on triangles or tetrahedra only")
    l2g = W.dofmap().tabulate_local_to_global_dofs()
    cells = [l2g[np.array([W.sub(i).dofmap().cell_dofs(c) for c in range(mesh.num_cells())],
                          dtype=np.int64).reshape(mesh.num_cells(), -1)] for i in (0, 1)]
    edges = np.array([FIAT.ufc_simplex(dim).get_topology()[1][e]
                      for e in range(dim * (dim + 1) // 2)])
    return cells, edges, dim, W.dofmap().ownership_range()


def _coo(sizes, rows, cols, vals, owned):
    """An AIJ matrix (layout `sizes`) from entries that repeat across cells with equal values:
    each rank keeps its owned rows, each entry once, and passes them as its CSR block."""
    from petsc4py import PETSc
    lo, hi = owned
    if sizes[0][0] != hi - lo:
        raise ValueError("the matrix layout does not follow the space's owned dofs")
    keep = (rows >= lo) & (rows < hi)
    rc, k = np.unique(np.stack([rows[keep], cols[keep]]), axis=1, return_index=True)  # row-major
    indptr = np.searchsorted(rc[0], np.arange(lo, hi + 1)).astype(PETSc.IntType)
    A = PETSc.Mat().createAIJ(sizes, csr=(indptr, rc[1].astype(PETSc.IntType),
                                          vals[keep][k].astype(PETSc.ScalarType)),
                              comm=PETSc.COMM_WORLD)
    A.assemble()
    return A


def p1_interpolation(W, sizes):
    """Pi on the mixed P2 space W of (phi, g), triangles or tetrahedra: each subspace's field to
    its P1 interpolant (vertex values kept, an edge's value the mean of its two vertices'), as
    a P2 field. Pi 1 = 1. The edge rows carry an explicit zero diagonal (for I - Pi). A PETSc
    AIJ matrix with the row and column layout `sizes`."""
    cells, edges, dim, owned = _p2_cells(W)
    rows, cols, vals = [], [], []
    for cd in cells:
        nv = dim + 1
        for k in range(nv):                                  # the vertices
            rows.append(cd[:, k]); cols.append(cd[:, k]); vals.append(np.ones(len(cd)))
        for e, (a, b) in enumerate(edges):                   # edge e between vertices a and b
            r = cd[:, nv + e]
            for c, v in ((cd[:, a], 0.5), (cd[:, b], 0.5), (r, 0.0)):
                rows.append(r); cols.append(c); vals.append(np.full(len(cd), v))
    return _coo(sizes, np.concatenate(rows), np.concatenate(cols), np.concatenate(vals), owned)


def edge_phi(W, sizes):
    """S on the mixed P2 space W of (phi, g), triangles or tetrahedra: (S x)_e = x's phi at the
    edge of dof e, for the edge dofs of both subspaces (zero rows at the vertices), so that S
    phig* gives phi* where I - Pi_1 has its rows. A PETSc AIJ matrix with the layout `sizes`."""
    cells, edges, dim, owned = _p2_cells(W)
    nv = dim + 1
    phi_edges = cells[0][:, nv:nv + len(edges)].ravel()
    rows = np.concatenate([cd[:, nv:nv + len(edges)].ravel() for cd in cells])
    cols = np.concatenate([phi_edges, phi_edges])
    return _coo(sizes, rows, cols, np.ones(len(rows)), owned)


def smoothstep(x, a, b):
    """0 below a, 1 above b, C1 in between (3 t^2 - 2 t^3)."""
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class Oracle:
    """The extra matrices of the candidates and the spectrum, for the CoupledCHNS `o`."""

    def __init__(self, o, W, phig_s, cfg):
        self.o, self.W, self.phig_s = o, W, phig_s
        self.schur = cfg["schur"]
        self.D = float(cfg["schur_d"])
        self.nev = int(cfg["spectrum"])
        self.spectrum_file = cfg["spectrum_file"]
        self.done_spectrum = False
        phi_s = split(phig_s)[0]
        phi, g = TrialFunctions(W)
        xi, eta = TestFunctions(W)
        self.phi_s, self.trial, self.test = phi_s, (phi, g), (xi, eta)
        # the dofs of phi and g in the mixed space, and their lumped masses
        mass = _mat(assemble(phi * xi * dx + g * eta * dx))
        diag = mass.getDiagonal()
        self.is_phi = np.asarray(W.sub(0).dofmap().dofs(), dtype=np.int32)
        self.is_g = np.asarray(W.sub(1).dofmap().dofs(), dtype=np.int32)
        r0 = diag.getOwnershipRange()[0]
        area = assemble(1.0 * dx(domain=W.mesh()))
        from mpi4py import MPI
        comm = W.mesh().mpi_comm()
        dl = diag.getArray().copy()
        self.mask_phi = np.zeros_like(dl, dtype=bool)
        self.mask_phi[self.is_phi - r0] = True
        for m in (self.mask_phi, ~self.mask_phi):
            s = comm.allreduce(dl[m].sum(), op=MPI.SUM)
            dl[m] *= area / s
        self.ml = diag.duplicate()
        self.ml.setArray(dl)                     # HRZ-lumped mass on both subspaces
        # the interface band's mass, for the eigenvectors' localisation
        band = ufl.conditional(ufl.lt(abs(phi_s), 0.9), 1.0, 0.0)
        self.band_form = band * (phi * xi + g * eta) * dx
        self.mass = mass

    # ---- the candidates' matrices -------------------------------------------------
    def a_convex(self, sigma_bar, epsilon):
        """The convex part of the energy's Hessian, in g's rows and phi's columns."""
        phi, _ = self.trial
        _, eta = self.test
        f2 = ufl.max_value(3.0 * self.phi_s ** 2 - 1.0, 0.0)
        return _mat(assemble(sigma_bar * epsilon * ufl.inner(ufl.grad(phi), ufl.grad(eta)) * dx
                             + sigma_bar / epsilon * f2 * phi * eta * dx))

    def tangential(self):
        """The interface-tangential mobility term, in phi's rows and g's columns."""
        _, g = self.trial
        xi, _ = self.test
        gp = ufl.grad(self.phi_s)
        a = ufl.sqrt(ufl.inner(gp, gp) + 1e-12)
        n = gp / a
        Pg = ufl.grad(g) - ufl.inner(ufl.grad(g), n) * n
        Px = ufl.grad(xi) - ufl.inner(ufl.grad(xi), n) * n
        return _mat(assemble(self.D * a * ufl.inner(Pg, Px) * dx))

    def shenyang(self):
        """-sum_i T_i diag(A_i)^-1 W C_i, on the mixed space."""
        o = self.o
        from petsc4py import PETSc
        out = None
        for i in range(len(o.vp.uc)):
            dA = o.vp.Amats[i].getDiagonal()
            dA.reciprocal()
            X = o.WC[i].copy()
            X.diagonalScale(L=dA)                # diag(A_i)^-1 W C_i
            Y = _mat(o.Tm[i]).matMult(X)
            if out is None:
                out = Y
            else:
                out.axpy(1.0, Y, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
        out.scale(-1.0)
        return out

    def p1_interpolation(self):
        if getattr(self, "Pi", None) is None:
            self.Pi = p1_interpolation(self.W, _mat(self.o.Apf).getSizes())
        return self.Pi

    def shenyang_hf(self, both):
        """The Shen-Yang term on the part of g a P1 pressure cannot absorb:
        -[(I - Pi)^T] sum_i T_i diag(A_i)^-1 W C_i (I - Pi)."""
        from petsc4py import PETSc
        S = self.shenyang()
        Pi = self.p1_interpolation()
        IP = Pi.copy()
        IP.scale(-1.0)
        IP.shift(1.0)                                   # I - Pi
        out = S.matMult(IP)
        if both:
            out = IP.transposeMatMult(out)
        return out

    def pc_matrix(self, alpha0):
        """The phase-field block the preconditioner solves (a new AIJ matrix)."""
        from petsc4py import PETSc
        P = _mat(self.o.Apf).copy()
        extra = {"shenyang": self.shenyang, "tangential": self.tangential,
                 "shenyang_hf": lambda: self.shenyang_hf(False),
                 "shenyang_hf2": lambda: self.shenyang_hf(True)}[self.schur]()
        P.axpy(1.0, extra, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
        return P

    def flow_schur(self, alpha0, sigma_bar, epsilon):
        """S_flow ~ K - W C D_g A D_phi T as a nest, then AIJ."""
        from petsc4py import PETSc
        o, vp = self.o, self.o.vp
        d = len(vp.uc)
        A = self.a_convex(sigma_bar, epsilon)
        inv = self.ml.copy()
        inv.reciprocal()
        dg = inv.copy()
        arr = dg.getArray()
        arr[self.mask_phi] = 0.0
        dg.setArray(arr)
        dphi = self.ml.copy()
        dphi.scale(alpha0)
        if self.schur == "swapd":
            # d = diag(B_m D_g A): the phase field's own relaxation within one step
            Bm = _mat(o.Apf).copy()
            Bm.diagonalScale(R=dg)               # B_m D_g (only g's columns survive)
            dd = Bm.matMult(A).getDiagonal()
            a = dphi.getArray()
            a[self.mask_phi] += np.maximum(dd.getArray()[self.mask_phi], 0.0)
            dphi.setArray(a)
        dphi.reciprocal()
        a = dphi.getArray()
        a[~self.mask_phi] = 0.0
        dphi.setArray(a)
        A.diagonalScale(L=dg, R=dphi)            # D_g A D_phi
        X = [o.WC[i].matMult(A) for i in range(d)]
        rows = []
        for i in range(d):
            row = []
            for j in range(d):
                Z = X[i].matMult(_mat(o.Tm[j]))
                Z.scale(-1.0)
                if i == j:
                    Ai = vp.Amats[i].copy()
                    Ai.axpy(1.0, Z, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
                    Z = Ai
                row.append(Z)
            rows.append(row + [vp.WG[i]])
        rows.append(vp.D + [vp.C])
        nest = PETSc.Mat().createNest(rows, comm=PETSc.COMM_WORLD)
        nest.setUp()
        return nest.convert("aij", out=PETSc.Mat())

    # ---- the spectrum ---------------------------------------------------------------
    def spectrum(self, tstep, dt):
        """The n largest eigenvalues of S P^-1 and their eigenvectors' band shares."""
        from petsc4py import PETSc
        from slepc4py import SLEPc
        o = self.o
        P = _mat(o.Apf)
        oracle = self

        class Shell:
            def mult(self, mat, x, y):
                oracle.apply_SPinv(x, y)
        n = P.getSizes()
        E = PETSc.Mat().createPython(n, Shell(), comm=PETSc.COMM_WORLD)
        E.setUp()
        eps = SLEPc.EPS().create(PETSc.COMM_WORLD)
        eps.setOperators(E)
        eps.setProblemType(SLEPc.EPS.ProblemType.NHEP)
        eps.setWhichEigenpairs(SLEPc.EPS.Which.LARGEST_MAGNITUDE)
        eps.setDimensions(nev=self.nev, ncv=max(2 * self.nev + 1, self.nev + 30))
        eps.setTolerances(tol=1e-6, max_it=300)
        eps.solve()
        nconv = eps.getConverged()
        Mb = _mat(assemble(self.band_form))
        vr, vi = P.createVecs()
        t = vr.duplicate()
        out = []
        def shares(v):
            """v's mass share on the interface band, and its g part's share."""
            Mb.mult(v, t)
            band = v.dot(t)
            self.mass.mult(v, t)
            tot = v.dot(t)
            vg = v.copy()
            a = vg.getArray()
            a[self.mask_phi] = 0.0
            vg.setArray(a)
            self.mass.mult(vg, t)
            return band / tot, vg.dot(t) / tot

        z = vr.duplicate()
        pics = []
        for k in range(nconv):
            lam = eps.getEigenpair(k, vr, vi)
            o.kpf_apply.solve(vr, z)                 # the eigenvector in the solution space
            bx, gx = shares(vr)
            bz, gz = shares(z)
            out.append(dict(re=lam.real, im=lam.imag, band_x=bx, g_x=gx, band_z=bz, g_z=gz))
            if k < 4 and PETSc.COMM_WORLD.getSize() == 1:
                pics.append(self.vertex_values(z))
        if pics:
            mesh = self.W.mesh()
            np.savez(self.spectrum_file.replace(".json", "") + "_vec.npz", xy=mesh.coordinates(),
                     cells=mesh.cells(), phi=self.vertex_values(self.phig_s.vector().vec())[0],
                     z=np.array(pics))
        info_red("schur_oracle: {} eigenvalues of S P^-1 (largest {:.4g})".format(
            nconv, max(abs(complex(r["re"], r["im"])) for r in out) if out else float("nan")))
        if PETSc.COMM_WORLD.getRank() == 0:
            with open(self.spectrum_file, "w") as f:
                json.dump(dict(tstep=tstep, dt=dt, schur=self.schur, eig=out,
                               its=eps.getIterationNumber()), f)

    def vertex_values(self, v):
        """(phi, g) of the mixed-space PETSc vector v at the mesh's vertices (serial)."""
        from twoasis.backend import Function
        f = Function(self.W)
        f.vector()[:] = v.getArray()
        mesh = self.W.mesh()
        return np.array([c.compute_vertex_values(mesh) for c in f.split(deepcopy=True)])

    def apply_SPinv(self, x, y):
        """y = S Phat^-1 x = P z - L K^-1 U z, z = Phat^-1 x, with the LU solves of the
        inner KSPs (Phat = P, or the candidate's matrix)."""
        o = self.o
        isets, vis, d = o.isets, o.vp.isets, len(o.vp.uc)
        z = x.duplicate()
        o.kpf_apply.solve(x, z)                         # Phat^-1 x
        for i in range(d):
            dst = o.rn.getSubVector(vis[i])
            o.WC[i].mult(z, dst)
            o.rn.restoreSubVector(vis[i], dst)
        dst = o.rn.getSubVector(vis[d])
        if o.Bpg is not None:
            o.Bpg.mult(z, dst)
        else:
            dst.set(0.0)
        o.rn.restoreSubVector(vis[d], dst)
        o.zn.set(0.0)
        o.kns_apply.solve(o.rn, o.zn)                   # K^-1 U z
        _mat(o.Apf).mult(z, y)
        t = x.duplicate()
        for i in range(d):
            zi = o.zn.getSubVector(vis[i])
            _mat(o.Tm[i]).mult(zi, t)
            y.axpy(-1.0, t)
            o.zn.restoreSubVector(vis[i], zi)


class LowerCHNSPreconditioner:
    """[[S_flow, 0], [T, P]]^-1: the flow by LU on S_flow, then the phase field by P's
    KSP on its residual less T times the flow's correction."""

    def __init__(self, owner):
        self.o = owner
        self.its = [0, 0]

    def apply(self, pc, r, z):
        o = self.o
        isets, vis, d = o.isets, o.vp.isets, len(o.vp.uc)
        for i in range(d + 1):
            ri, dst = r.getSubVector(isets[i]), o.rn.getSubVector(vis[i])
            ri.copy(dst)
            r.restoreSubVector(isets[i], ri)
            o.rn.restoreSubVector(vis[i], dst)
        o.zn.set(0.0)
        o.kflow.solve(o.rn, o.zn)
        r_pf, z_pf = r.getSubVector(isets[-1]), z.getSubVector(isets[-1])
        rr = r_pf.copy()
        t = r_pf.duplicate()
        for i in range(d + 1):
            src, zi = o.zn.getSubVector(vis[i]), z.getSubVector(isets[i])
            src.copy(zi)
            if i < d:
                _mat(o.Tm[i]).mult(src, t)
                rr.axpy(-1.0, t)
            o.zn.restoreSubVector(vis[i], src)
            z.restoreSubVector(isets[i], zi)
        o.kpf_apply.solve(rr, z_pf)
        r.restoreSubVector(isets[-1], r_pf)
        z.restoreSubVector(isets[-1], z_pf)
