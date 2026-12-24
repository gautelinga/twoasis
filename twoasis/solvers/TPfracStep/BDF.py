"""Fractional-step solver for the two-phase model with BDF time stepping (first or
second order) and incremental pressure correction."""
__author__ = "Gaute Linga <gaute.linga@mn.uio.no>"
__date__ = "2022-09-16"
__copyright__ = ("Copyright (C) 2022 " + __author__ + "; based on Oasis, "
                 "Copyright (C) 2013 Mikael Mortensen <mikaem@math.uio.no>")
__license__ = "GNU Lesser GPL version 3 or any later version"

import math

import numpy as np
from twoasis.backend import (
    apply_bc, as_backend_type, as_vector, assemble, Constant, DOLFIN_EPS_LARGE,
    dot, dx, Function, grad, inner, Timer)
from twoasis.problems import info_blue
from twoasis.common.utilities import axpy, mult, pointwise
from twoasis.solvers.TPfracStep import __all__ as _solver_all
from twoasis.solvers.TPfracStep import (
    assemble_phase_field_system, assemble_pressure_matrix, forget_phase_field_preconditioner,
    incremental_pressure_assemble as pressure_assemble,
    incremental_pressure_solve as pressure_solve,
    incremental_velocity_update as velocity_update, krylov_get_solvers,
    phase_field_solve as split_phase_field_solve,
    phase_field_solver, phase_field_system, PhaseFieldOnVelocitySpace, pressure_matrix,
    projection_solver,
    krylov_solver_parameters, rebuild_step, rotational_fields,
    rotational_pressure_update as pressure_update, set_mixed_fields, velocity_matrices,
    convection_form, degenerate_mobility, wall_relaxation_coefficient)
from twoasis.solvers.TPfracStep import bulk as _bulk
from twoasis.solvers.TPfracStep import coupled as _coupled
from twoasis.solvers.TPfracStep import monolithic as _monolithic
from twoasis.solvers.TPfracStep import switch as _switch

# The functions the main script takes from a solver.
__all__ = list(_solver_all)


def coupled_step(chns, chns_switch=None):
    """Whether this step is the coupled CH-NS step: chns is its solver (None when none
    was built), chns_switch chns_solve="auto"'s choice of step (switch.py)."""
    return chns is not None and (chns_switch is None or chns_switch.coupled)


def has_previous_level(x_1, x_2, fields):
    """Whether x_2 holds a usable solution at t - 2*dt for the given fields.

    It does if it differs from x_1 (the solution at t - dt) and is not zero, or
    if the fields are zero at both levels.
    """
    norm_1 = sum(x_1[ui].norm('l2') for ui in fields)
    norm_2 = sum(x_2[ui].norm('l2') for ui in fields)
    diff = sum((x_1[ui] - x_2[ui]).norm('l2') for ui in fields)
    tol = DOLFIN_EPS_LARGE * (1. + norm_1)
    if norm_1 <= tol and norm_2 <= tol:
        return True
    return diff > tol and norm_2 > tol


def setup(u_components, u, v, p, q, bcs, #dt,
          scalar_components, V, Q, x_, x_1, x_2, p_, u_, q_,
          rho, mu, phi_, phi_1, u_1, g_, sigma, epsilon, M, phi, xi, g, eta,
          angles, ds, bdf_order, constant_poisson_coefficient, normal,
          initial_step_1st_order, tstep, rotational,
          velocity_update_solver, assemble_matrix, homogenize, acc, gradp_avg,
          GradFunction, PhiGradRHS, DivRHS, TPsource, krylov_solvers, b,
          velocity_pressure_solve, coupled_krylov_solver, skew_convection, chns_solve,
          chns_solver, VV, dt, NS_parameters, phase_field_krylov_solver, pf_sol=None,
          dt_split_max=None, mobility_degeneracy=0, mobility_floor=1e-3, wall_friction=0.0,
          phase_refine=0, **NS_namespace):
    """Preassemble matrices."""
    sigma_bar = sigma * 3./(2*math.sqrt(2))

    rho_ = Function(V)
    rho_inv_ = Function(V)
    mu_ = Function(V)
    phi_V = PhaseFieldOnVelocitySpace(V)

    # If things need to be precomputed
    set_mixed_fields(phi_V, rho_, rho_inv_, mu_, q_, rho, mu)

    # Mass matrix without density coefficient
    Md = assemble_matrix(inner(u, v) * dx)

    # Viscous term
    a_visc = mu_ * inner(grad(u), grad(v * rho_inv_)) * dx

    # Allocate coefficient matrix (needs reassembling)
    A, Ai = velocity_matrices(Md, bcs, u_components)

    # Allocate Function for holding and computing the velocity divergence on Q
    divu = DivRHS(u_, Q, low_memory=velocity_update_solver.get('low_memory_version', False))

    # Setup for solving convection
    u_adv = as_vector([Function(V) for _ in range(len(u_components))])
    #rho_ * u_1 - M * drho_ * grad(g_)
    a_conv = convection_form(u_adv, u, v, skew_convection)

    # phi* (and g*): the phase field extrapolated to the new time level, for the coupled
    # step, a degenerate mobility and the coupling's projection
    chns_cfg = _monolithic.settings(chns_solver)
    projected = chns_cfg["coupling"] in _bulk.COUPLINGS
    phig_s = None
    if chns_solve != "split" or mobility_degeneracy or projected:
        phig_s = Function(VV['phig'])
    mobility = relax = None
    if mobility_degeneracy:
        mobility = degenerate_mobility(M, phig_s[0], mobility_degeneracy, mobility_floor)
        info_blue("Degenerate mobility: M ((1 - phi*^2)_+^{} + {})".format(
            mobility_degeneracy, mobility_floor))
    if wall_friction:
        relax = Constant(wall_relaxation_coefficient(wall_friction, epsilon))
        info_blue("Wall relaxation: friction {}, 1/Gamma {:.4g}".format(
            wall_friction, float(relax)))

    # Phase-field matrices and forms. phase_field_assemble adds the time-derivative
    # term alpha[0] times phi's mass matrix to the constant part whenever alpha[0]
    # changes: on the first step, and when switching from BDF1 to BDF2.
    pf = phase_field_system(phi, xi, g, eta, phi_1, u_adv, normal, M, sigma, sigma_bar,
                            epsilon, angles, ds, mobility=mobility,
                            wall_relaxation=relax)

    # Allocate a dictionary of Functions for holding and computing pressure gradients
    gradp = {ui: GradFunction(p_, V, i=i, name='dpd' + ('x', 'y', 'z')[i],
                              bcs=homogenize(bcs[ui]), method=velocity_update_solver,
                              solver=projection_solver(velocity_update_solver,
                                                       krylov_solvers))
             for i, ui in enumerate(u_components)}

    # The coupling's projection (bulk.py): the split step's force takes phig_pi's g, and its
    # advection, assembled alone in Apf_adv, the projected test function
    projection = phig_pi = Apf_adv = None
    if projected:
        if phase_refine:
            raise ValueError("chns_solver coupling {!r} has no dual mesh: phase_refine=0".format(
                chns_cfg["coupling"]))
        projection = _bulk.BulkProjection(chns_cfg["coupling"], VV['phig'], pf['Apf'], phig_s,
                                          chns_cfg["bulk_ramp"], bcs['p'])
        if chns_solve != "coupled":
            info_blue("Split step: capillary coupling '{}'".format(chns_cfg["coupling"]))
            phig_pi = Function(VV['phig'])
            Apf_adv = assemble(pf['a_pf_adv'])

    phigradg = {ui: PhiGradRHS(q_['phig'], V, i, phig_g=phig_pi)
                for i, ui in enumerate(u_components)}

    # Decide whether the first step of this run is first order (BDF1).
    #   True  -> BDF1 on the first step of a new run.
    #   False -> BDF2 from the first step.
    #   None  -> BDF2 only if both the velocity and the phase field have a usable
    #            solution at t - 2*dt.
    # initialize() or the checkpoint provides that level in x_2. It counts as
    # usable if it differs from the level at t - dt and is not left at zero, or if
    # the field is zero at both levels. Problems that copy x_1 into x_2, or leave
    # x_2 at zero, therefore start with BDF1.
    if initial_step_1st_order is None:
        bdf1_first_step = not (has_previous_level(x_1, x_2, u_components)
                               and has_previous_level(x_1, x_2, ['phig']))
    else:
        bdf1_first_step = bool(initial_step_1st_order) and tstep == 0
    if bdf_order == 2:
        info_blue(f"BDF1 on first timestep: {bdf1_first_step}")
    # Timestep number that uses BDF1 (None if none does).
    bdf1_tstep = tstep + 1 if bdf1_first_step else None
    alpha = np.zeros(3)
    beta = np.zeros(2)

    # Create dictionary to be returned into global NS namespace
    d = dict(A=A, Md=Md, Ai=Ai, divu=divu, gradp=gradp, phigradg=phigradg,
             alpha=alpha, beta=beta, bdf1_tstep=bdf1_tstep,
             **rotational_fields(rotational, q, Q, V, mu_), **pf)

    TPT = TPsource(mu_, u_adv, V, name="N")

    # A body force that is a Constant has a right-hand side equal to a scaled
    # copy of assemble(v*dx), so it does not need to be assembled every timestep.
    Fv = assemble(v * dx)
    d.update(Fv=Fv)

    # Shortcuts when both phases have the same properties. With equal
    # viscosities grad(mu) = 0, so the TPT source term vanishes. With equal
    # densities the pressure Poisson coefficient is constant. With both, the
    # viscous matrix K_fixed never changes.
    matched_mu = mu[0] == mu[1]
    matched_rho = rho[0] == rho[1]
    if matched_mu:
        info_blue("Matched viscosities: skipping the TPT source term, which is zero.")
    if matched_rho and not constant_poisson_coefficient:
        info_blue("Matched densities: using a constant-coefficient pressure Poisson equation.")
        constant_poisson_coefficient = True
    matched_properties = matched_mu and matched_rho
    if matched_properties:
        info_blue("Matched properties: assembling the viscous matrix once.")
    d.update(matched_mu=matched_mu, matched_properties=matched_properties,
             constant_poisson_coefficient=constant_poisson_coefficient,
             K_fixed=assemble(a_visc) if matched_properties else None,
             **pressure_matrix(constant_poisson_coefficient, rho, rho_inv_, p, q, Q, bcs))

    d.update(u_adv=u_adv, a_conv=a_conv, a_conv_visc=a_conv + a_visc, TPT=TPT, rho_=rho_, mu_=mu_, rho_inv_=rho_inv_, phi_V=phi_V, sigma_bar=sigma_bar)

    coupled = None
    if velocity_pressure_solve == "coupled":
        name = "coupled_krylov_solver"
        coupled = _coupled.CoupledVelocityPressure(
            u_components, x_, b, A, Ai, gradp, divu, d['Ap'], d['p_null'], bcs, Q, mu_,
            homogenize, _coupled.solver_options(coupled_krylov_solver, len(u_components),
                                                singular=not bcs['p']),
            krylov_solver_parameters(name, coupled_krylov_solver, krylov_solvers))
    chns = chns_switch = None
    pf_sols = [pf_sol]      # the split step's phase-field solver, then the coupled step's
    if chns_solve in ("coupled", "auto"):
        if chns_solve == "auto" and chns_cfg["method"] == "iterative":
            # the coupled step's Schur block sets its solver's tolerances to the inner
            # ones: the split step's phase-field solve keeps its own
            pf_sols.append(phase_field_solver(
                VV['phig'], phase_field_krylov_solver, krylov_solvers,
                bcs['phig'], name="chns_phase_field_krylov_solver"))
        chns = _monolithic.CoupledCHNS(
            coupled, d['Apf'], V, VV['phig'], phig_s, normal, ds, bcs, chns_solver,
            pf_sol=pf_sols[-1],
            parameters=krylov_solver_parameters("chns_solver", chns_solver, krylov_solvers),
            Q=Q, projection=projection)
    if chns_solve == "auto":
        def on_switch(mode):
            NS_parameters["chns_mode"] = mode
            for sol in pf_sols:
                forget_phase_field_preconditioner(sol.ksp())
        chns_switch = _switch.Switch(dt_split_max, dt,
                                     NS_parameters.get("chns_mode"), on_switch=on_switch)
        NS_parameters["chns_mode"] = chns_switch.mode
        info_blue("chns_solve='auto': starting with the {} step".format(chns_switch.mode))
    d.update(coupled=coupled, chns=chns, chns_switch=chns_switch, phig_s=phig_s,
             projection=projection, phig_pi=phig_pi, Apf_adv=Apf_adv)
    return d


def coupled_solve(coupled, chns, b_tmp, b, x_, x_1, x_2, beta, u_components, rho_inv_, alpha,
                  dp_, tstep, velocity_preconditioner_steps, pressure_preconditioner_steps,
                  phase_field_preconditioner_steps, constant_poisson_coefficient,
                  initial_guess, M, sigma_bar, epsilon, chns_switch=None, **NS_namespace):
    """Solve the step's velocity and pressure as one system (coupled.py), after
    assemble_first_inner_iter; the preconditioners are rebuilt as for the passes.
    With chns_solve="coupled" the phase field and chemical potential are in the
    system too (monolithic.py), and with "auto" on the steps that are coupled. Returns
    the number of iterations."""
    reuse = dict(
        reuse_velocity=not rebuild_step(tstep, velocity_preconditioner_steps),
        reuse_pressure=((constant_poisson_coefficient and tstep > 1)
                        or not rebuild_step(tstep, pressure_preconditioner_steps)))
    if initial_guess == "extrapolated":
        # the BDF extrapolation of the velocity and pressure as the first guess (the
        # coupled CH-NS step's phi and g are phi* and g* already: phase_field_solve)
        for k in u_components + ['p']:
            extrapolate(x_[k], beta, x_1[k], x_2[k])
    if coupled_step(chns, chns_switch):
        return chns.solve(b_tmp, b['phig'], x_, b, rho_inv_, alpha, dp_, tstep,
                          mobility=(M, sigma_bar, epsilon),
                          reuse_phase_field=not rebuild_step(
                              tstep, phase_field_preconditioner_steps),
                          **reuse)
    return coupled.solve(b_tmp, rho_inv_, alpha, dp_, tstep, **reuse)

get_solvers = krylov_get_solvers

def assemble_first_inner_iter(A, Ai, a_conv, a_conv_visc, dt, Md, scalar_components, bdf_order,
                              K_fixed, u_adv, u_components, alpha, beta, AB_projection_pressure,
                              b_tmp, bg0, b0, x_, x_1, x_2, bcs, TPT, rho, mu,
                              rho_, mu_, rho_inv_, phi_V, q_, acc, gradp_avg, bgp0,
                              Fv, matched_mu, matched_properties, phigradg,
                              Ap, a_p, p_null, constant_poisson_coefficient, chns,
                              chns_switch=None, projection=None, phig_pi=None, **NS_namespace):
    """Called on the first inner iteration of each timestep.

    Assembles everything that stays fixed during the inner iterations: the
    coefficient fields, the tentative-velocity matrix and the parts of its
    right-hand side that do not depend on the pressure, and the pressure matrix.
    """

    t0 = Timer("Assemble first inner iter")

    # With matched properties the coefficient fields are uniform and were set in setup.
    if not matched_properties:
        set_mixed_fields(phi_V, rho_, rho_inv_, mu_, q_, rho, mu)

    acc_is_uniform = isinstance(acc, Constant)
    gradp_is_uniform = isinstance(gradp_avg, Constant)
    if acc_is_uniform:
        acc_vals = acc.values()
    if gradp_is_uniform:
        gradp_vals = gradp_avg.values()
        b_gp = mult(Md, rho_inv_.vector(), "b_gp")  # equals assemble(v*rho_inv_*dx)

    if projection is not None and not coupled_step(chns, chns_switch):
        projection.apply(q_['phig'].vector(), phig_pi.vector())     # the capillary force's g

    for i, ui in enumerate(u_components):
        # zero out rhs
        b_tmp[ui].zero()
        # start with (gravitational) acceleration
        if acc_is_uniform:
            b_tmp[ui].axpy(acc_vals[i], Fv)
        else:
            assemble(bg0[ui] * dx, tensor=b_tmp[ui])
        # add average pressure gradient
        if gradp_is_uniform:
            axpy(b_tmp[ui], -gradp_vals[i], b_gp)
        else:
            b0[ui].zero()
            assemble(bgp0[ui] * rho_inv_ * dx, tensor=b0[ui])
            b_tmp[ui].axpy(-1., b0[ui])
        axpy(b_tmp[ui], -alpha[1], mult(Md, x_1[ui]))
        axpy(b_tmp[ui], -alpha[2], mult(Md, x_2[ui]))

        if not matched_mu:
            TPT.assemble_rhs(i)
            axpy(b_tmp[ui], 1., pointwise(TPT.vector(), rho_inv_.vector()))

        # Capillary force. The phase field is solved before the inner
        # iterations, so this term is fixed within the timestep; in the coupled
        # CH-NS step it is in the system's matrix instead.
        if not coupled_step(chns, chns_switch):
            phigradg[ui].assemble_rhs()
            axpy(b_tmp[ui], -1., pointwise(phigradg[ui].rhs, rho_inv_.vector()))

    # assemble semi-implicit convection, diffusion etc. for lhs
    if matched_properties:
        assemble(a_conv, tensor=A)
        A.axpy(1.0, K_fixed, True)
    else:
        assemble(a_conv_visc, tensor=A)
    A.axpy(alpha[0], Md, True)

    if Ai:
        for ui in u_components:
            Ai[ui].zero()
            Ai[ui].axpy(1.0, A, True)
            [bc.apply(Ai[ui]) for bc in bcs[ui]]
    else:
        [bc.apply(A) for bc in bcs['u0']]  # the same rows for every component

    # The pressure matrix depends on the density, which is fixed within the timestep.
    assemble_pressure_matrix(Ap, a_p, p_null, bcs, constant_poisson_coefficient)

    x_['p'].zero()
    if AB_projection_pressure: # and t < (T - tstep * DOLFIN_EPS) and not stop:
        #x_['p'].axpy(0.5, dp_.vector())
        x_['p'].axpy(beta[0], x_1['p'])
        x_['p'].axpy(beta[1], x_2['p'])
    else:
        x_['p'].axpy(1., x_1['p'])

def velocity_tentative_assemble(ui, b, b_tmp, p_, gradp, rho_inv_, **NS_namespace):
    """Add the pressure gradient to the rhs of the tentative velocity system."""
    b[ui].zero()
    b[ui].axpy(1., b_tmp[ui])
    gradp[ui].assemble_rhs(p_)
    axpy(b[ui], -1., pointwise(gradp[ui].rhs, rho_inv_.vector()))


def scalar_assemble(a_scalar, a_conv, Ta, dt, M, scalar_components, Schmidt_T, KT,
                    nu, nut_, nunn_, Schmidt, b, K, x_1, b0, les_model, nn_model, **NS_namespace):
    """Assemble scalar equation."""
    pass


def scalar_solve(ci, scalar_components, Ta, b, x_, bcs, c_sol,
                 nu, Schmidt, K, **NS_namespace):
    """Solve the scalar equations: none, scalars are not supported."""
    pass


def extrapolate(y, beta, x_1, x_2):
    """y = beta0 x_1 + beta1 x_2, the BDF extrapolation to the new time level (vectors)."""
    y.zero()
    y.axpy(float(beta[0]), x_1)
    y.axpy(float(beta[1]), x_2)
    as_backend_type(y).update_ghost_values()


def phase_field_solve(chns, x_, x_1, x_2, beta, bcs, Apf, Apf_alpha, b, phig_s, M,
                      initial_guess, chns_switch=None, **NS_namespace):
    """Solve the (phi, g) system. In the coupled CH-NS step it is solved with the
    velocity and pressure instead: here x_ takes phi* and g* (phase_field_assemble's),
    which set the density, the viscosity and the physical pressure's boundary values
    for the step, and the phase field's Dirichlet conditions are applied to its system."""
    if not coupled_step(chns, chns_switch):
        if initial_guess == "extrapolated":
            extrapolate(x_['phig'], beta, x_1['phig'], x_2['phig'])
        return split_phase_field_solve(x_=x_, bcs=bcs, Apf=Apf, Apf_alpha=Apf_alpha, b=b, M=M,
                                       **NS_namespace)
    x = x_['phig']
    x.zero()
    x.axpy(1.0, phig_s.vector())
    as_backend_type(x).update_ghost_values()
    [apply_bc(bc, Apf, b['phig']) for bc in bcs['phig']]


def phase_field_assemble(t, tstep, dt, Apf, Mpf, Lpft, a_pf_full, a_pf_coupled, Apf_alpha,
                         b, x_1, x_2, u_adv, u_components, alpha,
                         beta, bdf_order, bdf1_tstep, fpf, bpf, NS_parameters, phig_s,
                         chns=None, chns_switch=None, Mw=None, projection=None, a_pf_adv=None,
                         Apf_adv=None, **NS_namespace):
    """Assemble phase field equation: with the advection for a split step, without it for a
    coupled one, which has it in a block of its own (monolithic.py)."""
    coupled_now = coupled_step(chns, chns_switch)
    # BDF2 needs the solution at t - 2*dt. On the step where setup found none
    # (bdf1_tstep), take a BDF1 step instead, since BDF2 with a wrong t - 2*dt
    # level does not conserve mass.
    # The coefficients for a step dt after a step dt_1 (BDF2 with a variable
    # step). dt_1 is kept in NS_parameters, so that it is also saved with the
    # checkpoint: a restart with another dt continues with the right ratio.
    dt_1 = NS_parameters.get("dt_1") or dt
    NS_parameters["dt_1"] = dt
    if bdf_order == 2 and tstep != bdf1_tstep:
        w_n = dt / dt_1

        alpha[0] = (1. + 2.*w_n)/(1. + w_n) / dt  # 3.0 / (2. * dt)
        alpha[1] = -(1. + w_n) / dt               # - 4.0 / (2 * dt)
        alpha[2] = w_n**2 / (1. + w_n) / dt       # 1. / (2 * dt)

        beta[0] = 1.0 + w_n  # 2.0
        beta[1] = -w_n       # -1.0
    else: # bdf_order == 1:
        alpha[0] = 1. / dt
        alpha[1] = - 1. / dt
        alpha[2] = 0.

        beta[0] = 1.0
        beta[1] = 0.0


    # Update u_adv used as convecting velocity
    for i, ui in enumerate(u_components):
        extrapolate(u_adv[i].vector(), beta, x_1[ui], x_2[ui])

    # phi* and g*, extrapolated as the convecting velocity
    if phig_s is not None:
        extrapolate(phig_s.vector(), beta, x_1['phig'], x_2['phig'])

    t1 = Timer("Phase field assemble")
    assemble_phase_field_system(alpha[0], Apf, a_pf_coupled if coupled_now else a_pf_full,
                                Apf_alpha, Mpf, Lpft, b['phig'], bpf, fpf, t)
    if projection is not None and not coupled_now:
        projection.update()
        assemble(a_pf_adv, tensor=Apf_adv)
        projection.project_test(Apf, Apf_adv)

    # Add mass
    axpy(b['phig'], -alpha[1], mult(Mpf[0], x_1['phig']))
    axpy(b['phig'], -alpha[2], mult(Mpf[0], x_2['phig']))
    if Mw is not None:      # the walls' relaxation: its time derivative's earlier levels
        axpy(b['phig'], -alpha[1], mult(Mw, x_1['phig'], slot="mult_w"))
        axpy(b['phig'], -alpha[2], mult(Mw, x_2['phig'], slot="mult_w"))

    t1.stop()
