"""Solvers, baselines, Stage-2 SPD-PCG polishing, and IFT adjoint differentiation.

Implements apples-to-apples solvers on the exact same UnifiedScene testbed:
    - solve_geode:          GEODE Stage 1 (equivariant SPD V-Cycle + momentum + Planar-DAT)
                            + optional Stage 2 SPD-PCG polishing using Head-1 P_theta
    - solve_ift_adjoint:    Exact Implicit Function Theorem adjoint H(q*) w = dL/dq with
                            either Jacobi-PCG or GEODE Head-1 SPD-PCG acceleration
    - solve_block_jacobi:   Local Block-Jacobi / AVBD-style diagonal Newton + Planar-DAT
    - solve_lbfgs:          Classical L-BFGS (m=8) + Planar-DAT + Armijo line search
    - solve_newton_pcg:     Matrix-free Newton-PCG (exact HVP) + Planar-DAT + Armijo
    - VanillaNedoBaseline:  Faithful non-equivariant flat GNN (~113K params, k_his=3,
                            global RMS normalization, no multigrid, no structural SPD,
                            no r_trunc feedback) for head-to-head paper comparison!
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from geode.model import (
    GeodeLinearOperator,
    GeodeSaddlePointOperator,
    GeodeSolver,
    GeodeStepState,
)
from geode.physics import (
    SaddlePointProblem,
    UnifiedScene,
    UnifiedState,
    make_cloth_scene,
)
from geode.sheaf import (
    AmgHierarchy,
    SheafGraph,
    build_amg_hierarchy,
    refresh_amg_metrics,
    stalk_lane_mask,
)


def _build_solver_hierarchy(solver: GeodeSolver, graph: SheafGraph) -> AmgHierarchy:
    """Build an Adaptive-RG / Galerkin / Native 6-DOF Gauge AMG hierarchy matching `solver.cfg`."""
    return build_amg_hierarchy(
        graph,
        num_levels=solver.cfg.num_levels,
        use_6dof_coarse=solver.cfg.use_6dof_coarse,
        use_true_sheaf=solver.cfg.use_true_sheaf,
        use_native_6dof_gauge=solver.cfg.use_native_6dof_gauge,
        adaptive_levels=solver.cfg.adaptive_levels,
        max_levels=solver.cfg.max_levels,
        min_coarse_nodes=solver.cfg.min_coarse_nodes,
        use_aniso_tensor_sheaf=solver.cfg.use_aniso_tensor_sheaf,
        use_galerkin_coarse=solver.cfg.use_galerkin_coarse,
    )


@dataclass
class SolveReport:
    state: UnifiedState
    initial_energy: float
    final_energy: float
    initial_grad_norm: float
    final_grad_norm: float
    whitened_grad_norm: float
    iterations: int
    wall_ms: float
    penetrations: int
    energy_trace: list[float] = field(default_factory=list)
    grad_trace: list[float] = field(default_factory=list)
    last_op: Optional[GeodeLinearOperator] = None


def _pcg_solve(
    matvec: Callable[[Tensor], Tensor],
    rhs: Tensor,
    precond: Callable[[Tensor], Tensor],
    free_mask: Tensor,
    max_iters: int = 32,
    tol: float = 1e-6,
    lane_mask: Optional[Tensor] = None,
) -> tuple[Tensor, int, float]:
    """Matrix-free Preconditioned Conjugate Gradient on active free Graded Sheaf DOFs."""
    mask = lane_mask if lane_mask is not None else free_mask.unsqueeze(-1).to(rhs.dtype)
    b = rhs * mask
    b_norm = torch.linalg.norm(b).item()
    x = torch.zeros_like(b)
    if b_norm <= 1e-15:
        return x, 0, 0.0

    r = b.clone()
    z = precond(r) * mask
    p = z.clone()
    rz = (r * z).sum()
    target = tol * b_norm
    iters = 0
    r_norm = b_norm
    for it in range(max_iters):
        if r_norm <= target:
            break
        ap = matvec(p) * mask
        pap = (p * ap).sum()
        if pap <= 1e-24 or not torch.isfinite(pap):
            break
        alpha = rz / pap
        x = x + alpha * p
        r = r - alpha * ap
        iters = it + 1
        r_norm = torch.linalg.norm(r).item()
        if r_norm <= target:
            break
        z = precond(r) * mask
        rz_new = (r * z).sum()
        if rz <= 1e-30 or rz_new <= 0.0:
            break
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new
    return x, iters, r_norm


def solve_geode(
    solver: GeodeSolver,
    scene: UnifiedScene,
    state0: UnifiedState,
    iters: int = 10,
    use_dat: bool = True,
    lyapunov_guard: bool = True,
    polish_newton_pcg_steps: int = 0,
    polish_cg_iters: int = 12,
    refresh_metrics_every: int = 1,
    use_momentum: bool = True,
) -> SolveReport:
    """Run GEODE v3 Stage 1 (+ optional Stage 2 SPD-PCG polishing) with zero CPU AMG rebuilds."""
    t0 = time.perf_counter()
    st = state0.clone()
    E0, g0 = scene.energy_and_grad(st)
    init_E = float(E0.item())
    init_g = float(torch.linalg.norm(g0).item())
    e_trace = [init_E]
    g_trace = [init_g]

    step_state = GeodeStepState()
    cur_E, cur_g = E0, g0
    graph: SheafGraph = scene.build_sheaf_graph(st)
    hier: AmgHierarchy = _build_solver_hierarchy(solver, graph)
    lane = scene.lane_mask(st.x.dtype)
    last_op: Optional[GeodeLinearOperator] = None

    for k in range(iters):
        if k > 0 and refresh_metrics_every > 0 and k % refresh_metrics_every == 0:
            graph = scene.build_sheaf_graph(st)
            hier = refresh_amg_metrics(hier, graph)

        with torch.no_grad():
            dq_prop, op, next_state = solver.propose_step(
                graph, hier, cur_g, state=step_state, iteration=k, use_momentum=use_momentum
            )
            last_op = op
            if use_dat:
                dq_dat, _ = scene.planar_dat_filter(st, dq_prop)
            else:
                dq_dat = dq_prop

        alpha = 1.0
        accepted = False
        st_next = st
        E_next = cur_E
        g_next = cur_g
        for _ in range(8 if lyapunov_guard else 1):
            st_trial = scene.retract(st, alpha * dq_dat)
            E_trial, g_trial = scene.energy_and_grad(st_trial)
            if torch.isfinite(E_trial) and (not lyapunov_guard or E_trial <= cur_E + 1e-9):
                st_next = st_trial
                E_next = E_trial
                g_next = g_trial
                accepted = True
                break
            alpha *= 0.5

        dq_applied = (alpha * dq_dat) if accepted else torch.zeros_like(dq_dat)
        with torch.no_grad():
            step_state = solver.record_applied_step(
                graph, next_state, dq_prop, dq_applied, hierarchy=hier
            )

        st = st_next
        cur_E, cur_g = E_next, g_next
        e_trace.append(float(cur_E.item()))
        g_trace.append(float(torch.linalg.norm(cur_g).item()))
        if g_trace[-1] <= 1e-6:
            break

    # Optional Stage 2: Exact Newton-PCG Polishing using GEODE Head-1 SPD Preconditioner!
    if polish_newton_pcg_steps > 0 and float(torch.linalg.norm(cur_g).item()) > 1e-6:
        for _ in range(polish_newton_pcg_steps):
            graph = scene.build_sheaf_graph(st)
            hier = refresh_amg_metrics(hier, graph)
            with torch.no_grad():
                op, _, _ = solver.build_operator(graph, hier, cur_g, state=step_state, iteration=iters)
                last_op = op

            # Matrix-free Gauss-Newton / damped Hessian matvec (reuses ONE autograd graph)
            hvp_st = scene.build_cached_hvp(st)

            def matvec(v: Tensor) -> Tensor:
                return hvp_st(v) + 1e-3 * v

            def precond(r: Tensor) -> Tensor:
                with torch.no_grad():
                    return op.apply_physical(r)

            dq_cg, _, _ = _pcg_solve(
                matvec,
                -cur_g,
                precond,
                scene.free_mask,
                max_iters=polish_cg_iters,
                tol=1e-4,
                lane_mask=lane,
            )
            if float((cur_g * dq_cg).sum().item()) >= 0.0 or not torch.isfinite(dq_cg).all():
                dq_cg = -precond(cur_g)
            if use_dat:
                with torch.no_grad():
                    dq_cg, _ = scene.planar_dat_filter(st, dq_cg)

            alpha = 1.0
            accepted = False
            for _ in range(14):
                st_trial = scene.retract(st, alpha * dq_cg)
                E_trial, g_trial = scene.energy_and_grad(st_trial)
                if torch.isfinite(E_trial) and E_trial <= cur_E + 1e-9:
                    st, cur_E, cur_g = st_trial, E_trial, g_trial
                    accepted = True
                    break
                alpha *= 0.5
            # Clean SPD descent fallback if Newton step hit a sharp friction V-bottom
            if not accepted:
                dq_fb = -precond(cur_g)
                if use_dat:
                    with torch.no_grad():
                        dq_fb, _ = scene.planar_dat_filter(st, dq_fb)
                alpha_fb = 1.0
                for _ in range(10):
                    st_trial = scene.retract(st, alpha_fb * dq_fb)
                    E_trial, g_trial = scene.energy_and_grad(st_trial)
                    if torch.isfinite(E_trial) and E_trial <= cur_E + 1e-9:
                        st, cur_E, cur_g = st_trial, E_trial, g_trial
                        break
                    alpha_fb *= 0.5
            e_trace.append(float(cur_E.item()))
            g_trace.append(float(torch.linalg.norm(cur_g).item()))

    wall_ms = (time.perf_counter() - t0) * 1e3
    graph_fin = scene.build_sheaf_graph(st)
    _, D_inv_sqrt, _, R6_inv_sqrt = graph_fin.whiten_blocks()
    w_gnorm = float(torch.linalg.norm(graph_fin.whiten_grad(cur_g, D_inv_sqrt, R6_inv_sqrt)).item())

    return SolveReport(
        state=st,
        initial_energy=init_E,
        final_energy=float(cur_E.item()),
        initial_grad_norm=init_g,
        final_grad_norm=float(torch.linalg.norm(cur_g).item()),
        whitened_grad_norm=w_gnorm,
        iterations=len(e_trace) - 1,
        wall_ms=wall_ms,
        penetrations=scene.count_penetrations(st),
        energy_trace=e_trace,
        grad_trace=g_trace,
        last_op=last_op,
    )


def solve_geode_plbfgs(
    solver: GeodeSolver,
    scene: UnifiedScene,
    state0: UnifiedState,
    iters: int = 20,
    history: int = 7,
    refresh_every: int = 12,
    use_dat: bool = True,
) -> SolveReport:
    """Hybrid Operator Fusion: Preconditioned L-BFGS with H_0 = gamma * P_theta (matches Kerf!).

    Builds the GEODE SPD operator ONCE every `refresh_every` iterations, then runs classical
    Nocedal L-BFGS two-loop recursion preconditioned by frozen P_theta with Planar-DAT and
    Armijo/Lyapunov backtracking — cutting MLP evaluations by ~10-20x!
    """
    t0 = time.perf_counter()
    st = state0.clone()
    E0, g0 = scene.energy_and_grad(st)
    init_E = float(E0.item())
    init_g = float(torch.linalg.norm(g0).item())
    e_trace, g_trace = [init_E], [init_g]
    cur_E, cur_g = E0, g0

    lane = stalk_lane_mask(scene.fiber_kind, scene.free_mask, st.x.dtype)
    graph = scene.build_sheaf_graph(st)
    hier = _build_solver_hierarchy(solver, graph)
    with torch.no_grad():
        op, _, _ = solver.build_operator(graph, hier, cur_g, iteration=0)

    s_hist: list[Tensor] = []
    y_hist: list[Tensor] = []
    rho_hist: list[float] = []
    is_quadratic = scene.is_pure_scalar_quadratic()
    last_refresh_k = 0
    prev_proj = 0
    prev_bt = 0
    prev_rel_drop = 0.0

    for k in range(iters):
        periodic_refresh = k > 0 and refresh_every > 0 and (k - last_refresh_k) >= refresh_every
        adaptive_refresh = (
            (not is_quadratic)
            and k > 0
            and (
                (prev_proj > 0 and prev_rel_drop > 0.15)
                or prev_bt >= 2
                or (prev_rel_drop > 0.35 and k <= 3)
            )
        )
        if periodic_refresh or adaptive_refresh:
            graph = scene.build_sheaf_graph(st)
            hier = refresh_amg_metrics(hier, graph)
            with torch.no_grad():
                op, _, _ = solver.build_operator(graph, hier, cur_g, iteration=k)
            last_refresh_k = k
            if adaptive_refresh:
                # Curvature pairs collected across sharp contact/SPH reconfigurations
                # distort H_0 = gamma * P_theta scaling; restart quasi-Newton memory cleanly.
                s_hist.clear()
                y_hist.clear()
                rho_hist.clear()

        used_lbfgs = len(s_hist) > 0
        q = cur_g.clone()
        alphas: list[float] = []
        for s_k, y_k, rho_k in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a = rho_k * float((s_k * q).sum().item())
            alphas.append(a)
            q = q - a * y_k
        alphas.reverse()

        with torch.no_grad():
            pq = op.apply_physical(q)
            if s_hist:
                py = op.apply_physical(y_hist[-1])
                sy = float((s_hist[-1] * y_hist[-1]).sum().item())
                ypy = float((y_hist[-1] * py).sum().item())
                gamma = max(min(sy / max(ypy, 1e-24), 1e3), 1e-4)
                r = gamma * pq
            else:
                r = pq

        for s_k, y_k, rho_k, a in zip(s_hist, y_hist, rho_hist, alphas):
            b = rho_k * float((y_k * r).sum().item())
            r = r + s_k * (a - b)

        direction = -r * lane
        gd = float((cur_g * direction).sum().item())
        if gd >= 0.0 or not torch.isfinite(direction).all():
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            used_lbfgs = False
            with torch.no_grad():
                direction = -op.apply_physical(cur_g) * lane

        n_proj = 0
        r_trunc_normal: Optional[Tensor] = None
        trunc_active_mask: Optional[Tensor] = None
        if use_dat:
            with torch.no_grad():
                raw_dir = direction
                direction, n_proj = scene.planar_dat_filter(st, direction)
                if n_proj > 0:
                    r_trunc = raw_dir - direction
                    rt_norm = torch.linalg.norm(r_trunc, dim=-1, keepdim=True)
                    trunc_active_mask = rt_norm > 1e-10
                    if bool(trunc_active_mask.any().item()):
                        r_trunc_normal = torch.where(
                            trunc_active_mask,
                            r_trunc / rt_norm.clamp_min(1e-12),
                            torch.zeros_like(r_trunc),
                        )

        prev_E_val = float(cur_E.item())
        alpha = 1.0
        accepted = False
        bt_used = 12
        prev_g = cur_g
        best_st: Optional[UnifiedState] = None
        best_E: Optional[Tensor] = None
        best_g: Optional[Tensor] = None
        best_step: Optional[Tensor] = None
        best_r_trunc_normal = r_trunc_normal
        best_trunc_active_mask = trunc_active_mask

        for bt_idx in range(12):
            st_trial = scene.retract(st, alpha * direction)
            E_trial, g_trial = scene.energy_and_grad(st_trial)
            if torch.isfinite(E_trial) and E_trial <= cur_E + 1e-9:
                best_st, best_E, best_g = st_trial, E_trial, g_trial
                best_step = alpha * direction
                accepted = True
                bt_used = bt_idx
                break
            alpha *= 0.5

        # If a quasi-Newton step stalled or needed heavy backtracking (bt >= 2), compare against
        # a clean SPD steepest-descent step -P_theta g and switch if it lowers energy further.
        switched_to_sd = False
        if used_lbfgs and ((not accepted) or bt_used >= 2):
            with torch.no_grad():
                dir_sd = -op.apply_physical(cur_g) * lane
                n_proj_sd = 0
                sd_trunc_normal: Optional[Tensor] = None
                sd_trunc_mask: Optional[Tensor] = None
                if use_dat:
                    raw_sd = dir_sd
                    dir_sd, n_proj_sd = scene.planar_dat_filter(st, dir_sd)
                    if n_proj_sd > 0:
                        r_tr_sd = raw_sd - dir_sd
                        rt_sd_norm = torch.linalg.norm(r_tr_sd, dim=-1, keepdim=True)
                        sd_trunc_mask = rt_sd_norm > 1e-10
                        if bool(sd_trunc_mask.any().item()):
                            sd_trunc_normal = torch.where(
                                sd_trunc_mask,
                                r_tr_sd / rt_sd_norm.clamp_min(1e-12),
                                torch.zeros_like(r_tr_sd),
                            )
            alpha_sd = 1.0
            cmp_E = best_E if (accepted and best_E is not None) else (cur_E + 1e-9)
            for bt_sd in range(6):
                st_sd = scene.retract(st, alpha_sd * dir_sd)
                E_sd, g_sd = scene.energy_and_grad(st_sd)
                if torch.isfinite(E_sd) and E_sd < cmp_E:
                    best_st, best_E, best_g = st_sd, E_sd, g_sd
                    best_step = alpha_sd * dir_sd
                    best_r_trunc_normal = sd_trunc_normal
                    best_trunc_active_mask = sd_trunc_mask
                    n_proj = n_proj_sd
                    accepted = True
                    switched_to_sd = True
                    bt_used = bt_sd
                    break
                alpha_sd *= 0.5

        if accepted and best_st is not None and best_E is not None and best_g is not None and best_step is not None:
            if switched_to_sd:
                s_hist.clear()
                y_hist.clear()
                rho_hist.clear()
            s_k = best_step
            y_k = best_g - prev_g
            # Track 14: Active-Manifold Tangent Projection preserves tangential L-BFGS curvature
            # across sliding Planar-DAT contacts instead of resetting history on every contact step!
            if best_r_trunc_normal is not None and best_trunc_active_mask is not None:
                s_n = (s_k * best_r_trunc_normal).sum(dim=-1, keepdim=True) * best_r_trunc_normal
                y_n = (y_k * best_r_trunc_normal).sum(dim=-1, keepdim=True) * best_r_trunc_normal
                s_k = torch.where(best_trunc_active_mask, s_k - s_n, s_k)
                y_k = torch.where(best_trunc_active_mask, y_k - y_n, y_k)
            sy = float((s_k * y_k).sum().item())
            sn_yn = float((torch.linalg.norm(s_k) * torch.linalg.norm(y_k)).item())
            if sy > max(1e-12, 1e-6 * sn_yn):
                if len(s_hist) == history:
                    s_hist.pop(0)
                    y_hist.pop(0)
                    rho_hist.pop(0)
                s_hist.append(s_k.detach())
                y_hist.append(y_k.detach())
                rho_hist.append(1.0 / sy)
            st, cur_E, cur_g = best_st, best_E, best_g
        else:
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()

        cur_E_val = float(cur_E.item())
        prev_proj = n_proj
        prev_bt = bt_used
        prev_rel_drop = max(0.0, (prev_E_val - cur_E_val) / max(abs(prev_E_val), 1.0))
        e_trace.append(cur_E_val)
        g_trace.append(float(torch.linalg.norm(cur_g).item()))
        if g_trace[-1] <= 1e-6:
            break

    wall_ms = (time.perf_counter() - t0) * 1e3
    graph_fin = scene.build_sheaf_graph(st)
    _, D_inv_sqrt, _, R6_inv_sqrt = graph_fin.whiten_blocks()
    w_gnorm = float(torch.linalg.norm(graph_fin.whiten_grad(cur_g, D_inv_sqrt, R6_inv_sqrt)).item())
    return SolveReport(
        state=st,
        initial_energy=init_E,
        final_energy=float(cur_E.item()),
        initial_grad_norm=init_g,
        final_grad_norm=float(torch.linalg.norm(cur_g).item()),
        whitened_grad_norm=w_gnorm,
        iterations=len(e_trace) - 1,
        wall_ms=wall_ms,
        penetrations=scene.count_penetrations(st),
        energy_trace=e_trace,
        grad_trace=g_trace,
        last_op=op,
    )


def benchmark_linear_pcg(
    solver: GeodeSolver,
    scene: UnifiedScene,
    state: UnifiedState,
    max_iters: int = 250,
    tol: float = 1e-8,
    tikhonov: float = 1e-6,
    precomputed_baselines: Optional[dict[str, float | int]] = None,
    cached_hvp: Optional[Callable[[Tensor], Tensor]] = None,
) -> dict[str, float | int]:
    """Compare Unpreconditioned CG vs Block-Jacobi PCG vs GEODE 3.0 SPD-PCG to `tol` residual."""
    _, g0 = scene.energy_and_grad(state)
    graph = scene.build_sheaf_graph(state)
    _, D_inv_sqrt, _, R6_inv_sqrt = graph.whiten_blocks()
    lane = scene.lane_mask(state.x.dtype)
    rhs = -g0.detach() * lane
    if graph.nullspace_zero_mean is not None and graph.nullspace_zero_mean.any():
        zm = graph.nullspace_zero_mean & graph.free_mask
        if zm.any():
            rhs = rhs.clone()
            rhs[zm, 0] = rhs[zm, 0] - rhs[zm, 0].mean()

    b_norm = float(torch.linalg.norm(rhs).item())
    b_denom = max(b_norm, 1e-30)
    hvp_fn = cached_hvp if cached_hvp is not None else scene.build_cached_hvp(state)

    def matvec(v: Tensor) -> Tensor:
        return hvp_fn(v) + tikhonov * v * lane

    if precomputed_baselines is not None:
        it_cg = int(precomputed_baselines["cg_iters"])
        ms_cg = float(precomputed_baselines["cg_ms"])
        res_cg = float(precomputed_baselines["cg_res"])
        it_jac = int(precomputed_baselines["jacobi_iters"])
        ms_jac = float(precomputed_baselines["jacobi_ms"])
        res_jac = float(precomputed_baselines["jacobi_res"])
    else:
        # 1. Unpreconditioned CG
        t0 = time.perf_counter()
        _, it_cg, res_cg = _pcg_solve(
            matvec, rhs, lambda r: r, scene.free_mask, max_iters=max_iters, tol=tol, lane_mask=lane
        )
        ms_cg = (time.perf_counter() - t0) * 1e3

        # 2. Block-Jacobi PCG
        def precond_jac(r: Tensor) -> Tensor:
            with torch.no_grad():
                rt = graph.whiten_grad(r, D_inv_sqrt, R6_inv_sqrt)
                return graph.unwhiten_disp(rt, D_inv_sqrt, R6_inv_sqrt)

        t1 = time.perf_counter()
        _, it_jac, res_jac = _pcg_solve(
            matvec, rhs, precond_jac, scene.free_mask, max_iters=max_iters, tol=tol, lane_mask=lane
        )
        ms_jac = (time.perf_counter() - t1) * 1e3

    # 3. GEODE 3.0 SPD-PCG (build P_theta ONCE, apply per CG iter)
    t_build0 = time.perf_counter()
    hier = _build_solver_hierarchy(solver, graph)
    with torch.no_grad():
        op, _, _ = solver.build_operator(graph, hier, g0.detach(), iteration=0)
    ms_build = (time.perf_counter() - t_build0) * 1e3

    def precond_geo(r: Tensor) -> Tensor:
        with torch.no_grad():
            return op.apply_physical(r)

    t2 = time.perf_counter()
    _, it_geo, res_geo = _pcg_solve(
        matvec, rhs, precond_geo, scene.free_mask, max_iters=max_iters, tol=tol, lane_mask=lane
    )
    ms_geo = (time.perf_counter() - t2) * 1e3

    return {
        "rhs_norm": float(f"{b_norm:.3e}"),
        "cg_iters": it_cg,
        "cg_ms": round(ms_cg, 2),
        "cg_res": float(f"{res_cg:.3e}"),
        "cg_rel_res": float(f"{res_cg / b_denom:.3e}"),
        "jacobi_iters": it_jac,
        "jacobi_ms": round(ms_jac, 2),
        "jacobi_res": float(f"{res_jac:.3e}"),
        "jacobi_rel_res": float(f"{res_jac / b_denom:.3e}"),
        "geode_iters": it_geo,
        "geode_levels": hier.num_levels,
        "geode_build_ms": round(ms_build, 2),
        "geode_solve_ms": round(ms_geo, 2),
        "geode_res": float(f"{res_geo:.3e}"),
        "geode_rel_res": float(f"{res_geo / b_denom:.3e}"),
        "speedup_vs_jacobi": round(it_jac / max(it_geo, 1), 2),
        "speedup_vs_cg": round(it_cg / max(it_geo, 1), 2),
    }


def _minres_solve(
    matvec: Callable[[Tensor, Tensor], tuple[Tensor, Tensor]],
    rhs_u: Tensor,
    rhs_p: Tensor,
    precond: Callable[[Tensor, Tensor], tuple[Tensor, Tensor]],
    max_iters: int = 200,
    tol: float = 1e-6,
) -> tuple[Tensor, Tensor, int, float]:
    """Paige–Saunders Preconditioned MINRES for symmetric indefinite 2-block saddle-point systems.

    Requires `matvec` to be symmetric (`<x, K y> == <y, K x>`) and `precond` to be exact SPD
    (`M^{-1} = M^{-T} > 0`, guaranteed by GEODE 3.0's `GeodeSaddlePointOperator`).
    """
    x_u = torch.zeros_like(rhs_u)
    x_p = torch.zeros_like(rhs_p)

    b_norm = math.sqrt(float((rhs_u * rhs_u).sum().item() + (rhs_p * rhs_p).sum().item()))
    if b_norm <= 1e-15:
        return x_u, x_p, 0, 0.0

    v_prev_u = torch.zeros_like(rhs_u)
    v_prev_p = torch.zeros_like(rhs_p)
    v_raw_u = rhs_u.clone()
    v_raw_p = rhs_p.clone()
    z_raw_u, z_raw_p = precond(v_raw_u, v_raw_p)
    vz0 = float((v_raw_u * z_raw_u).sum().item() + (v_raw_p * z_raw_p).sum().item())
    if vz0 <= 1e-30 or not math.isfinite(vz0):
        return x_u, x_p, 0, b_norm
    beta1 = math.sqrt(vz0)

    v_u = v_raw_u / beta1
    v_p = v_raw_p / beta1
    z_u = z_raw_u / beta1
    z_p = z_raw_p / beta1

    w_old_u = torch.zeros_like(rhs_u)
    w_old_p = torch.zeros_like(rhs_p)
    w_u = torch.zeros_like(rhs_u)
    w_p = torch.zeros_like(rhs_p)

    c_old, s_old = 1.0, 0.0
    c, s = 1.0, 0.0
    eta = beta1
    beta_prev = 0.0
    iters = 0

    for it in range(1, max_iters + 1):
        q_u, q_p = matvec(z_u, z_p)
        alpha = float((z_u * q_u).sum().item() + (z_p * q_p).sum().item())

        v_next_raw_u = q_u - alpha * v_u - beta_prev * v_prev_u
        v_next_raw_p = q_p - alpha * v_p - beta_prev * v_prev_p
        z_next_raw_u, z_next_raw_p = precond(v_next_raw_u, v_next_raw_p)
        vz_next = float(
            (v_next_raw_u * z_next_raw_u).sum().item() + (v_next_raw_p * z_next_raw_p).sum().item()
        )
        beta_next = math.sqrt(max(vz_next, 0.0)) if math.isfinite(vz_next) else 0.0

        # Apply previous two Givens rotations to Lanczos column [0, beta_prev, alpha, beta_next]^T
        delta1 = s_old * beta_prev
        eps1 = c_old * beta_prev
        delta2 = c * eps1 + s * alpha
        gamma_bar = -s * eps1 + c * alpha

        rho = math.hypot(gamma_bar, beta_next)
        if rho <= 1e-24 or not math.isfinite(rho):
            break
        c_new = gamma_bar / rho
        s_new = beta_next / rho

        w_new_u = (z_u - delta2 * w_u - delta1 * w_old_u) / rho
        w_new_p = (z_p - delta2 * w_p - delta1 * w_old_p) / rho

        step_scale = c_new * eta
        x_u = x_u + step_scale * w_new_u
        x_p = x_p + step_scale * w_new_p
        eta = -s_new * eta
        iters = it

        # Check preconditioned residual bound; verify true Euclidean residual before declaring convergence
        if abs(eta) <= tol * beta1 or beta_next <= 1e-15:
            ku, kp = matvec(x_u, x_p)
            ru = rhs_u - ku
            rp = rhs_p - kp
            true_res = math.sqrt(float((ru * ru).sum().item() + (rp * rp).sum().item()))
            if true_res <= tol * b_norm or beta_next <= 1e-15:
                return x_u, x_p, iters, true_res

        w_old_u, w_old_p = w_u, w_p
        w_u, w_p = w_new_u, w_new_p
        c_old, s_old = c, s
        c, s = c_new, s_new
        v_prev_u, v_prev_p = v_u, v_p
        v_u = v_next_raw_u / beta_next
        v_p = v_next_raw_p / beta_next
        z_u = z_next_raw_u / beta_next
        z_p = z_next_raw_p / beta_next
        beta_prev = beta_next

    ku, kp = matvec(x_u, x_p)
    ru = rhs_u - ku
    rp = rhs_p - kp
    true_res = math.sqrt(float((ru * ru).sum().item() + (rp * rp).sum().item()))
    return x_u, x_p, iters, true_res


def benchmark_saddle_minres(
    solver: GeodeSolver,
    problem: SaddlePointProblem,
    max_iters: int = 200,
    tol: float = 1e-6,
    precomputed_baselines: Optional[dict[str, float | int]] = None,
    cached_matvec: Optional[Callable[[Tensor, Tensor], tuple[Tensor, Tensor]]] = None,
) -> dict[str, float | int]:
    """Track 9 Benchmark: Compare Unpreconditioned vs Block-Jacobi vs GEODE 3.0 Schur MINRES."""
    lane_u = problem.lane_u()
    lane_p = problem.lane_p()
    rhs_u = problem.f_rhs * lane_u
    rhs_p = problem.g_rhs * lane_p
    b_norm = math.sqrt(float((rhs_u * rhs_u).sum().item() + (rhs_p * rhs_p).sum().item()))
    b_denom = max(b_norm, 1e-30)
    matvec_fn = cached_matvec if cached_matvec is not None else problem.make_cached_matvec()

    if precomputed_baselines is not None:
        it_unp = int(precomputed_baselines["minres_iters"])
        ms_unp = float(precomputed_baselines["minres_ms"])
        res_unp = float(precomputed_baselines["minres_res"])
        it_jac = int(precomputed_baselines["jacobi_iters"])
        ms_jac = float(precomputed_baselines["jacobi_ms"])
        res_jac = float(precomputed_baselines["jacobi_res"])
    else:
        # 1. Unpreconditioned MINRES
        t0 = time.perf_counter()
        _, _, it_unp, res_unp = _minres_solve(
            matvec_fn,
            rhs_u,
            rhs_p,
            lambda ru, rp: (ru * lane_u, rp * lane_p),
            max_iters=max_iters,
            tol=tol,
        )
        ms_unp = (time.perf_counter() - t0) * 1e3

        # 2. Block-Jacobi MINRES: diag(D_A^{-1}, D_S^{-1})
        _, D_u_inv, _, R6_u_inv = problem.primal_graph.whiten_blocks()
        _, D_p_inv, _, R6_p_inv = problem.dual_graph.whiten_blocks()

        def precond_jac(ru: Tensor, rp: Tensor) -> tuple[Tensor, Tensor]:
            with torch.no_grad():
                zu_t = problem.primal_graph.whiten_grad(ru, D_u_inv, R6_u_inv)
                zu = problem.primal_graph.unwhiten_disp(zu_t, D_u_inv, R6_u_inv)
                zp_t = problem.dual_graph.whiten_grad(rp, D_p_inv, R6_p_inv)
                zp = problem.dual_graph.unwhiten_disp(zp_t, D_p_inv, R6_p_inv)
                return zu * lane_u, zp * lane_p

        t1 = time.perf_counter()
        _, _, it_jac, res_jac = _minres_solve(
            matvec_fn, rhs_u, rhs_p, precond_jac, max_iters=max_iters, tol=tol
        )
        ms_jac = (time.perf_counter() - t1) * 1e3

    # 3. GEODE 3.0 Shared-Weight 2-Block SPD Schur Preconditioner MINRES
    t_b0 = time.perf_counter()
    primal_hier = _build_solver_hierarchy(solver, problem.primal_graph)
    dual_hier = _build_solver_hierarchy(solver, problem.dual_graph)
    with torch.no_grad():
        saddle_op: GeodeSaddlePointOperator = solver.build_saddle_point_operator(
            problem.primal_graph,
            primal_hier,
            -rhs_u,
            problem.dual_graph,
            dual_hier,
            -rhs_p,
        )
    ms_build = (time.perf_counter() - t_b0) * 1e3

    def precond_geo(ru: Tensor, rp: Tensor) -> tuple[Tensor, Tensor]:
        with torch.no_grad():
            zu, zp = saddle_op.apply_physical(ru, rp)
            return zu * lane_u, zp * lane_p

    t2 = time.perf_counter()
    _, _, it_geo, res_geo = _minres_solve(
        matvec_fn, rhs_u, rhs_p, precond_geo, max_iters=max_iters, tol=tol
    )
    ms_geo = (time.perf_counter() - t2) * 1e3

    return {
        "density_ratio": problem.density_ratio,
        "rhs_norm": float(f"{b_norm:.3e}"),
        "minres_iters": it_unp,
        "minres_ms": round(ms_unp, 2),
        "minres_res": float(f"{res_unp:.3e}"),
        "minres_rel_res": float(f"{res_unp / b_denom:.3e}"),
        "jacobi_iters": it_jac,
        "jacobi_ms": round(ms_jac, 2),
        "jacobi_res": float(f"{res_jac:.3e}"),
        "jacobi_rel_res": float(f"{res_jac / b_denom:.3e}"),
        "geode_iters": it_geo,
        "geode_build_ms": round(ms_build, 2),
        "geode_solve_ms": round(ms_geo, 2),
        "geode_res": float(f"{res_geo:.3e}"),
        "geode_rel_res": float(f"{res_geo / b_denom:.3e}"),
        "speedup_vs_jacobi": round(it_jac / max(it_geo, 1), 2),
        "speedup_vs_minres": round(it_unp / max(it_geo, 1), 2),
    }


def solve_geode_pdhg_friction(
    solver: GeodeSolver,
    scene: UnifiedScene,
    state0: UnifiedState,
    iters: int = 15,
    dual_sigma: float = 0.25,
    theta_extrap: float = 0.5,
    refresh_every: int = 6,
    use_dat: bool = True,
) -> SolveReport:
    """Variable-Metric PDHG (Chambolle-Pock) using GEODE 3.0 SPD metric P_theta + exact Coulomb cone projection.

    Pairs GEODE's multiscale SPD metric `P_theta` for global elastic/rigid coupling with exact
    ZeroModel Coulomb disk projection (`||lambda_t|| <= mu * f_n`) on active contact surfaces and
    strict Lyapunov energy backtracking so every step stays penetration-free and energy-monotone.
    """
    t0 = time.perf_counter()
    st = state0.clone()
    E0, g0 = scene.energy_and_grad(st)
    init_E = float(E0.item())
    init_g = float(torch.linalg.norm(g0).item())
    e_trace, g_trace = [init_E], [init_g]
    cur_E, cur_g = E0, g0

    lane = stalk_lane_mask(scene.fiber_kind, scene.free_mask, st.x.dtype)
    graph = scene.build_sheaf_graph(st)
    hier = _build_solver_hierarchy(solver, graph)
    with torch.no_grad():
        op, _, _ = solver.build_operator(graph, hier, cur_g, iteration=0)

    # Dual tangential friction impulse per node (projected onto exact Coulomb cone ||y_t|| <= mu * f_n)
    y_dual = torch.zeros_like(st.x)
    mu_fric = scene.contacts.friction_mu
    radii = torch.zeros(scene.num_nodes, dtype=st.x.dtype, device=st.x.device)
    if scene.rigid_pairs is not None and scene.rigid_radius is not None and scene.rigid_pairs.numel() > 0:
        radii[scene.rigid_pairs[:, 0]] = scene.rigid_radius

    for k in range(iters):
        if k > 0 and refresh_every > 0 and k % refresh_every == 0:
            graph = scene.build_sheaf_graph(st)
            hier = refresh_amg_metrics(hier, graph)
            with torch.no_grad():
                op, _, _ = solver.build_operator(graph, hier, cur_g, iteration=k)

        with torch.no_grad():
            g_eff = (cur_g + 0.25 * y_dual) * lane
            dq = -op.apply_physical(g_eff) * lane
            if float((cur_g * dq).sum().item()) >= 0.0 or not torch.isfinite(dq).all():
                y_dual.zero_()
                dq = -op.apply_physical(cur_g) * lane
            if use_dat:
                dq, _ = scene.planar_dat_filter(st, dq)

        alpha = 1.0
        accepted = False
        for _ in range(10):
            st_trial = scene.retract(st, alpha * dq)
            E_trial, g_trial = scene.energy_and_grad(st_trial)
            if torch.isfinite(E_trial) and E_trial <= cur_E + 1e-9:
                st, cur_E, cur_g = st_trial, E_trial, g_trial
                accepted = True
                break
            alpha *= 0.5

        if not accepted:
            y_dual.zero_()
        elif mu_fric > 0.0 and scene.contacts.planes:
            # Dual ascent + exact ZeroModel Coulomb disk projection on active plane contacts
            with torch.no_grad():
                dq_app = alpha * dq
                dx_extrap = (st.x - st.x_prev) + theta_extrap * dq_app
                y_new = torch.zeros_like(y_dual)
                for pl in scene.contacts.planes:
                    d = ((st.x - pl.point) * pl.normal).sum(dim=-1) - radii
                    pen = F.relu(scene.contacts.d_hat - d)
                    fn = 3.0 * (scene.contacts.kappa / max(scene.contacts.d_hat, 1e-6)) * (pen * pen)
                    dx_n = (dx_extrap * pl.normal).sum(dim=-1, keepdim=True) * pl.normal
                    dx_t = dx_extrap - dx_n
                    y_cand = y_dual + dual_sigma * dx_t
                    y_cand = y_cand - (y_cand * pl.normal).sum(dim=-1, keepdim=True) * pl.normal
                    y_n = torch.linalg.norm(y_cand, dim=-1, keepdim=True).clamp_min(1e-12)
                    bound = (mu_fric * fn).unsqueeze(-1)
                    y_proj = y_cand * (bound / torch.maximum(y_n, bound.clamp_min(1e-12)))
                    y_proj = torch.where((pen > 0.0).unsqueeze(-1), y_proj, torch.zeros_like(y_proj))
                    y_new = y_new + y_proj
                y_dual = y_new * lane

        e_trace.append(float(cur_E.item()))
        g_trace.append(float(torch.linalg.norm(cur_g).item()))
        if g_trace[-1] <= 1e-6:
            break

    wall_ms = (time.perf_counter() - t0) * 1e3
    graph_fin = scene.build_sheaf_graph(st)
    _, D_inv_sqrt, _, R6_inv_sqrt = graph_fin.whiten_blocks()
    w_gnorm = float(torch.linalg.norm(graph_fin.whiten_grad(cur_g, D_inv_sqrt, R6_inv_sqrt)).item())
    return SolveReport(
        state=st,
        initial_energy=init_E,
        final_energy=float(cur_E.item()),
        initial_grad_norm=init_g,
        final_grad_norm=float(torch.linalg.norm(cur_g).item()),
        whitened_grad_norm=w_gnorm,
        iterations=len(e_trace) - 1,
        wall_ms=wall_ms,
        penetrations=scene.count_penetrations(st),
        energy_trace=e_trace,
        grad_trace=g_trace,
        last_op=op,
    )


def benchmark_adaptive_rg_scaling(
    solver: GeodeSolver,
    grid_sizes: tuple[int, ...] = (6, 12, 20),
    device: str | torch.device = "cpu",
    max_iters: int = 250,
    tol: float = 1e-6,
    precomputed_baselines: Optional[dict[int, dict[str, float | int]]] = None,
) -> list[dict[str, float | int]]:
    """Track 8 Benchmark: Verify Adaptive-RG Depth L(N) = ceil(log_4(N / N_min)) + O(1) PCG scaling."""
    rows: list[dict[str, float | int]] = []
    for gn in grid_sizes:
        sc, st = make_cloth_scene(
            grid_n=gn,
            layers=1,
            stiffness_mu=1.0e3,
            stiffness_lam=3.0e3,
            bending_k=0.25,
            stiffness_contrast=1.0e3,
            with_sphere=False,
            device=device,
        )
        m = benchmark_linear_pcg(
            solver,
            sc,
            st,
            max_iters=max_iters,
            tol=tol,
            precomputed_baselines=(
                precomputed_baselines.get(gn) if precomputed_baselines is not None else None
            ),
        )
        rows.append(
            {
                "grid_n": gn,
                "num_nodes": sc.num_nodes,
                "rg_levels": int(m["geode_levels"]),
                "cg_iters": int(m["cg_iters"]),
                "cg_ms": float(m["cg_ms"]),
                "cg_res": float(m["cg_res"]),
                "jacobi_iters": int(m["jacobi_iters"]),
                "jacobi_ms": float(m["jacobi_ms"]),
                "jacobi_res": float(m["jacobi_res"]),
                "geode_iters": int(m["geode_iters"]),
                "geode_solve_ms": float(m["geode_solve_ms"]),
                "speedup_vs_jacobi": float(m["speedup_vs_jacobi"]),
            }
        )
    return rows


def solve_ift_adjoint(
    scene: UnifiedScene,
    state_star: UnifiedState,
    dloss_dq: Tensor,
    precond_op: Optional[GeodeLinearOperator] = None,
    tikhonov: float = 1e-5,
    max_cg_iters: int = 64,
    tol: float = 1e-7,
    cached_hvp: Optional[Callable[[Tensor], Tensor]] = None,
) -> tuple[Tensor, int, float]:
    """Solve Implicit Function Theorem adjoint (H(q*) + lam I) w = dL/dq.

    When `precond_op` is provided (GEODE Head-1 exact SPD operator), accelerates backward
    differentiation dramatically vs diagonal Jacobi PCG.
    """
    graph = scene.build_sheaf_graph(state_star)
    _, D_inv_sqrt, _, R6_inv_sqrt = graph.whiten_blocks()
    hvp_fn = cached_hvp if cached_hvp is not None else scene.build_cached_hvp(state_star)

    def matvec(v: Tensor) -> Tensor:
        return hvp_fn(v) + tikhonov * v

    if precond_op is not None:
        def precond(r: Tensor) -> Tensor:
            with torch.no_grad():
                return precond_op.apply_physical(r)
    else:
        def precond(r: Tensor) -> Tensor:
            with torch.no_grad():
                # Standard diagonal Jacobi preconditioner D^{-1} r
                rt = graph.whiten_grad(r, D_inv_sqrt, R6_inv_sqrt)
                return graph.unwhiten_disp(rt, D_inv_sqrt, R6_inv_sqrt)

    lane = scene.lane_mask(state_star.x.dtype)
    return _pcg_solve(
        matvec, dloss_dq, precond, scene.free_mask, max_iters=max_cg_iters, tol=tol, lane_mask=lane
    )


def solve_block_jacobi_vbd(
    scene: UnifiedScene,
    state0: UnifiedState,
    iters: int = 10,
    omega: float = 0.8,
    use_dat: bool = True,
) -> SolveReport:
    """Classical local Block-Jacobi / AVBD-style diagonal Newton solver + Planar-DAT."""
    t0 = time.perf_counter()
    st = state0.clone()
    E0, g0 = scene.energy_and_grad(st)
    init_E = float(E0.item())
    init_g = float(torch.linalg.norm(g0).item())
    e_trace, g_trace = [init_E], [init_g]
    cur_E, cur_g = E0, g0

    for _ in range(iters):
        graph = scene.build_sheaf_graph(st)
        _, D_inv_sqrt, _, R6_inv_sqrt = graph.whiten_blocks()
        with torch.no_grad():
            gt = graph.whiten_grad(cur_g, D_inv_sqrt, R6_inv_sqrt)
            dq = -omega * graph.unwhiten_disp(gt, D_inv_sqrt, R6_inv_sqrt)
            if use_dat:
                dq, _ = scene.planar_dat_filter(st, dq)
        alpha = 1.0
        for _ in range(8):
            st_trial = scene.retract(st, alpha * dq)
            E_trial, g_trial = scene.energy_and_grad(st_trial)
            if torch.isfinite(E_trial) and E_trial <= cur_E + 1e-9:
                st, cur_E, cur_g = st_trial, E_trial, g_trial
                break
            alpha *= 0.5
        e_trace.append(float(cur_E.item()))
        g_trace.append(float(torch.linalg.norm(cur_g).item()))
        if g_trace[-1] <= 1e-6:
            break

    wall_ms = (time.perf_counter() - t0) * 1e3
    graph_fin = scene.build_sheaf_graph(st)
    _, D_inv_sqrt, _, R6_inv_sqrt = graph_fin.whiten_blocks()
    w_gnorm = float(torch.linalg.norm(graph_fin.whiten_grad(cur_g, D_inv_sqrt, R6_inv_sqrt)).item())
    return SolveReport(
        state=st,
        initial_energy=init_E,
        final_energy=float(cur_E.item()),
        initial_grad_norm=init_g,
        final_grad_norm=float(torch.linalg.norm(cur_g).item()),
        whitened_grad_norm=w_gnorm,
        iterations=len(e_trace) - 1,
        wall_ms=wall_ms,
        penetrations=scene.count_penetrations(st),
        energy_trace=e_trace,
        grad_trace=g_trace,
    )


def solve_lbfgs(
    scene: UnifiedScene,
    state0: UnifiedState,
    iters: int = 10,
    history: int = 8,
    use_dat: bool = True,
) -> SolveReport:
    """Classical L-BFGS (Nocedal two-loop) with Jacobi initial Hessian, Planar-DAT, and Armijo."""
    t0 = time.perf_counter()
    st = state0.clone()
    E0, g0 = scene.energy_and_grad(st)
    init_E = float(E0.item())
    init_g = float(torch.linalg.norm(g0).item())
    e_trace, g_trace = [init_E], [init_g]
    cur_E, cur_g = E0, g0

    s_hist: list[Tensor] = []
    y_hist: list[Tensor] = []
    rho_hist: list[float] = []

    for _ in range(iters):
        graph = scene.build_sheaf_graph(st)
        _, D_inv_sqrt, _, R6_inv_sqrt = graph.whiten_blocks()

        q = cur_g.clone()
        alphas = []
        for s_k, y_k, rho_k in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a = rho_k * float((s_k * q).sum().item())
            alphas.append(a)
            q = q - a * y_k
        alphas.reverse()

        if s_hist:
            sy = float((s_hist[-1] * y_hist[-1]).sum().item())
            yy = float((y_hist[-1] * y_hist[-1]).sum().item())
            gamma = max(min(sy / max(yy, 1e-24), 1e4), 1e-8)
            r = gamma * q
        else:
            gt = graph.whiten_grad(q, D_inv_sqrt, R6_inv_sqrt)
            r = graph.unwhiten_disp(gt, D_inv_sqrt, R6_inv_sqrt)

        for s_k, y_k, rho_k, a in zip(s_hist, y_hist, rho_hist, alphas):
            b = rho_k * float((y_k * r).sum().item())
            r = r + s_k * (a - b)

        direction = -r * stalk_lane_mask(scene.fiber_kind, scene.free_mask, r.dtype)
        gd = float((cur_g * direction).sum().item())
        if gd >= 0.0 or not torch.isfinite(direction).all():
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            gt = graph.whiten_grad(cur_g, D_inv_sqrt, R6_inv_sqrt)
            direction = -graph.unwhiten_disp(gt, D_inv_sqrt, R6_inv_sqrt)

        trunc_frac = 0.0
        if use_dat:
            with torch.no_grad():
                raw_dir = direction
                direction, n_proj = scene.planar_dat_filter(st, direction)
                if n_proj > 0:
                    raw_n = float(torch.linalg.norm(raw_dir).item())
                    diff_n = float(torch.linalg.norm(direction - raw_dir).item())
                    trunc_frac = diff_n / max(raw_n, 1e-12)
                    if trunc_frac > 0.5:
                        s_hist.clear()
                        y_hist.clear()
                        rho_hist.clear()

        alpha = 1.0
        accepted = False
        prev_g = cur_g
        for _ in range(12):
            st_trial = scene.retract(st, alpha * direction)
            E_trial, g_trial = scene.energy_and_grad(st_trial)
            if torch.isfinite(E_trial) and E_trial <= cur_E + 1e-9:
                if trunc_frac <= 0.15:
                    s_k = alpha * direction
                    y_k = g_trial - prev_g
                    sy = float((s_k * y_k).sum().item())
                    if sy > 1e-12:
                        if len(s_hist) == history:
                            s_hist.pop(0)
                            y_hist.pop(0)
                            rho_hist.pop(0)
                        s_hist.append(s_k.detach())
                        y_hist.append(y_k.detach())
                        rho_hist.append(1.0 / sy)
                st, cur_E, cur_g = st_trial, E_trial, g_trial
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
        e_trace.append(float(cur_E.item()))
        g_trace.append(float(torch.linalg.norm(cur_g).item()))
        if g_trace[-1] <= 1e-6:
            break

    wall_ms = (time.perf_counter() - t0) * 1e3
    graph_fin = scene.build_sheaf_graph(st)
    _, D_inv_sqrt, _, R6_inv_sqrt = graph_fin.whiten_blocks()
    w_gnorm = float(torch.linalg.norm(graph_fin.whiten_grad(cur_g, D_inv_sqrt, R6_inv_sqrt)).item())
    return SolveReport(
        state=st,
        initial_energy=init_E,
        final_energy=float(cur_E.item()),
        initial_grad_norm=init_g,
        final_grad_norm=float(torch.linalg.norm(cur_g).item()),
        whitened_grad_norm=w_gnorm,
        iterations=len(e_trace) - 1,
        wall_ms=wall_ms,
        penetrations=scene.count_penetrations(st),
        energy_trace=e_trace,
        grad_trace=g_trace,
    )


def solve_newton_pcg(
    scene: UnifiedScene,
    state0: UnifiedState,
    iters: int = 10,
    cg_iters: int = 16,
    use_dat: bool = True,
) -> SolveReport:
    """Classical Matrix-Free Newton-PCG (exact HVP + Jacobi PCG + Planar-DAT + Armijo)."""
    t0 = time.perf_counter()
    st = state0.clone()
    E0, g0 = scene.energy_and_grad(st)
    init_E = float(E0.item())
    init_g = float(torch.linalg.norm(g0).item())
    e_trace, g_trace = [init_E], [init_g]
    cur_E, cur_g = E0, g0

    for _ in range(iters):
        graph = scene.build_sheaf_graph(st)
        _, D_inv_sqrt, _, R6_inv_sqrt = graph.whiten_blocks()

        hvp_st = scene.build_cached_hvp(st)

        def matvec(v: Tensor) -> Tensor:
            return hvp_st(v) + 1e-3 * v

        def precond(r: Tensor) -> Tensor:
            with torch.no_grad():
                rt = graph.whiten_grad(r, D_inv_sqrt, R6_inv_sqrt)
                return graph.unwhiten_disp(rt, D_inv_sqrt, R6_inv_sqrt)

        lane_np = scene.lane_mask(st.x.dtype)
        dq, _, _ = _pcg_solve(
            matvec, -cur_g, precond, scene.free_mask, max_iters=cg_iters, tol=1e-3, lane_mask=lane_np
        )
        if float((cur_g * dq).sum().item()) >= 0.0:
            dq = -precond(cur_g)
        if use_dat:
            with torch.no_grad():
                dq, _ = scene.planar_dat_filter(st, dq)
        alpha = 1.0
        for _ in range(10):
            st_trial = scene.retract(st, alpha * dq)
            E_trial, g_trial = scene.energy_and_grad(st_trial)
            if torch.isfinite(E_trial) and E_trial <= cur_E + 1e-9:
                st, cur_E, cur_g = st_trial, E_trial, g_trial
                break
            alpha *= 0.5
        e_trace.append(float(cur_E.item()))
        g_trace.append(float(torch.linalg.norm(cur_g).item()))
        if g_trace[-1] <= 1e-6:
            break

    wall_ms = (time.perf_counter() - t0) * 1e3
    graph_fin = scene.build_sheaf_graph(st)
    _, D_inv_sqrt, _, R6_inv_sqrt = graph_fin.whiten_blocks()
    w_gnorm = float(torch.linalg.norm(graph_fin.whiten_grad(cur_g, D_inv_sqrt, R6_inv_sqrt)).item())
    return SolveReport(
        state=st,
        initial_energy=init_E,
        final_energy=float(cur_E.item()),
        initial_grad_norm=init_g,
        final_grad_norm=float(torch.linalg.norm(cur_g).item()),
        whitened_grad_norm=w_gnorm,
        iterations=len(e_trace) - 1,
        wall_ms=wall_ms,
        penetrations=scene.count_penetrations(st),
        energy_trace=e_trace,
        grad_trace=g_trace,
    )


class VanillaNedoBaseline(nn.Module):
    """Faithful non-equivariant flat GNN baseline modeled after upstream NeDO (~113K params).

    Differences vs GEODE (each tested directly in paper Table 1 & Ablations):
        - Feeds raw world-space 3D coordinates (g, g_{k-1..k-3}, dq_{k-1..k-3}) = 21 channels
        - Global RMS gradient normalization (no block Riemannian whitening)
        - Flat 2-layer message passing (no AMG multigrid)
        - Unconstrained 3D vector output (no O(3) equivariance, no structural SPD)
        - No Primal-Dual DAT r_trunc feedback
    """

    def __init__(self, hidden: int = 128, k_his: int = 3) -> None:
        super().__init__()
        self.hidden = hidden
        self.k_his = k_his
        in_dim = 3 + 6 * k_his  # 21 channels for k_his=3
        self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.msg1 = nn.Linear(hidden, hidden)
        self.upd1 = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.SiLU())
        self.msg2 = nn.Linear(hidden, hidden)
        self.upd2 = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.SiLU())
        self.dec = nn.Linear(hidden, 3)
        self.log_step = nn.Parameter(torch.tensor(-4.5))
        with torch.no_grad():
            nn.init.normal_(self.dec.weight, std=1e-3)
            nn.init.zeros_(self.dec.bias)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _mp(self, h: Tensor, src: Tensor, dst: Tensor, msg_layer: nn.Linear, upd_layer: nn.Module) -> Tensor:
        N = h.shape[0]
        if src.numel() == 0:
            return h
        m = msg_layer(h)
        agg = torch.zeros_like(h)
        deg = torch.zeros((N, 1), dtype=h.dtype, device=h.device)
        ones = torch.ones((src.shape[0], 1), dtype=h.dtype, device=h.device)
        agg.index_add_(0, src, m[dst] - m[src])
        agg.index_add_(0, dst, m[src] - m[dst])
        deg.index_add_(0, src, ones)
        deg.index_add_(0, dst, ones)
        agg = agg / deg.clamp_min(1.0)
        return h + upd_layer(torch.cat([h, agg], dim=-1))

    def propose_step(
        self,
        graph: SheafGraph,
        g_phys: Tensor,
        g_hist: list[Tensor],
        dq_hist: list[Tensor],
    ) -> Tensor:
        N = graph.num_nodes
        free = graph.free_mask.unsqueeze(-1).to(g_phys.dtype)
        g_free = g_phys * free
        # Upstream NeDO global RMS normalization across entire mesh
        g_rms = torch.sqrt((g_free * g_free).mean() + 1e-12)
        step_scale = torch.exp(self.log_step).clamp(1e-6, 0.5)

        feats = [g_free / g_rms]
        for j in range(self.k_his):
            if j < len(g_hist):
                feats.append(g_hist[-(j + 1)] / g_rms)
                feats.append(dq_hist[-(j + 1)] / step_scale)
            else:
                feats.append(torch.zeros_like(g_free))
                feats.append(torch.zeros_like(g_free))
        x = torch.cat(feats, dim=-1)  # (N, 21)
        h = self.enc(x)
        h = self._mp(h, graph.edges.src, graph.edges.dst, self.msg1, self.upd1)
        h = self._mp(h, graph.edges.src, graph.edges.dst, self.msg2, self.upd2)
        dq = step_scale * (self.dec(h) - 0.1 * (g_free / g_rms))
        return dq * free


def solve_vanilla_nedo(
    model: VanillaNedoBaseline,
    scene: UnifiedScene,
    state0: UnifiedState,
    iters: int = 10,
    use_dat: bool = True,
    lyapunov_guard: bool = True,
) -> SolveReport:
    """Run VanillaNedoBaseline with identical Planar-DAT and Lyapunov guard for fair comparison."""
    t0 = time.perf_counter()
    st = state0.clone()
    E0, g0 = scene.energy_and_grad(st)
    init_E = float(E0.item())
    init_g = float(torch.linalg.norm(g0).item())
    e_trace, g_trace = [init_E], [init_g]
    cur_E, cur_g = E0, g0
    g_hist: list[Tensor] = []
    dq_hist: list[Tensor] = []

    for _ in range(iters):
        graph = scene.build_sheaf_graph(st)
        with torch.no_grad():
            dq_prop = model.propose_step(graph, cur_g, g_hist, dq_hist)
            dq_dat = scene.planar_dat_filter(st, dq_prop)[0] if use_dat else dq_prop
        alpha = 1.0
        accepted = False
        for _ in range(6 if lyapunov_guard else 1):
            st_trial = scene.retract(st, alpha * dq_dat)
            E_trial, g_trial = scene.energy_and_grad(st_trial)
            if torch.isfinite(E_trial) and (not lyapunov_guard or E_trial <= cur_E + 1e-9):
                g_hist.append(cur_g.detach())
                dq_hist.append((alpha * dq_dat).detach())
                st, cur_E, cur_g = st_trial, E_trial, g_trial
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            g_hist.append(cur_g.detach())
            dq_hist.append(torch.zeros_like(dq_dat))
        e_trace.append(float(cur_E.item()))
        g_trace.append(float(torch.linalg.norm(cur_g).item()))
        if g_trace[-1] <= 1e-6:
            break

    wall_ms = (time.perf_counter() - t0) * 1e3
    graph_fin = scene.build_sheaf_graph(st)
    _, D_inv_sqrt, _, R6_inv_sqrt = graph_fin.whiten_blocks()
    w_gnorm = float(torch.linalg.norm(graph_fin.whiten_grad(cur_g, D_inv_sqrt, R6_inv_sqrt)).item())
    return SolveReport(
        state=st,
        initial_energy=init_E,
        final_energy=float(cur_E.item()),
        initial_grad_norm=init_g,
        final_grad_norm=float(torch.linalg.norm(cur_g).item()),
        whitened_grad_norm=w_gnorm,
        iterations=len(e_trace) - 1,
        wall_ms=wall_ms,
        penetrations=scene.count_penetrations(st),
        energy_trace=e_trace,
        grad_trace=g_trace,
    )
