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

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
import torch.nn as nn
from torch import Tensor

from geode.model import GeodeLinearOperator, GeodeSolver, GeodeStepState
from geode.physics import UnifiedScene, UnifiedState
from geode.sheaf import (
    AmgHierarchy,
    SheafGraph,
    build_amg_hierarchy,
    refresh_amg_metrics,
    stalk_lane_mask,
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
    for it in range(max_iters):
        r_norm = torch.linalg.norm(r).item()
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
        r_norm_new = torch.linalg.norm(r).item()
        if r_norm_new <= target:
            break
        z = precond(r) * mask
        rz_new = (r * z).sum()
        if rz <= 1e-30 or rz_new <= 0.0:
            break
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new
    return x, iters, torch.linalg.norm(r).item()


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
    hier: AmgHierarchy = build_amg_hierarchy(
        graph,
        num_levels=solver.cfg.num_levels,
        use_6dof_coarse=solver.cfg.use_6dof_coarse,
        use_true_sheaf=solver.cfg.use_true_sheaf,
    )
    lane = stalk_lane_mask(scene.fiber_kind, scene.free_mask, st.x.dtype)
    last_op: Optional[GeodeLinearOperator] = None

    for k in range(iters):
        if k > 0 and refresh_metrics_every > 0 and k % refresh_metrics_every == 0:
            graph = scene.build_sheaf_graph(st)
            hier = refresh_amg_metrics(hier, graph)

        with torch.no_grad():
            dq_prop, op, next_state = solver.propose_step(
                graph, hier, cur_g, state=step_state, iteration=k, use_momentum=True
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
            step_state = solver.record_applied_step(graph, next_state, dq_prop, dq_applied)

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

            # Matrix-free Gauss-Newton / damped Hessian matvec
            def matvec(v: Tensor) -> Tensor:
                hv = scene.hessian_vec(st, v)
                return hv + 1e-3 * v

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
    hier = build_amg_hierarchy(
        graph,
        num_levels=solver.cfg.num_levels,
        use_6dof_coarse=solver.cfg.use_6dof_coarse,
        use_true_sheaf=solver.cfg.use_true_sheaf,
    )
    with torch.no_grad():
        op, _, _ = solver.build_operator(graph, hier, cur_g, iteration=0)

    s_hist: list[Tensor] = []
    y_hist: list[Tensor] = []
    rho_hist: list[float] = []

    for k in range(iters):
        if k > 0 and refresh_every > 0 and k % refresh_every == 0:
            graph = scene.build_sheaf_graph(st)
            hier = refresh_amg_metrics(hier, graph)
            with torch.no_grad():
                op, _, _ = solver.build_operator(graph, hier, cur_g, iteration=k)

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
            with torch.no_grad():
                direction = -op.apply_physical(cur_g) * lane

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
        last_op=op,
    )


def benchmark_linear_pcg(
    solver: GeodeSolver,
    scene: UnifiedScene,
    state: UnifiedState,
    max_iters: int = 250,
    tol: float = 1e-8,
    tikhonov: float = 1e-6,
) -> dict[str, float | int]:
    """Compare Unpreconditioned CG vs Block-Jacobi PCG vs GEODE SPD-PCG to `tol` residual."""
    _, g0 = scene.energy_and_grad(state)
    graph = scene.build_sheaf_graph(state)
    _, D_inv_sqrt, _, R6_inv_sqrt = graph.whiten_blocks()
    lane = stalk_lane_mask(scene.fiber_kind, scene.free_mask, state.x.dtype)
    rhs = -g0.detach() * lane
    if graph.nullspace_zero_mean is not None and graph.nullspace_zero_mean.any():
        zm = graph.nullspace_zero_mean & graph.free_mask
        if zm.any():
            rhs = rhs.clone()
            rhs[zm, 0] = rhs[zm, 0] - rhs[zm, 0].mean()

    def matvec(v: Tensor) -> Tensor:
        return scene.hessian_vec(state, v) + tikhonov * v * lane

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

    # 3. GEODE SPD-PCG (build P_theta ONCE, apply per CG iter)
    t_build0 = time.perf_counter()
    hier = build_amg_hierarchy(
        graph,
        num_levels=solver.cfg.num_levels,
        use_6dof_coarse=solver.cfg.use_6dof_coarse,
        use_true_sheaf=solver.cfg.use_true_sheaf,
    )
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
        "cg_iters": it_cg,
        "cg_ms": round(ms_cg, 2),
        "cg_res": float(f"{res_cg:.3e}"),
        "jacobi_iters": it_jac,
        "jacobi_ms": round(ms_jac, 2),
        "jacobi_res": float(f"{res_jac:.3e}"),
        "geode_iters": it_geo,
        "geode_build_ms": round(ms_build, 2),
        "geode_solve_ms": round(ms_geo, 2),
        "geode_res": float(f"{res_geo:.3e}"),
        "speedup_vs_jacobi": round(it_jac / max(it_geo, 1), 2),
        "speedup_vs_cg": round(it_cg / max(it_geo, 1), 2),
    }


def solve_ift_adjoint(
    scene: UnifiedScene,
    state_star: UnifiedState,
    dloss_dq: Tensor,
    precond_op: Optional[GeodeLinearOperator] = None,
    tikhonov: float = 1e-5,
    max_cg_iters: int = 64,
    tol: float = 1e-7,
) -> tuple[Tensor, int, float]:
    """Solve Implicit Function Theorem adjoint (H(q*) + lam I) w = dL/dq.

    When `precond_op` is provided (GEODE Head-1 exact SPD operator), accelerates backward
    differentiation dramatically vs diagonal Jacobi PCG.
    """
    graph = scene.build_sheaf_graph(state_star)
    _, D_inv_sqrt, _, R6_inv_sqrt = graph.whiten_blocks()

    def matvec(v: Tensor) -> Tensor:
        return scene.hessian_vec(state_star, v) + tikhonov * v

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

    lane = stalk_lane_mask(scene.fiber_kind, scene.free_mask, state_star.x.dtype)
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

        def matvec(v: Tensor) -> Tensor:
            return scene.hessian_vec(st, v) + 1e-3 * v

        def precond(r: Tensor) -> Tensor:
            with torch.no_grad():
                rt = graph.whiten_grad(r, D_inv_sqrt, R6_inv_sqrt)
                return graph.unwhiten_disp(rt, D_inv_sqrt, R6_inv_sqrt)

        lane_np = stalk_lane_mask(scene.fiber_kind, scene.free_mask, st.x.dtype)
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
