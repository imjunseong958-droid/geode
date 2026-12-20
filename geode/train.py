"""Self-supervised Operator-Fusion Trainer for GEODE 0002 (100% Procedural, Zero External Data).

Trains GEODE 0002 unsupervised directly on exact 4D variational incremental potentials E(q)
across the complete 14-domain unified multiphysics curriculum:
    - Stage A: Anisotropic cloth, 3D tet FEM, 4x4x16 bending bars, Kirchhoff-Love bending shells,
               1D Cosserat rods, Grade-0 8^3 coarse-brick fluid Poisson, and curved 1000:1
               Variable-Density Multiphase + CSF capillary jumps (Phase B).
    - Stage B: Multi-layer colliding cloth (Planar-DAT r_trunc), implicit SPH fluid+buoyancy,
               Cross-Grade FSI, 4D Vibro-Acoustic cavities, and Implicit MPM/FLIP Elasto-Plastic
               grids with Drucker-Prager / J2 softened shear bands (Phase B).
    - Stage C: Full 4D unified mix adding Native 6-DOF SE(3) rigid towers + Timoshenko glue bonds
               + Dirac ports + Monolithic Added-Mass FSI Saddle-Point Schur systems (Track 9).

Multi-Objective Operator-Fusion Loss (Track 15 — GEODE 0002):
    1. Strict Head-1 / Stage-1 Gradient Decoupling: Head-1 SPD Preconditioner P_theta(G) trains
       strictly on linear spectral/Krylov objectives (items 3-5), while the nonlinear K-step
       rollout detaches P_theta(G) so asinh-normalized energy drop & residual train ONLY Stage-1
       (`mom_enc`, `mom_head`, `mem_gate`, `mem_cand`) with full K-step GRU BPTT.
    2. Dedicated Pure Low-Frequency Coarse Probe + Exact A-Norm 50/50 Balanced Dual-Spectrum Probe:
       Prevents high-frequency A-energy dominance on kappa=10^5..10^8 scenes.
    3. Unbiased A-Symmetric Kantorovich + Exact Lanczos-Kaporin Spectral Loss (zero extra HVPs):
       Extracts exact tridiagonal Lanczos trace/log-det from PCG (alpha_j, beta_j) via closed-form
       LDL^T identity to minimize scale-invariant log K(T_m) + log(mu_2/mu_1^2) + 0.15 (log mu_1)^2,
       eliminating orthogonal-noise scale shrinkage bias.
    4. Exact A-Norm Monotone Unrolled PCG Loss: 0.5 log(e_K / e_0) <= 0 on both coarse & mixed probes.
    5. Track 9 Monolithic FSI Saddle-Point Schur Loss + Track 10 Metriplectic SGS Loss.
    6. Fixed Deterministic Validation Suite Checkpoint Selection: guarantees exported Head-1 weights
       never regress below the analytical step-0 Galerkin V-cycle initialization.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from geode.baselines import (
    VanillaNedoBaseline,
    _build_solver_hierarchy,
    _minres_solve,
    _pcg_solve,
)
from geode.model import GeodeLinearOperator, GeodeSolver, GeodeStepState
from geode.physics import (
    SaddlePointProblem,
    UnifiedScene,
    UnifiedState,
    make_3d_bending_bar_scene,
    make_cloth_scene,
    make_coarse_brick_fluid_fsi_scene,
    make_coarse_fluid_velocity_graph,
    make_cosserat_rod_scene,
    make_coupled_multiphysics_scene,
    make_fluid_buoyancy_scene,
    make_kirchhoff_bending_shell_scene,
    make_metriplectic_fluid_graph,
    make_monolithic_fsi_saddle_scene,
    make_mpm_elastoplastic_grid_scene,
    make_multiphase_variable_density_scene,
    make_rigid_stack_and_fracture_scene,
    make_static_fracture_cantilever_scene,
    make_tet_softbody_scene,
    make_vibro_acoustic_scene,
)
from geode.sheaf import (
    FIBER_RIGID_ANG,
    FIBER_ROD_FRAME,
    FIBER_SCALAR_FIELD,
    AmgHierarchy,
    SheafGraph,
    build_amg_hierarchy,
    prolongate_vec,
    refresh_amg_metrics,
    stalk_lane_mask,
)
from geode.spec import GEODE_COARSEST_REG_FLOOR, GEODE_MODEL_VERSION


@dataclass
class TrainConfig:
    total_steps: int = 600
    unroll_iters: int = 5
    pcg_unroll_iters: int = 6  # Track 14/15 differentiable Exact A-Norm unrolled PCG + Lanczos-Kaporin steps
    accum_steps: int = 4  # Track 14 multi-domain mini-batch gradient accumulation
    lr: float = 2.0e-3
    min_lr: float = 1.0e-4
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    lambda_res: float = 0.30  # Stage-1 final whitened residual norm
    lambda_precond: float = 0.45  # Track 15 unbiased A-symmetric Kantorovich + Lanczos-Kaporin spectral loss
    lambda_pcg: float = 0.55  # Track 14/15 exact monotone A-norm unrolled PCG (mixed + coarse probes)
    lambda_saddle: float = 0.25  # Track 9 Monolithic FSI Saddle-Point Schur preconditioning loss
    lambda_sgs: float = 0.30  # Track 10 Metriplectic (L, M, e_sgs) conservative flux loss
    pool_size: int = 32
    reset_prob: float = 0.14
    log_every: int = 25
    val_every: int = 0  # 0 = auto (every max(50, total_steps//10) when total_steps >= 100; off for <100)
    seed: int = 42
    device: str = "cpu"


_HEAD1_PARAM_PREFIXES = (
    "edge_mlp.",
    "node_enc.",
    "spd_head.",
    "rg_gain_mlp.",
    "coarse_gain_logits",
    "coarsest_reg_logit",
    "coarse_poly_logits",
)


def _is_head1_param(name: str) -> bool:
    return name.startswith(_HEAD1_PARAM_PREFIXES)


@dataclass
class _PoolEntry:
    scene: UnifiedScene
    state: UnifiedState
    graph: SheafGraph
    hierarchy: AmgHierarchy
    age: int = 0
    domain: str = "cloth"


def _sample_procedural_scene(
    stage: int,
    rng: random.Random,
    device: torch.device,
    num_levels: int,
    use_6dof_coarse: bool = True,
    use_true_sheaf: bool = True,
    use_native_6dof_gauge: bool = True,
    adaptive_levels: bool = True,
    max_levels: int = 8,
    min_coarse_nodes: int = 12,
    use_aniso_tensor_sheaf: bool = True,
    use_galerkin_coarse: bool = True,
) -> _PoolEntry:
    """Sample a domain-randomized procedural 4D multiphysics scene for curriculum stage 0/1/2."""
    if stage == 0:
        domain = rng.choices(
            [
                "cloth",
                "tet",
                "bar_3d",
                "bending_shell",
                "rod",
                "fluid_brick",
                "multiphase_1000x",
            ],
            weights=[0.20, 0.18, 0.14, 0.14, 0.10, 0.12, 0.12],
        )[0]
    elif stage == 1:
        domain = rng.choices(
            [
                "cloth_multi",
                "cloth",
                "tet",
                "bar_3d",
                "bending_shell",
                "rod",
                "fracture_cantilever",
                "fluid_sph",
                "fluid_brick_fsi",
                "multiphase_1000x",
                "mpm_elastoplastic",
                "vibro_acoustic",
            ],
            weights=[0.12, 0.08, 0.08, 0.09, 0.09, 0.06, 0.08, 0.07, 0.09, 0.08, 0.09, 0.07],
        )[0]
    else:
        domain = rng.choices(
            [
                "cloth_multi",
                "cloth",
                "tet",
                "bar_3d",
                "bending_shell",
                "rod",
                "rigid_stack",
                "fracture_cantilever",
                "coupled",
                "fluid_sph",
                "fluid_brick_fsi",
                "multiphase_1000x",
                "mpm_elastoplastic",
                "vibro_acoustic",
            ],
            weights=[0.09, 0.06, 0.06, 0.08, 0.07, 0.06, 0.08, 0.08, 0.09, 0.05, 0.07, 0.07, 0.08, 0.06],
        )[0]

    stiff_exp = rng.uniform(0.0, 5.0)
    mass_exp = rng.uniform(0.0, 3.0)
    stiff_contrast = 10.0**stiff_exp if rng.random() < 0.65 else 1.0
    mass_contrast = 10.0**mass_exp if rng.random() < 0.5 else 1.0
    dt = rng.choice([1.0 / 30.0, 1.0 / 60.0, 1.0 / 120.0])
    is_cuda = device.type == "cuda"

    if domain == "cloth":
        n = rng.choice([6, 8, 12, 16, 20] if is_cuda else [5, 6, 8])
        mu = 10.0 ** rng.uniform(1.0, 4.5)
        scene, state = make_cloth_scene(
            grid_n=n,
            layers=1,
            stiffness_mu=mu,
            stiffness_lam=mu * rng.uniform(1.5, 4.0),
            bending_k=10.0 ** rng.uniform(-3.0, 0.2),
            stiffness_contrast=stiff_contrast,
            mass_contrast=mass_contrast,
            dt=dt,
            with_sphere=rng.random() < 0.7,
            flattened_init=rng.random() < 0.2,
            device=device,
        )
    elif domain == "cloth_multi":
        n = rng.choice([6, 8, 10] if is_cuda else [5, 6])
        mu = 10.0 ** rng.uniform(1.5, 5.0)
        scene, state = make_cloth_scene(
            grid_n=n,
            layers=2,
            stiffness_mu=mu,
            stiffness_lam=mu * 2.5,
            bending_k=0.02 if rng.random() < 0.6 else 0.0,
            stiffness_contrast=stiff_contrast,
            mass_contrast=mass_contrast,
            dt=dt,
            with_sphere=rng.random() < 0.5,
            device=device,
        )
        if rng.random() < 0.75:
            verts_per = (n + 1) * (n + 1)
            state.x[:, 1] -= 0.045
            state.x[verts_per:, 1] -= 0.020
            state.x_prev.copy_(state.x)
            free_f = scene.free_mask.unsqueeze(-1).to(state.x.dtype)
            vel_kick = torch.tensor(
                [rng.uniform(-1.2, 1.2), rng.uniform(-2.5, -0.8), rng.uniform(-1.2, 1.2)],
                dtype=state.x.dtype,
                device=device,
            )
            scene.x_tilde = state.x + free_f * (dt * vel_kick + (dt * dt) * scene.gravity)
    elif domain == "tet":
        mu = 10.0 ** rng.uniform(2.0, 4.0)
        scene, state = make_tet_softbody_scene(
            nx=rng.choice([3, 4, 5, 6] if is_cuda else [3, 4, 5]),
            ny=2,
            nz=2,
            mu=mu,
            lam=mu * rng.uniform(2.0, 4.0),
            stiffness_contrast=stiff_contrast,
            mass_contrast=mass_contrast,
            dt=dt,
            flattened_init=rng.random() < 0.25,
            randomized_init=rng.random() < 0.25,
            seed=rng.randint(0, 10_000),
            device=device,
        )
    elif domain == "bar_3d":
        nx = rng.choice([8, 10, 12, 14] if is_cuda else [6, 8])
        ny = rng.choice([2, 3])
        mu = 10.0 ** rng.uniform(3.0, 4.7)
        scene, state = make_3d_bending_bar_scene(
            nx=nx, ny=ny, nz=ny, mu=mu, lam=mu * 3.0, dt=dt, device=device
        )
    elif domain == "bending_shell":
        n = rng.choice([6, 8, 12, 16] if is_cuda else [5, 6, 8])
        mu = 10.0 ** rng.uniform(2.5, 3.6)
        bk = 10.0 ** rng.uniform(0.0, 1.2)
        scene, state = make_kirchhoff_bending_shell_scene(
            grid_n=n,
            stiffness_mu=mu,
            stiffness_lam=mu * 3.0,
            bending_k=bk,
            stiffness_contrast=stiff_contrast,
            dt=dt,
            device=device,
        )
    elif domain == "rod":
        scene, state = make_cosserat_rod_scene(
            num_pts=rng.choice([10, 14, 20, 28] if is_cuda else [8, 10, 14]),
            k_stretch=10.0 ** rng.uniform(2.0, 4.2),
            k_bend=10.0 ** rng.uniform(-0.5, 1.8),
            k_twist=10.0 ** rng.uniform(-0.5, 1.2),
            dt=dt,
            device=device,
        )
    elif domain == "rigid_stack":
        scene, state = make_rigid_stack_and_fracture_scene(
            num_blocks=rng.choice([4, 6, 8, 12] if is_cuda else [4, 6, 8]),
            glued=rng.random() < 0.70,
            mass_ratio=10.0 ** rng.uniform(0.0, 3.0),
            glue_k=10.0 ** rng.uniform(3.5, 5.5),
            dt=dt,
            device=device,
        )
        # Randomize rotational vs translational glue stiffness ratio for Track 7B w_rot training!
        if scene.glue_k_rot is not None:
            scene.glue_k_rot = scene.glue_k_rot * (10.0 ** rng.uniform(-1.5, 1.5))
    elif domain == "fracture_cantilever":
        scene, state = make_static_fracture_cantilever_scene(
            num_shards=rng.choice([8, 12, 16, 24, 32] if is_cuda else [6, 8, 12, 16]),
            side=rng.choice([0.1, 0.2, 0.5]),
            youngs_modulus=10.0 ** rng.uniform(6.0, 9.0),
            dt=1.0,
            device=device,
        )
    elif domain == "fluid_sph":
        fn = rng.choice([3, 4, 5] if is_cuda else [3, 4])
        scene, state = make_fluid_buoyancy_scene(
            nx=fn,
            ny=fn,
            nz=fn,
            fluid_kappa=10.0 ** rng.uniform(3.0, 4.3),
            fluid_visc=10.0 ** rng.uniform(-2.0, -0.5),
            rigid_mass=10.0 ** rng.uniform(-0.3, 1.0),
            with_rigid_ball=rng.random() < 0.75,
            dt=dt,
            device=device,
        )
    elif domain in ("fluid_brick", "fluid_brick_fsi"):
        bn = rng.choice([4, 5, 6] if is_cuda else [4, 5])
        scene, state = make_coarse_brick_fluid_fsi_scene(
            nx=bn,
            ny=bn,
            nz=bn,
            density_contrast=10.0 ** rng.uniform(0.0, 3.2),
            with_rubble=rng.random() < 0.8,
            with_fsi_solid=(domain == "fluid_brick_fsi"),
            open_top=rng.random() < 0.7,
            fsi_k=10.0 ** rng.uniform(2.0, 3.5),
            dt=dt,
            seed=rng.randint(0, 100_000),
            device=device,
        )
    elif domain == "multiphase_1000x":
        bn = rng.choice([4, 5, 6] if is_cuda else [4, 5])
        scene, state = make_multiphase_variable_density_scene(
            nx=bn,
            ny=bn,
            nz=bn,
            rho_heavy=10.0 ** rng.uniform(1.0, 3.3),
            rho_light=1.0,
            surface_tension=10.0 ** rng.uniform(-2.0, -0.3),
            open_top=rng.random() < 0.5,
            dt=dt,
            seed=rng.randint(0, 100_000),
            device=device,
        )
    elif domain == "mpm_elastoplastic":
        nx_m = rng.choice([4, 5, 6] if is_cuda else [3, 4])
        scene, state = make_mpm_elastoplastic_grid_scene(
            nx=nx_m,
            ny=3,
            nz=3,
            contrast=10.0 ** rng.uniform(1.5, 4.2),
            mu_base=10.0 ** rng.uniform(2.0, 3.3),
            dt=dt,
            seed=rng.randint(0, 100_000),
            device=device,
        )
    elif domain == "vibro_acoustic":
        bn = rng.choice([4, 5] if is_cuda else [4])
        scene, state = make_vibro_acoustic_scene(
            nx=bn,
            ny=bn,
            nz=bn,
            acoustic_mass=10.0 ** rng.uniform(0.5, 2.0),
            coupling_k=10.0 ** rng.uniform(2.0, 3.2),
            dt=dt,
            seed=rng.randint(0, 100_000),
            device=device,
        )
    else:  # coupled
        scene, state = make_coupled_multiphysics_scene(
            cloth_n=rng.choice([5, 6, 8] if is_cuda else [4, 6]),
            rigid_mass=10.0 ** rng.uniform(0.5, 2.5),
            port_k=10.0 ** rng.uniform(2.5, 4.5),
            dt=dt,
            device=device,
        )

    if rng.random() < 0.5 and domain not in (
        "fluid_sph",
        "fluid_brick",
        "fluid_brick_fsi",
        "multiphase_1000x",
        "vibro_acoustic",
    ):
        free = scene.free_mask & (
            ~(
                (scene.fiber_kind == FIBER_RIGID_ANG)
                | (scene.fiber_kind == FIBER_ROD_FRAME)
                | (scene.fiber_kind == FIBER_SCALAR_FIELD)
            )
        )
        kick = 0.03 * torch.randn_like(state.x) * free.unsqueeze(-1).to(state.x.dtype)
        scene.x_tilde = scene.x_tilde + kick

    graph = scene.build_sheaf_graph(state)
    hier = build_amg_hierarchy(
        graph,
        num_levels=num_levels,
        use_6dof_coarse=use_6dof_coarse,
        use_true_sheaf=use_true_sheaf,
        use_native_6dof_gauge=use_native_6dof_gauge,
        adaptive_levels=adaptive_levels,
        max_levels=max_levels,
        min_coarse_nodes=min_coarse_nodes,
        use_aniso_tensor_sheaf=use_aniso_tensor_sheaf,
        use_galerkin_coarse=use_galerkin_coarse,
    )
    return _PoolEntry(scene=scene, state=state, graph=graph, hierarchy=hier, age=0, domain=domain)


def _advance_scene_tick(
    entry: _PoolEntry,
    new_state: UnifiedState,
    num_levels: int,
    use_6dof_coarse: bool = True,
    use_true_sheaf: bool = True,
    use_native_6dof_gauge: bool = True,
    adaptive_levels: bool = True,
    max_levels: int = 8,
    min_coarse_nodes: int = 12,
    use_aniso_tensor_sheaf: bool = True,
    use_galerkin_coarse: bool = True,
) -> _PoolEntry:
    """Advance inertial prediction x_tilde (or scalar RHS) for persistent rollout continuity."""
    scene = entry.scene
    st = new_state.detach()
    dt = scene.dt
    is_ang = (scene.fiber_kind == FIBER_RIGID_ANG) | (scene.fiber_kind == FIBER_ROD_FRAME)
    is_sc = scene.fiber_kind == FIBER_SCALAR_FIELD
    lin_free = (scene.free_mask & (~is_ang) & (~is_sc)).unsqueeze(-1).to(st.x.dtype)

    v_lin = 0.98 * (st.x - st.x_prev) / dt
    scene.x_tilde = st.x + lin_free * (dt * v_lin + (dt * dt) * scene.gravity)
    scene.R_tilde = st.R.clone()

    if scene.scalar_rhs is not None and scene.scalar_nodes is not None:
        # Refresh scalar divergence/acoustic source smoothly so Grade-0 pool stays rich
        fresh_rhs = 0.7 * scene.scalar_rhs + 0.5 * torch.randn_like(scene.scalar_rhs)
        if scene.scalar_zero_mean:
            fresh_rhs = fresh_rhs - fresh_rhs.mean()
        scene.scalar_rhs = fresh_rhs

    next_st = UnifiedState(x=st.x.clone(), x_prev=st.x.clone(), R=st.R.clone(), R_prev=st.R.clone())
    graph = scene.build_sheaf_graph(next_st)
    hier = (
        refresh_amg_metrics(entry.hierarchy, graph)
        if entry.hierarchy.num_levels > 0
        else build_amg_hierarchy(
            graph,
            num_levels=num_levels,
            use_6dof_coarse=use_6dof_coarse,
            use_true_sheaf=use_true_sheaf,
            use_native_6dof_gauge=use_native_6dof_gauge,
            adaptive_levels=adaptive_levels,
            max_levels=max_levels,
            min_coarse_nodes=min_coarse_nodes,
            use_aniso_tensor_sheaf=use_aniso_tensor_sheaf,
            use_galerkin_coarse=use_galerkin_coarse,
        )
    )
    return _PoolEntry(
        scene=scene,
        state=next_st,
        graph=graph,
        hierarchy=hier,
        age=entry.age + 1,
        domain=entry.domain,
    )


class _SymmetricMatvecFn(torch.autograd.Function):
    """Exact zero-3rd-order-AD backprop through a constant symmetric matrix-free HVP `y = A v`.

    Because A = A^T is independent of solver weights theta, `dL/dv = A^T (dL/dy) = A (dL/dy)`,
    making unrolled differentiable PCG 100% exact without requiring 3rd-order energy derivatives!
    """

    @staticmethod
    def forward(ctx, v: Tensor, matvec_fn) -> Tensor:
        ctx.matvec_fn = matvec_fn
        with torch.enable_grad():
            return matvec_fn(v.detach()).detach()

    @staticmethod
    def backward(ctx, grad_out: Tensor) -> tuple[Tensor, None]:
        with torch.enable_grad():
            grad_v = ctx.matvec_fn(grad_out.detach()).detach()
        return grad_v, None


def _unrolled_pcg_spectral_loss(
    x_star: Tensor,
    b_pcg: Tensor,
    op: GeodeLinearOperator,
    hvp_whitened,
    max_iters: int,
) -> tuple[Optional[Tensor], Optional[Tensor], float]:
    """Run differentiable unrolled PCG on `A x* = b_pcg` and extract BOTH:
      1. Exact monotone A-norm PCG contraction: `0.5 * log(<x* - x_m, r_m> / <x*, b>) <= 0`.
      2. Unbiased A-symmetric Kantorovich + exact closed-form Lanczos-Kaporin spectral loss
         (zero extra HVPs and zero eigensolver calls!):
           - mu_1 = <r_0, P r_0> / <x*, b> = u^T M u  (unbiased mean eigenvalue of M = A^{1/2} P A^{1/2})
           - mu_2 = <p_0, A p_0> / <x*, b> = u^T M^2 u
           - L_kant = log(max(mu_2 / mu_1^2, 1)) >= 0           (scale-invariant dispersion)
           - L_kaporin = log(tr(T_m)/m) - logdet(T_m)/m >= 0    (exact scale-invariant Ritz spread
             via Saad CG-Lanczos LDL^T: tr(T_m) = sum(1/a_j) + sum(b_j/a_j), logdet(T_m) = -sum(log a_j))
           - L_scale = 0.15 * (log mu_1)^2                      (unbiased unit-scale anchor at mu_1 = 1)
    """
    e0_sq = (x_star * b_pcg).sum()
    if not torch.isfinite(e0_sq) or float(e0_sq.detach().item()) <= 1e-12:
        return None, None, 0.0

    e0_safe = e0_sq.detach().clamp_min(1e-12)
    x = torch.zeros_like(b_pcg)
    r = b_pcg
    z = op.apply_whitened(r)
    p = z
    rz = (r * z).sum()
    if not torch.isfinite(rz) or float(rz.detach().item()) <= 1e-18:
        return None, None, 0.0

    alphas: list[Tensor] = []
    betas: list[Tensor] = []
    mu1: Optional[Tensor] = None
    mu2: Optional[Tensor] = None

    for it in range(max_iters):
        ap = _SymmetricMatvecFn.apply(p, hvp_whitened)
        pap = (p * ap).sum()
        p_sq = float((p * p).sum().detach().item())
        pap_val = float(pap.detach().item())
        if not torch.isfinite(pap) or p_sq <= 1e-18 or (pap_val / max(p_sq, 1e-12)) <= 1e-8:
            break
        if it == 0:
            mu1 = (rz / e0_safe).clamp(1e-4, 1e4)
            mu2 = (pap / e0_safe).clamp(1e-8, 1e8)
        alpha = rz / pap.clamp_min(1e-12)
        if not torch.isfinite(alpha) or float(alpha.detach().item()) <= 1e-10:
            break
        alphas.append(alpha)
        x = x + alpha * p
        r = r - alpha * ap
        if it + 1 < max_iters:
            z_next = op.apply_whitened(r)
            rz_new = (r * z_next).sum()
            if not torch.isfinite(rz_new) or float(rz_new.detach().item()) <= 1e-20 * float(e0_safe.item()):
                break
            beta = rz_new / rz.clamp_min(1e-24)
            betas.append(beta)
            p = z_next + beta * p
            rz = rz_new

    m = len(alphas)
    if m == 0 or mu1 is None or mu2 is None:
        return None, None, 0.0

    eK_sq = ((x_star - x) * r).sum()
    if not torch.isfinite(eK_sq):
        return None, None, 0.0
    ratio = (eK_sq.clamp_min(0.0) + 1e-16 * e0_safe) / e0_safe
    loss_pcg = 0.5 * torch.log(ratio).clamp(-16.0, 0.5)

    # Scale-invariant Kantorovich dispersion + exact Lanczos-Kaporin Ritz spread + unbiased mu_1 anchor
    kant_ratio = (mu2 / (mu1 * mu1).clamp_min(1e-12)).clamp_min(1.0)
    loss_kant = torch.log(kant_ratio)
    loss_scale = 0.15 * (torch.log(mu1) ** 2)

    if m >= 2:
        inv_a = [1.0 / a.clamp(1e-5, 1e5) for a in alphas]
        tr_t = torch.stack(inv_a).sum()
        for j in range(m - 1):
            tr_t = tr_t + betas[j].clamp(0.0, 1e4) * inv_a[j]
        mean_theta = (tr_t / float(m)).clamp_min(1e-6)
        mean_log_theta = -torch.stack([torch.log(a.clamp(1e-5, 1e5)) for a in alphas]).mean()
        loss_kaporin = (torch.log(mean_theta) - mean_log_theta).clamp_min(0.0)
        spec_disp = 0.5 * (loss_kant + loss_kaporin)
    else:
        spec_disp = loss_kant

    loss_spectral = (spec_disp + loss_scale).clamp(0.0, 15.0)
    return loss_spectral, loss_pcg, float(loss_spectral.detach().item())


def _hutchinson_and_unrolled_pcg_loss(
    scene: UnifiedScene,
    st_eval: UnifiedState,
    graph: SheafGraph,
    hier: AmgHierarchy,
    op: GeodeLinearOperator,
    g_ref_tilde: Tensor,
    rng: random.Random,
    pcg_unroll_iters: int = 6,
    lambda_precond: float = 0.45,
    lambda_pcg: float = 0.55,
) -> tuple[Tensor, Tensor, float]:
    """Track 15 Spectral Operator-Fusion Loss:
    Unbiased A-Symmetric Kantorovich + Exact Lanczos-Kaporin + Exact A-Norm Monotone Unrolled PCG
    evaluated on BOTH a dedicated pure low-frequency 6-DOF coarse probe AND an exact 50/50 A-norm
    balanced dual-spectrum probe (eliminating high-frequency A-energy dominance on kappa=10^5+ scenes).
    """
    dtype = st_eval.x.dtype
    device = st_eval.x.device
    lane = stalk_lane_mask(graph.fiber_kind, graph.free_mask, dtype)
    zero = torch.zeros((), dtype=dtype, device=device)
    if not graph.free_mask.any() or (lambda_precond <= 0.0 and lambda_pcg <= 0.0):
        return zero, zero, 0.0

    lvl0 = hier.levels[0]
    st_det = st_eval.detach()
    with torch.enable_grad():
        dq_h = torch.zeros_like(st_det.x, requires_grad=True)
        E_h = scene.energy(st_det, dq_tangent=dq_h)
        (g_h,) = torch.autograd.grad(E_h, dq_h, create_graph=True)
        g_h = g_h * lane

        with torch.no_grad():
            g_ref_op = op.whiten_grad(g_h.detach())
        if op.gauge_map is not None and lvl0.fiber_kind is not None and lvl0.free_mask is not None:
            lane_op = stalk_lane_mask(
                lvl0.fiber_kind, lvl0.free_mask, dtype, dof_dim=lvl0.dof_dim, lane_free_mask=lvl0.lane_free_mask
            )
        else:
            lane_op = lane

        # Probe 1: high-frequency Gaussian + physical gradient direction on active stalk lanes
        z_gauss = torch.randn_like(g_ref_op) * lane_op
        z_gauss = z_gauss / torch.linalg.norm(z_gauss).clamp_min(1e-12)
        g_free = g_ref_op.detach() * lane_op
        g_n = torch.linalg.norm(g_free)
        if float(g_n.item()) > 1e-8:
            z_hi_raw = 0.75 * z_gauss + 0.25 * (g_free / g_n)
        else:
            z_hi_raw = z_gauss
        z_hi = z_hi_raw / torch.linalg.norm(z_hi_raw).clamp_min(1e-12)

        # Probe 2: PURE 6-DOF coarse-prolongated smooth mode (100% low-frequency supervision for RG/coarse!)
        has_coarse = hier.num_levels >= 2
        z_lo: Optional[Tensor] = None
        if has_coarse:
            c_lvl = rng.randint(1, hier.num_levels - 1)
            c_dim = hier.levels[c_lvl].dof_dim
            v_c = torch.randn((hier.levels[c_lvl].num_nodes, c_dim), dtype=dtype, device=device)
            if hier.levels[c_lvl].P_active is not None:
                v_c = torch.bmm(hier.levels[c_lvl].P_active, v_c.unsqueeze(-1)).squeeze(-1)
            for lv in range(c_lvl, 0, -1):
                v_c = prolongate_vec(v_c, hier.levels[lv])
            v_c = v_c * lane_op
            v_c_n = float(torch.linalg.norm(v_c).item())
            if v_c_n > 1e-10:
                z_lo = v_c / v_c_n

        def hvp_whitened(v_tilde: Tensor) -> Tensor:
            with torch.no_grad():
                v_phys = op.unwhiten_disp(v_tilde)
            (hv,) = torch.autograd.grad((g_h * v_phys).sum(), dq_h, retain_graph=True)
            hv_d = (hv * lane).detach()
            with torch.no_grad():
                return op.whiten_grad(hv_d) + GEODE_COARSEST_REG_FLOOR * v_tilde

        def _eval_probe(z_vec: Tensor) -> tuple[Optional[Tensor], float]:
            hz = hvp_whitened(z_vec.detach()).detach()
            if not torch.isfinite(hz).all():
                return None, 0.0
            rq = float((z_vec * hz).sum().item())
            hz_norm = float(torch.linalg.norm(hz).item())
            if rq <= 1e-9 or hz_norm > 500.0:
                return None, 0.0
            return hz, rq

        hz_hi, rq_hi = _eval_probe(z_hi)
        hz_lo, rq_lo = _eval_probe(z_lo) if z_lo is not None else (None, 0.0)

        n_steps_main = max(int(pcg_unroll_iters), 2)
        n_steps_lo = max(3, n_steps_main // 2)

        spec_terms: list[Tensor] = []
        pcg_terms: list[Tensor] = []
        spec_vals: list[float] = []

        if hz_hi is not None and hz_lo is not None and z_lo is not None:
            # Normalize BOTH probes to unit A-energy so low-freq & high-freq contribute 50/50 at ANY kappa!
            inv_s_hi = 1.0 / math.sqrt(rq_hi)
            inv_s_lo = 1.0 / math.sqrt(rq_lo)
            x_hi = (z_hi * inv_s_hi).detach()
            b_hi = (hz_hi * inv_s_hi).detach()
            x_lo = (z_lo * inv_s_lo).detach()
            b_lo = (hz_lo * inv_s_lo).detach()

            inv_r2 = 1.0 / math.sqrt(2.0)
            x_mix = (x_lo + x_hi) * inv_r2
            b_mix = (b_lo + b_hi) * inv_r2

            for x_p, b_p, k_steps in ((x_mix, b_mix, n_steps_main), (x_lo, b_lo, n_steps_lo)):
                ls, lp, sv = _unrolled_pcg_spectral_loss(x_p, b_p, op, hvp_whitened, k_steps)
                if ls is not None and lp is not None:
                    spec_terms.append(ls)
                    pcg_terms.append(lp)
                    spec_vals.append(sv)
        elif hz_lo is not None and z_lo is not None:
            inv_s_lo = 1.0 / math.sqrt(rq_lo)
            ls, lp, sv = _unrolled_pcg_spectral_loss(
                (z_lo * inv_s_lo).detach(), (hz_lo * inv_s_lo).detach(), op, hvp_whitened, n_steps_main
            )
            if ls is not None and lp is not None:
                spec_terms.append(ls)
                pcg_terms.append(lp)
                spec_vals.append(sv)
        elif hz_hi is not None:
            inv_s_hi = 1.0 / math.sqrt(rq_hi)
            ls, lp, sv = _unrolled_pcg_spectral_loss(
                (z_hi * inv_s_hi).detach(), (hz_hi * inv_s_hi).detach(), op, hvp_whitened, n_steps_main
            )
            if ls is not None and lp is not None:
                spec_terms.append(ls)
                pcg_terms.append(lp)
                spec_vals.append(sv)

        loss_spectral = (
            sum(spec_terms) / float(len(spec_terms)) if (spec_terms and lambda_precond > 0.0) else zero
        )
        loss_pcg = (
            sum(pcg_terms) / float(len(pcg_terms)) if (pcg_terms and lambda_pcg > 0.0) else zero
        )
        p_err_val = sum(spec_vals) / float(len(spec_vals)) if spec_vals else 0.0
        return loss_spectral, loss_pcg, p_err_val


def _saddle_schur_loss(
    solver: GeodeSolver,
    rng: random.Random,
    device: torch.device,
    pcg_unroll_iters: int = 3,
) -> Tensor:
    """Track 9 self-supervised Monolithic FSI Saddle-Point Schur loss."""
    bn = rng.choice([4, 5] if device.type == "cuda" else [4])
    prob = make_monolithic_fsi_saddle_scene(
        nx=bn,
        ny=bn,
        nz=bn,
        plate_n=3,
        rho_fluid=10.0 ** rng.uniform(0.5, 2.5),
        rho_solid=1.0,
        density_contrast=10.0 ** rng.uniform(0.0, 3.0),
        with_rubble=rng.random() < 0.7,
        seed=rng.randint(0, 100_000),
        device=device,
    )
    scfg = solver.cfg
    h_kw = dict(
        num_levels=scfg.num_levels,
        use_6dof_coarse=scfg.use_6dof_coarse,
        use_true_sheaf=scfg.use_true_sheaf,
        use_native_6dof_gauge=scfg.use_native_6dof_gauge,
        adaptive_levels=scfg.adaptive_levels,
        max_levels=scfg.max_levels,
        min_coarse_nodes=scfg.min_coarse_nodes,
        use_aniso_tensor_sheaf=scfg.use_aniso_tensor_sheaf,
        use_galerkin_coarse=scfg.use_galerkin_coarse,
    )
    p_hier = build_amg_hierarchy(prob.primal_graph, **h_kw)
    d_hier = build_amg_hierarchy(prob.dual_graph, **h_kw)
    saddle_op = solver.build_saddle_point_operator(
        prob.primal_graph,
        p_hier,
        None,
        prob.dual_graph,
        d_hier,
        None,
    )
    _, Du_inv, _, Ru_inv = prob.primal_graph.whiten_blocks()
    _, Dp_inv, _, Rp_inv = prob.dual_graph.whiten_blocks()
    gu_t = prob.primal_graph.whiten_grad(-prob.f_rhs, Du_inv, Ru_inv)
    gp_t = prob.dual_graph.whiten_grad(-prob.g_rhs, Dp_inv, Rp_inv)

    lh_u, lpcg_u, _ = _hutchinson_and_unrolled_pcg_loss(
        prob.primal_scene,
        prob.primal_state,
        prob.primal_graph,
        p_hier,
        saddle_op.op_A,
        gu_t,
        rng,
        pcg_unroll_iters=pcg_unroll_iters,
        lambda_precond=1.0,
        lambda_pcg=1.0,
    )
    lh_p, lpcg_p, _ = _hutchinson_and_unrolled_pcg_loss(
        prob.dual_scene,
        prob.dual_state,
        prob.dual_graph,
        d_hier,
        saddle_op.op_S,
        gp_t,
        rng,
        pcg_unroll_iters=pcg_unroll_iters,
        lambda_precond=1.0,
        lambda_pcg=1.0,
    )
    return 0.5 * (lh_u + lh_p) + 0.40 * (lpcg_u + lpcg_p)


def _sgs_flux_loss(
    solver: GeodeSolver,
    rng: random.Random,
    device: torch.device,
) -> Tensor:
    """Track 10 self-supervised Metriplectic (L, M, e_sgs) conservative flux SGS loss."""
    if solver.sgs_flux_head is None:
        return torch.zeros((), device=device)
    bn = rng.choice([4, 5, 6] if device.type == "cuda" else [4])
    if solver.cfg.use_metriplectic_sgs:
        u0, edges, e_sgs0, u_target, e_target = make_metriplectic_fluid_graph(
            nx=bn, ny=bn, nz=bn, voxel_size=0.20, dt=1.0 / 60.0, seed=rng.randint(0, 100_000), device=device
        )
        u_pred, e_pred, _ = solver.apply_metriplectic_sgs(
            u0, edges, dt=1.0 / 60.0, voxel_size=0.20, e_sgs=e_sgs0
        )
        du_ref = u_target - u0
        du_pred = u_pred - u0
        u_scale = (du_ref * du_ref).sum().clamp_min(1e-8)
        u_loss = ((du_pred - du_ref) ** 2).sum() / u_scale
        e_scale = (e_target * e_target).sum().clamp_min(1e-8)
        e_loss = ((e_pred - e_target) ** 2).sum() / e_scale
        return u_loss + 0.25 * e_loss

    u0, edges, u_target = make_coarse_fluid_velocity_graph(
        nx=bn, ny=bn, nz=bn, voxel_size=0.20, seed=rng.randint(0, 100_000), device=device
    )
    u_pred, _ = solver.apply_sgs_flux(u0, edges, dt=1.0 / 60.0, voxel_size=0.20)
    du_ref = u_target - u0
    du_pred = u_pred - u0
    scale = (du_ref * du_ref).sum().clamp_min(1e-8)
    return ((du_pred - du_ref) ** 2).sum() / scale


def _build_validation_suite(
    solver: GeodeSolver,
    device: torch.device,
) -> tuple[
    list[tuple[str, UnifiedScene, UnifiedState, SheafGraph, AmgHierarchy, Tensor, Tensor]],
    list[tuple[str, SaddlePointProblem, AmgHierarchy, AmgHierarchy, Tensor, Tensor, Tensor, Tensor]],
]:
    """Fixed deterministic multi-domain validation suite (pre-built graphs & AMG hierarchies)."""
    raw_pcg: list[tuple[str, UnifiedScene, UnifiedState]] = [
        (
            "cloth_100k",
            *make_cloth_scene(
                grid_n=8,
                layers=1,
                stiffness_mu=1.0e5,
                stiffness_lam=3.0e5,
                bending_k=0.5,
                with_sphere=False,
                device=device,
            ),
        ),
        ("bar_6dof", *make_3d_bending_bar_scene(nx=8, ny=2, nz=2, device=device)),
        ("cantilever_24", *make_static_fracture_cantilever_scene(num_shards=24, side=0.2, device=device)),
        (
            "shell_100k",
            *make_kirchhoff_bending_shell_scene(grid_n=8, stiffness_contrast=1.0e5, device=device),
        ),
        (
            "multiphase_1000x",
            *make_multiphase_variable_density_scene(nx=5, ny=5, nz=5, seed=77, device=device),
        ),
    ]
    pcg_cases: list[tuple[str, UnifiedScene, UnifiedState, SheafGraph, AmgHierarchy, Tensor, Tensor]] = []
    for name, sc, st in raw_pcg:
        with torch.enable_grad():
            _, g0 = sc.energy_and_grad(st)
        graph = sc.build_sheaf_graph(st)
        hier = _build_solver_hierarchy(solver, graph)
        lane = stalk_lane_mask(sc.fiber_kind, sc.free_mask, st.x.dtype)
        rhs = (-g0.detach()) * lane
        if graph.nullspace_zero_mean is not None and graph.nullspace_zero_mean.any():
            zm = graph.nullspace_zero_mean & graph.free_mask
            if zm.any():
                rhs = rhs.clone()
                rhs[zm, 0] = rhs[zm, 0] - rhs[zm, 0].mean()
        pcg_cases.append((name, sc, st.detach(), graph, hier, rhs.detach(), lane))

    prob = make_monolithic_fsi_saddle_scene(
        nx=4, ny=4, nz=4, plate_n=3, rho_fluid=100.0, rho_solid=1.0, seed=77, device=device
    )
    p_hier = _build_solver_hierarchy(solver, prob.primal_graph)
    d_hier = _build_solver_hierarchy(solver, prob.dual_graph)
    lane_u = prob.lane_u()
    lane_p = prob.lane_p()
    saddle_cases = [
        (
            "saddle_fsi_100x",
            prob,
            p_hier,
            d_hier,
            (prob.f_rhs * lane_u).detach(),
            (prob.g_rhs * lane_p).detach(),
            lane_u,
            lane_p,
        )
    ]
    return pcg_cases, saddle_cases


def _evaluate_validation_suite(
    solver: GeodeSolver,
    val_suite: tuple[
        list[tuple[str, UnifiedScene, UnifiedState, SheafGraph, AmgHierarchy, Tensor, Tensor]],
        list[tuple[str, SaddlePointProblem, AmgHierarchy, AmgHierarchy, Tensor, Tensor, Tensor, Tensor]],
    ],
) -> tuple[float, dict[str, int]]:
    """Return geometric mean GEODE Krylov iteration count across the fixed validation suite."""
    was_training = solver.training
    solver.eval()
    pcg_cases, saddle_cases = val_suite
    iters_map: dict[str, int] = {}
    log_sum = 0.0
    count = 0

    for name, sc, st, graph, hier, rhs, lane in pcg_cases:
        with torch.no_grad():
            op, _, _ = solver.build_operator(graph, hier)
        with torch.enable_grad():
            dq_h = torch.zeros_like(st.x, requires_grad=True)
            e_h = sc.energy(st, dq_tangent=dq_h)
            (g_h,) = torch.autograd.grad(e_h, dq_h, create_graph=True)
            g_h = g_h * lane

            def matvec(v: Tensor) -> Tensor:
                v_free = v.detach() * lane
                (hv,) = torch.autograd.grad((g_h * v_free).sum(), dq_h, retain_graph=True)
                return (hv * lane).detach() + 1e-6 * v_free

            def precond(r: Tensor) -> Tensor:
                with torch.no_grad():
                    return op.apply_physical(r)

            _, it_geo, _ = _pcg_solve(
                matvec, rhs, precond, sc.free_mask, max_iters=160, tol=1e-6, lane_mask=lane
            )
        it = max(int(it_geo), 1)
        iters_map[name] = it
        log_sum += math.log(float(it))
        count += 1

    for name, prob, p_hier, d_hier, rhs_u, rhs_p, lane_u, lane_p in saddle_cases:
        with torch.no_grad():
            saddle_op = solver.build_saddle_point_operator(
                prob.primal_graph, p_hier, -rhs_u, prob.dual_graph, d_hier, -rhs_p
            )

        def matvec_sad(u: Tensor, p: Tensor) -> tuple[Tensor, Tensor]:
            with torch.enable_grad():
                ku, kp = prob.matvec(u.detach(), p.detach())
                return ku.detach(), kp.detach()

        def precond_sad(ru: Tensor, rp: Tensor) -> tuple[Tensor, Tensor]:
            with torch.no_grad():
                zu, zp = saddle_op.apply_physical(ru, rp)
                return zu * lane_u, zp * lane_p

        _, _, it_geo, _ = _minres_solve(
            matvec_sad, rhs_u, rhs_p, precond_sad, max_iters=180, tol=1e-6
        )
        it = max(int(it_geo), 1)
        iters_map[name] = it
        log_sum += math.log(float(it))
        count += 1

    if was_training:
        solver.train()
    gmean = math.exp(log_sum / float(max(count, 1)))
    return gmean, iters_map


def train_geode(
    solver: GeodeSolver,
    cfg: Optional[TrainConfig] = None,
) -> dict[str, list[float]]:
    """Train GEODE 0002 unsupervised via Decoupled Spectral Operator-Fusion + 14-Domain Curriculum."""
    cfg = cfg or TrainConfig()
    device = torch.device(cfg.device)
    solver.to(device)
    solver.train()

    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)

    # Track 15: Separate gentle LR groups for RG gain (weight decay toward fixed point raw=0 -> gamma=1)
    # and coarsest regularization / fallback polynomial (no weight decay toward 0).
    rg_params = []
    reg_params = []
    base_params = []
    for pname, p in solver.named_parameters():
        if "rg_gain_mlp" in pname or "coarse_gain" in pname:
            rg_params.append(p)
        elif "coarsest_reg" in pname or "coarse_poly" in pname:
            reg_params.append(p)
        else:
            base_params.append(p)
    param_groups = [{"params": base_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay}]
    if rg_params:
        param_groups.append({"params": rg_params, "lr": cfg.lr * 0.5, "weight_decay": 1e-4})
    if reg_params:
        param_groups.append({"params": reg_params, "lr": cfg.lr * 0.25, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(param_groups)
    accum_steps = max(1, min(int(cfg.accum_steps), max(int(cfg.total_steps), 1)))
    num_opt_steps = max(1, math.ceil(cfg.total_steps / float(accum_steps)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_opt_steps, eta_min=cfg.min_lr
    )

    scfg = solver.cfg
    hier_kwargs = dict(
        use_6dof_coarse=scfg.use_6dof_coarse,
        use_true_sheaf=scfg.use_true_sheaf,
        use_native_6dof_gauge=scfg.use_native_6dof_gauge,
        adaptive_levels=scfg.adaptive_levels,
        max_levels=scfg.max_levels,
        min_coarse_nodes=scfg.min_coarse_nodes,
        use_aniso_tensor_sheaf=scfg.use_aniso_tensor_sheaf,
        use_galerkin_coarse=scfg.use_galerkin_coarse,
    )

    pool = [
        _sample_procedural_scene(0, rng, device, scfg.num_levels, **hier_kwargs)
        for _ in range(cfg.pool_size)
    ]

    history: dict[str, list[float]] = {
        "step": [],
        "loss": [],
        "rel_res": [],
        "energy_drop_ratio": [],
        "precond_err": [],
        "pcg_log_ratio": [],
        "saddle_loss": [],
        "sgs_loss": [],
        "val_step": [],
        "val_gmean_iters": [],
    }
    t0 = time.perf_counter()

    # Fixed deterministic validation suite guarantees trained Head-1 can NEVER regress below step-0 init!
    val_every = cfg.val_every
    if val_every == 0 and cfg.total_steps >= 100:
        val_every = max(50, cfg.total_steps // 10)
    val_suite = _build_validation_suite(solver, device) if val_every > 0 else None
    init_head1_state: Optional[dict[str, Tensor]] = None
    best_val_score = float("inf")
    best_state_dict: Optional[dict[str, Tensor]] = None
    if val_suite is not None:
        init_head1_state = {
            k: v.detach().cpu().clone() for k, v in solver.state_dict().items() if _is_head1_param(k)
        }
        best_val_score, val_map0 = _evaluate_validation_suite(solver, val_suite)
        history["val_step"].append(0.0)
        history["val_gmean_iters"].append(best_val_score)
        if cfg.log_every > 0:
            summary0 = " ".join(f"{k}={v}" for k, v in val_map0.items())
            print(f"[GEODE {GEODE_MODEL_VERSION} val  step    0] gmean={best_val_score:.2f} | {summary0}")

    optimizer.zero_grad(set_to_none=True)
    accum_count = 0

    for step in range(1, cfg.total_steps + 1):
        frac = step / max(cfg.total_steps, 1)
        stage = 0 if frac < 0.25 else (1 if frac < 0.55 else 2)

        idx = rng.randrange(len(pool))
        entry = pool[idx]
        if entry.age >= 10 or rng.random() < cfg.reset_prob:
            entry = _sample_procedural_scene(stage, rng, device, scfg.num_levels, **hier_kwargs)
            pool[idx] = entry

        scene = entry.scene
        graph = entry.graph
        hier = entry.hierarchy
        st = entry.state.clone()

        with torch.enable_grad():
            E0, g0 = scene.energy_and_grad(st, create_graph=False)
        D_sqrt0, D_inv_sqrt0, R6_sqrt0, R6_inv_sqrt0 = graph.whiten_blocks()
        g0_tilde = graph.whiten_grad(g0.detach(), D_inv_sqrt0, R6_inv_sqrt0)
        g0_w_sq = (g0_tilde * g0_tilde).sum().detach().clamp_min(1e-6)
        g0_w_norm = torch.sqrt(g0_w_sq)
        E0_val = E0.detach()

        step_state = GeodeStepState()
        cur_g = g0.detach()
        loss_energy = torch.zeros((), dtype=st.x.dtype, device=device)

        K = cfg.unroll_iters
        weights = [0.5 + 0.5 * (k + 1) / K for k in range(K)]
        w_sum = sum(weights)
        train_stage1 = scfg.use_momentum_head and solver.mom_enc is not None and solver.mom_head is not None

        valid_rollout = True
        st_precond: Optional[UnifiedState] = None
        graph_precond: Optional[SheafGraph] = None
        hier_precond: Optional[AmgHierarchy] = None
        best_precond_E = float(E0_val.item())
        for k in range(K):
            if k > 0:
                graph = scene.build_sheaf_graph(st.detach())
                hier = refresh_amg_metrics(hier, graph)
            st_before_k = st.detach()
            # Track 15: Always detach Head-1 P_theta(G) during nonlinear rollout so line-search-free
            # energy/residual updates train ONLY Stage-1 (mom_enc, mom_head, mem_gate, mem_cand)!
            dq_prop, _op_k, next_state = solver.propose_step(
                graph,
                hier,
                cur_g,
                state=step_state,
                iteration=k,
                use_momentum=train_stage1,
                detach_spd_op=True,
            )
            if k == 0:
                st_precond = st_before_k
                graph_precond = graph
                hier_precond = hier

            # Track 14: Scale-consistent whitened trust-region cap + physical safety guard
            dq_w = graph.whiten_disp(dq_prop, D_sqrt0, R6_sqrt0)
            dq_w_norm = torch.linalg.norm(dq_w).clamp_min(1e-12)
            trust_lim = (8.0 * g0_w_norm).clamp_min(1e-3)
            dq_tr = dq_prop * (trust_lim / torch.maximum(dq_w_norm, trust_lim))
            dq_norm = torch.linalg.norm(dq_tr, dim=-1, keepdim=True)
            dq_safe = dq_tr * (0.5 / dq_norm.clamp_min(0.5))
            if stage >= 1:
                dq_applied, _ = scene.planar_dat_filter(st, dq_safe)
            else:
                dq_applied = dq_safe

            st = scene.retract(st, dq_applied)
            E_k, g_k = scene.energy_and_grad(st, create_graph=(train_stage1 and k == K - 1))
            if not torch.isfinite(E_k) or not torch.isfinite(g_k).all():
                valid_rollout = False
                break
            e_k_float = float(E_k.detach().item())
            if k > 0 and e_k_float <= best_precond_E:
                best_precond_E = e_k_float
                st_precond = st_before_k
                graph_precond = graph
                hier_precond = hier

            # Smooth asinh energy scaling prevents +/-20 clipping variance from dominating gradients
            de_raw = ((E_k - E0_val) / g0_w_sq).clamp(-100.0, 100.0)
            loss_energy = loss_energy + (weights[k] / w_sum) * torch.asinh(de_raw)

            step_state = solver.record_applied_step(
                graph,
                GeodeStepState(
                    prev_g_tilde=next_state.prev_g_tilde.detach() if next_state.prev_g_tilde is not None else None,
                    prev_s1_tilde=next_state.prev_s1_tilde,
                    prev_s2_tilde=next_state.prev_s2_tilde,
                    prev_r_trunc_tilde=next_state.prev_r_trunc_tilde,
                    prev_trunc_ratio=next_state.prev_trunc_ratio,
                    # Keep short K-step GRU memory graph live so mem_gate & mem_cand actually train!
                    mem_levels=list(next_state.mem_levels) if train_stage1 else [],
                ),
                dq_prop.detach(),
                dq_applied.detach(),
                hierarchy=hier,
            )
            cur_g = g_k if (train_stage1 and k == K - 1) else g_k.detach()

        if not valid_rollout:
            pool[idx] = _sample_procedural_scene(stage, rng, device, scfg.num_levels, **hier_kwargs)
            continue

        gK_tilde = graph.whiten_grad(cur_g, D_inv_sqrt0, R6_inv_sqrt0)
        rel_res_sq = (gK_tilde * gK_tilde).sum() / g0_w_sq

        loss_precond = torch.zeros((), dtype=st.x.dtype, device=device)
        loss_pcg = torch.zeros((), dtype=st.x.dtype, device=device)
        precond_err_val = 0.0
        if (
            (cfg.lambda_precond > 0.0 or cfg.lambda_pcg > 0.0)
            and st_precond is not None
            and graph_precond is not None
            and hier_precond is not None
        ):
            # Build ONE live differentiable residual-free Head-1 operator on the best rollout state!
            op_precond, _, _ = solver.build_operator(graph_precond, hier_precond)
            loss_precond, loss_pcg, precond_err_val = _hutchinson_and_unrolled_pcg_loss(
                scene,
                st_precond,
                graph_precond,
                hier_precond,
                op_precond,
                g0_tilde,
                rng,
                pcg_unroll_iters=cfg.pcg_unroll_iters,
                lambda_precond=cfg.lambda_precond,
                lambda_pcg=cfg.lambda_pcg,
            )

        loss_saddle = torch.zeros((), dtype=st.x.dtype, device=device)
        if cfg.lambda_saddle > 0.0 and (step % 4 == 0):
            loss_saddle = _saddle_schur_loss(
                solver, rng, device, pcg_unroll_iters=min(cfg.pcg_unroll_iters, 4)
            ).to(st.x.dtype)

        loss_sgs = torch.zeros((), dtype=st.x.dtype, device=device)
        if cfg.lambda_sgs > 0.0 and solver.sgs_flux_head is not None and (step % 2 == 0):
            loss_sgs = _sgs_flux_loss(solver, rng, device).to(st.x.dtype)

        loss = (
            (loss_energy + cfg.lambda_res * torch.log1p(rel_res_sq) if train_stage1 else 0.0)
            + cfg.lambda_precond * loss_precond
            + cfg.lambda_pcg * loss_pcg
            + cfg.lambda_saddle * loss_saddle
            + cfg.lambda_sgs * loss_sgs
        )

        if torch.isfinite(loss) and float(rel_res_sq.detach().item()) < 1.0e4:
            if loss.requires_grad:
                (loss / float(accum_steps)).backward()
                accum_count += 1
                if accum_count >= accum_steps or step == cfg.total_steps:
                    torch.nn.utils.clip_grad_norm_(solver.parameters(), cfg.grad_clip)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    accum_count = 0

            if float(rel_res_sq.detach().item()) < 5.0:
                pool[idx] = _advance_scene_tick(entry, st, scfg.num_levels, **hier_kwargs)
            else:
                pool[idx] = _sample_procedural_scene(stage, rng, device, scfg.num_levels, **hier_kwargs)

            rel_res_val = math.sqrt(max(float(rel_res_sq.detach().item()), 0.0))
            drop_val = float(((E0_val - E_k.detach()) / g0_w_sq).item())
            pcg_val = float(loss_pcg.detach().item())
            sad_val = float(loss_saddle.detach().item())
            history["step"].append(float(step))
            history["loss"].append(float(loss.detach().item()))
            history["rel_res"].append(rel_res_val)
            history["energy_drop_ratio"].append(drop_val)
            history["precond_err"].append(precond_err_val)
            history["pcg_log_ratio"].append(pcg_val)
            history["saddle_loss"].append(sad_val)
            history["sgs_loss"].append(float(loss_sgs.detach().item()))

            if cfg.log_every > 0 and (step % cfg.log_every == 0 or step == 1 or step == cfg.total_steps):
                elapsed = time.perf_counter() - t0
                print(
                    f"[GEODE {GEODE_MODEL_VERSION} step {step:4d}/{cfg.total_steps} | stg {stage} | {entry.domain:17s}] "
                    f"loss={loss.item():+.4f} | rel_res={rel_res_val:.4f} | "
                    f"spec={precond_err_val:.3f} | pcgA={pcg_val:+.3f} | "
                    f"sad={sad_val:+.3f} | lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s"
                )
        else:
            pool[idx] = _sample_procedural_scene(stage, rng, device, scfg.num_levels, **hier_kwargs)

        if val_suite is not None and step % val_every == 0 and step < cfg.total_steps:
            val_score, val_map = _evaluate_validation_suite(solver, val_suite)
            history["val_step"].append(float(step))
            history["val_gmean_iters"].append(val_score)
            improved = val_score < best_val_score
            if improved:
                best_val_score = val_score
                best_state_dict = {k: v.detach().cpu().clone() for k, v in solver.state_dict().items()}
            if cfg.log_every > 0:
                tag = " *BEST*" if improved else ""
                summary = " ".join(f"{k}={v}" for k, v in val_map.items())
                print(
                    f"[GEODE {GEODE_MODEL_VERSION} val  step {step:4d}] "
                    f"gmean={val_score:.2f} (best={best_val_score:.2f}){tag} | {summary}"
                )

    if accum_count > 0:
        torch.nn.utils.clip_grad_norm_(solver.parameters(), cfg.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    if val_suite is not None:
        val_score, val_map = _evaluate_validation_suite(solver, val_suite)
        history["val_step"].append(float(cfg.total_steps))
        history["val_gmean_iters"].append(val_score)
        improved = val_score < best_val_score
        if improved:
            best_val_score = val_score
            best_state_dict = {k: v.detach().cpu().clone() for k, v in solver.state_dict().items()}
        if cfg.log_every > 0:
            tag = " *BEST*" if improved else ""
            summary = " ".join(f"{k}={v}" for k, v in val_map.items())
            print(
                f"[GEODE {GEODE_MODEL_VERSION} val  step {cfg.total_steps:4d}] "
                f"gmean={val_score:.2f} (best={best_val_score:.2f}){tag} | {summary}"
            )

    if best_state_dict is not None:
        solver.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})
    elif init_head1_state is not None:
        # Never allow Head-1 to regress below step-0 init while preserving trained Stage-1 & SGS heads.
        cur_sd = solver.state_dict()
        for k, v in init_head1_state.items():
            cur_sd[k] = v.to(device)
        solver.load_state_dict(cur_sd)

    solver.eval()
    return history


def train_vanilla_nedo(
    model: VanillaNedoBaseline,
    cfg: Optional[TrainConfig] = None,
) -> dict[str, list[float]]:
    """Train VanillaNedoBaseline on the EXACT same 4D procedural curriculum for fair comparison."""
    cfg = cfg or TrainConfig()
    device = torch.device(cfg.device)
    model.to(device)
    model.train()

    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.total_steps, 1), eta_min=cfg.min_lr
    )
    flat_kw = dict(use_6dof_coarse=False, use_true_sheaf=False, use_native_6dof_gauge=False, adaptive_levels=False)
    pool = [_sample_procedural_scene(0, rng, device, 1, **flat_kw) for _ in range(cfg.pool_size)]
    history: dict[str, list[float]] = {"step": [], "loss": [], "rel_res": []}

    for step in range(1, cfg.total_steps + 1):
        frac = step / max(cfg.total_steps, 1)
        stage = 0 if frac < 0.25 else (1 if frac < 0.55 else 2)
        idx = rng.randrange(len(pool))
        entry = pool[idx]
        if entry.age >= 10 or rng.random() < cfg.reset_prob:
            entry = _sample_procedural_scene(stage, rng, device, 1, **flat_kw)
            pool[idx] = entry

        scene, graph, st = entry.scene, entry.graph, entry.state.clone()
        E0, g0 = scene.energy_and_grad(st, create_graph=False)
        _, D_inv_sqrt0, _, R6_inv_sqrt0 = graph.whiten_blocks()
        g0_tilde = graph.whiten_grad(g0.detach(), D_inv_sqrt0, R6_inv_sqrt0)
        g0_w_sq = (g0_tilde * g0_tilde).sum().detach().clamp_min(1e-6)
        E0_val = E0.detach()

        optimizer.zero_grad(set_to_none=True)
        g_hist: list[Tensor] = []
        dq_hist: list[Tensor] = []
        cur_g = g0.detach()
        loss_e = torch.zeros((), dtype=st.x.dtype, device=device)
        K = cfg.unroll_iters
        valid = True
        for k in range(K):
            dq = model.propose_step(graph, cur_g, g_hist, dq_hist)
            dq_norm = torch.linalg.norm(dq, dim=-1, keepdim=True)
            dq_safe = dq * (0.5 / dq_norm.clamp_min(0.5))
            dq_app = scene.planar_dat_filter(st, dq_safe)[0] if stage >= 1 else dq_safe
            st = scene.retract(st, dq_app)
            E_k, g_k = scene.energy_and_grad(st, create_graph=(k == K - 1))
            if not torch.isfinite(E_k) or not torch.isfinite(g_k).all():
                valid = False
                break
            loss_e = loss_e + ((E_k - E0_val) / g0_w_sq) / K
            g_hist.append(cur_g.detach())
            dq_hist.append(dq_app.detach())
            cur_g = g_k if k == K - 1 else g_k.detach()

        if not valid:
            pool[idx] = _sample_procedural_scene(stage, rng, device, 1, **flat_kw)
            continue

        gK_tilde = graph.whiten_grad(cur_g, D_inv_sqrt0, R6_inv_sqrt0)
        rel_res_sq = (gK_tilde * gK_tilde).sum() / g0_w_sq
        loss = loss_e + cfg.lambda_res * torch.log1p(rel_res_sq)
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            pool[idx] = _advance_scene_tick(entry, st, 1, **flat_kw)
            history["step"].append(float(step))
            history["loss"].append(float(loss.detach().item()))
            history["rel_res"].append(math.sqrt(max(float(rel_res_sq.detach().item()), 0.0)))

    model.eval()
    return history
