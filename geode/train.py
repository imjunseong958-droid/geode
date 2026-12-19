"""Self-supervised Operator-Fusion Trainer for GEODE 3.0 (100% Procedural, Zero External Data).

Trains GEODE 3.0 unsupervised directly on exact 4D variational incremental potentials E(q)
across the complete 14-domain unified multiphysics curriculum:
    - Stage A: Anisotropic cloth, 3D tet FEM, 4x4x16 bending bars, Kirchhoff-Love bending shells,
               1D Cosserat rods, Grade-0 8^3 coarse-brick fluid Poisson, and curved 1000:1
               Variable-Density Multiphase + CSF capillary jumps (Phase B).
    - Stage B: Multi-layer colliding cloth (Planar-DAT r_trunc), implicit SPH fluid+buoyancy,
               Cross-Grade FSI, 4D Vibro-Acoustic cavities, and Implicit MPM/FLIP Elasto-Plastic
               grids with Drucker-Prager / J2 softened shear bands (Phase B).
    - Stage C: Full 4D unified mix adding Native 6-DOF SE(3) rigid towers + Timoshenko glue bonds
               + Dirac ports + Monolithic Added-Mass FSI Saddle-Point Schur systems (Track 9).

Multi-Objective Operator-Fusion Loss:
    1. Dimensionless incremental-potential descent: (E(q^k) - E(q^0)) / ||D^{-1/2} g_0||^2
    2. Final whitened residual: log(1 + ||D^{-1/2} g^K||^2 / ||D^{-1/2} g^0||^2)
    3. Dual-spectrum 6-DOF Hutchinson inverse-Hessian matching: ||P_theta H_tilde z - z||^2
    4. Differentiable Unrolled PCG Loss (K_pcg = 4): minimizes log(||r_{K_pcg}|| / ||r_0||)
    5. Track 9 Monolithic FSI Saddle-Point Schur Loss: trains shared weights on BOTH primal A
       and added-mass Schur complement S_hat = C + diag(B D_A^{-1} B^T)!
    6. Track 10 Metriplectic SGS Loss: supervises all 3 channels (L=-L^T gyroscopic vortex tilting,
       M>=0 Smagorinsky forward cascade, and energy-budgeted backscatter into/from e_sgs).
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from geode.baselines import VanillaNedoBaseline
from geode.model import GeodeLinearOperator, GeodeSolver, GeodeStepState
from geode.physics import (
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


@dataclass
class TrainConfig:
    total_steps: int = 600
    unroll_iters: int = 5
    pcg_unroll_iters: int = 5  # Track 4/14 differentiable Exact A-Norm unrolled PCG steps
    accum_steps: int = 4  # Track 14 multi-domain mini-batch gradient accumulation
    lr: float = 2.0e-3
    min_lr: float = 1.0e-4
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    lambda_res: float = 0.30  # Final whitened residual norm
    lambda_precond: float = 0.45  # Scale-invariant dual-spectrum 6-DOF Hutchinson matching
    lambda_pcg: float = 0.45  # Track 14 exact monotone A-norm unrolled PCG convergence loss
    lambda_saddle: float = 0.25  # Track 9 Monolithic FSI Saddle-Point Schur preconditioning loss
    lambda_sgs: float = 0.30  # Track 10 Metriplectic (L, M, e_sgs) conservative flux loss
    pool_size: int = 32
    reset_prob: float = 0.14
    log_every: int = 25
    seed: int = 42
    device: str = "cpu"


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


def _hutchinson_and_unrolled_pcg_loss(
    scene: UnifiedScene,
    st_eval: UnifiedState,
    graph: SheafGraph,
    hier: AmgHierarchy,
    op: GeodeLinearOperator,
    g_ref_tilde: Tensor,
    rng: random.Random,
    pcg_unroll_iters: int = 5,
    lambda_precond: float = 0.45,
    lambda_pcg: float = 0.45,
) -> tuple[Tensor, Tensor, float]:
    """Track 14 Operator-Fusion Loss: Optimal-Scale 6-DOF Hutchinson + Exact A-Norm Monotone PCG.

    1. Optimal-Scale Dual-Spectrum Hutchinson probes (`z1` high-freq, `z2` 6-DOF coarse smooth):
       Minimizes `log1p(||alpha* P_theta H_tilde z - z||^2) + 0.15 * log(alpha*)^2`, prioritizing
       eigenvalue clustering / condition-number reduction while keeping scale calibrated near 1.0.
    2. Exact A-Norm Monotone Differentiable Unrolled PCG (`K_pcg` steps):
       Sets `b = H_tilde z_pcg` (exact solution `x* = z_pcg`, zero extra HVPs!) and minimizes the
       EXACT Krylov A-energy error:
           L_pcg = 0.5 * log( (<z_pcg - x_K, r_K>_+ + eps * e0) / (e0 + eps) ) <= 0,
       where `e0 = <z_pcg, b>`. Strictly monotone decreasing at every PCG iteration (zero +1.0
       Euclidean residual spikes and zero premature aborts on ill-conditioned meshes!).
    """
    dtype = st_eval.x.dtype
    device = st_eval.x.device
    lane = stalk_lane_mask(graph.fiber_kind, graph.free_mask, dtype)
    zero = torch.zeros((), dtype=dtype, device=device)
    if not graph.free_mask.any():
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

        # Probe 1: high-frequency Gaussian on active stalk lanes
        z_hi = torch.randn_like(g_ref_op) * lane_op
        z1 = z_hi / torch.linalg.norm(z_hi).clamp_min(1e-12)

        # Probe 2: 6-DOF coarse-prolongated smooth mode (directly supervises rigid/bending modes!)
        if hier.num_levels >= 2:
            c_lvl = rng.randint(1, hier.num_levels - 1)
            c_dim = hier.levels[c_lvl].dof_dim
            v_c = torch.randn((hier.levels[c_lvl].num_nodes, c_dim), dtype=dtype, device=device)
            if hier.levels[c_lvl].P_active is not None:
                v_c = torch.bmm(hier.levels[c_lvl].P_active, v_c.unsqueeze(-1)).squeeze(-1)
            for lv in range(c_lvl, 0, -1):
                v_c = prolongate_vec(v_c, hier.levels[lv])
            v_c = v_c * lane_op
            z_smooth = v_c / torch.linalg.norm(v_c).clamp_min(1e-12)
        else:
            z_smooth = z1

        g_free = g_ref_op.detach() * lane_op
        g_n = torch.linalg.norm(g_free)
        if float(g_n.item()) > 1e-8:
            z2_raw = 0.70 * z_smooth + 0.30 * (g_free / g_n)
        else:
            z2_raw = z_smooth
        z2 = z2_raw / torch.linalg.norm(z2_raw).clamp_min(1e-12)

        def hvp_whitened(v_tilde: Tensor) -> Tensor:
            with torch.no_grad():
                v_phys = op.unwhiten_disp(v_tilde)
            (hv,) = torch.autograd.grad((g_h * v_phys).sum(), dq_h, retain_graph=True)
            hv_d = (hv * lane).detach()
            with torch.no_grad():
                return op.whiten_grad(hv_d) + 1e-8 * v_tilde

        # 1. Scale-invariant optimal-scale dual-spectrum Hutchinson loss (reuse hz_1, hz_2 for PCG!)
        loss_hutch = zero
        raw_errs: list[float] = []
        hz_list: list[Optional[Tensor]] = [None, None]
        spd_flags = [False, False]
        terms: list[Tensor] = []

        for k_idx, z_k in enumerate((z1, z2)):
            hz_k = hvp_whitened(z_k.detach()).detach()
            if not torch.isfinite(hz_k).all():
                continue
            rq = float((z_k * hz_k).sum().item())
            hz_norm = float(torch.linalg.norm(hz_k).item())
            if rq <= 1e-8 or hz_norm > 500.0:
                continue
            hz_list[k_idx] = hz_k
            spd_flags[k_idx] = True
            if lambda_precond > 0.0:
                p_hz = op.apply_whitened(hz_k)
                p_sq = (p_hz * p_hz).sum().clamp_min(1e-12)
                pz = (p_hz * z_k).sum()
                alpha_opt = (pz / p_sq).clamp(0.1, 10.0)
                err_opt = alpha_opt * p_hz - z_k
                err_sq = (err_opt * err_opt).sum()
                scale_anchor = 0.15 * (torch.log(alpha_opt) ** 2)
                if torch.isfinite(err_sq):
                    terms.append(torch.log1p(err_sq) + scale_anchor)
                    raw_err_unscaled = ((p_hz - z_k) ** 2).sum().detach().item()
                    raw_errs.append(math.sqrt(max(float(raw_err_unscaled), 0.0)))
        if terms:
            loss_hutch = sum(terms) / float(len(terms))

        # 2. Track 14 Exact A-Norm Monotone Unrolled PCG Loss: b = H_tilde x* => x* known exactly!
        loss_pcg = zero
        if lambda_pcg > 0.0 and pcg_unroll_iters > 0 and (spd_flags[0] or spd_flags[1]):
            if spd_flags[0] and spd_flags[1] and hz_list[0] is not None and hz_list[1] is not None:
                # Mixed smooth + high-frequency exact solution vector (optimizes full spectrum at once!)
                w_s, w_h = 0.70, 0.30
                x_star = (w_s * z2 + w_h * z1).detach()
                b_pcg = (w_s * hz_list[1] + w_h * hz_list[0]).detach()
            elif spd_flags[1] and hz_list[1] is not None:
                x_star = z2.detach()
                b_pcg = hz_list[1].detach()
            else:
                assert hz_list[0] is not None
                x_star = z1.detach()
                b_pcg = hz_list[0].detach()

            e0_sq = (x_star * b_pcg).sum()
            if torch.isfinite(e0_sq) and float(e0_sq.detach().item()) > 1e-10:
                x = torch.zeros_like(b_pcg)
                r = b_pcg
                z = op.apply_whitened(r)
                p = z
                rz = (r * z).sum()
                steps_done = 0
                for _ in range(pcg_unroll_iters):
                    ap = _SymmetricMatvecFn.apply(p, hvp_whitened)
                    pap = (p * ap).sum()
                    p_sq = float((p * p).sum().detach().item())
                    pap_val = float(pap.detach().item())
                    if (
                        not torch.isfinite(pap)
                        or p_sq <= 1e-18
                        or (pap_val / max(p_sq, 1e-12)) <= 1e-8
                    ):
                        break
                    alpha = rz / pap.clamp_min(1e-12)
                    x = x + alpha * p
                    r = r - alpha * ap
                    steps_done += 1
                    z = op.apply_whitened(r)
                    rz_new = (r * z).sum()
                    if not torch.isfinite(rz_new) or float(rz_new.detach().item()) <= 1e-20:
                        break
                    beta = rz_new / rz.clamp_min(1e-20)
                    p = z + beta * p
                    rz = rz_new
                if steps_done > 0:
                    # Exact A-energy error: <x* - x_K, H(x* - x_K)> = <x* - x_K, r_K> >= 0 (strictly monotone!)
                    eK_sq = ((x_star - x) * r).sum()
                    if torch.isfinite(eK_sq):
                        e0_safe = e0_sq.clamp_min(1e-10)
                        ratio = (eK_sq.clamp_min(0.0) + 1e-10 * e0_safe) / e0_safe
                        loss_pcg = 0.5 * torch.log(ratio).clamp(-10.0, 0.5)

    p_err_val = sum(raw_errs) / float(len(raw_errs)) if raw_errs else 0.0
    return loss_hutch, loss_pcg, p_err_val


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


def train_geode(
    solver: GeodeSolver,
    cfg: Optional[TrainConfig] = None,
) -> dict[str, list[float]]:
    """Train GEODE 0001 unsupervised via Exact A-Norm Operator-Fusion + 14-Domain Multiphysics Curriculum."""
    cfg = cfg or TrainConfig()
    device = torch.device(cfg.device)
    solver.to(device)
    solver.train()

    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)

    mg_params = []
    base_params = []
    for pname, p in solver.named_parameters():
        if (
            "coarse_gain" in pname
            or "coarse_poly" in pname
            or "rg_gain_mlp" in pname
            or "coarsest_reg" in pname
        ):
            mg_params.append(p)
        else:
            base_params.append(p)
    param_groups = [{"params": base_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay}]
    if mg_params:
        param_groups.append({"params": mg_params, "lr": cfg.lr * 2.0, "weight_decay": 0.0})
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
    }
    t0 = time.perf_counter()
    ema_loss: Optional[float] = None
    best_ema_loss = float("inf")
    best_state_dict: Optional[dict[str, Tensor]] = None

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

        valid_rollout = True
        st_precond: Optional[UnifiedState] = None
        graph_precond: Optional[SheafGraph] = None
        hier_precond: Optional[AmgHierarchy] = None
        op_precond: Optional[GeodeLinearOperator] = None
        best_precond_E = float(E0_val.item())
        for k in range(K):
            if k > 0:
                graph = scene.build_sheaf_graph(st.detach())
                hier = refresh_amg_metrics(hier, graph)
            st_before_k = st.detach()
            dq_prop, op_k, next_state = solver.propose_step(
                graph, hier, cur_g, state=step_state, iteration=k, use_momentum=scfg.use_momentum_head
            )
            if k == 0:
                st_precond = st_before_k
                graph_precond = graph
                hier_precond = hier
                op_precond = op_k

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
            E_k, g_k = scene.energy_and_grad(st, create_graph=(k == K - 1))
            if not torch.isfinite(E_k) or not torch.isfinite(g_k).all():
                valid_rollout = False
                break
            e_k_float = float(E_k.detach().item())
            if k > 0 and e_k_float <= best_precond_E:
                best_precond_E = e_k_float
                st_precond = st_before_k
                graph_precond = graph
                hier_precond = hier
                op_precond = op_k

            de_norm = ((E_k - E0_val) / g0_w_sq).clamp(-20.0, 20.0)
            loss_energy = loss_energy + (weights[k] / w_sum) * de_norm

            step_state = solver.record_applied_step(
                graph,
                GeodeStepState(
                    prev_g_tilde=next_state.prev_g_tilde.detach() if next_state.prev_g_tilde is not None else None,
                    prev_s1_tilde=next_state.prev_s1_tilde,
                    prev_s2_tilde=next_state.prev_s2_tilde,
                    prev_r_trunc_tilde=next_state.prev_r_trunc_tilde,
                    prev_trunc_ratio=next_state.prev_trunc_ratio,
                    mem_levels=[m.detach() if m is not None else None for m in next_state.mem_levels],
                ),
                dq_prop.detach(),
                dq_applied.detach(),
                hierarchy=hier,
            )
            cur_g = g_k if k == K - 1 else g_k.detach()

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
            and op_precond is not None
        ):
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
            loss_energy
            + cfg.lambda_res * torch.log1p(rel_res_sq)
            + cfg.lambda_precond * loss_precond
            + cfg.lambda_pcg * loss_pcg
            + cfg.lambda_saddle * loss_saddle
            + cfg.lambda_sgs * loss_sgs
        )

        if torch.isfinite(loss) and float(rel_res_sq.detach().item()) < 1.0e4:
            (loss / float(accum_steps)).backward()
            accum_count += 1
            if accum_count >= accum_steps or step == cfg.total_steps:
                torch.nn.utils.clip_grad_norm_(solver.parameters(), cfg.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0

            loss_scalar = float(loss.detach().item())
            ema_loss = loss_scalar if ema_loss is None else (0.95 * ema_loss + 0.05 * loss_scalar)
            if cfg.total_steps >= 100 and step >= int(0.55 * cfg.total_steps) and ema_loss < best_ema_loss:
                best_ema_loss = ema_loss
                best_state_dict = {k: v.detach().cpu().clone() for k, v in solver.state_dict().items()}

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
                    f"[GEODE 0001 step {step:4d}/{cfg.total_steps} | stg {stage} | {entry.domain:17s}] "
                    f"loss={loss.item():+.4f} | rel_res={rel_res_val:.4f} | "
                    f"p_err={precond_err_val:.3f} | pcgA={pcg_val:+.3f} | "
                    f"sad={sad_val:+.3f} | lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s"
                )
        else:
            pool[idx] = _sample_procedural_scene(stage, rng, device, scfg.num_levels, **hier_kwargs)

    if accum_count > 0:
        torch.nn.utils.clip_grad_norm_(solver.parameters(), cfg.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    if best_state_dict is not None:
        solver.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})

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
