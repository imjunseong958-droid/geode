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
import os
import random
import tempfile
import time
from dataclasses import dataclass, replace
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor

from geode.baselines import (
    VanillaNedoBaseline,
    _build_solver_hierarchy,
    _minres_solve,
    _pcg_solve,
    solve_geode,
)
from geode.model import GeodeConfig, GeodeLinearOperator, GeodeSolver, GeodeStepState, set_compiled_kernels
from geode.physics import (
    MergedSceneBatch,
    SaddlePointProblem,
    UnifiedScene,
    UnifiedState,
    make_3d_bending_bar_scene,
    make_cayley_dirac_hybrid_port_scene,
    make_cloth_scene,
    make_coarse_brick_fluid_fsi_scene,
    make_coarse_fluid_velocity_graph,
    make_cosserat_rod_scene,
    make_coupled_multiphysics_scene,
    make_fluid_buoyancy_scene,
    make_kirchhoff_bending_shell_scene,
    make_mesh_sss_scene,
    make_metriplectic_clumping_fluid_graph,
    make_metriplectic_fluid_graph,
    make_monolithic_fsi_saddle_scene,
    make_mpm_elastoplastic_grid_scene,
    make_multiphase_variable_density_scene,
    make_multiroom_acoustic_diffusion_scene,
    make_radiative_vef_cloud_scene,
    make_rhd_p1_vef_saddle_scene,
    make_rigid_stack_and_fracture_scene,
    make_static_fracture_cantilever_scene,
    make_surface_radiosity_dsa_scene,
    make_tet_softbody_scene,
    make_vibro_acoustic_scene,
    merge_scenes_batch,
)
from geode.sheaf import (
    FIBER_RIGID_ANG,
    FIBER_ROD_FRAME,
    FIBER_SCALAR_FIELD,
    AmgHierarchy,
    SheafEdgeBatch,
    SheafGraph,
    build_amg_hierarchy,
    hierarchy_batch_signature,
    merge_amg_hierarchies,
    merge_sheaf_graphs,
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
    pcg_num_probes: int = 2  # Multi-RHS probes per Super-Graph (use 12 on CUDA for 6x cuBLAS density + 6x lower variance)
    accum_steps: int = 4  # Track 14 multi-domain mini-batch gradient accumulation
    batch_size: int = 1  # Disjoint-Union Super-Graph scenes per step (use 48 on Kaggle T4 with Nano)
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
    saddle_pool_size: int = 8  # Persistent Track 9 Saddle-Point pool (avoids rebuilding 2 scenes + 2 AMGs every 4 steps)
    saddle_batch_size: int = 1  # Batched Track 9/20 Saddle-Point problems per Super-Graph step (use 12 on CUDA)
    sgs_batch_size: int = 1  # Batched Track 10/19 Metriplectic SGS 3D cubes per step (use 32 on CUDA)
    reset_prob: float = 0.14
    max_scene_age: int = 10  # Max ticks before recycling a persistent pool scene (use 28 with pool=512 on CUDA)
    defer_pool_refresh: bool = False  # Defer non-gauge pool AMG metric refreshes and fuse them on the next Super-Graph batch
    rollout_refresh_every: int = 0  # 0 = freeze Head-1 operator across short K-step Stage-1 rollout (matches P-LBFGS)
    val_precompute_hessians: bool = True  # Precompute exact FP64 validation Hessians once (20x faster val, zero AD)
    compile_operator: bool = False  # Enable torch.compile(dynamic=True) on CUDA V-cycle sheaf/smoother kernels
    head1_ema_decay: float = 0.985  # Exponential moving average decay for Head-1 SPD weights (0.0 disables EMA)
    ddp_enabled: bool = True  # Auto-sync gradients & validation across ranks when torch.distributed is initialized
    log_every: int = 25
    val_every: int = 0  # 0 = auto (every max(50, total_steps//10) when total_steps >= 100; off for <100)
    seed: int = 42
    device: str = "cpu"

    @classmethod
    def nano_research(
        cls,
        *,
        total_steps: int = 800,
        device: str = "cuda",
        world_size: int = 1,
        seed: int = 42,
        log_every: int = 25,
        val_every: int = 0,
    ) -> "TrainConfig":
        """High-throughput Nano research preset tuned to saturate Kaggle Tesla T4 (single or 2-GPU DDP)."""
        is_cuda = str(device).startswith("cuda")
        return cls(
            total_steps=total_steps,
            unroll_iters=5,
            pcg_unroll_iters=6,
            pcg_num_probes=12 if is_cuda else 4,
            accum_steps=2,
            batch_size=48 if is_cuda else 4,
            lr=3.2e-3 if world_size >= 2 else 2.8e-3,
            min_lr=1.0e-4,
            weight_decay=1e-5,
            grad_clip=1.0,
            pool_size=512 if is_cuda else 32,
            saddle_pool_size=40 if is_cuda else 8,
            saddle_batch_size=12 if is_cuda else 2,
            sgs_batch_size=32 if is_cuda else 4,
            reset_prob=0.025 if is_cuda else 0.10,
            max_scene_age=28 if is_cuda else 10,
            defer_pool_refresh=is_cuda,
            rollout_refresh_every=0,
            val_precompute_hessians=True,
            compile_operator=False,
            head1_ema_decay=0.985,
            ddp_enabled=True,
            log_every=log_every,
            val_every=val_every,
            seed=seed,
            device=device,
        )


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


def _snapshot_head1_state(solver: GeodeSolver) -> dict[str, Tensor]:
    """Capture ONLY Head-1 SPD preconditioner parameters on CPU (never rewinds Stage-1 or SGS heads)."""
    return {k: v.detach().cpu().clone() for k, v in solver.state_dict().items() if _is_head1_param(k)}


def _restore_head1_state(solver: GeodeSolver, head1_state: dict[str, Tensor], device: torch.device) -> None:
    """Restore ONLY Head-1 SPD parameters while preserving final cosine-annealed Stage-1 & SGS heads."""
    cur_sd = solver.state_dict()
    for k, v in head1_state.items():
        if k in cur_sd:
            cur_sd[k] = v.to(device)
    solver.load_state_dict(cur_sd)


_STAGE1_PARAM_PREFIXES = (
    "mom_enc.",
    "mom_head.",
    "mem_gate.",
    "mem_cand.",
)


def _is_stage1_param(name: str) -> bool:
    return name.startswith(_STAGE1_PARAM_PREFIXES)


def _snapshot_stage1_state(solver: GeodeSolver) -> dict[str, Tensor]:
    """Capture ONLY Stage-1 momentum/GRU parameters on CPU."""
    return {k: v.detach().cpu().clone() for k, v in solver.state_dict().items() if _is_stage1_param(k)}


def _restore_stage1_state(solver: GeodeSolver, stage1_state: dict[str, Tensor], device: torch.device) -> None:
    """Restore ONLY Stage-1 momentum/GRU parameters while preserving Head-1 SPD & SGS heads."""
    cur_sd = solver.state_dict()
    for k, v in stage1_state.items():
        if k in cur_sd:
            cur_sd[k] = v.to(device)
    solver.load_state_dict(cur_sd)


def _scene_ebe_key(scene: UnifiedScene) -> tuple[bool, bool]:
    """Classify EBE cuBLAS compatibility `(has_fluid, has_extra_contact)` so SPH/IPC scenes never poison EBE buckets."""
    has_fluid = scene.fluid_nodes is not None and scene.fluid_nodes.numel() > 0
    has_extra_contact = bool(scene.contacts.use_ipc_log_barrier) and (
        bool(scene.contacts.planes)
        or bool(scene.contacts.spheres)
        or (scene.rigid_pairs is not None and scene.rigid_radius is not None and scene.rigid_pairs.shape[0] > 1)
        or (scene.contacts.vt_pairs is not None and scene.contacts.vt_pairs.numel() > 0)
    )
    return (has_fluid, has_extra_contact)


def _entry_batch_signature(entry: "_PoolEntry") -> tuple:
    """Combined hierarchy + EBE compatibility signature for Super-Graph batch bucketing."""
    return (hierarchy_batch_signature(entry.hierarchy), _scene_ebe_key(entry.scene))


class _Head1Ema:
    """Shadow exponential moving average strictly over Head-1 SPD preconditioner weights."""

    def __init__(self, solver: GeodeSolver, decay: float) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: dict[str, Tensor] = {
            k: p.detach().clone()
            for k, p in solver.named_parameters()
            if _is_head1_param(k)
        }

    @torch.no_grad()
    def update(self, solver: GeodeSolver) -> None:
        if self.decay <= 0.0:
            return
        self.num_updates += 1
        d = min(self.decay, (1.0 + float(self.num_updates)) / (5.0 + float(self.num_updates)))
        one_m_d = 1.0 - d
        for k, p in solver.named_parameters():
            s = self.shadow.get(k)
            if s is not None:
                s.mul_(d).add_(p.detach(), alpha=one_m_d)

    def evaluate_best(
        self,
        solver: GeodeSolver,
        val_suite,
        ddp_rank: int = 0,
        ddp_world_size: int = 1,
    ) -> tuple[float, dict[str, int], bool, dict[str, Tensor]]:
        """Evaluate raw Head-1 and (if active) EMA Head-1, returning the better score & Head-1 CPU state."""
        raw_score, raw_map = _evaluate_validation_suite(
            solver, val_suite, ddp_rank=ddp_rank, ddp_world_size=ddp_world_size
        )
        if self.decay <= 0.0 or self.num_updates <= 0:
            return raw_score, raw_map, False, _snapshot_head1_state(solver)

        saved: dict[str, Tensor] = {}
        with torch.no_grad():
            for k, p in solver.named_parameters():
                s = self.shadow.get(k)
                if s is not None:
                    saved[k] = p.detach().clone()
                    p.copy_(s)
        try:
            ema_score, ema_map = _evaluate_validation_suite(
                solver, val_suite, ddp_rank=ddp_rank, ddp_world_size=ddp_world_size
            )
            ema_state = _snapshot_head1_state(solver) if ema_score < raw_score else None
        finally:
            with torch.no_grad():
                for k, p in solver.named_parameters():
                    orig = saved.get(k)
                    if orig is not None:
                        p.copy_(orig)
        if ema_state is not None:
            return ema_score, ema_map, True, ema_state
        return raw_score, raw_map, False, _snapshot_head1_state(solver)


@dataclass
class _PoolEntry:
    scene: UnifiedScene
    state: UnifiedState
    graph: SheafGraph
    hierarchy: AmgHierarchy
    age: int = 0
    domain: str = "cloth"
    metrics_dirty: bool = False


@dataclass
class _SaddlePoolEntry:
    problem: SaddlePointProblem
    primal_hier: AmgHierarchy
    dual_hier: AmgHierarchy
    gu_t: Tensor
    gp_t: Tensor
    age: int = 0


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
                "radiative_vef",
                "mesh_sss",
                "surface_radiosity_dsa",
                "acoustic_multiroom",
                "cayley_dirac_hybrid",
            ],
            weights=[0.15, 0.12, 0.09, 0.09, 0.08, 0.08, 0.08, 0.08, 0.06, 0.06, 0.05, 0.06],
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
                "radiative_vef",
                "mesh_sss",
                "surface_radiosity_dsa",
                "acoustic_multiroom",
                "cayley_dirac_hybrid",
            ],
            weights=[0.08, 0.06, 0.06, 0.06, 0.06, 0.05, 0.07, 0.06, 0.06, 0.06, 0.06, 0.05, 0.07, 0.05, 0.05, 0.05, 0.05],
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
                "radiative_vef",
                "mesh_sss",
                "surface_radiosity_dsa",
                "acoustic_multiroom",
                "cayley_dirac_hybrid",
            ],
            weights=[0.06, 0.05, 0.05, 0.05, 0.05, 0.05, 0.06, 0.06, 0.06, 0.04, 0.05, 0.06, 0.05, 0.05, 0.06, 0.05, 0.05, 0.05, 0.05],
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
    elif domain == "radiative_vef":
        bn = rng.choice([5, 6] if is_cuda else [4, 5])
        scene, state = make_radiative_vef_cloud_scene(
            nx=bn,
            ny=bn,
            nz=bn,
            optical_contrast=10.0 ** rng.uniform(2.0, 6.0),
            albedo=1.0 - 10.0 ** rng.uniform(-4.0, -0.5),
            eddington_chi=rng.uniform(0.34, 0.92),
            absorption_regime=10.0 ** rng.uniform(-2.0, 2.0),
            clumping_beta=rng.uniform(0.0, 1.8) if rng.random() < 0.65 else 0.0,
            use_phi_cell=True,
            dt=dt,
            seed=rng.randint(0, 100_000),
            device=device,
        )
    elif domain == "mesh_sss":
        nu = rng.choice([12, 16, 20] if is_cuda else [10, 12])
        nv = rng.choice([8, 10] if is_cuda else [6, 8])
        scene, state = make_mesh_sss_scene(
            nu=nu,
            nv=nv,
            mfp_base=10.0 ** rng.uniform(-1.8, -0.4),
            mfp_contrast=10.0 ** rng.uniform(0.5, 2.0),
            aspect_stretch=rng.uniform(1.0, 4.0),
            dt=dt,
            seed=rng.randint(0, 100_000),
            device=device,
        )
    elif domain == "surface_radiosity_dsa":
        gn = rng.choice([4, 5, 6] if is_cuda else [4, 5])
        scene, state = make_surface_radiosity_dsa_scene(
            grid_n=gn,
            albedo_lit=rng.uniform(0.55, 0.91),
            albedo_dark=rng.uniform(0.45, 0.88),
            dt=dt,
            seed=rng.randint(0, 100_000),
            device=device,
        )
    elif domain == "acoustic_multiroom":
        nx_a = rng.choice([6, 8] if is_cuda else [6])
        nyz_a = rng.choice([4, 5] if is_cuda else [4])
        alpha_a = rng.uniform(0.03, 0.45)
        alpha_b = rng.uniform(0.015, 0.12) if rng.random() < 0.6 else alpha_a
        pole_s = rng.choice([0.0, 0.0, 2.0, 10.0, 40.0])
        scene, state = make_multiroom_acoustic_diffusion_scene(
            nx=nx_a,
            ny=nyz_a,
            nz=nyz_a,
            wall_transmission=10.0 ** rng.uniform(-4.0, -1.5),
            air_absorption=10.0 ** rng.uniform(-3.0, -1.0),
            wall_absorption=alpha_a,
            room_b_wall_absorption=alpha_b,
            laplace_pole_s=pole_s,
            dt=dt,
            seed=rng.randint(0, 100_000),
            device=device,
        )
    elif domain == "cayley_dirac_hybrid":
        nx_c = rng.choice([6, 8] if is_cuda else [6])
        nyz_c = rng.choice([4, 5] if is_cuda else [4])
        scene, state = make_cayley_dirac_hybrid_port_scene(
            nx=nx_c,
            ny=nyz_c,
            nz=nyz_c,
            void_sigma_t=10.0 ** rng.uniform(-3.0, -1.5),
            cloud_sigma_t=10.0 ** rng.uniform(1.0, 2.3),
            cloud_albedo=rng.uniform(0.88, 0.995),
            clumping_beta=rng.uniform(0.0, 1.8),
            portal_trans=rng.uniform(0.35, 0.92),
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
        "radiative_vef",
        "mesh_sss",
        "surface_radiosity_dsa",
        "acoustic_multiroom",
        "cayley_dirac_hybrid",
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
    defer_refresh: bool = False,
) -> _PoolEntry:
    """Advance inertial prediction x_tilde (or scalar RHS) for persistent rollout continuity.

    When `defer_refresh=True` on non-gauge scenes, skips per-scene `refresh_amg_metrics` (which
    triggers CPU LAPACK roundtrips for small N <= 512) and flags `metrics_dirty=True` so the next
    Super-Graph batch refreshes all dirty scenes in ONE fused GPU Brent-Luk Jacobi pass.
    """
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
    metrics_dirty = False
    # Pure Grade-0 quadratic scalar scenes have state-independent D_phys & edges -> reuse exact graph/AMG!
    if scene.is_pure_scalar_quadratic() and entry.hierarchy.num_levels > 0:
        graph = entry.graph
        hier = entry.hierarchy
    elif defer_refresh and entry.hierarchy.num_levels > 0 and entry.hierarchy.gauge_map is None:
        graph = scene.build_sheaf_graph(next_st)
        hier = entry.hierarchy
        metrics_dirty = True
    else:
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
        metrics_dirty=metrics_dirty,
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
    step_limits: Optional[tuple[int, ...]] = None,
    return_float: bool = True,
    batch_graph_id: Optional[Tensor] = None,
    num_graphs: int = 1,
) -> tuple[Optional[Tensor], Optional[Tensor], float | Tensor]:
    """Run differentiable unrolled PCG on `A x* = b_pcg` (2D `(N, d)`, 3D Multi-RHS `(N, d, K)`,
    or Disjoint-Union Super-Graph `(N_tot, d, K)` with `batch_graph_id`) and extract BOTH:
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
    if max_iters <= 0:
        return None, None, 0.0

    dtype = b_pcg.dtype
    device = b_pcg.device
    is_3d = b_pcg.ndim == 3
    K = int(b_pcg.shape[2]) if is_3d else 0
    is_batched = (batch_graph_id is not None) and (num_graphs > 1)
    B = int(num_graphs) if is_batched else 1
    if is_batched:
        s_shape: tuple[int, ...] = (B, K) if is_3d else (B,)
    else:
        s_shape = (K,) if is_3d else ()
    zero_s = torch.zeros(s_shape, dtype=dtype, device=device)
    one_s = torch.ones(s_shape, dtype=dtype, device=device)
    zero_vec = torch.zeros_like(b_pcg)
    limits_t: Optional[Tensor] = None
    if is_3d:
        lims = step_limits if step_limits is not None else (max_iters,) * K
        limits_t = torch.tensor(lims, dtype=torch.long, device=device)
        if is_batched:
            limits_t = limits_t.unsqueeze(0)

    def _dot(u: Tensor, v: Tensor) -> Tensor:
        if is_batched:
            assert batch_graph_id is not None
            per_node = (u * v).sum(dim=1)
            out = torch.zeros(s_shape, dtype=per_node.dtype, device=device)
            return out.index_add(0, batch_graph_id, per_node)
        return (u * v).sum(dim=(0, 1))

    def _bcast(s: Tensor) -> Tensor:
        if is_batched:
            assert batch_graph_id is not None
            return s[batch_graph_id].unsqueeze(1)
        return s.view(1, 1, K) if is_3d else s

    e0_sq = _dot(x_star, b_pcg)
    e0_ok = torch.isfinite(e0_sq) & (e0_sq > 1e-12)
    e0_safe = torch.nan_to_num(e0_sq.detach(), nan=1.0, posinf=1.0, neginf=1.0).clamp_min(1e-12)

    x = torch.zeros_like(b_pcg)
    r = b_pcg
    z = op.apply_whitened(r)
    p = z
    rz = _dot(r, z)
    active = e0_ok & torch.isfinite(rz) & (rz > 1e-18)

    alphas: list[Tensor] = []
    alpha_ok: list[Tensor] = []
    betas: list[Tensor] = []
    beta_ok: list[Tensor] = []
    mu1: Tensor = one_s
    mu2: Tensor = one_s

    for it in range(max_iters):
        ap = _SymmetricMatvecFn.apply(p, hvp_whitened)
        pap = _dot(p, ap)
        p_sq = _dot(p, p)
        pap_clean = torch.nan_to_num(pap, nan=1.0, posinf=1.0, neginf=1.0)
        p_sq_clean = torch.nan_to_num(p_sq, nan=0.0, posinf=0.0, neginf=0.0)
        step_ok = (
            active
            & torch.isfinite(pap)
            & (p_sq_clean > 1e-18)
            & ((pap_clean / p_sq_clean.clamp_min(1e-12)) > 1e-8)
        )
        if limits_t is not None:
            step_ok = step_ok & (it < limits_t)
        if it == 0:
            rz_clean = torch.nan_to_num(rz, nan=1.0, posinf=1.0, neginf=1.0)
            mu1 = (rz_clean / e0_safe).clamp(1e-4, 1e4)
            mu2 = (pap_clean / e0_safe).clamp(1e-8, 1e8)
        alpha_raw = rz / pap_clean.clamp_min(1e-12)
        alpha_clean = torch.nan_to_num(alpha_raw, nan=0.0, posinf=0.0, neginf=0.0)
        step_ok = step_ok & torch.isfinite(alpha_raw) & (alpha_clean > 1e-10)
        alpha = torch.where(step_ok, alpha_clean, zero_s)

        alphas.append(alpha)
        alpha_ok.append(step_ok)
        alpha_b = _bcast(alpha)
        x = x + alpha_b * p
        r = r - alpha_b * ap
        if it + 1 < max_iters:
            z_next = op.apply_whitened(r)
            rz_new = _dot(r, z_next)
            rz_new_clean = torch.nan_to_num(rz_new, nan=0.0, posinf=0.0, neginf=0.0)
            next_ok = step_ok & torch.isfinite(rz_new) & (rz_new_clean > 1e-20 * e0_safe)
            if limits_t is not None:
                next_ok = next_ok & ((it + 1) < limits_t)
            beta = torch.where(next_ok, rz_new_clean / rz.clamp_min(1e-24), zero_s)
            betas.append(beta)
            beta_ok.append(next_ok)
            p = torch.where(_bcast(next_ok), z_next + _bcast(beta) * p, zero_vec)
            rz = torch.where(next_ok, rz_new_clean, rz)
            active = next_ok

    if not alphas:
        return None, None, 0.0

    eK_sq = _dot(x_star - x, r)
    eK_clean = torch.nan_to_num(eK_sq, nan=0.0, posinf=0.0, neginf=0.0)
    valid_all = alpha_ok[0] & torch.isfinite(eK_sq)

    ratio = (eK_clean.clamp_min(0.0) + 1e-16 * e0_safe) / e0_safe
    loss_pcg_raw = 0.5 * torch.log(ratio).clamp(-16.0, 0.5)

    # Scale-invariant Kantorovich dispersion + exact Lanczos-Kaporin Ritz spread + strong unbiased mu_1 anchor
    kant_ratio = (mu2 / (mu1 * mu1).clamp_min(1e-12)).clamp_min(1.0)
    loss_kant = torch.log(kant_ratio)
    loss_scale = 0.50 * (torch.log(mu1) ** 2)

    m_t = torch.stack(alpha_ok, dim=0).to(dtype).sum(dim=0)
    inv_a = [torch.where(ok, 1.0 / a.clamp(1e-5, 1e5), zero_s) for a, ok in zip(alphas, alpha_ok)]
    log_a = [torch.where(ok, torch.log(a.clamp(1e-5, 1e5)), zero_s) for a, ok in zip(alphas, alpha_ok)]
    tr_t = torch.stack(inv_a, dim=0).sum(dim=0)
    for j in range(len(betas)):
        term_ok = beta_ok[j] & alpha_ok[j + 1]
        tr_t = tr_t + torch.where(term_ok, betas[j].clamp(0.0, 1e4) * inv_a[j], zero_s)
    mean_theta = (tr_t / m_t.clamp_min(1.0)).clamp_min(1e-6)
    mean_log_theta = -torch.stack(log_a, dim=0).sum(dim=0) / m_t.clamp_min(1.0)
    loss_kaporin = (torch.log(mean_theta) - mean_log_theta).clamp_min(0.0)
    spec_disp = torch.where(m_t >= 2.0, 0.5 * (loss_kant + loss_kaporin), loss_kant)

    loss_spectral_raw = (spec_disp + loss_scale).clamp(0.0, 15.0)
    loss_spectral = torch.where(valid_all, loss_spectral_raw, zero_s)
    loss_pcg = torch.where(valid_all, loss_pcg_raw, zero_s)
    if is_batched:
        if is_3d:
            n_val_g = valid_all.to(dtype).sum(dim=1).clamp_min(1.0)
            g_ok = valid_all.any(dim=1).to(dtype)
            n_g_ok = g_ok.sum().clamp_min(1.0)
            loss_spectral = ((loss_spectral.sum(dim=1) / n_val_g) * g_ok).sum() / n_g_ok
            loss_pcg = ((loss_pcg.sum(dim=1) / n_val_g) * g_ok).sum() / n_g_ok
        else:
            n_g_ok = valid_all.to(dtype).sum().clamp_min(1.0)
            loss_spectral = loss_spectral.sum() / n_g_ok
            loss_pcg = loss_pcg.sum() / n_g_ok
    elif is_3d:
        n_valid = valid_all.to(dtype).sum().clamp_min(1.0)
        loss_spectral = loss_spectral.sum() / n_valid
        loss_pcg = loss_pcg.sum() / n_valid
    spec_report: float | Tensor = (
        float(loss_spectral.detach().item()) if return_float else loss_spectral.detach()
    )
    return loss_spectral, loss_pcg, spec_report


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
    return_float: bool = True,
) -> tuple[Tensor, Tensor, float | Tensor]:
    """Track 15 Spectral Operator-Fusion Loss (Fused Multi-RHS K=2, Zero Host Syncs):
    Unbiased A-Symmetric Kantorovich + Exact Lanczos-Kaporin + Exact A-Norm Monotone Unrolled PCG
    evaluated simultaneously on BOTH a dedicated pure low-frequency 6-DOF coarse probe AND an exact
    50/50 A-norm balanced dual-spectrum probe in a single batched HVP + Multi-RHS V-cycle pass.
    """
    dtype = st_eval.x.dtype
    device = st_eval.x.device
    lane = scene.lane_mask(dtype)
    zero = torch.zeros((), dtype=dtype, device=device)
    if lambda_precond <= 0.0 and lambda_pcg <= 0.0:
        return zero, zero, (0.0 if return_float else zero)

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
        z_hi_raw = torch.where(
            g_n > 1e-8, 0.75 * z_gauss + 0.25 * (g_free / g_n.clamp_min(1e-12)), z_gauss
        )
        z_hi_n = torch.linalg.norm(z_hi_raw)
        z_hi = torch.where(z_hi_n > 1e-12, z_hi_raw / z_hi_n.clamp_min(1e-12), torch.zeros_like(z_hi_raw))

        # Probe 2: PURE 6-DOF coarse-prolongated smooth mode (100% low-frequency supervision for RG/coarse!)
        has_coarse = hier.num_levels >= 2
        z_lo: Optional[Tensor] = None
        lo_nz: Optional[Tensor] = None
        if has_coarse:
            c_lvl = rng.randint(1, hier.num_levels - 1)
            c_dim = hier.levels[c_lvl].dof_dim
            v_c = torch.randn((hier.levels[c_lvl].num_nodes, c_dim), dtype=dtype, device=device)
            if hier.levels[c_lvl].P_active is not None:
                v_c = torch.bmm(hier.levels[c_lvl].P_active, v_c.unsqueeze(-1)).squeeze(-1)
            for lv in range(c_lvl, 0, -1):
                v_c = prolongate_vec(v_c, hier.levels[lv])
            v_c = v_c * lane_op
            v_c_n = torch.linalg.norm(v_c)
            lo_nz = v_c_n > 1e-10
            z_lo = torch.where(lo_nz, v_c / v_c_n.clamp_min(1e-12), torch.zeros_like(v_c))

        def hvp_whitened(v_tilde: Tensor) -> Tensor:
            if v_tilde.ndim == 3:
                with torch.no_grad():
                    v_phys = op.unwhiten_disp(v_tilde)
                v_batched = v_phys.permute(2, 0, 1).contiguous()
                (hv_b,) = torch.autograd.grad(
                    g_h,
                    dq_h,
                    grad_outputs=v_batched,
                    retain_graph=True,
                    is_grads_batched=True,
                )
                hv_d = (hv_b.permute(1, 2, 0) * lane.unsqueeze(-1)).detach()
                with torch.no_grad():
                    return op.whiten_grad(hv_d) + GEODE_COARSEST_REG_FLOOR * v_tilde
            with torch.no_grad():
                v_phys = op.unwhiten_disp(v_tilde)
            (hv,) = torch.autograd.grad((g_h * v_phys).sum(), dq_h, retain_graph=True)
            hv_d = (hv * lane).detach()
            with torch.no_grad():
                return op.whiten_grad(hv_d) + GEODE_COARSEST_REG_FLOOR * v_tilde

        n_steps_main = max(int(pcg_unroll_iters), 2)
        n_steps_lo = max(3, n_steps_main // 2)
        zero_v = torch.zeros_like(z_hi)

        if z_lo is not None and lo_nz is not None:
            # Evaluate BOTH initial probes in ONE batched HVP call (zero host syncs!)
            Z_init = torch.stack([z_hi, z_lo], dim=-1).detach()
            HZ_init = hvp_whitened(Z_init).detach()
            rq = (Z_init * HZ_init).sum(dim=(0, 1))
            hz_n = torch.linalg.norm(HZ_init.reshape(-1, 2), dim=0)
            p_ok = torch.isfinite(rq) & torch.isfinite(hz_n) & (rq > 1e-9) & (hz_n <= 500.0)
            hi_ok = p_ok[0] & (z_hi_n > 1e-12)
            lo_ok = p_ok[1] & lo_nz
            both_ok = hi_ok & lo_ok

            inv_s = torch.where(p_ok, torch.rsqrt(rq.clamp_min(1e-12)), torch.zeros_like(rq))
            x_hi = z_hi.detach() * inv_s[0]
            b_hi = HZ_init[:, :, 0] * inv_s[0]
            x_lo = z_lo.detach() * inv_s[1]
            b_lo = HZ_init[:, :, 1] * inv_s[1]

            inv_r2 = 1.0 / math.sqrt(2.0)
            x_mix = (x_lo + x_hi) * inv_r2
            b_mix = (b_lo + b_hi) * inv_r2

            x_p0 = torch.where(both_ok, x_mix, torch.where(lo_ok, x_lo, torch.where(hi_ok, x_hi, zero_v)))
            b_p0 = torch.where(both_ok, b_mix, torch.where(lo_ok, b_lo, torch.where(hi_ok, b_hi, zero_v)))
            x_p1 = torch.where(both_ok, x_lo, zero_v)
            b_p1 = torch.where(both_ok, b_lo, zero_v)

            ls, lp, sv = _unrolled_pcg_spectral_loss(
                torch.stack([x_p0, x_p1], dim=-1),
                torch.stack([b_p0, b_p1], dim=-1),
                op,
                hvp_whitened,
                max_iters=n_steps_main,
                step_limits=(n_steps_main, n_steps_lo),
                return_float=return_float,
            )
        else:
            hz_hi = hvp_whitened(z_hi.detach()).detach()
            rq_hi = (z_hi * hz_hi).sum()
            hz_hi_n = torch.linalg.norm(hz_hi)
            hi_ok = (
                (z_hi_n > 1e-12)
                & torch.isfinite(rq_hi)
                & torch.isfinite(hz_hi_n)
                & (rq_hi > 1e-9)
                & (hz_hi_n <= 500.0)
            )
            inv_s_hi = torch.where(hi_ok, torch.rsqrt(rq_hi.clamp_min(1e-12)), zero)
            ls, lp, sv = _unrolled_pcg_spectral_loss(
                torch.where(hi_ok, z_hi.detach() * inv_s_hi, zero_v),
                torch.where(hi_ok, hz_hi * inv_s_hi, zero_v),
                op,
                hvp_whitened,
                max_iters=n_steps_main,
                return_float=return_float,
            )

        loss_spectral = ls if (ls is not None and lambda_precond > 0.0) else zero
        loss_pcg = lp if (lp is not None and lambda_pcg > 0.0) else zero
        p_err_out: float | Tensor = sv if (ls is not None) else (0.0 if return_float else zero)
        return loss_spectral, loss_pcg, p_err_out


@dataclass
class _SuperGraphSpectralContext:
    """Solver-independent Disjoint-Union Super-Graph spectral/PCG context (shared across tiers)."""

    super_graph: SheafGraph
    super_hier: AmgHierarchy
    X_batch: Tensor
    B_batch: Tensor
    hvp_whitened: object
    step_limits: Optional[tuple[int, ...]]
    num_graphs: int
    batch_graph_id: Optional[Tensor]


def _prepare_supergraph_spectral_context(
    items: list[tuple[UnifiedScene, UnifiedState, SheafGraph, AmgHierarchy]],
    rng: random.Random,
    pcg_unroll_iters: int = 6,
    pre_merged: Optional[tuple[SheafGraph, AmgHierarchy]] = None,
    num_probes: int = 2,
) -> _SuperGraphSpectralContext:
    """Prepare ONE fused Disjoint-Union Super-Graph + Multi-RHS (`K = num_probes`) probes for B scenes.

    When `num_probes > 2` (e.g. `K = 8` on Kaggle T4), draws `K // 2` A-norm balanced dual-spectrum
    probes + `K // 2` pure coarse-prolongated probes cycling across EVERY AMG coarse level `1..L-1`
    in ONE batched 3D HVP + Multi-RHS V-cycle pass (4x cuBLAS arithmetic intensity, 4x lower variance,
    zero extra kernel launches!).
    """
    B = len(items)
    assert B >= 1
    if B == 1:
        super_g, super_h = items[0][2], items[0][3]
    elif pre_merged is not None:
        super_g, super_h = pre_merged
    else:
        super_g, super_h = merge_amg_hierarchies([it[2] for it in items], [it[3] for it in items])

    lvl0 = super_h.levels[0]
    dtype = items[0][1].x.dtype
    device = items[0][1].x.device
    gid = lvl0.batch_graph_id if B > 1 else None
    gm = super_h.gauge_map

    if gm is not None:
        assert lvl0.D_inv_sqrt is not None
        D_inv0 = lvl0.D_inv_sqrt

        def _whiten_grad(r_phys: Tensor) -> Tensor:
            r_g = gm.pack_force(r_phys)
            if r_g.ndim == 3:
                return torch.bmm(D_inv0, r_g)
            return torch.bmm(D_inv0, r_g.unsqueeze(-1)).squeeze(-1)

        def _unwhiten_disp(z_tilde: Tensor) -> Tensor:
            z_g = torch.bmm(D_inv0, z_tilde) if z_tilde.ndim == 3 else torch.bmm(D_inv0, z_tilde.unsqueeze(-1)).squeeze(-1)
            return gm.unpack_disp(z_g)
    else:
        _, D_inv0, _, R6_inv0 = super_g.whiten_blocks()

        def _whiten_grad(r_phys: Tensor) -> Tensor:
            return super_g.whiten_grad(r_phys, D_inv0, R6_inv0)

        def _unwhiten_disp(z_tilde: Tensor) -> Tensor:
            return super_g.unwhiten_disp(z_tilde, D_inv0, R6_inv0)

    if B == 1 and items[0][0].is_pure_scalar_quadratic():
        sc0, st0 = items[0][0], items[0][1].detach()
        lane_all = sc0.lane_mask(dtype)
        with torch.no_grad():
            _, g_all = sc0._scalar_energy_and_grad(st0)
        hvp_phys_single = sc0.build_cached_hvp(st0)

        def hvp_whitened(v_tilde: Tensor) -> Tensor:
            with torch.no_grad():
                v_phys = _unwhiten_disp(v_tilde)
                hv_all = hvp_phys_single(v_phys)
                return _whiten_grad(hv_all) + GEODE_COARSEST_REG_FLOOR * v_tilde
    else:
        # Fused Disjoint-Union Super-Scene HVP (for both B == 1 nonlinear and B > 1 buckets):
        # uses 5-op analytical sparse matvec for pure scalar buckets, 1-shot EBE exact block-diagonal
        # Hessian + cuBLAS bmm for nonlinear scenes, or fused batched AD fallback!
        merged_batch = merge_scenes_batch([it[0] for it in items], [it[1].detach() for it in items])
        g_all, hvp_phys_batch = merged_batch.build_batched_hvp_and_grad(merged_batch.merged_state)
        lane_all = merged_batch.merged_scene.lane_mask(dtype)

        def hvp_whitened(v_tilde: Tensor) -> Tensor:
            with torch.no_grad():
                v_phys = _unwhiten_disp(v_tilde)
            hv_all = hvp_phys_batch(v_phys)
            with torch.no_grad():
                return _whiten_grad(hv_all) + GEODE_COARSEST_REG_FLOOR * v_tilde

    with torch.no_grad():
        g_ref_op = _whiten_grad(g_all)
        if gm is not None and lvl0.fiber_kind is not None and lvl0.free_mask is not None:
            lane_op = stalk_lane_mask(
                lvl0.fiber_kind, lvl0.free_mask, dtype, dof_dim=lvl0.dof_dim, lane_free_mask=lvl0.lane_free_mask
            )
        else:
            lane_op = lane_all

        N_tot, d_op = int(g_ref_op.shape[0]), int(g_ref_op.shape[1])

        def _g_norm_2d(t: Tensor) -> Tensor:
            if B == 1:
                return torch.linalg.norm(t)
            assert gid is not None
            sq = torch.zeros(B, dtype=t.dtype, device=device)
            sq.index_add_(0, gid, (t * t).sum(dim=1))
            return torch.sqrt(sq.clamp_min(0.0))

        def _g_bcast_2d(s: Tensor) -> Tensor:
            if B == 1:
                return s
            assert gid is not None
            return s[gid].unsqueeze(-1)

        def _g_norm_3d(t: Tensor) -> Tensor:
            K_c = int(t.shape[2])
            if B == 1:
                return torch.sqrt((t * t).sum(dim=(0, 1)).clamp_min(0.0))
            assert gid is not None
            sq = torch.zeros((B, K_c), dtype=t.dtype, device=device)
            sq.index_add_(0, gid, (t * t).sum(dim=1))
            return torch.sqrt(sq.clamp_min(0.0))

        def _g_bcast_3d(s: Tensor) -> Tensor:
            if B == 1:
                return s.view(1, 1, -1)
            assert gid is not None
            return s[gid].unsqueeze(1)

        g_free = g_ref_op * lane_op
        g_n = _g_bcast_2d(_g_norm_2d(g_free))
        g_free_unit = g_free / g_n.clamp_min(1e-12)

        has_coarse = super_h.num_levels >= 2
        n_steps_main = max(int(pcg_unroll_iters), 2)
        n_steps_lo = max(3, n_steps_main // 2)

        if has_coarse:
            P = max(2, int(num_probes))
            n_pairs = max(1, (P + 1) // 2)

            Z_gauss = torch.randn((N_tot, d_op, n_pairs), dtype=dtype, device=device) * lane_op.unsqueeze(-1)
            Z_gauss = Z_gauss / _g_bcast_3d(_g_norm_3d(Z_gauss)).clamp_min(1e-12)
            z_hi_0 = torch.where(g_n > 1e-8, 0.75 * Z_gauss[:, :, 0] + 0.25 * g_free_unit, Z_gauss[:, :, 0])
            if n_pairs == 1:
                Z_hi_raw = z_hi_0.unsqueeze(-1)
            else:
                Z_hi_raw = torch.cat([z_hi_0.unsqueeze(-1), Z_gauss[:, :, 1:]], dim=-1)
            z_hi_n = _g_norm_3d(Z_hi_raw)
            z_hi_n_node = _g_bcast_3d(z_hi_n)
            Z_hi = torch.where(
                z_hi_n_node > 1e-12, Z_hi_raw / z_hi_n_node.clamp_min(1e-12), torch.zeros_like(Z_hi_raw)
            )

            # Cycle pure coarse probes across ALL AMG coarse levels 1..L-1 in batched 3D prolongation!
            n_coarse_lvls = super_h.num_levels - 1
            lvl_off = rng.randrange(n_coarse_lvls)
            lvl_counts: dict[int, int] = {}
            for j in range(n_pairs):
                cl = 1 + ((lvl_off + j) % n_coarse_lvls)
                lvl_counts[cl] = lvl_counts.get(cl, 0) + 1
            lo_chunks: list[Tensor] = []
            for cl, cnt in lvl_counts.items():
                lv_c = super_h.levels[cl]
                V_c = torch.randn((lv_c.num_nodes, lv_c.dof_dim, cnt), dtype=dtype, device=device)
                if lv_c.P_active is not None:
                    V_c = torch.bmm(lv_c.P_active, V_c)
                for lv in range(cl, 0, -1):
                    V_c = prolongate_vec(V_c, super_h.levels[lv])
                lo_chunks.append(V_c)
            V_lo = torch.cat(lo_chunks, dim=-1) * lane_op.unsqueeze(-1)
            v_lo_n = _g_norm_3d(V_lo)
            lo_nz = v_lo_n > 1e-10
            Z_lo = torch.where(
                _g_bcast_3d(lo_nz), V_lo / _g_bcast_3d(v_lo_n).clamp_min(1e-12), torch.zeros_like(V_lo)
            )

            Z_init = torch.cat([Z_hi, Z_lo], dim=-1).detach()
            HZ_init = hvp_whitened(Z_init).detach()
            K_tot = 2 * n_pairs
            if B == 1:
                rq = (Z_init * HZ_init).sum(dim=(0, 1))
                hz_n = torch.sqrt((HZ_init * HZ_init).sum(dim=(0, 1)).clamp_min(0.0))
            else:
                assert gid is not None
                rq = torch.zeros((B, K_tot), dtype=dtype, device=device)
                rq.index_add_(0, gid, (Z_init * HZ_init).sum(dim=1))
                hz_sq = torch.zeros((B, K_tot), dtype=dtype, device=device)
                hz_sq.index_add_(0, gid, (HZ_init * HZ_init).sum(dim=1))
                hz_n = torch.sqrt(hz_sq.clamp_min(0.0))

            p_ok = torch.isfinite(rq) & torch.isfinite(hz_n) & (rq > 1e-9) & (hz_n <= 500.0)
            inv_s = torch.where(p_ok, torch.rsqrt(rq.clamp_min(1e-12)), torch.zeros_like(rq))
            hi_ok = _g_bcast_3d(p_ok[..., :n_pairs] & (z_hi_n > 1e-12))
            lo_ok = _g_bcast_3d(p_ok[..., n_pairs:] & lo_nz)
            both_ok = hi_ok & lo_ok
            inv_s_hi = _g_bcast_3d(inv_s[..., :n_pairs])
            inv_s_lo = _g_bcast_3d(inv_s[..., n_pairs:])

            X_hi = Z_hi * inv_s_hi
            B_hi = HZ_init[:, :, :n_pairs] * inv_s_hi
            X_lo = Z_lo * inv_s_lo
            B_lo = HZ_init[:, :, n_pairs:] * inv_s_lo

            inv_r2 = 1.0 / math.sqrt(2.0)
            X_mix = (X_lo + X_hi) * inv_r2
            B_mix = (B_lo + B_hi) * inv_r2
            zero_p = torch.zeros_like(X_hi)
            X_p0 = torch.where(both_ok, X_mix, torch.where(lo_ok, X_lo, torch.where(hi_ok, X_hi, zero_p)))
            B_p0 = torch.where(both_ok, B_mix, torch.where(lo_ok, B_lo, torch.where(hi_ok, B_hi, zero_p)))
            X_p1 = torch.where(both_ok, X_lo, zero_p)
            B_p1 = torch.where(both_ok, B_lo, zero_p)
            X_batch = torch.cat([X_p0, X_p1], dim=-1)[:, :, :P]
            B_batch = torch.cat([B_p0, B_p1], dim=-1)[:, :, :P]
            step_limits: Optional[tuple[int, ...]] = ((n_steps_main,) * n_pairs + (n_steps_lo,) * n_pairs)[:P]
        else:
            P_flat = max(1, int(num_probes))
            if P_flat == 1:
                z_gauss = torch.randn_like(g_ref_op) * lane_op
                z_gauss = z_gauss / _g_bcast_2d(_g_norm_2d(z_gauss)).clamp_min(1e-12)
                z_hi_raw = torch.where(g_n > 1e-8, 0.75 * z_gauss + 0.25 * g_free_unit, z_gauss)
                z_hi_n = _g_norm_2d(z_hi_raw)
                z_hi_n_node = _g_bcast_2d(z_hi_n)
                z_hi = torch.where(
                    z_hi_n_node > 1e-12, z_hi_raw / z_hi_n_node.clamp_min(1e-12), torch.zeros_like(z_hi_raw)
                )
                zero_v = torch.zeros_like(z_hi)
                hz_hi = hvp_whitened(z_hi.detach()).detach()
                if B == 1:
                    rq_hi = (z_hi * hz_hi).sum()
                    hz_hi_n = torch.linalg.norm(hz_hi)
                    hi_ok = (
                        (z_hi_n > 1e-12)
                        & torch.isfinite(rq_hi)
                        & torch.isfinite(hz_hi_n)
                        & (rq_hi > 1e-9)
                        & (hz_hi_n <= 500.0)
                    )
                    inv_s_hi = torch.where(hi_ok, torch.rsqrt(rq_hi.clamp_min(1e-12)), torch.zeros_like(rq_hi))
                    X_batch = torch.where(hi_ok, z_hi * inv_s_hi, zero_v)
                    B_batch = torch.where(hi_ok, hz_hi * inv_s_hi, zero_v)
                else:
                    assert gid is not None
                    rq_hi = torch.zeros(B, dtype=dtype, device=device)
                    rq_hi.index_add_(0, gid, (z_hi * hz_hi).sum(dim=1))
                    hz_hi_n = _g_norm_2d(hz_hi)
                    hi_ok_g = (
                        (z_hi_n > 1e-12)
                        & torch.isfinite(rq_hi)
                        & torch.isfinite(hz_hi_n)
                        & (rq_hi > 1e-9)
                        & (hz_hi_n <= 500.0)
                    )
                    inv_s_hi = torch.where(hi_ok_g, torch.rsqrt(rq_hi.clamp_min(1e-12)), torch.zeros_like(rq_hi))
                    hi_ok_n = hi_ok_g[gid].unsqueeze(-1)
                    inv_n = inv_s_hi[gid].unsqueeze(-1)
                    X_batch = torch.where(hi_ok_n, z_hi * inv_n, zero_v)
                    B_batch = torch.where(hi_ok_n, hz_hi * inv_n, zero_v)
                step_limits = None
            else:
                Z_gauss = torch.randn((N_tot, d_op, P_flat), dtype=dtype, device=device) * lane_op.unsqueeze(-1)
                Z_gauss = Z_gauss / _g_bcast_3d(_g_norm_3d(Z_gauss)).clamp_min(1e-12)
                z_hi_0 = torch.where(g_n > 1e-8, 0.75 * Z_gauss[:, :, 0] + 0.25 * g_free_unit, Z_gauss[:, :, 0])
                Z_hi_raw = torch.cat([z_hi_0.unsqueeze(-1), Z_gauss[:, :, 1:]], dim=-1)
                z_hi_n = _g_norm_3d(Z_hi_raw)
                z_hi_n_node = _g_bcast_3d(z_hi_n)
                Z_hi = torch.where(
                    z_hi_n_node > 1e-12, Z_hi_raw / z_hi_n_node.clamp_min(1e-12), torch.zeros_like(Z_hi_raw)
                )
                HZ_hi = hvp_whitened(Z_hi.detach()).detach()
                if B == 1:
                    rq_hi = (Z_hi * HZ_hi).sum(dim=(0, 1))
                    hz_hi_n = torch.sqrt((HZ_hi * HZ_hi).sum(dim=(0, 1)).clamp_min(0.0))
                else:
                    assert gid is not None
                    rq_hi = torch.zeros((B, P_flat), dtype=dtype, device=device)
                    rq_hi.index_add_(0, gid, (Z_hi * HZ_hi).sum(dim=1))
                    hz_sq = torch.zeros((B, P_flat), dtype=dtype, device=device)
                    hz_sq.index_add_(0, gid, (HZ_hi * HZ_hi).sum(dim=1))
                    hz_hi_n = torch.sqrt(hz_sq.clamp_min(0.0))
                hi_ok = (
                    (z_hi_n > 1e-12)
                    & torch.isfinite(rq_hi)
                    & torch.isfinite(hz_hi_n)
                    & (rq_hi > 1e-9)
                    & (hz_hi_n <= 500.0)
                )
                inv_s_hi = torch.where(hi_ok, torch.rsqrt(rq_hi.clamp_min(1e-12)), torch.zeros_like(rq_hi))
                hi_ok_n = _g_bcast_3d(hi_ok)
                inv_n = _g_bcast_3d(inv_s_hi)
                zero_p = torch.zeros_like(Z_hi)
                X_batch = torch.where(hi_ok_n, Z_hi * inv_n, zero_p)
                B_batch = torch.where(hi_ok_n, HZ_hi * inv_n, zero_p)
                step_limits = (n_steps_main,) * P_flat

    return _SuperGraphSpectralContext(
        super_graph=super_g,
        super_hier=super_h,
        X_batch=X_batch.detach(),
        B_batch=B_batch.detach(),
        hvp_whitened=hvp_whitened,
        step_limits=step_limits,
        num_graphs=B,
        batch_graph_id=gid,
    )


def _eval_supergraph_spectral_loss(
    solver: GeodeSolver,
    ctx: _SuperGraphSpectralContext,
    pcg_unroll_iters: int = 6,
    lambda_precond: float = 0.45,
    lambda_pcg: float = 0.55,
) -> tuple[Tensor, Tensor, Tensor]:
    """Evaluate Head-1 Super-Graph Kantorovich + Lanczos-Kaporin + Unrolled PCG loss on a shared context."""
    dtype = ctx.X_batch.dtype
    device = ctx.X_batch.device
    zero = torch.zeros((), dtype=dtype, device=device)
    if lambda_precond <= 0.0 and lambda_pcg <= 0.0:
        return zero, zero, zero
    op_sup, _, _ = solver.build_operator(ctx.super_graph, ctx.super_hier)
    n_steps_main = max(int(pcg_unroll_iters), 2)
    ls, lp, sv = _unrolled_pcg_spectral_loss(
        ctx.X_batch,
        ctx.B_batch,
        op_sup,
        ctx.hvp_whitened,
        max_iters=n_steps_main,
        step_limits=ctx.step_limits,
        return_float=False,
        batch_graph_id=ctx.batch_graph_id,
        num_graphs=ctx.num_graphs,
    )
    loss_spectral = ls if (ls is not None and lambda_precond > 0.0) else zero
    loss_pcg = lp if (lp is not None and lambda_pcg > 0.0) else zero
    spec_t = sv.to(dtype) if isinstance(sv, Tensor) else zero
    return loss_spectral, loss_pcg, spec_t


def _run_stage1_rollout(
    solver: GeodeSolver,
    entry: _PoolEntry,
    stage: int,
    cfg: TrainConfig,
    train_stage1: bool,
    device: torch.device,
) -> tuple[
    bool,
    UnifiedState,
    Optional[UnifiedState],
    Optional[SheafGraph],
    Optional[AmgHierarchy],
    Tensor,
    Tensor,
    Tensor,
]:
    """Run decoupled K-step Stage-1 nonlinear rollout on one pool entry (Head-1 strictly detached)."""
    scene = entry.scene
    graph = entry.graph
    hier = (
        refresh_amg_metrics(entry.hierarchy, graph)
        if (entry.metrics_dirty and entry.hierarchy.num_levels > 0)
        else entry.hierarchy
    )
    st = entry.state.clone()
    dtype = st.x.dtype

    with torch.enable_grad():
        E0, g0 = scene.energy_and_grad(st, create_graph=False)
    D_sqrt0, D_inv_sqrt0, R6_sqrt0, R6_inv_sqrt0 = graph.whiten_blocks()
    g0_tilde = graph.whiten_grad(g0.detach(), D_inv_sqrt0, R6_inv_sqrt0)
    g0_w_sq = (g0_tilde * g0_tilde).sum().detach().clamp_min(1e-6)
    g0_w_norm = torch.sqrt(g0_w_sq)
    E0_val = E0.detach()

    step_state = GeodeStepState()
    cur_g = g0.detach()
    cur_g_w_norm = g0_w_norm
    loss_energy = torch.zeros((), dtype=dtype, device=device)
    E_prev = E0_val
    damp_scale = torch.ones((), dtype=dtype, device=device)

    K = cfg.unroll_iters if train_stage1 else 1
    weights = [0.5 + 0.5 * (k + 1) / K for k in range(K)]
    w_sum = sum(weights)

    st_precond: Optional[UnifiedState] = None
    graph_precond: Optional[SheafGraph] = None
    hier_precond: Optional[AmgHierarchy] = None
    cached_rollout_op: Optional[GeodeLinearOperator] = None
    all_finite = torch.isfinite(E0_val) & torch.isfinite(cur_g).all()
    step_snaps: list[tuple[Tensor, UnifiedState, SheafGraph, AmgHierarchy, bool]] = []

    for k in range(K):
        refreshed_k = k == 0
        if k > 0 and cfg.rollout_refresh_every > 0 and (k % cfg.rollout_refresh_every == 0):
            graph = scene.build_sheaf_graph(st.detach())
            hier = refresh_amg_metrics(hier, graph)
            cached_rollout_op = None
            refreshed_k = True
        st_before_k = st.detach()
        dq_prop, op_k, next_state = solver.propose_step(
            graph,
            hier,
            cur_g,
            state=step_state,
            iteration=k,
            use_momentum=train_stage1,
            detach_spd_op=True,
            cached_op=cached_rollout_op,
        )
        if cached_rollout_op is None:
            cached_rollout_op = op_k

        dq_w = graph.whiten_disp(dq_prop, D_sqrt0, R6_sqrt0)
        dq_w_norm = torch.linalg.norm(dq_w).clamp_min(1e-12)
        trust_lim = torch.minimum(2.5 * cur_g_w_norm, 4.0 * g0_w_norm).clamp_min(1e-3)
        dq_tr = dq_prop * (trust_lim / torch.maximum(dq_w_norm, trust_lim)) * damp_scale
        dq_norm = torch.linalg.norm(dq_tr, dim=-1, keepdim=True)
        dq_safe = dq_tr * (0.25 / dq_norm.clamp_min(0.25))
        if stage >= 1:
            dq_applied, _ = scene.planar_dat_filter(st, dq_safe, compute_count=False)
        else:
            dq_applied = dq_safe
        # Branchlessly freeze state if a prior iteration went non-finite so subsequent refreshes stay finite
        dq_applied_ok = torch.isfinite(dq_applied).all()
        all_finite = all_finite & dq_applied_ok
        dq_applied = torch.where(all_finite, dq_applied, torch.zeros_like(dq_applied))

        st_trial = scene.retract(st, dq_applied)
        E_k, g_k = scene.energy_and_grad(st_trial, create_graph=(train_stage1 and k == K - 1))
        step_fin = torch.isfinite(E_k.detach()) & torch.isfinite(g_k.detach()).all()
        all_finite = all_finite & step_fin

        # Zero-sync branchless Lyapunov acceptance prevents compounding 10-45x residual spikes
        # while still charging Stage-1 exact overshoot gradients via E_k in `loss_energy`.
        e_tol = 1e-4 * (1.0 + E_prev.abs())
        accept = all_finite & (E_k.detach() <= E_prev + e_tol)
        st = UnifiedState(
            x=torch.where(accept, st_trial.x, st_before_k.x),
            x_prev=st_trial.x_prev,
            R=torch.where(accept, st_trial.R, st_before_k.R),
            R_prev=st_trial.R_prev,
        )
        E_prev = torch.where(accept, E_k.detach(), E_prev)
        damp_scale = torch.where(
            accept, (damp_scale * 1.25).clamp_max(1.0), (damp_scale * 0.25).clamp_min(0.0625)
        )
        step_snaps.append((E_prev, st_before_k, graph, hier, refreshed_k))

        if train_stage1:
            de_raw = ((E_k - E0_val) / g0_w_sq).clamp(-50.0, 50.0)
            loss_energy = loss_energy + (weights[k] / w_sum) * torch.asinh(de_raw)
            dq_eff = torch.where(accept, dq_applied.detach(), torch.zeros_like(dq_applied))
            step_state = solver.record_applied_step(
                graph,
                GeodeStepState(
                    prev_g_tilde=next_state.prev_g_tilde.detach() if next_state.prev_g_tilde is not None else None,
                    prev_s1_tilde=next_state.prev_s1_tilde,
                    prev_s2_tilde=next_state.prev_s2_tilde,
                    prev_r_trunc_tilde=next_state.prev_r_trunc_tilde,
                    prev_trunc_ratio=next_state.prev_trunc_ratio,
                    mem_levels=list(next_state.mem_levels),
                ),
                dq_prop.detach(),
                dq_eff,
                hierarchy=hier,
            )

        if k == K - 1:
            cur_g_raw = g_k if train_stage1 else g_k.detach()
            cur_g = torch.where(all_finite, cur_g_raw, torch.zeros_like(cur_g_raw))
        else:
            cur_g = torch.where(accept, g_k.detach(), cur_g)
            cur_g = torch.where(all_finite, cur_g, torch.zeros_like(cur_g))
            cur_g_tilde = graph.whiten_grad(cur_g, D_inv_sqrt0, R6_inv_sqrt0)
            cur_g_w_norm = torch.sqrt((cur_g_tilde * cur_g_tilde).sum().detach().clamp_min(1e-6))

    # Single packed host transfer replaces 2*K+1 per-iteration CUDA syncs
    packed_scalars = torch.stack(
        [all_finite.to(E0_val.dtype), E0_val, *(snap[0] for snap in step_snaps)]
    ).tolist()
    if packed_scalars[0] < 0.5:
        zero = torch.zeros((), dtype=dtype, device=device)
        return False, st, None, None, None, zero, zero, zero

    best_precond_E = float(packed_scalars[1])
    _, st_precond, graph_precond, hier_precond, best_refreshed = step_snaps[0]
    for k in range(1, len(step_snaps)):
        e_k_float = float(packed_scalars[2 + k])
        if e_k_float <= best_precond_E:
            best_precond_E = e_k_float
            _, st_precond, graph_precond, hier_precond, best_refreshed = step_snaps[k]

    # Synchronize SheafGraph & AMG metrics with moved st_precond when rollout_refresh_every == 0
    # so Head-1 P_theta(graph_precond) ALWAYS matches the true Hessian H(st_precond)!
    if (not best_refreshed) and (not scene.is_pure_scalar_quadratic()):
        graph_precond = scene.build_sheaf_graph(st_precond)
        hier_precond = refresh_amg_metrics(hier_precond, graph_precond)

    gK_tilde = graph.whiten_grad(cur_g, D_inv_sqrt0, R6_inv_sqrt0)
    rel_res_sq = (gK_tilde * gK_tilde).sum() / g0_w_sq
    drop_ratio = (E0_val - E_prev) / g0_w_sq
    loss_stage1 = (
        loss_energy + cfg.lambda_res * 0.5 * torch.log(rel_res_sq.clamp_min(0.0) + 1e-6).clamp(-12.0, 6.0)
        if train_stage1
        else torch.zeros((), dtype=dtype, device=device)
    )
    return True, st, st_precond, graph_precond, hier_precond, loss_stage1, rel_res_sq, drop_ratio


def _run_stage1_rollout_batched(
    solver: GeodeSolver,
    entries: list[_PoolEntry],
    stage: int,
    cfg: TrainConfig,
    train_stage1: bool,
    device: torch.device,
    pre_merged: Optional[tuple[SheafGraph, AmgHierarchy, MergedSceneBatch]] = None,
    need_precond_state: bool = True,
    batched_precond_refresh: bool = False,
) -> tuple[
    list[tuple[bool, UnifiedState, Optional[UnifiedState], Optional[SheafGraph], Optional[AmgHierarchy], Tensor, Tensor, Tensor]],
    Optional[tuple[SheafGraph, AmgHierarchy, MergedSceneBatch]],
    Optional[tuple[SheafGraph, AmgHierarchy]],
]:
    """Run K-step Stage-1 rollouts BATCHED across B signature-compatible scenes in ONE Super-Graph pass.

    Eliminates B-fold sequential `build_operator()`, `apply_whitened()`, `mom_enc/mem_gate`,
    `energy_and_grad()`, and host sync overhead while preserving exact per-scene trust-region,
    Planar-DAT, Lyapunov acceptance, passivity, finiteness isolation, and synchronized
    `(st_precond, graph_precond, hier_precond)`.
    Also fuses any deferred `metrics_dirty` pool refreshes into ONE batched Super-Graph Jacobi pass!
    """
    B = len(entries)
    if B == 1 or cfg.rollout_refresh_every > 0:
        out_single = [
            _run_stage1_rollout(solver, e, stage, cfg, train_stage1, device) for e in entries
        ]
        return out_single, None, None

    if pre_merged is not None:
        super_g, super_h, batch = pre_merged
        st = batch.merged_state.clone()
    else:
        any_dirty = any(e.metrics_dirty for e in entries)
        if any_dirty and any(e.hierarchy.gauge_map is not None for e in entries):
            hiers_in = [
                refresh_amg_metrics(e.hierarchy, e.graph) if e.metrics_dirty else e.hierarchy
                for e in entries
            ]
            super_g, super_h = merge_amg_hierarchies([e.graph for e in entries], hiers_in)
        else:
            super_g, super_h = merge_amg_hierarchies([e.graph for e in entries], [e.hierarchy for e in entries])
            if any_dirty and super_h.gauge_map is None:
                super_h = refresh_amg_metrics(super_h, super_g)
                if super_h.levels[0].D_sqrt is not None and super_h.levels[0].D_inv_sqrt is not None:
                    super_g._whiten_cache = (
                        1e-8,
                        super_h.levels[0].D_sqrt,
                        super_h.levels[0].D_inv_sqrt,
                        None,
                        None,
                    )
        batch = merge_scenes_batch([e.scene for e in entries], [e.state.clone() for e in entries])
        st = batch.merged_state.clone()

    gid = batch.node_gid
    dtype = st.x.dtype
    with torch.enable_grad():
        E0_b, g0 = batch.energy_and_grad_per_graph(st, create_graph=False)
    D_sqrt0, D_inv_sqrt0, R6_sqrt0, R6_inv_sqrt0 = super_g.whiten_blocks()
    g0_tilde = super_g.whiten_grad(g0.detach(), D_inv_sqrt0, R6_inv_sqrt0)
    g0_w_sq_b = torch.zeros(B, dtype=dtype, device=device)
    g0_w_sq_b.index_add_(0, gid, (g0_tilde * g0_tilde).sum(dim=-1))
    g0_w_sq_b = g0_w_sq_b.detach().clamp_min(1e-6)
    g0_w_norm_b = torch.sqrt(g0_w_sq_b)
    E0_val_b = E0_b.detach()

    step_state = GeodeStepState()
    cur_g = g0.detach()
    cur_g_w_norm_b = g0_w_norm_b
    loss_energy_b = torch.zeros(B, dtype=dtype, device=device)
    E_prev_b = E0_val_b
    damp_scale_b = torch.ones(B, dtype=dtype, device=device)

    K = cfg.unroll_iters if train_stage1 else 1
    weights = [0.5 + 0.5 * (k + 1) / K for k in range(K)]
    w_sum = sum(weights)

    cached_rollout_op: Optional[GeodeLinearOperator] = None
    g0_fin_b = torch.zeros(B, dtype=torch.int64, device=device)
    g0_fin_b.index_add_(0, gid, (~torch.isfinite(cur_g).all(dim=-1)).to(torch.int64))
    all_finite_b = torch.isfinite(E0_val_b) & (g0_fin_b == 0)

    step_E_list: list[Tensor] = []
    step_st_before: list[UnifiedState] = []

    for k in range(K):
        st_before_k = st.detach()
        dq_prop, op_k, next_state = solver.propose_step(
            super_g,
            super_h,
            cur_g,
            state=step_state,
            iteration=k,
            use_momentum=train_stage1,
            detach_spd_op=True,
            cached_op=cached_rollout_op,
        )
        if cached_rollout_op is None:
            cached_rollout_op = op_k

        dq_w = super_g.whiten_disp(dq_prop, D_sqrt0, R6_sqrt0)
        dq_w_sq_b = torch.zeros(B, dtype=dtype, device=device)
        dq_w_sq_b = dq_w_sq_b.index_add(0, gid, (dq_w * dq_w).sum(dim=-1))
        dq_w_norm_b = torch.sqrt(dq_w_sq_b.clamp_min(0.0)).clamp_min(1e-12)
        trust_lim_b = torch.minimum(2.5 * cur_g_w_norm_b, 4.0 * g0_w_norm_b).clamp_min(1e-3)
        tr_scale_b = (trust_lim_b / torch.maximum(dq_w_norm_b, trust_lim_b)) * damp_scale_b
        dq_tr = dq_prop * tr_scale_b[gid].unsqueeze(-1)
        dq_norm = torch.linalg.norm(dq_tr, dim=-1, keepdim=True)
        dq_safe = dq_tr * (0.25 / dq_norm.clamp_min(0.25))
        if stage >= 1:
            dq_applied = batch.planar_dat_filter(st, dq_safe)
        else:
            dq_applied = dq_safe

        dq_bad_b = torch.zeros(B, dtype=torch.int64, device=device)
        dq_bad_b.index_add_(0, gid, (~torch.isfinite(dq_applied).all(dim=-1)).to(torch.int64))
        all_finite_b = all_finite_b & (dq_bad_b == 0)
        dq_applied = torch.where(all_finite_b[gid].unsqueeze(-1), dq_applied, torch.zeros_like(dq_applied))

        st_trial = batch.retract(st, dq_applied)
        E_k_b, g_k = batch.energy_and_grad_per_graph(st_trial, create_graph=(train_stage1 and k == K - 1))
        gk_bad_b = torch.zeros(B, dtype=torch.int64, device=device)
        gk_bad_b.index_add_(0, gid, (~torch.isfinite(g_k.detach()).all(dim=-1)).to(torch.int64))
        all_finite_b = all_finite_b & torch.isfinite(E_k_b.detach()) & (gk_bad_b == 0)

        e_tol_b = 1e-4 * (1.0 + E_prev_b.abs())
        accept_b = all_finite_b & (E_k_b.detach() <= E_prev_b + e_tol_b)
        acc_node = accept_b[gid]
        st = UnifiedState(
            x=torch.where(acc_node.unsqueeze(-1), st_trial.x, st_before_k.x),
            x_prev=st_trial.x_prev,
            R=torch.where(acc_node.unsqueeze(-1).unsqueeze(-1), st_trial.R, st_before_k.R),
            R_prev=st_trial.R_prev,
        )
        E_prev_b = torch.where(accept_b, E_k_b.detach(), E_prev_b)
        damp_scale_b = torch.where(
            accept_b, (damp_scale_b * 1.25).clamp_max(1.0), (damp_scale_b * 0.25).clamp_min(0.0625)
        )

        step_E_list.append(E_prev_b)
        step_st_before.append(st_before_k)

        if train_stage1:
            de_raw_b = ((E_k_b - E0_val_b) / g0_w_sq_b).clamp(-50.0, 50.0)
            loss_energy_b = loss_energy_b + (weights[k] / w_sum) * torch.asinh(de_raw_b)
            dq_eff = torch.where(acc_node.unsqueeze(-1), dq_applied.detach(), torch.zeros_like(dq_applied))
            step_state = solver.record_applied_step(
                super_g,
                GeodeStepState(
                    prev_g_tilde=next_state.prev_g_tilde.detach() if next_state.prev_g_tilde is not None else None,
                    prev_s1_tilde=next_state.prev_s1_tilde,
                    prev_s2_tilde=next_state.prev_s2_tilde,
                    prev_r_trunc_tilde=next_state.prev_r_trunc_tilde,
                    prev_trunc_ratio=next_state.prev_trunc_ratio,
                    mem_levels=list(next_state.mem_levels),
                ),
                dq_prop.detach(),
                dq_eff,
                hierarchy=super_h,
            )

        if k == K - 1:
            cur_g_raw = g_k if train_stage1 else g_k.detach()
            cur_g = torch.where(all_finite_b[gid].unsqueeze(-1), cur_g_raw, torch.zeros_like(cur_g_raw))
        else:
            cur_g = torch.where(acc_node.unsqueeze(-1), g_k.detach(), cur_g)
            cur_g = torch.where(all_finite_b[gid].unsqueeze(-1), cur_g, torch.zeros_like(cur_g))
            cur_g_tilde = super_g.whiten_grad(cur_g, D_inv_sqrt0, R6_inv_sqrt0)
            cur_g_sq_b = torch.zeros(B, dtype=dtype, device=device)
            cur_g_sq_b.index_add_(0, gid, (cur_g_tilde * cur_g_tilde).sum(dim=-1))
            cur_g_w_norm_b = torch.sqrt(cur_g_sq_b.detach().clamp_min(1e-6))

    gK_tilde = super_g.whiten_grad(cur_g, D_inv_sqrt0, R6_inv_sqrt0)
    gK_sq_b = torch.zeros(B, dtype=dtype, device=device)
    gK_sq_b = gK_sq_b.index_add(0, gid, (gK_tilde * gK_tilde).sum(dim=-1))
    rel_res_sq_b = gK_sq_b / g0_w_sq_b
    drop_ratio_b = (E0_val_b - E_prev_b) / g0_w_sq_b
    loss_stage1_b = (
        loss_energy_b + cfg.lambda_res * 0.5 * torch.log(rel_res_sq_b.clamp_min(0.0) + 1e-6).clamp(-12.0, 6.0)
        if train_stage1
        else torch.zeros(B, dtype=dtype, device=device)
    )

    # ONE single packed host transfer for all B scenes x K steps!
    packed = torch.stack([all_finite_b.to(dtype), E0_val_b, *step_E_list], dim=0).tolist()
    fin_list = packed[0]
    e0_list = packed[1]
    ek_table = packed[2:]

    results = []
    st_precond_list: list[Optional[UnifiedState]] = []
    need_ref_list: list[bool] = []
    dirty_ref_list: list[bool] = []
    all_ok_batch = True
    for b in range(B):
        s, e = batch.ext_offsets[b], batch.ext_offsets[b + 1]
        st_f_b = UnifiedState(
            x=st.x[s:e].detach(),
            x_prev=st.x_prev[s:e].detach(),
            R=st.R[s:e].detach(),
            R_prev=st.R_prev[s:e].detach(),
        )
        if fin_list[b] < 0.5:
            all_ok_batch = False
            st_precond_list.append(None)
            need_ref_list.append(False)
            dirty_ref_list.append(False)
            z0 = torch.zeros((), dtype=dtype, device=device)
            results.append((False, st_f_b, None, None, None, z0, z0, z0))
            continue

        if not need_precond_state:
            st_precond_list.append(None)
            need_ref_list.append(False)
            dirty_ref_list.append(False)
            results.append(
                (True, st_f_b, None, None, None, loss_stage1_b[b], rel_res_sq_b[b], drop_ratio_b[b])
            )
            continue

        best_E = float(e0_list[b])
        k_best = 0
        for k in range(1, K):
            ek_val = float(ek_table[k][b])
            if ek_val <= best_E:
                best_E = ek_val
                k_best = k

        st_win_all = step_st_before[k_best]
        st_p_b = UnifiedState(
            x=st_win_all.x[s:e],
            x_prev=st_win_all.x_prev[s:e],
            R=st_win_all.R[s:e],
            R_prev=st_win_all.R_prev[s:e],
        )
        st_precond_list.append(st_p_b)
        need_ref_list.append(k_best > 0 and (not entries[b].scene.is_pure_scalar_quadratic()))
        dirty_ref_list.append(entries[b].metrics_dirty)
        results.append(
            (True, st_f_b, st_p_b, entries[b].graph, entries[b].hierarchy, loss_stage1_b[b], rel_res_sq_b[b], drop_ratio_b[b])
        )

    if not need_precond_state:
        return results, (super_g, super_h, batch), None

    any_ref = any(need_ref_list)
    any_indiv_ref = any_ref or any(dirty_ref_list)
    pre_super_for_head1: Optional[tuple[SheafGraph, AmgHierarchy]] = None
    if all_ok_batch and (not any_ref):
        pre_super_for_head1 = (super_g, super_h)
    elif batched_precond_refresh and all_ok_batch and any_ref and (super_h.gauge_map is None):
        # Refresh ALL moved nonlinear hierarchies in ONE batched Super-Graph pass (B-fold fewer launches!)
        g_list: list[SheafGraph] = []
        for b in range(B):
            st_p_b = st_precond_list[b]
            assert st_p_b is not None
            g_b = entries[b].scene.build_sheaf_graph(st_p_b) if need_ref_list[b] else entries[b].graph
            g_list.append(g_b)
            ok_b, st_f_b, _, _, h_b, l_s1, r_sq, dr = results[b]
            results[b] = (ok_b, st_f_b, st_p_b, g_b, h_b, l_s1, r_sq, dr)
        super_g_p = merge_sheaf_graphs(g_list)
        super_h_p = refresh_amg_metrics(super_h, super_g_p)
        if super_h_p.levels[0].D_sqrt is not None and super_h_p.levels[0].D_inv_sqrt is not None:
            super_g_p._whiten_cache = (
                1e-8,
                super_h_p.levels[0].D_sqrt,
                super_h_p.levels[0].D_inv_sqrt,
                None,
                None,
            )
        pre_super_for_head1 = (super_g_p, super_h_p)
    elif any_indiv_ref:
        for b in range(B):
            if need_ref_list[b] or dirty_ref_list[b]:
                ok_b, st_f_b, st_p_b, g_cur, h_b, l_s1, r_sq, dr = results[b]
                if not ok_b or st_p_b is None or h_b is None:
                    continue
                g_p_b = entries[b].scene.build_sheaf_graph(st_p_b) if need_ref_list[b] else g_cur
                assert g_p_b is not None
                h_p_b = refresh_amg_metrics(h_b, g_p_b)
                results[b] = (ok_b, st_f_b, st_p_b, g_p_b, h_p_b, l_s1, r_sq, dr)

    return results, (super_g, super_h, batch), pre_super_for_head1


def _sample_saddle_entry(
    scfg,
    rng: random.Random,
    device: torch.device,
) -> _SaddlePoolEntry:
    """Build one randomized Track 9/20 Saddle-Point problem (FSI or RHD P1/VEF) + AMG hierarchies."""
    bn = rng.choice([4, 5] if device.type == "cuda" else [4])
    if rng.random() < 0.35:
        prob = make_rhd_p1_vef_saddle_scene(
            nx=bn,
            ny=bn,
            nz=bn,
            optical_contrast=10.0 ** rng.uniform(2.0, 4.5),
            albedo=rng.uniform(0.95, 0.995),
            seed=rng.randint(0, 100_000),
            device=device,
        )
    else:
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
    _, Du_inv, _, Ru_inv = prob.primal_graph.whiten_blocks()
    _, Dp_inv, _, Rp_inv = prob.dual_graph.whiten_blocks()
    gu_t = prob.primal_graph.whiten_grad(-prob.f_rhs, Du_inv, Ru_inv)
    gp_t = prob.dual_graph.whiten_grad(-prob.g_rhs, Dp_inv, Rp_inv)
    return _SaddlePoolEntry(
        problem=prob,
        primal_hier=p_hier,
        dual_hier=d_hier,
        gu_t=gu_t,
        gp_t=gp_t,
        age=0,
    )


def _saddle_schur_loss_batched(
    solver: GeodeSolver,
    entries: list[_SaddlePoolEntry],
    rng: random.Random,
    pcg_unroll_iters: int = 4,
    num_probes: int = 2,
) -> Tensor:
    """Batched Track 9/20 Monolithic FSI + RHD P1/VEF Saddle-Point Schur loss via Disjoint-Union Super-Graphs.

    Groups compatible primal (`A`) and dual Schur (`S`) systems into fused Super-Graphs so all
    `B_sad` saddle problems run in ONE EBE/scalar cuBLAS `bmm` + Multi-RHS V-cycle pass!
    """
    assert entries
    ref_dtype = entries[0].problem.primal_state.x.dtype
    device = entries[0].problem.primal_state.x.device
    n_e = len(entries)

    p_buckets: dict[tuple, list[tuple[UnifiedScene, UnifiedState, SheafGraph, AmgHierarchy]]] = {}
    d_buckets: dict[tuple, list[tuple[UnifiedScene, UnifiedState, SheafGraph, AmgHierarchy]]] = {}
    for ent in entries:
        prob = ent.problem
        p_buckets.setdefault(hierarchy_batch_signature(ent.primal_hier), []).append(
            (prob.primal_scene, prob.primal_state, prob.primal_graph, ent.primal_hier)
        )
        d_buckets.setdefault(hierarchy_batch_signature(ent.dual_hier), []).append(
            (prob.dual_scene, prob.dual_state, prob.dual_graph, ent.dual_hier)
        )

    lh_u = torch.zeros((), dtype=ref_dtype, device=device)
    lpcg_u = torch.zeros((), dtype=ref_dtype, device=device)
    for b_items in p_buckets.values():
        w = float(len(b_items)) / float(n_e)
        ctx = _prepare_supergraph_spectral_context(
            b_items, rng, pcg_unroll_iters=pcg_unroll_iters, num_probes=num_probes
        )
        ls, lp, _ = _eval_supergraph_spectral_loss(
            solver, ctx, pcg_unroll_iters=pcg_unroll_iters, lambda_precond=1.0, lambda_pcg=1.0
        )
        lh_u = lh_u + w * ls
        lpcg_u = lpcg_u + w * lp

    lh_p = torch.zeros((), dtype=ref_dtype, device=device)
    lpcg_p = torch.zeros((), dtype=ref_dtype, device=device)
    for b_items in d_buckets.values():
        w = float(len(b_items)) / float(n_e)
        ctx = _prepare_supergraph_spectral_context(
            b_items, rng, pcg_unroll_iters=pcg_unroll_iters, num_probes=num_probes
        )
        ls, lp, _ = _eval_supergraph_spectral_loss(
            solver, ctx, pcg_unroll_iters=pcg_unroll_iters, lambda_precond=1.0, lambda_pcg=1.0
        )
        lh_p = lh_p + w * ls
        lpcg_p = lpcg_p + w * lp

    return 0.5 * (lh_u + lh_p) + 0.40 * (lpcg_u + lpcg_p)


def _saddle_schur_loss(
    solver: GeodeSolver,
    rng: random.Random,
    device: torch.device,
    pcg_unroll_iters: int = 3,
    cached_entry: Optional[_SaddlePoolEntry] = None,
    num_probes: int = 2,
) -> Tensor:
    """Track 9/20 self-supervised Monolithic FSI + RHD P1/VEF Saddle-Point Schur loss."""
    entry = cached_entry if cached_entry is not None else _sample_saddle_entry(solver.cfg, rng, device)
    return _saddle_schur_loss_batched(
        solver, [entry], rng, pcg_unroll_iters=pcg_unroll_iters, num_probes=num_probes
    )


def _merge_sgs_samples(
    samples: list[tuple[Tensor, SheafEdgeBatch, Tensor, Tensor, Tensor, Tensor]],
) -> tuple[Tensor, SheafEdgeBatch, Tensor, Tensor, Tensor, Tensor]:
    """Pack B coarse 3D Metriplectic SGS fluid velocity graphs into ONE disjoint-union batch."""
    if len(samples) == 1:
        return samples[0]
    u0_l, e0_l, ut_l, et_l, bt_l = [], [], [], [], []
    src_l, dst_l, k_l, rl_l, dir_l, str_l, kind_l, iso_l = [], [], [], [], [], [], [], []
    offset = 0
    for u0, edges, e_sgs0, u_t, e_t, b_t in samples:
        u0_l.append(u0)
        e0_l.append(e_sgs0)
        ut_l.append(u_t)
        et_l.append(e_t)
        bt_l.append(b_t)
        if edges.num_edges > 0:
            src_l.append(edges.src + offset)
            dst_l.append(edges.dst + offset)
            k_l.append(edges.stiffness)
            rl_l.append(edges.rest_len)
            dir_l.append(edges.edge_dir)
            str_l.append(edges.strain)
            kind_l.append(edges.edge_kind)
            iso_l.append(
                edges.iso_ratio
                if edges.iso_ratio is not None
                else torch.ones_like(edges.stiffness)
            )
        offset += int(u0.shape[0])

    u0_cat = torch.cat(u0_l, dim=0)
    edges_cat = SheafEdgeBatch(
        src=torch.cat(src_l, dim=0),
        dst=torch.cat(dst_l, dim=0),
        stiffness=torch.cat(k_l, dim=0),
        rest_len=torch.cat(rl_l, dim=0),
        edge_dir=torch.cat(dir_l, dim=0),
        strain=torch.cat(str_l, dim=0),
        edge_kind=torch.cat(kind_l, dim=0),
        iso_ratio=torch.cat(iso_l, dim=0),
    )
    return (
        u0_cat,
        edges_cat,
        torch.cat(e0_l, dim=0),
        torch.cat(ut_l, dim=0),
        torch.cat(et_l, dim=0),
        torch.cat(bt_l, dim=0),
    )


def _sgs_flux_loss_batched(
    solver: GeodeSolver,
    sgs_pool: list[tuple[Tensor, SheafEdgeBatch, Tensor, Tensor, Tensor, Tensor]],
    batch_size: int,
    rng: random.Random,
    device: torch.device,
) -> Tensor:
    """Batched Track 10/19 Metriplectic SGS + Optical Clumping loss over B disjoint 3D fluid cubes."""
    if solver.sgs_flux_head is None:
        return torch.zeros((), device=device)
    if (not solver.cfg.use_metriplectic_sgs) or batch_size <= 1:
        return _sgs_flux_loss(solver, rng, device)

    pool_target = max(int(batch_size) * 2, 16)
    while len(sgs_pool) < pool_target:
        bn = rng.choice([4, 5, 6] if device.type == "cuda" else [4])
        sgs_pool.append(
            make_metriplectic_clumping_fluid_graph(
                nx=bn, ny=bn, nz=bn, voxel_size=0.20, dt=1.0 / 60.0, seed=rng.randint(0, 100_000), device=device
            )
        )
    # Refresh 1-2 pool slots per step to keep velocity fields diverse without CPU-stalling the GPU
    n_refresh = min(2, len(sgs_pool))
    for _ in range(n_refresh):
        r_idx = rng.randrange(len(sgs_pool))
        bn = rng.choice([4, 5, 6] if device.type == "cuda" else [4])
        sgs_pool[r_idx] = make_metriplectic_clumping_fluid_graph(
            nx=bn, ny=bn, nz=bn, voxel_size=0.20, dt=1.0 / 60.0, seed=rng.randint(0, 100_000), device=device
        )

    chosen = rng.sample(sgs_pool, min(int(batch_size), len(sgs_pool)))
    merged = _merge_sgs_samples(chosen)
    return _eval_sgs_on_sample(solver, merged, device)


def _sgs_flux_loss(
    solver: GeodeSolver,
    rng: random.Random,
    device: torch.device,
) -> Tensor:
    """Track 10/19 self-supervised Metriplectic (L, M, e_sgs, clumping_beta) conservative flux SGS loss."""
    if solver.sgs_flux_head is None:
        return torch.zeros((), device=device)
    bn = rng.choice([4, 5, 6] if device.type == "cuda" else [4])
    if solver.cfg.use_metriplectic_sgs:
        u0, edges, e_sgs0, u_target, e_target, beta_target = make_metriplectic_clumping_fluid_graph(
            nx=bn, ny=bn, nz=bn, voxel_size=0.20, dt=1.0 / 60.0, seed=rng.randint(0, 100_000), device=device
        )
        u_pred, e_pred, beta_pred, _ = solver.apply_metriplectic_sgs_with_clumping(
            u0, edges, dt=1.0 / 60.0, voxel_size=0.20, e_sgs=e_sgs0, compute_stats=False
        )
        du_ref = u_target - u0
        du_pred = u_pred - u0
        u_scale = (du_ref * du_ref).sum().clamp_min(1e-8)
        u_loss = ((du_pred - du_ref) ** 2).sum() / u_scale
        e_scale = (e_target * e_target).sum().clamp_min(1e-8)
        e_loss = ((e_pred - e_target) ** 2).sum() / e_scale
        b_scale = (beta_target * beta_target).sum().clamp_min(1e-6)
        b_loss = ((beta_pred - beta_target) ** 2).sum() / b_scale
        return u_loss + 0.25 * e_loss + 0.25 * b_loss

    u0, edges, u_target = make_coarse_fluid_velocity_graph(
        nx=bn, ny=bn, nz=bn, voxel_size=0.20, seed=rng.randint(0, 100_000), device=device
    )
    u_pred, _ = solver.apply_sgs_flux(u0, edges, dt=1.0 / 60.0, voxel_size=0.20)
    du_ref = u_target - u0
    du_pred = u_pred - u0
    scale = (du_ref * du_ref).sum().clamp_min(1e-8)
    return ((du_pred - du_ref) ** 2).sum() / scale


def _precompute_val_hessian64(
    scene: UnifiedScene,
    state: UnifiedState,
    lane: Tensor,
    tikhonov: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Assemble exact active-DOF FP64 Hessian matrix ONCE for zero-AD validation PCG/MINRES."""
    flat_lane = lane.reshape(-1) > 0.5
    act_idx = torch.nonzero(flat_lane, as_tuple=False).squeeze(-1)
    n_act = int(act_idx.numel())
    device = state.x.device
    dtype = state.x.dtype
    if n_act == 0:
        return act_idx, torch.empty((0, 0), dtype=torch.float64, device=device)

    hvp_fn = scene.build_cached_hvp(state)
    n_tot = int(flat_lane.numel())
    H_cols = torch.empty((n_act, n_act), dtype=torch.float64, device=device)
    chunk = 32
    for start in range(0, n_act, chunk):
        end = min(start + chunk, n_act)
        k = end - start
        e_mat = torch.zeros((n_tot, k), dtype=dtype, device=device)
        e_mat[act_idx[start:end], torch.arange(k, device=device)] = 1.0
        e_v = e_mat.reshape(state.x.shape[0], 3, k)
        hv = hvp_fn(e_v).detach().reshape(n_tot, k)
        H_cols[:, start:end] = hv[act_idx].to(torch.float64)
    H_act64 = 0.5 * (H_cols + H_cols.transpose(-1, -2))
    H_act64.diagonal().add_(tikhonov)
    return act_idx, H_act64


def _apply_precomputed_hessian64(v: Tensor, act_idx: Tensor, H_act64: Tensor) -> Tensor:
    v_act = v.reshape(-1)[act_idx].to(torch.float64)
    hv_act = torch.mv(H_act64, v_act).to(v.dtype)
    out = torch.zeros_like(v.reshape(-1))
    out.index_copy_(0, act_idx, hv_act)
    return out.reshape_as(v)


def _build_validation_suite(
    solver: GeodeSolver,
    device: torch.device,
    precompute_hessians: bool = True,
) -> tuple[
    list[tuple[str, UnifiedScene, UnifiedState, SheafGraph, AmgHierarchy, Tensor, Tensor, Optional[tuple[Tensor, Tensor]]]],
    list[tuple[str, SaddlePointProblem, AmgHierarchy, AmgHierarchy, Tensor, Tensor, Tensor, Tensor, Optional[tuple[Tensor, Tensor]]]],
]:
    """Fixed deterministic multi-domain validation suite (mechanics + radiative VEF + SSS + acoustic + RHD)."""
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
        (
            "cloth_contact",
            *make_cloth_scene(
                grid_n=8,
                layers=1,
                stiffness_mu=1.0e4,
                stiffness_lam=3.0e4,
                bending_k=0.5,
                with_sphere=True,
                device=device,
            ),
        ),
        ("tet_1e5_1e4", *make_tet_softbody_scene(nx=5, ny=3, nz=3, stiffness_contrast=1.0e4, device=device)),
        ("bar_6dof", *make_3d_bending_bar_scene(nx=8, ny=2, nz=2, device=device)),
        ("rigid_tower", *make_rigid_stack_and_fracture_scene(num_blocks=5, device=device)),
        ("cantilever_24", *make_static_fracture_cantilever_scene(num_shards=24, side=0.2, device=device)),
        (
            "shell_100k",
            *make_kirchhoff_bending_shell_scene(grid_n=8, stiffness_contrast=1.0e5, device=device),
        ),
        (
            "fluid_neumann_1000x",
            *make_coarse_brick_fluid_fsi_scene(
                nx=5, ny=5, nz=5, density_contrast=1000.0, seed=77, device=device
            ),
        ),
        (
            "multiphase_1000x",
            *make_multiphase_variable_density_scene(nx=5, ny=5, nz=5, seed=77, device=device),
        ),
        (
            "radiative_vef_1e5",
            *make_radiative_vef_cloud_scene(
                nx=5, ny=5, nz=5, optical_contrast=1.0e5, eddington_chi=0.80, clumping_beta=1.2, seed=77, device=device
            ),
        ),
        (
            "mesh_sss_curved",
            *make_mesh_sss_scene(nu=14, nv=8, mfp_base=0.14, mfp_contrast=10.0, seed=77, device=device),
        ),
        (
            "surface_radiosity_dsa",
            *make_surface_radiosity_dsa_scene(grid_n=4, albedo_lit=0.86, albedo_dark=0.72, seed=77, device=device),
        ),
        (
            "acoustic_multiroom",
            *make_multiroom_acoustic_diffusion_scene(
                nx=6, ny=4, nz=4, wall_transmission=1.0e-3, seed=77, device=device
            ),
        ),
        (
            "acoustic_laplace_pole",
            *make_multiroom_acoustic_diffusion_scene(
                nx=6,
                ny=4,
                nz=4,
                wall_transmission=1.0e-3,
                wall_absorption=0.32,
                room_b_wall_absorption=0.03,
                laplace_pole_s=10.0,
                seed=77,
                device=device,
            ),
        ),
        (
            "cayley_dirac_hybrid",
            *make_cayley_dirac_hybrid_port_scene(
                nx=6,
                ny=4,
                nz=4,
                void_sigma_t=0.005,
                cloud_sigma_t=45.0,
                cloud_albedo=0.96,
                clumping_beta=1.0,
                portal_trans=0.88,
                seed=77,
                device=device,
            ),
        ),
    ]
    pcg_cases: list[
        tuple[str, UnifiedScene, UnifiedState, SheafGraph, AmgHierarchy, Tensor, Tensor, Optional[tuple[Tensor, Tensor]]]
    ] = []
    for name, sc, st in raw_pcg:
        with torch.enable_grad():
            _, g0 = sc.energy_and_grad(st)
        graph = sc.build_sheaf_graph(st)
        hier = _build_solver_hierarchy(solver, graph)
        lane = sc.lane_mask(st.x.dtype)
        rhs = (-g0.detach()) * lane
        if graph.nullspace_zero_mean is not None and graph.nullspace_zero_mean.any():
            zm = graph.nullspace_zero_mean & graph.free_mask
            if zm.any():
                rhs = rhs.clone()
                rhs[zm, 0] = rhs[zm, 0] - rhs[zm, 0].mean()
        st_det = st.detach()
        h64 = _precompute_val_hessian64(sc, st_det, lane, tikhonov=1e-6) if precompute_hessians else None
        pcg_cases.append((name, sc, st_det, graph, hier, rhs.detach(), lane, h64))

    raw_saddles = [
        (
            "saddle_fsi_100x",
            make_monolithic_fsi_saddle_scene(
                nx=4, ny=4, nz=4, plate_n=3, rho_fluid=100.0, rho_solid=1.0, seed=77, device=device
            ),
        ),
        (
            "saddle_rhd_vef",
            make_rhd_p1_vef_saddle_scene(
                nx=4, ny=4, nz=4, optical_contrast=1.0e4, albedo=0.99, seed=77, device=device
            ),
        ),
    ]
    saddle_cases = []
    for sname, prob in raw_saddles:
        p_hier = _build_solver_hierarchy(solver, prob.primal_graph)
        d_hier = _build_solver_hierarchy(solver, prob.dual_graph)
        lane_u = prob.lane_u()
        lane_p = prob.lane_p()
        h64_a = (
            _precompute_val_hessian64(prob.primal_scene, prob.primal_state, lane_u, tikhonov=prob.tikhonov)
            if precompute_hessians
            else None
        )
        saddle_cases.append(
            (
                sname,
                prob,
                p_hier,
                d_hier,
                (prob.f_rhs * lane_u).detach(),
                (prob.g_rhs * lane_p).detach(),
                lane_u,
                lane_p,
                h64_a,
            )
        )
    return pcg_cases, saddle_cases


def _build_stage1_val_suite(device: torch.device) -> list[tuple[str, UnifiedScene, UnifiedState]]:
    """Fast deterministic nonlinear validation subset gating Stage-1 momentum/GRU weights."""
    return [
        (
            "nl_cloth_contact",
            *make_cloth_scene(
                grid_n=6,
                layers=1,
                stiffness_mu=1.0e4,
                stiffness_lam=3.0e4,
                bending_k=0.5,
                with_sphere=True,
                device=device,
            ),
        ),
        ("nl_tet_1e4", *make_tet_softbody_scene(nx=4, ny=2, nz=2, stiffness_contrast=1.0e4, device=device)),
        ("nl_rigid_stack", *make_rigid_stack_and_fracture_scene(num_blocks=4, device=device)),
        ("nl_sph_buoy", *make_fluid_buoyancy_scene(nx=4, ny=4, nz=4, with_rigid_ball=True, device=device)),
    ]


def _evaluate_stage1_val_suite(
    solver: GeodeSolver,
    s1_suite: list[tuple[str, UnifiedScene, UnifiedState]],
    *,
    iters: int = 10,
    ddp_rank: int = 0,
    ddp_world_size: int = 1,
) -> tuple[float, dict[str, float]]:
    """Return geometric mean final-grad ratio `Stage1(with mom) / Head1(no mom)` across nonlinear scenes.

    At step-0 zero-initialized `mom_head`, the ratio is identically `1.0`. Values `< 1.0` certify
    that Stage-1 momentum strictly improves nonlinear convergence over pure Head-1 SPD descent.
    """
    was_training = solver.training
    solver.eval()
    use_ddp = ddp_world_size > 1 and dist.is_available() and dist.is_initialized()
    local_ratios: dict[str, float] = {}

    for c_idx, (name, sc, st) in enumerate(s1_suite):
        if use_ddp and (c_idx % ddp_world_size != ddp_rank):
            continue
        rep_mom = solve_geode(solver, sc, st, iters=iters, polish_newton_pcg_steps=0, use_momentum=True)
        rep_spd = solve_geode(solver, sc, st, iters=iters, polish_newton_pcg_steps=0, use_momentum=False)
        if (
            not math.isfinite(rep_mom.final_grad_norm)
            or not math.isfinite(rep_mom.final_energy)
            or rep_mom.penetrations > rep_spd.penetrations
            or rep_mom.final_energy > rep_mom.initial_energy + 1e-6 * (1.0 + abs(rep_mom.initial_energy))
        ):
            ratio = 100.0
        else:
            ratio = (max(rep_mom.final_grad_norm, 0.0) + 1e-8) / (max(rep_spd.final_grad_norm, 0.0) + 1e-8)
        local_ratios[name] = float(ratio)

    if use_ddp:
        gathered: list[Optional[dict[str, float]]] = [None] * ddp_world_size
        dist.all_gather_object(gathered, local_ratios)
        merged: dict[str, float] = {}
        for part in gathered:
            if part is not None:
                merged.update(part)
        ratios_map = {name: merged[name] for name, *_ in s1_suite if name in merged}
    else:
        ratios_map = local_ratios

    if was_training:
        solver.train()
    if not ratios_map:
        return 1.0, {}
    log_sum = sum(math.log(max(v, 1e-6)) for v in ratios_map.values())
    gmean_ratio = math.exp(log_sum / float(len(ratios_map)))
    return gmean_ratio, ratios_map


def _evaluate_validation_suite(
    solver: GeodeSolver,
    val_suite: tuple[
        list[tuple[str, UnifiedScene, UnifiedState, SheafGraph, AmgHierarchy, Tensor, Tensor, Optional[tuple[Tensor, Tensor]]]],
        list[tuple[str, SaddlePointProblem, AmgHierarchy, AmgHierarchy, Tensor, Tensor, Tensor, Tensor, Optional[tuple[Tensor, Tensor]]]],
    ],
    ddp_rank: int = 0,
    ddp_world_size: int = 1,
) -> tuple[float, dict[str, int]]:
    """Return geometric mean GEODE Krylov iteration count across the fixed validation suite.

    When `ddp_world_size > 1` with `torch.distributed` initialized, shards the validation cases
    across ranks and gathers identical merged results on every rank (2x faster val, keeps all GPUs active).
    """
    was_training = solver.training
    solver.eval()
    pcg_cases, saddle_cases = val_suite
    use_ddp = ddp_world_size > 1 and dist.is_available() and dist.is_initialized()
    local_map: dict[str, int] = {}

    for c_idx, (name, sc, st, graph, hier, rhs, lane, h64) in enumerate(pcg_cases):
        if use_ddp and (c_idx % ddp_world_size != ddp_rank):
            continue
        with torch.no_grad():
            op, _, _ = solver.build_operator(graph, hier)

        def precond(r: Tensor) -> Tensor:
            with torch.no_grad():
                return op.apply_physical(r)

        if h64 is not None:
            act_idx, H_act64 = h64
            with torch.no_grad():
                _, it_geo, _ = _pcg_solve(
                    lambda v: _apply_precomputed_hessian64(v, act_idx, H_act64),
                    rhs,
                    precond,
                    sc.free_mask,
                    max_iters=160,
                    tol=1e-6,
                    lane_mask=lane,
                )
        else:
            hvp_fn = sc.build_cached_hvp(st)
            with torch.enable_grad():
                _, it_geo, _ = _pcg_solve(
                    lambda v: hvp_fn(v.detach()).detach() + 1e-6 * (v.detach() * lane),
                    rhs,
                    precond,
                    sc.free_mask,
                    max_iters=160,
                    tol=1e-6,
                    lane_mask=lane,
                )
        local_map[name] = max(int(it_geo), 1)

    n_pcg = len(pcg_cases)
    for s_idx, (name, prob, p_hier, d_hier, rhs_u, rhs_p, lane_u, lane_p, h64_a) in enumerate(saddle_cases):
        if use_ddp and ((n_pcg + s_idx) % ddp_world_size != ddp_rank):
            continue
        with torch.no_grad():
            saddle_op = solver.build_saddle_point_operator(
                prob.primal_graph, p_hier, -rhs_u, prob.dual_graph, d_hier, -rhs_p
            )

        def precond_sad(ru: Tensor, rp: Tensor) -> tuple[Tensor, Tensor]:
            with torch.no_grad():
                zu, zp = saddle_op.apply_physical(ru, rp)
                return zu * lane_u, zp * lane_p

        if h64_a is not None:
            act_u, H_a64 = h64_a
            with torch.no_grad():
                def matvec_sad_fast(u: Tensor, p: Tensor) -> tuple[Tensor, Tensor]:
                    au = _apply_precomputed_hessian64(u, act_u, H_a64)
                    return au + prob.apply_Bt(p), prob.apply_B(u) - prob.apply_C(p)

                _, _, it_geo, _ = _minres_solve(
                    matvec_sad_fast, rhs_u, rhs_p, precond_sad, max_iters=180, tol=1e-5
                )
        else:
            cached_mv = prob.make_cached_matvec()

            def matvec_sad(u: Tensor, p: Tensor) -> tuple[Tensor, Tensor]:
                ku, kp = cached_mv(u.detach(), p.detach())
                return ku.detach(), kp.detach()

            _, _, it_geo, _ = _minres_solve(
                matvec_sad, rhs_u, rhs_p, precond_sad, max_iters=180, tol=1e-5
            )
        local_map[name] = max(int(it_geo), 1)

    if use_ddp:
        gathered: list[Optional[dict[str, int]]] = [None] * ddp_world_size
        dist.all_gather_object(gathered, local_map)
        iters_map: dict[str, int] = {}
        # Preserve deterministic case ordering across ranks
        ordered_names = [c[0] for c in pcg_cases] + [c[0] for c in saddle_cases]
        merged_raw: dict[str, int] = {}
        for part in gathered:
            if part is not None:
                merged_raw.update(part)
        for nm in ordered_names:
            if nm in merged_raw:
                iters_map[nm] = merged_raw[nm]
    else:
        iters_map = local_map

    log_sum = sum(math.log(float(v)) for v in iters_map.values())
    count = len(iters_map)
    if was_training:
        solver.train()
    gmean = math.exp(log_sum / float(max(count, 1)))
    return gmean, iters_map


def _sample_signature_batch(
    pool: list[_PoolEntry],
    batch_size: int,
    rng: random.Random,
    exclude_sigs: Optional[set[tuple]] = None,
) -> list[int]:
    """Sample `batch_size` pool indices grouped by `_entry_batch_signature` for maximal EBE Super-Graph fusion.

    Picks the primary signature bucket with probability proportional to its pool share, preserving
    uniform marginal coverage across every scene in `pool` while packing compatible hierarchies AND
    EBE cuBLAS compatibility keys `(has_fluid, has_extra_contact)` into 1 fused Super-Graph so SPH/IPC
    scenes never force regular EBE scenes onto slow sequential autograd HVP.
    When `exclude_sigs` is given (e.g. across micro-steps inside an `accum_steps` window), prefers
    unvisited signature buckets (matching either full `_entry_batch_signature` or `hierarchy_batch_signature`).
    """
    n_pool = len(pool)
    if batch_size <= 1 or n_pool <= 1:
        return [rng.randrange(n_pool)]
    if batch_size >= n_pool:
        return list(range(n_pool))

    sig_buckets: dict[tuple, list[int]] = {}
    for idx, entry in enumerate(pool):
        sig_buckets.setdefault(_entry_batch_signature(entry), []).append(idx)

    # Pick anchor index uniformly from unvisited signatures (falling back to full pool if all visited)
    if exclude_sigs:
        eligible = [
            idx
            for sig, b_idxs in sig_buckets.items()
            if (sig not in exclude_sigs and sig[0] not in exclude_sigs)
            for idx in b_idxs
        ]
        anchor_idx = rng.choice(eligible) if eligible else rng.randrange(n_pool)
    else:
        anchor_idx = rng.randrange(n_pool)
    anchor_sig = _entry_batch_signature(pool[anchor_idx])
    primary = sig_buckets[anchor_sig]
    if len(primary) >= batch_size:
        return rng.sample(primary, batch_size)

    chosen = list(primary)
    # Top up from remaining buckets preferring larger compatible buckets
    rem_buckets = [b for s, b in sig_buckets.items() if s != anchor_sig]
    rng.shuffle(rem_buckets)
    rem_buckets.sort(key=len, reverse=True)
    for b in rem_buckets:
        need = batch_size - len(chosen)
        if need <= 0:
            break
        if len(b) <= need:
            chosen.extend(b)
        else:
            chosen.extend(rng.sample(b, need))
    return chosen


def _aggregate_stage1_safe(
    entries_s1: list[tuple[Tensor, Tensor, Tensor]],
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Filter per-entry Stage-1 residual spikes (`r_sq >= 1e4`) without dropping Head-1 / Saddle / SGS."""
    if not entries_s1:
        z = torch.zeros((), dtype=dtype, device=device)
        return z, z, z
    l_t = torch.stack([t[0] for t in entries_s1])
    r_t = torch.stack([t[1] for t in entries_s1])
    d_t = torch.stack([t[2] for t in entries_s1])
    ok = torch.isfinite(l_t) & torch.isfinite(r_t) & (r_t < 1.0e4)
    ok_f = ok.to(dtype)
    cnt = ok_f.sum()
    denom = cnt.clamp_min(1.0)
    z_vec = torch.zeros_like(l_t)
    loss_s1 = torch.where(ok, l_t, z_vec).sum() / denom
    rel_res_sq = torch.where(ok, r_t, z_vec).sum() / denom
    drop_mean = torch.where(ok, d_t, z_vec).sum() / denom
    return loss_s1, rel_res_sq, drop_mean


def _ddp_context(ddp_enabled: bool) -> tuple[bool, int, int]:
    """Return `(is_ddp, rank, world_size)` for active `torch.distributed` process groups."""
    if ddp_enabled and dist.is_available() and dist.is_initialized():
        ws = dist.get_world_size()
        if ws > 1:
            return True, dist.get_rank(), ws
    return False, 0, 1


@torch.no_grad()
def _broadcast_solver_state(solver: GeodeSolver, src: int = 0) -> None:
    """Broadcast all solver parameters & buffers from rank `src` so every DDP rank stays identical."""
    for p in solver.parameters():
        dist.broadcast(p.data, src=src)
    for b in solver.buffers():
        dist.broadcast(b.data, src=src)


def train_geode(
    solver: GeodeSolver,
    cfg: Optional[TrainConfig] = None,
) -> dict[str, Any]:
    """Train GEODE 0003 unsupervised via Decoupled Spectral Operator-Fusion + 19-Domain Curriculum.

    Supports single-device training and deadlock-proof Multi-GPU Synchronous DDP (`nccl` / `gloo`)
    with Multi-RHS probes (`pcg_num_probes`), batched Saddle/SGS Super-Graphs, deferred GPU Jacobi
    pool refreshes, and rank-sharded deterministic FP64 validation.
    """
    cfg = cfg or TrainConfig()
    device = torch.device(cfg.device)
    if device.type == "cuda":
        _ensure_safe_cuda_linalg_backend(device)
    solver.to(device)
    solver.train()

    is_ddp, ddp_rank, ddp_world_size = _ddp_context(cfg.ddp_enabled)
    is_main = ddp_rank == 0
    if is_ddp:
        _broadcast_solver_state(solver, src=0)

    rank_seed = int(cfg.seed) + 1009 * ddp_rank
    rng = random.Random(rank_seed)
    torch.manual_seed(rank_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(rank_seed)

    accum_steps = max(1, min(int(cfg.accum_steps), max(int(cfg.total_steps), 1)))
    num_opt_steps = max(1, math.ceil(cfg.total_steps / float(accum_steps)))
    optimizer, scheduler = _make_geode_optimizer(solver, cfg, num_opt_steps)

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
    saddle_pool: list[_SaddlePoolEntry] = []
    sgs_pool: list[tuple[Tensor, SheafEdgeBatch, Tensor, Tensor, Tensor, Tensor]] = []

    history: dict[str, Any] = {
        "step": [],
        "loss": [],
        "rel_res": [],
        "energy_drop_ratio": [],
        "precond_err": [],
        "pcg_log_ratio": [],
        "saddle_loss": [],
        "sgs_loss": [],
        "step_ms": [],
        "scenes_per_sec": [],
        "val_step": [],
        "val_gmean_iters": [],
        "val_domain_iters": {},
        "val_stage1_ratio": [],
    }
    t0 = time.perf_counter()

    # Fixed deterministic validation suites guarantee Head-1 AND Stage-1 can NEVER regress below step-0 init!
    train_stage1 = scfg.use_momentum_head and solver.mom_enc is not None and solver.mom_head is not None
    val_every = cfg.val_every
    if val_every == 0 and cfg.total_steps >= 100:
        val_every = max(50, cfg.total_steps // 10)
    val_suite = (
        _build_validation_suite(solver, device, precompute_hessians=cfg.val_precompute_hessians)
        if val_every > 0
        else None
    )
    s1_val_suite = _build_stage1_val_suite(device) if (val_every > 0 and train_stage1) else None
    init_head1_state: Optional[dict[str, Tensor]] = None
    best_val_score = float("inf")
    best_head1_state: Optional[dict[str, Tensor]] = None
    init_stage1_state: Optional[dict[str, Tensor]] = None
    best_s1_score = 1.0  # Exact analytical score of step-0 zero-init mom_head (ratio == 1.0 vs pure SPD)
    best_stage1_state: Optional[dict[str, Tensor]] = None
    head1_ema = _Head1Ema(solver, cfg.head1_ema_decay) if cfg.head1_ema_decay > 0.0 else None

    def _record_val(
        step_idx: int, score: float, vmap: dict[str, int], tag: str, s1_ratio: Optional[float] = None
    ) -> None:
        history["val_step"].append(float(step_idx))
        history["val_gmean_iters"].append(score)
        for dom_k, it_v in vmap.items():
            history["val_domain_iters"].setdefault(dom_k, []).append(int(it_v))
        if s1_ratio is not None:
            history["val_stage1_ratio"].append(float(s1_ratio))
        if is_main and cfg.log_every > 0:
            summary = " ".join(f"{k}={v}" for k, v in vmap.items())
            s1_txt = f" s1={s1_ratio:.3f} (best={best_s1_score:.3f})" if s1_ratio is not None else ""
            print(
                f"[GEODE {GEODE_MODEL_VERSION} val  step {step_idx:4d}] "
                f"gmean={score:.2f} (best={best_val_score:.2f}){s1_txt}{tag} | {summary}",
                flush=True,
            )

    if val_suite is not None:
        init_head1_state = _snapshot_head1_state(solver)
        if train_stage1:
            init_stage1_state = _snapshot_stage1_state(solver)
        best_val_score, val_map0 = _evaluate_validation_suite(
            solver, val_suite, ddp_rank=ddp_rank, ddp_world_size=ddp_world_size
        )
        _record_val(0, best_val_score, val_map0, "", s1_ratio=(1.0 if train_stage1 else None))

    optimizer.zero_grad(set_to_none=True)
    accum_count = 0
    window_had_valid = False
    window_sigs: set[tuple] = set()
    batch_size = max(1, min(int(cfg.batch_size), len(pool)))
    num_probes = max(1, int(cfg.pcg_num_probes))
    sad_batch_sz = max(1, int(cfg.saddle_batch_size))
    sgs_batch_sz = max(1, int(cfg.sgs_batch_size))
    max_age = max(1, int(cfg.max_scene_age))
    defer_refresh = bool(cfg.defer_pool_refresh) and batch_size > 1
    compiled_active = False
    if cfg.compile_operator and device.type == "cuda":
        compiled_active = set_compiled_kernels(True)

    try:
        for step in range(1, cfg.total_steps + 1):
            t_step0 = time.perf_counter()
            frac = step / max(cfg.total_steps, 1)
            stage = 0 if frac < 0.25 else (1 if frac < 0.55 else 2)
            is_opt_step = (step % accum_steps == 0) or (step == cfg.total_steps)

            idxs = _sample_signature_batch(
                pool, batch_size, rng, exclude_sigs=window_sigs if accum_steps > 1 else None
            )
            if accum_steps > 1 and idxs:
                window_sigs.add(_entry_batch_signature(pool[idxs[0]]))
            sampled_entries: list[tuple[int, _PoolEntry]] = []
            for idx in idxs:
                entry = pool[idx]
                if entry.age >= max_age or rng.random() < cfg.reset_prob:
                    entry = _sample_procedural_scene(stage, rng, device, scfg.num_levels, **hier_kwargs)
                    pool[idx] = entry
                sampled_entries.append((idx, entry))

            # Group sampled scenes by (hierarchy_signature, ebe_key) so SPH/IPC never poison EBE Super-Graphs!
            s1_buckets: dict[tuple, list[tuple[int, _PoolEntry]]] = {}
            for idx, entry in sampled_entries:
                s1_buckets.setdefault(_entry_batch_signature(entry), []).append((idx, entry))

            valid_entries: list[
                tuple[int, _PoolEntry, UnifiedState, UnifiedState, SheafGraph, AmgHierarchy, Tensor, Tensor, Tensor]
            ] = []
            reusable_super: dict[tuple, tuple[SheafGraph, AmgHierarchy]] = {}
            for sig_k, grp in s1_buckets.items():
                res_grp, _, pre_super = _run_stage1_rollout_batched(
                    solver,
                    [e for _, e in grp],
                    stage,
                    cfg,
                    train_stage1,
                    device,
                    batched_precond_refresh=True,
                )
                all_ok_grp = True
                for (idx, entry), (ok, st_f, st_p, g_p, h_p, l_stg1, r_sq, drop_r) in zip(grp, res_grp):
                    if not ok or st_p is None or g_p is None or h_p is None:
                        pool[idx] = _sample_procedural_scene(stage, rng, device, scfg.num_levels, **hier_kwargs)
                        all_ok_grp = False
                        continue
                    valid_entries.append((idx, entry, st_f, st_p, g_p, h_p, l_stg1, r_sq, drop_r))
                if all_ok_grp and pre_super is not None:
                    reusable_super[sig_k] = pre_super

            step_ok = False
            if valid_entries:
                n_v = len(valid_entries)
                ref_dtype = valid_entries[0][2].x.dtype
                loss_stage1, rel_res_sq, drop_mean = _aggregate_stage1_safe(
                    [(v[6], v[7], v[8]) for v in valid_entries], ref_dtype, device
                )

                loss_precond = torch.zeros((), dtype=ref_dtype, device=device)
                loss_pcg = torch.zeros((), dtype=ref_dtype, device=device)
                precond_err_t = torch.zeros((), dtype=ref_dtype, device=device)
                if cfg.lambda_precond > 0.0 or cfg.lambda_pcg > 0.0:
                    if n_v == 1:
                        _, entry0, _, st_p0, g_p0, h_p0, _, _, _ = valid_entries[0]
                        ctx0 = _prepare_supergraph_spectral_context(
                            [(entry0.scene, st_p0, g_p0, h_p0)],
                            rng,
                            pcg_unroll_iters=cfg.pcg_unroll_iters,
                            num_probes=num_probes,
                        )
                        loss_precond, loss_pcg, precond_err_t = _eval_supergraph_spectral_loss(
                            solver,
                            ctx0,
                            pcg_unroll_iters=cfg.pcg_unroll_iters,
                            lambda_precond=cfg.lambda_precond,
                            lambda_pcg=cfg.lambda_pcg,
                        )
                    else:
                        # Group structurally & EBE-compatible hierarchies into Disjoint-Union Super-Graphs!
                        buckets: dict[tuple, list[tuple[UnifiedScene, UnifiedState, SheafGraph, AmgHierarchy]]] = {}
                        for _, ent, _, st_p, g_p, h_p, _, _, _ in valid_entries:
                            sig = (hierarchy_batch_signature(h_p), _scene_ebe_key(ent.scene))
                            buckets.setdefault(sig, []).append((ent.scene, st_p, g_p, h_p))
                        for sig_b, b_items in buckets.items():
                            w_b = float(len(b_items)) / float(n_v)
                            pre_m = (
                                reusable_super.get(sig_b)
                                if (sig_b in reusable_super and len(b_items) == len(s1_buckets.get(sig_b, ())))
                                else None
                            )
                            ctx_b = _prepare_supergraph_spectral_context(
                                b_items,
                                rng,
                                pcg_unroll_iters=cfg.pcg_unroll_iters,
                                pre_merged=pre_m,
                                num_probes=num_probes,
                            )
                            lp_b, lpcg_b, pe_b = _eval_supergraph_spectral_loss(
                                solver,
                                ctx_b,
                                pcg_unroll_iters=cfg.pcg_unroll_iters,
                                lambda_precond=cfg.lambda_precond,
                                lambda_pcg=cfg.lambda_pcg,
                            )
                            loss_precond = loss_precond + w_b * lp_b
                            loss_pcg = loss_pcg + w_b * lpcg_b
                            precond_err_t = precond_err_t + w_b * pe_b

                loss_saddle = torch.zeros((), dtype=ref_dtype, device=device)
                if cfg.lambda_saddle > 0.0 and (step % 4 == 0):
                    sad_entries: list[_SaddlePoolEntry] = []
                    if cfg.saddle_pool_size > 0:
                        sad_target = max(int(cfg.saddle_pool_size), sad_batch_sz)
                        while len(saddle_pool) < sad_target:
                            saddle_pool.append(_sample_saddle_entry(scfg, rng, device))
                        s_idxs = rng.sample(range(len(saddle_pool)), min(sad_batch_sz, len(saddle_pool)))
                        for s_idx in s_idxs:
                            se = saddle_pool[s_idx]
                            if se.age >= max(8, max_age // 2) or rng.random() < cfg.reset_prob:
                                se = _sample_saddle_entry(scfg, rng, device)
                                saddle_pool[s_idx] = se
                            else:
                                se.age += 1
                            sad_entries.append(se)
                    else:
                        sad_entries = [_sample_saddle_entry(scfg, rng, device) for _ in range(sad_batch_sz)]
                    loss_saddle = _saddle_schur_loss_batched(
                        solver,
                        sad_entries,
                        rng,
                        pcg_unroll_iters=min(cfg.pcg_unroll_iters, 4),
                        num_probes=num_probes,
                    ).to(ref_dtype)

                loss_sgs = torch.zeros((), dtype=ref_dtype, device=device)
                if cfg.lambda_sgs > 0.0 and solver.sgs_flux_head is not None and (step % 2 == 0):
                    loss_sgs = _sgs_flux_loss_batched(
                        solver, sgs_pool, sgs_batch_sz, rng, device
                    ).to(ref_dtype)

                loss = (
                    (loss_stage1 if train_stage1 else 0.0)
                    + cfg.lambda_precond * loss_precond
                    + cfg.lambda_pcg * loss_pcg
                    + cfg.lambda_saddle * loss_saddle
                    + cfg.lambda_sgs * loss_sgs
                )

                # Single packed scalar transfer instead of per-entry .item() GPU-CPU syncs
                pack_list = [
                    loss.detach(),
                    rel_res_sq.detach(),
                    drop_mean.detach(),
                    precond_err_t.detach(),
                    loss_pcg.detach(),
                    loss_saddle.detach(),
                    loss_sgs.detach(),
                    *(v[7].detach() for v in valid_entries),
                ]
                unpacked = torch.stack(pack_list).tolist()
                loss_val, rel_res_sq_val, drop_val, precond_err_val, pcg_val, sad_val, sgs_val = unpacked[:7]
                per_entry_res_sq = unpacked[7:]

                if math.isfinite(loss_val):
                    step_ok = True
                    if loss.requires_grad:
                        (loss / float(accum_steps)).backward()
                        accum_count += 1
                        window_had_valid = True

                    for (idx, ent, st_f, *_), rsq_i in zip(valid_entries, per_entry_res_sq):
                        if math.isfinite(rsq_i) and rsq_i < 5.0:
                            pool[idx] = _advance_scene_tick(
                                ent, st_f, scfg.num_levels, defer_refresh=defer_refresh, **hier_kwargs
                            )
                        else:
                            pool[idx] = _sample_procedural_scene(stage, rng, device, scfg.num_levels, **hier_kwargs)

                    step_ms = (time.perf_counter() - t_step0) * 1e3
                    scenes_per_s = (float(n_v * ddp_world_size) / max(step_ms * 1e-3, 1e-6))
                    rel_res_val = math.sqrt(max(rel_res_sq_val, 0.0))
                    history["step"].append(float(step))
                    history["loss"].append(loss_val)
                    history["rel_res"].append(rel_res_val)
                    history["energy_drop_ratio"].append(drop_val)
                    history["precond_err"].append(precond_err_val)
                    history["pcg_log_ratio"].append(pcg_val)
                    history["saddle_loss"].append(sad_val)
                    history["sgs_loss"].append(sgs_val)
                    history["step_ms"].append(round(step_ms, 2))
                    history["scenes_per_sec"].append(round(scenes_per_s, 1))

                    if is_main and cfg.log_every > 0 and (step % cfg.log_every == 0 or step == 1 or step == cfg.total_steps):
                        elapsed = time.perf_counter() - t0
                        dom_lbl = valid_entries[0][1].domain if n_v == 1 else f"B{n_v}xK{num_probes}"
                        ddp_tag = f"x{ddp_world_size}GPU" if ddp_world_size > 1 else ""
                        print(
                            f"[GEODE {GEODE_MODEL_VERSION} step {step:4d}/{cfg.total_steps} | stg {stage} | {dom_lbl}{ddp_tag}] "
                            f"loss={loss_val:+.4f} | rel_res={rel_res_val:.4f} | "
                            f"spec={precond_err_val:.3f} | pcgA={pcg_val:+.3f} | "
                            f"sad={sad_val:+.3f} | {scenes_per_s:.0f} sc/s | "
                            f"lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s",
                            flush=True,
                        )
                else:
                    for idx, *_ in valid_entries:
                        pool[idx] = _sample_procedural_scene(stage, rng, device, scfg.num_levels, **hier_kwargs)

            # Deadlock-proof deterministic optimizer boundary across all DDP ranks
            if is_ddp:
                if is_opt_step:
                    stepped = _safe_optimizer_step(
                        solver.parameters(),
                        optimizer,
                        scheduler,
                        cfg.grad_clip,
                        ddp_world_size=ddp_world_size,
                        local_valid=window_had_valid,
                    )
                    if stepped and head1_ema is not None:
                        head1_ema.update(solver)
                    accum_count = 0
                    window_had_valid = False
                    window_sigs.clear()
            elif step_ok and (accum_count >= accum_steps or step == cfg.total_steps):
                stepped = _safe_optimizer_step(solver.parameters(), optimizer, scheduler, cfg.grad_clip)
                if stepped and head1_ema is not None:
                    head1_ema.update(solver)
                accum_count = 0
                window_had_valid = False
                window_sigs.clear()

            if val_suite is not None and step % val_every == 0 and step < cfg.total_steps:
                if head1_ema is not None:
                    val_score, val_map, used_ema, cand_h1 = head1_ema.evaluate_best(
                        solver, val_suite, ddp_rank=ddp_rank, ddp_world_size=ddp_world_size
                    )
                else:
                    val_score, val_map = _evaluate_validation_suite(
                        solver, val_suite, ddp_rank=ddp_rank, ddp_world_size=ddp_world_size
                    )
                    used_ema = False
                    cand_h1 = _snapshot_head1_state(solver)
                improved = val_score < best_val_score
                if improved:
                    best_val_score = val_score
                    best_head1_state = cand_h1
                s1_ratio: Optional[float] = None
                if s1_val_suite is not None:
                    s1_ratio, _ = _evaluate_stage1_val_suite(
                        solver, s1_val_suite, ddp_rank=ddp_rank, ddp_world_size=ddp_world_size
                    )
                    if s1_ratio < best_s1_score:
                        best_s1_score = s1_ratio
                        best_stage1_state = _snapshot_stage1_state(solver)
                tag = (" *BEST/EMA*" if used_ema else " *BEST*") if improved else (" (EMA)" if used_ema else "")
                _record_val(step, val_score, val_map, tag, s1_ratio=s1_ratio)

        if (not is_ddp) and accum_count > 0:
            stepped = _safe_optimizer_step(solver.parameters(), optimizer, None, cfg.grad_clip)
            if stepped and head1_ema is not None:
                head1_ema.update(solver)

        if val_suite is not None:
            if head1_ema is not None:
                val_score, val_map, used_ema, cand_h1 = head1_ema.evaluate_best(
                    solver, val_suite, ddp_rank=ddp_rank, ddp_world_size=ddp_world_size
                )
            else:
                val_score, val_map = _evaluate_validation_suite(
                    solver, val_suite, ddp_rank=ddp_rank, ddp_world_size=ddp_world_size
                )
                used_ema = False
                cand_h1 = _snapshot_head1_state(solver)
            improved = val_score < best_val_score
            if improved:
                best_val_score = val_score
                best_head1_state = cand_h1
            s1_ratio = None
            if s1_val_suite is not None:
                s1_ratio, _ = _evaluate_stage1_val_suite(
                    solver, s1_val_suite, ddp_rank=ddp_rank, ddp_world_size=ddp_world_size
                )
                if s1_ratio < best_s1_score:
                    best_s1_score = s1_ratio
                    best_stage1_state = _snapshot_stage1_state(solver)
            tag = (" *BEST/EMA*" if used_ema else " *BEST*") if improved else (" (EMA)" if used_ema else "")
            _record_val(cfg.total_steps, val_score, val_map, tag, s1_ratio=s1_ratio)
    finally:
        if compiled_active:
            set_compiled_kernels(False)

    # Restore best validated Head-1 SPD weights AND best validated Stage-1 momentum/GRU weights
    # (falling back to step-0 zero-init so neither Head-1 nor Stage-1 can ever regress below Init),
    # while preserving final cosine-annealed Metriplectic SGS heads!
    if best_head1_state is not None:
        _restore_head1_state(solver, best_head1_state, device)
    elif init_head1_state is not None:
        _restore_head1_state(solver, init_head1_state, device)
    if best_stage1_state is not None:
        _restore_stage1_state(solver, best_stage1_state, device)
    elif init_stage1_state is not None:
        _restore_stage1_state(solver, init_stage1_state, device)

    if is_ddp:
        _broadcast_solver_state(solver, src=0)

    solver.eval()
    return history


def _safe_optimizer_step(
    parameters,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[object],
    grad_clip: float,
    ddp_world_size: int = 1,
    local_valid: bool = True,
) -> bool:
    """Clip gradients and step optimizer only if the total gradient norm is finite.

    When `ddp_world_size > 1`, packs all trainable parameter gradients into ONE contiguous flat
    tensor (`~12.4 KB` for Nano), executes ONE `dist.all_reduce(SUM)` (~15 us over NCCL/PCIe),
    aggregates valid-rank participation cleanly without deadlocks, and applies identical updates
    across every rank.
    """
    all_params = [p for p in parameters if p.requires_grad]
    if not all_params:
        optimizer.zero_grad(set_to_none=True)
        return False

    use_ddp = ddp_world_size > 1 and dist.is_available() and dist.is_initialized()
    if use_ddp:
        dev = all_params[0].device
        dtype = all_params[0].dtype
        flat_parts: list[Tensor] = []
        local_ok = bool(local_valid)
        has_any_grad = False
        for p in all_params:
            if p.grad is None:
                flat_parts.append(torch.zeros(p.numel(), dtype=dtype, device=dev))
            else:
                has_any_grad = True
                g = p.grad.detach().reshape(-1)
                if not bool(torch.isfinite(g).all().item()):
                    local_ok = False
                flat_parts.append(g)
        local_ok = local_ok and has_any_grad
        flat = torch.cat(flat_parts, dim=0)
        if not local_ok:
            flat.zero_()

        valid_cnt = torch.tensor([1.0 if local_ok else 0.0], dtype=torch.float32, device=dev)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        dist.all_reduce(valid_cnt, op=dist.ReduceOp.SUM)
        n_valid = float(valid_cnt.item())
        if n_valid < 0.5:
            optimizer.zero_grad(set_to_none=True)
            return False
        flat.div_(n_valid)

        offset = 0
        for p in all_params:
            n = p.numel()
            chunk = flat[offset : offset + n].view_as(p)
            if p.grad is None:
                p.grad = chunk.clone()
            else:
                p.grad.copy_(chunk)
            offset += n
        params = all_params
    else:
        if not local_valid:
            optimizer.zero_grad(set_to_none=True)
            return False
        params = [p for p in all_params if p.grad is not None]
        if not params:
            optimizer.zero_grad(set_to_none=True)
            return False

    grad_norm = torch.nn.utils.clip_grad_norm_(params, grad_clip)
    if not bool(torch.isfinite(grad_norm).item()):
        optimizer.zero_grad(set_to_none=True)
        return False
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return True


def _ensure_safe_cuda_linalg_backend(device: Optional[torch.device] = None) -> str:
    """Prefer cuSOLVER over MAGMA on CUDA to avoid missing `sm_75` (Tesla T4) MAGMA kernels.

    In CUDA 12.8+/13.0 PyTorch wheels on Kaggle T4 x2, MAGMA lacks `sm_75` device images for
    certain `torch.linalg` kernels (`cudaErrorNoKernelImageForDevice`), whereas cuSOLVER and
    cuBLAS retain full Turing support. Setting both `TORCH_LINALG_PREFER_CUSOLVER=1` (inherited
    by child GPU workers) and `torch.backends.cuda.preferred_linalg_library('cusolver')` provides
    defense in depth alongside our cuBLAS `solve_triangular` coarsest solve.
    """
    os.environ.setdefault("TORCH_LINALG_PREFER_CUSOLVER", "1")
    if device is not None and device.type != "cuda":
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    try:
        if hasattr(torch.backends, "cuda") and hasattr(
            torch.backends.cuda, "preferred_linalg_library"
        ):
            torch.backends.cuda.preferred_linalg_library("cusolver")
            lib = torch.backends.cuda.preferred_linalg_library()
            return getattr(lib, "name", str(lib)).lower()
    except Exception:
        pass
    return "default"


def configure_kaggle_runtime(num_workers: int = 1) -> dict[str, int | str]:
    """Configure CPU thread pinning, VRAM allocator, and safe CUDA linalg backend for Kaggle T4 x2.

    When running 2 concurrent GPU worker processes (e.g. 2-GPU NCCL DDP Nano training or 2-GPU
    sharded benchmarking), pinning each process to 2 intra-op threads and 1 inter-op thread
    eliminates spin contention on 4 vCPUs while preserving full FP32/FP64 Krylov precision.
    """
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    cpu_cnt = os.cpu_count() or 4
    workers = max(1, int(num_workers))
    threads = max(1, min(2 if workers >= 2 else 4, cpu_cnt // workers))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(threads)
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if torch.cuda.is_available():
        try:
            torch.backends.cudnn.benchmark = True
        except Exception:
            pass
    linalg_backend = _ensure_safe_cuda_linalg_backend()
    return {
        "cpu_count": cpu_cnt,
        "num_workers": workers,
        "torch_threads": threads,
        "linalg_backend": linalg_backend,
    }


def _find_free_local_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ddp_train_worker(
    rank: int,
    world_size: int,
    model_cfg: GeodeConfig,
    train_cfg: TrainConfig,
    gpu_ids: tuple[int, ...],
    backend: str,
    master_port: int,
    out_path: str,
) -> None:
    """Top-level picklable worker for `launch_ddp_training` (works seamlessly from Jupyter/Kaggle!)."""
    configure_kaggle_runtime(num_workers=world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    if backend == "nccl" and gpu_ids:
        gpu_id = int(gpu_ids[rank])
        torch.cuda.set_device(gpu_id)
        dev_str = f"cuda:{gpu_id}"
    else:
        dev_str = "cpu"

    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    try:
        torch.manual_seed(int(train_cfg.seed))
        solver = GeodeSolver(model_cfg)
        cfg_rank = replace(train_cfg, device=dev_str, ddp_enabled=True)
        hist = train_geode(solver, cfg_rank)
        if rank == 0:
            payload = {
                "state_dict": {k: v.detach().cpu() for k, v in solver.state_dict().items()},
                "history": hist,
                "world_size": world_size,
                "backend": backend,
            }
            torch.save(payload, out_path)
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def launch_ddp_training(
    model_cfg: GeodeConfig,
    train_cfg: TrainConfig,
    *,
    world_size: Optional[int] = None,
    gpu_ids: Optional[tuple[int, ...]] = None,
    backend: Optional[str] = None,
) -> tuple[GeodeSolver, dict[str, Any]]:
    """Launch multi-GPU NCCL (or multi-rank CPU Gloo) Synchronous DDP training for a single GEODE tier.

    Safe to call directly from Jupyter/Kaggle notebooks (uses top-level `_ddp_train_worker` and a
    temporary checkpoint file instead of `/dev/shm` pipes). Automatically falls back to in-process
    `train_geode` when `world_size <= 1`.
    """
    use_cuda = str(train_cfg.device).startswith("cuda") and torch.cuda.is_available()
    if gpu_ids is None:
        gpu_ids = tuple(range(torch.cuda.device_count())) if use_cuda else ()
    if world_size is None:
        world_size = len(gpu_ids) if use_cuda else 1
    world_size = max(1, int(world_size))

    if world_size <= 1:
        solver = GeodeSolver(model_cfg)
        hist = train_geode(solver, train_cfg)
        return solver, hist

    chosen_backend = backend or ("nccl" if (use_cuda and len(gpu_ids) >= world_size) else "gloo")
    used_gpus = gpu_ids[:world_size] if chosen_backend == "nccl" else ()
    port = _find_free_local_port()

    fd, out_path = tempfile.mkstemp(prefix="geode_ddp_", suffix=".pt")
    os.close(fd)
    try:
        mp.spawn(
            _ddp_train_worker,
            args=(world_size, model_cfg, train_cfg, used_gpus, chosen_backend, port, out_path),
            nprocs=world_size,
            join=True,
        )
        saved = torch.load(out_path, map_location="cpu", weights_only=False)
        solver = GeodeSolver(model_cfg)
        solver.load_state_dict(saved["state_dict"])
        target_dev = torch.device(f"cuda:{used_gpus[0]}" if used_gpus else "cpu")
        solver.to(target_dev).eval()
        return solver, saved["history"]
    finally:
        if os.path.exists(out_path):
            try:
                os.remove(out_path)
            except OSError:
                pass


def _make_geode_optimizer(
    solver: GeodeSolver, cfg: TrainConfig, num_opt_steps: int
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """Construct Track 15 parameter-grouped AdamW (fused on CUDA, foreach on CPU) + CosineAnnealingLR."""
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
    is_cuda = any(p.is_cuda for p in solver.parameters())
    opt: Optional[torch.optim.Optimizer] = None
    if is_cuda:
        try:
            opt = torch.optim.AdamW(param_groups, fused=True)
        except (RuntimeError, TypeError):
            opt = None
    if opt is None:
        try:
            opt = torch.optim.AdamW(param_groups, foreach=True)
        except (RuntimeError, TypeError):
            opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_opt_steps, eta_min=cfg.min_lr)
    return opt, sched


def _eval_sgs_on_sample(
    solver: GeodeSolver,
    sgs_sample: tuple,
    device: torch.device,
) -> Tensor:
    """Evaluate Track 10/19 Metriplectic SGS + Optical Clumping loss on a shared fluid graph."""
    if solver.sgs_flux_head is None:
        return torch.zeros((), device=device)
    if solver.cfg.use_metriplectic_sgs:
        if len(sgs_sample) == 6:
            u0, edges, e_sgs0, u_target, e_target, beta_target = sgs_sample
            u_pred, e_pred, beta_pred, _ = solver.apply_metriplectic_sgs_with_clumping(
                u0, edges, dt=1.0 / 60.0, voxel_size=0.20, e_sgs=e_sgs0, compute_stats=False
            )
            du_ref = u_target - u0
            du_pred = u_pred - u0
            u_scale = (du_ref * du_ref).sum().clamp_min(1e-8)
            u_loss = ((du_pred - du_ref) ** 2).sum() / u_scale
            e_scale = (e_target * e_target).sum().clamp_min(1e-8)
            e_loss = ((e_pred - e_target) ** 2).sum() / e_scale
            b_scale = (beta_target * beta_target).sum().clamp_min(1e-6)
            b_loss = ((beta_pred - beta_target) ** 2).sum() / b_scale
            return u_loss + 0.25 * e_loss + 0.25 * b_loss
        u0, edges, e_sgs0, u_target, e_target = sgs_sample
        u_pred, e_pred, _ = solver.apply_metriplectic_sgs(
            u0, edges, dt=1.0 / 60.0, voxel_size=0.20, e_sgs=e_sgs0, compute_stats=False
        )
        du_ref = u_target - u0
        du_pred = u_pred - u0
        u_scale = (du_ref * du_ref).sum().clamp_min(1e-8)
        u_loss = ((du_pred - du_ref) ** 2).sum() / u_scale
        e_scale = (e_target * e_target).sum().clamp_min(1e-8)
        e_loss = ((e_pred - e_target) ** 2).sum() / e_scale
        return u_loss + 0.25 * e_loss
    u0, edges, _, u_target, *_ = sgs_sample
    u_pred, _ = solver.apply_sgs_flux(u0, edges, dt=1.0 / 60.0, voxel_size=0.20)
    du_ref = u_target - u0
    du_pred = u_pred - u0
    scale = (du_ref * du_ref).sum().clamp_min(1e-8)
    return ((du_pred - du_ref) ** 2).sum() / scale


def train_geode_multi_tier(
    solvers: dict[str, GeodeSolver],
    cfg: Optional[TrainConfig] = None,
) -> dict[str, dict[str, list[float]]]:
    """Co-train multiple GEODE 0003 tiers (e.g. `{'core': core, 'nano': nano}` on cuda:1) sharing ONE
    procedural scene pool, AMG hierarchy cache, Disjoint-Union Super-Graph, energy Hessian AD graph,
    initial probe HVPs, Saddle-Point pool, Metriplectic SGS+Clumping targets, and FP64 validation suite.

    Each tier maintains strictly independent weights, Stage-1 rollouts, optimizers, LR schedules,
    and fixed-validation best-checkpoint selection while amortizing >90% of CPU/physics overhead!
    """
    if not solvers:
        raise ValueError("train_geode_multi_tier requires at least one solver")
    if len(solvers) == 1:
        only_name, only_solver = next(iter(solvers.items()))
        return {only_name: train_geode(only_solver, cfg)}

    cfg = cfg or TrainConfig()
    device = torch.device(cfg.device)
    if device.type == "cuda":
        _ensure_safe_cuda_linalg_backend(device)
    tier_names = list(solvers.keys())
    lead_name = tier_names[0]
    lead_solver = solvers[lead_name]
    scfg = lead_solver.cfg

    for t in tier_names:
        solvers[t].to(device)
        solvers[t].train()

    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)

    accum_steps = max(1, min(int(cfg.accum_steps), max(int(cfg.total_steps), 1)))
    num_opt_steps = max(1, math.ceil(cfg.total_steps / float(accum_steps)))

    optimizers: dict[str, torch.optim.Optimizer] = {}
    schedulers: dict[str, torch.optim.lr_scheduler.LRScheduler] = {}
    accum_counts: dict[str, int] = {}
    train_stage1_map: dict[str, bool] = {}
    histories: dict[str, dict[str, list[float]]] = {}
    for t in tier_names:
        s = solvers[t]
        opt, sched = _make_geode_optimizer(s, cfg, num_opt_steps)
        opt.zero_grad(set_to_none=True)
        optimizers[t] = opt
        schedulers[t] = sched
        accum_counts[t] = 0
        train_stage1_map[t] = (
            s.cfg.use_momentum_head and s.mom_enc is not None and s.mom_head is not None
        )
        histories[t] = {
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
    saddle_pool: list[_SaddlePoolEntry] = []
    t0 = time.perf_counter()

    # Build ONE shared fixed deterministic validation suite (FP64 Hessians precomputed ONCE!)
    val_every = cfg.val_every
    if val_every == 0 and cfg.total_steps >= 100:
        val_every = max(50, cfg.total_steps // 10)
    val_suite = (
        _build_validation_suite(lead_solver, device, precompute_hessians=cfg.val_precompute_hessians)
        if val_every > 0
        else None
    )
    any_train_stage1 = any(train_stage1_map.values())
    s1_val_suite = _build_stage1_val_suite(device) if (val_every > 0 and any_train_stage1) else None
    init_head1_states: dict[str, dict[str, Tensor]] = {}
    best_val_scores: dict[str, float] = {t: float("inf") for t in tier_names}
    best_head1_states: dict[str, Optional[dict[str, Tensor]]] = {t: None for t in tier_names}
    init_stage1_states: dict[str, dict[str, Tensor]] = {}
    best_s1_scores: dict[str, float] = {t: 1.0 for t in tier_names}
    best_stage1_states: dict[str, Optional[dict[str, Tensor]]] = {t: None for t in tier_names}
    head1_emas: dict[str, Optional[_Head1Ema]] = {
        t: (_Head1Ema(solvers[t], cfg.head1_ema_decay) if cfg.head1_ema_decay > 0.0 else None)
        for t in tier_names
    }
    if val_suite is not None:
        for t in tier_names:
            init_head1_states[t] = _snapshot_head1_state(solvers[t])
            if train_stage1_map[t]:
                init_stage1_states[t] = _snapshot_stage1_state(solvers[t])
            sc_val, val_map0 = _evaluate_validation_suite(solvers[t], val_suite)
            best_val_scores[t] = sc_val
            histories[t]["val_step"].append(0.0)
            histories[t]["val_gmean_iters"].append(sc_val)
            if cfg.log_every > 0:
                summary0 = " ".join(f"{k}={v}" for k, v in val_map0.items())
                print(
                    f"[GEODE {GEODE_MODEL_VERSION} {t:4s} val  step    0] gmean={sc_val:.2f} | {summary0}",
                    flush=True,
                )

    batch_size = max(1, min(int(cfg.batch_size), len(pool)))
    window_sigs: set[tuple] = set()
    compiled_active = False
    if cfg.compile_operator and device.type == "cuda":
        compiled_active = set_compiled_kernels(True)

    try:
        for step in range(1, cfg.total_steps + 1):
            frac = step / max(cfg.total_steps, 1)
            stage = 0 if frac < 0.25 else (1 if frac < 0.55 else 2)

            idxs = _sample_signature_batch(
                pool, batch_size, rng, exclude_sigs=window_sigs if accum_steps > 1 else None
            )
            if accum_steps > 1 and idxs:
                window_sigs.add(_entry_batch_signature(pool[idxs[0]]))
            sampled_entries: list[tuple[int, _PoolEntry]] = []
            for idx in idxs:
                entry = pool[idx]
                if entry.age >= 10 or rng.random() < cfg.reset_prob:
                    entry = _sample_procedural_scene(stage, rng, device, scfg.num_levels, **hier_kwargs)
                    pool[idx] = entry
                sampled_entries.append((idx, entry))

            # 1. Lead-tier BATCHED Stage-1 rollout determines valid batch items & shared Super-Graphs
            s1_buckets: dict[tuple, list[tuple[int, _PoolEntry]]] = {}
            for idx, entry in sampled_entries:
                s1_buckets.setdefault(_entry_batch_signature(entry), []).append((idx, entry))

            lead_valid: list[
                tuple[int, _PoolEntry, UnifiedState, UnifiedState, SheafGraph, AmgHierarchy, Tensor, Tensor, Tensor]
            ] = []
            reusable_s1_packs: dict[tuple, tuple[list[_PoolEntry], Optional[tuple[SheafGraph, AmgHierarchy, MergedSceneBatch]]]] = {}
            reusable_super: dict[tuple, tuple[SheafGraph, AmgHierarchy]] = {}
            for sig_k, grp in s1_buckets.items():
                grp_entries = [e for _, e in grp]
                res_grp, merged_pack, pre_super = _run_stage1_rollout_batched(
                    lead_solver,
                    grp_entries,
                    stage,
                    cfg,
                    train_stage1_map[lead_name],
                    device,
                    batched_precond_refresh=True,
                )
                valid_grp_entries: list[_PoolEntry] = []
                all_ok_grp = True
                for (idx, entry), (ok, st_f, st_p, g_p, h_p, l_stg1, r_sq, drop_r) in zip(grp, res_grp):
                    if not ok or st_p is None or g_p is None or h_p is None:
                        pool[idx] = _sample_procedural_scene(stage, rng, device, scfg.num_levels, **hier_kwargs)
                        all_ok_grp = False
                        continue
                    lead_valid.append((idx, entry, st_f, st_p, g_p, h_p, l_stg1, r_sq, drop_r))
                    valid_grp_entries.append(entry)
                if valid_grp_entries:
                    reusable_s1_packs[sig_k] = (valid_grp_entries, merged_pack if all_ok_grp else None)
                if all_ok_grp and pre_super is not None:
                    reusable_super[sig_k] = pre_super

            if not lead_valid:
                continue

            n_v = len(lead_valid)
            ref_dtype = lead_valid[0][2].x.dtype

            # 2. Prepare SHARED Disjoint-Union Super-Graph spectral/PCG contexts ONCE for all tiers
            shared_ctxs: list[tuple[float, _SuperGraphSpectralContext]] = []
            if cfg.lambda_precond > 0.0 or cfg.lambda_pcg > 0.0:
                if n_v == 1:
                    _, ent0, _, st_p0, g_p0, h_p0, _, _, _ = lead_valid[0]
                    shared_ctxs.append(
                        (
                            1.0,
                            _prepare_supergraph_spectral_context(
                                [(ent0.scene, st_p0, g_p0, h_p0)], rng, pcg_unroll_iters=cfg.pcg_unroll_iters
                            ),
                        )
                    )
                else:
                    buckets: dict[tuple, list[tuple[UnifiedScene, UnifiedState, SheafGraph, AmgHierarchy]]] = {}
                    for _, ent, _, st_p, g_p, h_p, _, _, _ in lead_valid:
                        sig = (hierarchy_batch_signature(h_p), _scene_ebe_key(ent.scene))
                        buckets.setdefault(sig, []).append((ent.scene, st_p, g_p, h_p))
                    for sig_b, b_items in buckets.items():
                        pre_m = (
                            reusable_super.get(sig_b)
                            if (sig_b in reusable_super and len(b_items) == len(s1_buckets.get(sig_b, ())))
                            else None
                        )
                        shared_ctxs.append(
                            (
                                float(len(b_items)) / float(n_v),
                                _prepare_supergraph_spectral_context(
                                    b_items, rng, pcg_unroll_iters=cfg.pcg_unroll_iters, pre_merged=pre_m
                                ),
                            )
                        )

            # 3. Prepare SHARED Track 9/20 Saddle-Point contexts ONCE on step % 4 == 0
            sad_ctxs: Optional[tuple[_SuperGraphSpectralContext, _SuperGraphSpectralContext]] = None
            sad_iters = min(cfg.pcg_unroll_iters, 4)
            if cfg.lambda_saddle > 0.0 and (step % 4 == 0):
                if cfg.saddle_pool_size > 0:
                    if len(saddle_pool) < cfg.saddle_pool_size:
                        sad_entry = _sample_saddle_entry(scfg, rng, device)
                        saddle_pool.append(sad_entry)
                    else:
                        s_idx = rng.randrange(len(saddle_pool))
                        sad_entry = saddle_pool[s_idx]
                        if sad_entry.age >= 8 or rng.random() < cfg.reset_prob:
                            sad_entry = _sample_saddle_entry(scfg, rng, device)
                            saddle_pool[s_idx] = sad_entry
                        else:
                            sad_entry.age += 1
                else:
                    sad_entry = _sample_saddle_entry(scfg, rng, device)
                prob = sad_entry.problem
                sad_ctxs = (
                    _prepare_supergraph_spectral_context(
                        [(prob.primal_scene, prob.primal_state, prob.primal_graph, sad_entry.primal_hier)],
                        rng,
                        pcg_unroll_iters=sad_iters,
                    ),
                    _prepare_supergraph_spectral_context(
                        [(prob.dual_scene, prob.dual_state, prob.dual_graph, sad_entry.dual_hier)],
                        rng,
                        pcg_unroll_iters=sad_iters,
                    ),
                )

            # 4. Prepare SHARED Track 10/19 Metriplectic SGS+Clumping fluid graph ONCE on step % 2 == 0
            sgs_sample: Optional[tuple] = None
            if cfg.lambda_sgs > 0.0 and (step % 2 == 0) and any(
                solvers[t].sgs_flux_head is not None for t in tier_names
            ):
                bn = rng.choice([4, 5, 6] if device.type == "cuda" else [4])
                sgs_sample = make_metriplectic_clumping_fluid_graph(
                    nx=bn, ny=bn, nz=bn, voxel_size=0.20, dt=1.0 / 60.0, seed=rng.randint(0, 100_000), device=device
                )

            # 5. Evaluate & backprop independently per tier on the shared physics contexts!
            lead_res_vals: Optional[list[float]] = None
            lead_ok_step = False
            any_stepped_lead = False
            for t in tier_names:
                s = solvers[t]
                if t == lead_name:
                    loss_stage1, rel_res_sq, drop_mean = _aggregate_stage1_safe(
                        [(v[6], v[7], v[8]) for v in lead_valid], ref_dtype, device
                    )
                elif train_stage1_map[t]:
                    s1_triples: list[tuple[Tensor, Tensor, Tensor]] = []
                    for _, (grp_ents, pre_pack) in reusable_s1_packs.items():
                        res_t, _, _ = _run_stage1_rollout_batched(
                            s,
                            grp_ents,
                            stage,
                            cfg,
                            True,
                            device,
                            pre_merged=pre_pack,
                            need_precond_state=False,
                        )
                        for ok_t, _, _, _, _, l_s1_t, r_sq_t, dr_t in res_t:
                            if ok_t:
                                s1_triples.append((l_s1_t, r_sq_t, dr_t))
                    loss_stage1, rel_res_sq, drop_mean = _aggregate_stage1_safe(
                        s1_triples, ref_dtype, device
                    )
                else:
                    loss_stage1 = torch.zeros((), dtype=ref_dtype, device=device)
                    rel_res_sq = torch.zeros((), dtype=ref_dtype, device=device)
                    drop_mean = torch.zeros((), dtype=ref_dtype, device=device)

                loss_precond = torch.zeros((), dtype=ref_dtype, device=device)
                loss_pcg = torch.zeros((), dtype=ref_dtype, device=device)
                precond_err_t = torch.zeros((), dtype=ref_dtype, device=device)
                for w_b, ctx_b in shared_ctxs:
                    lp_b, lpcg_b, pe_b = _eval_supergraph_spectral_loss(
                        s,
                        ctx_b,
                        pcg_unroll_iters=cfg.pcg_unroll_iters,
                        lambda_precond=cfg.lambda_precond,
                        lambda_pcg=cfg.lambda_pcg,
                    )
                    loss_precond = loss_precond + w_b * lp_b
                    loss_pcg = loss_pcg + w_b * lpcg_b
                    precond_err_t = precond_err_t + w_b * pe_b

                loss_saddle = torch.zeros((), dtype=ref_dtype, device=device)
                if sad_ctxs is not None:
                    lh_u, lpcg_u, _ = _eval_supergraph_spectral_loss(
                        s, sad_ctxs[0], pcg_unroll_iters=sad_iters, lambda_precond=1.0, lambda_pcg=1.0
                    )
                    lh_p, lpcg_p, _ = _eval_supergraph_spectral_loss(
                        s, sad_ctxs[1], pcg_unroll_iters=sad_iters, lambda_precond=1.0, lambda_pcg=1.0
                    )
                    loss_saddle = (0.5 * (lh_u + lh_p) + 0.40 * (lpcg_u + lpcg_p)).to(ref_dtype)

                loss_sgs = torch.zeros((), dtype=ref_dtype, device=device)
                if sgs_sample is not None and s.sgs_flux_head is not None:
                    loss_sgs = _eval_sgs_on_sample(s, sgs_sample, device).to(ref_dtype)

                loss = (
                    (loss_stage1 if train_stage1_map[t] else 0.0)
                    + cfg.lambda_precond * loss_precond
                    + cfg.lambda_pcg * loss_pcg
                    + cfg.lambda_saddle * loss_saddle
                    + cfg.lambda_sgs * loss_sgs
                )

                pack = [
                    loss.detach(),
                    rel_res_sq.detach(),
                    drop_mean.detach(),
                    precond_err_t.detach(),
                    loss_pcg.detach(),
                    loss_saddle.detach(),
                    loss_sgs.detach(),
                ]
                if t == lead_name:
                    pack.extend(v[7].detach() for v in lead_valid)
                unpacked = torch.stack(pack).tolist()
                loss_val, rel_res_sq_val, drop_val, precond_err_val, pcg_val, sad_val, sgs_val = unpacked[:7]
                if t == lead_name:
                    lead_res_vals = unpacked[7:]

                if math.isfinite(loss_val):
                    if t == lead_name:
                        lead_ok_step = True
                    if loss.requires_grad:
                        (loss / float(accum_steps)).backward()
                        accum_counts[t] += 1
                        if accum_counts[t] >= accum_steps or step == cfg.total_steps:
                            stepped = _safe_optimizer_step(
                                s.parameters(), optimizers[t], schedulers[t], cfg.grad_clip
                            )
                            ema_t = head1_emas[t]
                            if stepped and ema_t is not None:
                                ema_t.update(s)
                            accum_counts[t] = 0
                            if t == lead_name:
                                any_stepped_lead = True

                    rel_res_val = math.sqrt(max(rel_res_sq_val, 0.0))
                    h = histories[t]
                    h["step"].append(float(step))
                    h["loss"].append(loss_val)
                    h["rel_res"].append(rel_res_val)
                    h["energy_drop_ratio"].append(drop_val)
                    h["precond_err"].append(precond_err_val)
                    h["pcg_log_ratio"].append(pcg_val)
                    h["saddle_loss"].append(sad_val)
                    h["sgs_loss"].append(sgs_val)

                    if cfg.log_every > 0 and (step % cfg.log_every == 0 or step == 1 or step == cfg.total_steps):
                        elapsed = time.perf_counter() - t0
                        dom_lbl = lead_valid[0][1].domain if n_v == 1 else f"batch({n_v})"
                        print(
                            f"[GEODE {GEODE_MODEL_VERSION} {t:4s} step {step:4d}/{cfg.total_steps} | stg {stage} | {dom_lbl:12s}] "
                            f"loss={loss_val:+.4f} | rel_res={rel_res_val:.4f} | "
                            f"spec={precond_err_val:.3f} | pcgA={pcg_val:+.3f} | "
                            f"lr={schedulers[t].get_last_lr()[0]:.2e} | {elapsed:.1f}s",
                            flush=True,
                        )

            if any_stepped_lead:
                window_sigs.clear()

            # 6. Advance shared pool ONCE using lead-tier final rollout states
            if lead_ok_step and lead_res_vals is not None:
                for (idx, ent, st_f, *_), rsq_i in zip(lead_valid, lead_res_vals):
                    if math.isfinite(rsq_i) and rsq_i < 5.0:
                        pool[idx] = _advance_scene_tick(ent, st_f, scfg.num_levels, **hier_kwargs)
                    else:
                        pool[idx] = _sample_procedural_scene(stage, rng, device, scfg.num_levels, **hier_kwargs)
            else:
                for idx, *_ in lead_valid:
                    pool[idx] = _sample_procedural_scene(stage, rng, device, scfg.num_levels, **hier_kwargs)

            if val_suite is not None and step % val_every == 0 and step < cfg.total_steps:
                for t in tier_names:
                    ema_t = head1_emas[t]
                    if ema_t is not None:
                        val_score, val_map, used_ema, cand_h1 = ema_t.evaluate_best(solvers[t], val_suite)
                    else:
                        val_score, val_map = _evaluate_validation_suite(solvers[t], val_suite)
                        used_ema = False
                        cand_h1 = _snapshot_head1_state(solvers[t])
                    histories[t]["val_step"].append(float(step))
                    histories[t]["val_gmean_iters"].append(val_score)
                    improved = val_score < best_val_scores[t]
                    if improved:
                        best_val_scores[t] = val_score
                        best_head1_states[t] = cand_h1
                    if s1_val_suite is not None and train_stage1_map[t]:
                        s1_r, _ = _evaluate_stage1_val_suite(solvers[t], s1_val_suite)
                        if s1_r < best_s1_scores[t]:
                            best_s1_scores[t] = s1_r
                            best_stage1_states[t] = _snapshot_stage1_state(solvers[t])
                    if cfg.log_every > 0:
                        tag = (" *BEST/EMA*" if used_ema else " *BEST*") if improved else (" (EMA)" if used_ema else "")
                        summary = " ".join(f"{k}={v}" for k, v in val_map.items())
                        print(
                            f"[GEODE {GEODE_MODEL_VERSION} {t:4s} val  step {step:4d}] "
                            f"gmean={val_score:.2f} (best={best_val_scores[t]:.2f}){tag} | {summary}",
                            flush=True,
                        )

        for t in tier_names:
            if accum_counts[t] > 0:
                stepped = _safe_optimizer_step(solvers[t].parameters(), optimizers[t], None, cfg.grad_clip)
                ema_t = head1_emas[t]
                if stepped and ema_t is not None:
                    ema_t.update(solvers[t])

        if val_suite is not None:
            for t in tier_names:
                ema_t = head1_emas[t]
                if ema_t is not None:
                    val_score, val_map, used_ema, cand_h1 = ema_t.evaluate_best(solvers[t], val_suite)
                else:
                    val_score, val_map = _evaluate_validation_suite(solvers[t], val_suite)
                    used_ema = False
                    cand_h1 = _snapshot_head1_state(solvers[t])
                histories[t]["val_step"].append(float(cfg.total_steps))
                histories[t]["val_gmean_iters"].append(val_score)
                improved = val_score < best_val_scores[t]
                if improved:
                    best_val_scores[t] = val_score
                    best_head1_states[t] = cand_h1
                if s1_val_suite is not None and train_stage1_map[t]:
                    s1_r, _ = _evaluate_stage1_val_suite(solvers[t], s1_val_suite)
                    if s1_r < best_s1_scores[t]:
                        best_s1_scores[t] = s1_r
                        best_stage1_states[t] = _snapshot_stage1_state(solvers[t])
                if cfg.log_every > 0:
                    tag = (" *BEST/EMA*" if used_ema else " *BEST*") if improved else (" (EMA)" if used_ema else "")
                    summary = " ".join(f"{k}={v}" for k, v in val_map.items())
                    print(
                        f"[GEODE {GEODE_MODEL_VERSION} {t:4s} val  step {cfg.total_steps:4d}] "
                        f"gmean={val_score:.2f} (best={best_val_scores[t]:.2f}){tag} | {summary}",
                        flush=True,
                    )
    finally:
        if compiled_active:
            set_compiled_kernels(False)

    for t in tier_names:
        if best_head1_states[t] is not None:
            _restore_head1_state(solvers[t], best_head1_states[t], device)
        elif t in init_head1_states:
            _restore_head1_state(solvers[t], init_head1_states[t], device)
        if best_stage1_states[t] is not None:
            _restore_stage1_state(solvers[t], best_stage1_states[t], device)
        elif t in init_stage1_states:
            _restore_stage1_state(solvers[t], init_stage1_states[t], device)
        solvers[t].eval()

    return histories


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
            if _safe_optimizer_step(model.parameters(), optimizer, scheduler, cfg.grad_clip):
                pool[idx] = _advance_scene_tick(entry, st, 1, **flat_kw)
                history["step"].append(float(step))
                history["loss"].append(float(loss.detach().item()))
                history["rel_res"].append(math.sqrt(max(float(rel_res_sq.detach().item()), 0.0)))

    model.eval()
    return history
