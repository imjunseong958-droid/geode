"""Self-supervised Colab Trainer for GEODE (100% Procedural, Zero External Data).

Trains GEODE completely unsupervised directly on the variational incremental potential E(q),
with a 3-stage procedural multiphysics curriculum and Persistent Rollout Pool:
    - Stage A: Anisotropic nonlinear cloth + volumetric tet FEM + Cosserat rods across
               6 orders of magnitude of stiffness/mass contrast + flattened/random inits.
    - Stage B: Multi-layer colliding cloth + live differentiable Planar-DAT truncation
               feeding real r_trunc primal-dual residuals during training.
    - Stage C: SE(3) rigid body stacking + 6-DOF fracture glue bonds + two-way rigid<->cloth
               Dirac coupling ports!

Loss normalization insight:
    Dividing (E(q^(k)) - E(q^(0))) by the quadratic energy-drop scale ||D^{-1/2} g_0||^2
    makes the loss strictly dimensionless O(1) across 10^6x stiffness/mass regimes and
    arbitrary mesh resolutions N!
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
from geode.model import GeodeSolver, GeodeStepState
from geode.physics import (
    UnifiedScene,
    UnifiedState,
    make_cloth_scene,
    make_cosserat_rod_scene,
    make_coupled_multiphysics_scene,
    make_rigid_stack_and_fracture_scene,
    make_tet_softbody_scene,
)
from geode.sheaf import AmgHierarchy, SheafGraph, build_amg_hierarchy


@dataclass
class TrainConfig:
    total_steps: int = 600
    unroll_iters: int = 5
    lr: float = 2.0e-3
    min_lr: float = 1.0e-4
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    lambda_res: float = 0.25  # Weight on final whitened residual norm ||D^{-1/2} g^(K)||^2
    pool_size: int = 24
    reset_prob: float = 0.12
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
    stage: int, rng: random.Random, device: torch.device, num_levels: int
) -> _PoolEntry:
    """Sample a domain-randomized procedural multiphysics scene for curriculum stage 0/1/2."""
    # Stage 0: deformables + rods; Stage 1: adds multi-layer contact; Stage 2: full unified Sheaf!
    if stage == 0:
        domain = rng.choices(["cloth", "tet", "rod"], weights=[0.45, 0.35, 0.20])[0]
    elif stage == 1:
        domain = rng.choices(
            ["cloth_multi", "cloth", "tet", "rod"], weights=[0.40, 0.25, 0.20, 0.15]
        )[0]
    else:
        domain = rng.choices(
            ["cloth_multi", "tet", "rod", "rigid_stack", "coupled"],
            weights=[0.25, 0.20, 0.15, 0.20, 0.20],
        )[0]

    stiff_exp = rng.uniform(0.0, 4.0)
    mass_exp = rng.uniform(0.0, 3.0)
    stiff_contrast = 10.0**stiff_exp if rng.random() < 0.6 else 1.0
    mass_contrast = 10.0**mass_exp if rng.random() < 0.5 else 1.0
    dt = rng.choice([1.0 / 30.0, 1.0 / 60.0, 1.0 / 120.0])

    if domain == "cloth":
        n = rng.choice([5, 6, 8])
        mu = 10.0 ** rng.uniform(1.0, 3.0)
        scene, state = make_cloth_scene(
            grid_n=n,
            layers=1,
            stiffness_mu=mu,
            stiffness_lam=mu * rng.uniform(1.5, 4.0),
            bending_k=10.0 ** rng.uniform(-3.0, -1.0),
            stiffness_contrast=stiff_contrast,
            mass_contrast=mass_contrast,
            dt=dt,
            with_sphere=rng.random() < 0.7,
            flattened_init=rng.random() < 0.2,
            device=device,
        )
    elif domain == "cloth_multi":
        n = rng.choice([5, 6])
        mu = 10.0 ** rng.uniform(1.5, 3.0)
        scene, state = make_cloth_scene(
            grid_n=n,
            layers=2,
            stiffness_mu=mu,
            stiffness_lam=mu * 2.5,
            bending_k=0.02,
            stiffness_contrast=stiff_contrast,
            mass_contrast=mass_contrast,
            dt=dt,
            with_sphere=True,
            device=device,
        )
    elif domain == "tet":
        mu = 10.0 ** rng.uniform(2.0, 3.8)
        scene, state = make_tet_softbody_scene(
            nx=rng.choice([3, 4, 5]),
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
    elif domain == "rod":
        scene, state = make_cosserat_rod_scene(
            num_pts=rng.choice([8, 10, 14]),
            k_stretch=10.0 ** rng.uniform(2.0, 4.0),
            k_bend=10.0 ** rng.uniform(-0.5, 1.5),
            k_twist=10.0 ** rng.uniform(-0.5, 1.0),
            dt=dt,
            device=device,
        )
    elif domain == "rigid_stack":
        scene, state = make_rigid_stack_and_fracture_scene(
            num_blocks=rng.choice([4, 6, 8]),
            glued=rng.random() < 0.65,
            mass_ratio=10.0 ** rng.uniform(0.0, 3.0),
            glue_k=10.0 ** rng.uniform(3.5, 5.5),
            dt=dt,
            device=device,
        )
    else:  # coupled
        scene, state = make_coupled_multiphysics_scene(
            cloth_n=rng.choice([4, 6]),
            rigid_mass=10.0 ** rng.uniform(0.5, 2.5),
            port_k=10.0 ** rng.uniform(2.5, 4.5),
            dt=dt,
            device=device,
        )

    # Apply random 3D initial perturbation / velocity kick so pool states stay rich and dynamic
    if rng.random() < 0.5:
        free = scene.free_mask & (~((scene.fiber_kind == 2) | (scene.fiber_kind == 3)))
        kick = 0.03 * torch.randn_like(state.x) * free.unsqueeze(-1).to(state.x.dtype)
        scene.x_tilde = scene.x_tilde + kick

    graph = scene.build_sheaf_graph(state)
    hier = build_amg_hierarchy(graph, num_levels=num_levels)
    return _PoolEntry(scene=scene, state=state, graph=graph, hierarchy=hier, age=0, domain=domain)


def _advance_scene_tick(entry: _PoolEntry, new_state: UnifiedState, num_levels: int) -> _PoolEntry:
    """Advance inertial prediction x_tilde for persistent rollout continuity across ticks."""
    scene = entry.scene
    st = new_state.detach()
    dt = scene.dt
    is_ang = (scene.fiber_kind == 2) | (scene.fiber_kind == 3)
    lin_free = (scene.free_mask & (~is_ang)).unsqueeze(-1).to(st.x.dtype)

    # Damped implicit velocity update v = 0.98 * (x - x_prev) / dt
    v_lin = 0.98 * (st.x - st.x_prev) / dt
    scene.x_tilde = st.x + lin_free * (dt * v_lin + (dt * dt) * scene.gravity)
    scene.R_tilde = st.R.clone()

    next_st = UnifiedState(x=st.x.clone(), x_prev=st.x.clone(), R=st.R.clone(), R_prev=st.R.clone())
    graph = scene.build_sheaf_graph(next_st)
    hier = build_amg_hierarchy(graph, num_levels=num_levels)
    return _PoolEntry(
        scene=scene,
        state=next_st,
        graph=graph,
        hierarchy=hier,
        age=entry.age + 1,
        domain=entry.domain,
    )


def train_geode(
    solver: GeodeSolver,
    cfg: Optional[TrainConfig] = None,
) -> dict[str, list[float]]:
    """Train GEODE unsupervised via dimensionless incremental-potential descent."""
    cfg = cfg or TrainConfig()
    device = torch.device(cfg.device)
    solver.to(device)
    solver.train()

    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)

    optimizer = torch.optim.AdamW(
        solver.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.total_steps, 1), eta_min=cfg.min_lr
    )

    pool = [
        _sample_procedural_scene(0, rng, device, solver.cfg.num_levels)
        for _ in range(cfg.pool_size)
    ]

    history: dict[str, list[float]] = {
        "step": [],
        "loss": [],
        "rel_res": [],
        "energy_drop_ratio": [],
    }
    t0 = time.perf_counter()

    for step in range(1, cfg.total_steps + 1):
        # 3-stage procedural curriculum schedule
        frac = step / max(cfg.total_steps, 1)
        stage = 0 if frac < 0.30 else (1 if frac < 0.60 else 2)

        idx = rng.randrange(len(pool))
        entry = pool[idx]
        if entry.age >= 12 or rng.random() < cfg.reset_prob:
            entry = _sample_procedural_scene(stage, rng, device, solver.cfg.num_levels)
            pool[idx] = entry

        scene = entry.scene
        graph = entry.graph
        hier = entry.hierarchy
        st = entry.state.clone()

        # Reference initial energy & natural quadratic energy-drop scale ||D^{-1/2} g_0||^2
        with torch.enable_grad():
            E0, g0 = scene.energy_and_grad(st, create_graph=False)
        _, D_inv_sqrt0, _, R6_inv_sqrt0 = graph.whiten_blocks()
        g0_tilde = graph.whiten_grad(g0.detach(), D_inv_sqrt0, R6_inv_sqrt0)
        g0_w_sq = (g0_tilde * g0_tilde).sum().detach().clamp_min(1e-6)
        E0_val = E0.detach()

        optimizer.zero_grad(set_to_none=True)
        step_state = GeodeStepState()
        cur_g = g0.detach()
        loss_energy = torch.zeros((), dtype=st.x.dtype, device=device)

        K = cfg.unroll_iters
        # Emphasize later iterations smoothly while teaching bold early steps
        weights = [0.5 + 0.5 * (k + 1) / K for k in range(K)]
        w_sum = sum(weights)

        valid_rollout = True
        for k in range(K):
            dq_prop, _, next_state = solver.propose_step(
                graph, hier, cur_g, state=step_state, iteration=k, use_momentum=True
            )
            # Soft-clamped step magnitude during training prevents NaN explosions on extreme inits
            dq_norm = torch.linalg.norm(dq_prop, dim=-1, keepdim=True)
            dq_safe = dq_prop * (0.5 / dq_norm.clamp_min(0.5))
            # Live differentiable Planar-DAT during Stage >= 1 teaches Primal-Dual tangential sliding!
            if stage >= 1:
                dq_applied, _ = scene.planar_dat_filter(st, dq_safe)
            else:
                dq_applied = dq_safe

            st = scene.retract(st, dq_applied)
            E_k, g_k = scene.energy_and_grad(st, create_graph=(k == K - 1))
            if not torch.isfinite(E_k) or not torch.isfinite(g_k).all():
                valid_rollout = False
                break

            # Dimensionless O(1) energy drop term across 10^6x stiffness/mass regimes!
            loss_energy = loss_energy + (weights[k] / w_sum) * ((E_k - E0_val) / g0_w_sq)

            # Detach history vectors across unroll steps (truncated BPTT like NeDO) while keeping
            # direct energy gradient flowing cleanly through every iteration's step!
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
            )
            cur_g = g_k if k == K - 1 else g_k.detach()

        if not valid_rollout:
            pool[idx] = _sample_procedural_scene(stage, rng, device, solver.cfg.num_levels)
            continue

        # Final whitened gradient residual loss ||D^{-1/2} g^(K)||^2 / ||D^{-1/2} g^(0)||^2
        gK_tilde = graph.whiten_grad(cur_g, D_inv_sqrt0, R6_inv_sqrt0)
        rel_res_sq = (gK_tilde * gK_tilde).sum() / g0_w_sq
        loss = loss_energy + cfg.lambda_res * torch.log1p(rel_res_sq)

        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(solver.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()

            # Write evolved state back to Persistent Rollout Pool!
            if float(rel_res_sq.detach().item()) < 5.0:
                pool[idx] = _advance_scene_tick(entry, st, solver.cfg.num_levels)
            else:
                pool[idx] = _sample_procedural_scene(stage, rng, device, solver.cfg.num_levels)

            rel_res_val = math.sqrt(max(float(rel_res_sq.detach().item()), 0.0))
            drop_val = float(((E0_val - E_k.detach()) / g0_w_sq).item())
            history["step"].append(float(step))
            history["loss"].append(float(loss.detach().item()))
            history["rel_res"].append(rel_res_val)
            history["energy_drop_ratio"].append(drop_val)

            if cfg.log_every > 0 and (step % cfg.log_every == 0 or step == 1 or step == cfg.total_steps):
                elapsed = time.perf_counter() - t0
                print(
                    f"[GEODE step {step:4d}/{cfg.total_steps} | stg {stage} | {entry.domain:11s}] "
                    f"loss={loss.item():+.4f} | rel_res={rel_res_val:.4f} | "
                    f"dE/g0^2={drop_val:+.4f} | lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s"
                )

    solver.eval()
    return history


def train_vanilla_nedo(
    model: VanillaNedoBaseline,
    cfg: Optional[TrainConfig] = None,
) -> dict[str, list[float]]:
    """Train VanillaNedoBaseline on the EXACT same procedural curriculum for fair paper comparison."""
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
    pool = [_sample_procedural_scene(0, rng, device, 1) for _ in range(cfg.pool_size)]
    history: dict[str, list[float]] = {"step": [], "loss": [], "rel_res": []}

    for step in range(1, cfg.total_steps + 1):
        frac = step / max(cfg.total_steps, 1)
        stage = 0 if frac < 0.30 else (1 if frac < 0.60 else 2)
        idx = rng.randrange(len(pool))
        entry = pool[idx]
        if entry.age >= 12 or rng.random() < cfg.reset_prob:
            entry = _sample_procedural_scene(stage, rng, device, 1)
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
            pool[idx] = _sample_procedural_scene(stage, rng, device, 1)
            continue

        gK_tilde = graph.whiten_grad(cur_g, D_inv_sqrt0, R6_inv_sqrt0)
        rel_res_sq = (gK_tilde * gK_tilde).sum() / g0_w_sq
        loss = loss_e + cfg.lambda_res * torch.log1p(rel_res_sq)
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            pool[idx] = _advance_scene_tick(entry, st, 1)
            history["step"].append(float(step))
            history["loss"].append(float(loss.detach().item()))
            history["rel_res"].append(math.sqrt(max(float(rel_res_sq.detach().item()), 0.0)))

    model.eval()
    return history
