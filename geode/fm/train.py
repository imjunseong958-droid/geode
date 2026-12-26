"""GEODE 0006 Multi-Axiom Training, Scaling-Law Evaluation & Kaggle T4x2 DDP Harness (`geode.fm.train`)."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist

from geode.fm.axioms import AxiomProblem, generate_multi_axiom_dataset, generate_smooth_probes
from geode.fm.deflation import (
    BnnDeflatedOperator,
    DeflationBasis,
    certified_deflated_pcg,
    deflation_training_loss,
)
from geode.fm.hodge import HiptmairXuPreconditioner
from geode.fm.transolver import GeodeFM
from geode.fm.whitening import extract_dimensionless_node_features
from geode.gmdl import export_geode_to_gmdl
from geode.spec import (
    AXIOM_DIFFUSION,
    AXIOM_ELASTICITY,
    AXIOM_MAXWELL,
    AXIOM_POISSON,
    AXIOM_REACTION,
    AXIOM_STOKES,
    AXIOM_TRANSPORT,
    AXIOM_WAVE,
    GeodeFMConfig,
)

ALL_8_AXIOMS: tuple[int, ...] = (
    AXIOM_TRANSPORT,
    AXIOM_DIFFUSION,
    AXIOM_POISSON,
    AXIOM_WAVE,
    AXIOM_ELASTICITY,
    AXIOM_STOKES,
    AXIOM_MAXWELL,
    AXIOM_REACTION,
)


@dataclass(frozen=True)
class FMTrainConfig:
    tier: str = "small"  # "small" | "medium" | "large"
    axioms: tuple[int, ...] = (AXIOM_POISSON, AXIOM_DIFFUSION, AXIOM_ELASTICITY, AXIOM_MAXWELL)
    grid_n: int = 14
    train_per_axiom: int = 16
    eval_per_axiom: int = 4
    steps: int = 200
    lr: float = 3e-3
    weight_decay: float = 1e-4
    probes_per_op: int = 6
    unroll_steps: int = 2
    seed: int = 0


def _make_fm_config(tier: str) -> GeodeFMConfig:
    if tier == "small":
        return GeodeFMConfig.small()
    if tier == "medium":
        return GeodeFMConfig.medium()
    if tier == "large":
        return GeodeFMConfig.large()
    raise ValueError(f"Unknown GeodeFM tier '{tier}', expected small/medium/large")


def train_geode_fm(
    fm_cfg: GeodeFMConfig,
    train_problems: list[AxiomProblem],
    steps: int = 200,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    probes_per_op: int = 6,
    unroll_steps: int = 2,
    seed: int = 0,
    device: torch.device | str = "cpu",
    rank: int = 0,
    world_size: int = 1,
) -> tuple[GeodeFM, list[float]]:
    """Train `GeodeFM` self-supervised via smoothed Galerkin + unrolled deflated PCG energy loss."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    model = GeodeFM(fm_cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Precompute dimensionless features, smooth probes, and move WhitenedOperator onto `dev` once
    rng = torch.Generator().manual_seed(seed + 17 + rank * 97)
    prepared = []
    for prob in train_problems:
        w_dev = prob.whitened.to(dev)
        feats = extract_dimensionless_node_features(
            w_dev, prob.coords, prob.free_mask, prob.cochain_grade, dtype=torch.float32
        )
        probes = generate_smooth_probes(w_dev, num_probes=probes_per_op, rng=rng)
        prepared.append((prob, w_dev, feats, probes))

    losses: list[float] = []
    n_ops = len(prepared)
    model.train()
    for step in range(1, steps + 1):
        # Cosine LR with linear warmup
        warm = min(1.0, step / max(1, min(20, steps // 5)))
        cos = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps)))
        for g in opt.param_groups:
            g["lr"] = lr * warm * cos

        idx = (step - 1 + rank * 7) % n_ops
        prob, w_dev, feats, probes = prepared[idx]
        opt.zero_grad(set_to_none=True)
        out = model(feats, prob.axiom_mask)
        V_theta = out[0] if isinstance(out, tuple) else out
        loss = deflation_training_loss(
            w_dev,
            V_theta,
            probes,
            smooth_steps=fm_cfg.smooth_steps,
            smooth_omega=fm_cfg.smooth_omega,
            unroll_steps=unroll_steps,
        )
        local_loss_ok = bool(torch.isfinite(loss))
        if local_loss_ok:
            loss.backward()
        if world_size > 1 and dist.is_initialized():
            for p in model.parameters():
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad)
                p.grad.div_(world_size)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        step_ok = local_loss_ok and bool(torch.isfinite(grad_norm))
        if world_size > 1 and dist.is_initialized():
            flag = torch.tensor(1 if step_ok else 0, dtype=torch.int32, device=dev)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            step_ok = bool(int(flag.item()) == 1)
        if step_ok:
            opt.step()
            losses.append(float(loss.detach()))
    return model.eval(), losses


@torch.no_grad()
def evaluate_fm_problems(
    model: GeodeFM,
    problems: list[AxiomProblem],
    tol: float = 1e-6,
    max_iters: int = 800,
    device: torch.device | str = "cpu",
) -> dict:
    """Evaluate `base`, `v_null_only`, and `GEODE 0006` BNN Deflated PCG iterations & certified residual."""
    dev = torch.device(device)
    model.eval()
    per_axiom: dict[str, dict[str, list[float]]] = {}

    for prob in problems:
        base_pre = (
            HiptmairXuPreconditioner(prob.whitened, prob.d0)
            if (prob.d0 is not None and model.cfg.use_hodge_aux)
            else None
        )
        base_res = certified_deflated_pcg(prob.whitened, prob.rhs, precond_whitened=base_pre, tol=tol, max_iters=max_iters)

        if prob.V_null is not None and prob.V_null.numel() > 0:
            null_basis = DeflationBasis.build(
                prob.whitened,
                V_theta=None,
                V_null=prob.V_null,
                smooth_steps=model.cfg.smooth_steps,
                smooth_omega=model.cfg.smooth_omega,
            )
            null_bnn = BnnDeflatedOperator(null_basis, base_precond=base_pre)
            v_null_res = certified_deflated_pcg(
                prob.whitened, prob.rhs, precond_whitened=null_bnn, tol=tol, max_iters=max_iters
            )
        else:
            v_null_res = base_res

        feats = extract_dimensionless_node_features(
            prob.whitened, prob.coords, prob.free_mask, prob.cochain_grade, dtype=torch.float32
        ).to(dev)
        out = model(feats, prob.axiom_mask)
        V_theta = (out[0] if isinstance(out, tuple) else out).to(prob.whitened.device)

        basis = DeflationBasis.build(
            prob.whitened,
            V_theta=V_theta,
            V_null=prob.V_null,
            smooth_steps=model.cfg.smooth_steps,
            smooth_omega=model.cfg.smooth_omega,
        )
        bnn = BnnDeflatedOperator(basis, base_precond=base_pre)
        fm_res = certified_deflated_pcg(prob.whitened, prob.rhs, precond_whitened=bnn, tol=tol, max_iters=max_iters)

        bucket = per_axiom.setdefault(
            prob.name,
            {"base_iters": [], "v_null_iters": [], "fm_iters": [], "speedup": [], "learned_speedup": [], "rel_res": []},
        )
        bucket["base_iters"].append(float(base_res.iters))
        bucket["v_null_iters"].append(float(v_null_res.iters))
        bucket["fm_iters"].append(float(fm_res.iters))
        bucket["speedup"].append(float(base_res.iters) / max(1.0, float(fm_res.iters)))
        bucket["learned_speedup"].append(float(v_null_res.iters) / max(1.0, float(fm_res.iters)))
        bucket["rel_res"].append(float(fm_res.rel_residual))

    summary = {}
    all_speedups, all_learned_speedups, all_max_res = [], [], []
    for name, b in per_axiom.items():
        avg_base = sum(b["base_iters"]) / len(b["base_iters"])
        avg_vnull = sum(b["v_null_iters"]) / len(b["v_null_iters"])
        avg_fm = sum(b["fm_iters"]) / len(b["fm_iters"])
        avg_sp = sum(b["speedup"]) / len(b["speedup"])
        avg_lsp = sum(b["learned_speedup"]) / len(b["learned_speedup"])
        max_r = max(b["rel_res"])
        summary[name] = {
            "base_iters": round(avg_base, 2),
            "v_null_iters": round(avg_vnull, 2),
            "fm_iters": round(avg_fm, 2),
            "iter_speedup": round(avg_sp, 3),
            "learned_speedup_vs_v_null": round(avg_lsp, 3),
            "max_certified_residual": max_r,
        }
        all_speedups.append(avg_sp)
        all_learned_speedups.append(avg_lsp)
        all_max_res.append(max_r)
    return {
        "per_axiom": summary,
        "mean_iter_speedup": round(sum(all_speedups) / max(1, len(all_speedups)), 3),
        "mean_learned_speedup_vs_v_null": round(sum(all_learned_speedups) / max(1, len(all_learned_speedups)), 3),
        "max_certified_residual": max(all_max_res, default=0.0),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate GEODE 0006 multi-axiom Foundation Model")
    parser.add_argument("--tier", choices=("small", "medium", "large"), default="small")
    parser.add_argument("--all-axioms", action="store_true", help="Train on all 8 canonical axioms (T,D,P,W,E,S,M,R)")
    parser.add_argument("--grid-n", type=int, default=14)
    parser.add_argument("--train-per-axiom", type=int, default=16)
    parser.add_argument("--eval-per-axiom", type=int, default=4)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--out", type=Path, default=Path("outputs/geode0006"))
    args = parser.parse_args(argv)

    # Optional torchrun DDP initialization (e.g. Kaggle T4 x2)
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
    device = torch.device(f"cuda:{local_rank}") if torch.cuda.is_available() else torch.device("cpu")

    axioms = ALL_8_AXIOMS if args.all_axioms else (AXIOM_POISSON, AXIOM_DIFFUSION, AXIOM_ELASTICITY, AXIOM_MAXWELL)
    fm_cfg = _make_fm_config(args.tier)

    t0 = time.perf_counter()
    train_set = generate_multi_axiom_dataset(axioms, per_axiom=args.train_per_axiom, grid_n=args.grid_n, seed=0, ood=False)
    eval_id = generate_multi_axiom_dataset(axioms, per_axiom=args.eval_per_axiom, grid_n=args.grid_n, seed=50000, ood=False)
    eval_ood = generate_multi_axiom_dataset(axioms, per_axiom=args.eval_per_axiom, grid_n=args.grid_n, seed=90000, ood=True)

    model, losses = train_geode_fm(
        fm_cfg,
        train_set,
        steps=args.steps,
        lr=args.lr,
        device=device,
        rank=rank,
        world_size=world_size,
    )
    elapsed = time.perf_counter() - t0

    if rank == 0:
        id_report = evaluate_fm_problems(model, eval_id, device=device)
        ood_report = evaluate_fm_problems(model, eval_ood, device=device)
        args.out.mkdir(parents=True, exist_ok=True)
        gmdl_path = args.out / f"geode0006_fm_{args.tier}.gmdl"
        meta = export_geode_to_gmdl(gmdl_path, fm_model=model, model_id=f"gauge.geode.fm.{args.tier}", dtype="f16")
        report = {
            "tier": args.tier,
            "params": model.num_parameters(),
            "train_seconds": round(elapsed, 2),
            "final_loss": round(losses[-1], 6) if losses else None,
            "id": id_report,
            "ood": ood_report,
            "gmdl": meta,
            "config": asdict(fm_cfg),
        }
        (args.out / f"geode0006_fm_{args.tier}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))

    if world_size > 1 and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
