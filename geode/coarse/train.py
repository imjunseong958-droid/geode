"""Teaching the maker: write energies, let the coarse bodies settle, compare with the truth, pull the error back."""

from __future__ import annotations

import copy
import json
import math
import os
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor

from geode.coarse.classical import classical_energy
from geode.coarse.elements import BoxMesh, Energy
from geode.coarse.gauge import Gauge, merge_reports
from geode.coarse.maker import CoarseConfig, CoarseMaker, load_maker, save_maker
from geode.coarse.measure import coarse_energies, judge, solve_dtype
from geode.coarse.solve import DenseSteps, Nested, equilibrium, nudge, pull_back
from geode.coarse.truth import FAMILIES, Bodies, all_turns, gather_bodies, load_bodies, save_bodies


@dataclass(frozen=True)
class TrainConfig:
    bodies: int = 1024  # simulated in all, over every process
    cells: int = 4  # coarse cells along each axis of a body
    steps: int = 4000
    batch: int = 16  # per process
    pushes: int = 32  # small forces on each body, whose answers are learned from too
    light: int = 0  # more bodies, of which only the small forces are simulated: a tenth of the work, and as many new patterns
    rate: float = 3e-3
    simulate_at_once: int = 16
    unseen: int = 32  # bodies kept aside, to follow what it makes of those it is not taught
    seed: int = 0

    @classmethod
    def of(cls, edition: str) -> "TrainConfig":
        """The editions learn alike; the scaled one from more, for longer."""
        return {"research": cls(light=4096), "scaled": cls(bodies=16384, light=16384, steps=12000, batch=32, rate=1e-3)}[edition]


class Learner:
    """A maker, what it has seen, and one step of its learning."""

    def __init__(self, maker: CoarseMaker, bodies: Bodies, train: TrainConfig, world: int = 1, gauge: Optional[Gauge] = None,
                 light: Optional[Bodies] = None):  # fmt: skip
        self.maker, self.bodies, self.train, self.world, self.gauge = maker, bodies, train, world, gauge or Gauge([])
        self.light = light
        device = bodies.young.device
        shape = tuple(bodies.young.shape[1:])
        self.nested = Nested(BoxMesh(shape, 1.0 / shape[0], device), maker.cfg.block)
        self.optimizer = torch.optim.AdamW(maker.parameters(), lr=train.rate, weight_decay=1e-4, betas=(0.9, 0.98))
        self.kept = {k: v.detach().clone() for k, v in maker.state_dict().items()}  # a running mean: what is saved
        self.turns, self.done, self.dtype = all_turns(maker.cfg.dim), 0, solve_dtype(device)
        eye = torch.eye(self.nested.coarse.dofs, dtype=torch.float64, device=device)
        self.seen = self.nested.read(self.nested.prolong(eye)).T  # what the mean motion is, given that of the coarse nodes

    def draw(self, bodies: Bodies, rng: random.Random) -> tuple[Bodies, Energy]:
        """A batch of bodies turned some way, and what the maker writes of them."""
        count, device = self.train.batch, bodies.young.device
        some = bodies[torch.tensor([rng.randrange(len(bodies)) for _ in range(count)], device=device)].turned(*rng.choice(self.turns))
        shift = torch.tensor([rng.uniform(-1.5, 1.5) for _ in range(count)], device=device)
        return some, self.maker(*some.known(), shift.reshape((-1,) + (1,) * some.dim))

    def small(self, energy: Energy, at: Tensor, free: Tensor, pushes: Tensor, moves: Tensor) -> Tensor:
        """The lesson of how bodies in shape `at` answer small forces: a number to go backward from."""

        def by_force(v: Tensor) -> Tensor:
            return v.transpose(-1, -2).reshape(v.shape[0], -1, v.shape[-2]).double()

        found, good, back = nudge(self.nested.coarse, energy, at, free, by_force(pushes), self.dtype)
        off, size = self.seen @ found - by_force(moves), by_force(moves).square().sum(1)
        miss = torch.sqrt(off.square().sum(1) / size + 1e-6) * good[:, None]
        return back(self.seen.T @ (off * good[:, None, None] / (miss.clamp_min(1e-3) * size)[:, None]) / miss.numel())

    def step(self, rng: random.Random) -> tuple[float, int]:
        """One batch: `(its middling error, how many of its bodies settled)`."""
        t, nested = self.train, self.nested
        rate = t.rate * min(1.0, (self.done + 1) / 60) * 0.5 * (1 + math.cos(math.pi * self.done / t.steps)) + 1e-6
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        with self.gauge.piece("read"):
            batch, energy = self.draw(self.bodies, rng)
            load, mean, free = batch.by_dof()
        with self.gauge.piece("settle"):
            mesh = nested.coarse
            found = equilibrium(mesh, energy, load, free, DenseSteps(mesh, free, self.dtype), nested.unread(mean), tol=1e-4, most=12)
        with self.gauge.piece("learn"):
            u = found.u.detach().requires_grad_(True)
            miss = (nested.read(nested.prolong(u)) - mean).square().sum(1) / mean.square().sum(1)
            loss = torch.where(found.ok, torch.sqrt(miss + 1e-6), torch.zeros_like(miss)).sum() / t.batch
            slope = torch.autograd.grad(loss, u)[0]
            self.optimizer.zero_grad(set_to_none=True)
            lesson = pull_back(mesh, energy, found, free, slope, self.dtype)
            if batch.pushes.shape[-2]:
                for at, moves in ((torch.zeros_like(mean), batch.moves), (nested.unread(mean), batch.moves_there)):
                    lesson = lesson + self.small(energy, at, free, batch.pushes, moves)
            if self.light is not None:
                more, energy = self.draw(self.light, rng)
                lesson = lesson + self.small(energy, torch.zeros_like(mean), more.by_dof()[2], more.pushes, more.moves)
            lesson.backward()
            if self.world > 1:
                flat = torch.cat([p.grad.reshape(-1) for p in self.maker.parameters()])
                dist.all_reduce(flat)
                for p, g in zip(self.maker.parameters(), (flat / self.world).split([p.numel() for p in self.maker.parameters()])):
                    p.grad.copy_(g.reshape(p.shape))
            size = torch.nn.utils.clip_grad_norm_(self.maker.parameters(), 1.0)
            if bool(torch.isfinite(size)):
                self.optimizer.step()
            self.done += 1
            fade = min(0.995, (1 + self.done) / (10 + self.done))
            with torch.no_grad():
                for k, v in self.maker.state_dict().items():
                    self.kept[k].mul_(fade).add_(v, alpha=1 - fade)
        return float(miss.detach().median().sqrt()), int(found.ok.sum())


def learn(
    cfg: CoarseConfig, train: TrainConfig, bodies: Bodies, rank: int = 0, world: int = 1, gauge: Optional[Gauge] = None, say=print,
    unseen: Optional[Bodies] = None, light: Optional[Bodies] = None, theory: Optional[float] = None,
) -> tuple[CoarseMaker, list[dict]]:  # fmt: skip
    """A maker taught on `bodies`, this process's share of them, and how its error fell, on `unseen` ones too.

    The error said on the way is how far the shapes are off, in parts of the true motion. It begins where `theory` is, not
    at some great number, so it falls by a few times and not by thousands.
    """
    torch.manual_seed(train.seed)  # every process starts from the same maker
    learner = Learner(CoarseMaker(cfg).to(bodies.young.device), bodies, train, world, gauge, light)
    rng, errors, held, history, paused = random.Random(1000 * train.seed + rank), [], [], [], 0.0
    every, trial, start = max(1, train.steps // 40), copy.deepcopy(learner.maker), time.perf_counter()
    with learner.gauge.phase("teach"):
        for step in range(1, train.steps + 1):
            error, settled = learner.step(rng)
            errors.append(error)
            held.append(settled / train.batch)
            if step % every and step != train.steps:
                continue
            recent, share = sorted(errors[-every:]), sum(held[-every:]) / len(held[-every:])
            now = {"step": step, "seconds": time.perf_counter() - start - paused, "error": recent[len(recent) // 2], "settled": share}
            if unseen is not None:  # with the running mean, which is what is kept; the time it takes is not the teaching's
                trial.load_state_dict(learner.kept)
                with learner.gauge.piece("check"):
                    now["unseen"] = judge(coarse_energies(trial, unseen)["geode"], unseen, cfg.block)["median"]
                paused = time.perf_counter() - start - now["seconds"]
            history.append(now)
            if rank == 0:
                seen = f", {100 * now['unseen']:.1f}% on unseen ones" if "unseen" in now else ""
                seen += f" (theory {100 * theory:.1f}%)" if theory else ""
                say(f"[GEODE 0005 {cfg.edition} {cfg.dim}D] step {step}/{train.steps}  off by {100 * now['error']:.1f}%{seen}  "
                    f"settled {100 * share:.1f}%  {now['seconds']:.0f}s")  # fmt: skip
    learner.maker.load_state_dict(learner.kept)
    return learner.maker.eval(), history


def _work(rank: int, world: int, cfg: CoarseConfig, train: TrainConfig, out: str, port: int, data: str) -> None:
    cuda = torch.cuda.is_available()
    device = torch.device("cuda", rank) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = True
    if world > 1:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        # One share of the bodies can take far longer to simulate than another, and the first done waits for it.
        dist.init_process_group("nccl" if cuda else "gloo", rank=rank, world_size=world, timeout=timedelta(hours=24))
    place = Path(out)
    with Gauge([rank] if cuda else []) as gauge:
        share = train.bodies // world
        kept = Path(data) / f"bodies_{cfg.dim}d_{cfg.block}x{train.cells}_{train.bodies}x{train.pushes}_{train.seed}_{rank}of{world}.pt"
        seed, at_once, like = 10**6 * (train.seed + 1) + rank, train.simulate_at_once, (cfg.dim, cfg.block, train.cells, device)
        if kept.exists():
            bodies = load_bodies(str(kept)).to(device)
        else:
            with gauge.phase("simulate"):
                bodies, settled = gather_bodies(seed, FAMILIES["same"], share, *like, at_once, train.pushes)
                print(f"[GEODE 0005 truth {rank}] {len(bodies)} bodies, {100 * settled:.0f}% of those drawn settled", flush=True)
            save_bodies(bodies, str(kept))
        light = None
        if train.light:
            kept = kept.with_name(f"light_{train.light}_{kept.name}")
            if kept.exists():
                light = load_bodies(str(kept)).to(device)
            else:
                with gauge.phase("simulate"):
                    light, _ = gather_bodies(seed + 250_000, FAMILIES["same"], train.light // world, *like, at_once, train.pushes, True)
                    print(f"[GEODE 0005 truth {rank}] {len(light)} bodies more under small forces alone", flush=True)
                save_bodies(light, str(kept))
        aside, theory = None, None
        if rank == 0 and train.unseen:
            with gauge.phase("simulate"):
                aside, _ = gather_bodies(
                    10**6 * (train.seed + 1) + 500_000, FAMILIES["same"], train.unseen, cfg.dim, cfg.block, train.cells, device,
                    train.simulate_at_once,
                )  # fmt: skip
            theory = judge(classical_energy(*aside.by_cell(), cfg.dim), aside, cfg.block)["median"]
        if world > 1:
            dist.barrier()
        maker, history = learn(cfg, train, bodies, rank, world, gauge, unseen=aside, light=light, theory=theory)
    (place / f"gauge_{cfg.edition}_{rank}.json").write_text(json.dumps(gauge.report()))
    if rank == 0:
        save_maker(maker, str(place / f"geode0005_{cfg.edition}_{cfg.dim}d.kmdl"), train=asdict(train), history=history, unseen_theory=theory)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def run(
    cfg: CoarseConfig, train: TrainConfig, out: str | Path, world: Optional[int] = None, data: Optional[str | Path] = None
) -> tuple[CoarseMaker, dict, dict]:
    """Simulate, teach and keep one edition, on every GPU there is: `(maker, its notes, how the GPUs were used)`.

    The bodies simulated are kept in `data`, for another run to go on from; what is learned, in `out`.
    """
    data = Path(tempfile.gettempdir()) / "geode0005" if data is None else Path(data)
    data.mkdir(parents=True, exist_ok=True)
    world = max(1, torch.cuda.device_count()) if world is None else world
    Path(out).mkdir(parents=True, exist_ok=True)
    if world == 1:
        _work(0, 1, cfg, train, str(out), 0, str(data))
    else:
        mp.spawn(_work, args=(world, cfg, train, str(out), 29500 + os.getpid() % 2000, str(data)), nprocs=world, join=True)
    reports = [json.loads((Path(out) / f"gauge_{cfg.edition}_{r}.json").read_text()) for r in range(world)]
    maker, notes = load_maker(str(Path(out) / f"geode0005_{cfg.edition}_{cfg.dim}d.kmdl"))
    return maker, notes, merge_reports(reports)
