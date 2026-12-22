"""What GEODE 0005 asks of the machine it runs on.

- `latency`: one body at a time, each asked for when the last is done, as the middle, 90th and 99th of 100 waits.
- `throughput`: bodies a second as more are answered at once, until memory or patience ends, with the power drawn and so
  the energy each body costs. The fine mesh is put through the same.
- `reading`: how much of what the machine can do at best, a plain product of matrices, the maker comes to.
- `kernels`: where the time of one step of teaching goes.
- `scaling`: teaching on one GPU against teaching on all.

Everything is warmed up first and timed only when the GPU is done.
"""

from __future__ import annotations

import os
import platform
import random
from pathlib import Path
from typing import Callable, Optional

import torch
from torch.utils.flop_counter import FlopCounterMode

from geode.coarse.classical import block_stiffness, plain_part
from geode.coarse.elements import BoxMesh, Energy
from geode.coarse.gauge import Gauge
from geode.coarse.maker import CoarseConfig, CoarseMaker
from geode.coarse.measure import clock, solve_dtype, steps_for
from geode.coarse.solve import CycleSteps, Nested, equilibrium, pull_back
from geode.coarse.train import Learner, TrainConfig, run
from geode.coarse.truth import Bodies, FineBody

TOO_SLOW = 15.0  # seconds for one go


def machine() -> dict:
    gpus = [torch.cuda.get_device_properties(g) for g in range(torch.cuda.device_count())]
    return {
        "gpus": [{"name": p.name, "memory": p.total_memory // 2**20} for p in gpus], "cuda": torch.version.cuda,
        "torch": torch.__version__, "python": platform.python_version(), "cpus": os.cpu_count(), "threads": torch.get_num_threads(),
    }  # fmt: skip


class Answers:
    """The three things asked of GEODE, for the first `count` of `bodies`, taken over again if there are fewer."""

    def __init__(self, maker: CoarseMaker, bodies: Bodies, count: int):
        self.maker, self.dtype = maker, solve_dtype(bodies.young.device)
        self.bodies = bodies[torch.arange(count, device=bodies.young.device) % len(bodies)]
        shape = tuple(bodies.young.shape[1:])
        self.nested = Nested(BoxMesh(shape, 1.0 / shape[0], bodies.young.device), maker.cfg.block)
        self.load, _, self.free = self.bodies.by_dof()
        self.steps = steps_for(self.nested.coarse, self.free)

    def read(self) -> Energy:
        """From what a body is made of to the energy of its coarse cells: once a body."""
        stiffness = block_stiffness(self.bodies.young.double(), self.bodies.poisson.double(), self.nested)
        return self.maker(self.bodies.young, self.bodies.poisson, stiffness, plain_part(stiffness, self.bodies.dim))

    def settle(self, energy: Energy):
        """From a force to a shape: once an answer."""
        return equilibrium(self.nested.coarse, energy, self.load, self.free, self.steps, tol=1e-4)

    def slope(self, energy: Energy, solved) -> None:
        """From a wish about the shape to how every weight would have to change."""
        pull_back(self.nested.coarse, energy, solved, self.free, 2 * solved.u, self.dtype).backward()


def _seen(times: list[float]) -> dict:
    t = torch.tensor(times, dtype=torch.float64)
    return {"runs": len(times)} | {f"p{q}": float(t.quantile(q / 100)) for q in (50, 90, 99)}


def latency(maker: CoarseMaker, bodies: Bodies, runs: int = 100) -> dict:
    device, waits = bodies.young.device, {"read": [], "settle": [], "slope": []}
    each = [Answers(maker, bodies[slice(k, k + 1)], 1) for k in range(min(8, len(bodies)))]
    for k in range(-5, runs):
        a = each[k % len(each)]
        at = [clock(device)]
        energy = a.read()
        at.append(clock(device))
        solved = a.settle(energy)
        at.append(clock(device))
        a.slope(energy, solved)
        at.append(clock(device))
        if k >= 0:
            for name, start, end in zip(waits, at, at[1:]):
                waits[name].append(end - start)
    return {name: _seen(w) for name, w in waits.items()}


def _sweep(prepare: Callable[[int], Callable], device: torch.device, gauge: Gauge, name: str, seconds: float, most: int) -> list[dict]:
    rows, count, cuda = [], 1, device.type == "cuda"
    while count <= most:
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        try:
            go, times = prepare(count), []
            go()
            with gauge.phase(f"{name} x{count}"):
                while len(times) < 3 or sum(times) < seconds:
                    start = clock(device)
                    go()
                    times.append(clock(device) - start)
                    if times[-1] > TOO_SLOW:
                        break
        except RuntimeError as wrong:
            if "memory" not in str(wrong).lower():
                raise
            rows.append({"batch": count, "out_of_memory": True})
            break
        middle = _seen(times)["p50"]
        memory = torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None
        rows.append({"batch": count, "runs": len(times), "seconds": middle, "bodies_per_second": count / middle, "memory": memory})
        if middle > TOO_SLOW:
            break
        count *= 4
    return rows


def _with_power(rows: list[dict], report: dict, name: str) -> list[dict]:
    """Each row with how hard the first GPU worked meanwhile, and the joules a body."""
    phases = next(iter(report["gpus"].values()), {"phases": {}})["phases"]
    for row in rows:
        seen = phases.get(f"{name} x{row['batch']}")
        if seen and "bodies_per_second" in row:
            row |= {"busy": seen["busy"], "watts": seen["power"], "joules_per_body": seen["power"] / row["bodies_per_second"]}
    return rows


def reading(maker: CoarseMaker, bodies: Bodies, count: int) -> dict:
    device = bodies.young.device
    n = 4096 if device.type == "cuda" else 1024
    a, best = torch.randn(n, n, device=device), 0.0
    for _ in range(5):
        start = clock(device)
        a @ a
        best = max(best, 2 * n**3 / (clock(device) - start))
    b = bodies[torch.arange(count, device=device) % len(bodies)]
    ask = (b.young, b.poisson, *b.by_cell())
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        maker(*ask)
    took = []
    for _ in range(5):
        start = clock(device)
        with torch.no_grad():
            maker(*ask)
        took.append(clock(device) - start)
    rate = counter.get_total_flops() / sorted(took)[2]
    return {"flops_per_body": counter.get_total_flops() / count, "rate": rate, "best_rate": best, "share": rate / best, "batch": count}


def kernels(maker: CoarseMaker, bodies: Bodies, train: TrainConfig, most: int = 10) -> list[dict]:
    from torch.profiler import ProfilerActivity, profile

    cuda, rng = bodies.young.device.type == "cuda", random.Random(0)
    fresh = CoarseMaker(maker.cfg).to(bodies.young.device)
    fresh.load_state_dict(maker.state_dict())
    learner = Learner(fresh, bodies, train)
    for _ in range(3):
        learner.step(rng)
    with profile(activities=[ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])) as seen:
        for _ in range(3):
            learner.step(rng)
    of = ("self_device_time_total", "self_cuda_time_total") if cuda else ("self_cpu_time_total",)
    # What a GPU ran is listed twice, by itself and under the operation that asked for it; only the second is kept.
    asked = [e for e in seen.key_averages() if str(getattr(e, "device_type", "CPU")).endswith("CPU")]
    rows = [(next(getattr(e, a) for a in of if hasattr(e, a)), e.key, e.count) for e in asked]
    whole = sum(r[0] for r in rows) or 1.0
    return [{"kernel": key, "share": 100 * t / whole, "calls": calls / 3} for t, key, calls in sorted(rows, reverse=True)[:most]]


def scaling(cfg: CoarseConfig, train: TrainConfig, out: Path, worlds: Optional[list[int]] = None) -> list[dict]:
    """Each GPU keeps its own batch, so that twice the GPUs would at best teach twice the bodies a second."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()  # the other processes need what this one no longer uses
    rows = []
    for world in worlds or sorted({1, max(1, torch.cuda.device_count())}):
        short = TrainConfig(bodies=16 * world, cells=train.cells, steps=80, batch=train.batch, rate=train.rate, unseen=0)
        history = run(cfg, short, out / f"scaling_{world}", world, out)[1]["history"]
        early, late = history[len(history) // 4], history[-1]  # what comes before is warming up
        rate = world * train.batch * (late["step"] - early["step"]) / (late["seconds"] - early["seconds"])
        rows.append({"gpus": world, "bodies_per_second": rate, "efficiency": rate / (world * rows[0]["bodies_per_second"]) if rows else 1.0})
    return rows


def run_speed(maker: CoarseMaker, bodies: Bodies, fine: Optional[FineBody], train: TrainConfig, seconds: float = 0.0, most: int = 0) -> dict:
    """All but `scaling`, on the device the bodies are on. `most` is the largest batch tried."""
    device = bodies.young.device
    cuda = device.type == "cuda"
    seconds, most = seconds or (5.0 if cuda else 0.5), most or (4096 if cuda else 64)
    out = {"machine": machine(), "latency": latency(maker, bodies, 100 if cuda else 30)}

    def answers(count: int) -> Callable:
        a = Answers(maker, bodies, count)
        with torch.no_grad():
            energy = a.read()
        return lambda: a.settle(energy)

    def readings(count: int) -> Callable:
        a = Answers(maker, bodies, count)
        return torch.no_grad()(a.read)

    def truths(count: int) -> Callable:
        at = torch.arange(count, device=device) % len(fine.load)
        energy, load, free = fine.energy.map(lambda t: t[at]), fine.load[at], fine.free[at]
        steps = CycleSteps(fine.nested, free, solve_dtype(device))
        return lambda: equilibrium(fine.nested.fine, energy, load, free, steps, tol=1e-4)

    asked = {"settle": answers, "read": readings} | ({} if fine is None else {"fine": truths})
    with Gauge([device.index or 0] if cuda else []) as gauge:
        rows = {name: _sweep(prepare, device, gauge, name, seconds, most) for name, prepare in asked.items()}
    report = gauge.report()
    out["throughput"] = {name: _with_power(r, report, name) for name, r in rows.items()}
    best = max((r for r in rows["read"] if "seconds" in r), key=lambda r: r["bodies_per_second"])
    out["reading"] = reading(maker, bodies, best["batch"])
    out["kernels"] = kernels(maker, bodies, train)
    return out


def speed_table(speed: dict) -> str:
    """The tables as Markdown."""

    def cell(x: Optional[float], form: str) -> str:
        return "" if x is None or x != x else format(x, form)

    m, r = speed["machine"], speed["reading"]
    on = ", ".join(f"{g['name']} ({g['memory']:,} MiB)" for g in m["gpus"]) or f"no GPU, {m['threads']} of {m['cpus']} processors"
    lines = [f"On {on}; torch {m['torch']}.", "", "| one body, waiting for each (ms) | middle | 90th | 99th |", "|---|---:|---:|---:|"]
    lines += [f"| {k} | {1000 * v['p50']:.1f} | {1000 * v['p90']:.1f} | {1000 * v['p99']:.1f} |" for k, v in speed["latency"].items()]
    lines += ["", "| at once | | bodies a second | memory (MiB) | busy | watts | joules a body |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, rows in speed["throughput"].items():
        for row in rows:
            if row.get("out_of_memory"):
                lines.append(f"| {name} | {row['batch']} | out of memory | | | | |")
                continue
            lines.append(f"| {name} | {row['batch']} | {row['bodies_per_second']:,.1f} | {cell(row['memory'], ',.0f')} "
                         f"| {cell(row.get('busy'), '.0f')} | {cell(row.get('watts'), '.0f')} | {cell(row.get('joules_per_body'), '.3g')} |")  # fmt: skip
    lines += ["", f"The maker runs at {r['rate'] / 1e9:,.0f} GFLOP/s, {100 * r['share']:.0f}% of a plain product of matrices here "
                  f"({r['best_rate'] / 1e9:,.0f}), and takes {r['flops_per_body'] / 1e6:,.1f} MFLOP a body."]  # fmt: skip
    lines += ["", "| kernel, while teaching | share of the time | calls a step |", "|---|---:|---:|"]
    lines += [f"| `{k['kernel']}` | {k['share']:.0f}% | {k['calls']:.0f} |" for k in speed["kernels"]]
    if speed.get("scaling"):
        lines += ["", "| GPUs | bodies taught a second | of what one would promise |", "|---:|---:|---:|"]
        lines += [f"| {s['gpus']} | {s['bodies_per_second']:.1f} | {100 * s['efficiency']:.0f}% |" for s in speed["scaling"]]
    return "\n".join(lines)
