"""`python -m geode.coarse.school`: teach one edition of GEODE 0005 every physics GEODE covers, test it, and report."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import importlib.util
import json
import math
import multiprocessing
import os
import random
import tempfile
import time
from dataclasses import asdict, dataclass, fields, replace
from datetime import timedelta
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor

from geode.coarse.fields import FIELDS, draw, step_of
from geode.coarse.gauge import Gauge, gauge_table, merge_reports
from geode.coarse.guide import Guide, GuideConfig, Task, answers_off, energy_left, load_guide, make_task, save_guide, together
from geode.coarse.speed import machine

SINGLE, UNSEEN = torch.float32, 10**6  # seeds from here on are never taught


@dataclass(frozen=True)
class SchoolConfig:
    each: int = 96  # systems of each field to learn from
    unseen: int = 12  # and to be tested on
    batch: int = 32
    steps: int = 6000
    walk: int = 2  # steps of the search it is taught to do well in
    rate: float = 2e-3
    seed: int = 0

    @classmethod
    def of(cls, edition: str) -> "SchoolConfig":
        return cls() if edition == "research" else cls(each=1024, unseen=32, steps=60000, rate=1e-3)


def _one(which: tuple[str, int]) -> Task:
    torch.set_num_threads(1)
    return make_task(*draw(*which)).to("cpu", SINGLE)


def _suite(name: str) -> Task:
    from geode.benchmarks import build_commercial_suite

    torch.set_num_threads(1)
    return make_task(*step_of(dict(build_commercial_suite())[name])).to("cpu", SINGLE)


def prepare(work, what: list, keep: Optional[Path] = None) -> list[Task]:
    """`work` on each of `what`, on every processor there is; kept in `keep` for another run."""
    if keep is not None and keep.exists():
        return [Task(**t) for t in torch.load(keep, weights_only=True)]
    many = min(len(what), os.cpu_count() or 1)
    with concurrent.futures.ProcessPoolExecutor(many, multiprocessing.get_context("spawn")) as pool:
        # Sent back as plain arrays: a tensor each would hold a file open.
        tasks = [Task(**{k: torch.from_numpy(v) for k, v in t.items()}) for t in pool.map(_arrays, [(work, w) for w in what], chunksize=4)]
    if keep is not None:
        torch.save([vars(t) for t in tasks], keep)
    return tasks


def _arrays(what: tuple) -> dict:
    return {k: v.numpy() for k, v in vars(what[0](what[1])).items()}


def loss_of(guide: Guide, tasks: Task, walk: int) -> tuple[Tensor, Tensor]:
    """What is made least, and the energy left after the last step, (tasks,).

    The energy itself is the lesson, with no answer to copy: by section 3 of the theory it is the error of the small system.
    Its logarithm, so that a field where little is left to gain counts as much as one where much is.
    """
    left = torch.stack([energy_left(tasks, x) for x in guide(tasks, walk)]).clamp_min(1e-9)
    # Energies that differ below what single precision tells are not worth learning from.
    weight = torch.tensor([0.3 ** (walk - 1 - k) for k in range(walk)], device=left.device)
    return ((left + 1e-7).log() * weight[:, None]).sum(0).mean() / weight.sum(), left[-1].detach()


def teach(cfg: GuideConfig, school: SchoolConfig, tasks: list[Task], aside: list[Task], rank: int = 0, world: int = 1,
          gauge: Optional[Gauge] = None, say=print) -> tuple[Guide, list[dict]]:  # fmt: skip
    """A guide taught on `tasks`, and how it went; `aside` is only looked at."""
    torch.manual_seed(school.seed)  # every process starts from the same one
    device = tasks[0].matrix.device
    guide, gauge = Guide(cfg).to(device), gauge or Gauge([])
    kept = copy.deepcopy(guide).requires_grad_(False)
    learner = torch.optim.AdamW(guide.parameters(), lr=school.rate, weight_decay=1e-4)
    rng, order, history, recent = random.Random(1000 * school.seed + rank), [], [], []
    every, start, paused = max(1, school.steps // 40), time.perf_counter(), 0.0
    # Systems of a size go together, or most of a batch would be nothing; which goes with which changes every time round.
    size = [len(t.matrix) for t in tasks]
    checks = [together(aside[k : k + 32]) for k in range(0, len(aside), 32)]

    def middle(steps: int, plain: bool, by: Guide) -> float:
        with torch.no_grad():
            return float(torch.cat([energy_left(c, by(c, steps, plain)[-1]) for c in checks]).clamp_min(1e-9).log().mean().exp())

    theory = {k: middle(k, True, kept) for k in (school.walk, school.walk + 1)}
    with gauge.phase("teach"):
        for step in range(1, school.steps + 1):
            if not order:
                mixed = sorted(range(len(tasks)), key=lambda k: size[k] * rng.uniform(0.8, 1.25))
                order = [mixed[k : k + school.batch] for k in range(0, len(mixed), school.batch)]
                rng.shuffle(order)
            loss, left = loss_of(guide, together([tasks[k] for k in order.pop()]), school.walk)
            learner.zero_grad(set_to_none=True)
            loss.backward()
            if world > 1:
                flat = torch.cat([p.grad.reshape(-1) for p in guide.parameters()])
                dist.all_reduce(flat)
                for p, g in zip(guide.parameters(), (flat / world).split([p.numel() for p in guide.parameters()])):
                    p.grad.copy_(g.view_as(p))
            size_of_step = torch.nn.utils.clip_grad_norm_(guide.parameters(), 1.0)
            warm, rest = min(1.0, step / 100), step / school.steps
            for group in learner.param_groups:
                group["lr"] = school.rate * warm * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * rest)))
            if torch.isfinite(size_of_step):  # one bad batch is let go
                learner.step()
            with torch.no_grad():
                slow = min(0.998, step / (step + 20))
                for a, b in zip(kept.parameters(), guide.parameters()):
                    a.lerp_(b, 1 - slow)
            recent.append(left.log().mean())
            if step % every == 0 or step == school.steps:
                begun = time.perf_counter()
                now = {"step": step, "left": float(torch.stack(recent).mean().exp()), "unseen": middle(school.walk, False, kept)}
                recent = []
                now["seconds"] = begun - start - paused
                paused += time.perf_counter() - begun
                history.append(now | {"theory": theory[school.walk], "theory_one_more": theory[school.walk + 1]})
                if rank == 0:
                    say(f"[GEODE 0005 {cfg.edition}] step {step}/{school.steps}  error energy after {school.walk} steps: {now['left']:.2e}, "
                        f"unseen {now['unseen']:.2e} (rule alone {theory[school.walk]:.2e}, with a step more {theory[school.walk + 1]:.2e})  {now['seconds']:.0f}s", flush=True)  # fmt: skip
    return kept.eval(), history


def _median(x: Tensor) -> float:
    return float(x.median())


def examine(guide: Guide, tasks: list[Task], names: list[str], most: int = 4) -> dict:
    """For each name, how far the answers are and what energy is left, by the rule and by the guide, after 1 to `most` steps."""
    ways: dict = {"rule": {}, "guide": {}}
    with torch.no_grad():
        for at in (range(k, min(k + 16, len(tasks))) for k in range(0, len(tasks), 16)):
            batch = together([tasks[k] for k in at])
            for way in ways:
                for step, x in enumerate(guide(batch, most, plain=way == "rule"), 1):
                    got = ways[way].setdefault(step, ([], []))
                    got[0].append(answers_off(batch, x).cpu())
                    got[1].append(energy_left(batch, x).double().cpu())
    out: dict = {}
    for way, steps in ways.items():
        for step, (off, left) in steps.items():
            off, left = torch.cat(off), torch.cat(left)
            for name in dict.fromkeys(names):
                mine = torch.tensor([n == name for n in names])
                out.setdefault(name, {"systems": int(mine.sum())}).setdefault(way, {})[step] = {"off": _median(off[mine]), "worst": float(off[mine].max()), "energy": _median(left[mine])}
    return out


def clock(guide: Guide, tasks: list[Task], seconds: float = 1.5) -> list[dict]:
    """How long finding the small systems takes, for more and more at once, until the memory is full."""
    device, rows = tasks[0].matrix.device, []
    cuda = device.type == "cuda"
    typical = sorted(tasks, key=lambda t: len(t.matrix))[len(tasks) // 2]
    count = 1
    while count <= (1024 if cuda else 16):
        row: dict = {"at_once": count, "unknowns": len(typical.matrix)}
        try:
            batch = together([typical] * count)
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            for name, steps, plain in (("rule 2", 2, True), ("guide 2", 2, False), ("rule 3", 3, True)):
                times: list[float] = []
                with torch.no_grad():
                    while len(times) < 4 or sum(times) < seconds and len(times) < 100:
                        if cuda:
                            torch.cuda.synchronize(device)
                        start = time.perf_counter()
                        guide(batch, steps, plain=plain)
                        if cuda:
                            torch.cuda.synchronize(device)
                        times.append(time.perf_counter() - start)
                row[name] = sorted(times[1:])[len(times[1:]) // 2]
            row["memory"] = torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            break
        rows.append(row)
        count *= 4
    return rows


def _table(found: dict, first: str) -> str:
    lines = [f"| {first} | systems | rule, 2 steps | **0005, 2 steps** | rule, 3 steps | 0005, worst | energy left, rule → 0005 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in found.items():
        rule, guide = r["rule"], r["guide"]
        lines.append(f"| {name} | {r['systems']} | {100 * rule[2]['off']:.2g}% | **{100 * guide[2]['off']:.2g}%** | {100 * rule[3]['off']:.2g}% | {100 * guide[2]['worst']:.2g}% | {rule[2]['energy']:.1e} → {guide[2]['energy']:.1e} |")
    return "\n".join(lines)


def verdict(report: dict) -> str:
    """Whether what was learned pays: beside the rule, which may take a step more in the time the network needs."""
    def middle(way: str, steps: int) -> float:
        off = [r[way][steps]["off"] for r in report["fields"].values()]
        return 100 * math.exp(sum(math.log(max(x, 1e-7)) for x in off) / len(off))

    r = report["speed"][-1]
    own, more = middle("guide", 2), middle("rule", 3)
    ms = {k: 1000 * r[k] / r["at_once"] for k in ("rule 2", "guide 2", "rule 3")}
    pays = own < more or ms["guide 2"] < ms["rule 3"] and own < middle("rule", 2)
    return (f"**{'What was learned pays' if pays else 'What was learned does not pay'}.** Over all fields 0005 is {own:.3f}% off after 2 steps, in {ms['guide 2']:.3f} ms a system; "
            f"the rule alone {middle('rule', 2):.3f}% in {ms['rule 2']:.3f} ms, and with a step more {more:.3f}% in {ms['rule 3']:.3f} ms ({r['at_once']} at once).")  # fmt: skip


def page(report: dict) -> str:
    speed = ["| systems at once | unknowns each | rule, 2 steps | 0005, 2 steps | rule, 3 steps | memory |", "|---:|---:|---:|---:|---:|---:|"]
    for r in report["speed"]:
        memory = "" if r["memory"] is None else f"{r['memory']:.0f} MiB"
        speed.append(f"| {r['at_once']} | {r['unknowns']} | {1000 * r['rule 2']:.1f} ms | {1000 * r['guide 2']:.1f} ms | {1000 * r['rule 3']:.1f} ms | {memory} |")
    m = report["machine"]
    on = ", ".join(g["name"] for g in m["gpus"]) or f"{m['threads']} processors, no GPU"
    return "\n\n".join([
        f"### GEODE 0005 {report['config']['edition'].capitalize()}: {report['parameters']:,} parameters, every field ({on})", verdict(report),
        "How far the small system's answers are from the true means, for systems never taught (median over the systems and 32 loads each).",
        _table(report["fields"], "field"), "#### The benchmark scenes, never taught either", _table(report["suite"], "scene"),
        "#### Time to find the small systems", "\n".join(speed), "#### The GPUs while teaching", gauge_table(report["gpu_training"]),
    ])  # fmt: skip


def _work(rank: int, world: int, cfg: GuideConfig, school: SchoolConfig, out: str, port: int, data: str) -> None:
    cuda = torch.cuda.is_available()
    device = torch.device("cuda", rank) if cuda else torch.device("cpu")
    if world > 1:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        dist.init_process_group("nccl" if cuda else "gloo", rank=rank, world_size=world, timeout=timedelta(hours=2))
    with Gauge([rank] if cuda else []) as gauge:
        tasks = [Task(**t).to(device) for t in torch.load(f"{data}/taught.pt", weights_only=True, mmap=True)[rank::world]]
        aside = [Task(**t).to(device) for t in torch.load(f"{data}/unseen.pt", weights_only=True)]
        guide, history = teach(cfg, school, tasks, aside, rank, world, gauge)
    Path(out, f"gauge_{rank}.json").write_text(json.dumps(gauge.report()))
    if rank == 0:
        save_guide(guide, Path(out, f"geode0005_{cfg.edition}.kmdl"), school=asdict(school), history=history, fields=list(FIELDS))
    if world > 1:
        dist.destroy_process_group()


def run(cfg: GuideConfig, school: SchoolConfig, out: Path) -> dict:
    """Draw the systems, teach on every GPU there is, test, and write the weights, the report and its page into `out`."""
    out.mkdir(parents=True, exist_ok=True)
    data = Path(tempfile.gettempdir()) / f"geode0005_{school.each}x{school.unseen}_{school.seed}"
    data.mkdir(exist_ok=True)
    begun, names = time.perf_counter(), [f for f in FIELDS for _ in range(school.unseen)]
    prepare(_one, [(f, school.seed * 10**7 + k) for k in range(school.each) for f in FIELDS], data / "taught.pt")
    unseen = prepare(_one, [(f, UNSEEN + k) for f in FIELDS for k in range(school.unseen)], data / "unseen.pt")
    from geode.benchmarks import build_commercial_suite

    scenes = list(dict(build_commercial_suite()))
    suite = prepare(_suite, scenes, data / "suite.pt")
    drawing = time.perf_counter() - begun
    print(f"[GEODE 0005 {cfg.edition}] {school.each * len(FIELDS)} systems of {len(FIELDS)} fields drawn in {drawing:.0f}s", flush=True)
    world = max(1, torch.cuda.device_count())
    if world == 1:
        _work(0, 1, cfg, school, str(out), 0, str(data))
    else:
        mp.spawn(_work, args=(world, cfg, school, str(out), 29500 + os.getpid() % 2000, str(data)), nprocs=world, join=True)
    used = merge_reports([json.loads((out / f"gauge_{r}.json").read_text()) for r in range(world)])
    for r in range(world):
        (out / f"gauge_{r}.json").unlink()
    used["seconds"]["draw"] = drawing
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    guide, notes = load_guide(out / f"geode0005_{cfg.edition}.kmdl", device)
    unseen, suite = [t.to(device) for t in unseen], [t.to(device) for t in suite]
    report = {"config": asdict(cfg), "parameters": guide.num_parameters(), "school": asdict(school), "history": notes["history"], "machine": machine(),
              "fields": examine(guide, unseen, names), "suite": examine(guide, suite, scenes), "speed": clock(guide, unseen), "gpu_training": used}  # fmt: skip
    (out / f"geode0005_{cfg.edition}.json").write_text(json.dumps(report, indent=1))
    (out / f"geode0005_{cfg.edition}.md").write_text(page(report) + "\n")
    if importlib.util.find_spec("matplotlib"):
        from geode.coarse.charts import every_field

        every_field(report, out / f"geode0005_{cfg.edition}.png")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m geode.coarse.school", description=__doc__)
    parser.add_argument("--edition", choices=("research", "scaled"), default="research")
    parser.add_argument("--out", type=Path, default=Path("geode0005"))
    for f in fields(SchoolConfig):
        parser.add_argument(f"--{f.name}", type=type(f.default), default=None, help=f"in place of the edition's own (research: {f.default})")
    args = parser.parse_args()
    given = {f.name: getattr(args, f.name) for f in fields(SchoolConfig) if getattr(args, f.name) is not None}
    report = run(getattr(GuideConfig, args.edition)(), replace(SchoolConfig.of(args.edition), **given), args.out)
    print(page(report))


if __name__ == "__main__":
    main()
