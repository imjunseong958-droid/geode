"""`python -m geode.coarse`: simulate, teach, test and report one edition of GEODE 0005."""

from __future__ import annotations

import argparse
import importlib.util
import json
import tempfile
from dataclasses import fields, replace
from pathlib import Path

import torch

from geode.coarse.bench import bench_table, run_bench
from geode.coarse.gauge import Gauge, gauge_table
from geode.coarse.maker import CoarseConfig
from geode.coarse.speed import run_speed, scaling, speed_table
from geode.coarse.train import TrainConfig, run
from geode.coarse.truth import FAMILIES, simulate


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m geode.coarse", description=__doc__)
    parser.add_argument("--edition", choices=("research", "scaled"), default="research")
    parser.add_argument("--dim", type=int, choices=(2, 3), default=3)
    parser.add_argument("--block", type=int, default=4, help="fine cells along each axis of a coarse one")
    parser.add_argument("--out", type=Path, default=Path("geode0005"))
    parser.add_argument("--test-bodies", type=int, default=64)
    parser.add_argument("--teach-only", action="store_true", help="leave the tests of what it learned for later")
    for f in fields(TrainConfig):
        name, instead = f.name.replace("_", "-"), f"in place of the edition's own (research: {getattr(TrainConfig.of('research'), f.name)})"
        parser.add_argument(f"--{name}", type=type(f.default), default=None, help=instead)
    args = parser.parse_args()
    cfg = getattr(CoarseConfig, args.edition)(args.dim, args.block)
    given = {f.name: getattr(args, f.name) for f in fields(TrainConfig) if getattr(args, f.name) is not None}
    train = replace(TrainConfig.of(args.edition), **given)

    maker, notes, used = run(cfg, train, args.out)
    name = f"geode0005_{args.edition}_{args.dim}d"
    if args.teach_only:
        (args.out / f"{name}.json").write_text(json.dumps({"training": notes, "gpu_training": used}, indent=1))
        return
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    maker = maker.to(device)
    with Gauge([0] if device.type == "cuda" else []) as gauge:
        bench = run_bench(maker, train.cells, device, args.test_bodies, gauge=gauge)
    some, fine = simulate(torch.Generator(device).manual_seed(77), FAMILIES["same"], 8, cfg.dim, cfg.block, train.cells)
    speed = run_speed(maker, some, fine, train)
    del some, fine
    if torch.cuda.device_count() > 1:
        with tempfile.TemporaryDirectory() as aside:  # makers taught for the clock alone are not to be kept
            speed["scaling"] = scaling(cfg, train, Path(aside))
    report = {"bench": bench, "training": notes, "speed": speed, "gpu_training": used, "gpu_testing": gauge.report()}
    (args.out / f"{name}.json").write_text(json.dumps(report, indent=1))
    page = "\n\n".join([bench_table(bench), "#### Speed", speed_table(speed), "#### The GPUs while teaching", gauge_table(used),
                        "#### The GPUs while testing", gauge_table(gauge.report())])  # fmt: skip
    (args.out / f"{name}.md").write_text(page + "\n")
    print(page)
    if importlib.util.find_spec("matplotlib"):
        from geode.coarse.charts import accuracy, hardware

        for draw in (accuracy, hardware):
            draw({args.edition.capitalize(): report}, args.out / f"{name}_{draw.__name__}.png")


if __name__ == "__main__":
    main()
