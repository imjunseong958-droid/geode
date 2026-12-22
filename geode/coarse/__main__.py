"""`python -m geode.coarse`: simulate, teach, test and report one edition of GEODE 0005."""

from __future__ import annotations

import argparse
import json
from dataclasses import fields, replace
from pathlib import Path

import torch

from geode.coarse.bench import bench_table, run_bench
from geode.coarse.gauge import Gauge, gauge_table
from geode.coarse.maker import CoarseConfig
from geode.coarse.train import TrainConfig, run


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m geode.coarse", description=__doc__)
    parser.add_argument("--edition", choices=("research", "scaled"), default="research")
    parser.add_argument("--dim", type=int, choices=(2, 3), default=3)
    parser.add_argument("--block", type=int, default=4, help="fine cells along each axis of a coarse one")
    parser.add_argument("--out", type=Path, default=Path("geode0005"))
    parser.add_argument("--test-bodies", type=int, default=64)
    for f in fields(TrainConfig):
        name, instead = f.name.replace("_", "-"), f"in place of the edition's own (research: {f.default})"
        parser.add_argument(f"--{name}", type=type(f.default), default=None, help=instead)
    args = parser.parse_args()
    cfg = getattr(CoarseConfig, args.edition)(args.dim, args.block)
    given = {f.name: getattr(args, f.name) for f in fields(TrainConfig) if getattr(args, f.name) is not None}
    train = replace(TrainConfig.of(args.edition), **given)

    maker, notes, used = run(cfg, train, args.out)
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    with Gauge([0] if device.type == "cuda" else []) as gauge:
        bench = run_bench(maker.to(device), train.cells, device, args.test_bodies, gauge=gauge)
    report = {"bench": bench, "training": notes, "gpu_training": used, "gpu_testing": gauge.report()}
    name = f"geode0005_{args.edition}_{args.dim}d"
    (args.out / f"{name}.json").write_text(json.dumps(report, indent=1))
    page = "\n\n".join([bench_table(bench), "#### Teaching", gauge_table(used), "#### Testing", gauge_table(gauge.report())])
    (args.out / f"{name}.md").write_text(page + "\n")
    print(page)


if __name__ == "__main__":
    main()
