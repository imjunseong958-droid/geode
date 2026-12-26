"""Top-level CLI for GEODE 0006 (`geode kaggle`, `geode train`, `geode export-rust-mirror`)."""

from __future__ import annotations

import argparse

from geode.kaggle import add_kaggle_arguments, run_from_args
from geode.spec import GEODE_MODEL_VERSION


def cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="geode",
        description=f"GEODE {GEODE_MODEL_VERSION} training, mirror & Kaggle console CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    kg = sub.add_parser(
        "kaggle",
        help="Run the unified Kaggle console pipeline (invariants, DDP ladder, zero-shot, contact, MZ .gmdl)",
    )
    add_kaggle_arguments(kg)

    tr = sub.add_parser("train", help="Forward directly to `python -m geode.fm.train`")
    tr.add_argument("train_args", nargs=argparse.REMAINDER)

    mr = sub.add_parser("export-rust-mirror", help="Forward directly to `python -m geode.export_rust_mirror`")
    mr.add_argument("mirror_args", nargs=argparse.REMAINDER)

    args = parser.parse_args(argv)
    if args.cmd == "kaggle":
        return run_from_args(args)
    if args.cmd == "train":
        from geode.fm.train import main as train_main

        rest = list(args.train_args)
        if rest and rest[0] == "--":
            rest = rest[1:]
        train_main(rest)
        return 0
    if args.cmd == "export-rust-mirror":
        from geode.export_rust_mirror import main as mirror_main

        rest = list(args.mirror_args)
        if rest and rest[0] == "--":
            rest = rest[1:]
        return int(mirror_main(rest))
    return 1


if __name__ == "__main__":
    raise SystemExit(cli_main())
