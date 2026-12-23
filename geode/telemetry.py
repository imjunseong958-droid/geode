"""How hard the GPUs work, second by second, and at what: whether a run is held up, and where.

`nvidia-smi` is read twice a second beside the work, and each reading is put down to the phase the work was in.
Its "utilization" only says that something ran, so power is kept too: a GPU that is "busy" at a third of its power is
being fed work in crumbs; and its clock and heat, for one that has grown hot slows down.
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Iterator, Optional

import torch

_ASKED = {
    "index": "gpu", "utilization.gpu": "busy", "memory.used": "memory", "memory.total": "memory_total", "power.draw": "power",
    "power.limit": "power_limit", "clocks.sm": "clock", "clocks.max.sm": "clock_limit", "temperature.gpu": "heat",
}  # fmt: skip
IDLE_BELOW = 10.0  # percent


def read_line(line: str) -> Optional[dict]:
    """One line of `nvidia-smi --format=csv,noheader,nounits`, or nothing if it is not a reading."""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != len(_ASKED) or not parts[0].isdigit():
        return None

    def number(text: str) -> float:
        try:
            return float(text)
        except ValueError:  # "[N/A]"
            return float("nan")

    return dict(zip(_ASKED.values(), [int(parts[0])] + [number(p) for p in parts[1:]]))


class Gauge:
    """Used as `with Gauge(gpus) as gauge:` with `with gauge.phase("..."):` round each kind of work inside."""

    def __init__(self, gpus: Optional[list[int]] = None, every: float = 0.5):
        self.gpus = list(range(torch.cuda.device_count())) if gpus is None else gpus
        self.every, self.readings, self.seconds, self.pieces = every, [], defaultdict(float), defaultdict(float)
        self._now, self._stop, self._thread, self._start = "other", threading.Event(), None, 0.0

    def __enter__(self) -> "Gauge":
        self._start = time.perf_counter()
        for g in self.gpus:
            torch.cuda.reset_peak_memory_stats(g)
        if self.gpus and shutil.which("nvidia-smi"):
            self._stop.clear()
            self._thread = threading.Thread(target=self._watch, daemon=True)
            self._thread.start()
        return self

    def _watch(self) -> None:
        ask = ["nvidia-smi", f"--query-gpu={','.join(_ASKED)}", "--format=csv,noheader,nounits", "-i", ",".join(map(str, self.gpus))]
        while not self._stop.wait(self.every):
            try:
                said = subprocess.run(ask, capture_output=True, text=True, timeout=10).stdout
            except (OSError, subprocess.TimeoutExpired):  # a reading missed is no reason to stop the work
                continue
            for line in said.splitlines():
                self.take(line)

    def take(self, line: str) -> None:
        found = read_line(line)
        if found is not None:
            self.readings.append(found | {"phase": self._now, "at": time.perf_counter() - self._start})

    def __exit__(self, *_exc) -> None:
        self.seconds["all"] = time.perf_counter() - self._start
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=15)

    def _settle(self) -> None:
        """Wait for what the GPUs were asked, so that time is put down to the work that took it."""
        if torch.cuda.is_available():
            for g in self.gpus:
                torch.cuda.synchronize(g)

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Work of seconds or more: the GPUs' readings meanwhile are put down to it."""
        before, self._now, start = self._now, name, time.perf_counter()
        try:
            yield
        finally:
            self._settle()
            self._now = before
            self.seconds[name] += time.perf_counter() - start

    @contextmanager
    def piece(self, name: str) -> Iterator[None]:
        """A short part of a phase, only timed: a GPU's own figure for its load looks back up to a second."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self._settle()
            self.pieces[name] += time.perf_counter() - start

    def report(self) -> dict:
        """Seconds of each phase, and for each GPU, over all and by phase, how busy it was."""

        def sum_up(rows: list[dict]) -> dict:
            def mean(key: str) -> float:
                real = [r[key] for r in rows if r[key] == r[key]]
                return sum(real) / len(real) if real else float("nan")

            return {
                "readings": len(rows), "busy": mean("busy"),
                "idle_share": 100 * sum(r["busy"] < IDLE_BELOW for r in rows) / len(rows),
                "power": mean("power"), "power_share": 100 * mean("power") / mean("power_limit"),
                "clock_share": 100 * mean("clock") / mean("clock_limit"), "hottest": max(r["heat"] for r in rows),
                "memory_peak": max(r["memory"] for r in rows), "memory_total": rows[0]["memory_total"],
            }  # fmt: skip

        gpus = {}
        for g in sorted({r["gpu"] for r in self.readings}):
            rows = [r for r in self.readings if r["gpu"] == g]
            phases = {p: sum_up([r for r in rows if r["phase"] == p]) for p in dict.fromkeys(r["phase"] for r in rows)}
            thin = rows[:: max(1, len(rows) // 600)]
            line = [[round(r["at"], 1), r["busy"], r["memory"], r["power"], r["phase"]] for r in thin]
            gpus[g] = sum_up(rows) | {"phases": phases, "line": line}
            if g in self.gpus and torch.cuda.is_available():
                gpus[g]["torch_peak"] = torch.cuda.max_memory_allocated(g) / 2**20
        return {"seconds": dict(self.seconds), "pieces": dict(self.pieces), "gpus": gpus}


def merge_reports(reports: list[dict]) -> dict:
    """One report from those of several processes, each of which watched its own GPU."""
    longest: dict = {"seconds": {}, "pieces": {}}
    for r in reports:
        for kind, kept in longest.items():
            for k, v in r[kind].items():
                kept[k] = max(kept.get(k, 0.0), v)
    return longest | {"gpus": {g: v for r in reports for g, v in r["gpus"].items()}}


def gauge_table(report: dict) -> str:
    """The report as Markdown."""
    seconds = report["seconds"]
    lines = ["| GPU | phase | seconds | busy | idle | power | clock | hottest | memory (MiB) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for g, all_of_it in report["gpus"].items():
        for name, r in [("all", all_of_it)] + sorted(all_of_it["phases"].items(), key=lambda p: -seconds.get(p[0], 0.0)):
            lines.append(f"| {g} | {name} | {seconds.get(name, float('nan')):.1f} | {r['busy']:.0f}% | {r['idle_share']:.0f}% "
                         f"| {r['power_share']:.0f}% | {r['clock_share']:.0f}% | {r['hottest']:.0f} °C | {r['memory_peak']:.0f} / {r['memory_total']:.0f} |")  # fmt: skip
    if not report["gpus"]:
        lines = ["No GPU was read.", "", "| phase | seconds |", "|---|---:|"]
        lines += [f"| {k} | {v:.1f} |" for k, v in sorted(seconds.items(), key=lambda p: -p[1])]
    if report["pieces"]:
        lines += ["", "Of which " + ", ".join(f"{k} {v:.1f} s" for k, v in report["pieces"].items()) + "."]
    return "\n".join(lines)
