"""The reports of one or both editions, drawn: `accuracy` for what comes out right, `hardware` for what it takes."""

from __future__ import annotations

import functools
from pathlib import Path

INK, SOFT_INK, GRID = "#191919", "#666666", "#e7e7e7"
HUE = {"Theory": "#9c9c9c", "Research": "#257de0", "Scaled": "#f47230"}
WORK = {"simulate": "#00b894", "teach": "#6a4ce2", "test": "#f2a600", "other": "#9c9c9c"}


LOOK = {
    "text.color": INK, "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlesize": 11, "axes.titlepad": 10,
    "axes.labelcolor": SOFT_INK, "xtick.color": SOFT_INK, "ytick.color": SOFT_INK, "axes.edgecolor": GRID, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.axisbelow": True, "axes.grid": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0, "grid.color": GRID,
    "grid.linewidth": 0.8, "legend.frameon": False, "legend.fontsize": 8.5, "lines.linewidth": 2, "lines.markersize": 6,
    "figure.facecolor": "white",
}  # fmt: skip


def _in_one_look(draw):
    @functools.wraps(draw)
    def drawn(*args, **more):
        import matplotlib.pyplot as plt

        with plt.rc_context(LOOK):
            return draw(*args, **more)

    return drawn


def _page(rows: int, title: str):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(rows, 2, figsize=(13, 4.1 * rows), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.12, h_pad=0.14)
    fig.suptitle(title, x=0.012, ha="left", fontsize=14)
    return fig, list(axes.flat)


def _empty(ax, why: str) -> None:
    ax.set(xticks=[], yticks=[])
    ax.grid(False)
    ax.text(0.5, 0.5, why, ha="center", va="center", color=SOFT_INK, transform=ax.transAxes)


def _plain_logs(ax, which: str) -> None:
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    for name in which:
        axis = getattr(ax, f"{name}axis")
        getattr(ax, f"set_{name}scale")("log")
        low, high = getattr(ax, f"get_{name}lim")()
        axis.set_major_locator(LogLocator(10, (1.0,) if high / low > 300 else (1.0, 2.0, 5.0)))
        axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}" if x >= 1 else f"{x:g}"))
        axis.set_minor_formatter(NullFormatter())


def _bars(ax, groups: list[str], series: dict[str, list[dict]], key: str = "median") -> None:
    wide = 0.8 / len(series)
    for k, (name, rows) in enumerate(series.items()):
        at = [g + wide * (k - (len(series) - 1) / 2) for g in range(len(groups))]
        value = [100 * r[key] for r in rows]
        drawn = ax.bar(at, value, wide - 0.03, color=HUE[name], label=name)
        if all("low" in r for r in rows):
            ends = [[v - 100 * r["low"] for v, r in zip(value, rows)], [100 * r["high"] - v for v, r in zip(value, rows)]]
            ax.errorbar(at, value, yerr=ends, fmt="none", ecolor=SOFT_INK, elinewidth=0.8, capsize=2)
        behind = {"facecolor": "white", "edgecolor": "none", "pad": 0.4, "alpha": 0.85}
        ax.bar_label(drawn, fmt="%.1f", fontsize=7.5, color=INK, padding=2, bbox=behind, zorder=5)
    ax.set_xticks(range(len(groups)), groups)
    ax.grid(False, axis="x")
    ax.set_ylim(0, 1.2 * ax.get_ylim()[1])
    ax.legend(ncols=3, loc="upper right")


@_in_one_look
def accuracy(reports: dict[str, dict], path: str | Path, growth: list[dict] | None = None):
    """`reports` by edition, `Research` and `Scaled`, as `python -m geode.coarse` writes them."""
    first = next(iter(reports.values()))
    benches = {name: r["bench"] for name, r in reports.items()}
    fig, ax = _page(4, f"GEODE 0005, {first['bench']['config']['dim']}D: what comes out right")

    a, families = ax[0], list(first["bench"]["statics"])
    series = {"Theory": [first["bench"]["statics"][f]["theory"] for f in families]}
    _bars(a, families, series | {n: [b["statics"][f]["geode"] for f in families] for n, b in benches.items()})
    a.set(title="Settled shape: median error on bodies never seen, by kind, with its 95% range", ylabel="% of the true motion")

    a = ax[1]
    for name, r in reports.items():
        h = r["training"]["history"]
        share = [100 * x["step"] / h[-1]["step"] for x in h]
        a.plot(share, [100 * x["error"] for x in h], color=HUE[name], alpha=0.4, label=f"{name}, bodies being taught")
        if "unseen" in h[0]:
            a.plot(share, [100 * x["unseen"] for x in h], color=HUE[name], label=f"{name}, bodies never seen ({h[-1]['seconds'] / 60:.0f} min)")
    theory = first["training"].get("unseen_theory")
    if theory:
        a.axhline(100 * theory, color=HUE["Theory"], ls="--", label="Theory, the same bodies")
    a.set(title="Error while learning", xlabel="% of the steps", ylabel="% of the true motion", ylim=(0, None))
    a.legend()

    a = ax[2]
    others = sorted((v["solve"] * 1000, 100 * v["median"], k) for k, v in first["bench"]["worth"]["rows"].items() if k != "geode")
    others = [(s, max(e, 0.01), k) for s, e, k in others]
    a.plot([o[0] for o in others], [o[1] for o in others], "o", color=HUE["Theory"], label="Theory and the fine mesh")
    for s, e, k in others:
        a.annotate(k, (s, e), (7, 4), textcoords="offset points", fontsize=8, color=SOFT_INK)
    for name, b in benches.items():
        own = b["worth"]["rows"]["geode"]
        faster = f", {b['worth']['sooner']:.1f}x sooner at equal error" if b["worth"]["sooner"] else ""
        a.plot(own["solve"] * 1000, 100 * own["median"], "D", ms=9, color=HUE[name], label=f"{name}{faster}")
    a.set(title="Error against time: lower and further left is better", xlabel="milliseconds a body, one solve", ylabel="% of the true motion")
    a.margins(0.16, 0.12)
    _plain_logs(a, "xy")
    a.legend(loc="lower left")

    a = ax[3]
    lines = {"Theory": first["bench"]["motion"]["theory"]} | {n: b["motion"]["geode"] for n, b in benches.items()}
    for name, row in lines.items():
        a.plot(range(1, len(row["by_time"]) + 1), [100 * e for e in row["by_time"]], color=HUE[name], label=f"{name}, {100 * row['median']:.1f}% in all")
    a.set(title="Let go from rest: error step by step", xlabel="step (24 to a swing)", ylabel="% of the motion", ylim=(0, None))
    a.legend()

    a = ax[4]
    lines = {"Theory": first["bench"]["statics"]["same"]["theory"]} | {n: b["statics"]["same"]["geode"] for n, b in benches.items()}
    for name, row in lines.items():
        e = [100 * x for x in row["errors"]]
        a.step([0] + e, [0] + [100 * (k + 1) / len(e) for k in range(len(e))], where="post", color=HUE[name], label=name)
    a.set(title="How many bodies come out within an error", xlabel="error, % of the true motion", ylabel="% of the bodies", ylim=(0, 102), xlim=(0, None))
    a.legend(loc="lower right")

    a, parts = ax[5], list(first["bench"]["statics"]["same"]["theory"]["aspects"])
    pick = lambda row: [{"median": row["aspects"][p]} for p in parts]  # noqa: E731
    _bars(a, [p.replace(" ", "\n") for p in parts], {name: pick(row) for name, row in lines.items()})
    a.set(title="What is off: median error, seen in several ways", ylabel="%")

    a, tests = ax[6], {"motion": "motion", "slopes": "derivative\nby the forces", "aim": "aim at\na shape", "turning": "the same body\nturned"}
    pick = lambda b, who: [b[t][who] for t in tests]  # noqa: E731
    _bars(a, list(tests.values()), {"Theory": pick(first["bench"], "theory")} | {n: pick(b, "geode") for n, b in benches.items()})
    a.set(title="Beyond the settled shape: median error with its 95% range", ylabel="%")

    a = ax[7]
    if growth:
        shades = ["#a9cdf4", "#6aa8ea", "#257de0", "#164f8f"]
        for shade, count in zip(shades[-len({g["taught"] for g in growth}) :], sorted({g["taught"] for g in growth})):
            rows = sorted((g["parameters"], 100 * g["median"]) for g in growth if g["taught"] == count)
            a.plot(*zip(*rows), "o-", color=shade, label=f"taught on {count:,} bodies")
        a.set(title="Growth: error by size and by how much is taught", xlabel="parameters", ylabel="% of the true motion")
        a.margins(0.08)
        a.set_ylim(0, 130 * max(g["median"] for g in growth))
        _plain_logs(a, "x")
        a.legend()
    else:
        _empty(a, "Growth was not measured in this run")
    fig.savefig(path, dpi=160)
    return fig


@_in_one_look
def hardware(reports: dict[str, dict], path: str | Path):
    first = next(iter(reports.values()))
    m = first["speed"]["machine"]
    on = f"{len(m['gpus'])} x {m['gpus'][0]['name']}" if m["gpus"] else f"no GPU, {m['threads']} of {m['cpus']} processors"
    fig, ax = _page(4, f"GEODE 0005, {first['bench']['config']['dim']}D: what it asks of the machine ({on})")
    speeds = {name: r["speed"] for name, r in reports.items()}

    def sweep(a, value: str, title: str, unit: str) -> None:
        for name, s in speeds.items():
            for what, line in (("settle", "o-"), ("read", "s:")):
                rows = [(r["batch"], r[value]) for r in s["throughput"][what] if r.get(value) is not None]
                if rows:
                    a.plot(*zip(*rows), line, color=HUE[name], label=f"{name}, {'one answer' if what == 'settle' else 'reading a body, once'}")
        rows = [(r["batch"], r[value]) for r in first["speed"]["throughput"].get("fine", []) if r.get(value) is not None]
        if rows:
            a.plot(*zip(*rows), "^-", color=HUE["Theory"], label="The fine mesh, one answer")
        if not a.lines:
            return _empty(a, "No GPU was read")
        a.set(title=title, xlabel="bodies at once", ylabel=unit)
        a.margins(0.06, 0.1)
        _plain_logs(a, "xy")
        if a is ax[0]:  # the same lines on all three
            low, high = a.get_ylim()
            a.set_ylim(low, high * (high / low) ** 0.45)
            a.legend(loc="upper left", ncols=2)

    sweep(ax[0], "bodies_per_second", "Throughput", "bodies a second")
    sweep(ax[1], "joules_per_body", "Energy, as the GPU draws it", "joules a body")
    sweep(ax[2], "memory", "Memory", "MiB at the most")

    a, waits = ax[3], {"read": "reading a body\n(once)", "settle": "one answer", "slope": "its gradient"}
    wide = 0.8 / (3 * len(speeds))
    for k, (name, s) in enumerate(speeds.items()):
        for q, (p, fade) in enumerate((("p50", 1.0), ("p90", 0.65), ("p99", 0.35))):
            at = [g + wide * (3 * k + q - (3 * len(speeds) - 1) / 2) for g in range(3)]
            drawn = a.bar(at, [1000 * s["latency"][w][p] for w in waits], wide * 0.9, color=HUE[name], alpha=fade, label=f"{name}, {p[1:]}%")
            a.bar_label(drawn, fmt="%.0f", fontsize=7.5, color=SOFT_INK, padding=2)
    a.set(title="One body at a time: 50, 90 and 99 of 100 are done within", ylabel="milliseconds")
    a.set_xticks(range(3), waits.values())
    a.grid(False, axis="x")
    a.set_ylim(0, 1.35 * a.get_ylim()[1])
    a.legend(ncols=len(speeds), loc="upper right")

    for a, (name, r) in zip(ax[4:6], reports.items()):
        gpus = r["gpu_training"]["gpus"]
        if not gpus:
            _empty(a, "No GPU was read")
        for lift, (g, use) in enumerate(sorted(gpus.items())):
            line, base = use["line"], 115 * lift
            a.axhspan(base, base + 100, color="#f4f4f4", lw=0)
            for kind in dict.fromkeys(x[4] for x in line):
                a.fill_between([x[0] / 60 for x in line], base, [base + (x[1] if x[4] == kind else 0) for x in line], step="mid",
                               color=WORK.get(kind, WORK["other"]), lw=0, label=kind if lift == 0 else None)  # fmt: skip
        if gpus:
            a.set_yticks([115 * k + 50 for k in range(len(gpus))], [f"GPU {g}" for g in sorted(gpus)])
            a.grid(False)
            a.set(title=f"{name}: how busy each GPU was while learning (the band is 100%)", xlabel="minutes", ylim=(0, 115 * len(gpus) + 20))
            a.legend(ncols=3, loc="upper right")
    if len(reports) == 1:
        _empty(ax[5], "One edition in this run")

    a, top = ax[6], first["speed"]["kernels"][:10]
    drawn = a.barh([k["kernel"][:44] for k in top], [k["share"] for k in top], 0.7, color=HUE[next(iter(reports))])
    a.bar_label(drawn, fmt="%.0f", fontsize=8, color=SOFT_INK, padding=3)
    a.invert_yaxis()
    a.grid(False, axis="y")
    a.set(title=f"Where a step of teaching goes ({next(iter(reports))}), % of the kernels' time")

    a = ax[7]
    drawn = False
    for name, s in speeds.items():
        rows = s.get("scaling") or []
        if len(rows) > 1:
            drawn = True
            a.plot([r["gpus"] for r in rows], [r["bodies_per_second"] / rows[0]["bodies_per_second"] for r in rows], "o-", color=HUE[name],
                   label=f"{name}, {100 * rows[-1]['efficiency']:.0f}% of the best there could be")  # fmt: skip
            a.plot([1, rows[-1]["gpus"]], [1, rows[-1]["gpus"]], "--", color=HUE["Theory"])
            a.set_xticks([r["gpus"] for r in rows])
    if drawn:
        a.set(title="Teaching on more GPUs: times as fast as on one", xlabel="GPUs")
        a.legend()
    else:
        _empty(a, "One GPU or none: scaling was not measured")
    fig.savefig(path, dpi=160)
    return fig


@_in_one_look
def every_field(report: dict, path: str | Path):
    """The report of `geode.coarse.school`, on one page."""
    import matplotlib.pyplot as plt

    name = report["config"]["edition"].capitalize()
    gpus = report["gpu_training"]["gpus"]
    heights = (1.9, 1, 0.8) if gpus else (1.9, 1)
    fig = plt.figure(figsize=(13, 3.7 * sum(heights)), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.12, h_pad=0.14)
    grid = fig.add_gridspec(len(heights), 2, height_ratios=heights)
    fig.suptitle(f"GEODE 0005 {name}: every field, systems never taught", x=0.012, ha="left", fontsize=14)
    for at, (key, title) in enumerate((("fields", "Drawn at random"), ("suite", "The benchmark scenes"))):
        a, found = fig.add_subplot(grid[0, at]), report[key]
        rows = sorted(found, key=lambda f: -found[f]["rule"][2]["off"])
        floor = 1e-5  # percent
        for y, f in enumerate(rows):
            two, three, own = (max(floor, 100 * found[f][w][k]["off"]) for w, k in (("rule", 2), ("rule", 3), ("guide", 2)))
            a.plot([three, two], [y, y], color=GRID, lw=2, zorder=1)
            for value, color, mark, label in ((two, HUE["Theory"], "o", "rule, 2 steps"), (three, HUE["Theory"], "|", "rule, 3 steps"), (own, HUE[name], "o", f"0005 {name}, 2 steps")):
                a.plot([value], [y], mark, color=color, ms=8, mew=2 if mark == "|" else 0, label=label if y == 0 else None, zorder=2)
        a.set_yticks(range(len(rows)), rows)
        a.invert_yaxis()
        a.grid(False, axis="y")
        a.set_xscale("log")
        a.set(title=title, xlabel="how far the answers are off, % (left is better)")
        a.legend(loc="lower right")
    a, h = fig.add_subplot(grid[1, 0]), report["history"]
    at = [r["step"] for r in h]
    a.plot(at, [r["left"] for r in h], color=HUE[name], alpha=0.4, label="taught")
    a.plot(at, [r["unseen"] for r in h], color=HUE[name], label="never taught")
    for key, line, label in (("theory", "-", "rule, 2 steps"), ("theory_one_more", ":", "rule, 3 steps")):
        a.plot([0, at[-1]], [h[0][key]] * 2, line, color=HUE["Theory"], label=label)
    a.set_yscale("log")
    a.set(title="Learning: error energy left after 2 steps", xlabel="step of teaching")
    a.legend(ncols=2)
    a = fig.add_subplot(grid[1, 1])
    for key, line, color, label in (("rule 2", "-", HUE["Theory"], "rule, 2 steps"), ("rule 3", ":", HUE["Theory"], "rule, 3 steps"), ("guide 2", "-", HUE[name], f"0005 {name}, 2 steps")):
        a.plot([r["at_once"] for r in report["speed"]], [1000 * r[key] / r["at_once"] for r in report["speed"]], line, marker="o", color=color, label=label)
    a.set(title="Time to find one small system, milliseconds", xlabel="systems at once")
    _plain_logs(a, "xy")
    a.legend()
    if gpus:
        a = fig.add_subplot(grid[2, :])
        for lift, (g, use) in enumerate(sorted(gpus.items())):
            line, base = use["line"], 115 * lift
            a.axhspan(base, base + 100, color="#f4f4f4", lw=0)
            a.fill_between([x[0] / 60 for x in line], base, [base + x[1] for x in line], step="mid", color=WORK["teach"], lw=0)
        a.set_yticks([115 * k + 50 for k in range(len(gpus))], [f"GPU {g}" for g in sorted(gpus)])
        a.grid(False)
        a.set(title="How busy each GPU was while teaching (the band is 100%)", xlabel="minutes", ylim=(0, 115 * len(gpus) + 5))
    fig.savefig(path, dpi=160)
    return fig
