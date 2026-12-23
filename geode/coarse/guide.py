"""What GEODE 0005 learns: to find the spread of any physics in fewer steps (docs/geode0005_theory.md, section 6).

The rule fixes what is right: of all spreads that stay within reach, have no mean and carry the kept motions, the one of
least energy. Conjugate gradients walk there. The network says, from how strongly the groups are tied and from what is left
over, how far to go in each part at each step. Every step then goes to the lowest point along the way it was told, so with
any weights at all the energy only falls, and a network that has learned nothing is the rule itself.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from geode.coarse.maker import COARSE_GENERATION, GEODE_NONCOMMERCIAL_LICENSE, verify_and_read_kmdl, write_kmdl
from geode.coarse.shrink import FLAT, KEPT, _blocks, _members, _root, group_motions, held_inverse, tied_groups

GROUP_FACTS, TIE_FACTS, STEPS_TOLD = 6, 5, 3


@dataclass(frozen=True)
class GuideConfig:
    edition: str = "research"
    width: int = 48
    rounds: int = 3

    @classmethod
    def research(cls) -> "GuideConfig":
        """Small and quick, for trying ideas and taking benchmarks."""
        return cls()

    @classmethod
    def scaled(cls) -> "GuideConfig":
        """The one to grow."""
        return cls("scaled", 192, 5)


@dataclass
class Task:
    """One system, dense, in units where each node by itself costs 1 to move; with what is known of its spread."""

    matrix: Tensor  # A (unknowns, unknowns)
    motions: Tensor  # B (unknowns, coarse), orthonormal
    near: Tensor  # the inverse of each group among its motions without a mean
    start: Tensor  # the least spread that carries the kept motions (unknowns, coarse)
    best: Tensor  # the spread with nothing in its way, less B
    kept: Tensor  # (coarse, kept motions)
    back: Tensor  # (groups, kept, kept)
    row: Tensor  # the group of every unknown, one-hot
    column: Tensor  # the group of every coarse unknown, one-hot
    hops: Tensor  # (groups, groups): 0, 1, 2, or 3 for out of reach
    facts: Tensor  # (groups, GROUP_FACTS)
    ties: Tensor  # (groups, groups, TIE_FACTS)
    pair: Tensor  # (2, pairs): groups next to each other
    pair_at: Tensor  # (3, entries): row, column and pair of every entry of `pair_near`
    pair_near: Tensor  # the inverse of each two together, among their motions without a mean

    def to(self, *how) -> "Task":
        return Task(**{k: v.to(*how) if v.is_floating_point() else v.to([h for h in how if not isinstance(h, torch.dtype)][0]) for k, v in vars(self).items()})


def _log(x: Tensor) -> Tensor:
    return torch.log10(x.clamp_min(1e-8)) / 4


def make_task(matrix: Tensor, motions: Tensor, node: Tensor, cheap: int = 2, reach: int = 2, rounds: int = 2) -> Task:
    """`matrix` (dense, double), its free `motions`, the `node` of every unknown; `cheap` motions of the whole are carried too."""
    n, sparse = len(node), matrix.to_sparse_coo().coalesce()
    nodes = _members(torch.unique(node, return_inverse=True)[1])
    thin = _blocks(sparse, nodes, lambda b: torch.linalg.inv(_root(b))).to_dense()
    a, thick = thin @ matrix @ thin, _blocks(sparse, nodes, _root).to_dense()
    a = 0.5 * (a + a.T)
    whole = torch.cat([thick @ motions, torch.linalg.eigh(a)[1][:, :cheap]], 1)
    group = tied_groups(sparse, node, rounds)
    members = _members(group)
    free = group_motions(thick @ motions, members, torch.eye(n, dtype=a.dtype).to_sparse_coo().coalesce())
    b, home = free.to_dense(), torch.zeros(free.shape[1], dtype=torch.long)
    home[free.indices()[1]] = group[free.indices()[0]]
    row, column = nn.functional.one_hot(group).to(a.dtype), nn.functional.one_hot(home, len(members)).to(a.dtype)

    def sums(x: Tensor, left: Tensor, right: Tensor) -> Tensor:
        return left.T @ x @ right

    tied = (sums(a.abs(), row, row) > 1e-9).to(a.dtype)
    far, hops = torch.eye(len(members), dtype=a.dtype), torch.full((len(members),) * 2, reach + 1)
    for hop in range(reach + 1):
        hops = torch.where((far > 0) & (hops > hop), hop, hops)
        far = far @ tied
    near = torch.zeros_like(a)
    for mine in members:
        near[mine[:, None], mine] = held_inverse(a[mine][:, mine], b[mine])
    # Everything left to itself, and what the few kept motions do then.
    push = near.new_zeros(b.shape)
    left, size, _ = torch.linalg.svd(b, full_matrices=True)
    bends = left[:, b.shape[1] :]
    if bends.shape[1]:
        push = -bends @ torch.linalg.solve(bends.T @ a @ bends, bends.T @ a @ b)
    left, size, _ = torch.linalg.svd(b.T @ whole, full_matrices=False)
    kept = left[:, size > FLAT * size[0]]
    within = (hops <= reach).to(a.dtype)
    told = torch.einsum("gc,ci,cj->gij", within @ column.T, kept, kept)
    size, way = torch.linalg.eigh(told)
    back = (way * torch.where(size > KEPT * size[:, -1:], 1 / size, torch.zeros_like(size))[:, None]) @ way.mT
    start = torch.einsum("ni,nij,cj->nc", push @ kept, back[group], kept) * (row @ within @ column.T)
    # What the network is told: nothing with a unit, nothing that turns with the axes.
    half = torch.zeros_like(a)
    for mine in members:
        half[mine[:, None], mine] = _root(near[mine][:, mine]) if float(near[mine][:, mine].abs().max()) > 0 else 0.0
    bend, drag, whole_tie = half @ a @ half, half @ a @ b, b.T @ a @ b
    square = sums(drag**2, row, column)
    ties = torch.stack([_log(sums(bend**2, row, row)), _log(square), _log(square.T), _log(sums(whole_tie**2, column, column)), sums(drag**2, row, column) ** 0.25], -1)
    many = torch.stack([row.sum(0), column.sum(0)], 1)
    own = torch.stack([_log(square.diagonal()), _log(square.sum(1)), _log((whole_tie.diagonal() @ column) / many[:, 1]), _log(near.diagonal() @ row / many[:, 0])], 1)
    pair = torch.triu(tied, 1).nonzero().T
    at, values = [torch.zeros((3, 0), dtype=torch.long)], [near.new_zeros(0)]
    for k, (one, two) in enumerate(pair.T.tolist()):
        mine = torch.cat([members[one], members[two]])
        at.append(torch.stack([mine.repeat_interleave(len(mine)), mine.repeat(len(mine)), torch.full((len(mine) ** 2,), k)]))
        values.append(held_inverse(a[mine][:, mine], b[mine]).reshape(-1))
    return Task(a, b, near, start, push, kept, back, row, column, hops, torch.cat([torch.log2(many) / 4, own], 1), ties, pair, torch.cat(at, 1), torch.cat(values))


def together(tasks: list[Task]) -> Task:
    """A batch: every tensor with the tasks along a new first axis, filled up with nothing; pairs are counted through."""
    out = {}
    count = max(len(t.matrix) for t in tasks)
    groups = max(len(t.facts) for t in tasks)
    for name in Task.__dataclass_fields__:
        parts = [getattr(t, name) for t in tasks]
        if name in ("pair", "pair_at", "pair_near"):
            continue
        size = [max(p.shape[k] for p in parts) for k in range(parts[0].dim())]
        full = parts[0].new_full((len(parts), *size), 9 if name == "hops" else 0)
        for k, p in enumerate(parts):
            full[(k, *(slice(s) for s in p.shape))] = p
        out[name] = full
    pair, at, before = [], [], 0
    for k, t in enumerate(tasks):  # groups and entries as places in the whole batch laid flat
        pair.append(t.pair + k * groups)
        at.append(torch.stack([k * count * count + t.pair_at[0] * count + t.pair_at[1], t.pair_at[2] + before]))
        before += t.pair.shape[1]
    return Task(**out, pair=torch.cat(pair, 1), pair_at=torch.cat(at, 1), pair_near=torch.cat([t.pair_near for t in tasks]))


def _mlp(into: int, width: int, out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(into, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, out))


def _inner(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum((-2, -1), keepdim=True)


class Guide(nn.Module):
    def __init__(self, cfg: GuideConfig):
        super().__init__()
        self.cfg, w = cfg, cfg.width
        self.read = nn.Linear(GROUP_FACTS, w)
        self.say = nn.ModuleList(_mlp(2 * w + TIE_FACTS, w, w) for _ in range(cfg.rounds))
        self.hear = nn.ModuleList(_mlp(2 * w, w, w) for _ in range(cfg.rounds))
        self.part = _mlp(2 * w + TIE_FACTS + 4 + 4 + STEPS_TOLD, w, 1)  # how much of what is left over to act on
        self.two = _mlp(2 * w + TIE_FACTS + STEPS_TOLD, w, 1)  # how much to trust two groups taken together
        with torch.no_grad():  # to begin with, all of it and none of them: the rule by itself
            for last in (self.part[-1], self.two[-1]):
                last.weight.zero_()
                last.bias.zero_()

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, t: Task, steps: int = 2, plain: bool = False) -> list[Tensor]:
        """The spread, less `B`, after each of `steps` steps; `plain` takes them by the rule alone."""
        b, n, groups = len(t.matrix), t.matrix.shape[1], t.facts.shape[1]
        reach = t.row @ (t.hops <= 2).to(t.matrix.dtype) @ t.column.mT
        back = (t.row @ t.back.flatten(2)).view(b, n, *t.back.shape[2:])

        def allowed(x: Tensor) -> Tensor:
            x = reach * (x - t.motions @ (t.motions.mT @ x))
            return x - reach * ((back @ (x @ t.kept)[..., None])[..., 0] @ t.kept.mT)

        x, last, pushed, drop = t.start, None, None, None
        left = allowed(t.matrix @ (t.best - x))  # what is left over, -A (B + x); the best spread has none
        if not plain:
            h = self.read(t.facts)
            next_to = ((t.hops == 1).to(h.dtype))[..., None]
            for say, hear in zip(self.say, self.hear):
                here, there = h[:, :, None].expand(-1, -1, groups, -1), h[:, None].expand(-1, groups, -1, -1)
                h = h + hear(torch.cat([h, (next_to * say(torch.cat([here, there, t.ties], -1))).sum(2)], -1))
            here, there = h[:, :, None].expand(-1, -1, groups, -1), h[:, None].expand(-1, groups, -1, -1)
            hop = nn.functional.one_hot(t.hops.clamp_max(3), 4).to(h.dtype)
            flat, tie = h.flatten(0, 1), t.ties.flatten(0, 1)[t.pair[0], t.pair[1] % groups]
            both = torch.cat([flat[t.pair[0]] + flat[t.pair[1]], (flat[t.pair[0]] - flat[t.pair[1]]).abs(), tie], -1)
        out = []
        for k in range(steps):
            if plain:
                way = t.near @ left
            else:
                told = torch.zeros(STEPS_TOLD, dtype=h.dtype, device=h.device)
                told[min(k, STEPS_TOLD - 1)] = 1
                size = (t.row.mT @ (left * (t.near @ left)) @ t.column).clamp_min(0)  # what each part would still give
                done = torch.zeros_like(size) if drop is None else drop
                all_of_it = size.sum((1, 2), keepdim=True).clamp_min(1e-30)
                seen = torch.stack([_log(size / size.sum(1, keepdim=True).clamp_min(1e-30)), _log(size / all_of_it), _log(size / size.amax(2, keepdim=True).clamp_min(1e-30)), _log(done / all_of_it)], -1)
                much = torch.exp(3 * torch.tanh(self.part(torch.cat([here, there, t.ties, hop, seen, told.expand(b, groups, groups, -1)], -1))[..., 0] / 3))
                trust = torch.exp(self.two(torch.cat([both, told.expand(len(both), -1)], -1))[:, 0].clamp(-6, 3) - 4)
                near = t.near + torch.zeros(b * n * n, dtype=left.dtype, device=left.device).index_add(0, t.pair_at[0], t.pair_near * trust[t.pair_at[1]]).view(b, n, n)
                way = near @ (left * (t.row @ much @ t.column.mT))
                drop = size
            way = allowed(way)
            if last is not None:  # the last way is done with: take out what would undo it
                way = way - _inner(way, pushed) / _inner(last, pushed).clamp_min(1e-30) * last
            push = t.matrix @ way
            far = _inner(way, left) / _inner(way, push).clamp_min(1e-30)
            x, left, last, pushed = x + far * way, left - far * allowed(push), way, push
            out.append(x)
        return out


def energy_left(t: Task, x: Tensor) -> Tensor:
    """How much more the spread costs than the best with nothing in its way, in parts of what bending saves at all; one a task."""
    miss = x - t.best
    return (miss * (t.matrix @ miss)).sum((-2, -1)) / (t.best * (t.matrix @ t.best)).sum((-2, -1)).clamp_min(1e-30)


def answers_off(t: Task, x: Tensor, loads: int = 32, seed: int = 0) -> Tensor:
    """How far the small system's answers are from the true means, (tasks,): the median over random loads, in parts of the mean."""
    a, b, x = t.matrix.double(), t.motions.double(), x.double()
    n = t.row.sum(-1)
    a = a + torch.diag_embed((n == 0).double())
    there = torch.diag_embed((t.column.sum(-1) == 0).double())
    force = torch.randn((*a.shape[:2], loads), dtype=a.dtype, generator=torch.Generator().manual_seed(seed)).to(a.device) * n[..., None]
    true, p = b.mT @ torch.linalg.solve(a, force), b + x
    found = torch.linalg.solve(p.mT @ a @ p + there, p.mT @ force)
    return ((found - true).norm(dim=1) / true.norm(dim=1)).median(1).values


def save_guide(guide: Guide, path: str | Path, **notes) -> None:
    """Keep a guide as a .kmdl capsule; `notes` are anything JSON can hold."""
    manifest = {
        "model_id": f"kerf.geode.{guide.cfg.edition}",
        "version": COARSE_GENERATION,
        "family": "geode",
        "config": asdict(guide.cfg) | {"writes": "guide", "notes": notes},
        "metadata": {"family": "GEODE", "generation": COARSE_GENERATION, "license": GEODE_NONCOMMERCIAL_LICENSE,
                     "params": str(guide.num_parameters()), "writes": "how to find the small system of any physics"},
    }  # fmt: skip
    write_kmdl(path, manifest, {k: v.detach().cpu().numpy().astype("float32") for k, v in guide.state_dict().items()})


def load_guide(path: str | Path, device: torch.device | str = "cpu") -> tuple[Guide, dict]:
    manifest, tensors, _ = verify_and_read_kmdl(path)
    config = dict(manifest["config"])
    if manifest["version"] != COARSE_GENERATION or config.pop("writes", None) != "guide":
        raise ValueError(f"{path} does not hold a guide of generation {COARSE_GENERATION}")
    notes = config.pop("notes")
    guide = Guide(GuideConfig(**config)).to(device)
    guide.load_state_dict({k: torch.from_numpy(v) for k, v in tensors.items()})
    return guide, notes
