"""Cloth and solids that touch, themselves too: one step, held apart, by the small system of `shrink` (docs/geode0005_theory.md, 7).

    least  1/2 u'Ku - f'u   while   C u >= g

Each row of `C` keeps two points on their own sides of a plane between them. The plane stands still for the step, so what
is apart at the step's end was apart all the way there. There is one answer, and standing still is always allowed.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch import Tensor

from geode.coarse.fields import DOUBLE, _double
from geode.coarse.shrink import shrink
from geode.physics import ContactSpec, UnifiedScene, UnifiedState
from geode.spec import FIBER_DEFORMABLE

THICK = 0.004  # how far apart two surfaces are kept, metres
GIVE = 1e-3  # what is that close already may come closer by this part of its distance in a step, less the closer it is
CHUNK = 4_000_000  # pairs of boxes looked at in one go
Answer = Callable[[Tensor], Tensor]  # (unknowns, forces) -> how each moves the body
Solver = Callable[[Tensor], Answer]  # what answers for a sparse positive matrix


def _kept(d: Tensor, thick: float) -> Tensor:
    """How far apart what is `d` apart has to stay. A little less than it is, so standing still is well within what is allowed.

    Lying on each other for `n` steps, two surfaces are still `thick / (1 + GIVE n)` apart.
    """
    return torch.minimum(torch.full_like(d, thick), d * (1 - GIVE * (d / thick).clamp_max(1)))


def _on_triangle(p: Tensor, a: Tensor, b: Tensor, c: Tensor) -> Tensor:
    """The points of triangles closest to points."""
    ab, ac = b - a, c - a
    d1, d2 = (ab * (p - a)).sum(-1), (ac * (p - a)).sum(-1)
    d3, d4 = (ab * (p - b)).sum(-1), (ac * (p - b)).sum(-1)
    d5, d6 = (ab * (p - c)).sum(-1), (ac * (p - c)).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    total = (va + vb + vc).clamp_min(1e-300)
    best = a + ab * (vb / total)[:, None] + ac * (vc / total)[:, None]
    far = torch.where((va >= 0) & (vb >= 0) & (vc >= 0) & (va + vb + vc > 0), ((p - best) ** 2).sum(-1), math.inf)
    for s, t in ((a, b), (b, c), (a, c)):
        way = t - s
        on = s + way * (((p - s) * way).sum(-1) / (way * way).sum(-1).clamp_min(1e-300)).clamp(0, 1)[:, None]
        d = ((p - on) ** 2).sum(-1)
        best, far = torch.where((d < far)[:, None], on, best), torch.minimum(d, far)
    return best


def _on_edges(p: Tensor, q: Tensor, r: Tensor, s: Tensor) -> tuple[Tensor, Tensor]:
    """The points of the edges `pq` and `rs` closest to each other."""
    ends = [(p, _on_edge(p, r, s)), (q, _on_edge(q, r, s)), (_on_edge(r, p, q), r), (_on_edge(s, p, q), s)]
    u, v, w = q - p, s - r, p - r
    a, b, c, d, e = (u * u).sum(-1), (u * v).sum(-1), (v * v).sum(-1), (u * w).sum(-1), (v * w).sum(-1)
    flat = a * c - b * b
    crossed = flat > 1e-12 * a * c
    t, z = ((b * e - c * d) / flat.clamp_min(1e-300)), ((a * e - b * d) / flat.clamp_min(1e-300))
    inside = crossed & (t > 0) & (t < 1) & (z > 0) & (z < 1)
    one, two = p + u * t.clamp(0, 1)[:, None], r + v * z.clamp(0, 1)[:, None]
    far = torch.where(inside, ((one - two) ** 2).sum(-1), math.inf)
    for m, n in ends:
        near = ((m - n) ** 2).sum(-1)
        one, two = torch.where((near < far)[:, None], m, one), torch.where((near < far)[:, None], n, two)
        far = torch.minimum(near, far)
    return one, two


def _on_edge(p: Tensor, r: Tensor, s: Tensor) -> Tensor:
    way = s - r
    return r + way * (((p - r) * way).sum(-1) / (way * way).sum(-1).clamp_min(1e-300)).clamp(0, 1)[:, None]


@dataclass
class Rows:
    """`matrix u >= least`, a row for every two points kept apart; `least` is never above 0."""

    matrix: Tensor  # (rows, 3 nodes), sparse
    least: Tensor
    name: Tensor  # (rows, 7) what each row is about, by which a later step knows it again


class Skin:
    """The surface of what can touch: triangles, their edges and their corners."""

    def __init__(self, triangles: Tensor, nodes: int):
        self.triangles, self.nodes = triangles, nodes
        self.edges = torch.cat([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [0, 2]]]).sort(1)[0].unique(dim=0)
        self.corners = triangles.unique()[:, None]

    @classmethod
    def of(cls, scene: UnifiedScene) -> "Skin":
        parts = [] if scene.triangles is None else [scene.triangles]
        if scene.tets is not None and scene.tets.numel():
            sides = torch.cat([scene.tets[:, k] for k in ([1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2])])
            _, which, often = sides.sort(1)[0].unique(dim=0, return_inverse=True, return_counts=True)
            parts.append(sides[often[which] == 1])
        if not parts:
            raise ValueError("nothing here has a surface")
        return cls(torch.cat(parts), scene.num_nodes)

    def _close(self, x: Tensor, one: Tensor, two: Tensor, reach: float) -> Tensor:
        """Pairs of `one` and `two` that share no node and whose boxes are within `reach`, as (pairs, nodes of both)."""
        low, high = x[one].amin(1), x[one].amax(1)
        low2, high2 = x[two].amin(1) - reach, x[two].amax(1) + reach
        found, size = [], max(1, CHUNK // max(1, len(two)))
        for k in range(0, len(one), size):
            i, j = ((low[k : k + size, None] <= high2) & (high[k : k + size, None] >= low2)).all(-1).nonzero().T
            i = i + k
            if one is two:
                i, j = i[i < j], j[i < j]
            apart = (one[i][:, :, None] != two[j][:, None]).all(-1).all(-1)
            found.append(torch.cat([one[i[apart]], two[j[apart]]], 1))
        return torch.cat(found)

    def rows(self, x: Tensor, reach: float, contacts: Optional[ContactSpec] = None, thick: float = THICK) -> Rows:
        """Every plane that something could cross if no point moves by as much as half of `reach`."""
        one, two, way, gap, room, name = [], [], [], [], [], []

        def keep(kind: int, about: Tensor, i: Tensor, j: Optional[Tensor], normal: Tensor, across: Tensor, d: Tensor) -> None:
            can = across - _kept(d, thick) < reach
            other = torch.full_like(i, -1) if j is None else j
            for into, part in zip((one, two, way, gap, room), (i, other, normal, across, d)):
                into.append(part[can])
            filled = torch.nn.functional.pad(about, (0, 4 - about.shape[1]), value=-1)
            name.append(torch.cat([torch.full_like(i, kind)[:, None], filled, i[:, None], other[:, None]], 1)[can])

        def solid(d: Tensor, what: str) -> None:
            if len(d) and float(d.min()) <= 0:
                raise ValueError(f"{what} at the start of the step")

        for kind, (first, second) in enumerate(((self.corners, self.triangles), (self.edges, self.edges))):
            pair, split = self._close(x, first, second, reach), first.shape[1]
            at = x[pair].unbind(1)
            p, q = (at[0], _on_triangle(*at)) if kind == 0 else _on_edges(*at)
            d = (p - q).norm(dim=1)
            solid(d, "the surface touches itself")
            on = d < reach
            pair, normal, d = pair[on], ((p - q) / d[:, None])[on], d[on]
            for a, b in itertools.product(range(split), range(split, 4)):
                i, j = pair[:, a], pair[:, b]
                keep(kind, pair, i, j, normal, ((x[i] - x[j]) * normal).sum(1), d)
        contacts = contacts or ContactSpec()
        for k, plane in enumerate(contacts.planes):
            i = self.corners[:, 0]
            normal = plane.normal.to(x) / plane.normal.to(x).norm()
            d = (x[i] - plane.point.to(x)) @ normal
            solid(d, "a plane is crossed")
            keep(10 + 2 * k, i[:, None], i, None, normal.expand(len(i), 3), d, d)
        for k, ball in enumerate(contacts.spheres):
            middle = ball.center.to(x)
            to = _on_triangle(middle.expand(len(self.triangles), 3), *x[self.triangles].unbind(1)) - middle
            far = to.norm(dim=1)
            solid(far - ball.radius, "a sphere is entered")
            for a in range(3):
                i, normal = self.triangles[:, a], to / far[:, None]
                keep(11 + 2 * k, self.triangles, i, None, normal, ((x[i] - middle) * normal).sum(1) - ball.radius, far - ball.radius)
        i, j, normal, across, d = (torch.cat(part) for part in (one, two, way, gap, room))
        n, axis = len(i), torch.arange(3, device=x.device)
        row = torch.arange(n, device=x.device)[:, None].expand(n, 3)
        both = j >= 0
        at = torch.stack([torch.cat([row, row[both]]).reshape(-1), torch.cat([3 * i[:, None] + axis, 3 * j[both][:, None] + axis]).reshape(-1)])
        matrix = torch.sparse_coo_tensor(at, torch.cat([normal, -normal[both]]).reshape(-1), (n, 3 * self.nodes)).coalesce()
        return Rows(matrix, _kept(d, thick) - across, torch.cat(name))

    def crossings(self, x: Tensor) -> int:
        """How many edges go through triangles."""
        pair = self._close(x, self.edges, self.triangles, 0.0)
        p, q, a, b, c = x[pair].unbind(1)

        def side(a: Tensor, b: Tensor, c: Tensor, d: Tensor) -> Tensor:
            return (torch.linalg.cross(b - a, c - a) * (d - a)).sum(-1)

        around = torch.stack([side(p, q, a, b), side(p, q, b, c), side(p, q, c, a)])
        through = (around > 0).all(0) | (around < 0).all(0)
        return int((through & (side(a, b, c, p) * side(a, b, c, q) < 0)).sum())


def step_and_force(scene: UnifiedScene, state: UnifiedState) -> tuple[Tensor, Tensor, Tensor]:
    """`(K, f, M/h^2)` for all three unknowns of every node, contact left out; `K` is sparse and never below `M/h^2`.

    Each element's part of `K` has its negative eigenvalues put to nothing, on its own, so the whole is right by construction
    and needs no look at the whole.
    """
    if bool((scene.fiber_kind != FIBER_DEFORMABLE).any()):
        raise ValueError("only cloth, shells and solids, whose unknowns are places, can be held apart so far")
    scene, state = _double(scene), _double(state)
    scene = dataclasses.replace(scene, contacts=ContactSpec())
    nodes, x = scene.num_nodes, state.x
    inertia = (scene.mass / scene.dt**2)[:, None].expand(nodes, 3).reshape(-1)
    held = torch.zeros(nodes, dtype=DOUBLE, device=x.device)
    if scene.pin_idx is not None and scene.pin_idx.numel():
        held.index_add_(0, scene.pin_idx, scene.pin_k)
    whole = torch.arange(3 * nodes, device=x.device)
    at, values = [torch.stack([whole, whole])], [inertia + held[:, None].expand(nodes, 3).reshape(-1)]
    for name in ("triangles", "bend_quads", "tets"):
        element = getattr(scene, name)
        if element is None or not element.numel():
            continue
        count, corners = element.shape
        own = torch.arange(count * corners, device=x.device).view(count, corners)
        torn_x = x[element.reshape(-1)]
        turn = torch.eye(3, dtype=DOUBLE, device=x.device).expand(len(torn_x), 3, 3)
        torn = UnifiedScene(
            num_nodes=len(torn_x), fiber_kind=torch.full((len(torn_x),), FIBER_DEFORMABLE, device=x.device),
            free_mask=torch.ones(len(torn_x), dtype=torch.bool, device=x.device), mass=torch.zeros_like(torn_x[:, 0]),
            inertia_body=torch.zeros_like(torn_x), x_tilde=torn_x, R_tilde=turn, dt=scene.dt, gravity=scene.gravity,
        )  # fmt: skip
        about = {"triangles": "tri_", "bend_quads": "bend_", "tets": "tet_"}[name]
        parts = {f.name: getattr(scene, f.name) for f in dataclasses.fields(scene) if f.name.startswith(about)}
        torn = dataclasses.replace(torn, **{**parts, name: own})
        size = 3 * corners
        with torch.enable_grad():
            place = torn_x.clone().requires_grad_(True)
            energy = torn.energy(UnifiedState(x=place, x_prev=torn_x, R=turn, R_prev=turn))
            (pull,) = torch.autograd.grad(energy, place, create_graph=True)
            pull = pull.reshape(count, size)
            block = torch.stack([torch.autograd.grad(pull[:, k].sum(), place, retain_graph=True)[0].reshape(count, size) for k in range(size)], 1)
        cost, ways = torch.linalg.eigh(0.5 * (block + block.transpose(1, 2)))
        block = (ways * cost.clamp_min(0)[:, None]) @ ways.transpose(1, 2)
        unknown = (3 * element[:, :, None] + torch.arange(3, device=x.device)).reshape(count, size)
        at.append(torch.stack([unknown[:, :, None].expand(count, size, size), unknown[:, None].expand(count, size, size)]).reshape(2, -1))
        values.append(block.reshape(-1))
    matrix = torch.sparse_coo_tensor(torch.cat(at, 1), torch.cat(values), (3 * nodes, 3 * nodes)).coalesce()
    return matrix, -scene.energy_and_grad(state)[1].reshape(-1), inertia


@dataclass
class Held:
    """One step's answer: nothing crosses on the way, whatever `bound` says."""

    move: Tensor
    push: Tensor  # of every row
    bound: float  # `move` is no further than this from the true answer, in energy; no truth needed
    free: float  # how large the step is in the same energy with nothing in the way
    rounds: int  # times the pushes were found
    looked: int  # rows they were found among


def _pushes(give: Tensor, need: Tensor, most: int = 60) -> Tensor:
    """`p >= 0` with `give p >= need`, and nothing pushed where there is more room than asked: Mehrotra's interior rounds."""
    size = give.diagonal().clamp_min(1e-300).sqrt()  # every push in its own measure
    give, need = give / size[:, None] / size, need / size
    give = give + 1e-11 * torch.eye(len(need), dtype=give.dtype, device=give.device)  # rows that say the same share the push
    scale = float(need.max())
    push = torch.full_like(need, scale)
    room = (give @ push - need).clamp_min(scale)
    for _ in range(most):
        short, level = give @ push - need - room, float(push @ room) / len(need)
        if level < 1e-16 * scale**2 and float(short.abs().max()) < 1e-12 * scale:
            break
        pressed = torch.linalg.lu_factor(give + torch.diag((room / push).clamp_min(1e-12)))

        def way(target: Tensor) -> tuple[Tensor, Tensor]:
            by = torch.linalg.lu_solve(*pressed, (target / push - room - short)[:, None])[:, 0]
            return by, give @ by + short

        by, by_room = way(torch.zeros_like(need))
        a = min(_pace(push, by), _pace(room, by_room))
        ahead = float((push + a * by) @ (room + a * by_room)) / len(need)
        by, by_room = way((ahead / level) ** 3 * level - by * by_room)
        a = min(1.0, 0.995 * min(_pace(push, by), _pace(room, by_room)))
        push, room = (push + a * by).clamp_min(1e-300), (room + a * by_room).clamp_min(1e-300)
    return push / size


def _pace(x: Tensor, by: Tensor) -> float:
    """How far `x > 0` can go along `by` before some of it is used up, at most 1."""
    down = by < 0
    return min(1.0, float((-x[down] / by[down]).min())) if bool(down.any()) else 1.0


def hold_apart(
    matrix: Tensor, force: Tensor, floor: Tensor, rows: Tensor, least: Tensor, answer: Answer,
    guess: Optional[Tensor] = None, within: float = 0.01, most: int = 40,
) -> Held:  # fmt: skip
    """`least 1/2 u'Ku - f'u while C u >= g`, until the bound is `within` of a free step.

    `K` stays as it is while the pushes `p` are looked for: `u = K^-1 f + K^-1 C' p`, so all that is left is to find `p` with
    `(C K^-1 C') p >= g - C K^-1 f`, as large as what touches. Rows come in as they are found broken, the worst at every place first. `floor` is a diagonal known
    to be nowhere above `matrix`: it is what makes the bound a proof. Rows with a `guess` are in from the start.
    """

    def energy(u: Tensor) -> float:
        return float(0.5 * (u @ (matrix @ u)) - force @ u)

    def off(u: Tensor, mover: Tensor, push: Tensor) -> float:
        """`E(u)` less the least the answer's can be: `b' K^-1 b` is no more than `2 b'v - v'Kv + r' floor^-1 r`, `r = b - Kv`."""
        load = force + over @ push
        left = load - matrix @ mover
        most_saved = 2 * (load @ mover) - mover @ (matrix @ mover) + (left * left / floor).sum()
        return math.sqrt(max(0.0, 2 * (energy(u) + 0.5 * float(most_saved) - float(least @ push))))

    over = rows.t().coalesce()
    alone = answer(force[:, None])[:, 0]
    free, push, across = math.sqrt(max(0.0, float(force @ alone))), torch.zeros_like(least), rows @ alone
    if not bool((across < least).any()):
        for _ in range(4):
            bound = off(alone, alone, push)
            if bound <= within * free:
                break
            sharper = alone + answer((force - matrix @ alone)[:, None])[:, 0]
            if bool((rows @ sharper < least).any()):
                break
            alone = sharper
        return Held(alone, push, bound, free, 0, 0)
    at = over.indices()

    def worst(across: Tensor) -> Tensor:
        """Of the rows broken, those no other row breaks more at every unknown they are about: a push there mends the rest."""
        lack = (least - across).clamp_min(0)
        most_broken = torch.zeros(len(force), dtype=lack.dtype, device=lack.device).scatter_reduce(0, at[0], lack[at[1]], "amax")
        leads = (lack[at[1]] >= most_broken[at[0]]) & (lack[at[1]] > 0)
        return torch.zeros_like(least, dtype=torch.bool).index_fill(0, at[1][leads], True)

    known = worst(across)
    if guess is not None:
        known = known | (guess > 1e-3 * guess.max())
    mine, by, sharpened = known.nonzero()[:, 0], None, 0
    best = None
    for rounds in range(1, most + 1):
        fresh = mine if by is None else mine[by.shape[1] :]
        if len(fresh):
            moved = answer(over.index_select(1, fresh).to_dense())
            by = moved if by is None else torch.cat([by, moved], 1)
        else:  # nothing more is broken, so what is off is how well the forces were answered
            alone = alone + answer((force - matrix @ alone)[:, None])[:, 0]
            by, sharpened = by + answer(over.index_select(1, mine).to_dense() - matrix @ by), sharpened + 1
        give = rows.index_select(0, mine) @ by
        push = torch.zeros_like(least).index_copy(0, mine, _pushes(0.5 * (give + give.T), (least - rows @ alone)[mine]))
        mover = alone + by @ push[mine]
        across = rows @ mover
        broken = across < least  # standing still is allowed, and so is everything between it and what is allowed
        safe = mover * float((least[broken] / across[broken]).min().clamp(0, 1)) * (1 - 1e-12) if bool(broken.any()) else mover
        bound = off(safe, mover, push)
        if best is None or bound < best.bound:
            best = Held(safe, push, bound, free, rounds, len(mine))
        new = (worst(across) & ~known).nonzero()[:, 0]
        if not len(new):
            new = (broken & ~known).nonzero()[:, 0]
        if bound <= within * free or (not len(new) and sharpened == 8):
            break
        known, mine = known.index_fill(0, new, True), torch.cat([mine, new])
    best.rounds, best.looked = rounds, len(mine)
    return best


class SmallSystem:
    """Answers `K u = f` by the small system `shrink` makes, sharpened by conjugate gradients on `K` itself.

    From one step to the next `K` changes little. So the small system is kept, and made anew only once it takes more than
    `stale` times the rounds it took when it was new.
    """

    def __init__(self, motions: Tensor, node: Tensor, layers: int = 4, within: float = 1e-4, stale: float = 1.6):
        self.motions, self.node, self.layers, self.within, self.stale = motions, node, layers, within, stale
        self.small, self.back, self.new, self.last, self.made = None, None, 0, 0, 0

    def __call__(self, matrix: Tensor) -> Answer:
        if self.small is None or self.last > self.stale * self.new:
            self.small, self.new, self.last = shrink(matrix, self.motions, self.node, self.layers), 0, 0
            self.back, self.made = torch.linalg.cholesky(self.small.small), self.made + 1
        return lambda force: self._answer(matrix, force)

    def _first(self, r: Tensor) -> Tensor:
        small = self.small
        near = small.within(small.near(small.without(r)))
        return small.spread @ torch.cholesky_solve(small.spread.t() @ r, self.back) + near

    def _answer(self, matrix: Tensor, force: Tensor) -> Tensor:
        u, left = torch.zeros_like(force), force
        step = near = self._first(left)
        size = first = (left * near).sum(0)
        rounds = 0
        while rounds < 200 and bool((size > self.within**2 * first).any()):
            push = matrix @ step
            far = size / (step * push).sum(0).clamp_min(1e-300)
            u, left = u + far * step, left - far * push
            near = self._first(left)
            size, last = (left * near).sum(0), size
            step = near + size / last.clamp_min(1e-300) * step
            rounds += 1
        self.new, self.last = max(self.new, rounds) if self.last == 0 else self.new, max(self.last, rounds)
        return u


def whole_system(matrix: Tensor) -> Answer:
    """Answers by the large system as it is: what `SmallSystem` is held against."""
    root = torch.linalg.cholesky(matrix.to_dense())
    return lambda force: torch.cholesky_solve(force, root)


def free_motions(x: Tensor) -> Tensor:
    """The three shifts and three turns of places, (3 nodes, 6)."""
    unit = torch.eye(3, dtype=x.dtype, device=x.device)
    turns = [torch.linalg.cross(unit[k].expand_as(x), x - x.mean(0)) for k in range(3)]
    return torch.stack([unit[k].expand_as(x) for k in range(3)] + turns, 2).reshape(-1, 6)


@dataclass
class Touched:
    """What `touch` leaves for the next step."""

    held: Held
    rows: Rows

    def guess(self, rows: Rows) -> Tensor:
        """This step's pushes for the rows of another, nothing for the ones it did not have."""
        which = torch.cat([self.rows.name, rows.name]).unique(dim=0, return_inverse=True)[1]
        known = torch.zeros(int(which.max()) + 1 if len(which) else 0, dtype=self.held.push.dtype, device=which.device)
        known[which[: len(self.rows.name)]] = self.held.push
        return known[which[len(self.rows.name) :]]


def touch(
    scene: UnifiedScene, state: UnifiedState, skin: Optional[Skin] = None, last: Optional[Touched] = None,
    solver: Optional[Solver] = None, thick: float = THICK, within: float = 0.01,
) -> tuple[UnifiedState, Touched]:  # fmt: skip
    """One step of `scene` from `state`, touching found anew. Nothing crosses anything on the way.

    What can touch is looked for as far as twice the largest move. Should a point go further than that, the step is taken
    again with a longer look, and at last cut short: so the promise holds however fast things go.
    """
    skin = skin or Skin.of(scene)
    matrix, force, floor = step_and_force(scene, state)
    x, free = state.x.to(DOUBLE), scene.free_mask[:, None].expand(-1, 3).reshape(-1).nonzero()[:, 0]
    matrix = matrix.index_select(0, free).index_select(1, free).coalesce()
    force, floor = force[free], floor[free]
    if solver is None:
        node = torch.arange(scene.num_nodes, device=x.device)[:, None].expand(-1, 3).reshape(-1)[free]
        solver = SmallSystem(free_motions(x)[free], node)

    answer = solver(matrix)

    def farthest(u: Tensor) -> float:
        return float(torch.zeros(x.numel(), dtype=DOUBLE, device=x.device).index_copy(0, free, u).view(-1, 3).norm(dim=1).max())

    reach = max(4 * thick, 2.2 * farthest(answer(force[:, None])[:, 0]))
    for turn in range(3):
        rows = skin.rows(x, reach, scene.contacts, thick)
        mine = rows.matrix.index_select(1, free).coalesce()
        held = hold_apart(matrix, force, floor, mine, rows.least, answer, None if last is None else last.guess(rows), within)
        far = farthest(held.move)
        if 2 * far < reach:
            break
        if turn == 2:
            held.move, held.bound = held.move * (0.49 * reach / far), math.inf
        else:
            reach = 2.2 * far
    new = x.reshape(-1).index_add(0, free, held.move).view(-1, 3)
    return dataclasses.replace(state, x=new, x_prev=x), Touched(held, rows)


def fall(
    scene: UnifiedScene, state: UnifiedState, steps: int, solver: Optional[Solver] = None, thick: float = THICK,
    within: float = 0.01, drag: float = 0.005, remember: bool = True,
):  # fmt: skip
    """`steps` steps on from rest, as `(state, Touched)` one at a time; `drag` is the part of its speed all loses in a step."""
    skin, last, h = Skin.of(scene), None, scene.dt
    if solver is None:  # kept from step to step
        free = scene.free_mask[:, None].expand(-1, 3).reshape(-1)
        node = torch.arange(scene.num_nodes, device=free.device)[:, None].expand(-1, 3).reshape(-1)
        solver = SmallSystem(free_motions(state.x.to(DOUBLE))[free], node[free])
    speed = torch.zeros_like(state.x, dtype=DOUBLE)
    for _ in range(steps):
        x = state.x.to(DOUBLE)
        ahead = x + (h * speed + h * h * scene.gravity.to(DOUBLE)) * scene.free_mask[:, None]
        state, last = touch(dataclasses.replace(scene, x_tilde=ahead), state, skin, last if remember else None, solver, thick, within)
        speed = (state.x - x) / h * (1 - drag)
        yield state, last
