"""Matrix-Free Semismooth Newton / Augmented Lagrangian Contact Solver for GEODE 0006.

Solves one penetration-free implicit variational contact step:

    min_u  1/2 u^T K u - f^T u     subject to     C u >= g,   g <= 0

with K >= diag(floor) > 0 sparse SPD.

Key design properties:
- Never assembles the dense Delassus matrix `C K^{-1} C^T` and never densifies `K`.
- Uses Matrix-Free Augmented Lagrangian + Semismooth Newton (AL-SSN) solving the sparse SPD
  active-set Newton system `(K + rho C_A^T C_A) du = r` via Preconditioned CG (3x3 block-Jacobi,
  optional `GEODE 0006` BNN-deflated `SpdOperator` via `preconditioner_factory`, and sparse-CSC
  fallback on CPU if stiff).
- Preserves the exact truth-free Prager-Synge complementary-energy dual certificate:
      1/2 |u_safe - u*|_K^2 <= E(u_safe) + 1/2 (2 b^T v - v^T K v + r^T floor^{-1} r) - g^T p
  with `b = f + C^T p`, `r = b - K v`, `p >= 0`, certifying `< 1%` energy error and zero crossings.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch
from torch import Tensor

from geode.fm.deflation import (
    BnnDeflatedOperator,
    DeflationBasis,
    LanczosRitzCertificate,
    augment_contact_patch_basis,
    lanczos_ritz_certificate,
)
from geode.fm.whitening import WhitenedOperator
from geode.physics import ContactSpec, UnifiedScene, UnifiedState
from geode.spec import FIBER_DEFORMABLE

DOUBLE = torch.float64
THICK = 0.004  # minimum separating thickness (metres)
GIVE = 1e-3  # compliant approach fraction when already within `THICK`
CHUNK = 4_000_000  # broadphase AABB chunk budget

Answer = Callable[[Tensor], Tensor]  # (unknowns, nrhs) -> K^{-1} rhs (or SPD preconditioner action)
Solver = Callable[[Tensor], Answer]  # sparse SPD K -> Answer


def _double(thing):
    """Recursively cast tensors/dataclasses to float64 without mutating inputs."""
    if torch.is_tensor(thing):
        return thing.to(DOUBLE) if thing.is_floating_point() else thing
    if isinstance(thing, (list, tuple)):
        return type(thing)(_double(x) for x in thing)
    if dataclasses.is_dataclass(thing):
        own = [f.name for f in dataclasses.fields(thing) if f.init and not f.name.startswith("_")]
        return dataclasses.replace(thing, **{name: _double(getattr(thing, name)) for name in own})
    return thing


def _kept(d: Tensor, thick: float) -> Tensor:
    """Minimum target separation for two features currently distance `d` apart (strictly <= d)."""
    return torch.minimum(torch.full_like(d, thick), d * (1 - GIVE * (d / thick).clamp_max(1)))


def _on_triangle(p: Tensor, a: Tensor, b: Tensor, c: Tensor) -> Tensor:
    """Closest points on triangles (a, b, c) to query points p."""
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


def _on_edge(p: Tensor, r: Tensor, s: Tensor) -> Tensor:
    way = s - r
    return r + way * (((p - r) * way).sum(-1) / (way * way).sum(-1).clamp_min(1e-300)).clamp(0, 1)[:, None]


def _on_edges(p: Tensor, q: Tensor, r: Tensor, s: Tensor) -> tuple[Tensor, Tensor]:
    """Closest pair of points between segments pq and rs."""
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


@dataclass
class Rows:
    """Separating-plane constraints `matrix @ u >= least`, with `least <= 0`."""

    matrix: Tensor  # (rows, 3*nodes) sparse COO
    least: Tensor  # (rows,) <= 0
    name: Tensor  # (rows, 7) stable feature identifier for warm-starting multipliers


class Skin:
    """Contact surface extracted from triangles and tetrahedron boundaries."""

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
        """Pairs of `one` and `two` sharing no node whose AABBs are within `reach`."""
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
        """Every separating plane reachable if no node moves by >= reach / 2."""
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
        """Count edge-triangle intersections."""
        pair = self._close(x, self.edges, self.triangles, 0.0)
        p, q, a, b, c = x[pair].unbind(1)

        def side(a: Tensor, b: Tensor, c: Tensor, d: Tensor) -> Tensor:
            return (torch.linalg.cross(b - a, c - a) * (d - a)).sum(-1)

        around = torch.stack([side(p, q, a, b), side(p, q, b, c), side(p, q, c, a)])
        through = (around > 0).all(0) | (around < 0).all(0)
        return int((through & (side(a, b, c, p) * side(a, b, c, q) < 0)).sum())


def step_and_force(scene: UnifiedScene, state: UnifiedState) -> tuple[Tensor, Tensor, Tensor]:
    """Assemble sparse element-wise PSD-projected `(K, f, M/h^2)` with `K >= diag(M/h^2)`."""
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
            num_nodes=len(torn_x),
            fiber_kind=torch.full((len(torn_x),), FIBER_DEFORMABLE, device=x.device),
            free_mask=torch.ones(len(torn_x), dtype=torch.bool, device=x.device),
            mass=torch.zeros_like(torn_x[:, 0]),
            inertia_body=torch.zeros_like(torn_x),
            x_tilde=torn_x,
            R_tilde=turn,
            dt=scene.dt,
            gravity=scene.gravity,
        )
        about = {"triangles": "tri_", "bend_quads": "bend_", "tets": "tet_"}[name]
        parts = {f.name: getattr(scene, f.name) for f in dataclasses.fields(scene) if f.name.startswith(about)}
        torn = dataclasses.replace(torn, **{**parts, name: own})
        size = 3 * corners
        with torch.enable_grad():
            place = torn_x.clone().requires_grad_(True)
            energy = torn.energy(UnifiedState(x=place, x_prev=torn_x, R=turn, R_prev=turn))
            (pull,) = torch.autograd.grad(energy, place, create_graph=True)
            pull = pull.reshape(count, size)
            block = torch.stack(
                [torch.autograd.grad(pull[:, k].sum(), place, retain_graph=True)[0].reshape(count, size) for k in range(size)],
                1,
            )
        cost, ways = torch.linalg.eigh(0.5 * (block + block.transpose(1, 2)))
        block = (ways * cost.clamp_min(0)[:, None]) @ ways.transpose(1, 2)
        unknown = (3 * element[:, :, None] + torch.arange(3, device=x.device)).reshape(count, size)
        at.append(
            torch.stack([unknown[:, :, None].expand(count, size, size), unknown[:, None].expand(count, size, size)]).reshape(2, -1)
        )
        values.append(block.reshape(-1))
    matrix = torch.sparse_coo_tensor(torch.cat(at, 1), torch.cat(values), (3 * nodes, 3 * nodes)).coalesce()
    return matrix, -scene.energy_and_grad(state)[1].reshape(-1), inertia


@dataclass
class Held:
    """One certified contact step: `rows @ move >= least` holds strictly, and `bound` certifies energy error."""

    move: Tensor
    push: Tensor  # (rows,) dual multipliers p >= 0
    bound: float  # certified upper bound on |move - u*|_K (no ground truth needed)
    free: float  # |u_free|_K reference scale
    rounds: int  # outer AL-SSN rounds taken
    looked: int  # active contact rows touched
    pcg_iters: int = 0  # total inner active-set PCG iterations taken
    ritz_cert: Optional[LanczosRitzCertificate] = None  # latest zero-matvec Lanczos-Sturm Ritz certificate


def _coo_to_scipy_csr(mat: Tensor):
    """O(nnz) zero-sort conversion of a coalesced CPU sparse COO tensor to `scipy.sparse.csr_matrix`."""
    import numpy as np
    import scipy.sparse as sp

    mat = mat.coalesce()
    idx = mat.indices().cpu().numpy()
    val = mat.values().cpu().numpy()
    m, n = int(mat.shape[0]), int(mat.shape[1])
    rows, cols = idx[0], idx[1]
    indptr = np.empty(m + 1, dtype=np.int64)
    indptr[0] = 0
    if len(rows) > 0:
        counts = np.bincount(rows, minlength=m)
        np.cumsum(counts, out=indptr[1:])
    else:
        indptr[1:] = 0
    return sp.csr_matrix((val, cols.astype(np.int32, copy=False), indptr), shape=(m, n))


def _extract_diag(mat: Tensor) -> Tensor:
    mat = mat.coalesce()
    idx = mat.indices()
    on = idx[0] == idx[1]
    diag = torch.zeros(mat.shape[0], dtype=mat.dtype, device=mat.device)
    diag.index_add_(0, idx[0][on], mat.values()[on])
    return diag


def _extract_block3_inv(mat: Tensor) -> Optional[Tensor]:
    """Invert 3x3 nodal diagonal blocks of sparse SPD `mat` when `N % 3 == 0`."""
    n = mat.shape[0]
    if n == 0 or n % 3 != 0:
        return None
    nb = n // 3
    mat = mat.coalesce()
    idx = mat.indices()
    r, c = idx[0], idx[1]
    same = (r // 3) == (c // 3)
    if not bool(same.any()):
        return None
    b = r[same] // 3
    lr = r[same] % 3
    lc = c[same] % 3
    blocks = torch.zeros(nb, 3, 3, dtype=mat.dtype, device=mat.device)
    blocks.index_put_((b, lr, lc), mat.values()[same], accumulate=True)
    blocks = 0.5 * (blocks + blocks.transpose(-1, -2))
    eye = torch.eye(3, dtype=mat.dtype, device=mat.device)
    diag_min = blocks.diagonal(dim1=-2, dim2=-1).amin(dim=-1)
    safe_blocks = blocks + (1e-12 * diag_min.clamp_min(1.0))[:, None, None] * eye
    return torch.linalg.inv(safe_blocks)


def _apply_block3(inv_blocks: Tensor, v: Tensor) -> Tensor:
    if v.ndim == 1:
        return torch.bmm(inv_blocks, v.view(-1, 3, 1)).reshape(-1)
    nb, k = int(inv_blocks.shape[0]), int(v.shape[1])
    return torch.bmm(inv_blocks, v.reshape(nb, 3, k)).reshape(nb * 3, k)


def _pcg_solve_certified(
    matvec: Callable[[Tensor], Tensor],
    rhs: Tensor,
    precond: Callable[[Tensor], Tensor],
    x0: Optional[Tensor] = None,
    tol: float = 1e-8,
    max_iters: int = 250,
    collect_ritz_vec: bool = False,
    ritz_cond_threshold: float = 30.0,
) -> tuple[Tensor, int, LanczosRitzCertificate, Optional[Tensor]]:
    """Matrix-free PCG with zero-extra-matvec Lanczos-Sturm Ritz certificate & optional bottom Ritz vector."""
    x = torch.zeros_like(rhs) if x0 is None else x0.clone()
    r = rhs - matvec(x) if x0 is not None else rhs.clone()
    rhs_norm = float(rhs.norm())
    if rhs_norm <= 1e-30:
        return x, 0, lanczos_ritz_certificate([], []), None
    z = precond(r)
    p = z.clone()
    rz = float(r @ z)
    if rz <= 0.0:
        return x, 0, lanczos_ritz_certificate([], []), None
    target = (tol * rhs_norm) ** 2
    alphas: list[float] = []
    betas: list[float] = []
    z_units: list[Tensor] = []
    max_store = 128
    last_beta: Optional[float] = None
    iters = 0
    for iters in range(1, max_iters + 1):
        if collect_ritz_vec and len(z_units) < max_store:
            z_units.append(z / math.sqrt(max(rz, 1e-300)))
        Ap = matvec(p)
        pAp = float(p @ Ap)
        if pAp <= 1e-300:
            break
        alpha = rz / pAp
        alphas.append(alpha)
        x = x + alpha * p
        r = r - alpha * Ap
        if float(r @ r) <= target:
            z_end = precond(r)
            last_beta = max(0.0, float(r @ z_end)) / max(rz, 1e-300)
            break
        z = precond(r)
        rz_new = float(r @ z)
        if rz_new <= 0.0:
            betas.append(0.0)
            break
        beta = rz_new / rz
        betas.append(beta)
        p = z + beta * p
        rz = rz_new

    cert = lanczos_ritz_certificate(
        alphas,
        betas,
        last_beta=last_beta,
        compute_ritz_weights=collect_ritz_vec,
    )
    u_ritz: Optional[Tensor] = None
    if (
        collect_ritz_vec
        and cert.ritz_weights is not None
        and cert.cond_est > ritz_cond_threshold
        and len(z_units) == len(cert.ritz_weights)
        and len(z_units) > 0
    ):
        w = cert.ritz_weights.to(device=rhs.device, dtype=rhs.dtype)
        u_ritz = torch.stack(z_units, dim=1) @ w
    return x, iters, cert, u_ritz


def _pcg_solve(
    matvec: Callable[[Tensor], Tensor],
    rhs: Tensor,
    precond: Callable[[Tensor], Tensor],
    x0: Optional[Tensor] = None,
    tol: float = 1e-8,
    max_iters: int = 250,
) -> tuple[Tensor, int]:
    """Matrix-free Preconditioned Conjugate Gradient for SPD systems."""
    x, iters, _, _ = _pcg_solve_certified(matvec, rhs, precond, x0=x0, tol=tol, max_iters=max_iters)
    return x, iters


def _solve_triangular_spd(L: Tensor, rhs: Tensor) -> Tensor:
    """T4-safe SPD solve using `solve_triangular` (never calls MAGMA `cholesky_solve`)."""
    y = torch.linalg.solve_triangular(L, rhs, upper=False)
    return torch.linalg.solve_triangular(L.transpose(-1, -2), y, upper=True)


def whole_system(matrix: Tensor) -> Answer:
    """Dense Cholesky reference solver (baseline for contact speedup benchmarks)."""
    L = torch.linalg.cholesky(matrix.to_dense())
    return lambda force: _solve_triangular_spd(L, force)


class _ContactDeflationManager:
    """Manages `BnnDeflatedOperator`, automatic `V_{dA}` contact-patch refresh, and dynamic Ritz injection."""

    def __init__(
        self,
        K_base: Tensor,
        v_theta: Tensor,
        *,
        enable_patch_augmentation: bool = True,
        max_patch_modes: int = 8,
        patch_smoother_sweeps: int = 6,
        ritz_cond_threshold: float = 30.0,
        max_ritz_injections: int = 4,
        local_precond_factory: Optional[Callable[[Tensor], Callable[[Tensor], Tensor]]] = None,
        coords: Optional[Tensor] = None,
    ):
        self.K_base = K_base.coalesce() if K_base.is_sparse else K_base
        self.v_theta = v_theta.to(device=self.K_base.device, dtype=DOUBLE)
        if self.v_theta.ndim == 1:
            self.v_theta = self.v_theta.unsqueeze(1)
        self.enable_patch_augmentation = bool(enable_patch_augmentation)
        self.max_patch_modes = int(max_patch_modes)
        self.patch_smoother_sweeps = int(patch_smoother_sweeps)
        self.ritz_cond_threshold = float(ritz_cond_threshold)
        self.max_ritz_injections = int(max_ritz_injections)
        self.local_precond_factory = local_precond_factory
        self.coords = coords

        self._active_key: Optional[tuple] = None
        self._w_ha: Optional[WhitenedOperator] = None
        self._bnn: Optional[BnnDeflatedOperator] = None
        self._injections_cur: int = 0
        self.total_ritz_injections: int = 0
        self.patch_refreshes: int = 0

    def get_preconditioner(
        self,
        HA_t: Tensor,
        CA_t: Optional[Tensor],
        rho: float,
        active_key: tuple,
    ) -> Callable[[Tensor], Tensor]:
        if self._active_key != active_key or self._w_ha is None or self._bnn is None:
            w_ha = WhitenedOperator.from_matrix(HA_t.coalesce() if HA_t.is_sparse else HA_t)
            n = w_ha.n
            local_pre_raw: Optional[Callable[[Tensor], Tensor]] = None
            base_pre_tilde: Optional[Callable[[Tensor], Tensor]] = None

            if self.local_precond_factory is not None:
                local_pre_raw = self.local_precond_factory(HA_t)
                base_pre_tilde = lambda z_t, _w=w_ha, _lp=local_pre_raw: _w.whiten_sol(  # noqa: E731
                    _lp(_w.whiten_sol(z_t)).to(device=_w.device, dtype=DOUBLE)
                )
            elif n % 3 == 0:
                inv_b3 = _extract_block3_inv(HA_t)
                if inv_b3 is not None:
                    local_pre_raw = lambda v, _ib=inv_b3: _apply_block3(_ib, v)  # noqa: E731
                    base_pre_tilde = lambda z_t, _w=w_ha, _ib=inv_b3: _w.whiten_sol(  # noqa: E731
                        _apply_block3(_ib, _w.whiten_sol(z_t))
                    )

            if self.enable_patch_augmentation and CA_t is not None and int(CA_t.shape[0]) > 0 and rho > 0.0:
                V_raw = augment_contact_patch_basis(
                    self.K_base,
                    w_ha,
                    CA_t,
                    rho,
                    self.v_theta,
                    local_precond=local_pre_raw,
                    coords=self.coords,
                    max_patch_modes=self.max_patch_modes,
                    smoother_sweeps=self.patch_smoother_sweeps,
                )
                self.patch_refreshes += 1
            else:
                V_raw = self.v_theta

            V_tilde = w_ha.whiten_sol(V_raw)
            basis = DeflationBasis.build(w_ha, V_theta=V_tilde, smooth_steps=0)
            self._active_key = active_key
            self._w_ha = w_ha
            self._bnn = BnnDeflatedOperator(basis, base_precond=base_pre_tilde)
            self._injections_cur = 0

        def apply_raw(r_raw: Tensor) -> Tensor:
            assert self._w_ha is not None and self._bnn is not None
            r64 = r_raw.to(device=self._w_ha.device, dtype=DOUBLE)
            return self._w_ha.unwhiten_sol(self._bnn.apply_whitened(self._w_ha.whiten_rhs(r64))).to(r_raw.dtype)

        return apply_raw

    def maybe_inject_ritz(self, cert: LanczosRitzCertificate, u_ritz_raw: Optional[Tensor]) -> bool:
        if (
            self._w_ha is None
            or self._bnn is None
            or u_ritz_raw is None
            or cert.cond_est <= self.ritz_cond_threshold
            or self._injections_cur >= self.max_ritz_injections
        ):
            return False
        u_tilde = self._w_ha.whiten_sol(u_ritz_raw.to(device=self._w_ha.device, dtype=DOUBLE))
        new_basis = self._bnn.basis.append_ritz_vector(self._w_ha, u_tilde)
        if new_basis.rank > self._bnn.basis.rank:
            self._bnn.basis = new_basis
            self._injections_cur += 1
            self.total_ritz_injections += 1
            return True
        return False


class MatrixFreeALSSN:
    """Matrix-Free Augmented Lagrangian / Semismooth Newton contact solver.

    Supports:
    - Optional `preconditioner_factory(K) -> Callable[[Tensor], Tensor]`
    - Track 3B BNN deflation (`deflation_basis` / `deflation_basis_factory`) with automatic
      contact-boundary augmentation `V_{dA}` (`enable_contact_patch_augmentation=True`),
      optional local smoother `local_precond_factory`, and zero-extra-matvec
      `LanczosRitzCertificate` with dynamic rank-1 Ritz vector injection.
    """

    def __init__(
        self,
        preconditioner_factory: Optional[Callable[[Tensor], Callable[[Tensor], Tensor]]] = None,
        pcg_tol: float = 1e-7,
        pcg_max_iters: int = 200,
        *,
        deflation_basis: Optional[Tensor] = None,
        deflation_basis_factory: Optional[Callable[[Tensor], Tensor]] = None,
        local_precond_factory: Optional[Callable[[Tensor], Callable[[Tensor], Tensor]]] = None,
        enable_contact_patch_augmentation: bool = True,
        max_patch_modes: int = 8,
        patch_smoother_sweeps: int = 6,
        ritz_cond_threshold: float = 30.0,
        max_ritz_injections: int = 4,
        coords: Optional[Tensor] = None,
    ):
        self.preconditioner_factory = preconditioner_factory
        self.pcg_tol = pcg_tol
        self.pcg_max_iters = pcg_max_iters
        self.deflation_basis = deflation_basis
        self.deflation_basis_factory = deflation_basis_factory
        self.local_precond_factory = local_precond_factory
        self.enable_contact_patch_augmentation = enable_contact_patch_augmentation
        self.max_patch_modes = max_patch_modes
        self.patch_smoother_sweeps = patch_smoother_sweeps
        self.ritz_cond_threshold = ritz_cond_threshold
        self.max_ritz_injections = max_ritz_injections
        self.coords = coords
        self.last_ritz_cert: Optional[LanczosRitzCertificate] = None
        self.last_pcg_iters: int = 0

    def _resolve_basis(self, matrix: Tensor) -> Optional[Tensor]:
        if self.deflation_basis is not None:
            return self.deflation_basis
        if self.deflation_basis_factory is not None:
            return self.deflation_basis_factory(matrix)
        return None

    def __call__(self, matrix: Tensor) -> Answer:
        """Return an SPD linear solver `Answer` for unconstrained `K u = f` using matrix-free PCG."""
        K = matrix.coalesce()
        inv_b3 = _extract_block3_inv(K)
        inv_d = 1.0 / _extract_diag(K).clamp_min(1e-30)
        v_theta = self._resolve_basis(K)
        if v_theta is not None and v_theta.numel() > 0:
            mgr = _ContactDeflationManager(
                K,
                v_theta,
                enable_patch_augmentation=False,
                local_precond_factory=self.local_precond_factory,
                coords=self.coords,
            )
            ext_pre: Optional[Callable[[Tensor], Tensor]] = mgr.get_preconditioner(K, None, 0.0, ("unconstrained",))
        elif self.preconditioner_factory is not None:
            ext_pre = self.preconditioner_factory(K)
        else:
            ext_pre = None

        def precond(v: Tensor) -> Tensor:
            if ext_pre is not None:
                return ext_pre(v)
            if inv_b3 is not None:
                return _apply_block3(inv_b3, v)
            return inv_d * v

        def _answer(rhs: Tensor) -> Tensor:
            if rhs.ndim == 1:
                x, it, cert, _ = _pcg_solve_certified(
                    lambda v: K @ v, rhs, precond, tol=self.pcg_tol, max_iters=self.pcg_max_iters
                )
                self.last_pcg_iters = it
                self.last_ritz_cert = cert
                return x
            cols = []
            total_it = 0
            last_cert: Optional[LanczosRitzCertificate] = None
            for j in range(rhs.shape[1]):
                x, it, cert, _ = _pcg_solve_certified(
                    lambda v: K @ v, rhs[:, j], precond, tol=self.pcg_tol, max_iters=self.pcg_max_iters
                )
                total_it += it
                last_cert = cert
                cols.append(x)
            self.last_pcg_iters = total_it
            self.last_ritz_cert = last_cert
            return torch.stack(cols, dim=1)

        return _answer

    def solve_contact(
        self,
        matrix: Tensor,
        force: Tensor,
        floor: Tensor,
        rows: Tensor,
        least: Tensor,
        *,
        answer: Optional[Answer] = None,
        guess: Optional[Tensor] = None,
        within: float = 0.01,
        most: int = 40,
        use_torch_path: bool = False,
    ) -> Held:
        """Solve one certified contact step with BNN deflation, `V_{dA}` augmentation & Ritz certification."""
        v_theta = self._resolve_basis(matrix)
        held = hold_apart(
            matrix,
            force,
            floor,
            rows,
            least,
            answer=answer,
            guess=guess,
            within=within,
            most=most,
            preconditioner_factory=self.preconditioner_factory,
            use_torch_path=use_torch_path,
            deflation_basis=v_theta,
            enable_contact_patch_augmentation=self.enable_contact_patch_augmentation,
            local_precond_factory=self.local_precond_factory,
            max_patch_modes=self.max_patch_modes,
            patch_smoother_sweeps=self.patch_smoother_sweeps,
            ritz_cond_threshold=self.ritz_cond_threshold,
            max_ritz_injections=self.max_ritz_injections,
            coords=self.coords,
        )
        self.last_pcg_iters = held.pcg_iters
        self.last_ritz_cert = held.ritz_cert
        return held


def _pcg_solve_np_certified(
    matvec,
    rhs,
    precond,
    x0=None,
    tol: float = 1e-7,
    max_iters: int = 300,
    collect_ritz_vec: bool = False,
    ritz_cond_threshold: float = 30.0,
):
    """Pure-NumPy matrix-free PCG with zero-extra-matvec Lanczos-Sturm Ritz certificate."""
    import numpy as np

    x = np.zeros_like(rhs) if x0 is None else x0.copy()
    r = rhs - matvec(x) if x0 is not None else rhs.copy()
    rhs_norm = float(np.linalg.norm(rhs))
    if rhs_norm <= 1e-30:
        return x, 0, lanczos_ritz_certificate([], []), None
    z = precond(r)
    p = z.copy()
    rz = float(np.dot(r, z))
    if rz <= 0.0:
        return x, 0, lanczos_ritz_certificate([], []), None
    target = (tol * rhs_norm) ** 2
    alphas: list[float] = []
    betas: list[float] = []
    z_units: list[np.ndarray] = []
    max_store = 128
    last_beta: Optional[float] = None
    iters = 0
    for iters in range(1, max_iters + 1):
        if collect_ritz_vec and len(z_units) < max_store:
            z_units.append(z / math.sqrt(max(rz, 1e-300)))
        Ap = matvec(p)
        pAp = float(np.dot(p, Ap))
        if pAp <= 1e-300:
            break
        alpha = rz / pAp
        alphas.append(alpha)
        x += alpha * p
        r -= alpha * Ap
        if float(np.dot(r, r)) <= target:
            z_end = precond(r)
            last_beta = max(0.0, float(np.dot(r, z_end))) / max(rz, 1e-300)
            break
        z = precond(r)
        rz_new = float(np.dot(r, z))
        if rz_new <= 0.0:
            betas.append(0.0)
            break
        beta = rz_new / rz
        betas.append(beta)
        p = z + beta * p
        rz = rz_new

    cert = lanczos_ritz_certificate(
        alphas,
        betas,
        last_beta=last_beta,
        compute_ritz_weights=collect_ritz_vec,
    )
    u_ritz = None
    if (
        collect_ritz_vec
        and cert.ritz_weights is not None
        and cert.cond_est > ritz_cond_threshold
        and len(z_units) == len(cert.ritz_weights)
        and len(z_units) > 0
    ):
        w = cert.ritz_weights.detach().cpu().numpy()
        u_ritz = np.stack(z_units, axis=1) @ w
    return x, iters, cert, u_ritz


def _pcg_solve_np(matvec, rhs, precond, x0=None, tol: float = 1e-7, max_iters: int = 300):
    """Pure-NumPy matrix-free Preconditioned CG (zero PyTorch dispatch overhead on CPU)."""
    x, iters, _, _ = _pcg_solve_np_certified(matvec, rhs, precond, x0=x0, tol=tol, max_iters=max_iters)
    return x, iters


def _block3_inv_np(K_sp):
    """Fast O(nnz) NumPy inversion of 3x3 nodal diagonal blocks of sparse CSR `K_sp`."""
    import numpy as np

    n = K_sp.shape[0]
    if n == 0 or n % 3 != 0:
        return None
    nb = n // 3
    coo = K_sp.tocoo()
    r, c, v = coo.row, coo.col, coo.data
    same = (r // 3) == (c // 3)
    blocks = np.zeros((nb, 3, 3), dtype=np.float64)
    np.add.at(blocks, (r[same] // 3, r[same] % 3, c[same] % 3), v[same])
    blocks = 0.5 * (blocks + np.swapaxes(blocks, -1, -2))
    dmin = np.maximum(np.diagonal(blocks, axis1=-2, axis2=-1).min(axis=-1), 1.0)
    blocks[:, 0, 0] += 1e-12 * dmin
    blocks[:, 1, 1] += 1e-12 * dmin
    blocks[:, 2, 2] += 1e-12 * dmin
    return np.linalg.inv(blocks)


def _apply_block3_np(inv_b3, v):
    return np.einsum("nij,nj->ni", inv_b3, v.reshape(-1, 3)).reshape(-1)


def _scipy_csr_to_coo_tensor(mat, dtype: torch.dtype, device: torch.device) -> Tensor:
    """Convert a SciPy sparse CSR matrix to a coalesced PyTorch sparse COO tensor."""
    coo = mat.tocoo()
    indices = torch.stack(
        [
            torch.from_numpy(coo.row.astype(np.int64, copy=False)),
            torch.from_numpy(coo.col.astype(np.int64, copy=False)),
        ],
        dim=0,
    ).to(device=device)
    values = torch.from_numpy(coo.data.astype(np.float64, copy=False)).to(device=device, dtype=dtype)
    return torch.sparse_coo_tensor(indices, values, mat.shape, dtype=dtype, device=device).coalesce()


def hold_apart(
    matrix: Tensor,
    force: Tensor,
    floor: Tensor,
    rows: Tensor,
    least: Tensor,
    answer: Optional[Answer] = None,
    guess: Optional[Tensor] = None,
    within: float = 0.01,
    most: int = 40,
    preconditioner_factory: Optional[Callable[[Tensor], Callable[[Tensor], Tensor]]] = None,
    use_torch_path: bool = False,
    *,
    deflation_basis: Optional[Tensor] = None,
    enable_contact_patch_augmentation: bool = False,
    local_precond_factory: Optional[Callable[[Tensor], Callable[[Tensor], Tensor]]] = None,
    max_patch_modes: int = 8,
    patch_smoother_sweeps: int = 6,
    ritz_cond_threshold: float = 30.0,
    max_ritz_injections: int = 4,
    coords: Optional[Tensor] = None,
) -> Held:
    """Solve `min 1/2 u^T K u - f^T u` s.t. `C u >= g` (`g <= 0`) via Working-Set Matrix-Free AL-SSN.

    Never forms the dense Delassus matrix `C K^{-1} C^T` and never densifies `K`.
    Uses true matrix-free Preconditioned CG (3x3 block-Jacobi, optional `preconditioner_factory`,
    or Track 3B `BnnDeflatedOperator` + automatic `V_{dA}` contact-boundary augmentation with
    zero-extra-matvec `LanczosRitzCertificate` & dynamic rank-1 Ritz injection) on `(K + rho C_A^T C_A)`
    over a compact working set `W`, while outer passes verify ALL candidate rows and certify every
    step with the exact truth-free Prager-Synge dual energy bound `<= within * free`.
    `Held.push` always matches the exact dual multipliers certifying `Held.bound`.
    """
    K = matrix if matrix.is_coalesced() else matrix.coalesce()
    C = rows if rows.is_coalesced() else rows.coalesce()
    n, m = len(force), len(least)
    device, dtype = force.device, force.dtype

    defl_mgr: Optional[_ContactDeflationManager] = None
    if deflation_basis is not None and deflation_basis.numel() > 0:
        defl_mgr = _ContactDeflationManager(
            K,
            deflation_basis,
            enable_patch_augmentation=enable_contact_patch_augmentation,
            max_patch_modes=max_patch_modes,
            patch_smoother_sweeps=patch_smoother_sweeps,
            ritz_cond_threshold=ritz_cond_threshold,
            max_ritz_injections=max_ritz_injections,
            local_precond_factory=local_precond_factory,
            coords=coords,
        )

    # Fast pure-NumPy CSR path on CPU (zero SuperLU refactors, zero torch/numpy loop overhead)
    if device.type == "cpu" and not use_torch_path:
        K_sp = _coo_to_scipy_csr(K)
        C_sp = _coo_to_scipy_csr(C) if m > 0 else None
        f_np = force.detach().numpy().astype(np.float64, copy=False)
        fl_np = floor.detach().numpy().astype(np.float64, copy=False)
        g_np = least.detach().numpy().astype(np.float64, copy=False)
        k_diag_np = np.maximum(K_sp.diagonal(), 1e-30)
        k_med = float(np.median(k_diag_np))
        inv_b3_np = _block3_inv_np(K_sp)
        inv_d_np = 1.0 / k_diag_np
        ext_pre_K = (
            defl_mgr.get_preconditioner(K, None, 0.0, ("K0",))
            if defl_mgr is not None
            else (preconditioner_factory(K) if preconditioner_factory is not None else None)
        )

        total_pcg_iters = 0
        last_cert: Optional[LanczosRitzCertificate] = None

        def pre_K(v):
            if ext_pre_K is not None:
                return ext_pre_K(torch.from_numpy(v).to(dtype)).detach().cpu().numpy().astype(np.float64, copy=False)
            return _apply_block3_np(inv_b3_np, v) if inv_b3_np is not None else (inv_d_np * v)

        def solve_K_np(rhs, x0=None, tol_k: float = 1e-8):
            nonlocal total_pcg_iters, last_cert
            x, it, cert, _ = _pcg_solve_np_certified(lambda v: K_sp @ v, rhs, pre_K, x0=x0, tol=tol_k, max_iters=600)
            total_pcg_iters += it
            if cert.iters > 0:
                last_cert = cert
            return x

        def dual_bound_np(u_safe, mover, ct_p, g_dot_p: float, ku_safe=None, kmover=None) -> float:
            load = f_np + ct_p
            km = (K_sp @ mover) if kmover is None else kmover
            ks = (K_sp @ u_safe) if ku_safe is None else ku_safe
            left = load - km
            e_safe = 0.5 * float(np.dot(u_safe, ks)) - float(np.dot(f_np, u_safe))
            most_saved = 2.0 * float(np.dot(load, mover)) - float(np.dot(mover, km)) + float(np.sum((left * left) / fl_np))
            return math.sqrt(max(0.0, 2.0 * (e_safe + 0.5 * most_saved - g_dot_p)))

        def make_safe_np(u_v, cu_all):
            broken = cu_all < g_np
            if not np.any(broken):
                return u_v, 1.0
            scale = float(np.clip((g_np[broken] / cu_all[broken]).min(), 0.0, 1.0)) * (1.0 - 1e-12)
            return u_v * scale, scale

        # Step 1: Unconstrained step u_free = K^{-1} f
        if answer is not None:
            alone_np = answer(force[:, None])[:, 0].detach().numpy().astype(np.float64, copy=True)
            res0 = f_np - (K_sp @ alone_np)
            if float(np.sum((res0 * res0) / fl_np)) > (0.25 * within) ** 2 * max(1e-30, abs(float(np.dot(f_np, alone_np)))):
                alone_np = alone_np + solve_K_np(res0, tol_k=min(1e-8, 0.05 * within))
        else:
            alone_np = solve_K_np(f_np, tol_k=min(1e-8, 0.05 * within))

        free = math.sqrt(max(0.0, float(np.dot(f_np, alone_np))))
        zeros_n = np.zeros(n, dtype=np.float64)
        zeros_m = torch.zeros_like(least)
        across_np = (C_sp @ alone_np) if C_sp is not None else np.zeros(0, dtype=np.float64)

        if m == 0 or not np.any(across_np < g_np):
            bound = dual_bound_np(alone_np, alone_np, zeros_n, 0.0)
            if bound > within * free:
                alone_np = alone_np + solve_K_np(f_np - (K_sp @ alone_np), tol_k=1e-11)
                if m == 0 or not np.any((C_sp @ alone_np) < g_np):
                    bound = dual_bound_np(alone_np, alone_np, zeros_n, 0.0)
            return Held(torch.from_numpy(alone_np).to(dtype), zeros_m, bound, free, 0, 0, total_pcg_iters, last_cert)

        def pick_violated_np(cu_all, already):
            lack = np.maximum(g_np - cu_all, 0.0)
            cand_idx = np.flatnonzero((lack > 1e-13) & (~already))
            if len(cand_idx) <= 512:
                return cand_idx
            c_sub = C_sp[cand_idx].tocoo()
            l_sub = lack[cand_idx][c_sub.row]
            best_dof = np.zeros(n, dtype=np.float64)
            np.maximum.at(best_dof, c_sub.col, l_sub)
            leads = l_sub >= best_dof[c_sub.col] * (1.0 - 1e-12)
            return cand_idx[np.unique(c_sub.row[leads])]

        in_w = np.zeros(m, dtype=bool)
        w_idx = pick_violated_np(across_np, in_w)
        lam_full = np.zeros(m, dtype=np.float64)
        if guess is not None:
            g_arr = np.maximum(guess.detach().numpy().astype(np.float64, copy=False), 0.0)
            g_max = float(g_arr.max()) if m > 0 else 0.0
            if g_max > 0.0:
                warm_idx = np.flatnonzero(g_arr > 1e-3 * g_max)
                w_idx = np.unique(np.concatenate([w_idx, warm_idx]))
            # Only populate warm-start multipliers inside w_idx so certified `push` is strictly zero outside w_idx
            lam_full[w_idx] = g_arr[w_idx]
        in_w[w_idx] = True

        u_np = alone_np.copy()
        Ku_np = K_sp @ u_np
        rho = max(1e-3, k_med)
        rho_max = 1e9 * max(1.0, k_med)
        target_bound = within * free
        f_norm = max(1.0, float(np.linalg.norm(f_np)))
        tol_rel = max(1e-10, min(1e-5, 0.05 * within))

        safe0, sc0 = make_safe_np(u_np, across_np)
        best = Held(
            torch.from_numpy(safe0.copy()).to(dtype),
            zeros_m.clone(),
            dual_bound_np(safe0, u_np, zeros_n, 0.0, ku_safe=Ku_np * sc0, kmover=Ku_np),
            free,
            0,
            len(w_idx),
            total_pcg_iters,
            last_cert,
        )
        if best.bound <= target_bound:
            return best

        # Precompute static 3x3 blocks of K once for fast touched-only active-set block-Jacobi updates
        k_b3 = None
        if n % 3 == 0:
            coo_k = K_sp.tocoo()
            same_k = (coo_k.row // 3) == (coo_k.col // 3)
            k_b3 = np.zeros((n // 3, 3, 3), dtype=np.float64)
            np.add.at(k_b3, (coo_k.row[same_k] // 3, coo_k.row[same_k] % 3, coo_k.col[same_k] % 3), coo_k.data[same_k])
            k_b3 = 0.5 * (k_b3 + np.swapaxes(k_b3, -1, -2))

        rounds = 0
        for rounds in range(1, most + 1):
            CW_sp = C_sp[w_idx].tocsr()
            CWT_sp = CW_sp.T.tocsr()
            g_w = g_np[w_idx]
            lam_w = lam_full[w_idx].copy()
            Cu_w = CW_sp @ u_np
            prev_viol = float(np.maximum(g_w - Cu_w, 0.0).max())
            inner_al = 1 if most == 1 else 6

            for _al in range(inner_al):
                for _ssn in range(6):
                    trial = lam_w + rho * (g_w - Cu_w)
                    act_local = np.flatnonzero(trial > 0.0)
                    p_trial = np.maximum(trial, 0.0)
                    rhs = f_np + (CWT_sp @ p_trial) - Ku_np
                    rhs_norm = float(np.linalg.norm(rhs))
                    if rhs_norm <= tol_rel * f_norm:
                        break

                    if len(act_local) == 0:
                        du = solve_K_np(rhs, tol_k=min(1e-6, 0.05 * within))
                    else:
                        CA = CW_sp[act_local]
                        CAT = CA.T.tocsr()
                        # Assemble strictly sparse active-set Hessian HA (zero dense / zero Delassus) -> 1 SpMV/iter
                        cata_sp = CAT @ CA
                        HA_sp = (K_sp + rho * cata_sp).tocsr()
                        if defl_mgr is not None:
                            act_global = tuple(int(i) for i in np.sort(w_idx[act_local]))
                            rho_bucket = int(round(math.log10(max(rho, 1e-30)) * 4.0))
                            active_key = (act_global, rho_bucket)
                            HA_t = _scipy_csr_to_coo_tensor(HA_sp, dtype=dtype, device=device)
                            CA_t = _scipy_csr_to_coo_tensor(CA, dtype=dtype, device=device)
                            bnn_pre = defl_mgr.get_preconditioner(HA_t, CA_t, rho, active_key)

                            def pre_H(v, _p=bnn_pre):
                                return _p(torch.from_numpy(v).to(dtype)).detach().cpu().numpy().astype(np.float64, copy=False)

                        elif preconditioner_factory is not None:
                            ext_pre_H = preconditioner_factory(_scipy_csr_to_coo_tensor(HA_sp, dtype=dtype, device=device))

                            def pre_H(v, _p=ext_pre_H):
                                return _p(torch.from_numpy(v).to(dtype)).detach().cpu().numpy().astype(np.float64, copy=False)

                        elif k_b3 is not None and inv_b3_np is not None:
                            inv_hb3 = inv_b3_np.copy()
                            cata = cata_sp.tocoo()
                            same_a = (cata.row // 3) == (cata.col // 3)
                            touched = np.unique(cata.row[same_a] // 3)
                            if len(touched) > 0:
                                h_sub = k_b3[touched].copy()
                                idx_map = np.searchsorted(touched, cata.row[same_a] // 3)
                                np.add.at(
                                    h_sub,
                                    (idx_map, cata.row[same_a] % 3, cata.col[same_a] % 3),
                                    rho * cata.data[same_a],
                                )
                                dmin = np.maximum(np.diagonal(h_sub, axis1=-2, axis2=-1).min(axis=-1), 1.0)
                                h_sub[:, 0, 0] += 1e-12 * dmin
                                h_sub[:, 1, 1] += 1e-12 * dmin
                                h_sub[:, 2, 2] += 1e-12 * dmin
                                inv_hb3[touched] = np.linalg.inv(h_sub)
                            pre_H = lambda v, ib=inv_hb3: _apply_block3_np(ib, v)  # noqa: E731
                        else:
                            ca_col_sq = np.asarray(CA.power(2).sum(axis=0)).ravel()
                            inv_hd = 1.0 / np.maximum(k_diag_np + rho * ca_col_sq, 1e-30)
                            pre_H = lambda v, ih=inv_hd: ih * v  # noqa: E731

                        pcg_tol = max(1e-9, min(2e-3, 0.2 * within))
                        du, pcg_it, cert, u_ritz_np = _pcg_solve_np_certified(
                            lambda v, ha=HA_sp: ha @ v,
                            rhs,
                            pre_H,
                            tol=pcg_tol,
                            max_iters=450,
                            collect_ritz_vec=(defl_mgr is not None),
                            ritz_cond_threshold=ritz_cond_threshold,
                        )
                        total_pcg_iters += pcg_it
                        if cert.iters > 0:
                            last_cert = cert
                        if defl_mgr is not None and u_ritz_np is not None:
                            defl_mgr.maybe_inject_ritz(cert, torch.from_numpy(u_ritz_np).to(device=device, dtype=dtype))
                        if pcg_it >= 450 and n <= 12_000 and rhs_norm > 1e-3 * f_norm:
                            import scipy.sparse.linalg as spla

                            du = spla.spsolve(HA_sp.tocsc(), rhs)

                    Kdu = K_sp @ du
                    Cdu_w = CW_sp @ du
                    dir_deriv = -float(np.dot(rhs, du))
                    if dir_deriv >= 0.0:
                        break

                    def al_val_np(uv, kuv, cuw) -> float:
                        pt = np.maximum(lam_w + rho * (g_w - cuw), 0.0)
                        return 0.5 * float(np.dot(uv, kuv)) - float(np.dot(f_np, uv)) + 0.5 / rho * float(np.dot(pt, pt))

                    f0 = al_val_np(u_np, Ku_np, Cu_w)
                    step = 1.0
                    for _ in range(10):
                        un = u_np + step * du
                        kun = Ku_np + step * Kdu
                        cun = Cu_w + step * Cdu_w
                        if al_val_np(un, kun, cun) <= f0 + 1e-4 * step * dir_deriv:
                            u_np, Ku_np, Cu_w = un, kun, cun
                            break
                        step *= 0.5
                    else:
                        u_np, Ku_np, Cu_w = u_np + step * du, Ku_np + step * Kdu, Cu_w + step * Cdu_w

                lam_w = np.maximum(lam_w + rho * (g_w - Cu_w), 0.0)
                viol = float(np.maximum(g_w - Cu_w, 0.0).max())
                if viol <= 1e-6 * max(1.0, float(np.linalg.norm(u_np))):
                    ct_p_w = CWT_sp @ lam_w
                    b_w = dual_bound_np(u_np, u_np, ct_p_w, float(np.dot(g_w, lam_w)), ku_safe=Ku_np, kmover=Ku_np)
                    if b_w <= 0.8 * target_bound:
                        break
                if viol > 0.25 * prev_viol or viol > 1e-9:
                    rho = min(rho_max, rho * 4.0)
                prev_viol = viol

            # Exact certified multiplier vector: strictly zero outside w_idx, matching ct_p & g_w @ lam_w
            lam_full.fill(0.0)
            lam_full[w_idx] = lam_w
            Cu_all = C_sp @ u_np
            safe_np, sc = make_safe_np(u_np, Cu_all)
            ct_p = CWT_sp @ lam_w
            bound = dual_bound_np(safe_np, u_np, ct_p, float(np.dot(g_w, lam_w)), ku_safe=Ku_np * sc, kmover=Ku_np)
            if bound < best.bound:
                best = Held(
                    torch.from_numpy(safe_np.copy()).to(dtype),
                    torch.from_numpy(lam_full.copy()).to(dtype),
                    bound,
                    free,
                    rounds,
                    len(w_idx),
                    total_pcg_iters,
                    last_cert,
                )
            if best.bound <= target_bound:
                break

            new_rows = pick_violated_np(Cu_all, in_w)
            if len(new_rows):
                in_w[new_rows] = True
                w_idx = np.concatenate([w_idx, new_rows])
                rho = min(rho, 16.0 * max(1e-3, k_med))
            else:
                rho = min(rho_max, rho * 4.0)

        best.rounds = rounds
        best.looked = len(w_idx)
        best.pcg_iters = total_pcg_iters
        best.ritz_cert = last_cert
        return best

    # Pure PyTorch Matrix-Free PCG path (CUDA / GPU ready, also unit-testable on CPU with `use_torch_path=True`)
    k_diag = _extract_diag(K).clamp_min(1e-30)
    k_med = float(k_diag.median())
    inv_b3 = _extract_block3_inv(K)
    inv_d = 1.0 / k_diag
    ext_pre_K_t = (
        defl_mgr.get_preconditioner(K, None, 0.0, ("K0",))
        if defl_mgr is not None
        else (preconditioner_factory(K) if preconditioner_factory is not None else None)
    )
    total_pcg_iters_t = 0
    last_cert_t: Optional[LanczosRitzCertificate] = None

    def apply_K(v: Tensor) -> Tensor:
        return K @ v

    def apply_C_all(v: Tensor) -> Tensor:
        return torch.zeros(0, dtype=dtype, device=device) if m == 0 else (C @ v)

    def energy(u_val: Tensor, Ku_val: Optional[Tensor] = None) -> float:
        ku = apply_K(u_val) if Ku_val is None else Ku_val
        return float(0.5 * (u_val @ ku) - force @ u_val)

    def dual_bound_w(u_safe: Tensor, mover: Tensor, ct_p: Tensor, g_dot_p: float, Ku_safe=None, Kmover=None) -> float:
        load = force + ct_p
        km = apply_K(mover) if Kmover is None else Kmover
        left = load - km
        most_saved = 2.0 * float(load @ mover) - float(mover @ km) + float((left * left / floor).sum())
        return math.sqrt(max(0.0, 2.0 * (energy(u_safe, Ku_safe) + 0.5 * most_saved - g_dot_p)))

    def make_safe(u_val: Tensor, Cu_all: Tensor) -> tuple[Tensor, float]:
        broken = Cu_all < least
        if not bool(broken.any()):
            return u_val, 1.0
        scale = float((least[broken] / Cu_all[broken]).min().clamp(0.0, 1.0)) * (1.0 - 1e-12)
        return u_val * scale, scale

    if ext_pre_K_t is not None:
        pre_K_t = ext_pre_K_t
    elif inv_b3 is not None:
        pre_K_t = lambda v: _apply_block3(inv_b3, v)  # noqa: E731
    else:
        pre_K_t = lambda v: inv_d * v  # noqa: E731

    if answer is not None:
        alone = answer(force[:, None])[:, 0]
        res0 = force - apply_K(alone)
        if float((res0 * res0 / floor).sum()) > (0.25 * within) ** 2 * max(1e-30, abs(float(force @ alone))):
            du0, it0, c0, _ = _pcg_solve_certified(apply_K, res0, pre_K_t, tol=min(1e-8, 0.05 * within), max_iters=600)
            alone = alone + du0
            total_pcg_iters_t += it0
            if c0.iters > 0:
                last_cert_t = c0
    else:
        alone, it0, c0, _ = _pcg_solve_certified(apply_K, force, pre_K_t, tol=min(1e-8, 0.05 * within), max_iters=600)
        total_pcg_iters_t += it0
        if c0.iters > 0:
            last_cert_t = c0

    free = math.sqrt(max(0.0, float(force @ alone)))
    zeros_n = torch.zeros_like(force)
    zeros_m = torch.zeros_like(least)
    across = apply_C_all(alone)
    if m == 0 or not bool((across < least).any()):
        bound = dual_bound_w(alone, alone, zeros_n, 0.0)
        if bound > within * free:
            du0, it0, c0, _ = _pcg_solve_certified(apply_K, force - apply_K(alone), pre_K_t, tol=1e-11, max_iters=600)
            alone = alone + du0
            total_pcg_iters_t += it0
            if c0.iters > 0:
                last_cert_t = c0
            if m == 0 or not bool((apply_C_all(alone) < least).any()):
                bound = dual_bound_w(alone, alone, zeros_n, 0.0)
        return Held(alone, zeros_m, bound, free, 0, 0, total_pcg_iters_t, last_cert_t)

    in_w = torch.zeros(m, dtype=torch.bool, device=device)
    lack0 = (least - across).clamp_min(0.0)
    cand0 = (lack0 > 1e-13).nonzero()[:, 0]
    w_idx = cand0 if len(cand0) <= 512 else cand0[torch.topk(lack0[cand0], k=512).indices]
    lam_full = torch.zeros_like(least)
    if guess is not None:
        g_t = guess.to(device=device, dtype=dtype).clamp_min(0.0)
        g_max = float(g_t.max()) if m > 0 else 0.0
        if g_max > 0.0:
            warm_idx = (g_t > 1e-3 * g_max).nonzero()[:, 0]
            w_idx = torch.unique(torch.cat([w_idx, warm_idx]))
        # Populate warm-start multipliers ONLY on w_idx so Held.push strictly matches Held.bound
        lam_full.index_copy_(0, w_idx, g_t[w_idx])
    in_w.index_fill_(0, w_idx, True)

    u = alone.clone()
    Ku = apply_K(u)
    rho = max(1e-3, k_med)
    rho_max = 1e9 * max(1.0, k_med)
    target_bound = within * free
    f_norm = max(1.0, float(force.norm()))
    tol_rel = max(1e-10, min(1e-5, 0.05 * within))

    safe0, sc0 = make_safe(u, across)
    best = Held(
        safe0,
        zeros_m.clone(),
        dual_bound_w(safe0, u, zeros_n, 0.0, Ku_safe=Ku * sc0, Kmover=Ku),
        free,
        0,
        len(w_idx),
        total_pcg_iters_t,
        last_cert_t,
    )
    if best.bound <= target_bound:
        return best

    rounds = 0
    for rounds in range(1, most + 1):
        CW = C.index_select(0, w_idx).coalesce()
        CWT = CW.t().coalesce()
        g_w = least[w_idx]
        lam_w = lam_full[w_idx].clone()
        Cu_w = CW @ u
        prev_viol = float((g_w - Cu_w).clamp_min(0.0).max())
        inner_al = 1 if most == 1 else 6

        for _al in range(inner_al):
            for _ssn in range(6):
                trial = lam_w + rho * (g_w - Cu_w)
                act = (trial > 0).nonzero()[:, 0]
                rhs = force + (CWT @ trial.clamp_min(0.0)) - Ku
                if float(rhs.norm()) <= tol_rel * f_norm:
                    break
                if len(act) == 0:
                    du, pcg_it, cert, _ = _pcg_solve_certified(
                        apply_K, rhs, pre_K_t, tol=min(1e-6, 0.05 * within), max_iters=450
                    )
                    total_pcg_iters_t += pcg_it
                    if cert.iters > 0:
                        last_cert_t = cert
                else:
                    CA = CW.index_select(0, act).coalesce()
                    CAT = CA.t().coalesce()
                    pcg_tol = max(1e-9, min(2e-3, 0.2 * within))
                    if defl_mgr is not None:
                        HA_t = (K + rho * torch.sparse.mm(CAT, CA)).coalesce()
                        act_global = tuple(sorted(int(i) for i in w_idx[act].detach().cpu().tolist()))
                        rho_bucket = int(round(math.log10(max(rho, 1e-30)) * 4.0))
                        active_key = (act_global, rho_bucket)
                        pre_H_t = defl_mgr.get_preconditioner(HA_t, CA, rho, active_key)
                        du, pcg_it, cert, u_ritz_t = _pcg_solve_certified(
                            lambda v, ha=HA_t: ha @ v,
                            rhs,
                            pre_H_t,
                            tol=pcg_tol,
                            max_iters=450,
                            collect_ritz_vec=True,
                            ritz_cond_threshold=ritz_cond_threshold,
                        )
                        total_pcg_iters_t += pcg_it
                        if cert.iters > 0:
                            last_cert_t = cert
                        if u_ritz_t is not None:
                            defl_mgr.maybe_inject_ritz(cert, u_ritz_t)
                    elif preconditioner_factory is not None:
                        HA_t = (K + rho * torch.sparse.mm(CAT, CA)).coalesce()
                        pre_H_t = preconditioner_factory(HA_t)
                        du, pcg_it, cert, _ = _pcg_solve_certified(
                            lambda v, ha=HA_t: ha @ v, rhs, pre_H_t, tol=pcg_tol, max_iters=450
                        )
                        total_pcg_iters_t += pcg_it
                        if cert.iters > 0:
                            last_cert_t = cert
                    else:
                        h_diag = k_diag.clone()
                        h_diag.index_add_(0, CA.indices()[1], rho * CA.values().square())
                        h_inv = 1.0 / h_diag.clamp_min(1e-30)
                        du, pcg_it, cert, _ = _pcg_solve_certified(
                            lambda v: (K @ v) + rho * (CAT @ (CA @ v)),
                            rhs,
                            lambda v: h_inv * v,
                            tol=pcg_tol,
                            max_iters=450,
                        )
                        total_pcg_iters_t += pcg_it
                        if cert.iters > 0:
                            last_cert_t = cert
                Kdu, Cdu_w = apply_K(du), CW @ du
                dir_deriv = -float(rhs @ du)
                if dir_deriv >= 0.0:
                    break

                def al_val_t(uv: Tensor, kuv: Tensor, cuw: Tensor) -> float:
                    pt = (lam_w + rho * (g_w - cuw)).clamp_min(0.0)
                    return float(0.5 * (uv @ kuv) - (force @ uv) + (0.5 / rho) * (pt @ pt))

                f0 = al_val_t(u, Ku, Cu_w)
                step = 1.0
                for _ in range(10):
                    un = u + step * du
                    kun = Ku + step * Kdu
                    cun = Cu_w + step * Cdu_w
                    if al_val_t(un, kun, cun) <= f0 + 1e-4 * step * dir_deriv:
                        u, Ku, Cu_w = un, kun, cun
                        break
                    step *= 0.5
                else:
                    u, Ku, Cu_w = u + step * du, Ku + step * Kdu, Cu_w + step * Cdu_w

            lam_w = (lam_w + rho * (g_w - Cu_w)).clamp_min(0.0)
            viol = float((g_w - Cu_w).clamp_min(0.0).max())
            if viol <= 1e-6 * max(1.0, float(u.norm())):
                ct_p_w = CWT @ lam_w
                b_w = dual_bound_w(u, u, ct_p_w, float(g_w @ lam_w), Ku_safe=Ku, Kmover=Ku)
                if b_w <= 0.8 * target_bound:
                    break
            if viol > 0.25 * prev_viol or viol > 1e-9:
                rho = min(rho_max, rho * 4.0)
            prev_viol = viol

        # Certified multiplier vector: strictly zero outside w_idx, matching ct_p & g_w @ lam_w
        lam_full.zero_()
        lam_full.index_copy_(0, w_idx, lam_w)
        Cu_all = apply_C_all(u)
        safe, sc = make_safe(u, Cu_all)
        ct_p = CWT @ lam_w
        bound = dual_bound_w(safe, u, ct_p, float(g_w @ lam_w), Ku_safe=Ku * sc, Kmover=Ku)
        if bound < best.bound:
            best = Held(safe.clone(), lam_full.clone(), bound, free, rounds, len(w_idx), total_pcg_iters_t, last_cert_t)
        if best.bound <= target_bound:
            break
        lack = (least - Cu_all).clamp_min(0.0)
        cand = ((lack > 1e-13) & (~in_w)).nonzero()[:, 0]
        if len(cand):
            new_r = cand if len(cand) <= 512 else cand[torch.topk(lack[cand], k=512).indices]
            in_w.index_fill_(0, new_r, True)
            w_idx = torch.cat([w_idx, new_r])
            rho = min(rho, 16.0 * max(1e-3, k_med))
        else:
            rho = min(rho_max, rho * 4.0)
    best.rounds = rounds
    best.looked = len(w_idx)
    best.pcg_iters = total_pcg_iters_t
    best.ritz_cert = last_cert_t
    return best


def free_motions(x: Tensor) -> Tensor:
    """Six rigid-body modes (3 translations + 3 infinitesimal rotations), shape `(3*nodes, 6)`."""
    unit = torch.eye(3, dtype=x.dtype, device=x.device)
    turns = [torch.linalg.cross(unit[k].expand_as(x), x - x.mean(0)) for k in range(3)]
    return torch.stack([unit[k].expand_as(x) for k in range(3)] + turns, 2).reshape(-1, 6)


@dataclass
class Touched:
    """State carried across steps for multiplier warm-starting."""

    held: Held
    rows: Rows

    def guess(self, rows: Rows) -> Tensor:
        """Map previous step's multipliers to matching rows of the next step."""
        which = torch.cat([self.rows.name, rows.name]).unique(dim=0, return_inverse=True)[1]
        known = torch.zeros(int(which.max()) + 1 if len(which) else 0, dtype=self.held.push.dtype, device=which.device)
        known[which[: len(self.rows.name)]] = self.held.push
        return known[which[len(self.rows.name) :]]


def touch(
    scene: UnifiedScene,
    state: UnifiedState,
    skin: Optional[Skin] = None,
    last: Optional[Touched] = None,
    solver: Optional[Solver] = None,
    thick: float = THICK,
    within: float = 0.01,
) -> tuple[UnifiedState, Touched]:
    """Advance one penetration-free certified contact step of `scene` from `state`."""
    skin = skin or Skin.of(scene)
    matrix, force, floor = step_and_force(scene, state)
    x = state.x.to(DOUBLE)
    free = scene.free_mask[:, None].expand(-1, 3).reshape(-1).nonzero()[:, 0]
    matrix = matrix.index_select(0, free).index_select(1, free).coalesce()
    force, floor = force[free], floor[free]
    answer = None if solver is None else solver(matrix)
    pre_factory = getattr(solver, "preconditioner_factory", None) if solver is not None else None

    def farthest(u: Tensor) -> float:
        return float(torch.zeros(x.numel(), dtype=DOUBLE, device=x.device).index_copy(0, free, u).view(-1, 3).norm(dim=1).max())

    # Estimate reach from unconstrained displacement
    if answer is not None:
        u_free0 = answer(force[:, None])[:, 0]
    elif matrix.device.type == "cpu":
        import scipy.sparse.linalg as spla

        u_free0 = torch.from_numpy(spla.spsolve(_coo_to_scipy_csr(matrix), force.numpy()))
    else:
        u_free0 = MatrixFreeALSSN()(matrix)(force[:, None])[:, 0]

    reach = max(4 * thick, 2.2 * farthest(u_free0))
    for turn in range(3):
        rows = skin.rows(x, reach, scene.contacts, thick)
        mine = rows.matrix.index_select(1, free).coalesce()
        guess = None if last is None else last.guess(rows)
        if isinstance(solver, MatrixFreeALSSN):
            held = solver.solve_contact(
                matrix,
                force,
                floor,
                mine,
                rows.least,
                answer=answer,
                guess=guess,
                within=within,
            )
        else:
            held = hold_apart(
                matrix,
                force,
                floor,
                mine,
                rows.least,
                answer,
                guess,
                within,
                preconditioner_factory=pre_factory,
            )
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
    scene: UnifiedScene,
    state: UnifiedState,
    steps: int,
    solver: Optional[Solver] = None,
    thick: float = THICK,
    within: float = 0.01,
    drag: float = 0.005,
    remember: bool = True,
):
    """Simulate `steps` steps under gravity with certified zero-penetration contact."""
    skin, last, h = Skin.of(scene), None, scene.dt
    speed = torch.zeros_like(state.x, dtype=DOUBLE)
    for _ in range(steps):
        x = state.x.to(DOUBLE)
        ahead = x + (h * speed + h * h * scene.gravity.to(DOUBLE)) * scene.free_mask[:, None]
        state, last = touch(
            dataclasses.replace(scene, x_tilde=ahead),
            state,
            skin,
            last if remember else None,
            solver,
            thick,
            within,
        )
        speed = (state.x - x) / h * (1 - drag)
        yield state, last
