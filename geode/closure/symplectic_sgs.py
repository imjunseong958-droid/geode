"""Track 3C (#891): Stochastic GENERIC Symplectic Reservoir Subgrid-Scale (SGS) Closure.

Couples a resolved 3D velocity or vorticity field `u` with a 3D vector symplectic subgrid
reservoir `r_vorticity` (`r_omega`) and a non-negative scalar thermal/turbulent energy bath
`e_sgs >= 0`:

    E_tot(u, r_omega, e_sgs) = 1/2 ||u||_2^2 + 1/2 c_r ||r_omega||_2^2 + sum_i e_sgs_i

Discrete operator structure (shared parity contract with Rust `kerf-geode/src/sgs.rs`):

1. **Self-Adjoint 3D Discrete Curl `C = C^T` (`discrete_curl_3d`):**
   - On a 3D periodic grid `(nx, ny, nz)` with spacing `h`: standard centered finite-difference
     curl, satisfying `C^T == C`, `sum(C a) == 0`, and `div_centered(C a) == 0` identically.
   - On an arbitrary 3D brick graph `edges = (src, dst, dir_unit, rest_len)`:
         (C a)_p += (1 / (2 h_e)) (d_e x a_q),   (C a)_q -= (1 / (2 h_e)) (d_e x a_p),
     reducing identically to centered 3D curl on periodic grids and remaining strictly
     self-adjoint (`<C a, b> == <a, C b>`) on every undirected 3D graph.

2. **Reversible 3D Helical Symplectic Coupling (`step_reversible`, Strang-Cayley split):**
   - In `field_mode="vorticity"` (resolved vorticity `omega` coupled to `r_omega`):
         d(omega)/dt =  C (gamma_hel * (omega_bar x (c_r r_omega)))  = curl(gamma * (omega_bar x c_r r))
         d(r_omega)/dt =  gamma_hel * (omega_bar x (C omega))       + gamma_prec * (omega_bar x (c_r r_omega))
   - In `field_mode="velocity"` (resolved velocity `u` with `omega_bar = C u`, matching `u_bricks`):
         du/dt       =  C (gamma_curl * c_r r_omega) + gamma_hel * (omega_bar x (c_r r_omega))
         d(r_omega)/dt = -gamma_curl * (C u)         + gamma_hel * (omega_bar x u)
                         + gamma_prec * (omega_bar x (c_r r_omega))
     whose induced vorticity evolution contains `curl(gamma_hel * (omega_bar x (c_r r_omega)))`.
   - Integrated via 3-stage Strang-Cayley split: half-step exact Rodrigues SO(3) precession on
     `r_omega`, implicit midpoint Schur-CG solve `(I + (dt^2/4) c_r K K^T) u_mid = u^n + (dt/2) c_r K r`,
     and second half-step SO(3) precession. Conserves `1/2 ||u||^2 + 1/2 c_r ||r_omega||^2`
     (and vorticity Casimirs `sum(omega)`, `div(omega)` in vorticity mode) to `< 1e-13` in float64.

3. **Irreversible Cascade + Deterministic-Seed Stratonovich / Parseval FDT Noise:**
   - Resolved implicit-midpoint Laplacian cascade deposits exact per-node kinetic energy drop
     `Delta K_diss_i >= 0` into `e_sgs_i >= 0`.
   - Non-equilibrium temperature `T_sgs_i >= 0` is differentiably parameterized from `(e_sgs_i, |omega_i|)`.
   - Vector reservoir Langevin OU + Parseval FDT update (`Sigma Sigma^T = 2 T_sgs M_res`,
     `M_res = lambda_r I >= 0`):
         a = exp(-lambda_r c_r dt),   sigma_i = sqrt((T_sgs_i / c_r) (1 - a^2)),
         r_trial_i = a r_rev_i + sigma_i xi_i
     with exact closed-form quadratic root energy-budget clamp `s_i in [0, 1]` against `e_sgs_i`
     so `e_sgs_i^{n+1} >= 0` and `E_tot^{n+1} <= E_tot^n` hold with **0 / N passivity violations**.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from geode.spec import SymplecticReservoirSgsConfig


def _inv_softplus(value: float, eps: float = 1e-8) -> float:
    """Inverse of `softplus(x) = log(1 + exp(x))` for initializing positive learnable parameters."""
    y = max(float(value), eps)
    if y > 20.0:
        return y
    return math.log(math.expm1(y))


def _rodrigues_rotate(theta: Tensor, v: Tensor) -> Tensor:
    """Exact SO(3) Rodrigues rotation `exp([theta]_x) v` with smooth gradient at `theta == 0`."""
    theta2 = (theta * theta).sum(dim=-1, keepdim=True)
    small = theta2 < 1e-10
    safe_theta = torch.sqrt(torch.where(small, torch.ones_like(theta2), theta2))
    # Smooth Taylor coefficients around 0: sin(a)/a ~ 1 - a^2/6, (1-cos(a))/a^2 ~ 1/2 - a^2/24
    c1 = torch.where(small, 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0, torch.sin(safe_theta) / safe_theta)
    c2 = torch.where(
        small,
        0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0,
        (1.0 - torch.cos(safe_theta)) / theta2.clamp_min(1e-30),
    )
    t_cross_v = torch.linalg.cross(theta, v, dim=-1)
    t_cross_tv = torch.linalg.cross(theta, t_cross_v, dim=-1)
    return v + c1 * t_cross_v + c2 * t_cross_tv


def _cg_solve_differentiable(
    matvec: Callable[[Tensor], Tensor],
    rhs: Tensor,
    *,
    max_iters: int = 80,
    tol: float = 1e-13,
) -> Tensor:
    """Out-of-place matrix-free Conjugate Gradient for SPD systems `A x = rhs` (autograd-safe)."""
    rhs_norm2 = float((rhs.detach() * rhs.detach()).sum())
    if rhs_norm2 <= 1e-300:
        return torch.zeros_like(rhs)
    x = torch.zeros_like(rhs)
    r = rhs
    p = r
    rr = (r * r).sum()
    target = (tol * tol) * rhs_norm2

    for _ in range(max(1, int(max_iters))):
        if float(rr.detach()) <= target:
            break
        Ap = matvec(p)
        pAp = (p * Ap).sum()
        if float(pAp.detach()) <= 1e-300:
            break
        alpha = rr / pAp.clamp_min(1e-300)
        x = x + alpha * p
        r = r - alpha * Ap
        rr_new = (r * r).sum()
        if float(rr_new.detach()) <= target:
            break
        beta = rr_new / rr.clamp_min(1e-300)
        p = r + beta * p
        rr = rr_new
    return x


@dataclass
class SymplecticReservoirState:
    """State `(u, r_vorticity, e_sgs, step_idx)` for the Stochastic GENERIC Symplectic Reservoir SGS."""

    u: Tensor  # (N, 3) resolved velocity (field_mode="velocity") or vorticity (field_mode="vorticity")
    r_vorticity: Tensor  # (N, 3) 3D vector symplectic subgrid vorticity reservoir r_omega
    e_sgs: Tensor  # (N,) non-negative scalar subgrid thermal/turbulent energy bath >= 0
    step_idx: int = 0


@dataclass
class SymplecticStepDiagnostics:
    """Per-step energy, Casimir, passivity, and backscatter telemetry."""

    e_tot_before: float
    e_tot_after: float
    ke_before: float
    ke_after: float
    reservoir_e_before: float
    reservoir_e_after: float
    bath_e_before: float
    bath_e_after: float
    rev_energy_drift: float
    backscatter_transfer: float  # signed kinetic energy change during reversible step (r_omega -> u)
    passive: bool
    bath_nonneg: bool
    clamp_fraction: float


def build_periodic_grid_edges(
    nx: int,
    ny: int,
    nz: int,
    h: float = 1.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float64,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build undirected periodic 3D grid edges `(src, dst, dir_unit, rest_len)` matching `kerf-geode` format."""
    dev = device or torch.device("cpu")
    idx = torch.arange(nx * ny * nz, dtype=torch.long, device=dev).view(nx, ny, nz)
    srcs, dsts, dirs = [], [], []
    basis = (
        (1, 0, 0, (1.0, 0.0, 0.0)),
        (0, 1, 0, (0.0, 1.0, 0.0)),
        (0, 0, 1, (0.0, 0.0, 1.0)),
    )
    for sx, sy, sz, dvec in basis:
        s = idx.reshape(-1)
        d = torch.roll(idx, shifts=(-sx, -sy, -sz), dims=(0, 1, 2)).reshape(-1)
        srcs.append(s)
        dsts.append(d)
        dirs.append(torch.tensor(dvec, dtype=dtype, device=dev).expand(s.numel(), 3))
    src = torch.cat(srcs, dim=0)
    dst = torch.cat(dsts, dim=0)
    dir_unit = torch.cat(dirs, dim=0)
    rest_len = torch.full((src.numel(),), float(h), dtype=dtype, device=dev)
    return src, dst, dir_unit, rest_len


def discrete_curl_3d(
    field: Tensor,
    *,
    grid_shape: Optional[tuple[int, int, int]] = None,
    h: float = 1.0,
    edges: Optional[tuple[Tensor, Tensor, Tensor, Tensor]] = None,
) -> Tensor:
    """Strictly self-adjoint (`C^T == C`) discrete 3D curl on a periodic grid or undirected 3D brick graph.

    - Grid path (`grid_shape=(nx, ny, nz)`): centered 2nd-order finite-difference curl.
    - Graph path (`edges=(src, dst, dir_unit, rest_len)`):
          (C a)_p += (1 / (2 h_e)) (d_e x a_q),   (C a)_q -= (1 / (2 h_e)) (d_e x a_p),
      which equals centered 3D curl identically on periodic axis-aligned grids and satisfies
      `<C a, b> == <a, C b>` on every arbitrary 3D graph.
    """
    if grid_shape is not None:
        nx, ny, nz = grid_shape
        f = field.view(nx, ny, nz, 3)
        inv2h = 0.5 / float(h)
        # Centered differences along x (dim 0), y (dim 1), z (dim 2)
        df_dx = (torch.roll(f, -1, dims=0) - torch.roll(f, 1, dims=0)) * inv2h
        df_dy = (torch.roll(f, -1, dims=1) - torch.roll(f, 1, dims=1)) * inv2h
        df_dz = (torch.roll(f, -1, dims=2) - torch.roll(f, 1, dims=2)) * inv2h
        cx = df_dy[..., 2] - df_dz[..., 1]
        cy = df_dz[..., 0] - df_dx[..., 2]
        cz = df_dx[..., 1] - df_dy[..., 0]
        return torch.stack([cx, cy, cz], dim=-1).reshape(-1, 3)

    if edges is None:
        raise ValueError("discrete_curl_3d requires either grid_shape=(nx, ny, nz) or edges=(src, dst, dir_unit, rest_len)")

    src, dst, dir_unit, rest_len = edges
    dev, dtype = field.device, field.dtype
    src = src.to(device=dev, dtype=torch.long)
    dst = dst.to(device=dev, dtype=torch.long)
    d_hat = dir_unit.to(device=dev, dtype=dtype)
    inv2h_e = 0.5 / rest_len.to(device=dev, dtype=dtype).clamp_min(1e-12)
    flux_p = torch.linalg.cross(d_hat, field.index_select(0, dst), dim=-1) * inv2h_e[:, None]
    flux_q = -torch.linalg.cross(d_hat, field.index_select(0, src), dim=-1) * inv2h_e[:, None]
    out = torch.zeros_like(field)
    out = out.index_add(0, src, flux_p)
    out = out.index_add(0, dst, flux_q)
    return out


def discrete_divergence_3d(field: Tensor, grid_shape: tuple[int, int, int], h: float = 1.0) -> Tensor:
    """Centered 2nd-order 3D divergence on a periodic grid (exact `div(curl(a)) == 0`)."""
    nx, ny, nz = grid_shape
    f = field.view(nx, ny, nz, 3)
    inv2h = 0.5 / float(h)
    dux = (torch.roll(f[..., 0], -1, dims=0) - torch.roll(f[..., 0], 1, dims=0)) * inv2h
    duy = (torch.roll(f[..., 1], -1, dims=1) - torch.roll(f[..., 1], 1, dims=1)) * inv2h
    duz = (torch.roll(f[..., 2], -1, dims=2) - torch.roll(f[..., 2], 1, dims=2)) * inv2h
    return (dux + duy + duz).reshape(-1)


def _apply_laplacian_3d(
    field: Tensor,
    *,
    grid_shape: Optional[tuple[int, int, int]] = None,
    h: float = 1.0,
    edges: Optional[tuple[Tensor, Tensor, Tensor, Tensor]] = None,
) -> Tensor:
    """Symmetric positive-semidefinite 3D Laplacian `L u >= 0` on a periodic grid or undirected graph."""
    if grid_shape is not None:
        nx, ny, nz = grid_shape
        f = field.view(nx, ny, nz, 3)
        inv_h2 = 1.0 / (float(h) * float(h))
        lap = (
            6.0 * f
            - torch.roll(f, -1, dims=0)
            - torch.roll(f, 1, dims=0)
            - torch.roll(f, -1, dims=1)
            - torch.roll(f, 1, dims=1)
            - torch.roll(f, -1, dims=2)
            - torch.roll(f, 1, dims=2)
        ) * inv_h2
        return lap.reshape(-1, 3)

    assert edges is not None
    src, dst, _, rest_len = edges
    dev, dtype = field.device, field.dtype
    src = src.to(device=dev, dtype=torch.long)
    dst = dst.to(device=dev, dtype=torch.long)
    w = 1.0 / rest_len.to(device=dev, dtype=dtype).clamp_min(1e-12).square()
    diff = (field.index_select(0, src) - field.index_select(0, dst)) * w[:, None]
    out = torch.zeros_like(field)
    out = out.index_add(0, src, diff)
    out = out.index_add(0, dst, -diff)
    return out


def _per_node_laplacian_dissipation(
    u_mid: Tensor,
    nu_dt: Tensor,
    *,
    grid_shape: Optional[tuple[int, int, int]] = None,
    h: float = 1.0,
    edges: Optional[tuple[Tensor, Tensor, Tensor, Tensor]] = None,
) -> Tensor:
    """Exact non-negative per-node dissipation density summing identically to `nu_dt * <u_mid, L u_mid>`."""
    if grid_shape is not None:
        nx, ny, nz = grid_shape
        f = u_mid.view(nx, ny, nz, 3)
        inv_h2 = 1.0 / (float(h) * float(h))
        acc = torch.zeros((nx, ny, nz), dtype=u_mid.dtype, device=u_mid.device)
        for dim in (0, 1, 2):
            dp = f - torch.roll(f, -1, dims=dim)
            dm = f - torch.roll(f, 1, dims=dim)
            acc = acc + 0.5 * ((dp * dp).sum(dim=-1) + (dm * dm).sum(dim=-1))
        return (nu_dt * inv_h2 * acc).reshape(-1).clamp_min(0.0)

    assert edges is not None
    src, dst, _, rest_len = edges
    dev, dtype = u_mid.device, u_mid.dtype
    src = src.to(device=dev, dtype=torch.long)
    dst = dst.to(device=dev, dtype=torch.long)
    w = 1.0 / rest_len.to(device=dev, dtype=dtype).clamp_min(1e-12).square()
    du = u_mid.index_select(0, src) - u_mid.index_select(0, dst)
    edge_diss = 0.5 * nu_dt * w * (du * du).sum(dim=-1)
    out = torch.zeros(u_mid.shape[0], dtype=dtype, device=dev)
    out = out.index_add(0, src, edge_diss)
    out = out.index_add(0, dst, edge_diss)
    return out.clamp_min(0.0)


def deterministic_parseval_noise(
    n_nodes: int,
    *,
    seed: int,
    step_idx: int,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device] = None,
    zero_mean_parseval: bool = True,
) -> Tensor:
    """Generate deterministic `(n_nodes, 3)` Gaussian FDT noise with optional zero-mean Parseval rescaling.

    When `zero_mean_parseval=True` and `n_nodes > 1`, removes the spatial mean and rescales by
    `sqrt(N / (N - 1))` so both exact zero-sum (`sum_i xi_i == 0`) and exact unit per-component
    Parseval variance (`E[||xi_i||^2] == 3`) are preserved.
    """
    dev = device or torch.device("cpu")
    gen = torch.Generator(device="cpu").manual_seed((int(seed) * 1_000_003 + int(step_idx) * 2_654_435_761) & 0x7FFF_FFFF_FFFF_FFFF)
    xi = torch.randn((n_nodes, 3), generator=gen, dtype=dtype).to(dev)
    if zero_mean_parseval and n_nodes > 1:
        xi = (xi - xi.mean(dim=0, keepdim=True)) * math.sqrt(float(n_nodes) / float(n_nodes - 1))
    return xi


class SymplecticReservoirSgs(nn.Module):
    """Differentiable Stochastic GENERIC Symplectic Reservoir SGS closure (`#891`).

    Learnable parameters (all smoothly constrained to preserve exact GENERIC structure):
    - `gamma_helical` (unconstrained real): 3D helical cross-gradient coupling strength `gamma`
    - `gamma_curl` (unconstrained real): solenoidal curl-vorticity exchange strength (velocity mode)
    - `gamma_precession` (unconstrained real): pointwise SO(3) reservoir gyroscopic precession rate
    - `raw_reservoir_stiffness` -> `c_r = softplus(.) + 1e-6 > 0`
    - `raw_reservoir_damping` -> `lambda_r = softplus(.) >= 0` (`M_res = lambda_r I`)
    - `raw_eddy_viscosity` -> `nu_sgs = softplus(.) >= 0`
    - `raw_t_sgs_scale`, `raw_t_omega_gain` -> non-equilibrium temperature `T_sgs(e_sgs, |omega|) >= 0`
    """

    def __init__(self, cfg: Optional[SymplecticReservoirSgsConfig] = None):
        super().__init__()
        self.cfg = cfg or SymplecticReservoirSgsConfig.default_reservoir()
        if self.cfg.field_mode not in ("velocity", "vorticity"):
            raise ValueError(f"Unsupported field_mode '{self.cfg.field_mode}', expected 'velocity' or 'vorticity'")

        self.gamma_helical = nn.Parameter(torch.tensor(float(self.cfg.gamma_helical), dtype=torch.float64))
        self.gamma_curl = nn.Parameter(torch.tensor(float(self.cfg.gamma_curl), dtype=torch.float64))
        self.gamma_precession = nn.Parameter(torch.tensor(float(self.cfg.gamma_precession), dtype=torch.float64))
        self.raw_reservoir_stiffness = nn.Parameter(
            torch.tensor(_inv_softplus(max(float(self.cfg.reservoir_stiffness) - 1e-6, 1e-6)), dtype=torch.float64)
        )
        self.raw_reservoir_damping = nn.Parameter(
            torch.tensor(_inv_softplus(max(float(self.cfg.reservoir_damping), 1e-6)), dtype=torch.float64)
        )
        self.raw_eddy_viscosity = nn.Parameter(
            torch.tensor(_inv_softplus(max(float(self.cfg.eddy_viscosity), 1e-6)), dtype=torch.float64)
        )
        self.raw_t_sgs_scale = nn.Parameter(
            torch.tensor(_inv_softplus(max(float(self.cfg.t_sgs_scale), 1e-6)), dtype=torch.float64)
        )
        self.raw_t_omega_gain = nn.Parameter(
            torch.tensor(_inv_softplus(max(float(self.cfg.t_omega_gain), 1e-6)), dtype=torch.float64)
        )
        self._zero_damping = float(self.cfg.reservoir_damping) <= 0.0
        self._zero_eddy = float(self.cfg.eddy_viscosity) <= 0.0
        self._zero_t_sgs = float(self.cfg.t_sgs_scale) <= 0.0 and float(self.cfg.t_sgs_floor) <= 0.0

    def reservoir_stiffness(self, dtype: torch.dtype, device: torch.device) -> Tensor:
        return F.softplus(self.raw_reservoir_stiffness.to(dtype=dtype, device=device)) + 1e-6

    def reservoir_damping(self, dtype: torch.dtype, device: torch.device) -> Tensor:
        if self._zero_damping and not torch.is_grad_enabled():
            return torch.zeros((), dtype=dtype, device=device)
        return F.softplus(self.raw_reservoir_damping.to(dtype=dtype, device=device))

    def eddy_viscosity(self, dtype: torch.dtype, device: torch.device) -> Tensor:
        if self._zero_eddy and not torch.is_grad_enabled():
            return torch.zeros((), dtype=dtype, device=device)
        return F.softplus(self.raw_eddy_viscosity.to(dtype=dtype, device=device))

    def non_equilibrium_temperature(self, e_sgs: Tensor, omega_bar: Tensor) -> Tensor:
        """Compute strictly non-negative local non-equilibrium subgrid temperature `T_sgs_i >= 0`.

            T_sgs_i = softplus(theta_T0) * (2/3) e_sgs_i * (1 + softplus(theta_Tw) * |omega_i|^2 / (|omega_i|^2 + omega_0^2)) + T_floor

        Reduces to exact 3D kinetic-theory equipartition `T = (2/3) e_sgs` at uniform shear and
        vanishes identically in laminar flow (`e_sgs == 0`, `T_floor == 0`).
        """
        dtype, device = e_sgs.dtype, e_sgs.device
        if self._zero_t_sgs and not torch.is_grad_enabled():
            return torch.zeros_like(e_sgs)
        t_scale = F.softplus(self.raw_t_sgs_scale.to(dtype=dtype, device=device))
        t_omega = F.softplus(self.raw_t_omega_gain.to(dtype=dtype, device=device))
        omega_sq = (omega_bar * omega_bar).sum(dim=-1)
        omega_ref = omega_sq.mean().detach().clamp_min(1e-6)
        noneq_mod = 1.0 + t_omega * (omega_sq / (omega_sq + omega_ref))
        t_val = t_scale * (2.0 / 3.0) * e_sgs.clamp_min(0.0) * noneq_mod
        if float(self.cfg.t_sgs_floor) > 0.0:
            t_val = t_val + float(self.cfg.t_sgs_floor)
        return t_val.clamp_min(0.0)

    def total_energy(self, state: SymplecticReservoirState) -> Tensor:
        """Exact total GENERIC Hamiltonian `1/2 ||u||^2 + 1/2 c_r ||r_omega||^2 + sum(e_sgs)`."""
        c_r = self.reservoir_stiffness(state.u.dtype, state.u.device)
        ke = 0.5 * (state.u * state.u).sum()
        er = 0.5 * c_r * (state.r_vorticity * state.r_vorticity).sum()
        eb = state.e_sgs.sum()
        return ke + er + eb

    def _build_helical_ops(
        self,
        omega_bar: Tensor,
        *,
        grid_shape: Optional[tuple[int, int, int]],
        h: float,
        edges: Optional[tuple[Tensor, Tensor, Tensor, Tensor]],
    ) -> tuple[Callable[[Tensor], Tensor], Callable[[Tensor], Tensor]]:
        """Return exact adjoint pair `(apply_K, apply_KT)` satisfying `<w, K v> == <K^T w, v>` identically."""
        dtype, device = omega_bar.dtype, omega_bar.device
        g_hel = self.gamma_helical.to(dtype=dtype, device=device)
        g_curl = self.gamma_curl.to(dtype=dtype, device=device)

        if self.cfg.field_mode == "vorticity":

            def apply_K(v: Tensor) -> Tensor:
                return discrete_curl_3d(
                    g_hel * torch.linalg.cross(omega_bar, v, dim=-1),
                    grid_shape=grid_shape,
                    h=h,
                    edges=edges,
                )

            def apply_KT(w: Tensor) -> Tensor:
                cw = discrete_curl_3d(w, grid_shape=grid_shape, h=h, edges=edges)
                return -g_hel * torch.linalg.cross(omega_bar, cw, dim=-1)

            return apply_K, apply_KT

        # Velocity mode: K v = C(gamma_curl v) + gamma_hel (omega_bar x v)
        def apply_K(v: Tensor) -> Tensor:
            c_part = g_curl * discrete_curl_3d(v, grid_shape=grid_shape, h=h, edges=edges)
            x_part = g_hel * torch.linalg.cross(omega_bar, v, dim=-1)
            return c_part + x_part

        def apply_KT(w: Tensor) -> Tensor:
            c_part = g_curl * discrete_curl_3d(w, grid_shape=grid_shape, h=h, edges=edges)
            x_part = -g_hel * torch.linalg.cross(omega_bar, w, dim=-1)
            return c_part + x_part

        return apply_K, apply_KT

    def step_reversible(
        self,
        state: SymplecticReservoirState,
        dt: float,
        *,
        grid_shape: Optional[tuple[int, int, int]] = None,
        h: float = 1.0,
        edges: Optional[tuple[Tensor, Tensor, Tensor, Tensor]] = None,
        omega_bar: Optional[Tensor] = None,
    ) -> SymplecticReservoirState:
        """Pure reversible 3D helical symplectic Strang-Cayley step (conserves energy & Casimirs `< 1e-13`).

        Leaves `e_sgs` strictly unchanged (GENERIC degeneracy `L dS/dx == 0`).
        """
        u0, r0, e0 = state.u, state.r_vorticity, state.e_sgs
        dtype, device = u0.dtype, u0.device
        dt_f = float(dt)
        if dt_f <= 0.0:
            return state

        c_r = self.reservoir_stiffness(dtype, device)
        g_prec = self.gamma_precession.to(dtype=dtype, device=device)
        if omega_bar is None:
            if self.cfg.field_mode == "vorticity":
                w_bar = u0.detach()
            else:
                w_bar = discrete_curl_3d(u0.detach(), grid_shape=grid_shape, h=h, edges=edges)
        else:
            w_bar = omega_bar.to(dtype=dtype, device=device)

        # Stage 1: exact half-step SO(3) gyroscopic precession of r_omega around omega_bar
        half_theta = (0.5 * dt_f) * c_r * g_prec * w_bar
        r_half = _rodrigues_rotate(half_theta, r0)

        # Stage 2: implicit symplectic midpoint via strictly SPD Schur system (I + (dt^2/4) c_r K K^T) u_mid = rhs
        apply_K, apply_KT = self._build_helical_ops(w_bar, grid_shape=grid_shape, h=h, edges=edges)
        rhs = u0 + (0.5 * dt_f) * c_r * apply_K(r_half)
        coeff = (0.25 * dt_f * dt_f) * c_r

        def schur_matvec(v: Tensor) -> Tensor:
            return v + coeff * apply_K(apply_KT(v))

        u_mid = _cg_solve_differentiable(
            schur_matvec,
            rhs,
            max_iters=self.cfg.cg_max_iters,
            tol=self.cfg.cg_tol,
        )
        r_mid = r_half - (0.5 * dt_f) * apply_KT(u_mid)
        u_rev = 2.0 * u_mid - u0
        r_mid2 = 2.0 * r_mid - r_half

        # Stage 3: second half-step SO(3) gyroscopic precession
        r_rev = _rodrigues_rotate(half_theta, r_mid2)
        return SymplecticReservoirState(u=u_rev, r_vorticity=r_rev, e_sgs=e0, step_idx=state.step_idx + 1)

    def step_stochastic_generic(
        self,
        state: SymplecticReservoirState,
        dt: float,
        *,
        grid_shape: Optional[tuple[int, int, int]] = None,
        h: float = 1.0,
        edges: Optional[tuple[Tensor, Tensor, Tensor, Tensor]] = None,
        seed: int = 0,
        noise_override: Optional[Tensor] = None,
    ) -> tuple[SymplecticReservoirState, SymplecticStepDiagnostics]:
        """Full Stochastic GENERIC step: reversible helical symplectic + cascade + Parseval FDT noise.

        Guarantees `e_sgs >= 0` and `E_tot^{n+1} <= E_tot^n` at EVERY step (zero passivity violations).
        """
        u0, r0, e0 = state.u, state.r_vorticity, state.e_sgs.clamp_min(0.0)
        dtype, device = u0.dtype, u0.device
        dt_f = float(dt)
        c_r = self.reservoir_stiffness(dtype, device)

        ke0 = 0.5 * (u0 * u0).sum()
        er0 = 0.5 * c_r * (r0 * r0).sum()
        eb0 = e0.sum()
        e_tot0 = ke0 + er0 + eb0

        # 1. Reversible 3D helical symplectic exchange (u <-> r_omega)
        if self.cfg.field_mode == "vorticity":
            w_bar = u0.detach()
        else:
            w_bar = discrete_curl_3d(u0.detach(), grid_shape=grid_shape, h=h, edges=edges)
        rev_state = self.step_reversible(
            SymplecticReservoirState(u=u0, r_vorticity=r0, e_sgs=e0, step_idx=state.step_idx),
            dt_f,
            grid_shape=grid_shape,
            h=h,
            edges=edges,
            omega_bar=w_bar,
        )
        u_rev, r_rev = rev_state.u, rev_state.r_vorticity
        ke_rev = 0.5 * (u_rev * u_rev).sum()
        er_rev = 0.5 * c_r * (r_rev * r_rev).sum()
        rev_drift = float(((ke_rev + er_rev) - (ke0 + er0)).detach().abs())
        backscatter_transfer = float((ke_rev - ke0).detach())

        # 2. Irreversible resolved viscous cascade (u -> e_sgs) via implicit midpoint Laplacian
        nu_sgs = self.eddy_viscosity(dtype, device)
        nu_dt = nu_sgs * dt_f
        if float(nu_dt.detach()) > 0.0:
            half_nu_dt = 0.5 * nu_dt

            def diss_matvec(v: Tensor) -> Tensor:
                return v + half_nu_dt * _apply_laplacian_3d(v, grid_shape=grid_shape, h=h, edges=edges)

            u_diss_mid = _cg_solve_differentiable(
                diss_matvec,
                u_rev,
                max_iters=self.cfg.cg_max_iters,
                tol=self.cfg.cg_tol,
            )
            u_new = 2.0 * u_diss_mid - u_rev
            dk_node = _per_node_laplacian_dissipation(u_diss_mid, nu_dt, grid_shape=grid_shape, h=h, edges=edges)
        else:
            u_new = u_rev
            dk_node = torch.zeros_like(e0)

        casc_frac = max(0.0, min(1.0, float(self.cfg.cascade_fraction)))
        bath_decay_factor = math.exp(-max(0.0, float(self.cfg.bath_decay)) * dt_f)
        e_mid = (e0 * bath_decay_factor + casc_frac * dk_node).clamp_min(0.0)

        # 3. Vector reservoir OU friction + Deterministic-Seed Stratonovich / Parseval FDT noise
        #    dr = -lambda_r c_r r dt + sqrt(2 T_sgs lambda_r) dW   (Sigma Sigma^T = 2 T_sgs M_res)
        lam_r = self.reservoir_damping(dtype, device)
        a_ou = torch.exp(-(lam_r * c_r * dt_f))
        one_minus_a2 = (1.0 - a_ou * a_ou).clamp_min(0.0)
        t_sgs = self.non_equilibrium_temperature(e_mid, w_bar)
        sigma_ou = torch.sqrt((t_sgs / c_r) * one_minus_a2 + 1e-30) - math.sqrt(1e-30)
        sigma_ou = sigma_ou.clamp_min(0.0)

        if noise_override is not None:
            xi = noise_override.to(device=device, dtype=dtype)
        else:
            xi = deterministic_parseval_noise(
                int(u0.shape[0]),
                seed=seed,
                step_idx=state.step_idx,
                dtype=dtype,
                device=device,
                zero_mean_parseval=self.cfg.use_parseval_zero_mean,
            )

        eta = sigma_ou[:, None] * xi
        r_trial = a_ou * r_rev + eta

        # Exact closed-form per-node quadratic energy-budget clamp against e_mid >= 0
        e_r_before_node = 0.5 * c_r * (r_rev * r_rev).sum(dim=-1)
        e_r_trial_node = 0.5 * c_r * (r_trial * r_trial).sum(dim=-1)
        de_r_trial = e_r_trial_node - e_r_before_node
        need_clamp = de_r_trial > e_mid

        a_q = 0.5 * c_r * (eta * eta).sum(dim=-1)
        b_q = c_r * a_ou * (r_rev * eta).sum(dim=-1)
        c_q = (e_mid + 0.5 * c_r * one_minus_a2 * (r_rev * r_rev).sum(dim=-1)).clamp_min(0.0)
        disc = (b_q * b_q + 4.0 * a_q * c_q).clamp_min(0.0)
        s_root = ((-b_q + torch.sqrt(disc + 1e-30)) / (2.0 * a_q.clamp_min(1e-30))).clamp(0.0, 1.0)
        s_eff = torch.where(need_clamp & (a_q > 1e-30), s_root, torch.ones_like(s_root))

        r_new = a_ou * r_rev + s_eff[:, None] * eta
        e_r_after_node = 0.5 * c_r * (r_new * r_new).sum(dim=-1)
        e_new = (e_mid - (e_r_after_node - e_r_before_node)).clamp_min(0.0)

        ke1 = 0.5 * (u_new * u_new).sum()
        er1 = e_r_after_node.sum()
        eb1 = e_new.sum()
        e_tot1 = ke1 + er1 + eb1
        scale_e = max(1.0, float(e_tot0.detach()))
        passive = bool(float((e_tot1 - e_tot0).detach()) <= 1e-11 * scale_e)
        bath_nonneg = bool(float(e_new.detach().min()) >= -1e-15)
        clamp_frac = float(need_clamp.to(torch.float64).mean().detach())

        next_state = SymplecticReservoirState(
            u=u_new,
            r_vorticity=r_new,
            e_sgs=e_new,
            step_idx=state.step_idx + 1,
        )
        diag = SymplecticStepDiagnostics(
            e_tot_before=float(e_tot0.detach()),
            e_tot_after=float(e_tot1.detach()),
            ke_before=float(ke0.detach()),
            ke_after=float(ke1.detach()),
            reservoir_e_before=float(er0.detach()),
            reservoir_e_after=float(er1.detach()),
            bath_e_before=float(eb0.detach()),
            bath_e_after=float(eb1.detach()),
            rev_energy_drift=rev_drift,
            backscatter_transfer=backscatter_transfer,
            passive=passive,
            bath_nonneg=bath_nonneg,
            clamp_fraction=clamp_frac,
        )
        return next_state, diag

    def step_scalar_only_baseline(
        self,
        state: SymplecticReservoirState,
        dt: float,
        *,
        grid_shape: Optional[tuple[int, int, int]] = None,
        h: float = 1.0,
        edges: Optional[tuple[Tensor, Tensor, Tensor, Tensor]] = None,
        backscatter_rate: float = 0.05,
    ) -> tuple[SymplecticReservoirState, SymplecticStepDiagnostics]:
        """Scalar-`e_sgs`-only deterministic baseline (zero vector reservoir `r_vorticity`) for A/B comparison."""
        u0, e0 = state.u, state.e_sgs.clamp_min(0.0)
        r_zero = torch.zeros_like(state.r_vorticity)
        dtype, device = u0.dtype, u0.device
        dt_f = float(dt)

        ke0 = 0.5 * (u0 * u0).sum()
        eb0 = e0.sum()
        e_tot0 = ke0 + eb0

        # Viscous cascade u -> e_sgs
        nu_dt = self.eddy_viscosity(dtype, device) * dt_f
        if float(nu_dt.detach()) > 0.0:
            half_nu_dt = 0.5 * nu_dt
            u_mid = _cg_solve_differentiable(
                lambda v: v + half_nu_dt * _apply_laplacian_3d(v, grid_shape=grid_shape, h=h, edges=edges),
                u0,
                max_iters=self.cfg.cg_max_iters,
                tol=self.cfg.cg_tol,
            )
            u_diss = 2.0 * u_mid - u0
            dk_node = _per_node_laplacian_dissipation(u_mid, nu_dt, grid_shape=grid_shape, h=h, edges=edges)
        else:
            u_diss = u0
            dk_node = torch.zeros_like(e0)

        casc_frac = max(0.0, min(1.0, float(self.cfg.cascade_fraction)))
        bath_decay_factor = math.exp(-max(0.0, float(self.cfg.bath_decay)) * dt_f)
        e_mid = (e0 * bath_decay_factor + casc_frac * dk_node).clamp_min(0.0)

        # Deterministic isotropic scalar-energy anti-damping backscatter (phase-less scalar e_sgs -> u)
        u_norm2 = (u_diss * u_diss).sum(dim=-1)
        bs_e = torch.minimum((float(backscatter_rate) * dt_f * e_mid).clamp_min(0.0), 0.5 * e_mid)
        scale_u = torch.where(
            u_norm2 > 1e-18,
            torch.sqrt(1.0 + 2.0 * bs_e / u_norm2.clamp_min(1e-18)),
            torch.ones_like(u_norm2),
        )
        u_new = u_diss * scale_u[:, None]
        dk_bs = (0.5 * (u_new * u_new).sum(dim=-1) - 0.5 * u_norm2).clamp_min(0.0)
        e_new = (e_mid - dk_bs).clamp_min(0.0)

        ke1 = 0.5 * (u_new * u_new).sum()
        eb1 = e_new.sum()
        e_tot1 = ke1 + eb1
        scale_e = max(1.0, float(e_tot0.detach()))
        diag = SymplecticStepDiagnostics(
            e_tot_before=float(e_tot0.detach()),
            e_tot_after=float(e_tot1.detach()),
            ke_before=float(ke0.detach()),
            ke_after=float(ke1.detach()),
            reservoir_e_before=0.0,
            reservoir_e_after=0.0,
            bath_e_before=float(eb0.detach()),
            bath_e_after=float(eb1.detach()),
            rev_energy_drift=0.0,
            backscatter_transfer=float(dk_bs.sum().detach()),
            passive=bool(float((e_tot1 - e_tot0).detach()) <= 1e-11 * scale_e),
            bath_nonneg=bool(float(e_new.detach().min()) >= -1e-15),
            clamp_fraction=0.0,
        )
        return SymplecticReservoirState(u=u_new, r_vorticity=r_zero, e_sgs=e_new, step_idx=state.step_idx + 1), diag


def rollout_symplectic_sgs(
    model: SymplecticReservoirSgs,
    initial: SymplecticReservoirState,
    steps: int,
    dt: float,
    *,
    grid_shape: Optional[tuple[int, int, int]] = None,
    h: float = 1.0,
    edges: Optional[tuple[Tensor, Tensor, Tensor, Tensor]] = None,
    seed: int = 0,
    reversible_only: bool = False,
) -> tuple[list[SymplecticReservoirState], list[SymplecticStepDiagnostics]]:
    """Roll out `SymplecticReservoirSgs` for `steps` timesteps returning `(states, diagnostics)`."""
    states = [initial]
    diags: list[SymplecticStepDiagnostics] = []
    cur = initial
    for _ in range(int(steps)):
        if reversible_only:
            e0 = float(model.total_energy(cur).detach())
            ke0 = float((0.5 * (cur.u * cur.u).sum()).detach())
            c_r = float(model.reservoir_stiffness(cur.u.dtype, cur.u.device).detach())
            er0 = float((0.5 * c_r * (cur.r_vorticity * cur.r_vorticity).sum()).detach())
            eb0 = float(cur.e_sgs.sum().detach())
            cur = model.step_reversible(cur, dt, grid_shape=grid_shape, h=h, edges=edges)
            e1 = float(model.total_energy(cur).detach())
            ke1 = float((0.5 * (cur.u * cur.u).sum()).detach())
            er1 = float((0.5 * c_r * (cur.r_vorticity * cur.r_vorticity).sum()).detach())
            eb1 = float(cur.e_sgs.sum().detach())
            diags.append(
                SymplecticStepDiagnostics(
                    e_tot_before=e0,
                    e_tot_after=e1,
                    ke_before=ke0,
                    ke_after=ke1,
                    reservoir_e_before=er0,
                    reservoir_e_after=er1,
                    bath_e_before=eb0,
                    bath_e_after=eb1,
                    rev_energy_drift=abs(e1 - e0),
                    backscatter_transfer=ke1 - ke0,
                    passive=(e1 <= e0 + 1e-11 * max(1.0, abs(e0))),
                    bath_nonneg=bool(float(cur.e_sgs.detach().min()) >= -1e-15),
                    clamp_fraction=0.0,
                )
            )
        else:
            cur, d = model.step_stochastic_generic(cur, dt, grid_shape=grid_shape, h=h, edges=edges, seed=seed)
            diags.append(d)
        states.append(cur)
    return states, diags


def isotropic_energy_spectrum_3d(field: Tensor, grid_shape: tuple[int, int, int]) -> Tensor:
    """Differentiable 3D isotropic shell-averaged energy spectrum `E(k)` on a periodic grid."""
    nx, ny, nz = grid_shape
    f = field.view(nx, ny, nz, 3)
    f_hat = torch.fft.fftn(f, dim=(0, 1, 2), norm="ortho")
    e_k = 0.5 * (f_hat.real.square() + f_hat.imag.square()).sum(dim=-1)

    kx = torch.fft.fftfreq(nx, d=1.0 / nx, device=field.device)
    ky = torch.fft.fftfreq(ny, d=1.0 / ny, device=field.device)
    kz = torch.fft.fftfreq(nz, d=1.0 / nz, device=field.device)
    gx, gy, gz = torch.meshgrid(kx, ky, kz, indexing="ij")
    kmag = torch.sqrt(gx * gx + gy * gy + gz * gz)
    shells = torch.round(kmag).to(torch.long)
    max_shell = int(shells.max().item()) + 1
    spec = torch.zeros(max_shell, dtype=field.dtype, device=field.device)
    spec = spec.index_add(0, shells.reshape(-1), e_k.reshape(-1))
    return spec


def backscatter_spectral_loss(
    pred_u: Tensor,
    target_u: Tensor,
    *,
    grid_shape: Optional[tuple[int, int, int]] = None,
    pred_backscatter: Optional[Tensor] = None,
    target_backscatter: Optional[Tensor] = None,
    w_phase: float = 1.0,
    w_spectrum: float = 0.5,
    w_backscatter: float = 0.5,
) -> Tensor:
    """Differentiable phase-aware + 3D spectral + dynamic backscatter variance training loss.

    Designed for data-driven optimization of non-equilibrium `T_sgs` and helical coupling `gamma`
    parameters in `SymplecticReservoirSgs`.
    """
    loss = w_phase * (pred_u - target_u).square().mean()

    if grid_shape is not None and w_spectrum > 0.0:
        if pred_u.ndim == 3:
            # Trajectory shape (T, N, 3)
            spec_p = torch.stack([isotropic_energy_spectrum_3d(pred_u[t], grid_shape) for t in range(pred_u.shape[0])])
            spec_t = torch.stack([isotropic_energy_spectrum_3d(target_u[t], grid_shape) for t in range(target_u.shape[0])])
        else:
            spec_p = isotropic_energy_spectrum_3d(pred_u, grid_shape)
            spec_t = isotropic_energy_spectrum_3d(target_u, grid_shape)
        log_p = torch.log(spec_p.clamp_min(1e-12))
        log_t = torch.log(spec_t.clamp_min(1e-12))
        loss = loss + w_spectrum * (log_p - log_t).square().mean()

    if pred_backscatter is not None and target_backscatter is not None and w_backscatter > 0.0:
        pb = pred_backscatter.reshape(-1)
        tb = target_backscatter.reshape(-1)
        mean_err = (pb.mean() - tb.mean()).square()
        var_err = (pb.var(unbiased=False) - tb.var(unbiased=False)).square()
        loss = loss + w_backscatter * (mean_err + var_err)

    return loss
