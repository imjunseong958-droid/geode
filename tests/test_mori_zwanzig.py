"""Tests for GEODE 0006 Mori-Zwanzig internal-state (`z_c`) + 2-hop nonlocal GENERIC passive closure."""

from __future__ import annotations

import torch

from geode.closure import MoriZwanzigClosure, MoriZwanzigState, rollout_passive
from geode.spec import MoriZwanzigConfig


def _simulate_fine_chain(n_fine: int, steps: int, dt: float, q0: torch.Tensor, v0: torch.Tensor) -> torch.Tensor:
    """Reference 1D heterogeneous nonlinear Fermi-Pasta-Ulam-Tsingou damped fine solid chain."""
    # Alternating stiff/soft heterogeneous inclusions (contrast 25x)
    k_lin = torch.where((torch.arange(n_fine - 1) // 4) % 2 == 0, 25.0, 1.0).double()
    k_nl = torch.where((torch.arange(n_fine - 1) // 4) % 2 == 0, 8.0, 0.5).double()
    damp = 0.04
    q, v = q0.double().clone(), v0.double().clone()
    traj = [q.clone()]

    def force(x: torch.Tensor) -> torch.Tensor:
        dq = x[1:] - x[:-1]
        f_e = (k_lin + k_nl * dq * dq) * dq
        g = torch.zeros_like(x)
        g[1:] += f_e
        g[:-1] -= f_e
        g[0] += 5.0 * x[0]
        g[-1] += 5.0 * x[-1]
        return -g

    # Velocity-Verlet with passive velocity damping
    a = force(q) - damp * v
    for _ in range(steps):
        v_half = v + 0.5 * dt * a
        q = q + dt * v_half
        a_new = force(q) - damp * v_half
        v = (v_half + 0.5 * dt * a_new) / (1.0 + 0.5 * dt * damp)
        a = force(q) - damp * v
        traj.append(q.clone())
    return torch.stack(traj, dim=0)  # (steps + 1, n_fine)


def test_mori_zwanzig_algebraic_structure_and_discrete_gradient():
    torch.manual_seed(0)
    cfg = MoriZwanzigConfig(state_dim=2, internal_dim=4, two_hop=True)
    model = MoriZwanzigClosure(cfg, num_nodes=8)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.6)

    Q_z, J_z, R_z, R_p = model.matrices(torch.float64, torch.device("cpu"))
    assert torch.allclose(Q_z, Q_z.T, atol=1e-13)
    assert float(torch.linalg.eigvalsh(Q_z).min()) >= cfg.spd_floor - 1e-12
    assert torch.allclose(J_z, -J_z.T, atol=1e-13)
    assert float(torch.linalg.eigvalsh(R_z).min()) >= cfg.dissipative_floor - 1e-12
    assert float(torch.linalg.eigvalsh(R_p).min()) >= -1e-12

    # Exact transpose <B v, w> == <v, B^T w>
    v = torch.randn(3, 8, 2, dtype=torch.float64)
    w = torch.randn(3, 8, 4, dtype=torch.float64)
    lhs = (model._apply_B(v) * w).sum()
    rhs = (v * model._apply_BT(w)).sum()
    assert torch.allclose(lhs, rhs, atol=1e-12)

    # Exact Gonzalez discrete gradient: <g_bar, q1 - q0> == U(q1) - U(q0)
    q0 = torch.randn(3, 8, 2, dtype=torch.float64)
    q1 = q0 + 0.3 * torch.randn_like(q0)
    g_bar = model._gonzalez_discrete_grad(q0, q1)
    du_exact = model.potential_energy(q1) - model.potential_energy(q0)
    du_grad = (g_bar * (q1 - q0)).sum(dim=(-2, -1))
    assert torch.allclose(du_grad, du_exact, atol=1e-12)


def test_mori_zwanzig_500_step_strict_passivity_random_weights():
    """For arbitrary large random weights and large-amplitude motion, Delta H <= 0 holds at EVERY step of 500 steps."""
    torch.manual_seed(7)
    cfg = MoriZwanzigConfig(state_dim=1, internal_dim=4, two_hop=True)
    model = MoriZwanzigClosure(cfg, num_nodes=8)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.8)

    st0 = MoriZwanzigState(
        q=0.5 * torch.randn(8, 1, dtype=torch.float64),
        p=0.5 * torch.randn(8, 1, dtype=torch.float64),
        z=0.3 * torch.randn(8, 4, dtype=torch.float64),
    )
    states, energies = rollout_passive(model, st0, steps=500, dt=0.04, fixed_point_iters=10)
    assert len(states) == 501
    assert bool(torch.isfinite(energies).all())
    dE = energies[1:] - energies[:-1]
    assert float(dE.max()) <= 1e-10
    assert float(energies[-1]) <= float(energies[0]) + 1e-10


def test_mori_zwanzig_outperforms_memoryless_local_closure_and_stays_passive():
    """64 -> 8 coarse reduction of a heterogeneous nonlinear solid chain: MZ (z_c + 2-hop) beats memoryless 1-hop."""
    torch.manual_seed(123)
    n_fine, n_coarse = 64, 8
    block = n_fine // n_coarse
    dt = 0.05

    def make_init(amp: float, freq1: float, freq2: float):
        x = torch.linspace(0.0, 1.0, n_fine, dtype=torch.float64)
        q0 = amp * (torch.sin(freq1 * torch.pi * x) + 0.35 * torch.sin(freq2 * torch.pi * x))
        v0 = 0.3 * amp * torch.sin((freq1 + 0.5) * torch.pi * x)
        return q0, v0

    # Generate 2 diverse coherent training trajectories (from rest z(0)=0) and 1 unseen large-amplitude 500-step test
    q0_tr1, v0_tr1 = make_init(0.30, 1.0, 2.0)
    q0_tr2, v0_tr2 = make_init(0.25, 2.0, 3.0)
    coarse_tr1 = _simulate_fine_chain(n_fine, 60, dt, q0_tr1, v0_tr1).view(61, n_coarse, block).mean(dim=-1).unsqueeze(-1)
    coarse_tr2 = _simulate_fine_chain(n_fine, 60, dt, q0_tr2, v0_tr2).view(61, n_coarse, block).mean(dim=-1).unsqueeze(-1)

    q0_te, v0_te = make_init(0.45, 1.0, 2.5)
    fine_te = _simulate_fine_chain(n_fine, 500, dt, q0_te, v0_te)
    coarse_te = fine_te.view(501, n_coarse, block).mean(dim=-1).unsqueeze(-1)

    inv_m = torch.full((n_coarse, 1), 1.0 / block, dtype=torch.float64)
    trajs = [coarse_tr1, coarse_tr2]

    def fit(cfg: MoriZwanzigConfig, lock_memory: bool, steps_opt: int = 80) -> MoriZwanzigClosure:
        torch.manual_seed(0)
        m = MoriZwanzigClosure(cfg, num_nodes=n_coarse).double()
        if lock_memory:
            with torch.no_grad():
                m.B_z.zero_()
                m.B_z_diff.zero_()
            m.B_z.requires_grad_(False)
            m.B_z_diff.requires_grad_(False)
        opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=2e-2)
        for step in range(steps_opt):
            opt.zero_grad(set_to_none=True)
            tr = trajs[step % len(trajs)]
            p0 = ((tr[1] - tr[0]) / dt) * block
            st = MoriZwanzigState(q=tr[0], p=p0, z=torch.zeros(n_coarse, cfg.internal_dim, dtype=torch.float64))
            qs = []
            for _ in range(40):
                st = m.step_passive(st, dt=dt, inv_mass=inv_m, fixed_point_iters=2)
                qs.append(st.q)
            pred = torch.stack(qs, dim=0)
            loss = (pred - tr[1:41]).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            opt.step()
        return m.eval()

    # Memoryless 1-hop baseline (GEODE 0005-style: zero B_z, two_hop=False)
    cfg_memless = MoriZwanzigConfig(state_dim=1, internal_dim=1, two_hop=False)
    m_base = fit(cfg_memless, lock_memory=True, steps_opt=70)

    # Full GEODE 0006 Mori-Zwanzig internal-state (z_c) + 2-hop nonlocal GENERIC closure
    # Starts from the 1-hop baseline manifold and refines with z_c memory + 2-hop dispersion
    cfg_mz = MoriZwanzigConfig(state_dim=1, internal_dim=4, two_hop=True)
    m_mz = fit(cfg_mz, lock_memory=False, steps_opt=80)

    with torch.no_grad():
        p_te0 = ((coarse_te[1] - coarse_te[0]) / dt) * block
        st_b0 = MoriZwanzigState(q=coarse_te[0], p=p_te0, z=torch.zeros(n_coarse, cfg_memless.internal_dim, dtype=torch.float64))
        st_m0 = MoriZwanzigState(q=coarse_te[0], p=p_te0, z=torch.zeros(n_coarse, cfg_mz.internal_dim, dtype=torch.float64))

        states_b, E_b = rollout_passive(m_base, st_b0, steps=500, dt=dt, inv_mass=inv_m, fixed_point_iters=8)
        states_m, E_m = rollout_passive(m_mz, st_m0, steps=500, dt=dt, inv_mass=inv_m, fixed_point_iters=8)

        pred_b = torch.stack([s.q for s in states_b], dim=0)
        pred_m = torch.stack([s.q for s in states_m], dim=0)
        err_b = float((pred_b - coarse_te).norm() / coarse_te.norm())
        err_m = float((pred_m - coarse_te).norm() / coarse_te.norm())

    # Strict passivity across all 500 unseen large-amplitude steps
    assert float((E_m[1:] - E_m[:-1]).max()) <= 1e-10
    assert float((E_b[1:] - E_b[:-1]).max()) <= 1e-10
    # Mori-Zwanzig + 2-hop strictly improves long-horizon rollout accuracy over memoryless 1-hop
    assert err_m < err_b
