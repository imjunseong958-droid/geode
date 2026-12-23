"""Tests for GEODE 0006 Mori-Zwanzig internal-state (`z_c`) + 2-hop nonlocal GENERIC passive closure."""

from __future__ import annotations

import torch

from geode.closure import MoriZwanzigClosure, MoriZwanzigState, rollout_passive
from geode.spec import MoriZwanzigConfig


def _simulate_fine_chain(n_fine: int, steps: int, dt: float, q0: torch.Tensor, v0: torch.Tensor) -> torch.Tensor:
    """Reference 1D heterogeneous nonlinear FPUT solid chain with unresolved internal microstructural resonators."""
    # Alternating stiff/soft heterogeneous inclusions (contrast 25x) + passive internal resonators (non-Markovian memory)
    k_lin = torch.where((torch.arange(n_fine - 1) // 4) % 2 == 0, 25.0, 1.0).double()
    k_nl = torch.where((torch.arange(n_fine - 1) // 4) % 2 == 0, 8.0, 0.5).double()
    damp = 0.04
    k_int, c_int = 1.5, 0.25
    q, v = q0.double().clone(), v0.double().clone()
    qs, vs = q.clone(), torch.zeros_like(v)
    traj = [q.clone()]

    def accel(x: torch.Tensor, xs: torch.Tensor, vel: torch.Tensor, vels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dq = x[1:] - x[:-1]
        f_e = (k_lin + k_nl * dq * dq) * dq
        g = torch.zeros_like(x)
        g[1:] += f_e
        g[:-1] -= f_e
        g[0] += 5.0 * x[0]
        g[-1] += 5.0 * x[-1]
        f_cpl = k_int * (xs - x) + c_int * (vels - vel)
        return -g - damp * vel + f_cpl, -f_cpl

    # Velocity-Verlet with passive velocity damping + internal resonator coupling
    a, as_ = accel(q, qs, v, vs)
    for _ in range(steps):
        v_half = v + 0.5 * dt * a
        vs_half = vs + 0.5 * dt * as_
        q = q + dt * v_half
        qs = qs + dt * vs_half
        a_new, as_new = accel(q, qs, v_half, vs_half)
        v = v_half + 0.5 * dt * a_new
        vs = vs_half + 0.5 * dt * as_new
        a, as_ = accel(q, qs, v, vs)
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
    """64 -> 8 coarse reduction of a locally resonant heterogeneous nonlinear solid chain: MZ beats memoryless 1-hop."""
    torch.manual_seed(123)
    n_fine, n_coarse = 64, 8
    block = n_fine // n_coarse
    dt = 0.05

    def make_init(amp: float, freq1: float, freq2: float):
        x = torch.linspace(0.0, 1.0, n_fine, dtype=torch.float64)
        q0 = amp * (torch.sin(freq1 * torch.pi * x) + 0.35 * torch.sin(freq2 * torch.pi * x))
        v0 = 0.3 * amp * torch.sin((freq1 + 0.5) * torch.pi * x)
        return q0, v0

    # Generate 2 diverse coherent training trajectories (100 steps covering internal-resonator exchange) & 500-step test
    q0_tr1, v0_tr1 = make_init(0.30, 1.0, 2.0)
    q0_tr2, v0_tr2 = make_init(0.25, 2.0, 3.0)
    coarse_tr1 = _simulate_fine_chain(n_fine, 100, dt, q0_tr1, v0_tr1).view(101, n_coarse, block).mean(dim=-1).unsqueeze(-1)
    coarse_tr2 = _simulate_fine_chain(n_fine, 100, dt, q0_tr2, v0_tr2).view(101, n_coarse, block).mean(dim=-1).unsqueeze(-1)

    q0_te, v0_te = make_init(0.45, 1.0, 2.5)
    fine_te = _simulate_fine_chain(n_fine, 500, dt, q0_te, v0_te)
    coarse_te = fine_te.view(501, n_coarse, block).mean(dim=-1).unsqueeze(-1)

    inv_m = torch.full((n_coarse, 1), 1.0 / block, dtype=torch.float64)
    trajs = [coarse_tr1, coarse_tr2]

    def _run_opt(m: MoriZwanzigClosure, steps_opt: int, lr: float, rollout_len: int = 80) -> None:
        opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr)
        for step in range(steps_opt):
            opt.zero_grad(set_to_none=True)
            tr = trajs[step % len(trajs)]
            p0 = ((tr[1] - tr[0]) / dt) * block
            st = MoriZwanzigState(q=tr[0], p=p0, z=torch.zeros(n_coarse, m.cfg.internal_dim, dtype=torch.float64))
            qs = []
            for _ in range(rollout_len):
                st = m.step_passive(st, dt=dt, inv_mass=inv_m, fixed_point_iters=2)
                qs.append(st.q)
            pred = torch.stack(qs, dim=0)
            loss = (pred - tr[1 : rollout_len + 1]).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            opt.step()

    # Stage 1: Fit shared 1-hop memoryless baseline (zero B_z, two_hop=False)
    torch.manual_seed(0)
    cfg_memless = MoriZwanzigConfig(state_dim=1, internal_dim=1, two_hop=False)
    m_base = MoriZwanzigClosure(cfg_memless, num_nodes=n_coarse).double()
    with torch.no_grad():
        m_base.B_z.zero_()
        m_base.B_z_nbr.zero_()
    m_base.B_z.requires_grad_(False)
    m_base.B_z_nbr.requires_grad_(False)
    _run_opt(m_base, steps_opt=80, lr=2e-2)

    # Stage 2 (apples-to-apples): refine both 1-hop baseline and full GEODE 0006 MZ+2-hop closure
    # from the same converged 1-hop elastic manifold for the same budget & LR on the same training data
    torch.manual_seed(0)
    cfg_mz = MoriZwanzigConfig(state_dim=1, internal_dim=4, two_hop=True)
    m_mz = MoriZwanzigClosure(cfg_mz, num_nodes=n_coarse).double()
    with torch.no_grad():
        m_mz.raw_k1_lin.copy_(m_base.raw_k1_lin)
        m_mz.raw_k1_nl.copy_(m_base.raw_k1_nl)
        m_mz.raw_k_pin.copy_(m_base.raw_k_pin)
        m_mz.L_Rp_raw.copy_(m_base.L_Rp_raw)

    _run_opt(m_base, steps_opt=60, lr=1e-2)
    _run_opt(m_mz, steps_opt=60, lr=1e-2)
    m_base.eval()
    m_mz.eval()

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


def test_mori_zwanzig_topology_agnostic_graph_and_stiff_dt_strict_passivity():
    """Verify fixed-shape canonical tensors work across arbitrary graph topologies & stiff dt without energy blowup."""
    from geode.spec import GEODE_MZ_TENSOR_NAMES

    torch.manual_seed(19)
    cfg = MoriZwanzigConfig(state_dim=3, internal_dim=4, two_hop=True)
    # Pure closure (no num_nodes): named_parameters() must match canonical 6 fixed-shape tensors exactly
    model = MoriZwanzigClosure(cfg).double()
    param_names = tuple(f"mz.{n}" for n, _ in model.named_parameters())
    assert param_names == GEODE_MZ_TENSOR_NAMES
    assert sorted(model.canonical_tensors().keys()) == sorted(GEODE_MZ_TENSOR_NAMES)

    # Large random weights to stress stiff implicit midpoint solver
    for p in model.parameters():
        torch.nn.init.normal_(p, std=2.5)

    # Arbitrary non-chain graphs with different node counts (N=5 star+ring, N=13 irregular graph, N=4 empty edges)
    graphs = [
        (5, (torch.tensor([0, 0, 0, 1, 2, 3]), torch.tensor([1, 2, 3, 2, 3, 4]))),
        (13, (torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 2, 5, 8]), torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 6, 9, 11, 12]))),
        (4, (torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))),
    ]
    for n, edges in graphs:
        v = torch.randn(2, n, 3, dtype=torch.float64)
        w = torch.randn(2, n, 4, dtype=torch.float64)
        assert torch.allclose((model._apply_B(v, edges=edges) * w).sum(), (v * model._apply_BT(w, edges=edges)).sum(), atol=1e-11)

        st0 = MoriZwanzigState(
            q=torch.randn(n, 3, dtype=torch.float64),
            p=torch.randn(n, 3, dtype=torch.float64),
            z=torch.randn(n, 4, dtype=torch.float64),
        )
        # Stiff dt=2.0 with large std=2.5 weights (bare 6-iter Picard diverges catastrophically here!)
        _, energies = rollout_passive(model, st0, steps=20, dt=2.0, edges=edges, pin_ends=False)
        assert bool(torch.isfinite(energies).all())
        dE = energies[1:] - energies[:-1]
        assert float(dE.max()) <= 1e-10 * max(1.0, float(energies[0]))
