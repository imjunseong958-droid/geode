"""Tests for GEODE 0006 Mori-Zwanzig internal-state (`z_c`) + 2-hop nonlocal GENERIC passive closure."""

from __future__ import annotations

import torch

from geode.closure import MoriZwanzigClosure, MoriZwanzigState, rollout_passive
from geode.spec import MoriZwanzigConfig


def _simulate_fine_chain(n_fine: int, steps: int, dt: float, q0: torch.Tensor, v0: torch.Tensor) -> torch.Tensor:
    """Reference 1D heterogeneous nonlinear FPUT solid chain with Maxwell viscoelastic internal memory."""
    # Alternating stiff/soft heterogeneous inclusions (contrast 25x) + Maxwell viscoelastic memory (dz/dt = v - z / tau)
    k_lin = torch.where((torch.arange(n_fine - 1) // 4) % 2 == 0, 25.0, 1.0).double()
    k_nl = torch.where((torch.arange(n_fine - 1) // 4) % 2 == 0, 8.0, 0.5).double()
    damp = 0.04
    k_mem, tau = 0.8, 1.5
    decay = float(torch.exp(torch.tensor(-dt / tau, dtype=torch.float64)))
    q, v = q0.double().clone(), v0.double().clone()
    z_mem = torch.zeros_like(q)
    traj = [q.clone()]

    def accel(x: torch.Tensor, vel: torch.Tensor, zm: torch.Tensor) -> torch.Tensor:
        dq = x[1:] - x[:-1]
        f_e = (k_lin + k_nl * dq * dq) * dq
        g = torch.zeros_like(x)
        g[1:] += f_e
        g[:-1] -= f_e
        g[0] += 5.0 * x[0]
        g[-1] += 5.0 * x[-1]
        return -g - damp * vel - k_mem * zm

    # Velocity-Verlet with exact exponential Maxwell internal-strain update
    a = accel(q, v, z_mem)
    for _ in range(steps):
        v_half = v + 0.5 * dt * a
        q = q + dt * v_half
        z_mem = z_mem * decay + v_half * (tau * (1.0 - decay))
        a_new = accel(q, v_half, z_mem)
        v = v_half + 0.5 * dt * a_new
        a = accel(q, v, z_mem)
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

    def fit(cfg: MoriZwanzigConfig, lock_memory: bool, steps_opt: int = 110, lr: float = 3e-2) -> MoriZwanzigClosure:
        torch.manual_seed(0)
        m = MoriZwanzigClosure(cfg, num_nodes=n_coarse).double()
        if lock_memory:
            with torch.no_grad():
                m.B_z.zero_()
                m.B_z_nbr.zero_()
            m.B_z.requires_grad_(False)
            m.B_z_nbr.requires_grad_(False)
        opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr)
        for step in range(steps_opt):
            opt.zero_grad(set_to_none=True)
            tr = trajs[step % len(trajs)]
            p0 = ((tr[1] - tr[0]) / dt) * block
            st = MoriZwanzigState(q=tr[0], p=p0, z=torch.zeros(n_coarse, cfg.internal_dim, dtype=torch.float64))
            qs = []
            for _ in range(80):
                st = m.step_passive(st, dt=dt, inv_mass=inv_m, fixed_point_iters=2)
                qs.append(st.q)
            pred = torch.stack(qs, dim=0)
            loss = (pred - tr[1:81]).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            opt.step()
        return m.eval()

    # Identical from-scratch training budget for memoryless 1-hop vs GEODE 0006 Mori-Zwanzig + 2-hop closure
    cfg_memless = MoriZwanzigConfig(state_dim=1, internal_dim=1, two_hop=False)
    m_base = fit(cfg_memless, lock_memory=True, steps_opt=110, lr=3e-2)

    cfg_mz = MoriZwanzigConfig(state_dim=1, internal_dim=4, two_hop=True)
    m_mz = fit(cfg_mz, lock_memory=False, steps_opt=110, lr=3e-2)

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


def test_symplectic_reservoir_curl_adjoint_and_reversible_casimir_conservation():
    """Track 3C (#891): self-adjoint 3D curl & < 1e-12 energy/Casimir conservation of reversible helical coupling."""
    from geode.closure import (
        SymplecticReservoirSgs,
        SymplecticReservoirState,
        build_periodic_grid_edges,
        discrete_curl_3d,
        discrete_divergence_3d,
        rollout_symplectic_sgs,
    )
    from geode.spec import SymplecticReservoirSgsConfig

    torch.manual_seed(0)
    grid = (6, 6, 6)
    n = 6 * 6 * 6
    h = 1.0 / 6.0
    edges_grid = build_periodic_grid_edges(*grid, h=h)

    a = torch.randn(n, 3, dtype=torch.float64)
    b = torch.randn(n, 3, dtype=torch.float64)
    ca_grid = discrete_curl_3d(a, grid_shape=grid, h=h)
    ca_graph = discrete_curl_3d(a, edges=edges_grid)
    cb_grid = discrete_curl_3d(b, grid_shape=grid, h=h)

    # Exact grid <-> graph parity, self-adjointness C^T == C, and div(curl(a)) == 0
    assert float((ca_grid - ca_graph).abs().max()) < 1e-13
    assert float(((ca_grid * b).sum() - (a * cb_grid).sum()).abs()) < 1e-12
    assert float(discrete_divergence_3d(ca_grid, grid, h=h).abs().max()) < 1e-13

    # Self-adjointness on an irregular non-grid 3D brick graph
    n_irr = 15
    src_irr = torch.tensor([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 2, 5, 8], dtype=torch.long)
    dst_irr = torch.tensor([1, 3, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 7, 11, 14], dtype=torch.long)
    raw_dirs = torch.randn(len(src_irr), 3, dtype=torch.float64)
    unit_dirs = raw_dirs / raw_dirs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    lens_irr = torch.rand(len(src_irr), dtype=torch.float64) * 0.5 + 0.25
    edges_irr = (src_irr, dst_irr, unit_dirs, lens_irr)
    ai = torch.randn(n_irr, 3, dtype=torch.float64)
    bi = torch.randn(n_irr, 3, dtype=torch.float64)
    cai = discrete_curl_3d(ai, edges=edges_irr)
    cbi = discrete_curl_3d(bi, edges=edges_irr)
    assert float(((cai * bi).sum() - (ai * cbi).sum()).abs()) < 1e-12

    # 1. Vorticity mode: curl(gamma (omega_bar x c_r r)) conserves Hamiltonian + vorticity Casimirs < 1e-12
    cfg_vort = SymplecticReservoirSgsConfig(
        gamma_helical=0.4,
        gamma_precession=0.25,
        reservoir_stiffness=1.3,
        reservoir_damping=0.0,
        eddy_viscosity=0.0,
        t_sgs_scale=0.0,
        field_mode="vorticity",
    )
    m_vort = SymplecticReservoirSgs(cfg_vort)
    omega0 = discrete_curl_3d(a, grid_shape=grid, h=h)
    r0 = torch.randn(n, 3, dtype=torch.float64) * 0.5
    e0 = torch.full((n,), 0.1, dtype=torch.float64)
    st0_v = SymplecticReservoirState(u=omega0, r_vorticity=r0, e_sgs=e0)
    with torch.no_grad():
        states_v, _ = rollout_symplectic_sgs(m_vort, st0_v, steps=50, dt=0.05, grid_shape=grid, h=h, reversible_only=True)
        e_init = float(m_vort.total_energy(st0_v))
        e_end = float(m_vort.total_energy(states_v[-1]))
        assert abs(e_end - e_init) / max(1.0, e_init) < 1e-12
        assert float((states_v[-1].u.sum(dim=0) - omega0.sum(dim=0)).abs().max()) < 1e-12
        assert float(discrete_divergence_3d(states_v[-1].u, grid, h=h).abs().max()) < 1e-12
        assert float((states_v[-1].e_sgs - e0).abs().max()) == 0.0

    # 2. Velocity mode on irregular 3D brick graph: conserves Hamiltonian < 1e-12 and leaves e_sgs invariant
    cfg_vel = SymplecticReservoirSgsConfig(
        gamma_helical=0.35,
        gamma_curl=0.25,
        gamma_precession=0.20,
        reservoir_stiffness=1.2,
        reservoir_damping=0.0,
        eddy_viscosity=0.0,
        t_sgs_scale=0.0,
        field_mode="velocity",
    )
    m_vel = SymplecticReservoirSgs(cfg_vel)
    st0_irr = SymplecticReservoirState(
        u=ai,
        r_vorticity=bi * 0.5,
        e_sgs=torch.full((n_irr,), 0.2, dtype=torch.float64),
    )
    with torch.no_grad():
        states_irr, _ = rollout_symplectic_sgs(m_vel, st0_irr, steps=50, dt=0.05, edges=edges_irr, reversible_only=True)
        e_i0 = float(m_vel.total_energy(st0_irr))
        e_i1 = float(m_vel.total_energy(states_irr[-1]))
        assert abs(e_i1 - e_i0) / max(1.0, e_i0) < 1e-12
        assert float((states_irr[-1].e_sgs - st0_irr.e_sgs).abs().max()) == 0.0


def test_symplectic_reservoir_fdt_zero_passivity_violations_and_determinism():
    """Track 3C (#891): 0 / 4000 passivity violations under deterministic-seed Parseval FDT noise & FDT equipartition."""
    from geode.closure import (
        SymplecticReservoirSgs,
        SymplecticReservoirState,
        deterministic_parseval_noise,
        rollout_symplectic_sgs,
    )
    from geode.spec import SymplecticReservoirSgsConfig

    # 1. Deterministic Parseval noise: zero mean, exact reproducibility
    xi1 = deterministic_parseval_noise(128, seed=17, step_idx=5, zero_mean_parseval=True)
    xi2 = deterministic_parseval_noise(128, seed=17, step_idx=5, zero_mean_parseval=True)
    assert torch.equal(xi1, xi2)
    assert float(xi1.mean(dim=0).abs().max()) < 1e-14

    # 2. 4,000-step Stochastic GENERIC rollout: 0 / 4,000 passivity or non-negativity violations
    torch.manual_seed(3)
    grid = (4, 4, 4)
    n = 64
    h = 1.0 / 4.0
    cfg = SymplecticReservoirSgsConfig(
        gamma_helical=0.30,
        gamma_curl=0.20,
        gamma_precession=0.15,
        reservoir_stiffness=1.0,
        reservoir_damping=0.5,
        eddy_viscosity=0.015,
        t_sgs_scale=0.8,
        t_omega_gain=0.6,
        field_mode="velocity",
    )
    model = SymplecticReservoirSgs(cfg)
    st0 = SymplecticReservoirState(
        u=torch.randn(n, 3, dtype=torch.float64) * 1.2,
        r_vorticity=torch.randn(n, 3, dtype=torch.float64) * 0.4,
        e_sgs=torch.full((n,), 0.25, dtype=torch.float64),
    )
    with torch.no_grad():
        states_a, diags_a = rollout_symplectic_sgs(model, st0, steps=4000, dt=0.02, grid_shape=grid, h=h, seed=42)
        states_b, _ = rollout_symplectic_sgs(model, st0, steps=20, dt=0.02, grid_shape=grid, h=h, seed=42)

    violations = sum(1 for d in diags_a if (not d.passive) or (not d.bath_nonneg))
    assert violations == 0
    assert bool(torch.isfinite(states_a[-1].u).all())
    assert bool(torch.isfinite(states_a[-1].r_vorticity).all())
    assert float(states_a[-1].e_sgs.min()) >= 0.0
    # Deterministic seed gives bit-identical trajectory
    assert torch.allclose(states_a[20].u, states_b[20].u, atol=0.0, rtol=0.0)
    assert torch.allclose(states_a[20].r_vorticity, states_b[20].r_vorticity, atol=0.0, rtol=0.0)

    # 3. FDT equipartition check: Sigma Sigma^T = 2 T_sgs M_res => E[1/2 c_r ||r_i||^2] ~= 3/2 T_sgs in large bath
    cfg_eq = SymplecticReservoirSgsConfig(
        gamma_helical=0.0,
        gamma_curl=0.0,
        gamma_precession=0.0,
        reservoir_stiffness=1.5,
        reservoir_damping=1.0,
        eddy_viscosity=0.0,
        t_sgs_scale=0.0,
        t_sgs_floor=0.20,
        field_mode="velocity",
    )
    m_eq = SymplecticReservoirSgs(cfg_eq)
    st_eq = SymplecticReservoirState(
        u=torch.zeros((n, 3), dtype=torch.float64),
        r_vorticity=torch.zeros((n, 3), dtype=torch.float64),
        e_sgs=torch.full((n,), 50.0, dtype=torch.float64),  # large thermal bath -> negligible clamping
    )
    with torch.no_grad():
        st_list, eq_diags = rollout_symplectic_sgs(m_eq, st_eq, steps=400, dt=0.1, grid_shape=grid, h=h, seed=9)
    assert all(d.passive and d.bath_nonneg for d in eq_diags)
    mean_er = sum(d.reservoir_e_after / n for d in eq_diags[100:]) / 300.0
    target_equipartition = 1.5 * 0.20  # (3/2) * T_sgs
    assert abs(mean_er - target_equipartition) / target_equipartition < 0.15


def test_symplectic_reservoir_dynamic_backscatter_and_spectrum_vs_scalar_sgs():
    """Track 3C (#891): vector r_vorticity + Parseval FDT recovers dynamic backscatter & high-k spectrum vs scalar e_sgs."""
    from geode.closure import (
        SymplecticReservoirSgs,
        SymplecticReservoirState,
        isotropic_energy_spectrum_3d,
        rollout_symplectic_sgs,
    )
    from geode.spec import SymplecticReservoirSgsConfig

    torch.manual_seed(5)
    grid = (4, 4, 4)
    n = 64
    h = 1.0 / 4.0
    cfg = SymplecticReservoirSgsConfig(
        gamma_helical=0.30,
        gamma_curl=0.20,
        gamma_precession=0.15,
        reservoir_stiffness=1.0,
        reservoir_damping=0.5,
        eddy_viscosity=0.015,
        t_sgs_scale=0.8,
        t_omega_gain=0.6,
        field_mode="velocity",
    )
    model = SymplecticReservoirSgs(cfg)
    st0 = SymplecticReservoirState(
        u=torch.randn(n, 3, dtype=torch.float64) * 1.2,
        r_vorticity=torch.randn(n, 3, dtype=torch.float64) * 0.4,
        e_sgs=torch.full((n,), 0.25, dtype=torch.float64),
    )

    with torch.no_grad():
        states_symp, diags_symp = rollout_symplectic_sgs(model, st0, steps=300, dt=0.02, grid_shape=grid, h=h, seed=42)
        cur_s = st0
        diags_s = []
        for _ in range(300):
            cur_s, ds = model.step_scalar_only_baseline(cur_s, dt=0.02, grid_shape=grid, h=h)
            diags_s.append(ds)

    assert all(d.passive and d.bath_nonneg for d in diags_symp)
    assert all(d.passive and d.bath_nonneg for d in diags_s)

    bs_symp = torch.tensor([d.backscatter_transfer for d in diags_symp], dtype=torch.float64)
    bs_scalar = torch.tensor([d.backscatter_transfer for d in diags_s], dtype=torch.float64)
    # Vector symplectic reservoir exhibits genuine bidirectional backscatter & much higher dynamic variance
    assert int((bs_symp > 0.0).sum()) > 10 and int((bs_symp < 0.0).sum()) > 10
    assert float(bs_symp.std()) >= 5.0 * float(bs_scalar.std())

    # Preserves inertial/high-wavenumber spectral energy (shells k >= 2) far better than scalar e_sgs alone
    spec_symp = isotropic_energy_spectrum_3d(states_symp[-1].u, grid)
    spec_scalar = isotropic_energy_spectrum_3d(cur_s.u, grid)
    assert float(spec_symp[2:].sum()) >= 10.0 * float(spec_scalar[2:].sum())


def test_symplectic_reservoir_differentiable_learning_of_t_sgs_and_gamma():
    """Track 3C (#891): smooth gradient flow & data-driven learning of non-equilibrium T_sgs and helical gamma."""
    from geode.closure import (
        SymplecticReservoirSgs,
        SymplecticReservoirState,
        backscatter_spectral_loss,
        rollout_symplectic_sgs,
    )
    from geode.spec import SymplecticReservoirSgsConfig

    torch.manual_seed(11)
    grid = (4, 4, 4)
    n = 64
    h = 1.0 / 4.0

    # Generate teacher trajectory with target (gamma_helical, gamma_curl, t_sgs_scale)
    cfg_teacher = SymplecticReservoirSgsConfig(
        gamma_helical=0.45,
        gamma_curl=0.30,
        gamma_precession=0.15,
        reservoir_damping=0.4,
        eddy_viscosity=0.015,
        t_sgs_scale=0.90,
        t_omega_gain=0.80,
        field_mode="velocity",
    )
    teacher = SymplecticReservoirSgs(cfg_teacher)
    st0 = SymplecticReservoirState(
        u=torch.randn(n, 3, dtype=torch.float64),
        r_vorticity=torch.randn(n, 3, dtype=torch.float64) * 0.5,
        e_sgs=torch.full((n,), 0.30, dtype=torch.float64),
    )
    with torch.no_grad():
        t_states, _ = rollout_symplectic_sgs(teacher, st0, steps=6, dt=0.02, grid_shape=grid, h=h, seed=7)
        target_u = torch.stack([s.u for s in t_states[1:]], dim=0)
        target_ke = torch.stack([0.5 * (s.u * s.u).sum() for s in t_states], dim=0)
        target_bs = target_ke[1:] - target_ke[:-1]

    # Student starts with mismatched gamma & T_sgs parameters
    cfg_student = SymplecticReservoirSgsConfig(
        gamma_helical=0.10,
        gamma_curl=0.05,
        gamma_precession=0.05,
        reservoir_damping=0.4,
        eddy_viscosity=0.015,
        t_sgs_scale=0.20,
        t_omega_gain=0.15,
        field_mode="velocity",
    )
    student = SymplecticReservoirSgs(cfg_student)
    opt = torch.optim.Adam(student.parameters(), lr=5e-2)

    losses: list[float] = []
    for step in range(18):
        opt.zero_grad(set_to_none=True)
        cur = st0
        pred_list = []
        ke_list = [0.5 * (st0.u * st0.u).sum()]
        for _ in range(6):
            cur, _ = student.step_stochastic_generic(cur, dt=0.02, grid_shape=grid, h=h, seed=7)
            pred_list.append(cur.u)
            ke_list.append(0.5 * (cur.u * cur.u).sum())
        pred_u = torch.stack(pred_list, dim=0)
        ke_seq = torch.stack(ke_list, dim=0)
        pred_bs = ke_seq[1:] - ke_seq[:-1]
        loss = backscatter_spectral_loss(
            pred_u,
            target_u,
            grid_shape=grid,
            pred_backscatter=pred_bs,
            target_backscatter=target_bs,
        )
        loss.backward()
        if step == 0:
            # Every learnable parameter (including gamma_helical, gamma_curl, raw_t_sgs_scale, raw_t_omega_gain) gets finite non-zero grad
            for name, p in student.named_parameters():
                assert p.grad is not None and bool(torch.isfinite(p.grad).all()), f"Missing/non-finite grad for {name}"
                assert float(p.grad.abs().max()) > 0.0, f"Zero grad for {name}"
        opt.step()
        losses.append(float(loss.detach()))

    assert losses[-1] < 0.5 * losses[0]
    # Verify learned student remains strictly passive over an unseen rollout
    with torch.no_grad():
        _, post_diags = rollout_symplectic_sgs(student, st0, steps=100, dt=0.02, grid_shape=grid, h=h, seed=99)
    assert all(d.passive and d.bath_nonneg for d in post_diags)

