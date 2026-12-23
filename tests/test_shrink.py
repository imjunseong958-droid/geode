"""One rule for every physics GEODE covers: the small system answers as the large one does on average."""

import pytest
import torch

from geode.benchmarks import build_commercial_suite
from geode.coarse.fields import carried, flowing, step_of
from geode.coarse.shrink import ladder, shrink, softest, tied_groups
from geode.physics import make_monolithic_fsi_saddle_scene, make_rhd_p1_vef_saddle_scene

DOUBLE = torch.float64
SCENES = dict(build_commercial_suite())
LOADED = {"FSI, 10 times as heavy": 10.0, "FSI, 100 times as heavy": 100.0, "light and matter": None}


def _system(name):
    if name in SCENES:
        return step_of(SCENES[name])
    size, ratio = dict(nx=4, ny=4, nz=4), LOADED[name]
    return step_of(make_rhd_p1_vef_saddle_scene(**size, optical_contrast=1e4, albedo=0.99) if ratio is None
                   else make_monolithic_fsi_saddle_scene(**size, plate_n=3, rho_fluid=ratio, rho_solid=1.0))  # fmt: skip


@pytest.mark.parametrize("name", [*SCENES, *LOADED])
def test_the_small_system_answers_as_the_large_one_does_on_average(name):
    matrix, motions, node = _system(name)
    torch.manual_seed(0)
    cheap = softest(matrix.to_sparse_coo(), motions, node)
    force = matrix.diagonal().sqrt()[:, None] * torch.randn(len(matrix), 2, dtype=DOUBLE)
    true = torch.linalg.solve(matrix, force)
    exact_small, off, spread_off = None, [], []
    for layers, reach in ((0, 2), (4, 2), (60, None)):
        made = shrink(matrix.to_sparse_coo(), motions, node, layers, reach=reach, cheap=cheap)
        unit = made.mean(made.spread.to_dense())
        assert torch.allclose(unit, torch.eye(len(unit), dtype=DOUBLE), atol=1e-7)  # R P = 1 however few the layers
        if exact_small is None:
            exact = torch.linalg.inv(made.mean(torch.linalg.solve(matrix, _rows_t(made))))
            exact_small, ideal = 0.5 * (exact + exact.T), torch.linalg.solve(matrix, _rows_t(made)) @ exact
        coarse, fine = made.answer(force, layers)
        said, miss = made.off(force, fine), ((fine - true) * (matrix @ (fine - true))).sum(0).sqrt()
        if layers < 60:  # beyond that, what is left is rounding
            assert bool((said >= 0.999 * miss - 1e-9 * true.norm()).all() and (said <= (1.25 if layers else 2) * miss + 1e-9 * true.norm()).all())
        off.append(float((coarse - made.mean(true)).norm() / made.mean(true).norm()))
        miss = made.spread.to_dense() - ideal
        assert torch.allclose(made.small - exact_small, miss.T @ matrix @ miss, atol=1e-6 * float(exact_small.abs().max()))
        spread_off.append(float((miss * (matrix @ miss)).sum()))
    assert spread_off[0] + 1e-20 >= spread_off[1] >= spread_off[2] - 1e-9 * spread_off[0] - 1e-20
    assert off[1] < 0.03 and off[2] < 1e-3
    assert float((fine - true).norm() / true.norm()) < 1e-2


def _rows_t(made):
    """R^T, dense."""
    return made.weight @ made.motions.to_dense()


def test_a_system_that_costs_nothing_to_move_is_turned_away():
    with pytest.raises(ValueError, match="not positive"):
        shrink(torch.diag(torch.tensor([1.0, 0.0])).to_sparse_coo(), torch.ones(2, 1), torch.zeros(2, dtype=torch.long))


def test_what_is_tied_goes_together():
    stiff, soft = 100.0, 1.0
    chain = torch.zeros(6, 6, dtype=DOUBLE)
    for a, k in enumerate((stiff, soft, stiff, soft, stiff)):
        chain[a : a + 2, a : a + 2] += k * torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=DOUBLE)
    label = tied_groups((chain + 0.1 * torch.eye(6, dtype=DOUBLE)).to_sparse_coo(), torch.arange(6), rounds=1)
    assert label.tolist() == [0, 0, 1, 1, 2, 2]


@pytest.mark.parametrize("name", ["B9_3D_Bending_Bar_6DOF", "B11_CoarseBrick_Fluid_FSI", "B17_MultiRoom_Acoustic_Diff"])
def test_shrinking_over_and_over(name):
    matrix, motions, node = _system(name)
    cheap = softest(matrix.to_sparse_coo(), motions, node)
    torch.manual_seed(0)
    force = matrix.diagonal().sqrt()[:, None] * torch.randn(len(matrix), 4, dtype=DOUBLE)
    true, steps = torch.linalg.solve(matrix, force), ladder(matrix.to_sparse_coo(), motions, node, cheap=cheap)
    assert len(steps.steps[-1].small) <= 48
    top, fine = steps.answer(force)
    assert float((fine - true).norm() / true.norm()) < 0.02
    assert float((top - steps.mean(true)).norm() / steps.mean(true).norm()) < 0.02


@pytest.mark.parametrize("crossed", [0.5, 2.0, 4.0])
def test_what_a_flow_carries_is_of_the_same_kind(crossed):
    step = carried(12, crossed)
    ones = torch.ones(len(step), dtype=DOUBLE)
    assert torch.allclose(step @ ones, ones) and torch.allclose(step.T @ ones, ones)  # nothing is made or lost
    torch.manual_seed(0)
    force = torch.randn(len(step), 4, dtype=DOUBLE)
    true = torch.linalg.solve(step, force)
    matrix, pushed = flowing(step, force)
    assert torch.allclose(torch.linalg.solve(matrix, pushed), true)
    made = shrink((0.5 * (matrix + matrix.T)).to_sparse_coo(), ones[:, None], torch.arange(len(step)), 4)
    assert float((made.answer(pushed)[0] - made.mean(true)).norm() / made.mean(true).norm()) < 0.02
