"""One rule for every physics GEODE covers: the small system answers as the large one does on average."""

import dataclasses

import pytest
import torch

from geode.benchmarks import build_commercial_suite
from geode.coarse.shrink import shrink
from geode.math_utils import skew
from geode.physics import make_monolithic_fsi_saddle_scene, make_rhd_p1_vef_saddle_scene
from geode.sheaf import build_amg_hierarchy
from geode.spec import FIBER_DEFORMABLE, FIBER_RIGID_LIN, FIBER_SCALAR_FIELD

DOUBLE = torch.float64
SCENES = dict(build_commercial_suite())
LOADED = {"FSI, 10 times as heavy": 10.0, "FSI, 100 times as heavy": 100.0, "light and matter": None}


def _double(thing):
    if torch.is_tensor(thing):
        return thing.to(DOUBLE) if thing.is_floating_point() else thing
    if isinstance(thing, (list, tuple)):
        return type(thing)(_double(x) for x in thing)
    if dataclasses.is_dataclass(thing):
        own = [f.name for f in dataclasses.fields(thing) if f.init and not f.name.startswith("_")]
        return dataclasses.replace(thing, **{name: _double(getattr(thing, name)) for name in own})
    return thing


def _columns(apply, rows, columns):
    unit = torch.eye(len(columns), dtype=DOUBLE)[:, columns]
    return torch.stack([apply(unit[:, j].reshape(-1, 3)).reshape(-1)[rows] for j in range(unit.shape[1])], 1)


def _motions_and_groups(scene, state, graph, lane):
    groups = build_amg_hierarchy(graph, use_native_6dof_gauge=False, min_coarse_nodes=2).levels[1].fine_to_coarse
    at = state.x if graph.node_pos is None else graph.node_pos.to(DOUBLE)
    kind, motions = scene.fiber_kind, torch.zeros(scene.num_nodes, 3, 7, dtype=DOUBLE)
    moves, scalar = (kind == FIBER_DEFORMABLE) | (kind == FIBER_RIGID_LIN), kind == FIBER_SCALAR_FIELD
    motions[moves, :, :3] = torch.eye(3, dtype=DOUBLE)
    motions[moves, :, 3:6] = -skew(at - at.mean(0))[moves]
    motions[~moves & ~scalar, :, 3:6] = torch.eye(3, dtype=DOUBLE)
    motions[scalar, 0, 6] = 1
    return motions.reshape(-1, 7)[lane], groups.repeat_interleave(3)[lane]


def _system(name):
    if name in SCENES:
        scene, state = SCENES[name]
        graph = scene.build_sheaf_graph(state)
        scene, state = _double(scene), _double(state)
        lane = scene.lane_mask(DOUBLE).reshape(-1) > 0
        matrix = _columns(scene.build_cached_hvp(state), lane, lane)
    else:  # one unknown field is a pressure: solved for the other, what is left is of the same kind
        size = dict(nx=4, ny=4, nz=4)
        ratio = LOADED[name]
        both = (make_rhd_p1_vef_saddle_scene(**size, optical_contrast=1e4, albedo=0.99) if ratio is None
                else make_monolithic_fsi_saddle_scene(**size, plate_n=3, rho_fluid=ratio, rho_solid=1.0))  # fmt: skip
        graph, both = both.dual_graph, _double(both)
        scene, state, lane = both.dual_scene, both.dual_state, both.lane_p().reshape(-1) > 0
        moves = both.lane_u().reshape(-1) > 0
        across = _columns(both.apply_Bt, moves, lane)
        matrix = _columns(both.apply_C, lane, lane) + across.T @ torch.linalg.solve(_columns(both.apply_A, moves, moves), across)
    values, vectors = torch.linalg.eigh(0.5 * (matrix + matrix.T))
    if float(values[0]) <= 1e-9 * float(values[-1]):  # past the point of buckling: taken by size, as Newton's method takes it
        matrix = (vectors * values.abs().clamp_min(1e-9 * values[-1])) @ vectors.T
    return 0.5 * (matrix + matrix.T), *_motions_and_groups(scene, state, graph, lane)


@pytest.mark.parametrize("name", [*SCENES, *LOADED])
def test_the_small_system_answers_as_the_large_one_does_on_average(name):
    matrix, motions, group = _system(name)
    torch.manual_seed(0)
    force = matrix.diagonal().sqrt()[:, None] * torch.randn(len(matrix), 2, dtype=DOUBLE)
    true = torch.linalg.solve(matrix, force)
    exact_small, off, spread_off = None, [], []
    for layers in (0, 4, 60):
        made = shrink(matrix.to_sparse_coo(), motions, group, layers)
        unit = made.mean(made.spread.to_dense())
        assert torch.allclose(unit, torch.eye(len(unit), dtype=DOUBLE), atol=1e-7)  # R P = 1 however few the layers
        if exact_small is None:
            exact = torch.linalg.inv(made.mean(torch.linalg.solve(matrix, _rows_t(made))))
            exact_small, ideal = 0.5 * (exact + exact.T), torch.linalg.solve(matrix, _rows_t(made)) @ exact
        coarse, fine = made.answer(force, layers)
        off.append(float((coarse - made.mean(true)).norm() / made.mean(true).norm()))
        miss = made.spread.to_dense() - ideal
        assert torch.allclose(made.small - exact_small, miss.T @ matrix @ miss, atol=1e-6 * float(exact_small.abs().max()))
        spread_off.append(float((miss * (matrix @ miss)).sum()))
    assert spread_off[0] >= spread_off[1] >= spread_off[2] - 1e-9 * spread_off[0]
    assert off[1] < max(0.8 * off[0], 1e-6) and off[2] < 1e-3
    assert float((fine - true).norm() / true.norm()) < 1e-2


def _rows_t(made):
    """R^T, dense."""
    return made.weight[:, None] * made.motions.to_dense()


def test_a_system_that_costs_nothing_to_move_is_turned_away():
    with pytest.raises(ValueError, match="not positive"):
        shrink(torch.diag(torch.tensor([1.0, 0.0])).to_sparse_coo(), torch.ones(2, 1), torch.zeros(2, dtype=torch.long))
