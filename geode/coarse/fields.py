"""One step of every physics GEODE covers, as the sparse positive system `K u = f` it comes down to, drawn at random."""

from __future__ import annotations

import dataclasses
import math
import random
from typing import Callable

import torch
from torch import Tensor

from geode import physics
from geode.math_utils import skew
from geode.spec import FIBER_DEFORMABLE, FIBER_RIGID_LIN, FIBER_SCALAR_FIELD

DOUBLE = torch.float64
HELD = 1e-3  # the least a motion may cost beside what its nodes cost alone: past buckling, or free to drift, it is held by so much


def _double(thing):
    if torch.is_tensor(thing):
        return thing.to(DOUBLE) if thing.is_floating_point() else thing
    if isinstance(thing, (list, tuple)):
        return type(thing)(_double(x) for x in thing)
    if dataclasses.is_dataclass(thing):
        own = [f.name for f in dataclasses.fields(thing) if f.init and not f.name.startswith("_")]
        return dataclasses.replace(thing, **{name: _double(getattr(thing, name)) for name in own})
    return thing


def _columns(apply: Callable[[Tensor], Tensor], rows: Tensor, columns: Tensor) -> Tensor:
    unit = torch.eye(len(columns), dtype=DOUBLE)[:, columns]
    return torch.stack([apply(unit[:, j].reshape(-1, 3)).reshape(-1)[rows] for j in range(unit.shape[1])], 1)


def _motions_and_nodes(scene, state, graph, lane: Tensor) -> tuple[Tensor, Tensor]:
    at = state.x if graph.node_pos is None else graph.node_pos.to(DOUBLE)
    kind, motions = scene.fiber_kind, torch.zeros(scene.num_nodes, 3, 7, dtype=DOUBLE)
    moves, scalar = (kind == FIBER_DEFORMABLE) | (kind == FIBER_RIGID_LIN), kind == FIBER_SCALAR_FIELD
    motions[moves, :, :3] = torch.eye(3, dtype=DOUBLE)
    motions[moves, :, 3:6] = -skew(at - at.mean(0))[moves]
    motions[~moves & ~scalar, :, 3:6] = torch.eye(3, dtype=DOUBLE)
    motions[scalar, 0, 6] = 1
    return motions.reshape(-1, 7)[lane], torch.arange(scene.num_nodes).repeat_interleave(3)[lane]


def _held(matrix: Tensor, node: Tensor) -> Tensor:
    """`matrix` made positive where it is not, by holding each node where it is just enough."""
    matrix, same = 0.5 * (matrix + matrix.T), node[:, None] == node[None]
    size, way = torch.linalg.eigh(matrix * same)
    size = size.abs().clamp_min(1e-9 * size.abs().max())
    lowest = float(torch.linalg.eigvalsh((way / size.sqrt()).T @ matrix @ (way / size.sqrt()))[0])
    return matrix if lowest >= HELD else matrix + (HELD - lowest) * ((way * size) @ way.T * same)


def step_of(made) -> tuple[Tensor, Tensor, Tensor]:
    """`(K, the free motions, the node of every unknown)` of a scene of `geode.physics`, for one step."""
    if isinstance(made, tuple):
        scene, state = made
        graph = scene.build_sheaf_graph(state)
        scene, state = _double(scene), _double(state)
        lane = scene.lane_mask(DOUBLE).reshape(-1) > 0
        matrix = _columns(scene.build_cached_hvp(state), lane, lane)
    else:  # one unknown field is a pressure: solved for the other, what is left is of the same kind
        graph, both = made.dual_graph, _double(made)
        scene, state, lane = both.dual_scene, both.dual_state, both.lane_p().reshape(-1) > 0
        moves = both.lane_u().reshape(-1) > 0
        across = _columns(both.apply_Bt, moves, lane)
        matrix = _columns(both.apply_C, lane, lane) + across.T @ torch.linalg.solve(_columns(both.apply_A, moves, moves), across)
    motions, node = _motions_and_nodes(scene, state, graph, lane)
    return _held(matrix, node), motions, node


def flowing(step: Tensor, force: Tensor) -> tuple[Tensor, Tensor]:
    """`A u = f` with a flow in it, as a positive system with the same answer: `A^T D^-1 A u = A^T D^-1 f`.

    What is carried by a flow gives as much as it takes, so `A = S + C` with `S` positive and `C = -C^T`: no energy has
    `A` for its second derivative. But the sum of an energy and its conjugate, which is least, and nought, at the answer, has
    `S + C^T S^-1 C` (Brezis, Ekeland and Nayroles). That is `A^T S^-1 A`; with the diagonal `D` for `S` it stays sparse.
    """
    own = step.diagonal()
    return step.T @ (step / own[:, None]), step.T @ (force / own[:, None])


def carried(n: int = 12, crossed: float = 2.0, spreading: float = 0.05, seed: int = 0) -> Tensor:
    """`A` for a step of something carried round an n x n torus by eddies, up to `crossed` cells of it, and spreading."""
    rng, at = torch.Generator().manual_seed(seed), torch.arange(n * n).view(n, n)
    x = torch.arange(n, dtype=DOUBLE) * 2 * math.pi / n
    y, x = torch.meshgrid(x, x, indexing="ij")
    stream = torch.zeros(n, n, dtype=DOUBLE)
    for a in range(3):
        for b in range(3):
            if a + b:
                size, turn = torch.rand(2, generator=rng, dtype=DOUBLE).tolist()
                stream += (size - 0.5) / (a * a + b * b) * torch.cos(a * x + b * y + 2 * math.pi * turn)
    # `stream` is at the cells' corners; what goes through a side is the difference of its ends, so as much leaves as enters.
    right = torch.roll(stream, (-1, -1), (0, 1)) - torch.roll(stream, -1, 1)
    up = torch.roll(stream, -1, 0) - torch.roll(stream, (-1, -1), (0, 1))
    most = float(torch.maximum(right.abs().max(), up.abs().max()))
    step = torch.eye(n * n, dtype=DOUBLE)
    for flow, axis in ((right, 1), (up, 0)):
        here, there, half = at.reshape(-1), torch.roll(at, -1, axis).reshape(-1), 0.5 * crossed / most * flow.reshape(-1)
        step[here, there] += half - spreading
        step[there, here] += -half - spreading
        step[here, here] += spreading
        step[there, there] += spreading
    return step


def _flow(n: int, crossed: float, spreading: float, seed: int) -> tuple[Tensor, Tensor, Tensor]:
    step = carried(n, crossed, spreading, seed)
    return _held(flowing(step, step)[0], torch.arange(n * n)), torch.ones(n * n, 1, dtype=DOUBLE), torch.arange(n * n)


def _log(rng: random.Random, low: float, high: float) -> float:
    return math.exp(rng.uniform(math.log(low), math.log(high)))


def _sizes(rng: random.Random, low: int, high: int) -> dict:
    return {k: rng.randint(low, high) for k in ("nx", "ny", "nz")}


# What is drawn for each field: how large, of what, and how unlike its parts are.
FIELDS: dict[str, Callable[[random.Random], object]] = {
    "cloth": lambda r: physics.make_cloth_scene(grid_n=r.randint(4, 8), stiffness_mu=_log(r, 20, 2000), stiffness_lam=_log(r, 50, 5000), bending_k=_log(r, 0.002, 0.2), stiffness_contrast=_log(r, 1, 100)),
    "layered cloth": lambda r: physics.make_cloth_scene(grid_n=r.randint(4, 6), layers=2, stiffness_mu=_log(r, 20, 500), stiffness_lam=_log(r, 50, 1500), bending_k=_log(r, 0.005, 0.1)),
    "shells": lambda r: physics.make_kirchhoff_bending_shell_scene(grid_n=r.randint(5, 8), stiffness_mu=_log(r, 200, 20000), stiffness_lam=_log(r, 600, 60000), bending_k=_log(r, 0.5, 50), stiffness_contrast=_log(r, 1, 100)),
    "solids": lambda r: physics.make_tet_softbody_scene(nx=r.randint(3, 5), ny=2, nz=r.randint(1, 2), mu=_log(r, 50, 5000), lam=_log(r, 150, 15000), stiffness_contrast=_log(r, 1, 1e5), mass_contrast=_log(r, 1, 1e4), seed=r.randrange(10**6)),
    "bending bars": lambda r: physics.make_3d_bending_bar_scene(nx=r.randint(4, 8), ny=2, nz=2, mu=_log(r, 5e3, 5e5), lam=_log(r, 1.5e4, 1.5e6)),
    "plastic flow": lambda r: physics.make_mpm_elastoplastic_grid_scene(nx=r.randint(3, 4), ny=3, nz=r.randint(2, 4), contrast=_log(r, 10, 1e5), mu_base=_log(r, 50, 5000), seed=r.randrange(10**6)),
    "rods": lambda r: physics.make_cosserat_rod_scene(num_pts=r.randint(8, 30), length=r.uniform(0.6, 3), k_stretch=_log(r, 50, 5000), k_bend=_log(r, 0.1, 20), k_twist=_log(r, 0.1, 10)),
    "rigid bodies": lambda r: physics.make_rigid_stack_and_fracture_scene(num_blocks=r.randint(4, 24), mass_ratio=_log(r, 1, 1000), glue_k=_log(r, 1e3, 1e6)),
    "cloth on bodies": lambda r: physics.make_coupled_multiphysics_scene(cloth_n=r.randint(4, 8), rigid_mass=_log(r, 1, 500), port_k=_log(r, 100, 5e4)),
    "particle fluids": lambda r: physics.make_fluid_buoyancy_scene(nx=r.randint(3, 4), ny=r.randint(3, 4), nz=r.randint(3, 4), fluid_kappa=_log(r, 1000, 5e4), fluid_visc=_log(r, 0.005, 0.5), rigid_mass=_log(r, 0.2, 50)),
    "pressure": lambda r: physics.make_multiphase_variable_density_scene(**_sizes(r, 4, 6), rho_heavy=_log(r, 2, 5000), open_top=r.random() < 0.5, seed=r.randrange(10**6)),
    "water and solids": lambda r: physics.make_coarse_brick_fluid_fsi_scene(**_sizes(r, 4, 5), density_contrast=_log(r, 5, 5000), fsi_k=_log(r, 50, 5000), seed=r.randrange(10**6)),
    "water as one with solids": lambda r: physics.make_monolithic_fsi_saddle_scene(**_sizes(r, 4, 5), plate_n=3, rho_fluid=_log(r, 1, 500), density_contrast=_log(r, 5, 1000), seed=r.randrange(10**6)),
    "flow": lambda r: (r.randint(8, 14), _log(r, 0.5, 5), _log(r, 0.002, 0.3), r.randrange(10**6)),
    "sound and solids": lambda r: physics.make_vibro_acoustic_scene(**_sizes(r, 4, 5), acoustic_mass=_log(r, 2, 300), coupling_k=_log(r, 40, 4000), seed=r.randrange(10**6)),
    "sound in rooms": lambda r: physics.make_multiroom_acoustic_diffusion_scene(nx=r.randint(6, 9), ny=r.randint(3, 5), nz=r.randint(3, 5), wall_transmission=_log(r, 1e-4, 0.1), air_absorption=_log(r, 0.002, 0.1), laplace_pole_s=r.choice((0.0, _log(r, 0.1, 10))), seed=r.randrange(10**6)),
    "light in clouds": lambda r: physics.make_radiative_vef_cloud_scene(**_sizes(r, 4, 6), optical_contrast=_log(r, 10, 1e6), albedo=r.uniform(0.8, 0.999), eddington_chi=r.uniform(0.4, 0.85), clumping_beta=r.uniform(0, 1.5), seed=r.randrange(10**6)),
    "light under surfaces": lambda r: physics.make_mesh_sss_scene(nu=r.randint(8, 16), nv=r.randint(6, 11), mfp_base=_log(r, 0.03, 0.6), mfp_contrast=_log(r, 1, 100), aspect_stretch=r.uniform(1, 5), seed=r.randrange(10**6)),
    "light between surfaces": lambda r: physics.make_surface_radiosity_dsa_scene(grid_n=r.randint(4, 6), albedo_lit=r.uniform(0.5, 0.95), albedo_dark=r.uniform(0.3, 0.9), seed=r.randrange(10**6)),
    "light through ports": lambda r: physics.make_cayley_dirac_hybrid_port_scene(nx=r.randint(6, 9), ny=r.randint(3, 5), nz=r.randint(3, 5), cloud_sigma_t=_log(r, 2, 200), cloud_albedo=r.uniform(0.7, 0.995), portal_trans=r.uniform(0.2, 0.9), seed=r.randrange(10**6)),
    "light and matter": lambda r: physics.make_rhd_p1_vef_saddle_scene(**_sizes(r, 4, 5), optical_contrast=_log(r, 10, 1e5), albedo=r.uniform(0.8, 0.998), seed=r.randrange(10**6)),
}  # fmt: skip


def draw(field: str, seed: int) -> tuple[Tensor, Tensor, Tensor]:
    """One step of `field` drawn at random: `(K, the free motions, the node of every unknown)`, dense, in double precision."""
    made = FIELDS[field](random.Random(f"{field}/{seed}"))
    return _flow(*made) if field == "flow" else step_of(made)
