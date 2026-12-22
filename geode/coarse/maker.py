"""GEODE 0005: reads what a body is made of, once, and writes the energy its coarse cells should carry.

0004 learned to solve a given system sooner. 0005 learns which smaller system to solve instead: the energies it writes
make a coarse mesh move as the fine one would. It is not run again while the body moves, so a larger model costs a
simulation nothing per step, and what it writes is an energy, so forces, stiffness and gradients all follow from it.

There are two editions, alike in everything but size and the amount they learn from:

    research   small and quick, the one ideas and benchmarks are tried on
    scaled     the same thing grown, to be used
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as nnf
from torch import Tensor

from geode.coarse.classical import split_stiffness
from geode.coarse.elements import Energy, strain_pairs
from geode.kmdl import verify_and_read_kmdl, write_kmdl
from geode.spec import GEODE_NONCOMMERCIAL_LICENSE

COARSE_GENERATION = "0005"
FAR = 3.0  # the furthest any output goes; a modulus is within e^FAR, some twenty times, of what theory says
SOFT = 4.0  # how far below zero the strengths of the ridges start: an untaught maker says what theory says


@dataclass(frozen=True)
class CoarseConfig:
    edition: str = "research"
    dim: int = 3
    block: int = 4  # fine cells along each axis of a coarse one, a power of two
    width: int = 40
    depth: int = 2  # rounds of looking at the coarse cells next door
    ridges: int = 6

    @classmethod
    def research(cls, dim: int = 3, block: int = 4) -> "CoarseConfig":
        return cls("research", dim, block)

    @classmethod
    def scaled(cls, dim: int = 3, block: int = 4) -> "CoarseConfig":
        return cls("scaled", dim, block, width=128, depth=4)

    def to_dict(self) -> dict:
        return asdict(self) | {"generation": COARSE_GENERATION}


def _directions(dim: int, count: int) -> Tensor:
    """Directions spread evenly over the half circle, or over the half sphere by the golden angle."""
    k = torch.arange(count, dtype=torch.float64)
    if dim == 2:
        return torch.stack([torch.cos(k * math.pi / count), torch.sin(k * math.pi / count)], 1)
    z, turn = (k + 0.5) / count, k * math.pi * (3 - math.sqrt(5))
    r = torch.sqrt(1 - z * z)
    return torch.stack([r * torch.cos(turn), r * torch.sin(turn), z], 1)


class CoarseMaker(nn.Module):
    def __init__(self, cfg: CoarseConfig):
        super().__init__()
        if cfg.block < 2 or cfg.block & (cfg.block - 1):
            raise ValueError(f"block must be a power of two, not {cfg.block}")
        self.cfg = cfg
        conv = {2: nn.Conv2d, 3: nn.Conv3d}[cfg.dim]
        pairs, w = strain_pairs(cfg.dim), cfg.width
        self.points, self.strains = 2**cfg.dim, len(pairs)
        self.sizes = [2, self.strains, self.strains * (self.strains - 1) // 2, cfg.ridges, cfg.ridges * self.strains]
        self.stem = conv(4, w, 3, padding=1)
        self.down = nn.ModuleList(conv(w, w, 4, stride=2, padding=1) for _ in range(int(math.log2(cfg.block))))
        self.near = nn.ModuleList(conv(w, w, 3, padding=1) for _ in range(cfg.depth))
        self.out = conv(w, self.points * sum(self.sizes), 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        n = _directions(cfg.dim, cfg.ridges)
        self.register_buffer("ridge0", 4 * torch.stack([n[:, a] * n[:, b] for a, b in pairs], 1), persistent=False)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def walls(self, free: Tensor) -> Tensor:
        """How much of each fine cell's corners is held, (body, *fine cells and `block` more on every side)."""
        cfg, dtype = self.cfg, self.stem.weight.dtype
        held = 1 - free.to(dtype)[:, None]
        fine = tuple((n - 1) * cfg.block + 1 for n in free.shape[1:])
        between = nnf.interpolate(held, size=fine, mode={2: "bilinear", 3: "trilinear"}[cfg.dim], align_corners=True)
        every = nnf.pad((between > 0.999).to(dtype), (cfg.block,) * (2 * cfg.dim))  # held where all coarse nodes round it are
        return {2: nnf.avg_pool2d, 3: nnf.avg_pool3d}[cfg.dim](every, 2, stride=1)[:, 0]

    def forward(
        self, young: Tensor, poisson: Tensor, stiffness: Tensor, plain: Tensor, free: Tensor, shift: Tensor | float = 0.0
    ) -> Energy:
        """`young`, `poisson` (body, *fine cells); `stiffness` and its `plain` part, what theory says of each coarse cell;
        `free` (body, *coarse nodes), which of them may move: next to a wall a body gives less, next to nothing it gives more.

        `shift` moves the scale stiffness is read on, body by body; training uses it so that nothing hangs on it.
        """
        cfg, dtype = self.cfg, self.stem.weight.dtype
        log = torch.log(young).to(dtype)
        read = (log - log.flatten(1).mean(1).reshape((-1,) + (1,) * cfg.dim) + shift) / math.log(10.0)
        x = torch.stack([torch.ones_like(read), read, 5 * (poisson.to(dtype) - 0.3)], 1)
        x = nnf.pad(x, (cfg.block,) * (2 * cfg.dim))  # nothing at all lies beyond the body, save where it is held
        h = nnf.silu(self.stem(torch.cat([x, self.walls(free)[:, None]], 1)))
        for layer in self.down:
            h = nnf.silu(layer(h))
        for layer in self.near:
            h = h + nnf.silu(layer(h))
        out = self.out(h)[(slice(None), slice(None)) + (slice(1, -1),) * cfg.dim]
        out = out / torch.sqrt(1 + (out / FAR).square())  # without an end to it, one odd body can run off and never settle again
        out = out.flatten(2).transpose(1, 2).double().reshape(out.shape[0], -1, self.points, sum(self.sizes))
        iso, diag, off, amp, ridge = out.split(self.sizes, -1)

        mu, la, upper = split_stiffness(stiffness, plain, cfg.dim)
        turn = torch.zeros(out.shape[:-1] + (self.strains,) * 2, dtype=torch.float64, device=out.device)
        row, col = torch.triu_indices(self.strains, self.strains, 1, device=out.device)
        turn[..., row, col] = off
        turn = turn + torch.diag_embed(torch.exp(diag))
        scale = stiffness.diagonal(dim1=-2, dim2=-1).mean(-1)[:, :, None, None]
        return Energy(
            mu[..., None] * torch.exp(iso[..., 0]),
            la[..., None] * torch.exp(iso[..., 1]),
            turn @ upper[:, :, None],
            0.02 * scale * nnf.softplus(amp - SOFT),
            (self.ridge0 + 4 * ridge.reshape(ridge.shape[:-1] + (cfg.ridges, self.strains))) @ (upper[:, :, None] / scale[..., None].sqrt()),
        )


def save_maker(maker: CoarseMaker, path: str | Path, **notes) -> None:
    """Keep a maker as a .kmdl capsule, the one form its weights are kept in; `notes` are anything JSON can hold."""
    cfg = maker.cfg
    manifest = {
        "model_id": f"kerf.geode.{cfg.edition}",
        "version": COARSE_GENERATION,
        "family": "geode",
        "config": cfg.to_dict() | {"notes": notes},
        "metadata": {
            "family": "GEODE",
            "generation": COARSE_GENERATION,
            "license": GEODE_NONCOMMERCIAL_LICENSE,
            "params": str(maker.num_parameters()),
            "writes": "the energy of coarse cells",
        },
    }
    write_kmdl(path, manifest, {k: v.detach().cpu().numpy().astype("float32") for k, v in maker.state_dict().items()})


def load_maker(path: str | Path, device: torch.device | str = "cpu") -> tuple[CoarseMaker, dict]:
    manifest, tensors, _ = verify_and_read_kmdl(path)
    if manifest["version"] != COARSE_GENERATION:
        raise ValueError(f"{path} is of generation {manifest['version']}, not {COARSE_GENERATION}")
    config = dict(manifest["config"])
    notes = config.pop("notes")
    del config["generation"]
    maker = CoarseMaker(CoarseConfig(**config)).to(device)
    maker.load_state_dict({k: torch.from_numpy(v) for k, v in tensors.items()})
    return maker, notes
