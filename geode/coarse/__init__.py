"""GEODE 0005: a coarse mesh taught to move as a fine one would.

    elements   box meshes in the plane and in space, and the energy their cells can carry
    solve      the settled shape of a batch of bodies, and gradients through it
    shrink     the exact small system for any physics, not only blocks of solid (docs/geode0005_theory.md)
    contact    cloth and solids that touch, themselves too, held apart by the same small system
    classical  what theory alone gives a coarse cell
    maker      the model, in its two editions: `research` and `scaled`
    truth      bodies and their fine simulations, which are all it learns from
    train      teaching, on one GPU or several
    bench      shapes, meshes' worth, motion and aim, against theory and the truth
    gauge      how busy each GPU was, and in what

`python -m geode.coarse --edition research` simulates, teaches, tests and reports; `python -m geode.coarse.school` does so for
every field GEODE covers, by the rule in `shrink`.
"""

from geode.coarse.maker import COARSE_GENERATION, CoarseConfig, CoarseMaker, load_maker, save_maker
from geode.coarse.train import TrainConfig, run
from geode.coarse.truth import FAMILIES, Bodies, gather_bodies

__all__ = [
    "COARSE_GENERATION",
    "FAMILIES",
    "Bodies",
    "CoarseConfig",
    "CoarseMaker",
    "TrainConfig",
    "gather_bodies",
    "load_maker",
    "run",
    "save_maker",
]
