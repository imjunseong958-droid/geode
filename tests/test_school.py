"""GEODE 0005 over every field: what it learns can only help, and it is taught, tested and kept as one."""

import json

import pytest
import torch

from geode.coarse.fields import FIELDS, draw
from geode.coarse.guide import Guide, GuideConfig, answers_off, energy_left, load_guide, make_task, together
from geode.coarse.school import SchoolConfig, page, run

SMALL = GuideConfig(width=8, rounds=1)


@pytest.fixture(scope="module")
def tasks():
    return {f: make_task(*draw(f, 3)).to("cpu", torch.float32) for f in FIELDS}


@pytest.mark.parametrize("field", FIELDS)
def test_the_rule_holds_in_every_field(tasks, field):
    batch = together([tasks[field]])
    for x in Guide(SMALL)(batch, 4, plain=True):
        assert float((batch.motions.mT @ x).abs().max()) < 1e-4  # no mean
        assert float(x[batch.row @ (batch.hops > 2).float() @ batch.column.mT > 0].abs().sum()) == 0  # nothing out of reach
    assert float(answers_off(batch, x)) < (0.15 if field == "rods" else 0.02)  # a rod as soft as this one asks for a longer reach


def test_with_nothing_learned_it_is_the_rule(tasks):
    batch, guide = together(list(tasks.values())), Guide(SMALL)
    rule, own = (energy_left(batch, guide(batch, 2, plain=p)[-1]) for p in (True, False))
    assert bool((own < 2 * rule + 1e-6).all())


def test_whatever_it_learned_the_energy_falls(tasks):
    torch.manual_seed(0)
    batch, guide = together(list(tasks.values())), Guide(SMALL)
    for p in guide.parameters():
        torch.nn.init.normal_(p, std=0.7)
    left = torch.stack([energy_left(batch, x) for x in [batch.start, *guide(batch, 5)]])
    assert bool((left[1:] <= left[:-1] * 1.001 + 1e-6).all())


def test_a_batch_is_as_each_alone(tasks):
    torch.manual_seed(0)
    guide = Guide(SMALL)
    torch.nn.init.normal_(guide.part[-1].weight, std=0.3)
    some = [tasks[f] for f in ("rods", "flow", "pressure", "cloth")]
    at_once = energy_left(together(some), guide(together(some), 2)[-1])
    alone = torch.cat([energy_left(together([t]), guide(together([t]), 2)[-1]) for t in some])
    assert torch.allclose(at_once, alone, rtol=2e-2, atol=1e-6)


def test_it_is_taught_tested_and_kept(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    report = run(SMALL, SchoolConfig(each=1, unseen=1, steps=3, batch=8), tmp_path / "out")
    assert set(report["fields"]) == set(FIELDS) and len(report["suite"]) == 20
    assert "pay" in page(report)
    json.loads((tmp_path / "out" / "geode0005_research.json").read_text())
    guide, notes = load_guide(tmp_path / "out" / "geode0005_research.kmdl")
    assert guide.cfg == SMALL and notes["fields"] == list(FIELDS)
