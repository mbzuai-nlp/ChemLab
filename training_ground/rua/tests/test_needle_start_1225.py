"""12-25: the needle steps before the start command reach the scene (labtask/assist.py, HOST2_NEEDLE_START).  No simulator: the port is a fake."""
import types

import pytest

from rua.host2.labtask import assist as AS
from rua.host2.labtask import told as TD

FIT = {"robot_verb": "fit-needle", "args": ["syringe_10ml_1", "--needle", "prep_needles_120mm"]}
OFF = {"robot_verb": "remove-needle", "args": ["syringe_10ml_1"]}
BLOCK = {"instrument": "ignite", "capability": "block.set", "arguments": {"opened": True}}
MIRROR = [{"calls": [BLOCK], "advance_s": 30.0, "after": 1}, {"calls": [FIT], "advance_s": 27.0, "after": 2}]


class Port:
    def __init__(self):
        self.log, self.Q, self.world = [], types.SimpleNamespace(submit=lambda job, timeout=None: job()), object()

    def _inner(self):
        return types.SimpleNamespace(world=self.world)

    def _person_step(self, inner, world, c):
        assert world is self.world
        self.log.append(("person", c["robot_verb"]))
        return {"robot_verb": c["robot_verb"], "needle": "n1"}


@pytest.fixture
def port(monkeypatch):
    p = Port()
    told = lambda port, world, calls, advance_s=0.0, tag="", own=None: (p.log.append(("told", [c.get("instrument") for c in calls], advance_s)), {"changed_any": False, "own": {}})[1]
    monkeypatch.setattr(TD, "mirror_into", told)
    monkeypatch.setattr(TD, "on", lambda: True)
    monkeypatch.setattr(AS, "apply", lambda port, specs, **k: (p.log.append(("placed", len(specs))), {"done": True})[1])
    monkeypatch.setenv("HOST2_NEEDLE_STEP", "1")
    return p


def test_off_as_before(port, monkeypatch):
    monkeypatch.delenv("HOST2_NEEDLE_START", raising=False)
    out = AS.assist(port, [{"k": 1}, {"k": 2}], mirror=MIRROR)
    assert port.log == [("told", ["ignite"], 30.0), ("told", [None], 27.0), ("placed", 2)] and "person_steps" not in out


def test_on_the_needle_goes_on_once_everything_stands(port, monkeypatch):
    monkeypatch.setenv("HOST2_NEEDLE_START", "1")
    out = AS.assist(port, [{"k": 1}, {"k": 2}], mirror=MIRROR)
    assert port.log == [("told", ["ignite"], 30.0), ("told", [], 27.0), ("placed", 2), ("person", "fit-needle")]          # the lab time of that stretch still passes
    assert out["person_steps"] == [{"robot_verb": "fit-needle", "needle": "n1"}] and MIRROR[1]["calls"] == [FIT]


def test_on_and_off_again_in_order(port, monkeypatch):
    monkeypatch.setenv("HOST2_NEEDLE_START", "1")
    AS.assist(port, [{"k": 1}], mirror=MIRROR + [{"calls": [OFF], "advance_s": 85.0, "after": 3}])
    assert port.log[-2:] == [("person", "fit-needle"), ("person", "remove-needle")]


def test_nothing_without_the_needle_step(port, monkeypatch):
    monkeypatch.setenv("HOST2_NEEDLE_START", "1")
    monkeypatch.setenv("HOST2_NEEDLE_STEP", "0")
    assert "person_steps" not in AS.assist(port, [{"k": 1}], mirror=MIRROR)
