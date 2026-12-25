"""(HOST2_SPOON_BOWL, a proposal, default 0): the spoon keeps its powder with the bowl up and lets it fall turned over."""
import math
from types import SimpleNamespace as NS

import pytest

from rua.skills.scrape import bowl as B


def rot(axis, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return {"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]]}[axis]


class Tool:
    """the scene's tool episode as far as the rule reads it: the place is always right, the events and counts are tool_rua's"""
    verb, error, name = "scrape", None, "tool_spatula_bench"

    def __init__(self):
        self.loaded, self.done_strokes, self.spilled, self.events, self.at, self.R = False, 0, 0, [], (0.0, 0.0, 0.1), rot("y", 90.0)
        self.tool, self.inner = NS(second_local=(0.0, 0.0, 1.0)), NS(_tool_pose=lambda n: ((0, 0, 0), self.R))
        self.T = NS(interior=lambda t: NS(mouth_r=lambda: 0.02))
        self.plans = [0]
        self.ph = {"draw": NS(holder=NS(type_id="a", base_w=(0.0, 0.0, 0.0))), "release": NS(holder=NS(type_id="b", base_w=(0.3, 0.0, 0.0)))}

    def phase(self, k, which):
        return self.ph[which]

    def tool_now(self):
        return None, self.at, None, None

    def actuate(self, action):
        ev = {"event": action, "loaded_before": self.loaded, "effect": ""}
        if action == "draw":
            self.loaded, ev["effect"] = True, "loaded"
        elif not self.loaded:
            ev["effect"] = "not loaded: nothing"
        else:
            self.loaded, self.done_strokes, ev["effect"] = False, self.done_strokes + 1, "delivered"
        self.events.append(ev)

    def do(self, action):
        with B.tips_out(self, action):
            self.actuate(action)


@pytest.fixture
def lit(monkeypatch):
    monkeypatch.setenv(B.ENV, "1")


def test_the_angle():
    z = (0.0, 0.0, 1.0)
    assert B.off_up(rot("x", 0), z) == pytest.approx(0) and B.off_up(rot("y", 90), z) == pytest.approx(90) and B.off_up(rot("x", 180), z) == pytest.approx(180)
    assert B.off_up(rot("y", 36), z) == pytest.approx(36)                               # the rod leaned 54 deg from hanging, bowl up


def test_the_paid_way_of_today_loses_the_powder(lit):
    t = Tool(); w = B.watch(t); t.do("draw"); w.sample()
    assert t.loaded and not t.spilled                                                     # in the vessel's mouth nothing is asked
    t.at = (0.15, 0.0, 0.2); w.sample()                                                   # hanging straight down between the vessels
    assert not t.loaded and t.spilled == 1 and "lost" in t.events[-1]["effect"]
    w.sample()
    assert t.spilled == 1


def test_carried_bowl_up_and_turned_over_it_is_delivered(lit):
    t = Tool(); w = B.watch(t); t.do("draw"); t.R = rot("y", 36.0); t.at = (0.15, 0.0, 0.2); w.sample()
    assert t.loaded and w.worst == pytest.approx(36.0)
    t.at = (0.3, 0.0, 0.2); w.sample(); t.do("release")                                   # over the mouth, the bowl still up: nothing falls, no fault
    assert t.loaded and t.done_strokes == 0 and t.spilled == 0 and "nothing fell" in t.events[-1]["effect"] and t.events[-1]["loaded_before"]
    t.R = rot("y", 120.0); w.sample(); t.do("release")
    assert not t.loaded and t.done_strokes == 1 and t.spilled == 0


def test_off_or_another_tool_nothing_changes(monkeypatch, lit):
    p = Tool(); p.verb = "pipette"
    assert B.watch(p) is None
    p.do("draw"); p.do("release")
    assert p.done_strokes == 1
    monkeypatch.setenv(B.ENV, "0")
    t = Tool(); assert B.watch(t) is None
    t.do("draw"); t.do("release")
    assert t.done_strokes == 1 and t.events[-1]["effect"] == "delivered"


def test_a_failed_reading_does_not_end_the_step(lit):
    t = Tool(); w = B.watch(t); t.do("draw"); t.at = None; w.sample()
    assert t.loaded and w.error


def test_where_it_is_hooked_in():
    """the actuate, the step's start, the first message and the host's start script; nothing of it runs at 0"""
    import inspect
    from pathlib import Path

    root = Path(B.__file__).resolve().parents[2]
    assert 'BW.tips_out(tu, a["action"])' in (root / "host2" / "session.py").read_text()
    assert "BW.watch(sess.tooluse)" in (root / "skills" / "scrape" / "scene.py").read_text()
    assert "L.append(BW.fact())" in (root / "skills" / "scrape" / "facts.py").read_text()
    assert "HOST2_SPOON_BOWL=${HOST2_SPOON_BOWL:-0}" in (root / "rl_lab" / "host_up.sh").read_text()
    assert "45 deg" in B.fact() and "90 deg" in B.fact() and inspect.isfunction(B.watch)
