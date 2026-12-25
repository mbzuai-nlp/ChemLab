"""the reach line of a cap counts only the ways of holding the hand in which thumb and finger meet the cap's side (HOST2_REACH_GRIP, default 0; _levels.grip_kinds, _facts.reach_line)."""
import json
from pathlib import Path

import pytest

from rua.host2 import session as SS
from rua.skills import _facts as F
from rua.skills import _levels as LV


@pytest.fixture
def body(monkeypatch):
    tab = json.loads((Path(SS.__file__).resolve().parents[1] / "bodies" / "unitree_g1d_dex3" / "reach_table.json").read_text())
    from rua.bodies.unitree_g1d_dex3 import closing as CL
    for n, v in (("reach_table", lambda s: tab), ("at", lambda s, p: list(p)), ("front_x", lambda s: 0.28), ("grip_point", lambda s: [-0.0145, 0.0, -0.0708]), ("closing", lambda s: CL)):
        monkeypatch.setattr(F, n, v)
    return CL


def scene(monkeypatch, lo, hi, wide, under, on=True):
    k = dict(key=None, lo=lo, hi=hi, wide=wide, rim=None, on=on, level=lambda d: under)
    monkeypatch.setattr(LV, "_scene", lambda s, d: k)
    return k


P = [0.60, 0.10, 0.94]


def test_a_small_cap_the_palm_sideways_does_not_hold(body, monkeypatch):
    k = scene(monkeypatch, 0.930, 0.937, 0.012, 0.905)                           # a 2 ml vial's cap, the bench 25 mm under it
    words = [w for w, _g in LV.ways(body, k)[0]]
    assert words and not any("palm left or right" in w for w in words)           # the line under it: "At no height: fingers forward, palm left or right"
    monkeypatch.setenv("HOST2_REACH_GRIP", "1")
    ways = LV.grip_kinds(None, {})
    assert "side" not in ways and "palm_down" in ways
    s = F.reach_line(None, P, "the cap", True, ways)
    assert "palm left" not in s and "palm right" not in s and "palm down" in s and "only the ways in which thumb and finger meet its side" in s and "within reach of the left hand (" in s


def test_off_it_is_word_for_word_as_before(body, monkeypatch):
    scene(monkeypatch, 0.930, 0.937, 0.012, 0.905)
    was = F.reach_line(None, P, "the cap")
    for v in ("0", ""):
        monkeypatch.setenv("HOST2_REACH_GRIP", v)
        assert F.grip_kinds(None, {}) is None and F.reach_line(None, P, "the cap", True, F.grip_kinds(None, {})) == was
    assert "palm right" in was and "only the ways" not in was


def test_none_of_the_ways_known_leaves_the_line_as_it_was(body, monkeypatch, capsys):
    monkeypatch.setenv("HOST2_REACH_GRIP", "1")
    monkeypatch.setattr(LV, "_scene", lambda s, d: None)                         # the cap lies on its side
    assert F.grip_kinds(None, {}) is None

    def bad(*a):
        raise RuntimeError("x")
    monkeypatch.setattr(LV, "_scene", bad)
    assert F.grip_kinds(None, {}) is None and "were not worked out" in capsys.readouterr().out


def test_out_of_reach_in_these_ways(body, monkeypatch):
    s = F.reach_line(None, [1.30, 0.10, 0.94], "the cap", True, ("palm_down",))
    assert "further than either hand's grip point gets in that way from here" in s and "palm left" not in s
    assert "in these three ways from here" in F.reach_line(None, [1.30, 0.10, 0.94], "the cap")
