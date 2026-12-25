"""HOST2_HOLD_SHAPES=1 (rua/skills/_tool_hold.py each_shape): every shape of the hand in the same words on a spatula; both robots; off = as before."""
import re
from types import SimpleNamespace as NS

import numpy as np
import pytest

from robot_harness.core.paths import setup_chemlab

from rua.tests import needs  # noqa: E402
needs.lab()
setup_chemlab()

from rua.bodies import thin_hold as TT  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import closing as G1, manual as M  # noqa: E402
from rua.bodies.unitree_h2plus import closing as H2  # noqa: E402
from rua.skills import _facts as F, _tool_hold as TH  # noqa: E402

S200 = {"spoon_m": (-0.1205, 0.0, 0.00075), "mass_kg": 0.009, "parts": {"rod": ("box", (-0.043, 0.0, 0.0015), (0.146, 0.003, 0.003)), "blade": ("box", (0.0525, 0.0, 0.0003), (0.045, 0.005, 0.0006))}}
S150 = {"spoon_m": (-0.070, 0.0, 0.001), "mass_kg": 0.009, "parts": {"rod": ("box", (-0.010, 0.0, 0.00175), (0.090, 0.0035, 0.0035)), "blade": ("box", (0.0555, 0.0, 0.0004), (0.041, 0.005, 0.0008))}}
BODIES = {"unitree_g1d_dex3": G1, "unitree_h2plus": H2}


def put(monkeypatch, body, spec, held):
    for k, v in (("HOST2_TOOL_HOLD", "2"), ("HOST2_RARE_FACTS", "1"), ("HOST2_REACH_GRIP", "1"), ("HOST2_THIN_FACT", "2"), (TH.SHAPES_ENV, "1")):
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(F, "closing", lambda s: BODIES[body])
    work, up = [0.582, -0.463, 0.768], np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    grip = [0.582, -0.463, 0.768 + held]
    tu = NS(name="tool_longspatula_bench", verb="scrape", docked0=True, inner=NS(_tool_pose=lambda n: (work, up)), tool=NS(spec=spec), tool_now=lambda: (list(grip), list(work), [0.0, 0.0, 1.0], None))
    return NS(bs=None, ad=NS(name=body)), tu


@pytest.mark.parametrize("body", list(BODIES))
def test_every_shape_in_the_same_words(monkeypatch, body):
    s = TH.closes(*put(monkeypatch, body, S200, 0.1505))
    for k in BODIES[body].ends_at():
        assert re.search(rf"[.:] {k}: palm to the side [^;]*; palm down ", s), (k, s)
    low, up = (re.search(p, s)[1] for p in (r"toward the spoon: ([^;]*);", r"the other way: ([^.]*)\."))
    assert [x.split()[0] for x in low.split(", ")] == [x.split()[0] for x in up.split(", ")] == list(BODIES[body].ends_at())
    assert "The rod (3 mm across) ends at the held place, the blade (0.6 mm thick) goes on from there for 45 mm" in s
    for word in ("stayed", "worked", "best", "should", "better", "nearer", "10 to 14"):                       # no shape before another, no way that worked
        assert word not in s


def test_the_numbers_come_from_the_table(monkeypatch):
    T = TH.thin_hold("unitree_g1d_dex3")
    s = TH.closes(*put(monkeypatch, "unitree_g1d_dex3", S150, 0.100))
    assert "The rod (3.5 mm across) ends 5 mm beyond the held place, away from the spoon, the blade (0.8 mm thick) goes on from there for 41 mm" in s
    for k, W in T["shapes"].items():
        r = [v["rod"]["lies_mm"] for v in W.values() if v["rod"]]
        assert f"{k} {max(e[1] for x in r for e in x.values())} mm" in s.split("about this far from its end toward the spoon: ")[1]
    assert "power nowhere, pinch nowhere, tip " in s and s.count("the thumb alone, the tool is in the gap between the two fingers") == 2      # their fingers lie 57 mm apart, the blade is 41 mm long
    assert "What is under 14 mm wide does not stay in power and pinch." in s and " N" not in s and "measured" not in s


def test_off_the_words_are_the_old_ones(monkeypatch):
    sess, tu = put(monkeypatch, "unitree_g1d_dex3", S200, 0.1505)
    monkeypatch.setenv(TH.SHAPES_ENV, "0")
    old = TH.closes(sess, tu)
    assert old.startswith("Closed on nothing") and old.endswith("where the rod ends, and 10 to 14 mm nearer to the spoon.") and TH.held_in(sess) == {"tip": "rod"}
    monkeypatch.setenv(TH.SHAPES_ENV, "1")
    assert TH.held_in(sess) == {"tip": "rod", "nip": "blade"}
    monkeypatch.setenv("HOST2_TOOL_HOLD", "0")                                            # rides on it: alone it says nothing
    assert TH.closes(sess, tu) is None
    monkeypatch.setenv("HOST2_TOOL_HOLD", "2")
    tu.tool.spec = {"spoon_m": (0, 0, 0), "parts": {"rod": S200["parts"]["rod"]}}          # a spoon has no blade
    assert TH.closes(sess, tu) is None


def test_where_a_hand_was_looked_at():
    got = {"tip": {"right": [("palm left", 0, 0, None)]}, "nip": {}}
    was = {"tip": "rod", "nip": "blade"}
    assert "in tip on its rod: right hand palm left; in nip on its blade: none." in TH.said(got, was)
    assert "in tip on its rod (grip point at the held place): right hand palm left; in nip on its blade (grip point 25 mm from the held place, away from the spoon): none." in TH.said(got, was, 25.2)


def test_the_table_is_what_the_hand_model_gives():
    """One entry reckoned anew: a changed hand must bring a new table (python -m rua.bodies.thin_hold BODY)."""
    r = TT.closed_on(G1, G1.S.OPPOSING["tip"], "tip", TT.THIN_M["rod"], tuple(G1.up_in_hand(15.0, 0.0)))
    assert r == TH.thin_hold("unitree_g1d_dex3")["shapes"]["tip"]["palm down"]["rod"]
