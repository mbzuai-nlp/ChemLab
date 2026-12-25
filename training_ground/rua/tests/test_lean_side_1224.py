"""HOST2_LEAN_SIDE (to which side a held cap leans) and HOST2_TWO_POINTS (the count: tip and nip hold at two points)."""

import sys

import pytest

from rua.bodies.unitree_g1d_dex3 import two_points as TP
from rua.skills import _now as NOW


@pytest.mark.parametrize("v, s", [([0.29, 0.0, 0.957], " (its top toward [1.00, 0.00, 0], forward)"), ([-0.2, 0.2, 0.96], " (its top toward [-0.71, 0.71, 0], "),
                                  ([0.01, 0.0, 1.0], ""), (None, "")])
def test_the_side_it_leans_to(v, s):
    got = NOW._top_to({"top_to": v} if v else {})
    assert got.startswith(s) and (s or got == "")


def test_the_side_a_held_vessel_leans_to():
    """HOST2_LEAN_SIDE=2: the host sends the vessel's own axis; without it the words are as before."""
    d = {"hand": "left", "up_mm": 254.0, "tilt": 13.0}
    assert NOW._stands(d) == "in the left hand, 254 mm above where it stood, tilted 13 deg"
    assert NOW._stands(dict(d, top_to=[0.04, -0.22, 0.974])).startswith("in the left hand, 254 mm above where it stood, tilted 13 deg (its top toward [0.18, -0.98, 0], ")
    assert NOW._stands(dict(d, tilt=2.0, top_to=[0.0, -0.03, 1.0])) == "in the left hand, 254 mm above where it stood"


def test_two_points(monkeypatch):
    from types import SimpleNamespace as NS

    from rua.skills import _facts as F, _terms as TM, _two_points as SP
    monkeypatch.setenv("HOST2_TIP_FIRM", "0")
    s = TP.words("tip")
    assert "15 of 238 times" in s and "under 48 g x 30 mm" in s and "2 of 57 times" in TP.words("nip") and TP.words("power") == ""
    monkeypatch.setenv("HOST2_TIP_FIRM", "1")
    assert "238" not in TP.words("tip") and "two points" in TP.words("tip")
    # the line in the pour: this vessel's own weight and lever
    shape = ["nip"]
    sess = NS(ad=NS(observe=lambda _b: {"hands": {"left": {"shape": shape[0]}}}), bs=None,
              inner=NS(world=NS(containers={"flask_1": NS(contents_kg=lambda: 0.030)})))
    d = dict(n="flask_1", spec={"mass_kg": 0.042}, base=[0.4, 0.0, 1.0], top=[0.4, 0.0, 1.1])
    monkeypatch.setattr(TM, "body_of", lambda _s: "unitree_g1d_dex3")
    monkeypatch.setattr(F, "hand_of", lambda _s, _d: "left")
    monkeypatch.setattr(F, "at", lambda _s, p: list(p))
    monkeypatch.setattr(F, "model_xyz", lambda _s, _h: [0.41, 0.0, 1.085])
    kg = [0.072]
    monkeypatch.setattr(SP, "_body_kg", lambda _i, _d: kg[0])
    monkeypatch.setattr(SP, "_com_w", lambda _i, _d: [0.4, 0.0, 1.04])
    monkeypatch.setenv("HOST2_TWO_POINTS", "0")
    assert SP.line(sess, "flask_1", d) is None
    monkeypatch.setenv("HOST2_TWO_POINTS", "1")
    s = SP.line(sess, "flask_1", d)
    assert s.startswith("The hold on flask_1: nip touches it at two points") and s.endswith("18 of 31 times over it. flask_1 now: 72 g with what is in it, the middle of its mass 45 mm below the hold.")
    # the simulator's body is the empty one: the contents are mixed in, as the lab and the count do
    kg[0] = 0.042
    monkeypatch.setattr(SP, "_contents_z", lambda *_a: 0.010)
    assert "72 g with what is in it, the middle of its mass 57 mm below" in SP.line(sess, "flask_1", d)          # (42 x 40 + 30 x 10) / 72 = 27.501 above the base, held at 85
    kg[0] = 0.072
    monkeypatch.setenv("HOST2_POUR_TWO_ENDS", "1")                 # a line stands there: never both
    assert SP.line(sess, "flask_1", d) is None
    monkeypatch.setenv("HOST2_POUR_TWO_ENDS", "0")
    shape[0] = "power"
    assert SP.line(sess, "flask_1", d) is None
    shape[0], sess.inner = "nip", NS(world=None)
    assert "flask_1 now" not in SP.line(sess, "flask_1", d)
    monkeypatch.setattr(TM, "body_of", lambda _s: "unitree_h2plus")
    assert SP.line(sess, "flask_1", d) is None


def test_where_the_contents_lie(monkeypatch):
    """a straight tube of 10 mm radius with 3.14 mL in it: 10 mm deep, their middle 5 mm over the bottom"""
    from types import SimpleNamespace as NS

    from rua.skills import _two_points as SP
    pc = NS(profile=lambda _a: dict(z=[(0.0005 + 0.001 * i, 0.001) for i in range(100)], r=[0.010] * 100))
    monkeypatch.setitem(sys.modules, "matterix_tasks", NS(chemlab_embodied=NS(pour_check=pc)))
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied", NS(pour_check=pc))
    inner = NS(scene=NS(assets={"t": "x"}))
    assert SP._contents_z(inner, {"n": "t"}, NS(liquid_volume_m3=lambda: 3.14159e-6), 0.00314) == pytest.approx(0.005, abs=1e-4)
    assert SP._contents_z(inner, {"n": "t"}, NS(), 0.00314159) == pytest.approx(0.005, abs=1e-4)
