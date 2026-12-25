"""HOST2_CAPS_APART (two caps laid in one go never get the same place, by the finder and by the old rule) and HOST2_BESIDE_OWN (a spot beside a place that belongs to its neighbour is not named)."""
import math
import types

import pytest

from rua.host2.labtask import assist as A, cap_spot as CS
from rua.skills import _facts as F
from rua.tests.test_cap_spot_1223 import NS, gap, lab, world  # noqa: F401 - the same bench


@pytest.fixture
def pair(lab, monkeypatch):  # noqa: F811
    """Two bottles 60 mm apart in depth, 60 mm aside: the nearest free places of their caps overlap."""
    lab.assets["b2"], lab.inner.scene.containers["two"] = "b", "b2"
    lab.poses["b2"], lab.poses["b2_cap"] = ((0.65, -0.26, 0.90), (0, 0, 0, 1)), ((0.65, -0.26, 1.05), (0, 0, 0, 1))
    scs = {f"{n}/ScrewCap": NS(on=[True], seat_pose_w=lambda: None) for n in ("b1", "b2")}
    for sc in scs.values():
        sc.set_value = lambda v, sc=sc: sc.on.__setitem__(0, False)
    lab.scs = scs
    monkeypatch.setenv("HOST2_CAP_OWN_STATION", "0")
    return lab


def test_a_promised_place_counts_with_either_switch(pair, monkeypatch):
    todo = [{"cap": "b1_cap", "spots": [((0.5, 0.1, 0.9), "x")]}]
    monkeypatch.setenv("HOST2_CAPS_APART", "0")
    assert CS.planned(pair.inner, todo) == [] and not CS.caps_apart()
    monkeypatch.setenv("HOST2_CAPS_APART", "1")
    assert CS.planned(pair.inner, todo) == [(0.5, 0.1, 0.029)] and CS.caps_apart()


@pytest.mark.parametrize("finder", [True, False])
def test_two_caps_of_one_go_lie_apart_by_the_finder_and_by_the_old_rule(pair, monkeypatch, finder):
    world(pair, monkeypatch, True)
    pair.inner.P = lambda k: pair.scs[k]
    monkeypatch.setenv("HOST2_CAPS_APART", "1")
    if not finder:
        monkeypatch.setattr(CS, "find", lambda *_a: (None, {"looked": 0}))
    r = A.set_caps(pair.port, {"bottle": "off", "two": "off"})
    a, b = pair.poses["b1_cap"][0], pair.poses["b2_cap"][0]
    assert r["bottle"]["ok"] and r["two"]["ok"] and math.hypot(a[0] - b[0], a[1] - b[1]) >= 2 * 0.029 + 0.03 - 1e-6


def test_the_old_rule_leaves_out_what_is_taken(pair):
    first = A._beside(pair.port, "b1")[0][0]
    kept = [s[0] for s in A._beside(pair.port, "b1", taken=[(first[0], first[1], 0.029)])]
    assert kept and all(math.hypot(x - first[0], y - first[1]) >= 2 * 0.029 + 0.03 for x, y, _z in kept)


def test_a_spot_beside_a_place_stays_on_its_own_ground(monkeypatch):
    """hood_pad:P4 of lab 5's reactor room at (0.597, 0.365), P6 55 mm to its left: 34.5 mm to the left is P6's (20 mm from it): drawn in to 22.5 mm; the other three are P4's own as they are."""
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    place = lambda x, y, z=0.905: types.SimpleNamespace(rest_w=(x, y, z))      # noqa: E731
    sess = types.SimpleNamespace(inner=types.SimpleNamespace(_candidate_targets=lambda n: [place(0.597, 0.365), place(0.597, 0.420), place(0.597, 0.330, 1.300)]))
    offs, goal = [(-0.0345, 0.0), (0.0345, 0.0), (0.0, 0.0345), (0.0, -0.0345)], (0.597, 0.365, 0.905)
    monkeypatch.setenv("HOST2_BESIDE_OWN", "0")
    assert F.own_offs(sess, {"n": "v"}, goal, offs) == offs and F._drawn_in(sess, {"n": "v"}, goal, 0.069) == ""
    assert F._off_mm({"off": (0.0, 0.0225)}, 0.069) == pytest.approx(34.5)
    monkeypatch.setenv("HOST2_BESIDE_OWN", "1")
    got = F.own_offs(sess, {"n": "v"}, goal, offs)
    assert got[:2] == offs[:2] and got[3] == offs[3] and got[2] == pytest.approx((0.0, 0.0225), abs=1e-4)
    assert F._off_mm({"off": got[2]}, 0.069) == pytest.approx(22.5, abs=0.1)
    assert F._drawn_in(sess, {"n": "v"}, goal, 0.069) == " (to the left 22 mm: farther there it is nearer to another place)"
    sess.inner._candidate_targets = lambda n: [place(0.597, 0.365), place(0.597, 0.385)]                       # a neighbour 20 mm away: that side is left out
    assert F.own_offs(sess, {"n": "v"}, goal, offs) == [offs[0], offs[1], offs[3]]
    sess.inner._candidate_targets = lambda n: (_ for _ in ()).throw(KeyError("no places"))
    assert F.own_offs(sess, {"n": "v"}, goal, offs) == offs
