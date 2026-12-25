"""HOST2_TOOL_HOLD (rua/skills/_tool_hold.py): what of the hand's shapes stays on a spatula and where, in which turns a hand has room there."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from robot_harness.core.paths import setup_chemlab

from rua.tests import needs  # noqa: E402
needs.lab()
setup_chemlab()

from rua.bodies.unitree_g1d_dex3 import closing as C, manual as M, nearstart as NS_  # noqa: E402
from rua.host2 import hand_words as HW  # noqa: E402
from rua.skills import _facts as F, _tool_hold as TH  # noqa: E402
from rua.skills.scrape import facts as SF  # noqa: E402

SPEC = {"spoon_m": (-0.1205, 0.0, 0.00075), "mass_kg": 0.009, "parts": {"rod": ("box", (-0.043, 0.0, 0.0015), (0.146, 0.003, 0.003)), "blade": ("box", (0.0525, 0.0, 0.0003), (0.045, 0.005, 0.0006))}}      # tool_specs, Bochem 3345
WORK = [0.582, -0.463, 0.768]
GRIP = [0.582, -0.463, 0.918]                        # the asset's own point: the end of the rod


@pytest.fixture
def scene(monkeypatch):
    monkeypatch.setattr(F, "closing", lambda s: C)
    monkeypatch.setattr(F, "shape_points", lambda s: M.points("scrape"))
    monkeypatch.setattr(F, "at", lambda s, p: [round(float(c), 3) for c in p])
    monkeypatch.setattr(F, "way", lambda s, d, k=2: [round(float(c), k) for c in d])
    monkeypatch.setattr(F, "holder", lambda s, n: None)
    R = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])          # upright, its flat sides back and forward
    inner = NS(_tool_pose=lambda n: (WORK, R))
    tu = NS(name="tool_longspatula_bench", verb="scrape", docked0=True, inner=inner, tool=NS(spec=SPEC), tool_now=lambda: (list(GRIP), list(WORK), [0.0, 0.0, 1.0], None))
    asked = []

    def stand_look(ses, hand, shape, open_m):
        return NS(hand=lambda X, Rs: [asked.append((hand, shape)) or (hand == "right" and abs(float(np.asarray(R)[2][0])) < 1e-6) for R in Rs], whole=lambda x, R: True)
    return NS(sess=NS(bs=None, ad=NS(name="unitree_g1d_dex3", stand_look=stand_look)), tu=tu, asked=asked)


def test_off_nothing_changes(scene, monkeypatch):
    monkeypatch.delenv(TH.ENV, raising=False)
    assert TH.closes(scene.sess, scene.tu) is None and TH.clear(scene.sess, scene.tu) is None
    assert "where a hand is planned to hold it, is at [0.582, -0.463, 0.918]" in SF._tool_line(scene.sess, scene.tu, F, None)


def test_the_place_on_the_blade_is_where_a_hand_has_held_it(scene, monkeypatch):
    monkeypatch.setenv(TH.ENV, "1")
    assert 1e3 * TH.recorded(scene.sess, scene.tu) == pytest.approx(175, abs=2)      # the starts with it in the hand say 176 (run6, 2 of 2); its blade goes from 150 to 195
    p, more = TH.up_the_blade(scene.sess, scene.tu)
    assert p == pytest.approx([0.582, -0.463, 0.943], abs=1e-3) and 1e3 * more == pytest.approx(25, abs=2)
    monkeypatch.setattr(NS_, "table", lambda: {"tools": {}})                         # none on record: the middle of the blade
    assert TH.recorded(scene.sess, scene.tu) is None and TH.up_the_blade(scene.sess, scene.tu)[0] == pytest.approx([0.582, -0.463, 0.941], abs=1e-3)
    assert "is at [0.582, -0.463, 0.918]" in SF._tool_line(scene.sess, scene.tu, F, None)                            # the named held place stays the asset's: tip has held it there


def test_what_closes_on_it(scene, monkeypatch):
    monkeypatch.setenv(TH.ENV, "1")
    s = TH.closes(scene.sess, scene.tu)
    assert "what is under 8 mm wide does not stay in power and pinch. The blade is 0.6 mm thick, the rod 3 mm." in s
    assert s.endswith("A spatula has stayed in a hand of this robot in tip, on its rod at the held place, and in nip, on its blade, 25 mm further from the spoon.")
    scene.tu.verb = "pipette"
    assert TH.closes(scene.sess, scene.tu) is None


def test_the_clear_turns_of_each_shape_at_its_own_place(scene, monkeypatch):
    monkeypatch.setenv(TH.ENV, "1")
    d = np.asarray(TH.pads_line(C, "nip", "right"), float)
    R = np.asarray(HW.rot(HW.quat(HW.rot_ypr(5.0, 7.0, 0.0))), float)                # the recorded hold (near.json): palm down, fingers forward
    assert abs(float((R @ d)[0])) > math.cos(math.radians(TH.FACE_DEG))
    got = TH.ways(scene.sess, scene.tu)
    assert list(got) == ["tip", "nip"] and got["tip"]["right"][0] == ("palm left", 0, 0, None) and set(got["tip"]) == {"right"}
    assert ("palm down", 0, 0, None) in got["nip"]["right"]
    s = TH.clear(scene.sess, scene.tu)
    assert "in tip on its rod: right hand palm left" in s and "in nip on its blade: right hand" in s and "left hand" not in s
    scene.sess.ad.stand_look = lambda *a: NS(hand=lambda X, Rs: [False] * len(Rs), whole=lambda x, R: True)
    assert "in tip on its rod: none; in nip on its blade: none." in TH.clear(scene.sess, scene.tu)
    monkeypatch.setattr(TH, "wheels", lambda s_, tu, side, x, R, until: [0.1, 0.15] if side == "right" else None)      # the hand alone has room, the trunk only from elsewhere
    scene.sess.ad.stand_look = lambda *a: NS(hand=lambda X, Rs: [True] * len(Rs), whole=lambda x, R: False)
    s = TH.clear(scene.sess, scene.tu)
    assert "in tip on its rod: right hand palm left with the wheels at u_m 0.1 to 0.15 or palm left pitch_deg 15" not in s        # each palm once
    assert "in tip on its rod: right hand palm left with the wheels at u_m 0.1 to 0.15; in nip on its blade: none." in s
    scene.sess.ad.stand_look = lambda *a: None                                       # a body that does not say
    assert TH.clear(scene.sess, scene.tu) is None


def test_the_places_of_the_wheels_lose_their_ends(scene, monkeypatch):
    """Played 12-24 (PLGA k 26): asked 0.05 to 0.2; at 0.05 the lab refused the way in, at 0.1, 0.15, 0.2 not."""
    import sys
    import time
    from rua.skills import _from_u as FR
    clear = {0.05, 0.1, 0.15, 0.2}

    class Way:
        def __init__(self, bs, side, tool, root=None, took=None, leave=()):
            self.u = float(root[2][1])

        def walk(self, turns):
            return [("" if round(self.u, 2) in clear else "out of reach", 0)]
    I = np.eye(3)
    monkeypatch.setattr(FR, "roots", lambda bs: (0.0, {-1.2: (I, np.array([0.0, -1.2, 0.0])), 1.2: (I, np.array([0.0, 1.2, 0.0]))}))
    cls = type("S", (), {"__module__": "fake_body.session"})
    monkeypatch.setitem(sys.modules, "fake_body", NS(__path__=[]))
    monkeypatch.setitem(sys.modules, "fake_body.startway", NS(Way=Way))
    bs = cls()
    bs.RA, bs.oA, bs.objects = I, np.zeros(3), {"tool_longspatula_bench": "/a", "tool_rack_bench": "/b"}
    s = NS(bs=bs)
    assert TH.wheels(s, scene.tu, "right", GRIP, I, time.perf_counter() + 9) == [0.1, 0.15]
    clear.clear()
    clear.update({0.05, 0.1})
    assert TH.wheels(s, scene.tu, "right", GRIP, I, time.perf_counter() + 9) is None
    clear.clear()
    assert TH.wheels(s, scene.tu, "right", GRIP, I, time.perf_counter() + 9) is None


def test_the_ring_on_the_way_out(scene, monkeypatch):
    """straight up from the blade the spoon hangs 8 to 9 mm beside the ring's middle, 3.5 mm pass."""
    from rua.skills import _now as N, _rare as RA
    monkeypatch.setenv(TH.ENV, "1")
    SPEC["spoon_r_m"] = 0.0025
    monkeypatch.setattr(RA, "ring", lambda s, tu: {"up_mm": 62.0, "across_mm": 12.0})
    scene.sess.inner = NS(_dock_pose=lambda n: ([0.582, -0.463, 0.768], None))
    scene.tu.T = NS(add=lambda a, b: a, mat_vec=lambda R, v: v, quat_mat=lambda q: None)
    r = TH.in_ring(scene.sess, scene.tu, [0.577, -0.456, 0.790])
    assert r["off_mm"] == pytest.approx(8.6, abs=0.05) and r["way"] == [0.005, -0.007] and r["pass_mm"] == pytest.approx(3.5)
    assert r["under_mm"] == pytest.approx(62.0 - 10.0 - 22.0)                         # the whole way up less the 10 mm it is asked over the ring, less the 22 mm it has come
    assert TH.ring_words(r) == (f"; its spoon is still under the ring of the stand, over it once it is {r['under_mm']:.0f} mm higher, 8.6 mm beside the ring's middle (from the spoon's centre to there [+0.005, -0.007]); it comes through up to 3.5 mm beside it")
    assert TH.in_ring(scene.sess, scene.tu, [0.577, -0.456, 0.850]) is None          # out of it
    assert TH.in_ring(scene.sess, scene.tu, [0.677, -0.456, 0.790]) is None          # elsewhere
    monkeypatch.setenv(TH.ENV, "0")
    assert TH.in_ring(scene.sess, scene.tu, [0.577, -0.456, 0.790]) is None and TH.ring_words(None) == ""
    assert "in_ring" in open(N.__file__).read()


def test_two_names_the_blade_only_where_the_rod_has_no_room(scene, monkeypatch):
    """12-24: nip on the blade held it beyond the ring 7 of 32 (by hand and run6), tip on the rod 26 of 30."""
    monkeypatch.setenv(TH.ENV, "2")
    s = TH.closes(scene.sess, scene.tu)
    assert s.endswith("A spatula has stayed in a hand of this robot in tip, on its rod at the held place, where the rod ends, and 10 to 14 mm nearer to the spoon.") and "nip 0.2 mm" in s
    lower = [c - d for c, d in zip(GRIP, (0.0, 0.0, 0.005))]
    monkeypatch.setattr(scene.tu, "tool_now", lambda: (lower, list(WORK), [0.0, 0.0, 1.0], None))          # the 150 mm one: the rod goes on for 5 mm over its held place
    assert TH.closes(scene.sess, scene.tu).endswith("in tip, on its rod at the held place.")
    monkeypatch.setattr(scene.tu, "tool_now", lambda: (list(GRIP), list(WORK), [0.0, 0.0, 1.0], None))
    c = TH.clear(scene.sess, scene.tu)
    assert "in tip on its rod: right hand" in c and "in nip" not in c
    look = scene.sess.ad.stand_look

    def none_in_tip(ses, hand, shape, open_m):
        v = look(ses, hand, shape, open_m)
        return NS(hand=lambda X, Rs: [False for _ in Rs], whole=v.whole) if shape == "tip" else v
    scene.sess.ad.stand_look = none_in_tip
    c = TH.clear(scene.sess, scene.tu)
    assert "in tip on its rod: none; in nip on its blade: right hand" in c
