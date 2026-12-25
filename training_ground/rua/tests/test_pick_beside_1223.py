"""a thing nearly as wide as the way in (the 91 mm waste bottle on the balance's pan): its text names a hand with the grip point beside the middle and open only a little more than the
thing, by the check that refuses a move (HOST2_PICK_BESIDE, default 0; rua/skills/_clear_turn.py way_beside, _facts.py beside_middle)."""
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.host2 import hand_words as HW
from rua.skills import _facts as F

P = {k: C.grip_from_point(k) for k in C.low_table()}


class Body:
    TRIED_MM = {"pinch": (40, 126), "power": (60, 177), "tip": (50,), "nip": (46,)}

    def __init__(self, room, sure):
        self.room, self.sure, self.opens, self.tried = room, sure, [], []

    def hands(self, bs):
        return ("left", "right")

    def low_clear(self, bs, h, xy, zs, rows, wide, skip=(), opens=None, over=False):
        if opens is None:                                # the question over the middle: never clear
            return [None] * len(rows)
        assert over and skip == ("jar", "jar_cap") and all(wide + 0.004 < v < wide + 0.03 for v in opens.values())
        self.opens.append(opens)
        return [zs[0] if self.room(h, k, np.asarray(R, float) @ (np.asarray(C.of_hand(P[k], h), float) - np.asarray(g, float)), zs[0]) else None for k, g, R in rows]

    def openings(self, bs, h, poses, tried=None):
        out = {}
        for k, (x, R) in poses.items():
            self.tried.append((h, k, [round(float(c), 4) for c in HW.shift(x, HW.quat(R), C.of_hand(P[k], h))], tried))
            out[k] = [1e-3 * m for m in tried[k] if m <= 115] if tried and self.sure(h, k) else []
        return out

    def open_words(self, shape, v):
        return f"{shape} open {1e3 * min(v):.0f} to {1e3 * max(v):.0f} mm"


def line(monkeypatch, room, sure, on="1"):
    monkeypatch.setenv("HOST2_PICK_TURN", "1")
    monkeypatch.setenv("HOST2_PICK_BESIDE", on)
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(F, "closing", lambda s: C)
    monkeypatch.setattr(F, "shape_points", lambda s: P)
    ad = Body(room, sure)
    sess = types.SimpleNamespace(ad=ad, bs=None, inner=types.SimpleNamespace(where=lambda n: ({"instrument": "mt_xpr204e", "slot": "pan"}, "x")))
    d = dict(n="jar", held=None, tilt=0.0, r=0.0455, cap=None, base=np.array([0.643, 0.414, 1.012]), top=np.array([0.643, 0.414, 1.200]))
    return F.low_turned(sess, "jar", d), ad


def test_the_spot_beside_the_middle_is_named_with_its_turn_and_opening(monkeypatch):
    # room only for the right hand's power shape with the grip point 20 mm or more behind the bottle
    s, ad = line(monkeypatch, lambda h, k, off, z: h == "right" and k == "power" and off[0] > 0.019, lambda h, k: True)
    assert "nor turned about the vertical by 30, 60 or 90 deg to either side. Beside its middle, open a little more than its 91 mm, it does" in s
    assert "right hand, yaw_deg 75, pitch_deg 0, roll_deg 90, power open 97 to 113 mm, grip point at [0.66" in s and "left hand, yaw" not in s
    h, k, p, tried = ad.tried[0]
    assert (h, k) == ("right", "power") and tried == {"power": (97, 105, 113, 121)} and p[0] > 0.643 + 0.019 and p[1] < 0.414 and abs(p[2] - 1.126) < 1e-6
    assert f"[{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}]" in s                                            # the point asked is the point named


def test_what_the_refusing_check_does_not_let_pass_is_not_named(monkeypatch):
    s, ad = line(monkeypatch, lambda *a: True, lambda h, k: False)
    assert s.endswith("Beside its middle, open a little more than its 91 mm: not either.") and len(ad.tried) == 12                                    # six times a hand, no more


@pytest.mark.parametrize("on", ["0", ""])
def test_the_text_as_it_was_when_off(monkeypatch, on):
    s, ad = line(monkeypatch, lambda *a: True, lambda h, k: True, on)
    assert s.endswith("by 30, 60 or 90 deg to either side.") and not ad.tried and not ad.opens


def test_a_body_whose_quick_look_does_not_know_a_hand_part_open(monkeypatch):
    monkeypatch.setattr(Body, "low_clear", lambda self, bs, h, xy, zs, rows, wide, skip=(): [None] * len(rows))
    s, ad = line(monkeypatch, lambda *a: True, lambda h, k: True)
    assert "not either" in s and not ad.tried
