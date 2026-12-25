"""HOST2_WIDTHS_FACT: a tall thing that is not one width (the Autosorb sample cell: a 20 mm bulb under a 12 mm stem) is told by its stretches, measured on the thing by rays;
in a rack the hand's heights are those of the part that is free above the rack, and the rack's opening is said beside the widths."""
import re
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.isaac import clearance as CL
from rua.isaac import observe as OB
from rua.skills import _facts as F, _widths as W

BASE, PAD_Z, ORIGIN = np.array([0.745, 0.011, 0.908]), 0.905, np.array([12.0, -8.0, 0.0])


def cone_r(s):
    """the cell as it collides in the training (HOST2_AUTOSORB_SHOULDER=1, read in the running lab 12-23 21:50): rounded foot, then a cone from 20 mm at 10 mm to 12.4 mm at 72 mm, 12 mm stem to 308 mm"""
    if s < 0.0 or s > 0.308:
        return -1.0
    if s < 0.010:
        return float(np.sqrt(max(0.0, 0.010 ** 2 - (0.010 - s) ** 2)))
    return max(0.006, 0.010 + (0.0062 - 0.010) * (s - 0.010) / 0.062) if s <= 0.072 else 0.006


def cell_r(s):
    """a cell with a bulb of one width and a short shoulder: rounded foot, 20 mm bulb to 58 mm, drawn in to 12.4 mm at 72 mm, 12 mm stem to 308 mm"""
    if s < 0.0 or s > 0.308:
        return -1.0
    if s < 0.010:
        return float(np.sqrt(max(0.0, 0.010 ** 2 - (0.010 - s) ** 2)))
    if s <= 0.058:
        return 0.010
    if s <= 0.072:
        return max(0.006, 0.010 + (0.0062 - 0.010) * (s - 0.058) / 0.014)
    return 0.006


def rod_r(s):
    return 0.0025 if 0.0 <= s <= 0.178 else -1.0


def in_rack(p):
    """the Nalgene 20 mm rack: wires 3.5 mm thick every 25 mm both ways, at 40 to 43 and 80 to 83 mm over the pad; the cell stands in the opening between -1.75 and -23.25 (x) and 1.75 and 23.25 (y) of this corner"""
    z = p[2] - PAD_Z
    if not (0.040 <= z <= 0.043 or 0.080 <= z <= 0.083):
        return False
    x, y = p[0] - (BASE[0] + 0.0125), p[1] - (BASE[1] - 0.0125)
    return min(abs(x - 0.025 * round(x / 0.025)), abs(y - 0.025 * round(y / 0.025))) <= 0.00175


def scene(monkeypatch, axis=(0.0, 0.0, 1.0), r_of=cell_r, own="/World/envs/env_0/autosorb_tube_1"):
    a = np.asarray(axis, float) / np.linalg.norm(axis)

    def rays(origin, direction, length):
        o, u, hits, seen = np.asarray(origin, float) - ORIGIN, np.asarray(direction, float), [], set()
        for t in np.arange(0.0, float(length), 0.0001):
            p = o + u * t
            s = float((p - BASE) @ a)
            if "cell" not in seen and float(np.linalg.norm(p - BASE - a * s)) <= r_of(s):
                seen.add("cell")
                hits.append((float(t), own or "", (own or "") + "/collisions/c000"))
            if "rack" not in seen and in_rack(p):
                seen.add("rack")
                hits.append((float(t), "/World/envs/env_0/holder_char_asorb_cell", "/World/envs/env_0/holder_char_asorb_cell/collisions/c017"))
        return sorted(hits)
    monkeypatch.setattr(CL, "_rays", rays)
    monkeypatch.setattr(CL, "_prim_path", lambda inner, n: own if n == "autosorb_tube_1" else None)
    monkeypatch.setattr(CL, "_skip", lambda inner, names: ["/World/envs/env_0/robot"] + [own] * bool(own))
    monkeypatch.setattr(CL, "body_label", lambda path, coll: path.split("/")[-1])
    monkeypatch.setattr(OB, "env_origin", lambda inner: ORIGIN)
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    monkeypatch.setenv("HOST2_WIDTHS_FACT", "1")
    h = 0.178 if r_of is rod_r else 0.308
    return NS(inner=None), {"n": "autosorb_tube_1", "base": BASE, "top": BASE + a * h, "axis": a, "r": 0.0025 if r_of is rod_r else 0.010, "h": h, "cap": None, "held": False, "tilt": 0.0, "spec": {},
                             "where": (None, "characterization_pad:P2", None)}


RIM = {"name": "holder_char_asorb_cell", "z": 0.988}


def test_the_stretches_are_measured_on_the_thing(monkeypatch):
    sess, d = scene(monkeypatch)
    assert W.size(sess, d) == "20 mm across up to 59 mm above its base, 12 mm across from 71 mm above its base to its top, 308 mm tall"
    assert F.item_line(sess, "autosorb_tube_1", d).startswith("autosorb_tube_1: 20 mm across up to 59 mm above its base, 12 mm across from 71 mm above its base to its top, 308 mm tall. ")


def test_a_leaning_one_is_measured_across_its_own_axis(monkeypatch):
    sess, d = scene(monkeypatch, axis=(np.sin(np.radians(12.0)) * 0.6, np.sin(np.radians(12.0)) * 0.8, np.cos(np.radians(12.0))))
    assert W.size(sess, d) == "20 mm across up to 59 mm above its base, 12 mm across from 71 mm above its base to its top, 308 mm tall"


def test_in_a_rack_the_hand_closes_on_the_free_part(monkeypatch):
    sess, d = scene(monkeypatch)
    assert W.free(sess, d, RIM, 0.020, 0.010) == (0.012, 0.006)
    assert W.free(sess, d, {"name": "x", "z": 0.950}, 0.020, 0.010) == (0.020, 0.010)                 # a holder that ends under the bulb's top: the bulb is free too, the width stays


def test_the_opening_and_the_room_beside_each_part(monkeypatch):
    sess, d = scene(monkeypatch)
    s = W.opening(sess, d, RIM)
    m = re.fullmatch(r"holder_char_asorb_cell's opening round it at z 0\.988 is ([0-9.]+) mm wide where it is narrowest: ([0-9.]+) mm beside its 20 mm part, ([0-9.]+) mm beside its 12 mm part"
                     r" on each side when it stands in the middle\. ", s)
    assert m, s
    wide, big, thin = (float(x) for x in m.groups())                                                  # 21.5 mm between the wires; the rays of this test go in steps of 0.1 mm
    assert abs(wide - 21.5) <= 0.21 and abs(big - 0.5 * (wide - 20.0)) <= 0.051 and abs(thin - 0.5 * (wide - 12.0)) <= 0.051
    assert W.opening(sess, d, {"name": "another", "z": 0.988}) == ""                                  # what the rays meet is not the holder named: nothing is said


def test_off_or_another_thing_nothing_changes(monkeypatch):
    sess, d = scene(monkeypatch)
    for v in ("0", ""):
        monkeypatch.setenv("HOST2_WIDTHS_FACT", v)
        assert W.size(sess, d) is None and W.free(sess, d, RIM, 0.020, 0.010) == (0.020, 0.010) and W.opening(sess, d, RIM) == ""
        assert F.item_line(sess, "autosorb_tube_1", d).startswith("autosorb_tube_1: 20 mm across, 308 mm tall. ")
    monkeypatch.setenv("HOST2_WIDTHS_FACT", "1")
    sess, d = scene(monkeypatch, r_of=rod_r)                                                          # one width all the way up (an NMR tube)
    assert W.size(sess, d) is None and W.free(sess, d, RIM, 0.005, 0.0025) == (0.005, 0.0025)
    sess, d = scene(monkeypatch)
    assert W.size(sess, dict(d, cap={"on": True, "r": 0.012})) is None                                # with its cap on: the cap's own facts
    assert W.size(sess, dict(d, h=0.070)) is None                                                      # not 4 times as tall as wide
    sess, d = scene(monkeypatch, own=None)                                                            # a vessel that is a part of an instrument: no body of its own to measure
    assert W.size(sess, d) is None and W.opening(sess, d, RIM) == ""


@pytest.mark.parametrize("prof, runs", [
    ([(0.002 * i, 0.020) for i in range(1, 20)], [(0.0, None, 20)]),
    ([(0.002 * i, 0.020 if i < 30 else 0.012) for i in range(1, 60)], [(0.0, 0.059, 20), (0.059, None, 12)]),
    ([(0.002 * i, 0.020 if i < 5 else 0.012) for i in range(1, 60)], [(0.0, None, 12)]),                 # 8 mm of another width is no stretch
])
def test_stretches(prof, runs):
    got = W.stretches(prof, prof[-1][0] + 0.002)
    assert [(round(a, 3), None if b is None else round(b, 3), w) for a, b, w in got] == runs


def test_a_thing_that_tapers_is_told_by_its_widest_point(monkeypatch):
    sess, d = scene(monkeypatch, r_of=cone_r)
    assert W.size(sess, d) == "20 mm across at its widest, 10 mm above its base, narrowing to 12 mm across from 71 mm above its base to its top, 308 mm tall"
    assert W.free(sess, d, RIM, 0.020, 0.010) == (0.012, 0.006)
    s = W.opening(sess, d, RIM)
    assert re.fullmatch(r"holder_char_asorb_cell's opening round it at z 0\.988 is 21\.[4-7] mm wide where it is narrowest: 0\.[78] mm beside its widest part \(20 mm\), 4\.[78] mm beside its 12 mm part"
                        r" on each side when it stands in the middle\. ", s), s


def test_a_taper_that_runs_into_a_stretch_does_not_move_its_end():
    """13.6, 13.4 .. 12.6 mm on the way to 12.0: whether the first of them rounds to 13 or to 14 must not decide where the 12 mm stretch begins"""
    for first in (0.0136, 0.0134):
        prof = [(0.062, first), (0.064, 0.0134), (0.066, 0.0131), (0.068, 0.0129), (0.070, 0.0126)] + [(0.002 * i, 0.0120) for i in range(36, 154)]
        assert [(round(a, 3), b, w) for a, b, w in W.stretches(prof, 0.308)] == [(0.071, None, 12)]
