"""HOST2_LEAN_AXIS: a tube that leans in its rack: the axis at the height of the grip, and the heights asked there."""
import math
import types

import numpy as np

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.skills import _facts as F
from rua.skills import _lean_axis as LX

BASE, RIM, TOP = [0.589, -0.033, 0.903], 0.983, 1.013


def line(monkeypatch, on, top):
    for k, v in (("HOST2_THIN_FACT", "1"), ("HOST2_RACK_FACT", "1"), ("HOST2_PART_OPEN", "1"), ("HOST2_RACK_YAW", "0"), ("HOST2_LEAN_AXIS", on)):
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(F, "shape_points", lambda sess: {k: np.zeros(3) for k in ("tip", "nip", "pinch", "power")})
    seen = []

    def low_clear(bs, h, xy, zz, rows, wide, names, opens=None, over=False):
        seen.append(tuple(round(float(v), 4) for v in xy))
        return [1.0 if k in ("tip", "nip") else None for k, _g, _R in rows]
    ad = types.SimpleNamespace(low_clear=low_clear, hands=lambda bs: ("left", "right"))
    tilt = math.degrees(math.atan2(math.dist(top[:2], BASE[:2]), top[2] - BASE[2]))
    d = dict(n="qtube15_4", base=np.array(BASE), top=np.array(top), r=0.0085, h=0.11, tilt=tilt, held=False, cap=None)
    s = F.low_in_rack(types.SimpleNamespace(ad=ad, bs=None), "qtube15_4", d, C, {"name": "Rack", "z": RIM}, BASE[2], top[2])
    return s, set(seen)


def test_a_leaning_tube_names_its_axis_where_the_hand_grips(monkeypatch):
    top = [0.601, -0.042, TOP]
    old, at_old = line(monkeypatch, "0", top)
    new, at_new = line(monkeypatch, "1", top)
    assert at_old == {(0.595, -0.0375)} and "It leans" not in old
    assert "It leans: in that free part, at z 0.998, its axis is at [0.599, -0.041], 4 mm ahead and 3 mm right of its middle; the heights that follow are for a grip point over that point. " in new
    assert at_new == {(0.5994, -0.0408)} and new.replace(new[new.index("It leans"):new.index("Lowest height")], "") == old


def test_an_upright_tube_reads_as_before(monkeypatch):
    for top in ([0.589, -0.033, TOP], [0.592, -0.035, TOP]):                         # 0 and 1.9 deg: under 2 mm at the grip
        assert line(monkeypatch, "1", top) == line(monkeypatch, "0", top)


def test_the_point_and_its_words(monkeypatch):
    monkeypatch.setenv("HOST2_LEAN_AXIS", "1")
    assert LX.point([0, 0, 0], [0.02, 0, 0.1], 0.2, [0.01, 0]) is None and LX.point([0, 0, 0.1], [0.1, 0, 0.1], 0.08, [0.05, 0]) is None      # nothing over the rim; lying
    p = LX.point([0, 0, 0], [-0.02, 0, 0.1], 0.06, [-0.01, 0])
    assert np.allclose(p, [-0.016, 0, 0.08]) and "[-0.016, 0.000], 6 mm back of its middle" in LX.say(p, [-0.01, 0])
    monkeypatch.setenv("HOST2_LEAN_AXIS", "0")
    assert LX.point([0, 0, 0], [-0.02, 0, 0.1], 0.06, [-0.01, 0]) is None and LX.say(None, [0, 0]) == ""
