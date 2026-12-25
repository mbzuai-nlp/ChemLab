"""HOST2_UPRIGHT_FINE: the turn that sets a held thing upright is reckoned from its foot and top as they are, not rounded to millimetres first (X-ray holder, 2 mm tall: 27 deg told for 6.5)."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.host2 import hand_words as HW
from rua.skills import _facts as F, _now as N, _tenths as TE, _upright_fine as UF
from rua.skills.place import facts as PF
from rua.tests.test_tenths_1223 import BASE, D, HAND, IT, Q, REST, world  # noqa: F401


def thing(tall, deg, monkeypatch, name="holder"):
    a = math.radians(deg)
    top = [BASE[0] + tall * math.sin(a), BASE[1], BASE[2] + tall * math.cos(a)]
    it = dict(IT, n=name, h=tall, top=top, tilt=round(deg, 1))
    monkeypatch.setattr(F, "item", lambda sess, cid: it)
    return it


def leans(it, ypr):
    """How far the thing leans (deg) with the hand turned from Q to ypr."""
    u = np.array(it["top"]) - np.array(it["base"])
    v = np.array(HW.rot_ypr(*ypr)) @ np.array(HW.rot(Q)).T @ (u / np.linalg.norm(u))
    return math.degrees(math.acos(min(1.0, v[2])))


def target(s, it, monkeypatch):
    """The step's own measure (_now._place) of the thing in the right hand."""
    monkeypatch.setattr(N, "_thing", lambda sess, cid: {"name": it["n"], "hand": "right", "held": True, "at": F.at(sess, it["base"]), "tilt": it["tilt"], "up_mm": 0.0})
    monkeypatch.setattr(PF, "lies_at", lambda tg: False)
    monkeypatch.setenv("HOST2_PLACE_HAND_AT", "1")
    s.inner.scene.target = lambda to, c: NS(rest_w=REST, key="stage:sample", kind="stand")
    return N._place(s, {}, {"across_m": 0.5, "above_m": -0.04})


def test_off_the_points_are_as_before(world, monkeypatch):
    monkeypatch.delenv(UF.ENV, raising=False)
    s, it = world(), thing(0.002, 6.5, monkeypatch)
    assert UF.ends(s, it["base"], it["top"]) is None
    assert "upright_axis" not in target(s, it, monkeypatch)


@pytest.mark.parametrize("tall,deg", [(0.002, 6.5), (0.002, 20.0), (0.009, 12.0), (0.017, 8.0), (0.13, 30.0)])
def test_the_turn_told_sets_it_level(world, monkeypatch, tall, deg):
    monkeypatch.setenv(UF.ENV, "1")
    s, it = world(), thing(tall, deg, monkeypatch)
    d = target(s, it, monkeypatch)
    assert leans(it, d["upright_at"]) < 1.0 and all(a == round(a) for a in d["upright_at"])       # whole degrees, as before
    assert d["place"]["hand_ypr"] == d["upright_at"]
    up, _ = F.turned_pose(s, it, "right", [0.0, 0.0, 0.002], 0)
    assert leans(it, up) < 1.0 and all(a == round(a) for a in up)


def test_the_wrong_number_it_was_made_for(monkeypatch):
    q = HW.quat(HW.rot_ypr(-90, 25, 0))
    assert N.upright_at(q, [0.657, -0.193, 1.333], [0.658, -0.193, 1.335]) == [-78, 22, 29]        # copper oxide k 106, 12-24 23:01, as it was told
    a = math.radians(6.5)
    assert N.upright_at(q, [0.0, 0.0, 0.0], [0.002 * math.sin(a), 0.0, 0.002 * math.cos(a)]) == [-87, 25, 7]     # and the turn at which it was level


@pytest.mark.parametrize("on", ["0", "1"])
def test_what_cannot_be_measured_leaves_the_line(world, monkeypatch, on):
    monkeypatch.setenv(UF.ENV, "0")
    s, it = world(), thing(0.13, 30.0, monkeypatch)
    before, pose = target(s, it, monkeypatch), F.turned_pose(s, it, "right", [0.0, 0.0, 0.1], 15)
    monkeypatch.setenv(UF.ENV, on)
    monkeypatch.setattr(TE, "fine", lambda sess, p: 1 / 0)
    assert target(s, it, monkeypatch) == before
    up, g = F.turned_pose(s, it, "right", [0.0, 0.0, 0.1], 15)
    assert up == pose[0] and np.allclose(g, pose[1])
