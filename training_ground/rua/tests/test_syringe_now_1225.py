"""HOST2_SYRINGE_NOW: the two-hand syringe draw says where the syringe is, and where its barrel is free for a hand.  No simulator."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as G1
from rua.bodies.unitree_h2plus import closing as H2
from rua.host2 import syringe_hand as SH, syringe_now as SN
from rua.isaac import clearance as CL, observe as OB
from rua.skills import _facts as F, _neck as NK, _near_ways as NW, _now as N, _widths as WD
from rua.tests.test_neck_fact_1224 import Ad, prof

NAME, BODY = "syringe_10ml_4", "syringe_body"
SY = {"tip_z": 0.0, "od_m": 0.0164, "barrel_z": (0.009, 0.076), "flange_m": (0.031, 0.0099), "flange_top_z": 0.078, "rod_m": (0.0087, 0.012), "disc_m": (0.009, 0.0015), "bore_r_m": 0.00721}
AT = np.array([0.675, 0.115, 0.903])


class Draw:
    """HandDraw's own readings of an upright syringe (_roles is the real one)."""
    _roles = SH.HandDraw._roles
    out_m, disc_at = SH.HandDraw.out_m, SH.HandDraw.disc_at

    def __init__(self, hands=None, chk=None, needle=True):
        self.sy, self.obj_y, self.dst, self.src, self.disc_s, self.open = SY, BODY, NAME, "hs_vial_20ml_1", 0.091, None
        self.inner = NS(syringe_needle={BODY: "n1"} if needle else {}, needle_at={"n1": {"rel": (0.0, 0.0, -0.131)}})
        self.hs, self.chk = hands or {}, chk or {"ok": False, "radial_mm": 248.3, "r_in_mm": 0.0, "under_liquid_mm": 145.0}

    def _axis(self):
        return AT, np.array([0.0, 0.0, 1.0]), np.eye(3)

    def _needle(self):
        return dict(self.chk)

    def hands_now(self):
        return self.hs


def _item(n=NAME, **k):
    return dict(dict(n=n, r=0.017, h=0.092, base=AT, top=AT + [0, 0, 0.092], axis=np.array([0, 0, 1.0]), cap=None, held=False, tilt=0.0, spec={}), **k)


@pytest.fixture
def lab(monkeypatch):
    for k, v in ((SN.ENV, "1"), (NK.ENV, "1"), ("HOST2_MOVE_OPEN", "1")):
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(F, "at", lambda _s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "item", lambda _s, n: _item() if n == NAME else _item(n, top=np.array([0.45, 0.22, 0.98])))
    monkeypatch.setattr(F, "hand_of", lambda _s, _d: None)
    monkeypatch.setattr(F, "item_space", lambda _s, n, _d: f"Free space around {n}: 100 mm.")
    monkeypatch.setattr(F, "closing", lambda _s: G1)
    monkeypatch.setattr(F, "shape_points", lambda s: {k: F.closing(s).grip_from_point(k) for k in F.closing(s).low_table()})
    monkeypatch.setattr(NW, "roomy", lambda _ad, _bs, _h, _at, r: r)
    monkeypatch.setattr(WD, "measure", lambda _s, _d: prof(lambda s: 0.0164 if s < 0.077 else 0.032 if s < 0.080 else 0.0094, 0.092))
    monkeypatch.setattr(WD, "_own", lambda _i, _n: "/World/syr")
    monkeypatch.setattr(OB, "env_origin", lambda _i: [0.0, 0.0, 0.0])
    monkeypatch.setattr(CL, "_rays", lambda o, _d, _l: [(0.012, "/World/syr", "")])
    monkeypatch.setattr(N, "_thing", lambda _s, n: dict(thing))
    monkeypatch.setattr(N, "hands_from", lambda _s, p, _b=None: [dict(hand=h, grip=g, to=[a - b for a, b in zip(p, g)], on=[]) for h, g in near.items()])
    thing, near = {"name": NAME, "tilt": 0.0, "hand": None, "held": False, "how": "upright", "on": "on prep_pad:P4", "gap_mm": 0.0, "up_mm": 0.0, "side_mm": 0.0}, {}
    return NS(step={"verb_class": "pipette"}, ad=Ad(), bs=None, inner=None, thing=thing, near=near)


R = {"syringe": NAME, "travel_planned_mm": 14.53, "progress": 0.0, "plunger_travel_mm": 0.0}


def line(lab, tu, **r):
    lab.tooluse = tu
    return N._t_tool(N._tool(lab, dict(R, **r), None))


def test_off_word_for_word(lab, monkeypatch):
    monkeypatch.delenv(SN.ENV)
    assert line(lab, Draw()) == f"plunger of {NAME}: 0 of 15 mm drawn so far"
    assert SN.barrel(lab, Draw()) == "" and NK.line(lab, NAME, _item()) == ""


def test_it_stands_untouched(lab):
    s = line(lab, Draw())
    assert s.startswith(f"plunger of {NAME}: 0 of 15 mm drawn so far; {NAME} stands upright on prep_pad:P4; its barrel's middle at [0.675, 0.115, 0.946], its needle point at [0.675, 0.115, 0.772], its disc's middle at [0.675, 0.115, 0.994]")
    assert "the needle point is not inside hs_vial_20ml_1, 248.3 mm off its axis: the tip test fails; the middle of the opening of hs_vial_20ml_1 is " in s and "grip point" not in s and "holds the barrel" not in s


def test_a_hand_beside_it(lab):
    lab.near["left"] = [0.640, 0.150, 0.946]
    s = line(lab, Draw())
    assert "from the left hand's grip point the barrel's middle is [+0.035, -0.035, " in s


def test_it_lies(lab):
    lab.thing.update(how="lying", tilt=83.0, on="on the bench or a shelf")
    s = line(lab, Draw(needle=False))
    assert f"{NAME} lies (tilt 83 deg) on the bench or a shelf" in s and "its Luer tip's end at [0.675, 0.115, 0.903]" in s


def test_in_a_hand_the_point_in_the_liquid(lab):
    lab.thing.update(hand="left", held=True, up_mm=60.0)
    lab.near.update(left=[0.675, 0.115, 0.95], right=[0.60, 0.05, 1.0])
    on, off = {"s": 0.045, "rad": 0.002, "w": 0.016, "closed": True, "on": True}, {"s": 0.2, "rad": 0.1, "w": 0.1, "closed": False, "on": False}
    tu = Draw({"left": on, "right": off}, {"ok": True, "radial_mm": 0.4, "r_in_mm": 6.5, "under_liquid_mm": 4.0})
    s = line(lab, tu)
    assert "in the left hand" in s and "4.0 mm under the liquid" in s and "the tip test passes" in s and "middle of the opening" not in s
    assert "the left hand holds the barrel" in s and "have the disc" not in s
    assert "from the right hand's grip point the disc's middle is [+0.075, +0.065, -0.006]" in s and "from the left hand" not in s
    tu.open = {"hand": "right"}
    s = line(lab, tu, plunger_travel_mm=10.0, progress=0.62)
    assert "the right hand's closed fingers have the disc" in s and "from the right hand" not in s and s.startswith(f"plunger of {NAME}: 10 of 15 mm")          # the length pulled, not the step's progress


def test_a_reading_that_fails_leaves_the_line(lab, monkeypatch):
    monkeypatch.setattr(N, "_thing", lambda *_a: 1 / 0)
    assert line(lab, Draw()) == f"plunger of {NAME}: 0 of 15 mm drawn so far"


@pytest.mark.parametrize("C", (G1, H2))
def test_where_the_barrel_is_free(lab, monkeypatch, C):
    monkeypatch.setattr(F, "closing", lambda _s: C)
    monkeypatch.setattr(F, "low_line", lambda _s, n, _d: f"{n} and the hand's shapes: ..")
    s = SN.barrel(lab, Draw())
    assert "is free of its other parts over 67 mm, z 0.912 to 0.979 as it stands now, 16.4 mm across all the way" in s and "stands out 7 mm past the barrel to two sides" in s
    assert f"Free space around {NAME}" in s
    if C is G1:
        assert "closes with all its digits on its 16 mm part" in s and " at z 0.9" in s and "hand's shapes" not in s
    else:                                                                                      # no model of its closing digits: the heights its pick names
        assert s.endswith(f" {NAME} and the hand's shapes: ..")
    assert "These heights are for" not in s                                                    # there are none before it


def test_in_a_hand_only_the_sizes(lab, monkeypatch):
    monkeypatch.setattr(F, "item", lambda _s, n: _item(held=True))
    s = SN.barrel(lab, Draw())
    assert "over 67 mm" in s and "Free space" not in s and "closes with" not in s
