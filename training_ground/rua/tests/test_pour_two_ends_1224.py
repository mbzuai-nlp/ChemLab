"""HOST2_POUR_TWO_ENDS: a heavy vessel held by the thumb's end and one finger's alone is told with the line between the two ends."""
import math
import re
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import spec as S, two_ends as TE
from rua.skills import _now as NW
from rua.skills.pour import more as PM


def ses(on=("thumb", "index"), shape="tip", g=56.0, arm=0.055, a=(0.40, 0.0, 1.20), b=(0.43, 0.0, 1.20), parts=1):
    """a hand whose two pads stand at a and b, a vessel whose middle of mass hangs `arm` under their middle"""
    pads, mid = {"thumb": np.array(a, float), "index": np.array(b, float), "middle": np.array((0.43, 0.03, 1.2))}, 0.5 * (np.array(a, float) + np.array(b, float))
    names = [f"o{k}" for k in range(parts)]
    return NS(shape={"right": shape}, _finger_on=lambda s, n: {f: (2.0 if f in on else 0.0) for f in pads}, _faced=lambda s: (S.PAD_POINTS, ("index",)), _pad=lambda s, f, t: pads[f], _parts=lambda n: list(range(parts)), obj_names=names,
              rv_obj=NS(get_masses=lambda: np.full(parts, g / 1000.0 / parts)), _rperm=np.arange(parts), obj_com=lambda n: mid - (0.0, 0.0, arm), to_action=lambda x: x)


def test_line_weight_and_arm():
    d = TE.hold(ses(), "right", "o0")
    assert d["line"] == pytest.approx([-1, 0, 0]) and d["g"] == pytest.approx(56) and d["arm_mm"] == pytest.approx(55) and d["mNm"] == pytest.approx(0.056 * 9.81 * 55, rel=1e-6)
    assert TE.hold(ses(parts=2), "right", "o0")["g"] == pytest.approx(56)      # with its cap


@pytest.mark.parametrize("kw", ({"on": ("thumb", "index", "middle")}, {"on": ("index", "middle")}, {"on": ("thumb",)}, {"shape": "power"}, {"g": 0.0}))
def test_other_holds_have_no_line(kw):
    assert TE.hold(ses(**kw), "right", "o0") is None


class Bs:
    __module__ = "rua.bodies.unitree_g1d_dex3.session"


def said(lean, monkeypatch, d=None, held="tube"):
    monkeypatch.setattr(TE, "hold", lambda bs, side, name: d)
    return PM.two_ends(NS(bs=Bs(), ad=NS(gripped=lambda bs, h: held), ctx={}), "right", lean)


HEAVY = {"line": [0.94, -0.32, 0.11], "g": 56.0, "arm_mm": 55.0, "mNm": 30.2}


def test_a_leaning_vessel_is_told_how_the_lean_lies_to_the_line(monkeypatch):
    e = said({"about": [1.0, 0.0, 0.0]}, monkeypatch, HEAVY)
    assert PM.ends_words(e, NW.num) == ("; only the thumb's end and one finger's hold it, 56 g whose middle is 55 mm from them: about the line between the two ends, [0.94, -0.32, 0.11], nothing but their friction turns it with the hand "
                                        "(the turn that leans it further now goes 20 deg off that line)")


def test_upright_no_word_about_the_lean_and_one_sign(monkeypatch):
    t = PM.ends_words(said({"about": None, "four": "up"}, monkeypatch, HEAVY), NW.num)
    assert "further now" not in t and "turn about" not in t and "negative" not in t and not re.search(r"should|must|better|instead|will", t)


@pytest.mark.parametrize("d", (None, dict(HEAVY, mNm=9.8), dict(HEAVY, line=[0.2, 0.1, 0.97])))
def test_light_ones_other_holds_and_an_upright_line_are_not_told(d, monkeypatch):
    """9.8 mN m: a full 15 mL tube, the heaviest of them; vials 0.4, cuvettes 1.4, crucibles 4.4."""
    assert said({"about": [1.0, 0.0, 0.0]}, monkeypatch, d) is None


def test_no_body_no_hand_no_word(monkeypatch):
    assert said({"about": None}, monkeypatch, HEAVY, held=None) is None
    assert PM.two_ends(NS(bs=NS(), ad=None, ctx={}), "right", {}) is None
    monkeypatch.setattr(TE, "hold", lambda *a: 1 / 0)
    c = {}
    assert PM.two_ends(NS(bs=Bs(), ad=NS(gripped=lambda bs, h: "t"), ctx=c), "right", {}) is None and "ZeroDivisionError" in c["pour_ends_error"]


def test_off_is_off(monkeypatch):
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    assert not PM.two_ends_on()
    monkeypatch.setenv("HOST2_POUR_TWO_ENDS", "1")
    assert PM.two_ends_on()


def test_the_pads_line_of_the_real_hand(monkeypatch):
    """robot model: in tip and nip, half closed, the line runs within 25 deg of where the fingers point."""
    from rua.bodies.unitree_g1d_dex3 import kin as KM

    m = KM.Kin()
    for side in ("left", "right"):
        for shape in ("tip", "nip"):
            T, _ = m.fk(S.shape_joints(side, shape, 0.5) if hasattr(S, "shape_joints") else {f"{side}_hand_{n}_joint": c * g for n, c, g in zip(S.FINGER_ORDER, S.shape_curl(shape, 0.5), S.CURL_SIGN[side])})
            R0, _p = T[f"{side}_hand_palm_link"]
            s = NS(link_pose=lambda n, T=T: T[n])
            from rua.bodies.unitree_g1d_dex3.session import Session
            a, b = (Session._pad(s, side, f, S.SHAPE_PADS.get(shape, S.PAD_POINTS)) for f in ("thumb", "index"))
            v = R0.T @ (b - a) / np.linalg.norm(b - a)
            assert math.degrees(math.acos(v[0])) < 25.0, (side, shape, v)


@pytest.mark.parametrize("on,deg,told", (("1", 71.0, True), ("1", 7.0, True), ("1", 3.0, False), ("0", 71.0, False)))
def test_a_light_one_that_swung_in_this_pour(monkeypatch, on, deg, told):
    """run6, slot 17, k 243: a 15 mL tube made 71 of the hand's 85 deg in the fingers; the next turn lost it; slot 15, k 253: 7 deg on the way there, the first turn lost it"""
    for k, v in {"FACTS": "1", "SWING": "1", "TWO_ENDS": on}.items():
        monkeypatch.setenv(f"HOST2_POUR_{k}", v)
    a = math.radians(deg)
    monkeypatch.setattr(PM, "in_palm", lambda s: {"hand": "right", "axis": (math.sin(a), 0.0, math.cos(a))})
    s = NS(bs=Bs(), ad=NS(gripped=lambda bs, h: "tube"), ctx={"pour_watch": NS(peak=None), "container": "tube", "pour_palm0": {"hand": "right", "axis": (0.0, 0.0, 1.0)}})
    monkeypatch.setattr(TE, "hold", lambda bs, side, name: dict(HEAVY, mNm=6.0))
    assert PM.two_ends(s, "right", {}) is None
    r = PM.leaned(s, 0.0)
    assert r is None if deg < PM.SWING_DEG else r["swing_deg"] == pytest.approx(deg, abs=0.1)
    assert (PM.two_ends(s, "right", {}) is not None) is told
