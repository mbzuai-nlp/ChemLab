"""HOST2_PART_TOUCHED=1: a hand on a gas cylinder's valve head is told the piece it touches (exam 12-23, Parr k 111: on the handwheel, told "the adjusting knob")."""
from rua import where as WH
import types

import pytest

from rua.host2 import step_session as SST
from rua.skills import _reward as RW
from rua.skills.door import facts as DF

V = "Valvehead_cyl_h2_1/gas_cylinder_valve_head/"


def _hand(mp, cls, *on, side="right"):
    c = [{"hand": side, "item": "valvehead_cyl_h2_1", "prim": V + p, "link": f"{side}_hand_{d}_link", "n": 5.0, "at": [0, 0, 1], "f": [0, 1, 0]} for d, p in on]
    mp.setattr(RW, "touches_of", lambda sess: lambda: c)
    mp.setattr(DF, "moving", lambda sess: None)
    return DF.on_hands(types.SimpleNamespace(inner=None, reward_mem={}, step={"instrument": None, "gesture": {}, "verb_class": cls}))


@pytest.mark.parametrize("cls,mine,other,link,olink", [("regulator", "the adjusting knob", "the handwheel", "regulator_knob", "handwheel"), ("valve", "the handwheel", "the adjusting knob", "handwheel", "regulator_knob")])
def test_the_piece_that_is_touched(monkeypatch, cls, mine, other, link, olink):
    T, I, M = "thumb_2", "index_1", "middle_1"
    monkeypatch.setenv("HOST2_PART_TOUCHED", "0")
    assert _hand(monkeypatch, cls, (T, olink), (I, olink)) == {"right": {"between": mine}}                          # the fault, as the exam had it
    monkeypatch.setenv("HOST2_PART_TOUCHED", "1")
    assert _hand(monkeypatch, cls, (T, olink), (I, olink)) == {"right": {"between": other}}
    assert _hand(monkeypatch, cls, (T, link), (M, link)) == {"right": {"between": mine}}
    assert _hand(monkeypatch, cls, (T, link), (T, olink), (M, link), (M, olink)) == {"right": {"between": mine}}
    assert _hand(monkeypatch, cls, (M, link)) == {"right": {"one_side": ["fingers", mine]}}
    assert _hand(monkeypatch, cls, (M, olink)) == {"right": {"one_side": ["fingers", other]}}
    assert _hand(monkeypatch, cls, (T, link), (M, "valve/reg_body")) == {"right": {"one_side": ["thumb", mine]}}   # the thumb on the knob, a finger on the body: not between
    assert _hand(monkeypatch, cls, (T, "valve"), (M, "valve")) == {"right": {"between": "the valve's fixed body"}}
    assert _hand(monkeypatch, cls, (T, "valve"), (M, olink)) == {"right": {"each_on": ["the valve's fixed body", other]}}                      # each side on another piece (live)
    assert _hand(monkeypatch, cls) == {}


def test_the_state_line(monkeypatch):
    monkeypatch.setenv("HOST2_PART_TOUCHED", "1")
    v = _hand(monkeypatch, "regulator", ("thumb_2", "handwheel"), ("index_1", "handwheel"))["right"]
    assert SST.in_hand(v) == "the handwheel is between its thumb and its fingers"
    v = _hand(monkeypatch, "regulator", ("thumb_1", "valve"), ("middle_1", "handwheel"))["right"]
    assert SST.in_hand(v) == "its thumb on the valve's fixed body, its fingers on the handwheel"


def test_the_names_are_the_asset_s():
    usd = next(iter(__import__("pathlib").Path(str(WH.SNAPSHOT.parent)).glob("*/matterix_root/source/matterix_tasks/matterix_tasks/chemlab_embodied/assets/gas_cylinder_valve_head.usda")), None)
    if usd is None:
        pytest.skip("no build here")
    s = usd.read_text()
    assert all(f'def Xform "{n}"' in s for n in DF.HEAD) and "<" + "/gas_cylinder_valve_head/regulator_knob>" in s
