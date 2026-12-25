"""(the two false sentences): HOST2_CAP_SAYS=1: no line says of a way in which the digits meet the cap that the hand does not come below its top; the live clause says for pinch and power
only where the digits end."""
import types

import numpy as np
import pytest

from rua.skills import _facts as F
from rua.skills import _levels as LV
from rua.tests.test_thin_fact_1223 import C, HW

TUBE = dict(n="tube_15ml_1", base=np.array([0.53, 0.27, 0.90]), top=np.array([0.53, 0.27, 1.023]), r=0.0085, h=0.123, tilt=0.0, held=False, cap={"r": 0.010, "on": True})


def _rack(monkeypatch, says, low, verb="uncap", rack_fact="1", cap=True):
    for k, v in (("HOST2_THIN_FACT", "1"), ("HOST2_RACK_FACT", rack_fact), ("HOST2_PART_OPEN", "0"), ("HOST2_CAP_SAYS", says)):
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(F, "closing", lambda sess: C)
    monkeypatch.setattr(F, "shape_points", lambda sess: {k: np.zeros(3) for k in ("tip", "nip", "pinch", "power")})
    monkeypatch.setattr(LV, "_scene", lambda sess, d: dict(lo=1.005, hi=1.023, wide=0.020, rim=None, on=True, level=lambda d: 0.96))
    way = {h: {tuple(np.round(HW.rot_ypr(0.0, p, q), 6).flatten()): w for w, p, q in C.ways_of(h)} for h in ("left", "right")}
    ad = types.SimpleNamespace(low_clear=lambda bs, h, xy, zz, rows, wide, names, opens=None, over=False: [low(k, way[h][tuple(np.round(R, 6).flatten())]) for k, _g, R in rows], hands=lambda bs: ("left", "right"))
    sess = types.SimpleNamespace(ad=ad, bs=None, step={"verb_class": verb})
    return F.low_in_rack(sess, "tube_15ml_1", TUBE if cap else dict(TUBE, cap=None), C, {"name": "Rack", "z": 0.96}, 0.90, 1.023), sess


SIDE_NOT = lambda k, w: None if w == "palm sideways" else 1.0      # noqa: E731


@pytest.mark.parametrize("rack_fact", ["1", "0"])
def test_no_line_denies_a_way_the_other_names(monkeypatch, rack_fact):
    s, sess = _rack(monkeypatch, "0", SIDE_NOT, rack_fact=rack_fact)
    assert "Not below its top: fingers forward, palm left or right" in s
    named = [w for w, _g in LV.ways(C, LV._scene(sess, TUBE))[0]]
    assert "fingers forward, palm left or right" in named                                       # the contradiction of the records
    s, sess = _rack(monkeypatch, "1", SIDE_NOT, rack_fact=rack_fact)
    assert "Not below its top" not in s or "palm left or right" not in s.split("Not below its top")[1].split(". ")[0].split(" (")[0], s
    assert "fingers forward, palm down: " in s                                                    # the heights that are named stay


def test_what_stays(monkeypatch):
    for kw in (dict(verb="pick"), dict(cap=False)):                                              # a pick needs to go deep, a tube without its cap has no such line
        a, b = _rack(monkeypatch, "0", SIDE_NOT, **kw)[0], _rack(monkeypatch, "1", SIDE_NOT, **kw)[0]
        assert a == b and "Not below its top: fingers forward, palm left or right" in a


def test_nowhere_deep(monkeypatch):
    s = _rack(monkeypatch, "1", lambda k, w: None)[0]
    assert "in no shape more than 6 mm below its top" in s and "in no shape below its top" in _rack(monkeypatch, "0", lambda k, w: None)[0]


@pytest.mark.parametrize("says,shape,full", [("1", "tip", False), ("1", "nip", False), ("1", "pinch", True), ("1", "power", True), ("0", "tip", True)])
def test_the_forecast(monkeypatch, says, shape, full):
    monkeypatch.setenv("HOST2_CAP_SAYS", says)
    e = {"hand": "left", "shape": shape, "wide_mm": 20.0, "lo": 1.005, "hi": 1.023, "deep": False, "thumb": {"at": "on", "deg": 1.0}, "finger": {"at": "on", "deg": 1.0}}
    monkeypatch.setattr(LV, "_scene_of", lambda s, d: {"wide": 0.020})
    monkeypatch.setattr(LV, "_scene", lambda s, d: {"wide": 0.020})
    monkeypatch.setattr(LV, "ends_at", lambda s, d, h, shape=None: dict(e))
    t = LV.now_text(LV.now_of(None, {}, [{"hand": "left", "to": [0.0, 0.0, 0.0]}]))
    assert ("ends on its side" in t) is full and t.endswith("; the cap's side: z 1.005 to 1.023")
