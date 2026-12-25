"""HOST2_CAP_BESIDE: the [target] line of an uncap with the loose cap in a hand says from what distance between the two middles on cap and container stand beside each other, and the distance now"""
import types

import pytest

from rua.skills import _cap_beside as CB
from rua.skills import _now as NW

OFF = dict(kind="uncap", name="jar", on=False, turned=0.0, asked=450.0, closing=False, at=[0.5, 0.1, 1.1], hand="left", hands=[], seat_mm=80.0, to_seat=[0.0, 0.0, -0.08], tilt=0.0, seated=False,
           laid={"open_mm": 33.0, "wide_mm": 58.0, "on": ""}, of={"where": "hood_pad:P1", "tilt": 0.0, "how": "standing", "moved_mm": 0.0})
IT = {"n": "Jar", "r": 0.028, "top": [0.0, 0.0, 0.1], "tilt": 0.0, "axis": [0, 0, 1], "cap": {"c": [0.03, 0.04, 0.2], "p": [0.03, 0.04, 0.2], "axis": [0, 0, 1], "r": 0.029}}


def test_the_numbers():
    b = CB.of(IT)
    assert round(b["need_mm"]) == 57 and round(b["now_mm"]) == 50 and round(b["cap_mm"]) == 58 and round(b["body_mm"]) == 56


@pytest.mark.parametrize("change", [{"cap": None}, {"r": 0.0}, {"tilt": 40.0}])
def test_nothing_is_guessed(change):
    assert CB.of(dict(IT, **change)) is None


def test_the_words_stand_once_and_only_with_the_cap_in_the_hand():
    b = CB.of(IT)
    t = NW._t_cap(dict(OFF, beside=b))
    assert t.count("seen from above its centre is 50 mm from the axis of jar: from 57 mm on the two stand beside each other (half of 58 mm + half of 56 mm; the fingers round the cap not counted)") == 1, t
    assert "beside each other" not in NW._t_cap(OFF)
    assert "beside each other" not in NW._t_cap(dict(OFF, beside=b, hand=None, laid=None, how="lying", lies_on="on hood_pad:P2"))
    assert "beside each other" not in NW._t_cap(dict(OFF, beside=b, on=True, turned=100.0))
    assert not any(w in t for w in ("should", "must", "move it", "better"))


@pytest.mark.parametrize("sw, verb, there", [("1", "uncap", True), ("0", "uncap", False), (None, "uncap", False), ("1", "recap", False)])
def test_the_host_decides(monkeypatch, sw, verb, there):
    from rua.host2 import cap_thread as CT
    from rua.skills import _facts as F
    from rua.skills.recap import reward as RR

    monkeypatch.delenv("HOST2_CAP_BESIDE", raising=False)
    if sw is not None:
        monkeypatch.setenv("HOST2_CAP_BESIDE", sw)
    monkeypatch.setattr(F, "item", lambda s, c: IT)
    monkeypatch.setattr(F, "at", lambda s, p: [float(x) for x in p])
    monkeypatch.setattr(F, "holder", lambda s, n: "left")
    monkeypatch.setattr(RR, "seat", lambda inner, n: ([0.0, 0.0, 0.1], types.SimpleNamespace(cfg=types.SimpleNamespace(thread_start_m=0.005))))
    monkeypatch.setattr(CT, "limit_m", lambda inner, n, cfg: 0.005)
    monkeypatch.setattr(NW, "_thing", lambda s, c: {"tilt": 0.0, "how": "standing", "where": "hood_pad:P1", "moved_mm": 0.0, "side_mm": 0.0, "held": False, "hand": None})
    sess = types.SimpleNamespace(ctx={"container": "jar"}, step={"verb_class": verb}, inner=None, reward_mem={})
    d = NW._cap(sess, {"cap_on": False}, {"need_deg": 450.0, "twist_deg": 0.0})
    assert ("beside" in d) is there
