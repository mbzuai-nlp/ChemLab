"""HOST2_NO_ROOM_WHY (rua/host2/no_room_why.py): a closing refused for want of room says what stands in the way there, and from which height above it that shape has room."""
from types import SimpleNamespace as NS

import pytest

from rua.host2 import no_room_why as NR, shape_place as SP
from rua.tests import test_shape_place as T

OLD = "the hand has no room at [0.500, -0.200, 1.010] in the shape tip, however far open"


def refused(monkeypatch, on, looks=True, verb="pick"):
    """A right hand sent wide open to z 1.010 at a thing 23 mm across, then asked to close in tip: no opening has room there (rua/tests/test_shape_place.py's hand and room)."""
    monkeypatch.setenv(NR.ENV, "1" if on else "0")
    monkeypatch.setenv(SP.ENV, "1")
    monkeypatch.setattr(SP, "_near", lambda *a, **k: True)
    s, asked = T.sess("unitree_g1d_dex3", {}, wide=0.023), []
    s.step, s._near_point = {"verb_class": verb}, lambda f, o: None
    if looks:
        s.ad.stands_so = lambda bs, h, x, R, shape, open_m: asked.append(("so", h, shape, round(1e3 * open_m))) or {"room": False, "part": "right_hand_palm_link", "thing": "pad_hood_pad_P1", "mm": 8.0}
        s.ad.stand_look = lambda bs, h, shape, open_m: asked.append(("look", h, shape, round(1e3 * open_m))) or NS(
            hand=lambda xyz, Rs: [p[2] - xyz[0][2] >= 0.0055 for p in xyz], whole=lambda x, R: True)           # room from 8 mm above the asked place on (the first place asked is 2 mm above it)
    T.go(s, "right", [0.5, -0.2, 1.010])
    return s, SP.hand(s, {"control": "hand", "hand": "right", "shape": "tip", "value": -1.0}, T.plain(s)), asked


def test_a_refused_closing_of_a_pick_says_both(monkeypatch):
    s, out, asked = refused(monkeypatch, True)
    assert out["reason"] == "no_room" and not s.done and asked == [("so", "right", "tip", 30), ("look", "right", "tip", 30)]
    assert OLD + " (open 30 mm the right hand palm would be 8 mm inside hood_pad:P1 there; straight above it, turned as now, this shape has room from z 1.018 on), and where it stands" in SP.say(out)
    _s, out, asked = refused(monkeypatch, True, verb="door")
    assert OLD + " (open 30 mm the right hand palm would be 8 mm inside hood_pad:P1 there), and where it stands" in SP.say(out) and len(asked) == 1


def test_off_nothing_is_asked_and_the_reply_is_the_old_one(monkeypatch):
    _s, out, asked = refused(monkeypatch, False)
    assert not asked and "in_way" not in out["kept"] and OLD + ", and where it stands" in SP.say(out)
    _s, out, _a = refused(monkeypatch, True, looks=False)
    assert OLD + ", and where it stands" in SP.say(out)


def test_the_opening_asked_is_the_least_that_goes_round_the_thing():
    assert NR.opening(SP.TRIED_MM["tip"], 0.023) == 30 and NR.opening(SP.TRIED_MM["nip"], 0.0) == 20 and NR.opening(SP.TRIED_MM["tip"], 0.080) == 50


def test_the_words_name_the_thing_in_the_way_and_the_height_with_room():
    w = NR.words({"open_mm": 30, "part": "right_hand_palm_link", "thing": "pad_hood_pad_P1", "mm": 8.0, "up_z": 1.018}, {})
    assert w == " (open 30 mm the right hand palm would be 8 mm inside hood_pad:P1 there; straight above it, turned as now, this shape has room from z 1.018 on)"
    assert NR.words(None, {}) == "" and NR.words({"open_mm": 30, "up_z": 1.018}, {}) == " (straight above it, turned as now, this shape has room from z 1.018 on)"


def look(ok):
    return NS(ad=NS(stand_look=lambda *a: NS(hand=lambda xyz, Rs: ok(xyz), whole=lambda x, R: True)), bs=None, step={"verb_class": "pick"})


def test_the_height_is_the_one_from_which_on_there_is_room_not_a_gap_below_something(monkeypatch):
    monkeypatch.setenv(NR.ENV, "1")
    R = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    s = look(lambda xyz: [abs(p[2] - 0.904) < 1e-6 or p[2] >= 0.9195 for p in xyz])
    assert NR.of(s, "right", "tip", [0.4, 0.0, 0.9], R, [0.4, 0.0, 1.0], SP.TRIED_MM["tip"], 0.023) == {"open_mm": 30, "up_z": 1.020}
    assert NR.of(look(lambda xyz: [False] * len(xyz)), "right", "tip", [0.4, 0.0, 0.9], R, [0.4, 0.0, 1.0], SP.TRIED_MM["tip"], 0.023) is None
    monkeypatch.setenv(NR.ENV, "0")
    assert NR.of(s, "right", "tip", [0.4, 0.0, 0.9], R, [0.4, 0.0, 1.0], SP.TRIED_MM["tip"], 0.023) is None


def test_a_body_that_does_not_say_or_fails_leaves_the_reply_as_it_was(monkeypatch):
    monkeypatch.setenv(NR.ENV, "1")
    s = NS(ad=NS(), bs=None, step={"verb_class": "pick"})
    assert NR.of(s, "right", "tip", [0, 0, 0], None, [0, 0, 1.0], SP.TRIED_MM["tip"], 0.023) is None
    s.ad.stands_so = lambda *a: 1 / 0
    assert NR.of(s, "right", "tip", [0, 0, 0], None, [0, 0, 1.0], SP.TRIED_MM["tip"], 0.023) is None


@pytest.mark.parametrize("on", (False, True))
def test_the_reply(monkeypatch, on):
    k = dict(place=[0.5, -0.2, 1.01], beside_mm=39.4, shape="tip", stuck="no_room", room_mm=0, there=[0.506, -0.172, 1.037], closing=True)
    if on:
        k["in_way"] = {"open_mm": 30, "part": "right_hand_palm_link", "thing": "pad_hood_pad_P1", "mm": 8.0, "up_z": 1.018}
    t = SP.say({"kept": k})
    assert OLD in t and t.endswith(", and where it stands tip closes at [0.506, -0.172, 1.037], on nothing") and ("has room from z 1.018 on)" in t) == on
    if not on:
        assert t == f"; the fingers did not move: {OLD}, and where it stands tip closes at [0.506, -0.172, 1.037], on nothing"


def test_a_height_with_room_where_a_finger_is_on_the_cap_says_so(monkeypatch):
    """Lab 5's 20 mL vial (23 mm across, its side to z 1.012 under the cap), right hand, fingers forward, palm left: tip has room from 1.018 on and closes on the cap there, which no pick counts; next_g4's start says
    "tip 1.018 (a finger on its cap)", "pinch 0.991 to 1.008"."""
    from rua.bodies.unitree_g1d_dex3 import closing as C
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F

    monkeypatch.setattr(F, "closing", lambda s: C)
    s, R, p = NS(_low_kept={"v": dict(at=[0.617, -0.249, 0.945], top=1.022, side=1.012, wide=23.0, capped=True)}), HW.rot_ypr(0, 0, 90), [0.617, -0.249, 1.010]
    assert NR.ends_on(s, "right", "tip", R, p, 1.018) == "cap" and NR.ends_on(s, "right", "pinch", R, p, 0.991) is None and NR.ends_on(s, "right", "pinch", R, p, 1.012) == "cap"
    assert NR.ends_on(s, "right", "tip", HW.rot_ypr(0, 15, 0), p, 0.990) is None                  # palm down, pitch 15: 0.968 to 1.005
    assert NR.ends_on(s, "right", "tip", R, [0.517, -0.249, 1.010], 1.018) is None                 # another place
    assert NR.ends_on(s, "right", "nip", R, p, 1.026) == "over" and NR.words({"open_mm": 30, "up_z": 1.026, "ends": "over"}, {}).endswith("this shape has room from z 1.026 on, over its top)")
    s._low_kept["v"].update(capped=False, side=1.012)
    assert NR.ends_on(s, "right", "tip", R, p, 1.018) == "top edge"
    assert NR.words({"open_mm": 30, "up_z": 1.018, "ends": "cap"}, {}) == " (straight above it, turned as now, this shape has room from z 1.018 on, a finger ends on the cap there)"
