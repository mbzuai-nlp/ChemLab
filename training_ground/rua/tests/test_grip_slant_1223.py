"""HOST2_GRIP_SLANT: how far off level the digits of a closing press on an upright thing, and the count that goes with it.  No simulator."""
import math
import types

import numpy as np
import pytest

from rua.host2 import grip_slant as GS
from rua.host2 import left_behind as LB


def hit(digit, force, other="nmr_tube_2"):
    return {"body_link": f"right_hand_{digit}_1_link", "other": other, "force_on_body": force}


def test_the_angle_is_of_all_a_digit_presses_with():
    s = GS.slants([hit("thumb", [3.0, 0.0, 3.0]), hit("index", [-4.0, 0.0, 0.0]), hit("index", [0.0, 0.0, -1.0]), hit("middle", [0.0, 0.0, 0.01]), hit("palm", [1, 0, 0])], "nmr_tube_2")
    assert s == {"thumb": 45, "index": 14}                                    # a digit that hardly touches is left out
    assert GS.slants([hit("thumb", [1, 0, 0], "clamp_bench")], "nmr_tube_2") == {} and GS.slants(None, "x") == {}


def test_the_count_is_the_one_for_grips_pressed_like_this():
    w = GS.words({"thumb": 45, "index": 44}, 2, True)
    assert w.startswith("; they press on it 45 and 44 deg off level; in earlier runs 50 of 54 straight lifts") and "40 or more deg off level" in w
    assert "80 of 449" in GS.words({"thumb": 3, "index": 19}, 2, True) and "under 20 deg" in GS.words({"thumb": 3, "index": 19}, 2, True)
    assert "34 of 86" in GS.words({"thumb": 20, "index": 4}, 2, True) and "5 of 22" in GS.words({"thumb": 20, "index": 4, "middle": 39}, 3, True)
    assert "3, 4 and 5 deg" in GS.words({"middle": 5, "thumb": 3, "index": 4}, 3, True)
    assert GS.words({"thumb": 30, "index": 4}, 2, False) == "; they press on it 30 and 4 deg off level" and GS.words({"thumb": 3, "index": 4}, 2, False) == ""      # not closed to the end: no count of others


class Sess:
    step = {"verb_class": "pick"}

    def __init__(self, lean=0.0):
        a = math.radians(lean) / 2
        self.bs = types.SimpleNamespace(lifted_share=lambda n: 0.08)
        self.ad = types.SimpleNamespace(gripped=lambda bs, h: "nmr_tube_2")
        self.inner = types.SimpleNamespace(pose=lambda n: ([0.6, 0.0, 1.2], self.quat(a)))

    @staticmethod
    def quat(a):
        from rua.host2.room.carry import R2q
        c, s = math.cos(2 * a), math.sin(2 * a)
        return R2q(np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float))


ACT = {"control": "hand", "hand": "right", "shape": "tip", "value": -1}


def out():
    return {"stopped_on": {"thumb": "nmr_tube_2", "index": "nmr_tube_2"}, "hit": [hit("thumb", [3.0, 0.0, 3.0]), hit("index", [-3.0, 0.0, -2.9])]}


def test_in_the_line_of_a_closing(monkeypatch):
    monkeypatch.setenv("HOST2_LEFT_BEHIND", "1")
    monkeypatch.delenv("HOST2_GRIP_SLANT", raising=False)
    was = LB.grip(Sess(), ACT, out())
    assert "slant" not in was and LB.grip_words({"grip": was}).endswith("312 of 636 straight lifts from a grip with 2 digits on the thing left it behind")      # default: word for word as before
    monkeypatch.setenv("HOST2_GRIP_SLANT", "1")
    g = LB.grip(Sess(), ACT, out())
    s = LB.grip_words({"grip": g})
    assert g["slant"] == {"thumb": 45, "index": 44} and "312 of 636" not in s and "50 of 54" in s and s.startswith(" (thumb, index on it): the hand has 8 % of its weight now; they press on it 45 and 44 deg")
    assert LB.grip_words({"grip": g}, weight=False).startswith(" (thumb, index on it); they press on it 45 and 44 deg off level; in earlier runs")


@pytest.mark.parametrize("why", ["lies", "no thumb", "no contacts"])
def test_where_it_is_not_known_the_line_is_as_before(monkeypatch, why):
    monkeypatch.setenv("HOST2_LEFT_BEHIND", "1")
    monkeypatch.setenv("HOST2_GRIP_SLANT", "1")
    o = out()
    if why == "no thumb":
        o["stopped_on"] = {"index": "nmr_tube_2", "middle": "nmr_tube_2"}
    if why == "no contacts":
        o.pop("hit")
    assert "slant" not in LB.grip(Sess(90.0 if why == "lies" else 0.0), ACT, o)
