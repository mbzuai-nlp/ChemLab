"""HOST2_HELD_UPRIGHT (skills/_held_upright.py): the turn of the hand at which a leaning container of an uncap or a recap stands upright where it stood."""
import json
from types import SimpleNamespace as NSP

import numpy as np
import pytest

from rua.host2 import hand_words as HW
from rua.skills import _clear_turn as CT, _facts as F, _fallen as FL, _held_upright as HU, _now as NW, _spill as SP

STOOD = [0.60, 0.20, 0.95]


class Lab:
    """A 75 mm vial that lies along y in the right hand (palm down, fingers forward), its grip point at the vial's middle."""

    def __init__(self, mp, clear=lambda up, turn: True, said=lambda y: True, spill=None, lost=False):
        w = self
        self.looks, self.base, self.top, self.grip, self.quat, self.stood, self.spill, self.lost = [], [0.70, 0.04, 1.05], [0.70, -0.035, 1.05], [0.70, 0.0025, 1.05], [0.0, 0.0, 0.0, 1.0], STOOD, spill, lost
        ad = NSP(observe=lambda bs: {"hands": {"right": {"quat_xyzw": w.quat}}}, would=lambda *a: None, stands_clear=lambda *a: True)
        self.sess = NSP(ctx={}, reward_mem={}, ad=ad, bs="bs", inner=NSP())
        mp.setattr(F, "item", lambda sess, cid: {"n": "vial", "base": np.array(w.base), "top": np.array(w.top), "tilt": 90.0})
        mp.setattr(F, "at", lambda sess, p: [float(c) for c in p])
        mp.setattr(F, "model_xyz", lambda sess, h: w.grip)
        mp.setattr(FL, "goal", lambda sess, cid, kind: (w.stood, "where it stood") if w.stood else None)
        mp.setattr(FL, "lost", lambda sess, d, n: w.lost)
        mp.setattr(SP, "spill", lambda inner, n, ctx: w.spill)

        def beside(inner, bs, ad_, n, h, goal, offs, turns):
            w.looks.append((offs[0][2], turns))
            t = next((t for t in turns if clear(offs[0][2], t)), None)
            return None if t is None else {"turn": t, "off": offs[0], "free": True, "why": None}
        mp.setattr(CT, "beside", beside)
        mp.setattr("rua.skills._as_said.asker", lambda *a: None)
        mp.setattr("rua.skills._as_said.again", lambda ad_, bs, h, r, told, turn, off=(0, 0, 0): r if said((off[2], turn)) else dict(r, free=False, as_said=True))

    def reading(self, kind="uncap", **kw):
        of = {"name": "vial_1", "tilt": 90.0, "hand": "right", "held": True, "up_mm": 90.0, "side_mm": 10.0, "at": self.base, **kw}
        d = {"name": "vial_1", "kind": kind, "on": True, "turned": 0.0, "asked": 360.0, "closing": kind == "recap", "at": [0.7, -0.04, 1.05], "of": of}
        HU.add(self.sess, d)
        return json.loads(json.dumps(d))                                                                    # as the recorder keeps it


def test_off_nothing_is_read(monkeypatch):
    monkeypatch.delenv(HU.ENV, raising=False)
    assert not HU.on() and HU.text({"kind": "uncap", "of": {"tilt": 90.0}}, str) == "" and HU.text({"kind": "joint"}, str) == ""


def test_the_pose_that_is_said_sets_it_upright_where_it_stood(monkeypatch):
    lab = Lab(monkeypatch)
    u = lab.reading()["of"]["held_up"]
    # the thing turned with the hand from now to the said turn: its axis is upright and its base is where it stood, by the numbers of the text alone
    R = np.asarray(HW.rot_ypr(*u["ypr"]), float) @ np.asarray(HW.rot(lab.quat), float).T
    axis = R @ (np.array(lab.top) - lab.base)
    base = np.array(u["xyz"]) + R @ (np.array(lab.base) - lab.grip)
    assert axis[2] / np.linalg.norm(axis) > 0.9999 and np.allclose(base, STOOD, atol=1.5e-3) and u["up_mm"] == 0


def test_the_words_are_those_of_a_place(monkeypatch):
    s = NW.text(Lab(monkeypatch).reading())
    assert "; it would stand upright with the right hand at yaw_deg " in s and "; turned so, its base centre is where it stood when that hand's xyz is [0.600, 0.200, 0.98" in s
    assert "-0 " not in s and "ran out" not in s


@pytest.mark.parametrize("kw", [{"tilt": 9.9}, {"hand": None, "held": False}, {"hand": "left and right"}, {"by_cap": True}])
def test_silent_when_it_hardly_leans_or_no_hand_holds_it(monkeypatch, kw):
    lab = Lab(monkeypatch)
    assert "held_up" not in lab.reading(**kw)["of"] and not lab.looks


@pytest.mark.parametrize("kind", ["pick", "place", "swirl"])
def test_other_steps_are_as_before(monkeypatch, kind):
    lab = Lab(monkeypatch)
    assert "held_up" not in lab.reading(kind)["of"] and not lab.looks


def test_where_it_stood_is_asked_first_then_over_it(monkeypatch):
    lab = Lab(monkeypatch, clear=lambda up, t: up >= 0.02)
    d = lab.reading()
    assert d["of"]["held_up"]["up_mm"] == 20 and lab.looks[0][0] == 0.0 and [u for u, _t in lab.looks] == sorted(u for u, _t in lab.looks)
    s = NW.text(d)
    assert "its base centre is 20 mm over where it stood when that hand's xyz is [0.600, 0.200, 1.00" in s


def test_a_pose_whose_printed_numbers_have_no_way_is_passed_over(monkeypatch):
    lab = Lab(monkeypatch, said=lambda y: y[0] >= 0.01)
    assert lab.reading()["of"]["held_up"]["up_mm"] == 10


def test_no_pose_is_said_as_that(monkeypatch):
    d = Lab(monkeypatch, clear=lambda up, t: False).reading()
    s = NW.text(d)
    assert s.endswith("; upright in the right hand as that hand holds it now: no pose to which a way was found, where it stood or up to 60 mm over that") and "yaw_deg" not in s.split("the container:")[1]


def test_looked_at_again_only_when_it_lies_otherwise_in_the_hand(monkeypatch):
    lab = Lab(monkeypatch)
    a = lab.reading()["of"]["held_up"]
    n = len(lab.looks)
    for q in ("base", "top", "grip"):                                                                        # carried on by the hand: the same hold
        setattr(lab, q, [c + e for c, e in zip(getattr(lab, q), (0.05, 0.0, 0.04))])
    assert lab.reading()["of"]["held_up"] == a and len(lab.looks) == n
    lab.grip = [lab.grip[0], lab.grip[1] - 0.012, lab.grip[2]]                                               # it slid 12 mm in the hand
    assert lab.reading()["of"]["held_up"]["xyz"] != a["xyz"] and len(lab.looks) == n + 1
    for i in range(20):
        lab.grip = [lab.grip[0], lab.grip[1] - 0.012, lab.grip[2]]
        d = lab.reading()
    assert len(lab.looks) == n + HU.MOST - 1 and "held_up" not in d["of"]                                    # and no old pose for a new hold


def test_an_open_one_that_lay_down_says_what_ran_out_and_a_lost_one_says_nothing(monkeypatch):
    sp = {"holds_ml": 100.0, "solid": False, "tilt_deg": 90.0, "tilt_max_deg": 90.0, "runs_out_ml": 88.0, "from_deg": 41.0, "spills": True, "before": False}
    lab = Lab(monkeypatch, spill=sp)
    s = NW.text(lab.reading("recap"))
    assert "; it is open: at this tilt 88 of its 100 mL run out (from 41 deg on); it would stand upright with the right hand" in s
    lab.spill = dict(sp, tilt_deg=35.0, tilt_max_deg=35.0, runs_out_ml=0.0, spills=False)                    # nearly set up again: what ran out has run out
    s = NW.text(lab.reading("recap", tilt=35.0))
    assert "; it is open: tilted 90 deg earlier in this step, 88 of its 100 mL ran out (from 41 deg on); it would stand upright" in s
    lab.lost = True                                                                                          # the judge counts it: nothing of standing it up, as after a fall
    q = lab.reading("uncap")["of"]
    assert "held_up" not in q and "ran" not in q


def test_a_spill_seen_while_it_lay_in_no_hand_is_kept(monkeypatch):
    lab = Lab(monkeypatch, spill={"holds_ml": 100.0, "solid": False, "tilt_deg": 90.0, "tilt_max_deg": 90.0, "runs_out_ml": 88.0, "from_deg": 41.0, "spills": True, "before": False})
    lab.reading("recap", hand=None, held=False)
    lab.spill = None
    assert lab.reading("recap", tilt=30.0)["of"]["ran"]["before"] is True


def test_nothing_where_the_spot_or_the_body_does_not_say(monkeypatch):
    lab = Lab(monkeypatch)
    lab.stood = None
    assert "held_up" not in lab.reading()["of"]
    lab.stood = STOOD
    del lab.sess.ad.would
    assert "held_up" not in lab.reading()["of"] and not lab.looks


def test_measure_calls_it_only_when_on(monkeypatch):
    seen = []
    monkeypatch.setattr(HU, "add", lambda sess, d: seen.append(d["kind"]))
    monkeypatch.setitem(NW._MEASURE, "uncap", lambda sess, r, t: {"name": "v", "of": {}})
    sess = NSP(step={"verb_class": "uncap"})
    for e in ("HOST2_HAND_POSE", "HOST2_GRIP_BAND", "HOST2_LOW_AS_NOW", "HOST2_LOST_LYING", "HOST2_FALLEN_SAYS"):
        monkeypatch.setenv(e, "0")
    monkeypatch.setenv(HU.ENV, "0")
    NW.measure(sess, {}, {})
    assert not seen
    monkeypatch.setenv(HU.ENV, "1")
    NW.measure(sess, {}, {})
    assert seen == ["uncap"]


def test_an_open_one_without_a_record_of_its_content_says_how_far_it_was_tilted(monkeypatch):
    """12-24, by hand in lab 4: the plan of a recap has no record of what is in the container; an open bottle tipped to 75 deg got the upright pose alone, as if all were still in it."""
    lab = Lab(monkeypatch)
    words = "whether and how much ran out is not measured in this step"

    def text(tilt, on=False, kind="recap"):
        of = {"name": "vial_1", "tilt": tilt, "hand": "right", "held": True, "up_mm": 90.0, "side_mm": 10.0, "at": lab.base}
        d = {"name": "vial_1", "kind": kind, "on": on, "turned": 0.0, "asked": 360.0, "closing": True, "at": [0.7, -0.04, 1.05], "of": of, "seat_mm": 0.0, "lift_mm": 0.0, "side_mm": 0.0, "up_mm": 0.0}
        HU.add(lab.sess, d)
        return NW.text(json.loads(json.dumps(d)))
    s = text(75.0)
    assert "; it is open, tilted 75 deg now: " + words in s and s.index("it is open") < s.index("it would stand upright with")
    assert "; it is open, was seen tilted 75 deg in this step: " + words in text(20.0)
    assert words not in text(5.0)                                                                             # it hardly leans: nothing is said, as before
    assert words not in text(75.0, on=True)                                                                   # closed
    lab.sess.ctx["plan"] = {"holds": {"ml": 100.0, "capped": True}}                                             # there is a record: _spill has the numbers
    assert words not in text(75.0)
    lab.sess.ctx["plan"], lab.lost = {}, True                                                                 # the judge counts the spill: nothing at all
    assert words not in text(75.0)
