"""HOST2_FALLEN_SAYS (skills/_fallen.py): what is said of a vessel that came to lie during the step."""
import math
from types import SimpleNamespace as NSP

import pytest

from rua.host2.labtask import mishapstart as MI
from rua.skills import _facts as F, _fallen as FL, _now as NW

ROW = (-12.4, (-12.4, 0.0, -0.0), "nip", 0.913, [0.026, 0.04])
ROLLED = (30.0, (0.1, 19.0, 28.0), "nip", 0.913, [0.026, 0.04])
WAY = "yaw_deg -12, pitch_deg 0, roll_deg 0: nip open 26 to 40 mm"


class Lab:
    """A 110 mm tube that lies on the bench along y; the left hand needs 82 mm, the right one has it nowhere."""

    def __init__(self, mp, kind="place", needs=None, clear=("left", "right"), full=(), lies=False, way=("left", "right"), roll=()):
        w = self
        self.rolls = []
        self.looks, self.needs, self.base, self.top = [], {"left": 0.082, "right": None} if needs is None else needs, [0.70, 0.05, 0.913], [0.70, -0.06, 0.915]
        t = NSP(rest_w=[0.86, 0.0, 0.909])
        ad = NSP(hands=lambda bs: ("left", "right"), holding=lambda bs, h: "x" if h in full else None, gripped=lambda bs, h: None, TRIED_MM={"nip": [22, 46]}, open_words=lambda k, v: f"{k} open {1e3 * min(v):.0f} to {1e3 * max(v):.0f} mm")
        self.sess = NSP(ctx={"plan": {"to": {"place": "pad"}}}, reward_mem={("now0", "t1"): [0.5, 0.2, 0.9]}, ad=ad, bs="bs", inner=NSP(scene=NSP(target=lambda to, cid: t)), step={"verb_class": kind})
        mp.setattr(F, "item", lambda sess, cid: {"n": "tube", "base": w.base, "top": w.top, "r": 0.0085, "h": 0.1, "cap": {"on": True, "r": 0.011}, "tilt": 89.0})
        mp.setattr(F, "at", lambda sess, p: [float(c) for c in p])
        mp.setattr("rua.skills.place.facts.lies_at", lambda t: lies)
        mp.setattr(MI, "ways", lambda sess, h, mid, wide, skip, turns=None, under=0.0: w.looks.append((h, mid, wide)) or ([ROW] if h in clear else []))
        mp.setattr(MI, "rights", lambda sess, h, rows, base, top, goal, wide, skip: (setattr(w, "goal", goal), {"from_m": 0.05, "way": ROLLED, "tall_m": 0.11} if ROLLED in rows else {"from_m": w.needs[h], "way": rows[0], "tall_m": 0.11} if w.needs.get(h) else None)[1])
        mp.setattr(MI, "rolled", lambda sess, h, mid, wide, skip, along, rows: w.rolls.append(h) or ([ROLLED] if rows and h in roll else []))
        mp.setattr(MI, "way_there", lambda sess, h, mid, rows: h in way)
        mp.setattr(FL, "narrow", lambda sess, it: None)
        mp.setattr(F, "closing", lambda sess: NSP())                                                       # a body that does not say where its digits meet
        self.kind = kind

    def reading(self, **kw):
        thing = {"name": "t1", "tilt": 89.0, "hand": None, "held": False, "how": "lying", "on": "on the bench or a shelf", "gap_mm": 0.0, "at": self.base, "top": self.top, "side_mm": 0.0, "up_mm": 0.0, **kw}
        d = dict(thing, kind=self.kind) if self.kind in ("place", "pick") else {"name": "t1", "kind": self.kind, "on": True, "turned": 0.0, "asked": 400.0, "closing": False, "at": [0.7, -0.06, 0.92], "of": thing}
        FL.add(self.sess, d)
        return d


def test_off_nothing_is_read(monkeypatch):
    monkeypatch.delenv(FL.ENV, raising=False)
    assert not FL.on() and FL.text({"kind": "place", "tilt": 89.0, "how": "lying"}) == "" and FL.text({"kind": "joint"}) == ""


def test_the_answer_after_the_fall(monkeypatch):
    lab = Lab(monkeypatch)
    d = lab.reading()
    s = NW.text(d)
    assert s.endswith(f"; clear across it as it lies: the left hand with its grip point at [0.700, -0.035, 0.913] (85 mm above its base), {WAY}; the right hand with its grip point at [0.700, -0.005, 0.913] "
                      f"(55 mm above its base), {WAY}; turned upright in the hand at its place (110 mm tall with what is on it): the left hand is clear when it holds it 85 mm or more above its base, "
                      "the right hand is clear at no height from where the robot stands now")
    assert lab.goal == [0.86, 0.0, 0.909] and lab.looks[0][2] == pytest.approx(0.022)                      # as wide as its cap
    assert [x[0] for x in lab.looks] == ["left", "left", "right"] and lab.looks[1][1][1] == pytest.approx(0.05 - 0.11 * 0.085 / math.dist(lab.base, lab.top), abs=1e-3)      # asked again where it has to be held, at the height that is said


def test_once_for_each_resting_place(monkeypatch):
    lab = Lab(monkeypatch)
    assert "upright" in lab.reading() and "upright" not in lab.reading()
    lab.base = [0.70, 0.055, 0.913]
    assert "upright" not in lab.reading()                                                                  # 5 mm: the same place
    lab.top = [0.76, -0.04, 0.915]
    assert "upright" in lab.reading()
    for i in range(9):
        lab.base = [0.70 + 0.03 * i, 0.05, 0.913]
        lab.reading()
    assert lab.sess.reward_mem["fallen"]["looks"] == FL.MOST


@pytest.mark.parametrize("kw", [dict(hand="left"), dict(held=True), dict(how="floor"), dict(how="up", tilt=2.0), dict(tilt=30.0)])
def test_silent_unless_it_lies_in_no_hand(monkeypatch, kw):
    lab = Lab(monkeypatch)
    assert "upright" not in lab.reading(**kw) and not lab.looks


def test_an_uncap_wants_it_where_it_stood(monkeypatch):
    lab = Lab(monkeypatch, "uncap", needs={"left": 0.03, "right": 0.03}, full=("right",))
    d = lab.reading()
    s = FL.text(d)
    assert lab.goal == [0.5, 0.2, 0.9] and "turned upright in the hand where it stood" in s and "33 mm or more" in s and "right hand" not in s and len(lab.looks) == 1
    assert NW.text(d).endswith(s) and s.startswith("; its base centre at [0.700, 0.050, 0.913], its top at [0.700, -0.060, 0.915]; clear across it as it lies: the left hand")
    s = FL.text(lab.reading())
    assert s == "; its base centre at [0.700, 0.050, 0.913], its top at [0.700, -0.060, 0.915]" and len(lab.looks) == 1      # the heights once, the ends in every answer
    lab = Lab(monkeypatch, "recap", needs={"left": 0.03, "right": 0.03})
    lab.sess.ctx["stood_at"] = [0.4, 0.1, 0.9]                                                             # it lay when the step began
    lab.reading()
    assert lab.goal == [0.4, 0.1, 0.9]


def test_nothing_of_the_heights_when_it_has_run_out(monkeypatch):
    from rua.skills import _spill as SP

    lab = Lab(monkeypatch)
    assert "upright" not in lab.reading(spill={"before": True, "tilt_max_deg": 90.0, "runs_out_ml": 5.0, "holds_ml": 6.0, "from_deg": 20.0}) and not lab.looks
    lab = Lab(monkeypatch, "uncap")
    monkeypatch.setattr(SP, "UNCAP", True)
    monkeypatch.setattr(SP, "spill", lambda inner, n, ctx: {"spills": True})
    q = lab.reading()["of"]
    assert "ends" in q and "upright" not in q and not lab.looks
    monkeypatch.setattr(SP, "UNCAP", False)
    assert "upright" in lab.reading()["of"]


def test_a_pick_names_the_ends_and_a_way_to_take_it(monkeypatch):
    lab = Lab(monkeypatch, "pick", way=("left",))
    d = lab.reading(mid=[0.7, -0.005, 0.914])
    s = NW.text(d)
    assert "its ends at [0.700, 0.050, 0.913] (base) and [0.700, -0.060, 0.915] (top)" in s and "upright" not in s and not hasattr(lab, "goal")
    assert s.endswith(f"; clear across it as it lies: the left hand with its grip point at [0.700, -0.005, 0.913] (55 mm above its base), {WAY}; the right hand with its grip point at [0.700, -0.005, 0.913] "
                      f"(55 mm above its base), {WAY} (from where that hand is now move() stops on the way there)")
    s = NW.text(lab.reading(mid=[0.7, -0.005, 0.914]))
    assert "(top)" in s and "clear across" not in s and len(lab.looks) == 2                               # once for a resting place
    lab = Lab(monkeypatch, "pick")
    assert "clear across" not in NW.text(lab.reading(mid=[0.7, -0.005, 0.914], spill={"before": True, "tilt_max_deg": 90.0, "runs_out_ml": 5.0, "holds_ml": 6.0, "from_deg": 20.0})) and not lab.looks


def test_no_hand_has_it(monkeypatch):
    s = FL.text(Lab(monkeypatch, needs={"left": None, "right": None}).reading())
    assert s.startswith("; clear across it as it lies: the left hand with") and s.endswith("the left hand is clear at no height from where the robot stands now, the right hand is clear at no height from where the robot stands now")
    s = FL.text(Lab(monkeypatch, clear=("left",)).reading())
    assert "; the right hand is not clear across it as it lies; turned upright" in s and s.endswith("the left hand is clear when it holds it 85 mm or more above its base")
    assert FL.text(Lab(monkeypatch, clear=()).reading()) == "; neither hand is clear across it as it lies"


def test_not_for_other_steps_nor_a_place_where_things_lie(monkeypatch):
    s = NW.text(Lab(monkeypatch, lies=True).reading())
    assert "clear across it as it lies" in s and "turned upright" not in s                                 # it belongs lying there: only how to take it
    for kind in ("pour", "tool", "swirl"):
        d = {"kind": kind, "name": "t1", "how": "lying", "tilt": 89.0, "hand": None}
        FL.add(None, d)
        assert "upright" not in d
    lab = Lab(monkeypatch)
    monkeypatch.setattr(MI, "ways", lambda *a, **k: None)                                                  # a body that does not say
    assert lab.reading().get("upright") is None


def test_the_reading_asks_only_with_the_switch(monkeypatch):
    asked = []
    monkeypatch.setitem(NW._MEASURE, "place", lambda sess, r, t: {"name": "t1", "tilt": 0.0, "how": "up"})
    monkeypatch.setattr(FL, "add", lambda sess, d: asked.append(d["kind"]))
    sess = NSP(step={"verb_class": "place"})
    monkeypatch.setenv(FL.ENV, "0")
    NW.measure(sess, {}, {})
    assert not asked
    monkeypatch.setenv(FL.ENV, "1")
    NW.measure(sess, {}, {})
    assert asked == ["place"]
    monkeypatch.setattr(FL, "add", lambda sess, d: 1 / 0)
    assert "ZeroDivisionError" in NW.measure(sess, {}, {})["fallen_error"]


def test_the_same_grip_rolled_where_straight_across_it_needs_its_whole_height(monkeypatch):
    lab = Lab(monkeypatch, roll=("left", "right"))
    s = FL.text(lab.reading())
    assert "the left hand with its grip point at [0.700, -0.005, 0.913] (55 mm above its base), yaw_deg 0, pitch_deg 19, roll_deg 28: nip open 26 to 40 mm" in s and lab.rolls == ["left", "right"]
    assert s.endswith("the left hand is clear when it holds it 53 mm or more above its base, the right hand is clear when it holds it 53 mm or more above its base")
    lab = Lab(monkeypatch, needs={"left": 0.03, "right": 0.03}, roll=("left", "right"))                     # straight across is good enough: not asked
    lab.reading()
    assert not lab.rolls
    lab = Lab(monkeypatch, "pick", roll=("left", "right"))
    lab.reading(mid=[0.7, -0.005, 0.914])
    assert not lab.rolls


def test_rolled_turns_the_hand_about_the_line_it_closes_on(monkeypatch):
    import numpy as np

    from rua.host2 import hand_words as HW

    seen = {}
    C = NSP(of_hand=lambda p, h: p)
    monkeypatch.undo()
    monkeypatch.setattr(F, "closing", lambda sess: C)
    monkeypatch.setattr(F, "shape_points", lambda sess: {"nip": [0.0, 0.0, 0.0]})
    from rua.skills import _near_ways as NR
    monkeypatch.setattr(NR, "roomy", lambda ad, bs, h, at, r: r)
    ad = NSP(low_clear=lambda bs, h, xy, zs, rows, wide, skip: seen.setdefault("rows", rows) and [zs[-1]] * (len(rows) - 1) + [None], openings=lambda bs, h, at: {"nip": [0.02, 0.04]})
    out = MI.rolled(NSP(ad=ad, bs=None), "left", [0.5, 0.0, 0.9], 0.022, (), (1.0, 0.0), [(90.0, (90.0, 15.0, 0.0), "nip", 0.906, [0.04])])
    y = np.array([0.0, 1.0, 0.0])                                                                         # the thing lies along x: the digits close along y
    R0 = np.asarray(HW.rot_ypr(90.0, 15.0, 0.0))
    assert len(out) == len(MI.ROLLED_DEG) - 1 and all(r[2] == "nip" and r[3] == pytest.approx(0.9) and r[4] == [0.04] for r in out)
    for (d, ypr, *_), (_k, _of, R) in zip(out, seen["rows"]):
        assert np.allclose(np.asarray(R).T @ y, R0.T @ y) and np.allclose(HW.rot_ypr(*ypr), R, atol=2e-3)     # the closing line stays across the thing
        assert math.degrees(math.acos((np.trace(np.asarray(R).T @ R0) - 1) / 2)) == pytest.approx(abs(d), abs=1e-3)
    assert MI.rolled(NSP(ad=ad, bs=None), "left", [0.5, 0.0, 0.9], 0.022, (), (1.0, 0.0), []) == []


def test_a_narrow_gap_between_the_neighbours_is_found(monkeypatch):
    """A hand that stands clear with the thing upright only within 4 deg: the 15 deg steps of the first round miss it, the turns between are asked then, and only then."""
    from rua.host2 import hand_words as HW

    asked = []
    monkeypatch.setattr(F, "closing", lambda sess: NSP(of_hand=lambda p, h: p))
    monkeypatch.setattr(F, "shape_points", lambda sess: {"nip": [0.0, 0.0, 0.0]})

    def low(gap):
        def ask(bs, h, at, zs, rows, wide, skip, opens=None):
            asked.append(len(rows))
            return [zs[-1] if abs((HW.angles(HW.quat(R))[0] - gap + 180) % 360 - 180) < 4 else None for _k, _of, R in rows]
        return ask
    row = (90.0, (90.0, 0.0, 0.0), "nip", 0.9, [0.04])
    monkeypatch.setenv(FL.ENV, "1")
    for gap, looks in ((90.0, 1), (97.0, 2)):                                                               # (the thing lies along x: upright, the hand's yaw is that of the turn, up to 90 deg steps)
        asked.clear()
        sess = NSP(ad=NSP(low_clear=low(gap)), bs=None)
        x = MI.rights(sess, "left", [row], [0.4, 0.0, 0.9], [0.51, 0.0, 0.9], [0.6, 0.0, 0.9], 0.022, ())
        assert (x is not None) and len(asked) == looks, (gap, x, asked)
    monkeypatch.setenv(FL.ENV, "0")
    asked.clear()
    assert MI.rights(sess, "left", [row], [0.4, 0.0, 0.9], [0.51, 0.0, 0.9], [0.6, 0.0, 0.9], 0.022, ()) is None and len(asked) == 1      # the switch off: as before


def test_the_point_that_is_named_is_as_high_as_the_height_that_is_named(monkeypatch):
    """Seen live 12-24: "its grip point 86 mm above its base .. clear when it holds it 90 mm or more above its base": the look up there had wanted it higher."""
    lab = Lab(monkeypatch, needs={"left": 0.082}, clear=("left",))
    other = (-12.4, (-12.4, 15.0, -0.0), "tip", 0.913, [0.04])
    height = iter((0.082, 0.087, 0.087))
    monkeypatch.setattr(MI, "ways", lambda sess, h, mid, wide, skip, turns=None, under=0.0: [] if h == "right" else [ROW] if abs(mid[1] + 0.005) < 1e-3 else [other])      # up there it has another way only
    monkeypatch.setattr(MI, "rights", lambda sess, h, rows, base, top, goal, wide, skip: {"from_m": next(height), "way": rows[0], "tall_m": 0.11})
    x = lab.reading()["upright"]["hands"]["left"]
    assert x["from_mm"] == 90 and x["at_mm"] == 90 and x["at"][1] == pytest.approx(0.05 - 0.09, abs=2e-3) and "pitch_deg 15" in x["way"]


def test_a_flask_is_taken_at_its_neck(monkeypatch):
    lab = Lab(monkeypatch, needs={"left": 0.03, "right": 0.03})
    monkeypatch.setattr(FL, "narrow", lambda sess, it: (0.88, 0.039))
    s = FL.text(lab.reading())
    assert "the left hand with its grip point at [0.700, -0.047, 0.913] (97 mm above its base, where it is 39 mm across), " + WAY in s and [x[2] for x in lab.looks] == [0.039, 0.039]
    assert s.endswith("the left hand is clear when it holds it 33 mm or more above its base, the right hand is clear when it holds it 33 mm or more above its base")
    lab = Lab(monkeypatch, needs={"left": 0.03, "right": 0.03})
    monkeypatch.setattr(FL, "narrow", lambda sess, it: (0.88, 0.039))
    at = MI.ways
    monkeypatch.setattr(MI, "ways", lambda sess, h, mid, wide, *a: [] if h == "right" and wide == 0.039 else at(sess, h, mid, wide, *a))      # no room at the neck for the right hand: its middle
    s = FL.text(lab.reading())
    assert "the right hand with its grip point at [0.700, -0.005, 0.913] (55 mm above its base), " in s and "39 mm across), " in s and "not clear" not in s


def test_narrow_is_the_longest_stretch_under_its_widest(monkeypatch):
    from rua.skills import _widths as WD

    prof = [(0.002 * i, 0.077 if i < 5 else 0.077 - 0.038 * (i - 5) / 32 if i < 37 else 0.039) for i in range(1, 49)]
    asked = []
    monkeypatch.setattr(WD, "measure", lambda sess, d: asked.append(d["n"]) or prof)
    sess, it = NSP(), {"n": "flask", "r": 0.0385, "h": 0.098, "cap": None}
    at, wide = FL.narrow(sess, it)
    assert 0.8 < at < 0.92 and wide == pytest.approx(0.039) and FL.narrow(sess, it) == (at, wide) and asked == ["flask"]      # once
    assert FL.narrow(NSP(), dict(it, cap={"on": True})) is None and len(asked) == 1
    monkeypatch.setattr(WD, "measure", lambda sess, d: [(0.002 * i, 0.022) for i in range(1, 37)])
    assert FL.narrow(NSP(), {"n": "vial", "r": 0.011, "h": 0.074}) is None                                 # one width
    monkeypatch.setattr(WD, "measure", lambda sess, d: 1 / 0)
    assert FL.narrow(NSP(), it) is None


def test_no_height_within_8_mm_of_its_top_is_added():
    assert FL.over(0.050, 0.098) == pytest.approx(0.053) and FL.over(0.088, 0.098) == pytest.approx(0.090) and FL.over(0.090, 0.098) == pytest.approx(0.090) and FL.over(0.021, 0.030) == pytest.approx(0.022)


def test_only_heights_at_which_thumb_and_finger_meet_on_its_sides(monkeypatch):
    """The G1-D's own closing digits: a flask's neck (38 mm) in nip from 8 mm under to 1 mm over its axis; a 23 mm vial in tip, palm down, at none."""
    from rua.bodies.unitree_g1d_dex3 import closing as G1D

    monkeypatch.setattr(F, "closing", lambda sess: G1D)
    row = lambda k, z, p=0.0: (0, (0.0, p, 0.0), k, z, [0.046])                                            # noqa: E731
    assert FL.height(None, "left", row("nip", 0.912), 0.920, 0.038) == pytest.approx(0.9165, abs=1.1e-3)       # the middle of the stretch
    assert FL.height(None, "left", row("nip", 0.919), 0.920, 0.038) == pytest.approx(0.919, abs=1e-6)          # the hand gets no lower
    assert FL.height(None, "left", row("nip", 0.926), 0.920, 0.038) is None                                    # higher than they meet
    assert FL.height(None, "right", row("tip", 0.920), 0.920, 0.023) is None
    assert FL.height(None, "right", row("power", 0.920), 0.920, 0.070) == 0.920                                # a shape the model does not know
    rows = [row("tip", 0.920), row("nip", 0.920)]
    monkeypatch.setattr(MI, "ways", lambda *a: rows)
    assert [r[2] for r in FL.across_it(None, "left", [0.6, 0.0, 0.920], 0.023, (), ())] == ["nip"]
    rows = [row("tip", 0.920)]
    assert FL.across_it(None, "left", [0.6, 0.0, 0.920], 0.023, (), ()) == rows                            # none: as they are, and it is said
    ad = NSP(TRIED_MM={"tip": [22, 50]}, open_words=lambda k, v: k)
    monkeypatch.setattr(MI, "way_there", lambda *a: True)
    x = FL.take(NSP(ad=ad), "left", rows, [0.6, 0.0, 0.920], 37.0, 0.023)
    assert x["slips"] and "(thumb and finger do not meet on its sides there)" in FL.words({"tall_mm": 74, "where": None, "hands": {"left": x}})


def test_a_neck_is_held_straight_as_far_as_it_goes_before_the_hand_is_rolled(monkeypatch):
    for need, asked in ((0.089, False), (0.100, True)):
        lab = Lab(monkeypatch, needs={"left": need, "right": need})
        rolls = []
        monkeypatch.setattr(MI, "rolled", lambda *a: rolls.append(1) or [])
        b, t = [0.7, 0.05, 0.9], [0.7, -0.048, 0.9]                                                        # 98 mm tall; its top END_M is 8 mm
        FL.one(lab.sess, "flask", b, t, 0.039, ("p", "q"), 0.80)
        assert bool(rolls) is asked


def test_a_grip_at_the_edge_of_those_heights_only_if_there_is_no_better(monkeypatch):
    """Lab 1, 12-24: a flask's neck (38 mm) in tip 6 mm over its axis, the lowest at which the digits meet and the highest the hand is put: slipped 4 of 4; in nip 4 mm under it: held."""
    from rua.bodies.unitree_g1d_dex3 import closing as G1D

    monkeypatch.setattr(F, "closing", lambda sess: G1D)
    row = lambda k, z: (0, (0.0, 0.0, 0.0), k, z, [0.046])                                                 # noqa: E731
    tip, nip = row("tip", 0.924), row("nip", 0.912)
    assert FL.height(None, "left", tip, 0.920, 0.038) == pytest.approx(0.926, abs=1e-6) and FL.height(None, "left", tip, 0.920, 0.038, True) is None
    assert FL.height(None, "left", nip, 0.920, 0.038, True) == pytest.approx(0.9165, abs=1.1e-3)
    for rows, left in (([tip, nip], [nip]), ([tip], [tip])):
        monkeypatch.setattr(MI, "ways", lambda *a: rows)
        assert FL.across_it(None, "left", [0.6, 0.0, 0.920], 0.038, (), ()) == left


def test_the_palm_is_not_in_the_thing_it_takes(monkeypatch):
    """Lab 1, 12-24, measured there: over a flask's neck the palm is off the flask from 3 mm under the axis in nip, from 12 mm over it in tip (where the digits no longer meet)."""
    from rua.bodies.unitree_g1d_dex3 import closing as G1D

    monkeypatch.setattr(F, "closing", lambda sess: G1D)
    monkeypatch.setattr(F, "shape_points", lambda sess: {"nip": [0.1, 0.0, 0.0], "tip": [0.1, 0.0, 0.0]})
    row, asked = lambda k, z: (0, (0.0, 0.0, 0.0), k, z, [0.046]), []                                      # noqa: E731
    off = {"nip": -3, "tip": 12}

    def low_clear(bs, h, xy, zs, rows, wide, skip, opens=None, over=False):
        asked.append((over, skip, max(zs), min(zs)))
        return [next((z for z in reversed(zs) if z >= 0.920 + 1e-3 * off[k] - 1e-9), None) for k, _of, _R in rows]
    sess, p = NSP(bs="bs", ad=NSP(low_clear=low_clear)), [0.6, 0.0, 0.920]
    rows = FL.off_it(sess, "left", [row("nip", 0.912), row("tip", 0.926)], p, 0.038, ("flask",))
    assert [r[2] for r in rows] == ["nip"] and rows[0][3] == pytest.approx(0.917) and FL.height(sess, "left", rows[0], 0.920, 0.038, True) == pytest.approx(0.917, abs=1.1e-3)
    assert asked == [(True, ("flask",), pytest.approx(0.932), pytest.approx(0.912))]
    off["nip"] = 12                                                                                        # nowhere off it: a preference, not a ban (a 100 mL bottle in pinch: stood up 5 of 5 so)
    assert FL.meeting(sess, "left", [row("nip", 0.912)], p, 0.038, ("flask",)) == [row("nip", 0.912)]
    sess.ad = NSP(low_clear=lambda bs, h, xy, zs, rows, wide, skip, opens=None: 1 / 0)                     # a body without that look
    assert FL.off_it(sess, "left", [row("nip", 0.912)], p, 0.038, ()) == []
