"""HOST2_SAY_ALL: three lines of the start facts say what was measured and what was left out (rua/skills/_say_all.py)."""
import math
import types

import numpy as np
import pytest

from rua.host2.manual import OTHER_BODY_WORDS
from rua.skills import _facts as F
from rua.skills import _say_all as SA
from rua.skills.door import swing as SW


# ------------------------------------------------------------------------------------------------ 1 the free space
def room(monkeypatch, boxes):
    """level lines against upright boxes [(name, x lo, x hi, y lo, y hi, z lo, z hi)]"""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB
    asked = []

    def rays(o, d, length):
        asked.append((round(float(o[2]), 4), float(length)))
        out = []
        for n, *b in boxes:
            lo, hi = 0.0, float(length)
            for k in range(3):
                a, z = b[2 * k], b[2 * k + 1]
                if abs(d[k]) < 1e-12:
                    if not a <= o[k] <= z:
                        lo = 9.0
                    continue
                t = sorted(((a - o[k]) / d[k], (z - o[k]) / d[k]))
                lo, hi = max(lo, t[0]), min(hi, t[1])
            if lo <= hi:
                out.append((lo, f"/World/envs/env_0/{n}/body", f"/World/envs/env_0/{n}/body/mesh"))
        return sorted(out)

    monkeypatch.setattr(CL, "_rays", rays)
    monkeypatch.setattr(CL, "_skip", lambda inner, names: [f"/World/envs/env_0/{n}" for n in names])
    monkeypatch.setattr(OB, "env_origin", lambda inner: np.zeros(3))
    return asked


BOTTLE = dict(top_w=np.array([0.5, 0.0, 1.10]), mid_w=np.array([0.5, 0.0, 1.0]), r=0.03)                # 200 mm tall, on a bench at 0.90


def side(monkeypatch, boxes, **k):
    room(monkeypatch, boxes)
    got, foot = SA.around(None, np.eye(4), BOTTLE["top_w"], BOTTLE["mid_w"], BOTTLE["r"], k.get("skip", ()))
    assert foot == pytest.approx(0.02)
    return {n: r for n, r in got if r is not None}


def test_a_thing_between_two_of_the_old_lines(monkeypatch):
    """a stand 40 mm wide, 200 mm off, 16 deg beside +x: +x and +x+y both went by it"""
    a = math.radians(16.0)
    x, y = 0.5 + 0.25 * math.cos(a), 0.25 * math.sin(a)
    stand = ("Stand", x - 0.02, x + 0.02, y - 0.02, y + 0.02, 0.90, 1.10)
    old = room(monkeypatch, [stand])
    from rua.isaac import clearance as CL
    for _n, deg in CL.DIRS:
        d = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0.0])
        assert CL._rays(BOTTLE["mid_w"] + d * 0.032, d, 0.4) == []
    assert len(old) == 8
    s = side(monkeypatch, [stand])
    assert set(s) == {"+x"} and 180 < s["+x"][0] < 215 and s["+x"][1] == "Stand/body"


def test_a_low_thing_and_a_high_one(monkeypatch):
    """a dish 60 mm high on one side, a shelf at the bottle's neck on the other: neither is at its middle; the bench it stands on is not named, nor is what is over it"""
    s = side(monkeypatch, [("Bench", -5, 5, -5, 5, 0.80, 0.90), ("Lip", 0.55, 0.60, -0.1, 0.1, 0.90, 0.915), ("Dish", 0.70, 0.80, -0.05, 0.05, 0.90, 0.96),
                           ("Shelf", 0.0, 0.40, -0.2, 0.2, 1.08, 1.12), ("Hood", -5, 5, -5, 5, 1.2, 1.3)])
    assert s["+x"][1] == "Dish/body" and s["+x"][0] == pytest.approx(168, abs=2)
    assert s["-x"][1] == "Shelf/body" and s["-x"][0] == pytest.approx(68, abs=2) and "+y" not in s


def test_its_own_cap_is_not_named_and_the_nearest_wins(monkeypatch):
    s = side(monkeypatch, [("cap", 0.535, 0.55, -0.02, 0.02, 1.0, 1.1), ("Far", 0.80, 0.85, -0.2, 0.2, 0.9, 1.1), ("Near", 0.70, 0.75, 0.0, 0.05, 0.9, 1.1)], skip=("cap",))
    assert s["+x"][1] == "Near/body" and s["+x"][0] == pytest.approx(168, abs=3)


@pytest.mark.parametrize("wall", (lambda d: 0.0, lambda d: 0.0 if d[0] > 0.95 else 0.06), ids=("all round", "on one side"))
def test_no_ray_of_length_0(monkeypatch, wall):
    """a vial in a rack's hole: the first ray starts inside the wall; PhysX refuses every ray of length 0 with an error line and is silent for good after 1,000 (424 a look)"""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB
    sent = []

    def rays(o, d, reach):
        sent.append(float(reach))
        return [(wall(d), "rack")] if wall(d) <= reach else []
    monkeypatch.setattr(CL, "_skip", lambda inner, names: ())
    monkeypatch.setattr(OB, "env_origin", lambda inner: np.zeros(3))
    monkeypatch.setattr(CL, "_rays", rays)
    monkeypatch.setattr(CL, "first_other", lambda hits, skip: next(iter(hits), None))
    out, _ = SA.around(None, np.eye(4), (0, 0, 0.058), (0, 0, 0.029), 0.0137, ())
    assert min(sent) > 0.0 and dict(out)["+x"] == (0.0, "rack") and len(out) == 8 and all(h[0] == (0.0 if wall(np.array([-1.0, 0.0, 0.0])) == 0.0 else 60.0) for n, h in out if n == "-x")


@pytest.mark.parametrize("h", (0.004, 0.02, 0.18, 0.6))
def test_the_heights_stay_on_the_thing(h):
    t = [x * h for x in SA.heights([0, 0, 0], [0, 0, h])]
    assert 2 <= len(t) <= SA.LEVELS and 0.0 < t[0] <= SA.FOOT_M + 1e-9 and t[-1] < h and all(b > a for a, b in zip(t, t[1:]))
    assert SA.heights([0, 0, 1], [0, 0, 1]) == [0.0]


def text(monkeypatch, sw, boxes, mid=100.0):
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB
    room(monkeypatch, boxes)
    monkeypatch.setattr(OB, "T_world_base", lambda inner: np.eye(4))
    monkeypatch.setattr(CL, "measure", lambda *a, **k: {"up_c": None, "up_ring": [(n, None) for n, _d in CL.DIRS], "side": [(n, None) for n, _d in CL.DIRS], "ring_mm": 60.0})
    monkeypatch.setenv("HOST2_SAY_ALL", sw)
    return F.space(types.SimpleNamespace(inner=None), "bottle", BOTTLE["top_w"], np.array([0, 0, 1.0]), 0.03, BOTTLE["mid_w"], (), mid)


def test_the_line(monkeypatch):
    dish = [("Dish", 0.70, 0.80, -0.05, 0.05, 0.90, 0.96)]
    assert "from its wall, 100 mm above its base): nothing within 400 mm in any direction. " in text(monkeypatch, "0", dish)
    s = text(monkeypatch, "1", dish)
    assert "from its wall, the nearest thing in each eighth of the circle, at every height from 20 mm above its base to its top): +x 168 mm (Dish" in s and "; the other directions more than 400 mm. " in s
    assert "nothing within 400 mm in any direction" in text(monkeypatch, "1", [])
    assert "each eighth of the circle, over its height): " in text(monkeypatch, "1", dish, None)
    assert not OTHER_BODY_WORDS.search(s)


def test_a_tube_in_a_rack_is_looked_at_where_it_is_free():
    """mid_w is then the middle of the free part (item_space), 150 mm above its base, 30 mm under its top: the lines start over the rack"""
    assert SA.level_words(0.015, 150.0, 0.030).endswith("at every height from 135 mm above its base to its top")


# ------------------------------------------------------------------------------------------------ 2 the leaf and the robot's arms
def leaf():
    """a leaf 0.62 m long, hinge at the origin, along +y when shut; it opens toward -x"""
    return SW.Part("revolute", (0, 0, 0), (0, 0, 1.0), [((0.0, 0.31, 1.0), np.eye(3), (0.012, 0.31, 0.4))], opens=1.0)


def balls(**at):
    """the robot's links as balls of 40 mm"""
    def hits(c, R, h):
        return [n for n, p in at.items() if np.linalg.norm(np.maximum(np.abs(np.asarray(R).T @ (np.asarray(p, float) - c)) - h, 0.0)) < 0.04]
    return hits


@pytest.mark.parametrize("at,said", [
    (dict(torso_link=(-1.0, 0.3, 1.0), left_hand_palm_link=(-1.0, 0.0, 1.0)), " Nor does it meet the arms and hands where they are now."),
    (dict(left_hand_thumb_2_link=(-0.42, 0.42, 1.0)), " Of the arms and hands, where they are now, it would meet the left hand once the leaf has turned to 4"),
    (dict(right_elbow_link=(-0.3, 0.0, 1.0)), " Of the arms and hands, where they are now, it would meet the right arm once the leaf has turned to 8"),
    (dict(left_wrist_yaw_link=(0.0, 0.3, 1.0), right_hand_palm_link=(-0.42, 0.42, 1.0)), "it would meet the left arm at once and the right hand once the leaf has turned to 4"),
])
def test_arms_and_hands_are_named(at, said):
    s = SA.limbs_line(leaf(), 0.0, math.radians(110), balls(**at), SW.NOT_BODY)
    assert said in s and s.endswith(".") and "_" not in s


def test_the_words_go_with_the_sentence_before():
    far = balls(left_hand_palm_link=(-1.0, 0.0, 1.0))
    assert SA.limbs_line(leaf(), 0.0, 1.9, far, SW.NOT_BODY, False) == " The arms and hands, where they are now, are not in its way."
    assert SA.limbs_line(leaf(), 0.0, 1.9, None, SW.NOT_BODY) == ""
    assert SA.limbs_line(leaf(), 0.0, 1.9, balls(torso_link=(-0.3, 0.3, 1.0)), SW.NOT_BODY, False).startswith(" The arms and hands")          # the body is the sentence before's


def test_every_link_left_out_is_named():
    """whatever body_hits leaves out for the first sentence is asked for the second"""
    for n in ("left_shoulder_pitch_link", "right_elbow_link", "left_wrist_roll_link", "right_hand_index_0_link", "left_arm_base"):
        assert any(w in n for w in SW.NOT_BODY)
        assert SA.limb(n) in SA.limbs_line(leaf(), 0.0, 1.9, balls(**{n: (-0.42, 0.42, 1.0)}), SW.NOT_BODY)


# ------------------------------------------------------------------------------------------------ 3 the [target] line of a place
FACTS = ("- The place pan is at [0.44, 0.04, 1.108]. Held as now the right hand does not get there: the right hand index 1 would be 3 mm inside the balance. From here it does not stand clear at that exact point"
         " turned about the upright by any other angle (30 deg apart) either. With its base centre 45 mm above that point the hand stands clear as it is turned now: that hand's xyz is then [0.351, 0.048, 1.273]%s.")


@pytest.mark.parametrize("sw", ("0", "1"))
def test_the_drivers_form(monkeypatch, sw):
    from rua.host2 import first_text as FT
    monkeypatch.setenv("HOST2_SAY_ALL", sw)
    now = {"kind": "place"}
    line = "[target] the boat goes to pan (its base centre there: [0.44, 0.04, 1.108]); from its base centre to the place: [0.1, 0.0, 0.0]"
    free, no = (FT.target(line, FACTS % w, now) for w in ("", " (no way to it was found from where it is now)"))
    assert free.endswith("once the right hand is at [0.351, 0.048, 1.273], turned as now")
    assert no == free + (SA.NO_WAY if sw == "1" else "")


@pytest.mark.parametrize("sw", ("0", "1"))
def test_the_simulators_form(monkeypatch, sw):
    monkeypatch.setenv("HOST2_SAY_ALL", sw)
    assert F._no_way({"free": True}) == "" and F._no_way({"free": False}) == (SA.NO_WAY if sw == "1" else "")


@pytest.mark.parametrize("sw", ("0", "1"))
@pytest.mark.parametrize("free", (True, False))
def test_hand_at_says_it_in_both_lines(monkeypatch, sw, free):
    """the whole way: the facts' sentence is as before, the [target] line gets what it says in brackets"""
    from rua.skills import _clear_turn as CT
    monkeypatch.setenv("HOST2_SAY_ALL", sw)
    monkeypatch.setenv("HOST2_PLACE_HAND_AT", "1")
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(F, "hand_of", lambda sess, d: "right")
    monkeypatch.setattr(F, "model_xyz", lambda sess, h: [0.4, -0.2, 1.05])
    monkeypatch.setattr(F, "clear_turn", lambda *a, **k: (0, ("the right hand index 1 would be 3 mm inside the balance", [])))
    monkeypatch.setattr(CT, "beside", lambda *a, **k: {"turn": 0, "free": free, "off": (0.0, 0.0, 0.045)})
    monkeypatch.setattr(F, "turned_pose", lambda *a, **k: ((0, 0, 0), np.zeros(3)))
    sess = types.SimpleNamespace(ad=types.SimpleNamespace(), bs=None, inner=None, ctx={})
    s = F.hand_at(sess, dict(n="boat", base=np.array([0.5, -0.2, 1.0]), top=np.array([0.5, -0.2, 1.036]), tilt=0.0), [0.65, 0.41, 1.0])
    stop = sess.ctx["place_turn"]["stop"]
    assert "With its base centre 45 mm above that point the hand stands clear" in s and ("(no way to it was found from where it is now)" in s) == (not free)
    assert "once the right hand is at [0.550, 0.410, 1.095], turned as now" in stop and stop.endswith(SA.NO_WAY) == (sw == "1" and not free)
