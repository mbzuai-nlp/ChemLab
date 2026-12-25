"""The short manual (what the policy reads) names every hand shape the body has, with places that agree with the hand's own model (12-22: the shapes
tip and nip were in the body and not in the text, so the policy could not know the two grips small vials and small caps need)."""
import numpy as np

from rua.bodies.unitree_g1d_dex3 import kin, manual, spec as S

JOINTS = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")


def meeting_point(shape, u, k=kin.Kin()):
    """Where the pads of a shape meet, left hand, hand frame from the palm link's origin (x ahead, y left, z up with the palm down)."""
    o, c = (np.array(S.SHAPES[shape][w], float) for w in ("open", "closed"))
    v = (o + (c - o) * u) * np.array([1, 1, 1, -1, -1, -1, -1])           # the left hand's fingers close towards negative angles
    T, _ = k.fk({f"left_hand_{j}_joint": float(x) for j, x in zip(JOINTS, v)})
    R0, p0 = T["left_hand_palm_link"]
    table = S.SHAPE_PADS.get(shape, S.PAD_POINTS)

    def pad(f):
        link, loc = table[f]
        R, p = T[f"left_hand_{link}_link"]
        return R0.T @ (p + R @ np.array(loc) - p0)
    opp = S.OPPOSING.get(shape, ("index", "middle"))
    t, f = pad("thumb"), sum(pad(x) for x in opp) / len(opp)
    m = (t + f) / 2                                                       # link frame: x ahead, y out of the back of the hand, z to the index finger
    return np.array([m[0], -m[2], m[1]]), float(np.linalg.norm(t - f))


def test_every_shape_is_in_the_short_manual():
    d = manual.short("pick")
    for name in S.SHAPES:
        assert f"{name} (" in d["robot"] or f" {name} " in d["robot"], name


def test_places_in_the_text_agree_with_the_model():
    p, gap = meeting_point("pinch", 0.8)
    assert np.allclose(p, S.PINCH_POINT_HAND_M, atol=0.001) and gap < 0.001           # the check of the check: the pinch's numbers are old and measured
    p, _ = meeting_point("nip", 0.5)
    assert np.allclose(p, S.NIP_POINT_HAND_M, atol=0.001)
    p, _ = meeting_point("tip", 0.5)
    assert np.allclose(p, S.GRIP_AT["tip"], atol=0.010)                              # measured on a standing vial, not the pads' own middle


def test_cap_steps_get_the_measured_facts_and_others_do_not():
    assert "turns with the hand" in manual.short("uncap")["robot"] and manual.short("recap")["robot"] == manual.short("uncap")["robot"]
    assert "turns with the hand" not in manual.short("press")["robot"]


def test_a_regripping_turn_says_how_far_the_hand_can_go():
    from rua.host2.step_session import say
    s = say({"control": "turn", "hand": "right", "angle_deg": 450, "regrip": True},
            {"status": "reached", "turned_deg": 450.0, "grips": 5, "arc_deg": [-84.0, 47.0], "cap_count_deg": 444.0, "cap_needed_deg": 450.0, "cap_gripped": True})
    assert "in 5 grips" in s and "from -84 to +47 deg" in s and "444 of 450 deg (gripped)" in s
    assert "of where it began" not in say({"control": "turn", "hand": "right", "angle_deg": 20}, {"status": "reached", "turned_deg": 20.0})
