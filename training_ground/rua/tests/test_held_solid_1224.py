"""HOST2_HELD_SOLID: what a hand holds goes round the robot's own body (rua/bodies/_twohand/held_solid.py)."""
import numpy as np
import pytest

from rua.bodies._twohand import around as AR, held_solid as HS
from rua.bodies._twohand.worldcontact import solid_pair

PALM = {s: f"{s}_hand_palm_link" for s in ("left", "right")}


def test_off_is_as_before(monkeypatch):
    monkeypatch.setenv("HOST2_HELD_SOLID", "0")
    b = {"solid": solid_pair, "palms": {s: (PALM[s], (0.1, 0, 0)) for s in PALM}}
    assert HS.fit(b) is b and HS.part("Pitching_Link") == ""


def test_on_the_held_thing_meets_the_body_but_not_its_own_hand(monkeypatch):
    monkeypatch.setenv("HOST2_HELD_SOLID", "1")
    b = HS.fit({"solid": solid_pair, "palms": {s: (PALM[s], (0.1, 0, 0)) for s in PALM}}); f, h = b["solid"], b["palms"]["right"][0]
    assert h == PALM["right"] and hash(h) == hash(PALM["right"]) and b["palms"]["right"][1] == (0.1, 0, 0)
    for l in ("Pitching_Link", "Yaw_Link", "LZ_ot_Link", "AGV_link", "torso_link", "head_link", "right_elbow_link", "right_shoulder_yaw_link", "left_elbow_link", "left_hand_palm_link"):
        assert f(h, l) and f(l, h), l
    for l in ("right_hand_palm_link", "right_hand_thumb_2_link", "right_wrist_yaw_link", "right_wrist_pitch_link"):
        assert not f(h, l) and not f(l, h), l


def test_on_the_hand_itself_is_as_before(monkeypatch):
    monkeypatch.setenv("HOST2_HELD_SOLID", "1")
    f = HS.fit({"solid": solid_pair, "palms": {s: (PALM[s],) for s in PALM}})["solid"]
    names = ("Pitching_Link", "LZ_ot_Link", "AGV_link", "torso_link", "head_link", "right_elbow_link", "left_elbow_link", PALM["left"], PALM["right"], "right_hand_index_1_link")
    assert all(f(a, b) == solid_pair(a, b) for a in names for b in names)


def test_a_body_whose_links_all_pass_is_left_alone(monkeypatch):
    monkeypatch.setenv("HOST2_HELD_SOLID", "1")
    b = {"solid": None, "palms": {}}
    assert HS.fit(b) is b


@pytest.mark.parametrize("v,seen", [("0", False), ("1", True)])
def test_the_finders_picture_has_the_waist_solid_for_what_is_held(monkeypatch, v, seen):
    """A ball held out in front of the waist: through it with 0, met with 1 (Scene as the finder builds it)."""
    monkeypatch.setenv("HOST2_HELD_SOLID", v)
    b = HS.fit({"solid": solid_pair, "palms": {"right": (PALM["right"], (0, 0, 0))}})
    kids = {"base": [dict(name="slide", type="prismatic", child=PALM["right"], xyz=np.zeros(3), R0=np.eye(3), axis=[1.0, 0, 0])]}
    mv = AR.Moving({"root": "base", "kids": kids}, {"slide": 0.0}, ["slide"], [-1.0], [1.0])
    ball = np.array([[0.0, 0.0, 0.0, 0.02]]); lk = b["palms"]["right"][0]
    piece = ("Pitching_Link", (AR.BALL, np.zeros((0, 4)), np.array([0.3, 0.0, 0.0]), np.zeros(3), 0.05, 0.0, np.array([0.25, -0.05, -0.05]), np.array([0.35, 0.05, 0.05])))
    sc = AR.Scene(mv, {PALM["right"]: ball}, [("cup", lk, ball)], [piece], [], (np.eye(3), np.zeros(3)), b["solid"], ("right",))
    assert bool(sc.solid[1, 0]) is seen and not sc.solid[0, 0]


def test_the_arm_that_carries_it_is_named_not_the_held_thing(monkeypatch):
    from types import SimpleNamespace as N

    monkeypatch.setenv("HOST2_HELD_SOLID", "1")
    links = ["right_elbow_link", "left_elbow_link", "held cup"]
    sc = N(links=links, on=["right_elbow_link", "left_elbow_link", HS.Hangs(PALM["right"])], ids=[3, "Pitching_Link"] + links)
    assert HS.carrier(sc, 0, 4) == ("the right forearm", "held cup")
    assert HS.carrier(sc, 1, 4) is None and HS.carrier(sc, 2, 1) is None and HS.carrier(sc, 0, 0) is None      # the other arm; the waist; a thing of the room: named as before
    monkeypatch.setenv("HOST2_HELD_SOLID", "0")
    assert HS.carrier(sc, 0, 4) is None
