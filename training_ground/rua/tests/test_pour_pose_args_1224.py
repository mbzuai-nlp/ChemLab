"""HOST2_POUR_POSE_ARGS: the hand's turn at a told place over the mouth, by the names move() takes it by."""
import re

from rua.skills import _now as NW
from rua.skills.pour import more as PM

D = {"lip": [0.49, 0.11, 1.26], "mouth": [0.43, -0.45, 1.13], "no": "that is out of the arm's reach by 14 mm", "side_mm": 566.0, "open_mm": 17.0,
     "fits": {"turn": -30, "hand_at": [0.438, -0.452, 1.25], "ypr": [-30, 15, 0]}, "leaned": {"lean": 60.0, "way": "to the left", "at_mm": 100.0, "hand_at": [0.7, -0.07, 1.15], "ypr": [-20, 15, 1]}}


def line(**kw):
    return PM.place_words(dict(D, **kw), "right", "waste_org_1", NW.xyz, NW.vec, NW.num)


def test_off_the_words_stay():
    assert "with the hand at [0.438, -0.452, 1.250], ypr [-30, 15, 0]" in line() and "ypr [-20, 15, 1]" in line()


def test_on_the_arguments_are_named():
    t = line(pose_args=True)
    assert "with the hand at [0.438, -0.452, 1.250], yaw_deg -30, pitch_deg 15, roll_deg 0" in t and "yaw_deg -20, pitch_deg 15, roll_deg 1" in t and "ypr" not in t
    assert re.sub(r"yaw_deg (-?\d+), pitch_deg (-?\d+), roll_deg (-?\d+)", r"ypr [\1, \2, \3]", t) == line()      # nothing else changes


def test_switch(monkeypatch):
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    assert not PM.pose_args_on()
    monkeypatch.setenv("HOST2_POUR_POSE_ARGS", "1")
    assert PM.pose_args_on()
