"""HOST2_NECK_HAND: the hand that a training start has put round the neck is not a thing that sits there."""
import pytest

from rua.isaac import clearance as CL
from rua.skills import _facts as F, _neck as NK
from rua.tests.test_neck_fact_1224 import lab, thing  # noqa: F401 - the flask and its lab

ROBOT = "/World/envs/env_0/Articulations_robot/"


@pytest.fixture
def near(lab, monkeypatch):  # noqa: F811
    monkeypatch.setattr(F, "robot_root", lambda _s: [ROBOT])
    hits = {"more": (0.004, ROBOT + "left_hand_thumb_2_link", ROBOT + "left_hand_thumb_2_link/collisions")}
    monkeypatch.setattr(CL, "_rays", lambda o, _d, _l: sorted([(0.012, "/World/flask", ""), hits["more"]]))
    return lab, hits


def test_the_hand_round_the_neck(near, monkeypatch):
    s, _ = near
    assert NK.line(s, "flask", thing()).endswith("from its base to its top.")                 # as run6 told it: no hold
    monkeypatch.setenv("HOST2_NECK_HAND", "1")
    assert "a hand stands clear" in NK.line(s, "flask", thing()) and "39 mm part" in NK.line(s, "flask", thing())


def test_a_thing_round_the_neck_still_counts(near, monkeypatch):
    s, hits = near
    monkeypatch.setenv("HOST2_NECK_HAND", "1")
    hits["more"] = (0.004, "/World/envs/env_0/reflux_tube", "")
    assert NK.line(s, "flask", thing()).endswith("from its base to its top.")


def test_robot_not_found_is_as_before(near, monkeypatch):
    s, _ = near
    monkeypatch.setenv("HOST2_NECK_HAND", "1")
    monkeypatch.setattr(F, "robot_root", lambda _s: [])
    assert NK.line(s, "flask", thing()).endswith("from its base to its top.")
