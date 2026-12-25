"""HOST2_LEAF_RESTS (rua/skills/door/wide.rests): the start text of a cupboard's door says from where on its leaf stands against the room."""
import math
from types import SimpleNamespace as NS

import pytest

from rua.skills.door import wide as WD

G = {"joint": "door_right_joint", "part": "door_right", "target": 1.5708}


def at(monkeypatch, met):
    """met(deg) -> the names touching() gives there."""
    asked = []
    monkeypatch.setattr(WD, "touching", lambda inner, iid, j, v, lk=None: asked.append(math.degrees(v)) or met(round(math.degrees(v))))
    return asked


def test_it_names_the_first_degree_at_which_something_of_the_room_is_there(monkeypatch):
    monkeypatch.setenv("HOST2_LEAF_RESTS", "1")
    at(monkeypatch, lambda d: ["L6Room_l6_room"] if d >= 102 else [])
    assert WD.rests(NS(inner=None), "gas_cabinet_flammable", "door_right_joint", G) == (
        "Turned on past the asked value, the leaf stands against the bench or another fixed part of the room from 102 deg on; there it does not count.")
    at(monkeypatch, lambda d: ["L6Room_l6_room"] if d <= -102 else [])
    assert "from 102 deg on" in WD.rests(NS(inner=None), "x", "j", dict(G, target=-1.5708))


@pytest.mark.parametrize("met", [lambda d: [], lambda d: ["the right hand (index 1)", "the left arm (wrist yaw)", "Robot"], lambda d: None])
def test_nothing_is_said_of_a_free_leaf_of_the_robot_or_where_it_cannot_be_read(monkeypatch, met):
    monkeypatch.setenv("HOST2_LEAF_RESTS", "1")
    at(monkeypatch, met)
    assert WD.rests(NS(inner=None), "x", "j", G) is None


def test_nothing_is_asked_without_the_switch(monkeypatch):
    monkeypatch.delenv("HOST2_LEAF_RESTS", raising=False)
    asked = at(monkeypatch, lambda d: ["L6Room_l6_room"])
    assert WD.rests(NS(inner=None), "x", "j", G) is None and not asked
