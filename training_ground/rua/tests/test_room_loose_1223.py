"""HOST2_ROOM_LOOSE: the room's own loose bottles are called by their name, its benches and walls as before (lab 1 k 57: bromobenzene_100ml 17 mm beside dodecane_100ml)."""
import pytest

from rua.host2 import room_loose as RL
from rua.host2.manual import agent_facts
from rua.host2.step_session import thing
from rua.isaac import clearance as CL

BOTTLE = "/World/envs/env_0/L6Room_l6_room/L6/Labware/bromobenzene_100ml_cap"
WALL = "/World/envs/env_0/L6Room_l6_room/L6/Storage/shelf_2/board"


@pytest.fixture
def switch(monkeypatch):
    RL.install()
    return lambda v: monkeypatch.setenv(RL.ENV, v)


def test_an_answer(switch):
    for n in ("L6Room_l6_room/L6/Labware/bromobenzene_100ml_cap", "Labware/bromobenzene_100ml", "L6Room_l6_room/L6/Labware/bromobenzene_100ml_cap/collisions/c004/mesh"):
        switch("0")
        assert thing(n) == "the bench or another fixed part of the room"
        switch("1")
        assert thing(n) == "the room's loose bromobenzene_100ml"
    for n in ("L6Room_l6_room", "L6Room_l6_room/L6", "Geometry/wall_3", "L6/Storage/shelf_2", "Colliders/c1"):
        assert thing(n) == "the bench or another fixed part of the room"
    assert thing("dodecane_100ml") == "dodecane_100ml"


def test_a_ray(switch):
    switch("0")
    was = CL.body_label(BOTTLE, BOTTLE + "/collisions/c004")
    assert was == "L6Room_l6_room/L6" and agent_facts(f"- +y 17 mm to {was}") == "- +y 17 mm to the room's bench, wall or shelf"
    switch("1")
    assert agent_facts(f"- +y 17 mm to {CL.body_label(BOTTLE, BOTTLE + '/collisions/c004')}") == "- +y 17 mm to the room's loose bromobenzene_100ml"
    assert CL.body_label(WALL, "") == "L6Room_l6_room/L6" and agent_facts(f"- +y 17 mm to {CL.body_label(WALL, '')}") == "- +y 17 mm to the room's bench, wall or shelf"
    assert CL.body_label("/World/envs/env_0/RigidObjects_Labware_dodecane_100ml/Labware/x", "") == "dodecane_100ml/Labware"      # the lab's own things as before
    assert CL.first_other([(0.017, BOTTLE, BOTTLE + "/collisions/c004")], [])[1].startswith("L6Room")                              # code that asks for the room by its first part is served as before


def test_the_first_texts_short_name(switch):
    from rua.host2.first_text import _named

    switch("1")
    ls = [agent_facts("- a L6Room_l6_room/L6, b L6Room_l6_room/L6/Labware/tissue_box_scan_03"), agent_facts("- c L6Room_l6_room/L6")]
    assert _named(ls) == ["- a the room's bench, wall or shelf, b the room's loose tissue_box_scan_03", "- c the room"]
