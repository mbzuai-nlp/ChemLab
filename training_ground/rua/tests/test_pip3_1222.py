"""12-22: a pipetting on a balance's pan is planned through the doors as the scene has them (rua/skills/pipette/scene.py doors_seen, scene_doors).
Without a simulator; the build's enclosure module is only there where the build is."""
import sys
import types

import pytest

from rua.skills.pipette import scene as SC

XPR = ({"door_left_joint": 0.0, "door_right_joint": 0.0, "door_top_joint": 0.0}, {"left": 0.0, "right": 0.0, "top": 0.0})
DOSER = ({"side_door_left_joint": 0.0, "side_door_right_joint": 0.0, "front_door_joint": 0.0, "front_door_lever_joint": 0.0}, {"front": 0.0, "side": 0.0})


def seen(world, scene):
    return SC.doors_seen(*world, scene.get)


def test_the_slides_of_a_draft_shield_stand_where_the_scene_has_them():
    st, op = seen(XPR, {"door_top_joint": 0.10913, "door_left_joint": -0.0002, "door_right_joint": 0.0})
    assert op == {"left": 0.0, "right": 0.0, "top": 0.109} and st == {"door_left_joint": 0.0, "door_right_joint": 0.0, "door_top_joint": 0.109}
    assert XPR[1]["top"] == 0.0                              # the world's own word is not written over


def test_a_joint_the_scene_does_not_know_keeps_the_worlds_word():
    world = ({"door_left_joint": 0.05, "door_right_joint": 0.05, "door_top_joint": 0.0}, {"left": 0.05, "right": 0.05, "top": 0.0})
    assert seen(world, {}) == world
    assert seen(world, {"door_top_joint": 0.1})[1] == {"left": 0.05, "right": 0.05, "top": 0.1}
    assert seen(({}, {}), {"door_top_joint": 0.1}) == ({}, {})          # an instrument without doors


def test_the_dosing_chamber_counts_its_narrower_side_and_its_front_leaf():
    st, op = seen(DOSER, {"side_door_left_joint": 0.2, "side_door_right_joint": 0.03, "front_door_joint": 0.0})
    assert op == {"front": 0.0, "side": 0.03} and st["side_door_left_joint"] == 0.2 and "front_door_joint" not in st
    st, op = seen(DOSER, {"front_door_joint": -1.2})
    assert op["front"] == pytest.approx(0.48) and st["front_door_joint"] == st["front_door_lever_joint"] == "off"


def fake(monkeypatch, joints):
    """The build's enclosure module with a world that says shut, and a scene whose joints are `joints`."""
    EN = types.ModuleType("matterix_tasks.chemlab_embodied.enclosure")
    EN.door_state = lambda world, iid: ({k: v for k, v in XPR[0].items()}, dict(XPR[1]))
    pk, top = types.ModuleType("matterix_tasks.chemlab_embodied"), types.ModuleType("matterix_tasks")
    pk.enclosure, top.chemlab_embodied = EN, pk
    for n, m in (("matterix_tasks", top), ("matterix_tasks.chemlab_embodied", pk), ("matterix_tasks.chemlab_embodied.enclosure", EN)):
        monkeypatch.setitem(sys.modules, n, m)

    def value(iid, j):
        if j not in joints.get(iid, {}):
            raise KeyError(j)
        return joints[iid][j]
    runner = types.SimpleNamespace(joint_value=value)
    return EN, types.SimpleNamespace(attach_gestures=lambda: types.SimpleNamespace(runner=runner))


def test_only_while_it_is_planned(monkeypatch):
    EN, inner = fake(monkeypatch, {"mt_xpr204e": {"door_top_joint": 0.109}})
    said = EN.door_state
    with SC.scene_doors(inner):
        assert EN.door_state(None, "mt_xpr204e")[1]["top"] == 0.109
        assert EN.door_state(None, "another_balance")[1]["top"] == 0.0          # not in the scene: the world's word
    assert EN.door_state is said
    with pytest.raises(ValueError):
        with SC.scene_doors(inner):
            raise ValueError("no plan")
    assert EN.door_state is said                             # also after a plan that failed


def test_without_a_scene_to_ask_the_world_is_believed(monkeypatch):
    EN, _inner = fake(monkeypatch, {})
    said = EN.door_state
    with SC.scene_doors(types.SimpleNamespace()):
        assert EN.door_state is said
