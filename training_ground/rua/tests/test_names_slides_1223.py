"""locate() finds the part it lists: a sliding part without a handle (the Parr's vessel and lid: 61 refusals in run3, "has no part or key 'lid'; its moving parts: lid"), and
"grip of door_left of X" is read as door_left's grip (13 refusals, "no part or key 'of_door_left'")."""
import json
import types

import numpy as np
import pytest

from rua.host2.vision import names as NM

E = "/World/envs/env_0/Articulations_"
B = [E + "Equipment_parr_4591/base_link", E + "Equipment_parr_4591/vessel", E + "Storage_glassware_cabinet/door_left"]
J = {"parr_4591": ["lid_joint", "vessel_joint"], "glassware_cabinet": ["door_left_joint", "door_right_joint"]}
LEAF = {"c": np.array([1.0, 2.0, 0.5]), "ax": list(np.eye(3)), "h": [0.061, 0.061, 0.1]}


@pytest.fixture
def lab(monkeypatch):
    from rua.skills import _facts as AF

    s = types.SimpleNamespace(inner=types.SimpleNamespace(scene=types.SimpleNamespace(containers={})), ctx={},
                              step={"verb_class": "door", "instrument": "parr_4591", "instruction": "Close the vessel of parr_4591 to 0.000 m.", "gesture": {"part": "vessel", "joint": "vessel_joint"}})
    monkeypatch.setattr(NM, "_scene_key", lambda s, idx, o: o if o in idx.big else None)
    monkeypatch.setattr(NM, "_place_target", lambda *a: None)
    monkeypatch.setattr(NM, "_o0", lambda s: np.array([10.0, 0.0, 0.0]))
    monkeypatch.setattr(NM, "panel_keys", lambda iid: {})
    monkeypatch.setattr(NM, "_joints", lambda s, k: J[k])

    def geometry(s, key, joint, unit=None):
        return {"type": "prismatic", "leaf": LEAF} if key == "parr_4591" else {"type": "revolute", "leaf": LEAF, "grip": dict(LEAF, h=[0.01, 0.01, 0.2]), "joint": joint}
    monkeypatch.setattr(AF, "part_geometry", geometry)
    return s, NM.Index(s, B)


@pytest.mark.parametrize("name", ["vessel of parr_4591", "the vessel of the parr_4591", "vessel", "lid of parr_4591", "door of parr_4591", "handle of parr_4591", "parr_4591:lid", "grip of vessel of parr_4591"])
def test_a_sliding_part_without_a_handle_is_the_part_itself(lab, name):
    t = NM.one(*lab, name)
    assert "why" not in t and t["box"]["c"] == [11.0, 2.0, 0.5] and t["box"]["h"] == [0.061, 0.061, 0.1] and t["kind"] == "a sliding part without a handle" and json.dumps(t)


@pytest.mark.parametrize("name", ["door_left of glassware_cabinet", "grip of door_left of glassware_cabinet", "the handle of the door_left of glassware_cabinet"])
def test_the_grip_of_a_named_leaf(lab, name):
    t = NM.one(*lab, name)
    assert t["name"] == "door_left of glassware_cabinet" and t["kind"] == "grip of a moving part"


def test_what_is_not_there_is_said_as_before(lab):
    assert "has no part or key 'top'; its moving parts: door_left, door_right" in NM.one(*lab, "top of glassware_cabinet")["why"]
    assert NM._split("offset of x") == ("offset", "x") and NM._split("cap of x") == ("cap", "x")
