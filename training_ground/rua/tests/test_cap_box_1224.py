"""HOST2_CAP_HAND_BOX (default 0): the free place for a cap where the hand that takes it up again meets no rack, tool or other vessel comes first (rua/host2/labtask/cap_box.py)."""
import pathlib
import sys
import types

import pytest

from rua.host2.labtask import cap_box as CB

ROWS = [(0, 0.105, -0.105, 0.0, 0.90), (0, 0.120, -0.120, 0.0, 0.90), (0, 0.135, -0.135, 0.0, 0.90), (1, 0.100, 0.0, 0.100, 0.80)]


def test_the_places_in_somethings_way_come_later_and_none_is_lost():
    meets = lambda x, y, z, ahead, n: x > -0.13 and z == 0.90                                           # noqa: E731 - a tool in a rack behind the first two
    assert CB.first(ROWS, (1.0, 0.0), "jar", meets) == [ROWS[2], ROWS[0], ROWS[1], ROWS[3]]             # the container's own surface before a lower one, as before
    assert CB.first(ROWS, (1.0, 0.0), "jar", lambda *a: True) == ROWS and CB.first(ROWS, (1.0, 0.0), "jar", lambda *a: False) == ROWS


@pytest.mark.parametrize("path,yes", [("/World/envs/env_0/RigidObjects_Labware_tool_tweezers_fume_hood", True), ("/World/envs/env_0/RigidObjects_Labware_methanol", True), ("/World/envs/env_0/parr_4591/base", True),
                                      ("/World/envs/env_0/RigidObjects_Labware_jar", False), ("/World/envs/env_0/RigidObjects_Labware_jar_cap", False), ("/World/envs/env_0/RigidObjects_Labware_other_cap", True),
                                      ("/World/envs/env_0/Robot/left_hand_index_1", False), ("/World/envs/env_0/RigidObjects_Labware_pad_hood_pad_P2", False), ("", False)])
def test_what_counts(path, yes):
    assert CB.counts(path, "jar") is yes


def test_the_box_lies_ahead_of_the_cap(monkeypatch):
    asked = {}

    class Scene:
        def overlap_box(self, half, at, turn, hit, _any):
            asked.update(half=half, at=at, turn=turn)
            hit(types.SimpleNamespace(rigid_body="/World/envs/env_0/RigidObjects_Labware_jar", collision=""))
            hit(types.SimpleNamespace(rigid_body="/World/envs/env_0/RigidObjects_Labware_tool_tweezers", collision=""))

    vec = lambda *a: a                                                                                  # noqa: E731
    physx = types.SimpleNamespace(get_physx_scene_query_interface=Scene)
    for name, mod in (("carb", types.SimpleNamespace(Float3=vec, Float4=vec)), ("omni", types.SimpleNamespace(physx=physx)), ("omni.physx", physx)):
        monkeypatch.setitem(sys.modules, name, mod)
    assert CB.in_box(1.0, 2.0, 0.9, (0.0, -1.0), "jar") is True
    assert asked["at"] == pytest.approx((1.0, 2.0 - 0.0595, 0.9 + 0.155)) and asked["half"] == pytest.approx((0.0595, 0.045, 0.095))
    assert asked["turn"] == pytest.approx((0.0, 0.0, -0.70711, 0.70711), abs=1e-4)


def test_off_is_the_order_as_before(monkeypatch):
    monkeypatch.delenv(CB.ENV, raising=False)
    assert not CB.on()
    monkeypatch.setenv(CB.ENV, "0")
    assert not CB.on()
    monkeypatch.setenv(CB.ENV, "1")
    assert CB.on()
    root = pathlib.Path(CB.__file__).parents[2]
    assert "    if CB.on():\n        rows = CB.first(rows," in (root / "host2/labtask/cap_spot.py").read_text()
    assert "HOST2_CAP_HAND_BOX=${HOST2_CAP_HAND_BOX:-0}" in (root / "rl_lab/host_up.sh").read_text()
