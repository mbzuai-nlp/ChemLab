"""12-17: the rule changes that followed the manual audit.  Each test holds one
rule to the code that carries it."""
from rua import where as WH
import os
import types

import pytest

from rua import api

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_place_is_judged_by_the_places_own_tolerance():
    if __import__("importlib").util.find_spec("torch") is None:
        pytest.skip("no torch in this Python")
    from rua.skills.place import judge as J

    class Inner:
        def __init__(self, nums):
            self.nums = nums
            self.scene = types.SimpleNamespace(target=lambda to, cid: types.SimpleNamespace(rest_w=(0.0, 0.0, 0.8)), cid_of={})

        def where(self, n):
            return {"place": "pad", "position": "P1"}, "pad:P1", self.nums

        def pose(self, n):
            return (0.0, 0.1, 0.8), (0, 0, 0, 1)

    ctx = {"container": "beaker", "plan": {"to": {"place": "pad", "position": "P1"}}}
    old = J.scene_name
    J.scene_name = lambda inner, cid: cid
    try:
        ok = J.check_place(Inner({"tilt_deg": 1.0, "off_centre_mm": 12.0}), ctx)
        far = J.check_place(Inner({"tilt_deg": 1.0, "off_centre_mm": 180.0, "nearest": True}), ctx)
    finally:
        J.scene_name = old
    assert ok["code"] == "OK" and ok["within_tolerance"] is True and ok["off_centre_mm"] == 12.0
    assert far["code"] == "MISPLACED" and far["success"] is False and far["within_tolerance"] is False and far["off_centre_mm"] == 180.0
    src = open(f"{WH.SNAPSHOT}/matterix_root/source/matterix_tasks/matterix_tasks/"
               "chemlab_embodied/executor.py").read() if os.path.isdir(str(WH.SNAPSHOT.parent)) else None
    if src is not None:                                               # the build marks its nearest-place fallback this way
        assert "nums.update(off_centre_mm=round(dh * 1e3, 1), nearest=True)" in src


def test_actuate_without_a_tool_plan_is_refused_not_a_host_error():
    if __import__("importlib").util.find_spec("torch") is None:
        pytest.skip("no torch in this Python")
    from rua.isaac import tool_rua as TU

    tu = TU.ToolUse.__new__(TU.ToolUse)
    tu.inner, tu.error = object(), "tool plan: not hosted {'not_hosted': ['jar']}"      # __init__ returned before a tool name was set
    r = tu.actuate("spatula_1", "scoop")
    assert r["status"] == "refused" and r["reason"] == "NO_TOOL_PLAN" and "not hosted" in r["message"]


