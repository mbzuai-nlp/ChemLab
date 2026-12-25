"""HOST2_XRD_STAGE: the diffractometer's stage with the plate lengthwise; numbers only, no simulator."""
from rua import where as WH
import copy
import json
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from rua.host2 import xrd_stage as XS

DATA = f"{WH.SNAPSHOT}/matterix_root/source/matterix_assets/data/chemsim_articulated"
URDF = DATA + "/rigaku_miniflex600/controls/model.urdf"
pytestmark = pytest.mark.skipif(not os.path.exists(URDF), reason="asset library not on this machine")


def rows():
    out = []
    for link in ET.parse(URDF).getroot().findall("link"):
        if link.get("name") == XS.LINK:
            for c in link.findall("collision"):
                o, g = c.find("origin"), c.find("geometry")[0]
                assert g.tag == "box"
                out.append((tuple(float(v) for v in o.get("xyz").split()), tuple(float(v) for v in o.get("rpy").split()), tuple(float(v) for v in g.get("size").split())))
    return out


def test_every_part_is_one_box_of_the_asset_as_shipped():
    R = rows()
    for n, ((c, s), _new) in XS.PARTS.items():
        hit = [r for r in R if np.abs(np.array(r[0]) - c).max() < 1e-4 and np.abs(np.array(r[2]) - s).max() < 1e-4]
        assert len(hit) == 1, n
        assert XS.which(c) == n and XS.which(_new[0], new=True) == n
    assert len(R) == len(XS.PARTS) + 1 and sum(XS.which(r[0]) is None for r in R) == 1          # the block under the stage stays


def test_as_shipped_the_plate_lies_across_and_9_mm_stay_out():
    L, W, T = XS.PLATE_M
    ch = XS.channel(rows())
    assert ch["width"] == pytest.approx(L + 0.002) and ch["under_lips"] == pytest.approx(T + 0.001) and ch["lip_gap"] < L
    assert ch["stop_at"] - W - ch["rails_from"] == pytest.approx(-0.009)          # the plate's near edge 9 mm in front of the rails


def test_here_the_plate_goes_in_lengthwise_with_the_same_play():
    L, W, T = XS.PLATE_M
    new, n = XS.moved_rows(rows())
    assert n == len(XS.PARTS)
    ch = XS.channel(new)
    assert ch["width"] == pytest.approx(W + 2 * XS.PLAY_M) and ch["under_lips"] == pytest.approx(T + XS.LIP_GAP_M)
    assert ch["lip_gap"] < W - 0.003                                               # the lips reach over both long edges
    assert ch["stop_at"] == pytest.approx(L / 2 + 0.0005)                          # the plate's middle on the slot's point, 0.5 mm of play behind it
    assert -L / 2 - ch["rails_from"] == pytest.approx(-XS.OUT_M) and XS.OUT_M >= 0.026 + 0.001          # a finger is 26 mm wide
    assert ch["floor_width"] <= W - 0.004 and ch["floor_top"] == pytest.approx(-T)  # fingertips beside the long edges pass the floor; the slot's height stays
    assert XS.moved_rows(new)[1] == 0                                              # a second time changes nothing
    for (c0, r0, s0), (c1, r1, s1) in zip(rows(), new):
        assert r0 == r1 and (XS.which(c0) is not None or (c0, s0) == (c1, s1))


def test_the_parts_do_not_run_into_each_other_or_the_plate():
    L, W, T = XS.PLATE_M
    new, _n = XS.moved_rows(rows())
    plate = (np.array([-W / 2, -L / 2, -T]), np.array([W / 2, L / 2, 0.0]))
    for c, r, s in new:
        if abs(r[0]) > 0.01:
            continue
        lo, hi = np.array(c) - np.array(s) / 2, np.array(c) + np.array(s) / 2
        assert not bool(np.all(lo < plate[1] - 1e-6) and np.all(hi > plate[0] + 1e-6)), (c, s)


def test_the_slot_is_turned_once_and_only_this_one():
    T = json.load(open(DATA + "/slots_index.json"))
    assert XS.ASSET in T
    was = copy.deepcopy(T)
    assert XS.turn_slot(T) is True and XS.turn_slot(T) is False
    s = next(x for x in T[XS.ASSET]["slots"] if x["name"] == XS.SLOT)
    s0 = next(x for x in was[XS.ASSET]["slots"] if x["name"] == XS.SLOT)
    assert s["rot_link"] == XS.TURN and s0["rot_link"] == [0.0, 0.0, 0.0, 1.0] and s["pos_link"] == s0["pos_link"] and s["capture_m"] == s0["capture_m"]
    s["rot_link"], s["rot"] = s0["rot_link"], s0["rot"]
    assert T == was
    assert XS.turn_slot({}) is False and XS.on() is (os.environ.get("HOST2_XRD_STAGE", "0") == "1")


def test_the_stage_gives_a_gripped_plate_and_holds_one_nobody_grips():
    """The rule itself, on a stand-in for the build's follower: joint on at the stage + gripped -> held (let go); not gripped -> the build's answer;
    another instrument's joint -> the build's answer; no new joint at the stage under gripping fingers."""
    import sys
    import types

    made = []

    class Follow:
        def __init__(self, grips):
            self.slots = [{"iid": "rigaku_miniflex600_external_cooling", "link": "sample_holder"}, {"iid": "other", "link": "sample_holder"}]
            self.joints = {"xrd_holder_1": {"slot": 0, "on": True}, "vial_1": {"slot": 1, "on": True}}
            self.ex = types.SimpleNamespace(hand_grips=lambda: grips)

        def _held(self, name):
            return False

        def _joint_on(self, k, name, why, pose=None):
            made.append((k, name))

    mod = types.ModuleType("matterix_tasks.chemlab_embodied.occupant_follow")
    mod.OccupantFollow = Follow
    pk = types.ModuleType("matterix_tasks.chemlab_embodied")
    pk.occupant_follow = mod
    old = {k: sys.modules.get(k) for k in ("matterix_tasks", "matterix_tasks.chemlab_embodied", "matterix_tasks.chemlab_embodied.occupant_follow")}
    sys.modules.update({"matterix_tasks": types.ModuleType("matterix_tasks"), "matterix_tasks.chemlab_embodied": pk, "matterix_tasks.chemlab_embodied.occupant_follow": mod})
    try:
        assert XS.clip_gives() is True and XS.clip_gives() is False
        f = Follow({"xrd_holder_1", "vial_1"})
        assert f._held("xrd_holder_1") is True and f._held("vial_1") is False
        assert Follow(set())._held("xrd_holder_1") is False
        f._joint_on(0, "xrd_holder_1", {})
        f._joint_on(1, "vial_1", {})
        Follow(set())._joint_on(0, "xrd_holder_1", {})
        assert made == [(1, "vial_1"), (0, "xrd_holder_1")]
    finally:
        for k, v in old.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_in_the_clip_is_flat_under_the_lips_and_at_most_3_mm_short():
    """The four plates of 12-23 by their numbers against the stage (link at the origin, level): seated; 5.8 and 9.6 mm short; lying on the lips at 9.7 deg."""
    q0 = (0.0, 0.0, 0.0, 1.0)
    N = lambda p, q=q0: XS.clip_numbers((0, 0, 0), q0, p, q, 0.0)  # noqa: E731
    seat = N((0.0008, 0.0002, -0.002))
    assert seat["in_clip"] and seat["short_mm"] == pytest.approx(0.3) and seat["up_mm"] == pytest.approx(0.0) and seat["tilt_deg"] == 0.0
    assert not N((0.0, -0.0058, -0.002))["in_clip"] and N((0.0, -0.0058, -0.002))["short_mm"] == pytest.approx(6.3)
    assert not N((0.0, -0.0096, -0.002))["in_clip"]
    assert N((0.0, -0.0024, -0.002))["in_clip"]                                  # 2.9 mm short: the last that counts
    t = np.radians(9.7) / 2
    lips = N((0.0, -0.0039, 0.002), (np.sin(t), 0.0, 0.0, np.cos(t)))
    assert not lips["in_clip"] and lips["tilt_deg"] == pytest.approx(9.7, abs=0.05) and lips["up_mm"] == pytest.approx(4.0)
    assert not N((0.002, 0.0, -0.002))["in_clip"]                                # beside the channel's middle by more than the rails leave
    # the stage turned (its scan): the same plate turned with it is still in the clip
    a = np.radians(30.0) / 2
    qs = (0.0, np.sin(a), 0.0, np.cos(a))
    R = XS._R(qs)
    assert XS.clip_numbers((1.0, 2.0, 3.0), qs, np.array([1.0, 2.0, 3.0]) + R @ np.array([0.0, 0.0, -0.002]), qs, 0.0)["in_clip"]


def test_the_rule_is_said_only_for_the_stage_and_only_with_the_setting_on(monkeypatch):
    to = {"instrument": "rigaku_miniflex600_external_cooling", "slot": "sample"}
    monkeypatch.setenv("HOST2_XRD_STAGE", "0")
    assert XS.rule_lines("xrd_holder_1", to) == [] and XS.in_clip(None, "xrd_holder_1", to) is None
    monkeypatch.setenv("HOST2_XRD_STAGE", "1")
    (line,) = XS.rule_lines("xrd_holder_1", to)
    assert "flat (within 3 deg" in line and "under the" in line and "at most 3 mm short of the back stop" in line
    assert XS.rule_lines("xrd_holder_1", {"place": "analysis_pad", "position": "P4"}) == [] and XS.in_clip(None, "x", {"place": "analysis_pad"}) is None
