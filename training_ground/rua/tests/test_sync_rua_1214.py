"""12-14 part 'sync' (agent sync): robot_harness/executors/rua.py changes - untracked_facts after every verb (_parts_after) and the
in_the_way line of a failed pick (physical_account).  With the part off the output must equal git HEAD's rua.py byte for byte."""
import importlib.util
import json
import os
import subprocess
import tempfile
import types

import pytest

from robot_harness.executors import rua as R
from rua.isaac import checks as CH

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _head():
    try:
        src = subprocess.run(["git", "-C", REPO, "show", "HEAD:robot_harness/executors/rua.py"], capture_output=True, text=True,
                             timeout=30, check=True).stdout
    except Exception:  # noqa: BLE001
        pytest.skip("needs the history of the file, which is not in the package")
    d = tempfile.mkdtemp(prefix="rua_head_")
    p = os.path.join(d, "rua_head.py")
    with open(p, "w") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location("robot_harness.executors.rua_head", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


HEAD = None


@pytest.fixture(scope="module")
def head():
    global HEAD
    if HEAD is None:
        HEAD = _head()
    return HEAD


@pytest.fixture
def sync_on(monkeypatch):
    monkeypatch.setattr(CH, "sync_part", lambda: object())


@pytest.fixture
def sync_off(monkeypatch):
    monkeypatch.setattr(CH, "sync_part", lambda: None)


ITW = {"path": "/World/envs/env_0/Articulations_Storage_acids_cabinet/door_left/collider", "dist_m": 0.21, "of_m": 0.45,
       "articulation": "acids_cabinet", "shut_parts": ["door_left_joint", "door_right_joint"]}
ACCOUNTS = [
    ("pick", {"code": "PICK_FAILED", "container": "hcl_37_1l", "in_the_way": ITW}),
    ("pick", {"code": "PICK_FAILED", "container": "hcl_37_1l", "in_the_way": dict(ITW, articulation=None, shut_parts=[])}),
    ("pick", {"code": "OK"}),
    ("pick", {"tongs": "tongs_1", "container": "c", "vessel_in_jaws": True, "tongs_held": True, "in_the_way": ITW}),
    ("place", {"code": "MISPLACED", "in_the_way": ITW}),
    ("door", {"joint": "door_joint", "instrument": "binder_fd056", "value": 0.1, "goal": 0.0, "tol": 0.02, "start": 0.3}),
]


def _pre_post():
    pre = {"joints": {"gas_cabinet_flammable": {"door_left_joint": {"value": 0.0, "runtime": None, "untracked": True, "furniture": True,
                                                                     "range": [0.0, 3.14159]}},
                      "ohaus_px224e": {"door_left_joint": {"value": 0.05, "runtime": None, "untracked": True, "range": [0.0, 0.109]}},
                      "binder_fd056": {"door_joint": {"value": 0.0, "runtime": 0.0, "state": "door.angle_rad"}}}}
    post = json.loads(json.dumps(pre))
    post["joints"]["gas_cabinet_flammable"]["door_left_joint"]["value"] = 1.5708
    post["joints"]["binder_fd056"]["door_joint"]["value"] = 0.4
    post["joints"]["desiccator_dn250"] = {"lid_joint": {"value": 0.0, "runtime": None, "untracked": True, "range": [0.0, 0.12]}}
    return pre, post


def _parts_after(mod, inner=None):
    fake = types.SimpleNamespace(_mx=lambda: (None, None), inner=inner)
    pre, post = _pre_post()
    return mod.RuaExecutor._parts_after(fake, None, pre, post)


def test_off_identical_to_head(head, sync_off):
    for c, ro in ACCOUNTS:
        assert R.physical_account(c, ro) == head.physical_account(c, ro), (c, ro)
    assert repr(_parts_after(R)) == repr(_parts_after(head))


def test_on_pick_line(head, sync_on):
    s = R.physical_account(*ACCOUNTS[0])
    assert s == ("hcl_37_1l is not in the gripper; the first thing on the straight line from the hand to it, 0.21 m from the hand: "
                 "acids_cabinet (shut: door_left_joint, door_right_joint)")
    assert R.physical_account(*ACCOUNTS[1]).endswith(ITW["path"])
    for c, ro in ACCOUNTS[2:]:                       # other classes / tongs / success: as before
        assert R.physical_account(c, ro) == head.physical_account(c, ro)


def test_on_untracked_facts(head, sync_on):
    calls, facts, info = _parts_after(R)
    _c0, f0, _i0 = _parts_after(head)
    assert [f for f in facts if f in f0] == f0          # HEAD's lines all there, same order, unchanged
    extra = [f for f in facts if f not in f0]
    assert any(f.startswith("door_left_joint of gas_cabinet_flammable stands open at 1.571") for f in extra)
    assert any(f.startswith("door_left_joint of ohaus_px224e stands open at 0.050") for f in extra)
    assert not any("desiccator" in f for f in facts)   # shut: no line
    assert not any("advice" in f or "should" in f for f in facts)


def test_on_moved_other_fact(head, sync_on):
    inner = types.SimpleNamespace(_sync_moved_other=[{"container": "acetonitrile_hplc_2_5l", "moved_mm": 256.0, "tilt_change_deg": 0.0,
                                                      "why": "nothing the robot held or touched came near it"}])
    calls, facts, info = _parts_after(R, inner)
    assert "acetonitrile_hplc_2_5l moved 256 mm during this action; nothing the robot held or touched came near it" in facts
    assert _parts_after(R, inner)[1] == _parts_after(R)[1]            # popped once


def test_off_moved_other_untouched(head, sync_off):
    inner = types.SimpleNamespace(_sync_moved_other=[{"container": "x", "moved_mm": 5.0, "why": "w"}])
    assert repr(_parts_after(R, inner)) == repr(_parts_after(head, inner))


def test_on_start_mismatch_not_written(head, sync_on):
    """cert CE-sync: a rocker that stood off its record when the verb began (vacuubrand power '0' at reset, record 'I')
    and did not move is not written (no power.set at step 1); a part the verb moved still is."""
    fake = types.SimpleNamespace(_mx=lambda: (None, None), inner=None)
    pre, post = _pre_post()
    rk = {"value": -0.17453, "runtime": 0.17453, "state": "rocker:unit.power", "rocker": True, "tol": 0.174529, "runtime_kind": "rocker"}
    pre["joints"]["vacuubrand_pc3001_vario_select"] = {"btn_power_and_data_power_switch": dict(rk)}
    post["joints"]["vacuubrand_pc3001_vario_select"] = {"btn_power_and_data_power_switch": dict(rk)}
    calls, facts, info = R.RuaExecutor._parts_after(fake, None, pre, post)
    assert [(o["instrument"], o["joint"]) for o in info["off"]] == [("binder_fd056", "door_joint")]
    assert [(o["instrument"], o["joint"]) for o in info["off_not_moved"]] == [("vacuubrand_pc3001_vario_select", "btn_power_and_data_power_switch")]
    assert not any("vacuubrand" in f for f in facts)
    post["joints"]["vacuubrand_pc3001_vario_select"]["btn_power_and_data_power_switch"]["value"] = 0.17453      # hand flips it to 'I'
    post["joints"]["vacuubrand_pc3001_vario_select"]["btn_power_and_data_power_switch"]["runtime"] = -0.17453   # record says '0'
    calls, facts, info = R.RuaExecutor._parts_after(fake, None, pre, post)
    assert ("vacuubrand_pc3001_vario_select", "btn_power_and_data_power_switch") in [(o["instrument"], o["joint"]) for o in info["off"]]


class _SR:
    """scene_readback as the part sync leaves it: one part without a drive (stays), one the product moves (driven back)."""
    def __init__(self, keep):
        self.driven = []
        if keep:
            self.keep_hand = lambda ex, iid, js: [{"joint": j} for j in js if j == "door_joint"]

    def scene_writers(self, world, iid):
        return {}

    def writer_call(self, *a):
        return None

    def drive_back(self, ex, iid, js):
        self.driven += [(iid, j) for j in js]
        return [{"joint": j, "was": 0.4, "now": 0.0, "runtime": 0.0} for j in js]


def _hand_case(mod, sr):
    fake = types.SimpleNamespace(_mx=lambda: (sr, None), inner=None, _on_main=lambda f: f())
    fake._drive_back = lambda *a: mod.RuaExecutor._drive_back(fake, *a)
    fake._keep_hand = lambda *a: mod.RuaExecutor._keep_hand(fake, *a)
    pre, post = _pre_post()
    pre["joints"]["esco_ac24s8"] = {"sash_window_joint": {"value": 0.0, "runtime": 0.0, "state": "sash.height_m"}}
    post["joints"]["esco_ac24s8"] = {"sash_window_joint": {"value": 0.2, "runtime": 0.0, "state": "sash.height_m"}}
    return mod.RuaExecutor._parts_after(fake, None, pre, post)


def test_on_hand_set_part_stays(head, sync_on):
    """cert CE-sync-c07: the record cannot be written; a kept part stays where it was put, one that returns by itself is driven back."""
    sr = _SR(True)
    calls, facts, info = _hand_case(R, sr)
    assert calls == [] and sr.driven == [("esco_ac24s8", "sash_window_joint")]
    assert [(k["instrument"], k["joint"]) for k in info["kept"]] == [("binder_fd056", "door_joint")]
    assert "joint door_joint of binder_fd056 stands at 0.400 and stays there; the lab record has it at 0.000" in facts


def test_off_hand_set_as_head(head, sync_off):
    a, b = _SR(False), _SR(False)
    assert repr(_hand_case(R, a)) == repr(_hand_case(head, b))
    assert a.driven == b.driven and len(a.driven) == 2


def test_back_facts_say_why(head):
    """a lever latch is no drive.  Without 'by' (part off) the line is HEAD's."""
    d = {"instrument": "wyatt_aqualab4", "joint": "lid_joint", "was": 1.1, "now": 0.0, "runtime": 0.0}
    assert R.back_facts([d]) == head.back_facts([d])
    f = R.back_facts([dict(d, by="lock")])[0]
    assert "drive" not in f and "latch or interlock" in f and "back at 0.000" in f
    assert "command under way moved it to 0.000" in R.back_facts([dict(d, by="command")])[0]
