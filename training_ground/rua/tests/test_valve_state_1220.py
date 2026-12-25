"""The valve pack's state read-out (rua/skills/valve/state.py) against the pack's judge and the lab build's own valve head
code (cyl_valve_head.py of the launcher's default build, loaded from its file): an open cylinder valve reads open, the handwheel
turned to its closed stop reads closed and the judge accepts the close; a wheel that stops short stays open and is NOT_SHUT; a cylinder with
no valve head is missing / NO_PART; the numbers are the lab's and the pack's (nothing new), inside the joint's range in the asset."""
from rua import where as WH
import importlib.util
import math
import os
import re
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

BUILDS = Path(WH.SNAPSHOT.parent)
BUILD = WH.SNAPSHOT.name
EMB = BUILDS / BUILD / "matterix_root/source/matterix_tasks/matterix_tasks/chemlab_embodied"
CYL = "cyl_h2_1"


@pytest.fixture()
def lab(monkeypatch):
    """The build's cyl_valve_head.py as matterix_tasks.chemlab_embodied.cyl_valve_head (stand-in parents; gone after the test)."""
    f = EMB / "cyl_valve_head.py"
    if not f.exists():
        pytest.skip(f"the lab build {BUILD} is not on this machine")
    for name in ("matterix_tasks", "matterix_tasks.chemlab_embodied"):
        m = types.ModuleType(name)
        m.__path__ = []
        monkeypatch.setitem(sys.modules, name, m)
    spec = importlib.util.spec_from_file_location("matterix_tasks.chemlab_embodied.cyl_valve_head", f)
    cvh = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, cvh)
    spec.loader.exec_module(cvh)
    monkeypatch.setattr(sys.modules["matterix_tasks.chemlab_embodied"], "cyl_valve_head", cvh, raising=False)
    return cvh


class _Art:
    """An articulation with the valve head's two joints (the calls the lab's joint_value and state.set_start make)."""
    joint_names = ["handwheel_joint", "regulator_knob_joint"]

    def __init__(self, deg):
        self.data = types.SimpleNamespace(joint_pos=torch.tensor([[math.radians(deg), 0.0]]), joint_vel=torch.zeros(1, 2))

    def find_joints(self, names):
        return [self.joint_names.index(n) for n in names], list(names)

    def write_joint_position_to_sim_index(self, position, joint_ids, env_ids):
        self.data.joint_pos[env_ids, joint_ids[0]] = position[:, 0]

    def write_joint_velocity_to_sim_index(self, velocity, joint_ids, env_ids):
        self.data.joint_vel[env_ids, joint_ids[0]] = velocity[:, 0]

    def turn_to(self, deg):                       # what a hand (or a drive) does: the joint ends at deg, inside its limits
        self.data.joint_pos[0, 0] = math.radians(max(0.0, min(720.0, deg)))


class _Inner:
    env_index = 0

    def __init__(self, arts):
        self.env = types.SimpleNamespace(scene=dict(arts), device="cpu")

    def _finger_width(self):
        return 0.08


def _step(inner, args):
    """A valve step's start context as the pack's scene.begin makes it."""
    from rua.skills.valve import scene as VS

    ctx = {}
    VS.begin(types.SimpleNamespace(inner=inner), ctx, None, None, {}, list(args))
    return ctx


def test_open_valve_closed_by_turning_its_joint(lab):
    from rua.skills.valve import judge as VJ
    from rua.skills.valve import state as ST

    art = _Art(math.degrees(ST.open_start_rad()))
    inner = _Inner({lab.art_name(CYL): art})
    r0 = ST.read(inner, CYL)
    assert r0["open"] is True and r0["joint"] == "handwheel_joint" and r0["value_deg"] == 90.0 and r0["body"] == "scene:valvehead_cyl_h2_1"
    ctx = _step(inner, [CYL, "close"])
    assert ctx["sense"] == -1 and ctx["part"] == "handwheel" and abs(ctx["joint0"] - math.pi / 2) < 1e-6
    art.turn_to(0.0)
    r1 = ST.read(inner, CYL)
    v = VJ.check(inner, ctx)
    assert r1["open"] is False and r1["value_deg"] == 0.0
    assert v["success"] is True and v["code"] == "OK" and v["turned_deg"] == -90.0 and v["joint"] == r1["joint"]


def test_short_close_stays_open_and_an_accepted_close_reads_closed(lab):
    from rua.skills.valve import judge as VJ
    from rua.skills.valve import state as ST

    art = _Art(90.0)
    inner = _Inner({lab.art_name(CYL): art})
    ctx = _step(inner, [CYL, "close"])
    art.turn_to(17.0)                             # 73 deg of turning: a close until 12-22; the wheel still stands open
    r = VJ.check(inner, ctx)
    assert r["code"] == "NOT_SHUT" and "17 deg from its closed stop" in r["message"] and r["progress"] < 1.0 and ST.read(inner, CYL)["open"] is True
    art.turn_to(4.0)                              # accepted, and within the read-out's closed band
    assert VJ.check(inner, ctx)["success"] is True and ST.read(inner, CYL)["open"] is False
    art.turn_to(100.0)                            # the other way
    assert VJ.check(inner, ctx)["code"] == "WRONG_WAY" and ST.read(inner, CYL)["open"] is True


def test_open_step_from_the_closed_stop(lab):
    from rua.skills.valve import judge as VJ
    from rua.skills.valve import state as ST

    art = _Art(0.0)
    inner = _Inner({lab.art_name(CYL): art})
    assert ST.read(inner, CYL)["open"] is False
    ctx = _step(inner, [CYL, "open"])
    art.turn_to(90.0)
    assert VJ.check(inner, ctx)["success"] is True and ST.read(inner, CYL)["open"] is True


def test_no_valve_head_is_missing_not_closed(lab):
    from rua.skills.valve import judge as VJ
    from rua.skills.valve import state as ST

    inner = _Inner({})
    r = ST.read(inner, CYL)
    assert r.get("missing") is True and "open" not in r and "valvehead_cyl_h2_1" in r["why"]
    assert ST.set_start(inner, CYL, True).get("missing") is True
    assert VJ.check(inner, _step(inner, [CYL, "close"]))["code"] == "NO_PART"


def test_start_position_written_and_read_back(lab):
    from rua.skills.valve import state as ST

    art = _Art(0.0)
    inner = _Inner({lab.art_name(CYL): art})
    r = ST.set_start(inner, CYL, True)
    assert r["open"] is True and r["value_deg"] == 90.0 and r["start_written"] == "open"
    r = ST.set_start(inner, CYL, False)
    assert r["open"] is False and r["value_deg"] == 0.0 and float(art.data.joint_pos[0, 1]) == 0.0


def test_numbers_are_the_labs_and_the_packs(lab):
    """The closed band is the judge's own (5 deg since 12-22); the open start is that quarter turn;
    both lie inside the handwheel joint's range in the build's asset (0 = the closed stop)."""
    from rua.skills.valve import judge as VJ
    from rua.skills.valve import state as ST

    assert ST.open_start_rad() == VJ.QUARTER_RAD == math.pi / 2
    assert ST.closed_max_rad() == VJ.READ_RAD >= VJ.SHUT_RAD and abs(math.degrees(VJ.READ_RAD) - 5.0) < 1e-9
    assert ST.closed_max_rad() < lab.TURN_MIN_FRAC * VJ.QUARTER_RAD      # a valve opened as the rule asks never reads closed
    usd = Path(lab.USD).read_text()
    blk = usd[usd.index('"handwheel_joint"'):usd.index('"regulator_knob_joint"')]
    lo = float(re.search(r"physics:lowerLimit = ([-0-9.]+)", blk).group(1))
    hi = float(re.search(r"physics:upperLimit = ([-0-9.]+)", blk).group(1))
    assert lo == 0.0 and hi == 720.0 and lo <= math.degrees(ST.open_start_rad()) <= hi
    m = re.search(r"scene_more CYL_TURN_RAD", Path(VJ.__file__).read_text())
    src = (EMB / "scene_more.py").read_text()
    assert m and re.search(r"CYL_TURN_RAD = math\.radians\(90\.0\)", src)


def test_state_file_names_no_body():
    from rua.skills.valve import state as ST

    text = Path(ST.__file__).read_text().lower()
    for word in ("franka", "panda", "unitree", "g1", "h2plus", "dex3", "gripper", "finger"):
        assert word not in text
