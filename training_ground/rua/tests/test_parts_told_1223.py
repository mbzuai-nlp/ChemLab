"""(HOST2_PARTS_TOLD, rua/host2/labtask/told.py): the scene's own world is told of a part a hand moved, and the part stays.
No simulator.  The mirror here is the build's own class (joint_coupling.BridgedJointSync: its source, on an articulation made of numbers); the instruments are the real runtimes of a
chemlab world (the scene's), beside a second one (the lab's record)."""
from rua import where as WH
from rua.tests.start_default import stands      # 0 in the live repo, a frozen version's own value there
import json
import math
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest
from rua.tests import needs

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
torch = pytest.importorskip("torch")
SNAP = Path(f"{WH.SNAPSHOT}/matterix_root/source/matterix/matterix/managers/semantics/primitive_semantics/chemsim/joint_coupling.py")
SRC = SNAP if SNAP.exists() else Path(f"{WH.TEXTWORLD}/Matterix/source/matterix/matterix/managers/semantics/primitive_semantics/chemsim/joint_coupling.py")


def sync_class():
    needs.lab()
    s = SRC.read_text()
    body = s[s.index("class BridgedJointSync(SemanticStateTransition):"):]
    body = body[:body.index("\n@configclass")]

    class Base:
        def print_status(self, *_a):
            pass

    def write_joint(art, idx, env_ids, values):
        art.data.joint_pos[int(env_ids[0]), idx] = float(values[0])
        art.writes.append((idx, float(values[0])))
    ns = {"torch": torch, "math": math, "os": os, "SemanticStateTransition": Base, "BridgedJointSyncCfg": object, "_t": lambda v: v, "write_joint": write_joint, "RAMP_FIRST_HOLD": True,
          "RAMP_FIRST_HOLD_TOL": 0.02, "RESTORE_SETTLE_S": 0.5, "RESTORE_RANGE_PER_S": 0.5, "RESTORE_PUSHED_ROWS": {}, "JC_SEQUENCE": True}
    exec(compile(body, str(SRC), "exec"), ns)
    return ns["BridgedJointSync"]


class Art:
    def __init__(self, joints, stiff=0.0):
        n = len(joints)
        self.joint_names = [j for j, _ in joints]
        self.data = types.SimpleNamespace(joint_pos=torch.zeros(1, n), joint_pos_target=torch.zeros(1, n), joint_stiffness=torch.full((1, n), float(stiff)),
                                          joint_pos_limits=torch.tensor([[[lo, hi] for _, (lo, hi) in joints]]))
        self.writes, self.semantic_list = [], []

    def write_joint_position_to_sim_index(self, position, joint_ids, env_ids):
        self.data.joint_pos[0, joint_ids[0]] = float(position)
        self.writes.append((joint_ids[0], float(position)))

    def write_joint_velocity_to_sim_index(self, velocity, joint_ids, env_ids):
        pass

    def set_joint_position_target_index(self, target, joint_ids, env_ids):
        self.data.joint_pos_target[0, joint_ids[0]] = float(target)


class Runtime:
    """An instrument with states and commands: {capability: fn(state, args)}; a state of `slow` goes to its goal at that speed as time passes."""

    def __init__(self, state, caps, slow=None):
        self.state, self.caps, self.slow, self.goal = dict(state), caps, dict(slow or {}), {}


class Backend:
    def __init__(self, instruments):
        self.instruments, self.t = instruments, 0.0

    def now(self):
        return self.t

    def evaluator_read(self, iid, _ids=None):
        return {"status": "succeeded", "observations": {k: {"value": v} for k, v in self.instruments[iid].state.items()}}

    def evaluator_invoke(self, iid, cap, args, _rid):
        r = self.instruments[iid]
        new = r.caps[cap](r.state, args)
        if new is None:
            return {"status": "rejected", "error": {"code": "INTERLOCK"}}
        for k, v in new.items():
            if k in r.slow and not isinstance(v, bool):
                r.goal[k] = v
            else:
                r.state[k] = v
        return {"status": "succeeded"}

    def advance(self, s):
        self.t += s
        for r in self.instruments.values():
            for k, g in list(r.goal.items()):
                d = g - r.state[k]
                r.state[k] = g if abs(d) <= r.slow[k] * s else r.state[k] + math.copysign(r.slow[k] * s, d)
        return s


class World:
    def __init__(self, instruments):
        self.backend = Backend(instruments)

    def before_invoke(self, *_a):
        pass

    after_invoke = before_invoke


JOINTS = [("lid_joint", (0.0, 1.7)), ("other_joint", (0.0, 0.2))]
ROWS = [{"joint": "lid_joint", "state": "lid.angle_rad", "mode": "process_to_scene"}, {"joint": "other_joint", "state": "lid.angle_rad", "kind": "bool", "mode": "process_to_scene"}]


def scene(ramp=0.0, slow=None, stiff=0.0, start=1.7, rows=ROWS[:1]):
    """A port with one instrument 'dls' whose lid stands at ``start`` in the runtime and in the scene, the mirror stepped once."""
    Sync = sync_class()
    r = Runtime({"lid.angle_rad": start, "run.busy": False}, {"lid.set": lambda s, a: None if s["run.busy"] else {"lid.angle_rad": float(a["angle_rad"])},
                                                              "run.start": lambda s, a: {"run.busy": True}, "run.stop": lambda s, a: {"run.busy": False},
                                                              "measure": lambda s, a: {"lid.angle_rad": 1.7}}, slow)
    w = World({"dls": r})
    art = Art(JOINTS, stiff)
    art.data.joint_pos[0, 0] = start
    sem = Sync.__new__(Sync)
    sem.env = types.SimpleNamespace(num_envs=1, device="cpu", step_dt=0.01)
    sem.parent_asset, sem.name, sem.asset_name, sem.cfg = art, "dls/BridgedJointSync", "dls", types.SimpleNamespace(tolerance=2e-3, settle_tolerance=2e-3)
    cache = {}

    class Bridge:
        _read_cache = cache
        instance_id, hosts = "dls", [types.SimpleNamespace(scene_updates={})]

        def read_slot(self, _e, key):                     # as runtime_bridge.observations: kept until somebody clears it
            if not cache:
                cache[(0, True)] = dict(w.backend.instruments["dls"].state)
            return cache[(0, True)].get(key)
    sem.bridge, sem.substep_driven, sem.last_error, sem.invokes = Bridge(), False, [None], 0
    sem._resolved = [dict(m, idx=[j for j, _ in JOINTS].index(m["joint"]), scale=1.0, offset=0.0, kind=m.get("kind", "position"), extra_args={}, last_rt=[None], last_sent=[None], q_prev=None,
                          ramp_speed=ramp, ramp_to=[None], ramp_at=[None], ramp_hold=[None]) for m in rows]
    art.semantic_list = [sem]
    port = types.SimpleNamespace(_inner=lambda: types.SimpleNamespace(env_index=0, world=w), _articulation=lambda i: (art, i) if i == "dls" else None)

    def step(n=5):
        for _ in range(n):
            cache.clear()
            sem.step()
    if rows is not ROWS[:1] and len(rows) > 1:
        art.data.joint_pos[0, 1] = 0.2 if start else 0.0
    step()
    art.writes.clear()
    return types.SimpleNamespace(port=port, world=w, art=art, sem=sem, step=step, row=sem._resolved[0], q=lambda i=0: round(float(art.data.joint_pos[0, i]), 4), lid=lambda: r.state["lid.angle_rad"])


def hand(s, q):
    """What a verb of the door pack leaves: the joint at q, the row back in the sync with last_sent = q (episode._mirror_rearm)."""
    s.art.data.joint_pos[0, 0] = q
    s.row["last_sent"], s.row["q_prev"] = [q], None
    if s.row["ramp_speed"] > 0:
        s.row["ramp_hold"] = [q]


def tell(s, angle, by_hand=None, adv=0.0, cap="lid.set"):
    from rua.host2.labtask import told as TD
    return TD.mirror_into(s.port, s.world, [{"instrument": "dls", "capability": cap, "arguments": {"angle_rad": angle}, **({"by_hand": {"lid_joint": by_hand}} if by_hand is not None else {})}], adv)


def test_the_fault_without_being_told_the_instruments_own_opening_moves_nothing():
    from rua.host2.labtask import scene_port as SP
    s = scene()
    hand(s, 0.0)
    m = SP.mirror_into(s.world, [{"instrument": "dls", "capability": "lid.set", "arguments": {"angle_rad": 1.7}}])      # as on 12-23 05:05: the call is there, the shut never was
    s.step()
    assert m["applied"][0]["changed"] == {} and not m["changed_any"] and s.q() == 0.0 and s.lid() == 1.7


@pytest.mark.parametrize("ramp", [0.0, 0.8])
def test_told_the_part_stays_and_the_instruments_own_command_moves_it(ramp):
    s = scene(ramp=ramp)
    hand(s, 0.012)                                         # shut by hand, a hair off its stop
    m = tell(s, 0.0, by_hand=0.0)
    assert m["by_hand"] == [{"instrument": "dls", "capability": "lid.set", "status": "succeeded", "parts": {"lid_joint": {"joint": 0.012, "world": 0.0, "goal": 0.0}}}]
    assert not m["changed_any"] and m["own"]["applied"] == []                    # nothing for port.retarget, no time to settle
    s.step(50)
    assert s.lid() == 0.0 and s.q() == 0.012 and not s.art.writes                # the scene's world knows, nothing moved
    m = tell(s, 1.7)
    assert m["changed_any"] and m["own"]["applied"][0]["changed"] == {"lid.angle_rad": [0.0, 1.7]}
    s.step(400)
    assert s.lid() == 1.7 and s.q() == 1.7


def test_the_other_way_and_twice():
    s = scene(start=0.0)
    for q, a in ((1.69, 1.7), (0.0, 0.0), (1.66, 1.7)):
        hand(s, q)
        tell(s, a, by_hand=a)
        s.step(20)
        assert s.lid() == a and s.q() == q and not s.art.writes
    tell(s, 0.0)
    s.step(20)
    assert s.q() == 0.0


def test_a_runtime_that_takes_its_time_is_still_the_hands():
    s = scene(slow={"lid.angle_rad": 0.5})
    hand(s, 0.0)
    m = tell(s, 0.0, by_hand=0.0)
    assert m["by_hand"][0]["parts"]["lid_joint"]["world"] == 1.7                 # on its way
    from rua.host2.labtask import told as TD
    for want in (1.2, 0.7, 0.2, 0.0):
        m = TD.mirror_into(s.port, s.world, [], 1.0)
        assert s.lid() == pytest.approx(want) and not m["changed_any"]
        s.step(5)
        assert s.q() == 0.0 and not s.art.writes
    m = tell(s, 1.7)                                       # the instrument's own: its time is its own again
    m = TD.mirror_into(s.port, s.world, [], 1.0)
    s.step(5)
    assert m["changed_any"] and s.q() == pytest.approx(0.5)


def test_every_other_row_of_the_same_state_stays_too_and_a_drive_lets_the_part_stand():
    s = scene(rows=ROWS, stiff=5.0)
    s.art.data.joint_pos_target[0, 0] = 1.7                # port.retarget had put the lid's own drive there
    was = s.q(1)
    hand(s, 0.02)
    m = tell(s, 0.0, by_hand=0.0)
    s.step(20)
    assert s.q() == 0.02 and s.q(1) == was and not s.art.writes and set(m["by_hand"][0]["parts"]) == {"lid_joint", "other_joint"}
    assert m["by_hand"][0]["parts"]["lid_joint"]["drive_from"] == 1.7 and float(s.art.data.joint_pos_target[0, 0]) == pytest.approx(0.02)
    hand(s, 0.03)
    tell(s, 0.0, by_hand=0.0)
    assert float(s.art.data.joint_pos_target[0, 0]) == pytest.approx(0.02)       # a drive that already holds it there is left alone


def test_a_runtime_that_refuses_changes_nothing():
    s = scene()
    s.world.backend.instruments["dls"].state["run.busy"] = True
    hand(s, 0.0)
    m = tell(s, 0.0, by_hand=0.0)
    s.step(20)
    assert m["by_hand"][0]["status"] == "rejected" and "parts" not in m["by_hand"][0] and s.lid() == 1.7 and s.q() == 0.0 and not s.art.writes


def test_half_open_is_told_as_it_is():
    s = scene(start=0.0)
    hand(s, 0.81)
    m = tell(s, 0.81, by_hand=0.81)
    s.step(20)
    assert s.lid() == 0.81 and s.q() == 0.81 and m["by_hand"][0]["parts"]["lid_joint"] == {"joint": 0.81, "world": 0.81, "goal": 0.81}
    tell(s, 0.0)
    s.step(20)
    assert s.q() == 0.0


def test_a_new_episode_forgets_what_was_on_its_way():
    from rua.host2.labtask import told as TD
    s = scene(slow={"lid.angle_rad": 0.5})
    hand(s, 0.0)
    tell(s, 0.0, by_hand=0.0)
    assert s.port._told["way"]
    s.world = World({"dls": s.world.backend.instruments["dls"]})
    TD.mirror_into(s.port, s.world, [], 0.0)
    assert not s.port._told["way"]


def test_a_stretch_put_in_at_once_leaves_the_lid_to_the_instrument_that_opened_it():
    from rua.host2.labtask import told as TD
    s, own = scene(), set()
    shut = {"verb_class": "door", "instrument": "dls", "station": "bench", "item": "lid", "gesture": {"joint": "lid_joint", "target": 0.0}}
    call = lambda a, **k: [dict({"instrument": "dls", "capability": "lid.set", "arguments": {"angle_rad": a}}, **k)]      # noqa: E731
    TD.mirror_into(s.port, s.world, call(0.0, by_hand={"lid_joint": 0.0}), 0.0, own=own)
    assert own == set() and TD.left_to_the_hand([shut], own) == [shut]
    TD.mirror_into(s.port, s.world, call(1.7), 0.0, own=own)
    out = TD.left_to_the_hand([shut, {"verb_class": "pick", "item": "x", "station": "bench"}], own)
    assert own == {("dls", "lid_joint")} and out[0]["verb_class"] == "press" and out[0]["station"] == "bench" and out[1]["verb_class"] == "pick"
    from rua.host2.labtask import assist as AS
    assert AS.net(out)["doors"] == {} and AS.net([shut])["doors"]
    TD.mirror_into(s.port, s.world, call(0.0, by_hand={"lid_joint": 0.0}), 0.0, own=own)                                 # shut by hand once more: the hand's again
    assert own == set()


def test_the_switch_and_the_simulators_word(monkeypatch):
    from rua.host2.labtask import executor as EX, expand as EXP, run as LR, told as TD
    monkeypatch.delenv("HOST2_PARTS_TOLD", raising=False)
    assert not TD.on() and TD.on("1") and not TD.on("0") and not EX.LabTaskExecutor().told
    monkeypatch.setenv("HOST2_PARTS_TOLD", "1")
    assert TD.on() and not TD.on("0")
    monkeypatch.delenv("HOST2_PARTS_TOLD")
    assert EXP.waiting("antonpaar_litesizerdls", "lid.set") and EXP.waiting("antonpaar_litesizerdls", "lid.set", told="1") == ""

    class Host:
        def __init__(self, h):
            self.h = h

        def get(self, _p):
            if self.h is None:
                raise RuntimeError("a stand-in")
            return self.h
    for h, want in (({"parts_told": "1"}, True), ({"parts_told": "0"}, False), ({"hand_parts": "1"}, False), ({}, False), (None, False)):
        r = LR.HostRunner(Host(h), lambda s: None)
        r.start = lambda *_a: {}
        ex = EX.LabTaskExecutor(runner=r)
        ex.start_episode("t", None, None, {})
        assert ex.told is want, h
    assert stands("HOST2_PARTS_TOLD")
    assert 'parts_told=os.environ.get("HOST2_PARTS_TOLD", "0")' in (ROOT / "rua/host2/host.py").read_text()


# ---- the driver: which calls are sent, marked how; the record and the scene's world side by side (two real chemlab worlds of the PLGA task)
PROG = r"""
import json, sys
from rua.host2.labtask import run as LR, scene_port as SP, standin_host as SH
told, out, n, mode = sys.argv[1], __import__("os").path.abspath(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
HALF = {"sample_lid_joint": 0.81, "lid_joint": 0.7}
def verdict(row):
    j = (row.get("gesture") or {}).get("joint")
    return {"code": "DOOR_FAILED"} if mode == "fail" and row.get("verb_class") == "door" and j == "sample_lid_joint" else True
port = SP.StandInPort(verdict=verdict)
host = SH.StandInHost(port, out + "/host")
if mode == "fail":
    port.overrides["antonpaar_litesizerdls:sample_lid"] = {"joint": {"sample_lid_joint": 0.81}, "open": True}
    port.assist_fails = lambda s: "the helper is not asked in this test" if (s.get("gesture") or {}).get("joint") == "sample_lid_joint" else None
keep = {}
def on_start(s):
    from robot_harness.core.session import Session
    from rua.host2.labtask.executor import LabTaskExecutor
    port.world = lambda: s.world
    keep["s"] = s
    c = Session("l6_lab4_plga_np_size", out + "/carrier", LabTaskExecutor(), budgets={"wall_s": None}, world_seed=101)
    c.start()
    keep["c"] = c
    port.carrier = c.world
rec = LR.run_labtask(host, "l6_lab4_plga_np_size", lambda _st: None, out_dir=out, on_start=on_start, max_commands=n, log=lambda m: None, on_fail="assist",
                     start_verb=170, impossible=lambda spec: None if spec["verb_class"] == "base" else "no model")
ex = keep["s"].executor
I = "antonpaar_litesizerdls"
print(json.dumps({"told": ex.told, "failed_at": rec.get("failed_at"), "codes": [t["status"] for t in ex.trace if t["status"] not in ("ok", "symbolic")],
                  "mirrored": [{k: v for k, v in m.items() if k != "host"} for m in ex.mirrored if m.get("instrument") == I or "door verb" in str(m.get("skipped")) or m.get("by_hand")],
                  "ahead": [c for m in (port.assists[0]["mirror"] if port.assists else []) for c in m["calls"] if c.get("by_hand")],
                  "applied": [dict({k: c.get(k) for k in ("instrument", "capability", "arguments", "by_hand")}, changed=c["result"].get("changed")) for c in port.applied if c["instrument"] == I],
                  "events": [{k: e.get(k) for k in ("arguments", "status")} for e in keep["s"].world.events if e.get("kind") == "instrument_call" and e.get("instrument") == I],
                  "text": SP.runtime_obs(keep["s"].world, I).get("lid.angle_rad"), "carrier": SP.runtime_obs(port.carrier, I).get("lid.angle_rad")}, default=str))
"""

REF = {"commands": 160, "lab_s": 8991.9}
GOLD = """
import json, sys
from robot_harness.core.paths import setup_chemlab
setup_chemlab()
from robot_harness.core.budgets import l6_gold_ref
print(json.dumps(l6_gold_ref("l6_lab4_plga_np_size", sys.argv[1])))
"""


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    needs.lab()
    d = tmp_path_factory.mktemp("told")
    out, procs = {}, {}
    # the task's reference (its gold played once without limits, two minutes) gives the limits of each play: here it runs once, beside the three, which take its numbers from above (12-23: three times, 3 minutes more)
    procs["gold"] = subprocess.Popen([sys.executable, "-B", "-c", GOLD, str(d / "gold")], cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                     env={k: v for k, v in dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT)).items() if k not in ("CHEMLAB_INVENTORY", "CHEMLAB_INVENTORY_STATE")})
    for k, (t, n, mode) in {"on": ("1", 78, "ok"), "off": ("0", 78, "ok"), "fail": ("1", 77, "fail")}.items():
        (d / k / "_refs" / "l6_lab4_plga_np_size").mkdir(parents=True)
        (d / k / "_refs" / "l6_lab4_plga_np_size" / "gold_ref.json").write_text(json.dumps(REF))
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT), HOST2_HAND_PARTS="1", HOST2_PARTS_TOLD=t, HOST2_HAND_PARTS_ALL="1", HOST2_FTIR_LID="1", HOST2_DR6000_LID="1",
                   HOST2_TURBISCAN_LID="1")
        env.pop("CHEMLAB_INVENTORY", None)
        env.pop("CHEMLAB_INVENTORY_STATE", None)
        procs[k] = subprocess.Popen([sys.executable, "-B", "-c", PROG, t, str(d / k), str(n), mode], cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for k, p in procs.items():
        log, err = p.communicate(timeout=800)
        assert p.returncode == 0, (k, (log + err)[-3000:])
        out[k] = json.loads(log.strip().splitlines()[-1])
    return out


def test_the_tasks_own_gold_still_does_it_within_the_numbers_used_here(runs):
    g = runs["gold"]
    assert g["success"] and g["score"] == 1.0 and g["commands"] < 1.2 * REF["commands"] and g["lab_s"] < 1.2 * REF["lab_s"], g


def test_on_the_hands_calls_are_sent_marked_and_the_scene_opens_again(runs):
    r = runs["on"]
    assert r["told"] and r["failed_at"] is None and r["codes"] == []
    a = [c for c in r["applied"] if c["capability"] == "lid.set"]
    shut = [c for c in a if c["by_hand"]]
    assert shut and shut[-1]["by_hand"] == {"sample_lid_joint": 0.0} and shut[-1]["arguments"] == {"angle_rad": 0.0}
    assert a[-1]["by_hand"] is None and a[-1]["arguments"] == {"angle_rad": 1.7}        # the instrument's own opening, not a hand's
    assert not [m for m in r["mirrored"] if m.get("skipped")]
    assert {c["instrument"] for c in r["ahead"]} == {"cytiva_nanoassemblrignite"} and {j for c in r["ahead"] for j in c["by_hand"]} == {"rotating_block_joint", "lid_joint"}      # also what lies before the start


def test_off_is_as_before(runs):
    r = runs["off"]
    assert not r["told"] and r["failed_at"] is None and not r["ahead"]
    assert not [c for c in r["applied"] if c["by_hand"]] and [m for m in r["mirrored"] if m.get("skipped") == "door verb: the robot moved the part"]
    assert not [c for c in r["applied"] if c["capability"] == "lid.set" and c["arguments"] == {"angle_rad": 0.0}]


def test_a_failed_verb_tells_both_worlds_where_the_part_stands(runs):
    r = runs["fail"]
    a = [c for c in r["applied"] if c["by_hand"]]
    assert a and a[-1]["capability"] == "lid.set" and a[-1]["arguments"] == {"angle_rad": 0.81} and a[-1]["by_hand"] == {"sample_lid_joint": 0.81}
    i = r["applied"].index(a[-1])                          # the record and the scene's world: the true value, not the one asked for
    assert r["applied"][i]["changed"] == {"lid.angle_rad": [1.7, 0.81]} and {"arguments": {"angle_rad": 0.81}, "status": "succeeded"} in r["events"]
    assert r["text"] == r["carrier"] == 1.7 and [c for c in r["applied"][i + 1:] if c["changed"] == {"lid.angle_rad": [0.81, 1.7]}]        # and the instrument's own opening after it starts from there


@pytest.fixture(scope="module")
def planner():
    if not SNAP.exists():
        pytest.skip("default build not on this machine")
    from rua.isaac import index as IX
    return IX._ops()


def test_the_command_that_records_a_measured_part(planner, monkeypatch):
    from matterix_tasks.chemlab_embodied import gestures as G
    from rua.host2.labtask import expand as EXP
    monkeypatch.delenv("HOST2_COVER_REPAIR", raising=False)
    state = {}
    monkeypatch.setattr(G, "runtime_state", lambda _w, _i: dict(state))
    f = lambda iid, j, v, now: (state.clear(), state.update(now), EXP.measured_call(None, iid, j, v))[2]      # noqa: E731
    assert f("antonpaar_litesizerdls", "sample_lid_joint", 0.81, {"lid.angle_rad": 1.7}) == {"instrument": "antonpaar_litesizerdls", "capability": "lid.set", "arguments": {"angle_rad": 0.81}}
    assert f("antonpaar_litesizerdls", "sample_lid_joint", 1.695, {"lid.angle_rad": 1.7}) is None              # there already
    c = f("hepatochem_photoredoxbox", "lid_joint", 0.1, {"lid.lift_m": 0.0})
    assert c["capability"] == "lid.set_lift" and c["arguments"]["lift_m"] == pytest.approx(0.1 / 2.056917, abs=1e-4)      # the joint's way, in the command's unit
    c = f("carbolite_tf1_12_60_300", "end_seal_left_joint", 0.05, {"end_seal.left.withdrawal_m": 0.12})
    assert c["arguments"] == {"side": "left", "withdrawal_m": 0.05}
    assert f("nabertherm_l9", "door_joint", 0.8, {"door.angle_rad": 0.0}) == {"instrument": "nabertherm_l9", "capability": "door.open", "arguments": {}}      # it knows open and shut only: not shut
    assert f("nabertherm_l9", "door_joint", 0.8, {"door.angle_rad": math.pi / 2}) is None
    assert f("nabertherm_l9", "door_joint", 0.01, {"door.angle_rad": math.pi / 2})["capability"] == "door.close"
    assert f("cytiva_nanoassemblrignite", "lid_joint", 0.9, {"lid.angle_rad": 0.0}) == {"instrument": "cytiva_nanoassemblrignite", "capability": "lid.set", "arguments": {"opened": True}}
    assert f("nabertherm_l9", "power_switch_joint", 0.3, {"door.angle_rad": 0.0}) is None


def test_the_fleet_takes_the_list_of_the_settings():
    """The waiting parts become verbs with their setting: the list and its numbers go with it, or a run would count by the wrong list."""
    from rua.rl_lab import fleet as F
    base = {"HOST2_HAND_PARTS": "1", "HOST2_GC_SAMPLER": "0", "HOST2_PARTS_TOLD": "0", "HOST2_PARR_VENT": "0", "HOST2_RIGHT_LEAF": "0", "HOST2_COVER_REPAIR": "parr_4591"}
    plga, calc, parr = "l6_lab4_plga_np_size", "l6_lab3_calcination", "l6_lab5_parr_hydrogenation"
    n = lambda t, **k: len(F.verb_list(file=F.verbs_file(t, dict(base, **k))))                              # noqa: E731
    assert (n(plga), n(calc), n(parr)) == (404, 374, 214)                                                  # off: the present lists
    assert n(plga, HOST2_PARTS_TOLD="1") == 406 and n(calc, HOST2_PARTS_TOLD="1") == 374
    assert n(calc, HOST2_COVER_REPAIR="parr_4591,antonpaar_autosorb6100") == 382 and n(plga, HOST2_COVER_REPAIR="parr_4591,antonpaar_autosorb6100") == 404
    assert n(parr, HOST2_PARR_VENT="1") == 248 and n(parr, HOST2_PARR_VENT="1", HOST2_GC_SAMPLER="1") == 238 and n(parr, HOST2_GC_SAMPLER="1") == 204
    assert n(plga, HOST2_PARTS_TOLD="1", HOST2_RIGHT_LEAF="1") == 414 and n(parr, HOST2_PARR_VENT="1", HOST2_GC_SAMPLER="1", HOST2_RIGHT_LEAF="1") == 246
    assert n(parr, HOST2_HAND_PARTS="0", HOST2_PARR_VENT="1") == n(parr, HOST2_HAND_PARTS="0")              # without hand parts nothing of it is a verb
