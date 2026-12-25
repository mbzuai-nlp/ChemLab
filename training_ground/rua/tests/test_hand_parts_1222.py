"""12-22: the instruments' lids, doors, end seals, vent handles and vessels that the whole-lab tasks' commands
move are verbs for the hand (rua/host2/labtask/expand.py HAND_PARTS), behind ONE setting HOST2_HAND_PARTS.  No simulator, no model.

* off (the default of this process): every call expands exactly as before (text-side, with the planner's note);
* every row rests on the build's own asset: the joint is there with that type, the goal lies in its range, the request and the state are
  the contract's own, the scale is the joint's range over the runtime's;
* on: each kind of row becomes one door verb with the joint's goal; a part that stands there already is no verb; what the real instrument
  moves by itself stays text-side with the manual's place;
* the simulator's setting reaches its driver's expander; fleet.verbs_file gives the list with the parts when the setting is on;
* the lists with the parts differ from the old ones by these verbs (and walks) only, and each of them has a row in the body's doable table."""
from rua import where as WH
from rua.tests.start_default import stands      # 0 in the live repo, a frozen version's own value there
import glob
import json
import math
import os
import re
from pathlib import Path

import pytest
from rua.tests import needs

ROOT = Path(__file__).resolve().parents[2]
BUILD = Path(f"{WH.SNAPSHOT}")
ROOM = ROOT / "rua/host2/checks/room"


@pytest.fixture(scope="module")
def planner():
    if not BUILD.is_dir():
        pytest.skip("default build not on this machine")
    from rua.isaac import index as IX
    return IX._ops()


@pytest.fixture(scope="module")
def contracts():
    out = {}
    for f in glob.glob(str(BUILD / "chemsim/assets/*/*/*/asset.contract.json")):
        c = json.loads(Path(f).read_text())
        out[str(c.get("asset_type_id")).split("instrument.")[-1]] = c
    return out


def ids(c, key):
    x = c.get(key) or []
    return set(x) if isinstance(x, dict) else {y.get("id") or y.get("state_id") or y.get("capability_id") for y in x}


def expander(planner, monkeypatch, state, on=True):
    from matterix_tasks.chemlab_embodied import gestures as G

    from rua.host2.labtask import expand as EXP
    monkeypatch.setattr(G, "runtime_state", lambda world, iid: dict(state))
    return EXP.Expander(world=None, gesture_planner=planner, hand_parts="1" if on else "0")


def test_the_setting_is_off_unless_asked(monkeypatch):
    from rua.host2.labtask import expand as EXP
    monkeypatch.delenv("HOST2_HAND_PARTS", raising=False)
    assert not EXP.hand_parts_on() and not EXP.hand_parts_on("0") and EXP.hand_parts_on("1") and not EXP.Expander().hand_parts
    monkeypatch.setenv("HOST2_HAND_PARTS", "1")
    assert EXP.hand_parts_on() and EXP.Expander().hand_parts and not EXP.Expander(hand_parts="0").hand_parts      # the simulator's word wins


@pytest.mark.parametrize("iid,cap,args", [("hach_dr6000", "lid.set_angle", {"angle_rad": 1.5708}), ("parr_4591", "vent.set_open", {"open": True}),
                                          ("nabertherm_l9", "door.open", {}), ("milestone_dma80", "dust_cover.set", {"opened": True})])
def test_off_every_call_expands_as_before(planner, monkeypatch, iid, cap, args):
    ex = expander(planner, monkeypatch, {}, on=False)
    assert ex.instrument_op(iid, {"calls": [{"capability": cap, "arguments": args}], "verb": "open"}) == []
    if planner.classify(iid, cap) != "R":                   # the planner's own note, as on 12-20; a call it classes R left no note then either
        assert len(ex.symbolic) == 1 and "no gesture model yet" in ex.symbolic[0]["notes"][0] and "text-side" not in " ".join(ex.symbolic[0]["notes"])
    else:
        assert not ex.symbolic


def test_every_row_rests_on_the_builds_own_asset(planner, contracts):
    from matterix_tasks.chemlab_embodied import gestures as G

    from rua.host2.labtask import expand as EXP
    assert len(EXP.HAND_PARTS) >= 17
    for (iid, cap), a in EXP.HAND_PARTS.items():
        c = contracts[iid]
        assert cap in ids(c, "capabilities"), (iid, cap)
        assert a.get("real"), (iid, cap)                    # how the real part is worked, with its source or marked as an estimate
        assert (iid, cap) not in EXP.ASSET_GESTURES and (iid, cap) not in EXP.INSTRUMENT_SIDE
        if a["kind"] == "press":
            continue
        for side in (("left", "right") if "{side}" in a["joint"] else ("",)):
            joint, state = a["joint"].format(side=side), a["state"].format(side=side)
            ji = G.joint_info(iid, joint)
            assert ji is not None, (iid, joint)
            assert ji["type"] == ("prismatic" if a["kind"] == "slide" else ji["type"]) and (a["kind"] == "slide" or ji["type"] in ("revolute", "continuous")), (iid, joint)
            assert state in ids(c, "state_slots"), (iid, state)
            lo, hi = ji.get("lower"), ji.get("upper")
            goals = [a["goal"][k] for k in ("value", "open", "shut") if k in a["goal"]]
            if ji["type"] != "continuous":
                assert all(lo - 1e-6 <= g <= hi + 1e-6 for g in goals), (iid, joint, goals, lo, hi)
            assert G.handle_box(iid, joint) is not None, (iid, joint)          # the door facts' grip comes from here
    a = EXP.HAND_PARTS[("hepatochem_photoredoxbox", "lid.set_lift")]            # the mirror row's scale: 0.12 m of lift = the joint's whole way
    assert G.joint_info("hepatochem_photoredoxbox", a["joint"])["upper"] == pytest.approx(0.12 * a["scale"], abs=1e-4)


CASES = [  # iid, capability, arguments, the runtime's state, joint, goal, first word of the sentence
    ("nabertherm_l9", "door.open", {}, {"door.angle_rad": 0.0}, "door_joint", math.pi / 2, "Open"),
    ("nabertherm_l9", "door.close", {}, {"door.angle_rad": math.pi / 2}, "door_joint", 0.0, "Close"),
    ("rigaku_miniflex600_external_cooling", "access.set_door_angle", {"angle_rad": 1.2}, {"access.door_angle_rad": 0.0}, "door_joint", 1.2, "Open"),
    ("carbolite_tf1_12_60_300", "scene.set_end_seal", {"side": "left", "withdrawal_m": 0.12}, {"end_seal.left.withdrawal_m": 0.0}, "end_seal_left_joint", 0.12, "Open"),
    ("carbolite_tf1_12_60_300", "scene.set_end_seal", {"side": "right", "withdrawal_m": 0}, {"end_seal.right.withdrawal_m": 0.12}, "end_seal_right_joint", 0.0, "Close"),
    ("antonpaar_autosorb6100", "guard.set", {"angle_rad": 1.5}, {"guard.angle_rad": 0.0}, "guard_joint", 1.5, "Open"),
    ("hach_dr6000", "lid.set_angle", {"angle_rad": math.pi / 2}, {"lid.angle_rad": 0.0}, "lid_hinge", math.pi / 2, "Open"),
    ("jasco_ftir4700", "lid.set_angle", {"angle_rad": 0.0}, {"lid.angle_rad": math.pi / 2}, "joint_sample_lid", 0.0, "Close"),
    ("hepatochem_photoredoxbox", "lid.set_lift", {"lift_m": 0.12}, {"lid.lift_m": 0.0}, "lid_joint", 0.24683, "Open"),
    ("hepatochem_photoredoxbox", "lid.set_lift", {"lift_m": 0}, {"lid.lift_m": 0.12}, "lid_joint", 0.0, "Close"),
    ("milestone_dma80", "dust_cover.set", {"opened": True}, {"dust_cover.angle_rad": 0.0}, "dust_cover_joint", 1.65, "Open"),
    ("antonpaar_litesizerdls", "lid.set", {"angle_rad": 0.0}, {"lid.angle_rad": 1.7, "lid.released": True}, "sample_lid_joint", 0.0, "Close"),   # (opening: the OPEN button, the instrument's)
    ("microtrac_turbiscanlab", "lid.set", {"opened": False}, {"lid.lift_m": 0.03, "lid.open": True}, "lid_joint", 0.0, "Close"),
    ("cytiva_nanoassemblrignite", "lid.set", {"opened": True}, {"lid.angle_rad": 0.0}, "lid_joint", 1.75, "Open"),
    ("cytiva_nanoassemblrignite", "block.set", {"opened": False}, {"block.angle_rad": 1.35}, "rotating_block_joint", 0.0, "Close"),
    ("parr_4591", "vent.set_open", {"open": True}, {"vent.open": False}, "vent_handle_joint", math.pi / 2, "Open"),
    ("parr_4591", "vent.set_open", {"open": False}, {"vent.open": True}, "vent_handle_joint", 0.0, "Close"),
    ("parr_4591", "lid.open", {}, {"lid.lift_m": 0.0}, "lid_joint", 0.12, "Open"),
    ("parr_4591", "lid.close", {}, {"lid.lift_m": 0.12}, "lid_joint", 0.0, "Close"),
    ("buchi_minispray", "vessel.set_lower", {"lower_m": 0.05}, {"vessel.lower_m": 0.0}, "collection_vessel_joint", 0.05, "Open"),
]


@pytest.mark.parametrize("iid,cap,args,state,joint,goal,word", CASES)
def test_on_the_part_is_a_door_verb_before_the_command(planner, monkeypatch, iid, cap, args, state, joint, goal, word):
    from rua.host2.labtask import doable as DO
    from rua.host2.labtask import expand as EXP
    monkeypatch.setenv("HOST2_HAND_PARTS_ALL", "1")        # 12-23: every row, also those that wait for a hand's OK (HAND_PARTS_WAIT)
    ex = expander(planner, monkeypatch, state)
    out = ex.instrument_op(iid, {"calls": [{"capability": cap, "arguments": args}], "verb": "x"})
    assert len(out) == 1 and not ex.symbolic and not ex.unexpanded
    v = out[0]
    g = v["gesture"]
    assert v["verb_class"] == "door" and v["source"] == "asset gesture" and v["capability"] == cap and v["instrument"] == iid and v["verb"] == "instrument"
    assert g["joint"] == joint and g["target"] == pytest.approx(goal, abs=1e-4) and g["kind"] == EXP.HAND_PARTS[(iid, cap)]["kind"] and g["tol"] is None
    assert v["instruction"].startswith(f"{word} the {re.sub('_joint$', '', joint)} of {iid}")
    assert json.loads(json.dumps(v)) == v                                    # goes over the wire as it is
    objs, kinds = DO.names_of(v)
    assert f"{iid}:{g['part']}" in objs and ("shut" if word == "Close" else "open") in kinds
    # the runtime has it there already (as after the command ran): nothing to do, nothing text-only
    a = EXP.HAND_PARTS[(iid, cap)]
    there = {k: (goal / a.get("scale", 1.0) if isinstance(x, float) or (isinstance(x, int) and not isinstance(x, bool)) else (not x if k == a["state"].format(side=args.get("side", "")) else x))
             for k, x in state.items()}
    ex2 = expander(planner, monkeypatch, there)
    assert ex2.instrument_op(iid, {"calls": [{"capability": cap, "arguments": args}]}) == [] and not ex2.symbolic


def test_on_a_lid_its_own_button_opens_is_the_hands_only_to_shut(planner, monkeypatch):
    """Litesizer 500 manual: 'Open the chamber by pushing the OPEN button', 'Close the chamber': opening stays the instrument's, as with the switch off."""
    from rua.host2.labtask import expand as EXP
    assert EXP.HAND_PARTS[("antonpaar_litesizerdls", "lid.set")].get("way") == "shut"
    ex = expander(planner, monkeypatch, {"lid.angle_rad": 0.0, "lid.released": True})
    assert ex.instrument_op("antonpaar_litesizerdls", {"calls": [{"capability": "lid.set", "arguments": {"angle_rad": 1.7}}], "verb": "x"}) == []


def test_on_what_the_instrument_moves_itself_stays_text_side_with_the_manuals_place(planner, monkeypatch):
    from rua.host2.labtask import expand as EXP
    ex = expander(planner, monkeypatch, {})
    assert ex.instrument_op("binder_vd56", {"calls": [{"capability": "vent.set_valve", "arguments": {"opened": True}}]}) == []
    assert "section 6.4.2" in ex.symbolic[0]["notes"][-1] and "text-side" in ex.symbolic[0]["notes"][-1]
    assert ex.instrument_op("antonpaar_autosorb6100", {"calls": [{"capability": "dewar.set", "arguments": {"lift_m": 0.29}}]}) == []
    assert "elevator" in ex.symbolic[1]["notes"][-1]
    for k, why in EXP.INSTRUMENT_SIDE.items():
        assert k not in EXP.HAND_PARTS and ("manual" in why or "guide" in why)


def test_the_gc_oven_door_is_the_same_verb_on_and_off(planner, monkeypatch):
    out = []
    for on in (False, True):
        ex = expander(planner, monkeypatch, {"lid.angle_rad": 0.0}, on=on)
        out.append(ex.instrument_op("agilent_gc8890b", {"calls": [{"capability": "lid.set_angle", "arguments": {"angle_rad": 1.4}}], "verb": "open"}))
    assert out[0] == out[1] and out[0][0]["gesture"]["joint"] == "oven_door_joint"


def test_the_simulators_setting_reaches_its_drivers_expander():
    from rua.host2.labtask import executor as EX
    from rua.host2.labtask import run as LR

    class Host:
        def __init__(self, health):
            self.health = health

        def get(self, path):
            if self.health is None:
                raise RuntimeError("a stand-in")
            return self.health

    for health, want in (({"ok": True, "hand_parts": "1"}, True), ({"ok": True, "hand_parts": "0"}, False), ({"ok": True}, False), (None, False)):
        r = LR.HostRunner(Host(health), lambda s: None)
        r.start = lambda task_id, world, st: {}
        ex = EX.LabTaskExecutor(runner=r)
        ex.start_episode("t", None, None, {})
        assert ex.ex.hand_parts is want, health
    src = (ROOT / "rua/host2/host.py").read_text()
    assert 'hand_parts=os.environ.get("HOST2_HAND_PARTS", "0")' in src        # what /rua/health says


def test_fleet_gives_the_list_with_the_parts_when_the_setting_is_on(monkeypatch):
    from rua.rl_lab import fleet as FL
    monkeypatch.delenv("HOST2_HAND_PARTS", raising=False)
    t = "l6_lab3_calcination"
    assert FL.verbs_file(t, {"HOST2_HAND_PARTS": "0"}) == FL.VERBS[t]
    on = FL.verbs_file(t, {"HOST2_HAND_PARTS": "1"})
    assert on.name == "lab3_calcination_parts_verbs.json" and on.is_file()
    m = re.search(r"HOST2_HAND_PARTS=\$\{HOST2_HAND_PARTS:-(\w)\}", FL.start_script())
    assert m and FL.hand_parts() is (m[1] in "12") and FL.verbs_file(t) == (on if m[1] in "12" else FL.VERBS[t])     # no word in the plan: what host_up.sh starts
    two = FL.verbs_file(t, {"HOST2_HAND_PARTS": "2"})                                                           # 2 (the person's moves too): its own list where there is one, else the parts list
    assert FL.hand_parts({"HOST2_HAND_PARTS": "2"}) and two.name in ("lab3_calcination_parts_verbs.json", "lab3_calcination_parts2_verbs.json") and two.is_file()
    assert FL.value("HOST2_HAND_PARTS", {"HOST2_HAND_PARTS": "2"}) == "2" and FL.setting("HOST2_HAND_PARTS", {"HOST2_HAND_PARTS": "2"}) is False
    assert FL.verbs_file(FL.TASK, {"HOST2_HAND_PARTS": "1"}) == FL.VERBS[FL.TASK]                                # the ester task has no such part: its list and numbers stay
    assert len(FL.verb_list(t, on)) > len(FL.verb_list(t, FL.VERBS[t]))


def _verbs(f):
    return [(c["i"], c["command"], v) for c in json.loads(Path(f).read_text())["commands"] for v in c.get("verbs") or []]


def test_the_lists_with_the_parts_differ_by_these_verbs_only():
    from rua.host2.labtask import doable as DO
    from rua.host2.labtask import expand as EXP
    from rua.rl_lab import fleet as FL
    rows = {k: v for k, v in json.loads((ROOT / "rua/rl_lab/doable/unitree_g1d_dex3.json").read_text()).items() if isinstance(v, dict) and v.get("state")}
    new, with_file = 0, 0
    for task, old in FL.VERBS.items():
        on = FL.verbs_file(task, {"HOST2_HAND_PARTS": "1"})
        if on == old:
            continue
        with_file += 1
        a, b = _verbs(old), _verbs(on)
        mine = lambda v: v.get("source") == "asset gesture" and (v.get("instrument"), v.get("capability")) in EXP.HAND_PARTS      # noqa: E731
        hand = lambda vs: [(i, c, v["verb_class"], v["instruction"]) for i, c, v in vs if v["verb_class"] != "base" and not mine(v)]    # noqa: E731
        assert hand(a) == hand(b), task                    # every other hand verb: the same, in the same order, under the same command
        assert [c for _, c, _ in a] != [] and {(i, c) for i, c, _ in a} <= {(i, c) for i, c, _ in b}
        parts = [v for _, _, v in b if mine(v)]
        assert not [v for _, _, v in a if mine(v)]
        assert not [v for v in parts if (v["instrument"], v["gesture"]["joint"]) in EXP.HAND_PARTS_WAIT and EXP.HAND_PARTS_WAIT[(v["instrument"], v["gesture"]["joint"])][2] is None], task   # 12-23: a kind that waits is not in the list
        new += len(parts)
        for v in parts:
            assert v["verb_class"] == "door" and v["gesture"]["joint"]
            assert [k for k in rows if DO.match(k, v, task)], (task, v["instruction"])       # a row of the doable table says what a hand did with it
    assert with_file >= 8 and new >= 60                 # (98 on 12-22 22:40; 12-23: the lists are those of the next version: 34 verbs of four waiting kinds stay the lab's)


# ---- 12-23: the end-of-task comparison takes a hand part from the lab's record, by its joint's value --------------------------------
def test_the_labs_record_of_a_hand_parts_joint(monkeypatch):
    needs.lab()
    from matterix_tasks.chemlab_embodied import gestures as G

    from rua.host2.labtask import expand as EXP
    state = {}
    monkeypatch.setattr(G, "runtime_state", lambda world, iid: dict(state))
    assert EXP.recorded_joint(None, "nabertherm_l9", "door_joint") is None                         # no record
    state.update({"door.angle_rad": 1.5708})
    v, tol = EXP.recorded_joint(None, "nabertherm_l9", "door_joint")
    assert abs(v - 1.5708) < 1e-6 and tol == 0.06
    assert EXP.recorded_joint(None, "nabertherm_l9", "power_switch_joint") is None                 # not a hand part's joint
    assert EXP.recorded_joint(None, "agilent_gc8890b", "oven_door_joint") is None                  # nor a door of before
    for (iid, cap), a in EXP.HAND_PARTS.items():                                                    # every row's own joint is found again
        if a.get("kind") == "press" or not a.get("state"):
            continue
        joint, key = a["joint"].replace("{side}", "left"), a["state"].replace("{side}", "left")
        state.clear()
        state[key] = True if "open" in a["goal"] else 0.01
        got = EXP.recorded_joint(None, iid, joint)
        assert got is not None and got[1] in (0.06, 0.006), (iid, cap)


def _verb(iid, part, joint, target, done=True):
    return {"verb_class": "door", "instrument": iid, "item": part, "target": target, "verdict": {"success": done},
            "gesture": {"part": part, "joint": joint, "target": target, "asset_gesture": True}}


def test_a_hand_part_is_compared_with_the_labs_record_not_with_its_last_verb(monkeypatch):
    needs.lab()
    from matterix_tasks.chemlab_embodied import gestures as G

    from rua.host2.labtask import expand as EXP
    from rua.host2.labtask import run as LR
    lite, turb = "antonpaar_litesizerdls", "microtrac_turbiscanlab"
    a, b = EXP.HAND_PARTS[next(k for k in EXP.HAND_PARTS if k[0] == lite)], EXP.HAND_PARTS[next(k for k in EXP.HAND_PARTS if k[0] == turb)]
    lj, tj = a["joint"], b["joint"]
    open_l = float(a["goal"].get("open", a["goal"].get("value", 1.7)))
    state = {lite: {a["state"]: True if "open" in a["goal"] else open_l / float(a.get("scale", 1.0))},       # its own button opened it after the hand shut it
             turb: {b["state"]: True if "open" in b["goal"] else 0.03 / float(b.get("scale", 1.0))}}
    monkeypatch.setattr(G, "runtime_state", lambda world, iid: dict(state.get(iid, {})))
    verbs = [_verb(lite, lj[:-6], lj, 0.0), _verb(turb, tj[:-6], tj, 0.03)]
    rec_l, rec_t = EXP.recorded_joint(None, lite, lj)[0], EXP.recorded_joint(None, turb, tj)[0]
    scene = {f"{lite}:{lj[:-6]}": {"joint": {lj: rec_l}, "open": True}, f"{turb}:{tj[:-6]}": {"joint": {tj: rec_t}, "open": abs(rec_t) > 0.05}}
    read = lambda names: {n: dict(scene[n]) for n in names}
    old = LR.agreement(None, verbs, read, "0")
    assert set(old["differ"]) == {f"{lite}:{lj[:-6]}"} | ({f"{turb}:{tj[:-6]}"} if abs(rec_t) <= 0.05 else set())    # as before the change
    new = LR.agreement(None, verbs, read, "1")
    assert new["checked"] == 2 and new["differ"] == {}
    scene[f"{turb}:{tj[:-6]}"]["joint"][tj] = rec_t - 0.02                                         # the lid in fact 20 mm lower than the record: said
    bad = LR.agreement(None, verbs, read, "1")
    assert list(bad["differ"]) == [f"{turb}:{tj[:-6]}"] and "lab record" in bad["differ"][f"{turb}:{tj[:-6]}"][0]


# ---- 12-23: what the lab holds in a part that a door step moves goes with it (rua/skills/door/riders.py; HOST2_PART_RIDERS) ------------
class _Occ:
    def __init__(self):
        self.slots = [{"iid": "cytiva_nanoassemblrignite", "link": "rotating_block", "slot": {"name": "cartridge"}},
                      {"iid": "cytiva_nanoassemblrignite", "link": "sample_arm", "slot": {"name": "sample"}}]
        self.joints = {"nxgen_cartridge_1": {"slot": 0, "on": True}, "tube_15ml_1": {"slot": 1, "on": True}}


class _Inner:
    def __init__(self):
        self._occ = _Occ()
        self.scene = type("S", (), {"cid_of": {"nxgen_cartridge_1": "nxgen_cartridge_1"}})()


def test_the_links_a_joint_moves(planner):
    from rua.skills.door import riders as RD
    got = RD.below("cytiva_nanoassemblrignite", "rotating_block_joint")
    assert "rotating_block" in got and "syringe_left" in got and "plunger_left" in got and "lid" not in got and "sample_arm" not in got
    assert RD.below("cytiva_nanoassemblrignite", "lid_joint") == {"lid", "lid_handle"} and RD.below("cytiva_nanoassemblrignite", "no_such_joint") == set()


def test_what_sits_in_the_moved_part_is_not_compared_while_it_sits_there(planner, monkeypatch):
    from rua.skills.door import judge as JD
    from rua.skills.door import riders as RD
    inner, iid = _Inner(), "cytiva_nanoassemblrignite"
    base = {"nxgen_cartridge_1": {"pos": [0, 0, 1]}, "nxgen_cartridge_1_cap": {"pos": [0, 0, 1]}, "tube_15ml_1": {"pos": [1, 0, 1]}, "vial": {"pos": [2, 0, 1]}}
    monkeypatch.delenv("HOST2_PART_RIDERS", raising=False)
    ctx = {"collateral": dict(base)}
    assert RD.begin(inner, ctx, iid, "rotating_block_joint") == {} and "riders" not in ctx and ctx["collateral"] == base and RD.line(inner, ctx) is None   # off: as before
    monkeypatch.setenv("HOST2_PART_RIDERS", "1")
    ctx = {"collateral": dict(base)}
    assert RD.begin(inner, ctx, iid, "rotating_block_joint") == {"nxgen_cartridge_1": "cartridge"}
    assert set(ctx["collateral"]) == {"tube_15ml_1", "vial"}                                 # the tube sits on another link: compared as ever
    assert "nxgen_cartridge_1 sits in this part and goes with it" in RD.line(inner, ctx) and "one that comes out of its place is" in RD.line(inner, ctx)
    monkeypatch.setattr(JD, "check_door", lambda inner, ctx: {"success": True, "code": "OK"})
    r = JD.check(inner, ctx)
    assert r["riders"] == ["nxgen_cartridge_1"] and "riders_out" not in r and "nxgen_cartridge_1" not in ctx["collateral"]
    inner._occ.joints["nxgen_cartridge_1"]["on"] = False                                        # it came out of the block: compared again, from where it began
    r = JD.check(inner, ctx)
    assert r["riders_out"] == ["nxgen_cartridge_1"] and ctx["collateral"]["nxgen_cartridge_1"] == base["nxgen_cartridge_1"] and "nxgen_cartridge_1_cap" in ctx["collateral"]
    inner._occ.joints["nxgen_cartridge_1"]["on"] = True
    assert "riders_out" not in JD.check(inner, ctx) and set(ctx["collateral"]) == {"tube_15ml_1", "vial"}
    ctx = {"collateral": dict(base)}                                                             # a step that moves the lid: nothing rides on it
    assert RD.begin(inner, ctx, iid, "lid_joint") == {} and "riders" not in ctx and ctx["collateral"] == base
    assert stands("HOST2_PART_RIDERS")


# ---- 12-23: a part kind no hand has done yet stays the lab's, the others are hand work (expand.HAND_PARTS_WAIT) -----------------------------
def test_a_kind_that_waits_expands_as_with_the_setting_off_and_says_why(planner, monkeypatch):
    from rua.host2.labtask import expand as EXP
    for k in ("HOST2_HAND_PARTS_ALL", "HOST2_FTIR_LID", "HOST2_DR6000_LID", "HOST2_TURBISCAN_LID", "HOST2_COVER_REPAIR", "HOST2_PARTS_TOLD", "HOST2_PARR_VENT", "HOST2_XRD_DOOR"):
        monkeypatch.delenv(k, raising=False)
    for (iid, joint), (owner, why, with_) in EXP.HAND_PARTS_WAIT.items():
        caps = [c for (i, c), a in EXP.HAND_PARTS.items() if i == iid and a.get("joint") == joint]
        assert caps and owner and why and with_ in (None, "lid", "cover", "told", "vent", "xrd"), (iid, joint)             # every row names a row of HAND_PARTS
        for cap in caps:
            assert owner in EXP.waiting(iid, cap)
    call = {"calls": [{"capability": "dust_cover.set", "arguments": {"opened": True}}], "verb": "open"}
    ex = expander(planner, monkeypatch, {"dust_cover.opened": False})
    assert ex.instrument_op("milestone_dma80", call) == []
    assert not ex.symbolic or "stays the lab's until a hand has done it" in " ".join(ex.symbolic[0]["notes"])      # (a call the planner classes R leaves no note)
    ex = expander(planner, monkeypatch, {"vent.open": False})
    assert ex.instrument_op("parr_4591", {"calls": [{"capability": "vent.set_open", "arguments": {"open": True}}], "verb": "open"}) == []
    assert not ex.symbolic or "stays the lab's until a hand has done it" in " ".join(ex.symbolic[0]["notes"])
    monkeypatch.setenv("HOST2_HAND_PARTS_ALL", "1")                                                  # the project's trial: asked of the hand
    ex = expander(planner, monkeypatch, {"dust_cover.opened": False})
    assert [v["gesture"]["joint"] for v in ex.instrument_op("milestone_dma80", call)] == ["dust_cover_joint"]
    monkeypatch.delenv("HOST2_HAND_PARTS_ALL")
    assert EXP.waiting("nabertherm_l9", "door.open") == "" and EXP.waiting("parr_4591", "lid.open") == "" and EXP.waiting("no_such", "x") == ""
    assert EXP.waiting("jasco_ftir4700", "lid.set_angle") and EXP.waiting("jasco_ftir4700", "lid.set_angle", "jasco_ftir4700") == ""     # the simulator's word: its lid repair is on
    c = ("parr_4591", "vent.set_open")                                                               # its repair on: said among the simulator's covers, or this process's own setting
    assert EXP.waiting(*c, covers="parr_4591") and EXP.waiting(*c, covers="parr_4591,parr_4591:vent") == "" and EXP.waiting(*c, covers="parr_4591:vent") == ""
    monkeypatch.setenv("HOST2_PARR_VENT", "1")
    assert EXP.waiting(*c) == "" and EXP.waiting(*c, covers="")
    ex = expander(planner, monkeypatch, {"vent.open": False})
    assert [v["gesture"]["joint"] for v in ex.instrument_op("parr_4591", {"calls": [{"capability": "vent.set_open", "arguments": {"open": True}}], "verb": "open"})] == ["vent_handle_joint"]
    c = ("antonpaar_autosorb6100", next(k for (i, k), a in EXP.HAND_PARTS.items() if i == "antonpaar_autosorb6100" and a["joint"] == "guard_joint"))
    assert EXP.waiting(*c) and EXP.waiting(*c, covers="antonpaar_autosorb6100") == ""
    monkeypatch.setenv("HOST2_DR6000_LID", "1")
    assert EXP.waiting("hach_dr6000", "lid.set_angle") == "" and EXP.waiting("microtrac_turbiscanlab", "lid.set")
