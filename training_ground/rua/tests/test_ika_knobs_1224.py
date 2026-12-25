"""HOST2_IKA_KNOBS (found by an earlier check; rua/host2/ika_knobs.py): the hot plate's stirring and heating are started and stopped by a press of
its speed / temperature knob, not of the Menu key.  No simulator, no model.

* off (the default): the four steps ask the Menu key with the old sentence, letter for letter; nothing of the build's press targets changes;
* on: the same four steps name the key under the command's own knob and call it by the knob; the simulator's word wins over the driver's own;
* no step of any other instrument changes: every command of the build's class table, and every compiled verb list of the ten tasks;
* the face of the two keys is the top of the knob that rides on them (the knob's own collision); axis, joint, travel, size as the build has them;
* the plate's own twin: a press of the knob's key does what the command says, a press of the Menu key does not;
* the plan takes the lists with the knobs when the setting is on, and they are the old lists with these four verbs changed and nothing else."""
from rua import where as WH
import copy
import glob
import json
import os
import sys
from pathlib import Path

import pytest

from rua.host2 import ika_knobs as IK
from rua.tests.start_default import live_lists, stands

ROOT = Path(__file__).resolve().parents[2]
BUILD = WH.SNAPSHOT
ROOM = ROOT / "rua/host2/checks/room"
IID = "ika_plate_rctdigital"
# the four steps of the acetanilide task: (command, its argument, the plate's state before it) -> the key under the command's knob
STEPS = [("stirring.set", {"on": True}, {"stirring.on": False, "heating.on": False}, "speed_push_key", "speed knob"),
         ("heating.set", {"on": True}, {"stirring.on": True, "heating.on": False}, "temp_push_key", "temperature knob"),
         ("heating.set", {"on": False}, {"stirring.on": True, "heating.on": True}, "temp_push_key", "temperature knob"),
         ("stirring.set", {"on": False}, {"stirring.on": True, "heating.on": False}, "speed_push_key", "speed knob")]


@pytest.fixture(scope="module")
def planner():
    if not BUILD.is_dir():
        pytest.skip("default build not on this machine")
    from rua.isaac import index as IX
    return IX._ops()


@pytest.fixture()
def G(planner):
    from matterix_tasks.chemlab_embodied import gestures as G_
    yield G_
    IK.restore()


def ask(planner, monkeypatch, cap, args, state, word):
    from matterix_tasks.chemlab_embodied import gestures as G_

    from rua.host2.labtask import expand as EXP
    monkeypatch.setattr(G_, "runtime_state", lambda world, iid: dict(state))
    ex = EXP.Expander(world=None, gesture_planner=planner, ika_knobs=word)
    return [v for v in ex.instrument_op(IID, {"calls": [{"capability": cap, "arguments": args}], "verb": "run"}) if v["verb_class"] != "base"]


# ------------------------------------------------------------------------------------------------ the switch
def test_off_unless_asked(monkeypatch):
    monkeypatch.delenv(IK.ENV, raising=False)
    assert not IK.on() and not IK.on("0") and IK.on("1")
    monkeypatch.setenv(IK.ENV, "1")
    assert IK.on() and not IK.on("0")                                   # another process's word wins
    assert stands(IK.ENV)
    assert f'ika_knobs=os.environ.get("{IK.ENV}", "0")' in (ROOT / "rua/host2/host.py").read_text()      # the simulator says it to its driver


# ------------------------------------------------------------------------------------------------ the four steps
@pytest.mark.parametrize("cap,args,state,key,knob", STEPS)
def test_off_the_step_is_the_old_one(planner, monkeypatch, cap, args, state, key, knob):
    monkeypatch.delenv(IK.ENV, raising=False)
    for word in (None, "0"):
        (v,) = ask(planner, monkeypatch, cap, args, state, word)
        assert v["verb_class"] == "press" and v["gesture"]["key"] == v["target"] == v["item"] == "menu_key"
        assert v["instruction"] == "Press the menu_key key of ika_plate_rctdigital."
    monkeypatch.setenv(IK.ENV, "1")                                     # this process's own switch on, the simulator's off: the simulator's word holds
    assert ask(planner, monkeypatch, cap, args, state, "0")[0]["instruction"] == "Press the menu_key key of ika_plate_rctdigital."


@pytest.mark.parametrize("cap,args,state,key,knob", STEPS)
def test_on_the_step_names_the_knob_of_its_command(planner, monkeypatch, cap, args, state, key, knob):
    monkeypatch.delenv(IK.ENV, raising=False)
    (old,) = ask(planner, monkeypatch, cap, args, state, "0")
    (v,) = ask(planner, monkeypatch, cap, args, state, "1")             # the simulator's word alone turns it on
    assert v["gesture"]["key"] == v["gesture"]["target"] == v["target"] == v["item"] == key
    assert v["instruction"] == f"Press the {knob} (key {key}) of ika_plate_rctdigital." == IK.sentence(IID, key)
    assert v["k"] == old["k"] and v["verb_class"] == old["verb_class"] == "press" and v["capability"] == old["capability"] == cap      # the same place in the list
    assert {k: x for k, x in v.items() if k not in ("gesture", "target", "item", "instruction")} == {k: x for k, x in old.items() if k not in ("gesture", "target", "item", "instruction")}
    assert {k: x for k, x in v["gesture"].items() if k not in ("key", "target", "label")} == {k: x for k, x in old["gesture"].items() if k not in ("key", "target", "label")}
    monkeypatch.setenv(IK.ENV, "1")
    assert ask(planner, monkeypatch, cap, args, state, None)[0]["gesture"]["key"] == key      # a runner that does not say: this process's own


def test_a_step_that_changes_nothing_is_still_no_verb(planner, monkeypatch):
    """The planner presses only when the state must change; that is its rule and stays."""
    assert ask(planner, monkeypatch, "stirring.set", {"on": True}, {"stirring.on": True}, "1") == []
    assert ask(planner, monkeypatch, "heating.set", {"on": False}, {"heating.on": False}, "1") == []


def test_the_key_must_be_a_key_of_this_lab():
    spec = [{"kind": "press", "target": "menu_key", "label": "stirring.set menu_key"}]
    call = {"capability": "stirring.set", "arguments": {"on": True}}
    assert IK.gestures(IID, call, spec, "1", is_key=lambda i, k: False) is spec           # another model of the plate without that key: as it came
    out = IK.gestures(IID, call, spec, "1", is_key=lambda i, k: True)
    assert out == [{"kind": "press", "target": "speed_push_key", "label": "stirring.set speed_push_key", "asked_before": "menu_key"}] and spec[0]["target"] == "menu_key"
    assert IK.gestures(IID, call, spec, "0", is_key=lambda i, k: True) is spec
    other = [{"kind": "press", "target": "lock_key", "label": "x"}]
    assert IK.gestures(IID, call, other, "1", is_key=lambda i, k: True) is other          # only a press that asked the Menu key


def test_the_sentence_goes_by_the_verb():
    from rua.skills.press import instruction as I

    v = {"instrument": IID}
    assert I.instruction(v, None, {"key": "menu_key", "capability": "stirring.set"}) == "Press the menu_key key of ika_plate_rctdigital."
    assert I.instruction(v, None, {"key": "speed_push_key", "capability": "stirring.set"}) == "Press the speed knob (key speed_push_key) of ika_plate_rctdigital."
    assert I.instruction(v, None, {"key": "temp_push_key", "capability": "heating.set", "hold_s": 2.0}) == "Press the temperature knob (key temp_push_key) of ika_plate_rctdigital and hold it pressed for 2.0 s."
    assert I.instruction(v, None, {"key": "speed_push_key", "capability": "panel.press"}) == "Press the speed_push_key key of ika_plate_rctdigital."     # a press nobody made for the command: as before
    assert I.instruction(v, None, {"key": "speed_push_key", "capability": "heating.set"}) == "Press the speed_push_key key of ika_plate_rctdigital."     # not that command's knob
    assert I.instruction({"instrument": "mt_xpr204e"}, None, {"key": "key_tare", "capability": "balance.tare"}) == "Press the key_tare key of mt_xpr204e."
    assert I.instruction({"instrument": "mt_xpr204e"}, None, {"key": "key_door_left", "keys": ["key_door_left", "key_door_right"]}) == "Press the key_door_left key, then the key_door_right key of mt_xpr204e."


# ------------------------------------------------------------------------------------------------ nothing else changes
def test_no_other_command_of_any_instrument_changes(planner):
    """Every command of the build's class table (all instruments, not only the ten tasks'): the planner's press for it, with the switch on, is the very
    object it was; only the plate's two commands get another key."""
    from matterix_tasks.chemlab_embodied import instrument_ops as IO

    changed, n = [], 0
    for (iid, cap), _row in sorted(planner.cls.items()):
        fn = IO.OPS.get((iid, cap)) or planner._power_switch(iid, cap)
        if fn is None:
            continue
        for args in ({"on": True, "enabled": True, "connected": True}, {"on": False, "enabled": False, "connected": False}):
            try:
                specs = list(fn(dict(args), {}))
            except Exception:  # noqa: BLE001 - a gesture function that needs the scene's state
                continue
            n += 1
            out = IK.gestures(iid, {"capability": cap, "arguments": args}, specs, "1")
            if out is not specs:
                changed.append((iid, cap, [g.get("target") for g in specs], [g.get("target") for g in out]))
    assert n >= 40                                                      # (96 on 12-24: 48 commands with a gesture of their own, switched on and off)
    assert sorted(set((i, c) for i, c, _a, _b in changed)) == [(IID, "heating.set"), (IID, "stirring.set")]
    assert all(a == ["menu_key"] and b == [IK.KNOBS[(i, c)]["key"]] for i, c, a, b in changed)


@live_lists
def test_only_the_acetanilide_lists_change_and_only_these_four_verbs():
    files = sorted(f for f in glob.glob(str(ROOM / "*_verbs.json")) if f"_{IK.LIST_TAG}_verbs" not in f)
    assert len(files) >= 80
    hit = {}
    for f in files:
        doc = json.loads(Path(f).read_text())
        was = copy.deepcopy(doc)
        new, ks = IK.in_list(doc)
        assert doc == was                                               # the list given is not touched
        if not ks:
            assert new == doc
            continue
        hit[Path(f).name] = ks
        old_v = [v for c in doc["commands"] for v in c.get("verbs") or []]
        new_v = [v for c in new["commands"] for v in c.get("verbs") or []]
        assert [v["k"] for v in old_v] == [v["k"] for v in new_v]       # the same numbers
        diff = [(a, b) for a, b in zip(old_v, new_v) if a != b]
        assert [b["k"] for _a, b in diff] == ks and len(ks) == 4
        for a, b in diff:
            row = IK.KNOBS[(IID, b["capability"])]
            assert a["instruction"] == "Press the menu_key key of ika_plate_rctdigital." and b["instruction"] == IK.sentence(IID, row["key"])
            assert b["gesture"]["key"] == b["item"] == b["target"] == row["key"] and a["gesture"]["key"] == "menu_key"
            assert {k: x for k, x in a.items() if k not in ("gesture", "item", "target", "instruction")} == {k: x for k, x in b.items() if k not in ("gesture", "item", "target", "instruction")}
        assert [b["capability"] for _a, b in diff] == ["stirring.set", "heating.set", "heating.set", "stirring.set"]      # stir on, heat on, heat off, stir off
        assert {k: x for k, x in new.items() if k != "commands"} == {k: x for k, x in doc.items() if k != "commands"}
    assert hit and all(n.startswith("lab1_acetanilide") for n in hit)   # no other task presses a key of the plate


@live_lists
def test_the_plan_takes_the_lists_with_the_knobs():
    from rua.rl_lab import fleet as FL

    t = "l6_lab1_acetanilide_campaign"
    assert IK.ENV in FL.LISTS_OWN
    for room in (None, "hood", "hood_bench", "paper_hood"):
        env = {"HOST2_ROOM_INVENTORY": f"{t}={room}"} if room else {}
        for hp in ("0", "1", "2"):
            off = FL.verbs_file(t, dict(env, HOST2_HAND_PARTS=hp, HOST2_IKA_KNOBS="0"))
            on = FL.verbs_file(t, dict(env, HOST2_HAND_PARTS=hp, HOST2_IKA_KNOBS="1"))
            assert f"_{IK.LIST_TAG}_verbs" not in off.name and on.name == off.name.replace("_verbs.json", f"_{IK.LIST_TAG}_verbs.json") and on.is_file()
            new, ks = IK.in_list(json.loads(off.read_text()))
            assert json.loads(on.read_text()) == new and len(ks) == 4   # the list with the knobs IS the old list with the four verbs changed
    for other in (x for x in FL.VERBS if x != t):                       # a task without the plate keeps its list
        assert FL.verbs_file(other, {"HOST2_IKA_KNOBS": "1"}) == FL.verbs_file(other, {"HOST2_IKA_KNOBS": "0"})


# ------------------------------------------------------------------------------------------------ the face of the two keys
def test_the_face_is_the_top_of_the_knob(G):
    names = ("mt_xpr204e", "alicat_mc_1slpm_rev6", "shimadzu_tocl", "esco_efa5uduvw", "parr_4591")
    before = {i: G._press_targets(i) for i in (IID,) + names}
    out = IK.index()
    assert IK.index() == out and G._press_targets._inner is not None and not getattr(G._press_targets._inner, "_ika_knobs", False)      # wrapped once
    T = G._press_targets(IID)
    assert sorted(T) == sorted(before[IID])
    for key, knob in (("speed_push_key", "knob_speed"), ("temp_push_key", "knob_temperature")):
        a, b = before[IID][key], T[key]
        assert a["point"][2] == pytest.approx(0.050) and b["point"][2] == pytest.approx(0.0653)          # the stem under the knob -> the knob's top (collision cylinder 17 mm on the key)
        assert tuple(b["point"][:2]) == pytest.approx(tuple(a["point"][:2])) and b["face_from_knob"] == knob and tuple(b["point_of_key"]) == pytest.approx(tuple(a["point"]))
        assert {k: x for k, x in b.items() if k not in ("point", "face_from_knob", "point_of_key")} == {k: x for k, x in a.items() if k != "point"}      # axis, joint, travel, box: the build's
        assert b["travel"] == pytest.approx(0.0015) and b["joint"] == key + "_joint" and b["kind"] == "joint"
        assert out[key]["face"] == [round(float(x), 4) for x in b["point"]] and out[key]["on"] == knob
    assert {k: x for k, x in T.items() if k not in ("speed_push_key", "temp_push_key")} == {k: x for k, x in before[IID].items() if k not in ("speed_push_key", "temp_push_key")}
    for i in names:                                                     # no other instrument's keys
        assert G._press_targets(i) == before[i]
    IK.restore()
    assert G._press_targets(IID) == before[IID] and not getattr(G._press_targets, "_ika_knobs", False)


def test_face_rows_leaves_what_it_does_not_know():
    T = {"speed_push_key": {"kind": "joint", "point": (0.046, -0.11, 0.05), "axis": (0.0, 0.0, -1.0), "joint": "speed_push_key_joint", "travel": 0.0015},
         "menu_key": {"kind": "joint", "point": (-0.03, -0.112, 0.0477), "axis": (0.0, 0.0, -1.0)}}
    assert IK.face_rows("mt_xpr204e", T, lambda *a: 0.0153) is T
    assert IK.face_rows(IID, T, lambda *a: None) is T                   # a model without a knob over the key
    assert IK.face_rows(IID, T, lambda *a: 0.2) is T                    # nothing that far is a knob on a key
    out = IK.face_rows(IID, T, lambda i, link, p, a: 0.0153 if link == "knob_speed" else None)
    assert out is not T and out["menu_key"] is T["menu_key"] and T["speed_push_key"]["point"] == (0.046, -0.11, 0.05)
    assert out["speed_push_key"]["point"] == pytest.approx((0.046, -0.11, 0.0653)) and out["speed_push_key"]["travel"] == 0.0015
    assert IK.face_rows(IID, out, lambda *a: 0.0153) is out             # once


# ------------------------------------------------------------------------------------------------ the plate itself
def test_the_plates_twin_does_what_the_command_says_at_the_knob_and_not_at_the_menu_key():
    """The build's own twin of the panel (Chemistry-Sim scripts/asset_runtime, as its test_panel_ui_ika_plate_rctdigital.py plays it): the four steps in
    the task's order.  A press of the key the step names with the switch on puts the plate into the state the command asks; a press of the Menu key never does."""
    scripts = BUILD / "chemsim/scripts"
    if not (scripts / "asset_runtime/ika_plate_rctdigital.py").is_file():
        pytest.skip("the build's twin of the plate is not on this machine")
    sys.path.insert(0, str(scripts))
    try:
        from asset_runtime import ika_plate_rctdigital as rt
    finally:
        sys.path.remove(str(scripts))

    def rig():
        h = rt.IkaPlateRctdigitalRuntime("plate_1")
        h.register_principal("agent", "agent")
        h.register_principal("eval", "evaluator")
        A, E, n = h.session("agent"), h.session("eval"), [0]

        def call(s, cap, **args):
            n[0] += 1
            r = s.invoke(instance_id="plate_1", capability_id=cap, arguments=args, request_id=f"p{n[0]}")
            assert r["status"] == "succeeded", (cap, args, r)
            return r["result"]

        def state():
            o = E.read(instance_id="plate_1", state_ids=["stirring.on", "heating.on"])["observations"]
            return {k: v["value"] for k, v in o.items()}

        call(E, "plant.configure", **dict(rt.PLANT_EXAMPLE, noise_seed=1))
        assert call(A, "panel.switch", input_id="power_switch", position="on")["accepted"]
        return (lambda key: call(A, "panel.press", input_id=key, duration_s=0.1)["accepted"]), state

    press, state = rig()                                                # with the switch: the key under the command's knob
    assert state() == STEPS[0][2]
    for cap, args, before, key, _knob in STEPS:
        assert state() == before
        assert press(key) is True
        assert state()[cap.split(".")[0] + ".on"] is args["on"]         # the plate does what the command says
    assert state() == {"stirring.on": False, "heating.on": False}

    press, state = rig()                                                # without it: the Menu key
    assert press("menu_key") is True and state() == {"stirring.on": False, "heating.on": False}      # the menu opens, nothing stirs
    assert press("menu_key") is True                                    # (and shuts again)
    assert press("speed_push_key") is True and state()["stirring.on"] is True
    assert press("menu_key") is False and state() == {"stirring.on": True, "heating.on": False}      # refused while it stirs; no heating starts
