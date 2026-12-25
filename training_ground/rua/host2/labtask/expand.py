"""One chemlab terminal call that needs the robot -> the robot verbs it becomes, in order (lab-level tasks).

Reuses the harness's whole-task executor tables (robot_harness/executors/rua.py): VERB_CLASS_OF (chemlab verb -> skill pack class),
index_gesture (gesture spec -> class + index gesture), instruction_for (the pack's one sentence), and for an instrument operation
the frozen lab's offline gesture planner (rua.isaac.index._ops: InstrumentOps(None).gestures_for on the live text world) - the
same path the executor takes on a live scene.  Nothing new is invented about a verb; what the tables cannot expand is said so.

Stations: with a room table (chemlab world/lab_stations.py) the text world walks to the room station of each thing a verb works on
(robot.walks, implicit).  Here every change of room station is an explicit `base` verb before the verb that needs it; a `goto ZONE`
moves no body (the text world itself only changes the zone), `goto STATION` is a base verb to that station.

A verb spec (one robot verb = one step of a skill pack):
    k, verb_class, verb (chemlab verb or 'instrument' / 'base'), args, item, instrument, target, gesture, station, stations, held,
    plan, instruction, source ('executor table' | 'gesture planner' | 'room walk' | 'labtask door map')
"""
from __future__ import annotations

import math
import os
import re

from rua.host2 import gc_sampler as _GS
from rua.host2.room import atr_unit as _ATR   # (HOST2_ATR_SAMPLE)
from rua.host2 import ika_knobs as _IK      # (HOST2_IKA_KNOBS)

# chemlab robot verbs on room furniture the executor's VERB_CLASS_OF does not list: the storage units' hinged doors.  They
# are the 'door' pack's kind of step (a hinged part swung to a goal); the goal angle is the text world's own (plan to_deg).
DOOR_VERBS = {"open-door": "door", "close-door": "door"}
TEXT_ONLY_VERBS = ("look", "status", "stations")

# 12-20 round 2: instrument operations the build's gesture planner (instrument_ops.OPS) has no entry for, whose physical counterpart
# IS in the build's own asset.  Each is turned into a gesture by the build's OWN gesture function for that kind of part
# (instrument_ops._door_to: a hinged part by hand from where the runtime has it to the angle the request leaves it at; nothing to do
# within its 0.02 rad), then goes through the executor's index_gesture like every planner gesture -> the existing pack (door).
# No new rule, threshold or judge: the pack's facts / success rule / tolerance apply unchanged.
ASSET_GESTURES = {
    ("agilent_gc8890b", "lid.set_angle"): {
        "fn": "_door_to", "joint": "oven_door_joint", "state": "lid.angle_rad", "arg": "angle_rad",
        "evidence": ("asset agilent_gc8890b: model.urdf oven_door_joint revolute 0..1.92 rad (axis -z, damping 0.9); asset.contract "
                     "component oven_door carries capability lid.set_angle (state lid.angle_rad, 0..1.92 rad); the build's "
                     "phys1214_drives.json lists oven_door_joint as 'hand-moved panel part (door)'")},
}

# 12-22 (what a person does with the hands in the real lab is asked of the robot).  Setting HOST2_HAND_PARTS
# ("1" on; else every verb list exactly as before).  The lids, doors, seals, handles and vessels of instruments that the ten whole-lab
# tasks' commands move and that the build's planner has no gesture for ("class M, no gesture model yet"): until now the lab moved them by
# itself when the text command ran.  Each has its joint in the build's asset; one row = that joint and how the request names the place it
# ends at.  The verb is a step of the door pack (a jointed part swung or slid to a goal: its facts, judge, tolerance and reward unchanged),
# asked BEFORE the command runs, like every planner gesture; a part that already stands there is no verb.
#   kind   swing (rad) | slide (m) | press (a key of the instrument, the press pack)
#   joint  the asset's joint;  state  the runtime's own value of it (where it stands now);  scale  joint = state * scale (the build's mirror row)
#   way    "shut": only the way toward 0 is the hand's (the other way the instrument moves the part itself, e.g. after its OPEN button); left out: both ways
#   goal   {"arg": NAME} the request's number * scale | {"arg": NAME, "open": x, "shut": y} a yes / no argument | {"value": x} the request says no number
#   repaired  what holds instead while the instrument stands repaired (HOST2_COVER_REPAIR, rua/host2/cover_repairs.py): the Parr's head is fixed in the stand, the cylinder and its heater go down
#   real   how the real part is worked, with the source (manuals: Chemistry-Sim/references/manuals/<instrument>/)
HAND_PARTS_SETTING = "HOST2_HAND_PARTS"
SAME = {"swing": 0.02, "slide": 0.003}        # nothing to do within this of the goal (the build's own: instrument_ops._door_to, _miele_basket)
HAND_PARTS = {
    ("nabertherm_l9", "door.open"): {"kind": "swing", "joint": "door_joint", "state": "door.angle_rad", "goal": {"value": math.pi / 2},
        "real": "L 9/11: 'flap door (L) which can be used as work platform' (datasheet__laboratory_catalogue, muffle furnaces): swung down by hand at its handle; no lock is named there"},
    ("nabertherm_l9", "door.close"): {"kind": "swing", "joint": "door_joint", "state": "door.angle_rad", "goal": {"value": 0.0}, "real": "as door.open"},
    ("rigaku_miniflex600_external_cooling", "access.set_door_angle"): {"kind": "swing", "joint": "door_joint", "state": "access.door_angle_rad", "goal": {"arg": "angle_rad"},
        "real": "front door by hand, once the Door Lock button has released it: 'The Door Lock button will blink .. You can gently open the door' (quick_guide__miniflex600_operation_unt, step 4)"},
    ("carbolite_tf1_12_60_300", "scene.set_end_seal"): {"kind": "slide", "joint": "end_seal_{side}_joint", "state": "end_seal.{side}.withdrawal_m", "goal": {"arg": "withdrawal_m"},
        "real": "'Work tube end seals are attached to both ends of a work tube' (operating_manual__tf1_12_60_300_installation_operation_instructions, section 6.1): put on and taken off by hand"},
    ("antonpaar_autosorb6100", "guard.set"): {"kind": "swing", "joint": "guard_joint", "state": "guard.angle_rad", "goal": {"arg": "angle_rad"},
        "real": "the safety screen before the analysis stations, swung aside by hand at the asset's guard_handle; no line on it in the saved brochure / SOP (an estimate from the asset)"},
    ("hach_dr6000", "lid.set_angle"): {"kind": "swing", "joint": "lid_hinge", "state": "lid.angle_rad", "goal": {"arg": "angle_rad"},
        "real": "the cell compartment cover (operating_manual__dr6000_user_manual_doc022.53.90367: item 2 of the instrument's figure; 'close the cell compartment cover' in the procedures), by hand"},
    ("jasco_ftir4700", "lid.set_angle"): {"kind": "swing", "joint": "joint_sample_lid", "state": "lid.angle_rad", "goal": {"arg": "angle_rad"},
        "real": "sample compartment lid by hand at the asset's lid_handle (the saved FT/IR-4000 series operating manual, measuring a film: 'open the sample chamber lid and insert the film into the holder')"},
    ("hepatochem_photoredoxbox", "lid.set_lift"): {"kind": "slide", "joint": "lid_joint", "state": "lid.lift_m", "scale": 2.056917, "goal": {"arg": "lift_m"},
        "real": "the box's lid by hand at the asset's lid_handle; no line on it in the saved brochure (an estimate from the asset); scale = the build's mirror row"},
    ("milestone_dma80", "dust_cover.set"): {"kind": "swing", "joint": "dust_cover_joint", "state": "dust_cover.angle_rad", "goal": {"arg": "opened", "open": 1.65, "shut": 0.0},
        "real": "the autosampler's dust cover by hand at the asset's dust_handle; no line on it in the saved brochure (an estimate from the asset); 1.65 rad = the runtime's own open angle"},
    ("antonpaar_litesizerdls", "lid.set"): {"kind": "swing", "joint": "sample_lid_joint", "state": "lid.angle_rad", "goal": {"arg": "angle_rad"}, "way": "shut",
        "real": "the 'cuvette module lid' (operating_manual__litesizer500_instruction_manual_d51ib001en-c, section 2, Fig. 2-7): 'Open the chamber by pushing the OPEN "
                "button' (page 24: the instrument opens it; the button is lid.release, see NOT_YET), 'Close the chamber': shutting is the hand's"},
    ("microtrac_turbiscanlab", "lid.set"): {"kind": "slide", "joint": "lid_joint", "state": "lid.lift_m", "goal": {"arg": "opened", "open": 0.03, "shut": 0.0},
        "real": "the measuring well's cap by hand at the asset's lid_grip; no line on it in the saved data sheets (an estimate from the asset); 0.03 m = the runtime's own lift"},
    ("cytiva_nanoassemblrignite", "lid.set"): {"kind": "swing", "joint": "lid_joint", "state": "lid.angle_rad", "goal": {"arg": "opened", "open": 1.75, "shut": 0.0},
        "real": "'Lift the lid of the instrument' / 'Open the lid of the instrument' (operating_manual__nanoassemblr_ignite_operating_instructions, the loading procedures); 1.75 rad = the runtime's own"},
    ("cytiva_nanoassemblrignite", "block.set"): {"kind": "swing", "joint": "rotating_block_joint", "state": "block.angle_rad", "goal": {"arg": "opened", "open": 1.35, "shut": 0.0},
        "real": "'Rotate the rotating block upwards ..', 'Rotate the rotating block down into the default position' (same manual, cartridge loading); 1.35 rad = the runtime's own"},
    ("parr_4591", "vent.set_open"): {"kind": "swing", "joint": "vent_handle_joint", "state": "vent.open", "goal": {"arg": "open", "open": math.pi / 2, "shut": 0.0},
        "real": "the gas release valve on the head, by hand: 'Open the gas release valve to discharge any internal pressure' (operating_manual__parr_399m_4590_micro_bench_top_reactors); a quarter turn = the asset's joint range"},
    ("parr_4591", "lid.open"): {"kind": "slide", "joint": "lid_joint", "state": "lid.lift_m", "goal": {"value": 0.12}, "repaired": {"joint": "vessel_joint", "scale": 0.2 / 0.12, "goal": {"value": 0.2}},
        "real": "the head is lifted off by hand once the split ring sections and the drop band are off (same manual: 'opened by removing the split ring sections'); 0.12 m = the runtime's own lift"},
    ("parr_4591", "lid.close"): {"kind": "slide", "joint": "lid_joint", "state": "lid.lift_m", "goal": {"value": 0.0}, "repaired": {"joint": "vessel_joint", "scale": 0.2 / 0.12}, "real": "as lid.open"},
    ("buchi_minispray", "vessel.set_lower"): {"kind": "slide", "joint": "collection_vessel_joint", "state": "vessel.lower_m", "goal": {"arg": "lower_m"},
        "real": "'Product collection vessel' (item 15 of the figure, operating_manual__mini_spray_dryer_s300_om_11594255), taken down from the cyclone by hand"},
}
# what stays the instrument's own with the setting on: the real instrument moves it by a motor or a valve of its own (manual, place)
INSTRUMENT_SIDE = {
    ("binder_vd56", "vent.set_valve"): (
        "VD 56 (E3.1): the ventilation valve is a valve of the controller, no hand part: 'set the desired pressure set-point to atmospheric "
        "pressure. The ventilation valve opens' (operating_manual__binder_vd_e3-1_7001-0383, section 6.4.2, page 53)"),
    ("antonpaar_autosorb6100", "dewar.set"): (
        "autosorb 6100: the analysis Dewar stands on the instrument's own elevator, raised and lowered by the instrument ('the Dewar goes "
        "down during the helium removal step', quick_guide__dku_autosorb6100_sop_zh, section 2.9)"),
}

# a person's hand does it, the model's asset cannot be asked yet (the instrument's owner; then one row above)
NOT_YET = {
    ("antonpaar_litesizerdls", "lid.release"): (
        "the lid's release button: the asset has the part (open_button_joint, 2 mm of travel) but it is no key of the 3D panel (the build's press "
        "targets of this instrument are empty), so the press pack has nothing to press; once it is a key: a row of kind 'press', key 'open_button'"),
}


# 12-22 (the same order of the project): moves of a vessel that the text world gives to "the lab's person" because the old one-arm
# gripper could not do them, done by the robot's hands: the command stays as it is, the hand picks the vessel up where it stands and
# places it where the command says (two verbs of the packs pick and place; facts, judges, tolerances, rewards unchanged).  With
# HOST2_HAND_PARTS=2 only (everything of 1, and these); at 0 / 1 the scene moves the vessel itself (room/port.py _person_step).
#   real   how the real thing is done by hand, with the source
HAND_MOVES = {
    ("person-load", "radleys_mya4"): {"real": "the flask with its reflux tube is set into the zone from the front, under the fixed reflux head, while the zone's reflux insert is "
                                              "out of the head's slot: 'Angle the glassware as you place it into the insert' (Mya 4 manual issue 16, p. 69; the insert: p. 21, p. 35); "
                                              "in the room the insert of zone 3 lies on the head (HOST2_GLASS_REPAIR, rua/host2/glass_repairs.py)"},
    ("person-unload", "radleys_mya4"): {"real": "as person-load, the way out"},
}


# 12-23: a part kind that no hand has done yet stays the lab's - the text command moves it as before - while the other kinds are hand
# work.  (instrument, joint as in HAND_PARTS) -> (who repairs it, what is missing, with which repair a hand has done it: "lid" = the instrument's lid
# setting of rua/host2/lid_holds.py is on, "cover" = rua/host2/cover_repairs.py is on for it, "told" = HOST2_PARTS_TOLD (told.py) is on,
# "vent" = HOST2_PARR_VENT (parr_vent.py) is on, None = with nothing yet).  A row goes out, or gets its
# repair's word, when the hand's OK stands in a record of the project (open AND shut where both are asked).  HOST2_HAND_PARTS_ALL=1 in the process that
# expands the task (an owner's trial of a part; never a training): nothing waits.
HAND_PARTS_WAIT = {
    ("milestone_dma80", "dust_cover_joint"): ("hand trials", "open: its handle strip stands out 1 mm, nothing to take (shut is done by hand)", None),
    ("antonpaar_autosorb6100", "guard_joint"): ("hand trials", "as built the screen swings into the instrument's own dewar, neither way done; as repaired (cover_repairs.py) opened 3 of 3, shut 5 of 5 by hand", "cover"),
    ("rigaku_miniflex600_external_cooling", "door_joint"): ("hand trials", "as built 19 mm behind the door's bar, not opened in 3 tries; with 32 mm (HOST2_XRD_DOOR, rua/host2/xrd_door.py) opened 3 of 3, shut 3 of 3 by hand", "xrd"),
    ("antonpaar_litesizerdls", "sample_lid_joint"): ("hand trials", "shut by hand 1 of 2, but without HOST2_PARTS_TOLD the scene's own world is not told of a part a hand moved (executor._mirror_after "
                                                     "skips the call), so the instrument's opening after the measurement changes nothing there and the lid stays shut on the cuvette "
                                                     "(seen 12-23 05:05: lid.set 1.7 'changed {}', joint 0.0; told first, it opens to 1.7)", "told"),
    ("parr_4591", "vent_handle_joint"): ("hand trials", "the hand does not reach the lever as built (0 of 4); as in Parr 399M (HOST2_PARR_VENT, rua/host2/parr_vent.py) opened 3 of 3, shut 3 of 3 by hand", "vent"),
    ("hach_dr6000", "lid_hinge"): ("hand trials", "as built a flush lid with a 5 mm tab, 0 of 4", "lid"),
    ("jasco_ftir4700", "joint_sample_lid"): ("hand trials", "as built no hold", "lid"),
    ("microtrac_turbiscanlab", "lid_joint"): ("hand trials", "as built the lid has no body a finger meets, 0 of 3", "lid"),
}


PARR_VENT_WORD = "parr_4591:vent"


def waiting(iid, cap, lids=None, covers=None, told=None) -> str:
    """HAND_PARTS_WAIT: why this call's part stays the lab's for now; '' = it is the hand's.  lids, covers, told: the simulator's word (Expander.lids ...)."""
    a = HAND_PARTS.get((iid, cap)) or {}
    w = HAND_PARTS_WAIT.get((iid, a.get("joint")))
    if w is None or os.environ.get("HOST2_HAND_PARTS_ALL", "0") == "1":
        return ""
    owner, why, done_with = w
    if done_with == "lid":
        from rua.host2 import lid_holds as _LH

        if _LH.on(iid, lids):
            return ""
    elif done_with == "cover":
        from rua.host2 import cover_repairs as _CR

        if _CR.on(iid, covers):
            return ""
    elif done_with == "vent":                                 # the simulator says it among its covers (host.r_health): PARR_VENT_WORD
        from rua.host2 import parr_vent as _PV

        if (PARR_VENT_WORD in str(covers).split(",")) if covers is not None else _PV.on():
            return ""
    elif done_with == "xrd":                                  # said as the vent handle's
        from rua.host2 import xrd_door as _XD

        if (_XD.WORD in str(covers).split(",")) if covers is not None else _XD.hands():
            return ""
    elif done_with == "told":
        from . import told as _TD

        if _TD.on(told):
            return ""
    return f"stays the lab's until a hand has done it ({owner}: {why})"


def hand_parts_on(value=None) -> bool:
    """value: what the simulator of this run was started with (its /rua/health), None = this process's own setting."""
    return _setting(value) in ("1", "2")


def hand_moves_on(value=None) -> bool:
    """HAND_MOVES are verbs of the hand too (HOST2_HAND_PARTS=2)."""
    return _setting(value) == "2"


def _setting(value) -> str:
    return str(os.environ.get(HAND_PARTS_SETTING, "0") if value is None else value)


AGREE = {"swing": 0.06, "slide": 0.006}       # the door judge's widest tolerance (rad, m)


def _cover_on(iid, covers=None) -> bool:
    from rua.host2 import cover_repairs as _CR

    return _CR.on(iid, covers)


def recorded_joint(world, iid, joint, lids=None, covers=None):
    """HAND_PARTS: (where the lab's record - the instrument's runtime state - has the part of that joint now, in the joint's own unit,
    how near counts as there); None: not a hand part's joint, or no record.  For the end-of-task comparison (run.agreement): a part the
    instrument moves after the hand's last verb (the Litesizer's lid by its OPEN button) is where the record says, not where that verb left it."""
    from matterix_tasks.chemlab_embodied import gestures as G

    from rua.host2 import lid_holds as _LH

    lid_rows = _LH.hand_parts(HAND_PARTS, lids)             # a lid that slides now (lids: the simulator's word; None: this process's switches)
    for (i, _cap), a in HAND_PARTS.items():
        a = lid_rows.get((i, _cap), a)
        if a.get("repaired") and _cover_on(i, covers):
            a = {**a, **a["repaired"]}
        if i != iid or a.get("kind") == "press" or not a.get("state"):
            continue
        pat = "".join(f"(?P<{p[1:-1]}>[a-z0-9]+)" if p.startswith("{") else re.escape(p) for p in re.split(r"({\w+})", a["joint"]))
        m = re.fullmatch(pat, str(joint))
        if m is None:
            continue
        try:
            cur = G.runtime_state(world, iid).get(a["state"].format(**m.groupdict()))
        except KeyError:
            continue
        if cur is None:
            return None
        goal = a["goal"]
        to = float(goal.get("open", 1.0) if cur else goal.get("shut", 0.0)) if isinstance(cur, bool) else float(cur) * float(a.get("scale", 1.0))
        return to, AGREE.get(a["kind"], 0.06)
    return None


def measured_call(world, iid, joint, v, lids=None, covers=None):
    """HAND_PARTS (HOST2_PARTS_TOLD): the instrument's own command that records the part of that joint where it was read out (v, the joint's own unit), or None: not a
    hand part's joint, no record, or the record says so already.  A command that takes a number gets the measured one; one that knows only open / shut: open when it is not shut."""
    from matterix_tasks.chemlab_embodied import gestures as G

    from rua.host2 import lid_holds as _LH
    from rua.host2.labtask.told import SHUT_SHARE

    lid_rows, ends = _LH.hand_parts(HAND_PARTS, lids), []
    now = recorded_joint(world, iid, joint, lids, covers)
    if now is None:
        return None
    ji = G.joint_info(iid, joint) or {}
    for (i, cap), a in HAND_PARTS.items():
        a = lid_rows.get((i, cap), a)
        if a.get("repaired") and _cover_on(i, covers):
            a = {**a, **a["repaired"]}
        if i != iid or a.get("kind") == "press" or not a.get("state"):
            continue
        pat = "".join(f"(?P<{p[1:-1]}>[a-z0-9]+)" if p.startswith("{") else re.escape(p) for p in re.split(r"({\w+})", a["joint"]))
        m = re.fullmatch(pat, str(joint))
        if m is None:
            continue
        goal, args = a["goal"], dict(m.groupdict())
        if "arg" in goal and "open" not in goal:       # a number: the measured one, inside the joint's range
            if abs(now[0] - v) < SAME[a["kind"]]:
                return None
            x = max(float(v), float(ji["lower"])) if ji.get("lower") is not None else float(v)
            x = min(x, float(ji["upper"])) if ji.get("upper") is not None and float(ji["upper"]) > 0 else x
            return {"instrument": iid, "capability": cap, "arguments": {**args, goal["arg"]: round(x / float(a.get("scale", 1.0)), 5)}}
        if "arg" in goal:
            ends += [(float(goal["open"]), cap, {**args, goal["arg"]: True}), (float(goal["shut"]), cap, {**args, goal["arg"]: False})]
        else:
            ends.append((float(goal["value"]), cap, args))
    if len(ends) < 2:
        return None
    ends.sort(key=lambda x: abs(x[0]))
    way = abs(ends[-1][0] - ends[0][0])
    is_shut = lambda q: abs(q - ends[0][0]) <= SHUT_SHARE * way      # noqa: E731
    if is_shut(float(v)) == is_shut(now[0]):
        return None
    _q, cap, args = ends[0] if is_shut(float(v)) else ends[-1]
    return {"instrument": iid, "capability": cap, "arguments": args}


# the operations that stay text-side, and why (from the same asset; read-only).  Kept with the symbolic record of each occurrence.
TEXT_SIDE = {
    ("agilent_gc8890b", "sample.load"): (
        "the physical part is the robot's own place of the vial into agilent_gc8890b:vial just before (a place verb of the "
        "worklist); the contract's sample.load is a virtual load of that vial (class table: M / virtual), no further part moves"),
    ("agilent_gc8890b", "run.start"): (
        "8890B: Start is a button on the touchscreen's status tray (asset contract: no keyboard / start key on this model); the 3D "
        "panel's robot-pressable inputs are only power_switch and oven_door_button - the touchscreen has no touch zones in the model"),
    ("agilent_gc8890b", "method.configure"): (
        "set through the touchscreen GUI forms (panel_ui f_oven / f_inlet / f_detector ...); the 3D panel's robot-pressable inputs are "
        "only power_switch and oven_door_button - the touchscreen has no touch zones in the model (and a method is many entries)"),
    ("agilent_gc8890b", "thermal.set_temperature"): (
        "set through the touchscreen GUI (panel_ui f_oven); the 3D panel's robot-pressable inputs are only power_switch and "
        "oven_door_button - the touchscreen has no touch zones in the model"),
    ("radleys_mya4", "*"): (
        "Mya 4 settings are made on its Control Pad touchscreen (panel_ui display 'pad', touch_tft); the asset's only physical input "
        "is the station on/off switch, which has no joint or contact zone in the model (no press target), and the touchscreen has no "
        "touch zones; the URDF's only moving joints are the four stirrer rotors (driven, not hand parts)"),
}


def text_side_reason(iid, cap, hand_parts=False):
    return TEXT_SIDE.get((iid, cap)) or TEXT_SIDE.get((iid, "*")) or ((INSTRUMENT_SIDE.get((iid, cap)) or NOT_YET.get((iid, cap))) if hand_parts else None)


def _tables():
    from robot_harness.executors import rua as RX
    return RX


def _ls():
    from chemlab.world import lab_stations as LS
    return LS


def lab_planner():
    """The frozen lab's gesture planner.  Without the lab snapshot this stops: Python would take whatever matterix_tasks is installed, another lab, and nothing
    would say so (clean-copy test: a driver went on with the live Matterix)."""
    import sys
    from rua.isaac import index as IX
    if "matterix_tasks" not in sys.modules and not (IX.SNAP / "matterix_root/source/matterix_tasks/matterix_tasks").is_dir():      # 12-24: a folder that is there but no lab went on as well
        raise FileNotFoundError(f"the lab snapshot is not there: {IX.SNAP} (RUA_FROZEN_LAB, else rua/isaac/index.py SNAP); without it the verbs would be planned with another lab")
    return IX._ops()


class Expander:
    """Keeps where the body stands (a room station id) across calls; ``robot_verb`` / ``instrument_op`` -> [verb spec]."""

    def __init__(self, world=None, gesture_planner=None, start_station=None, hand_parts=None, collar=None, gc_sampler=None, lids=None, covers=None, told=None, leaves=(), ika_knobs=None, atr_sample=None):
        self.atr_sample = atr_sample                     # (HOST2_ATR_SAMPLE, rua/host2/room/atr_unit.py): the simulator's setting (None: this process's own)
        self.ika_knobs = ika_knobs                       # (HOST2_IKA_KNOBS, rua/host2/ika_knobs.py): the simulator's setting (None: this process's own)
        self.leaves = frozenset(leaves or ())            # (HOST2_RIGHT_LEAF, leaves.py): the storage units of this task that are opened leaf by leaf
        self.covers = covers                             # (rua/host2/cover_repairs.py): the repairs the simulator has on (None: this process's own setting)
        from .. import collar as _CL

        self.world = world
        self.lids = lids                                 # (rua/host2/lid_holds.py): the lids the simulator has on (None: this process's own settings)
        self.gc_sampler = gc_sampler                     # 12-22 gc_sampler (HOST2_GC_SAMPLER, rua/host2/gc_sampler.py): the simulator's setting (None: this process's own)
        self.collar = _CL.on(collar)                     # the gas sorption analyser's collars are verbs (None: this process's HOST2_AUTOSORB_COLLAR)
        self.hand_moves = hand_moves_on(hand_parts)      # 12-22: HAND_MOVES are verbs
        self.told = told                                 # HOST2_PARTS_TOLD of the simulator (None: this process's own)
        self.hand_parts = hand_parts_on(hand_parts)      # 12-22: HAND_PARTS are verbs (None: this process's HOST2_HAND_PARTS)
        self.k = 0
        self.station = start_station
        if self.station is None and world is not None:
            self.station = getattr(world.robot, "spot", None) or getattr(world.robot, "station", None)
        self.start_station = self.station
        self._planner = gesture_planner
        self.goto_pending = False
        self.unexpanded = []           # [{verb / capability, why}]
        self.symbolic = []             # instrument operations with no gesture (text-only)

    # ------------------------------------------------------------------ helpers
    def planner(self):
        if self._planner is None:
            self._planner = lab_planner()
        return self._planner

    def _table(self):
        return getattr(self.world, "lab_stations", None) if self.world is not None else None

    def _stations_of(self, verb, args, kwargs) -> list:
        """The room stations the verb works at, in the order its arguments name them (world/lab_stations.plan: the text world's own
        walk plan, computed for any position of the body)."""
        T = self._table()
        if T is None:
            return []
        LS = _ls()
        try:
            return list(LS.plan(self.world, self.world.robot, verb, list(args), dict(kwargs or {})))
        except Exception:  # noqa: BLE001 - a call the verb itself refuses
            return []

    def _instrument_station(self, iid):
        T = self._table()
        if T is None:
            return None
        LS = _ls()
        try:
            return LS.spot_of(self.world, {"instrument": iid})
        except Exception:  # noqa: BLE001
            return T.instruments.get(iid)

    def _spec(self, cls, verb, args, *, item=None, instrument=None, target=None, gesture=None, station=None, stations=None,
              held=None, plan=None, source="executor table", **extra) -> dict:
        self.k += 1
        row = {"verb_class": cls, "verb": verb, "args": [str(a) for a in args or []], "instrument": instrument, "gesture": gesture,
               "held": held, "plan": plan or {}}
        try:
            ins = _tables().instruction_for(row)
        except Exception as exc:  # noqa: BLE001
            ins = f"({cls}: no sentence: {type(exc).__name__})"
        out = {"k": self.k, "verb_class": cls, "verb": verb, "args": row["args"], "item": item, "instrument": instrument, "target": target,
               "gesture": gesture, "station": station, "stations": list(stations or ([station] if station else [])), "held": held,
               "plan": row["plan"], "instruction": ins, "source": source}
        out.update(extra)
        return out

    def _base_to(self, station, why) -> list:
        if not station or station == self.station:
            return []
        frm, self.station = self.station, station
        return [self._spec("base", "base", [station], target=station, station=station, plan={"from": frm, "to": station},
                           source="room walk", walk_for=why, from_station=frm)]

    def flush_goto(self) -> list:
        """After a `goto STATION` the body drives to where the text world now stands it (a base verb), else []."""
        if not getattr(self, "goto_pending", False):
            return []
        self.goto_pending = False
        spot = getattr(getattr(self.world, "robot", None), "spot", None)
        return self._base_to(spot, "goto")

    # ------------------------------------------------------------------ robot verbs
    def robot_verb(self, verb, args, kwargs=None, plan=None, holding=None) -> list:
        RX = _tables()
        to = (plan or {}).get("to")
        args, kwargs, plan = list(args or []), dict(kwargs or {}), {k: v for k, v in (plan or {}).items()
                                                                     if isinstance(v, (str, int, float, bool, type(None)))}
        if isinstance(to, dict) and all(isinstance(v, (str, int, float, bool, type(None))) for v in to.values()):
            plan["to"] = dict(to)          # round 2 (REQUESTS 7): the world location the text world resolved (place + position)
        if verb in TEXT_ONLY_VERBS:
            return []
        if verb == "goto":
            # with a room table the world calls the executor only for `goto STATION` and names just the zone; the station is where
            # the robot stands once the call returns: flush_goto() emits the base verb before the next robot call (order kept)
            self.goto_pending = True
            return []
        if self.hand_moves and len(args) > 1 and (verb, self.move_host(verb, args, plan)) in HAND_MOVES:
            return self.hand_move(verb, args, plan)
        cls = RX.VERB_CLASS_OF.get(verb)
        source = "executor table"
        if cls is None and verb in DOOR_VERBS:
            cls, source = DOOR_VERBS[verb], "labtask door map"
        if cls is None:
            self.unexpanded.append({"verb": verb, "args": args, "why": "no skill pack class for this chemlab verb in the executor's table"})
            return []
        stations = self._stations_of(verb, args, kwargs)
        out = self._base_to(stations[0] if stations else None, verb)
        held = plan.get("container") if cls in ("place", "pour") else (holding if cls == "place" else None)
        item, target, instrument, gesture = None, None, None, None
        if cls in ("pick", "uncap", "recap", "swirl"):
            item = args[0] if args else plan.get("container")
        elif cls == "place":
            # the exact place the text world put it (position included: 'analysis_pad:P2', not 'analysis_pad'), so the scene puts it
            # there too and the end read-out compares like with like
            item, target = held, (plan.get("to_text") or (args[-1] if args else None))
        elif cls in ("pipette", "pour", "scrape"):
            item = plan.get("source") or plan.get("container")
            target = plan.get("target") or kwargs.get("to")
        elif cls == "valve":
            item, target = (args[0] if args else plan.get("cylinder")), (args[1] if len(args) > 1 else None)
        elif cls == "door":
            unit = args[0] if args else None
            instrument, item = unit, plan.get("part") or (f"{unit}:door" if unit else None)
            to_deg = plan.get("to_deg")
            target = "open" if verb == "open-door" else "shut"
            gesture = {"kind": "swing", "part": "door", "joint": None, "key": None, "unit": unit,
                       "target": None if to_deg is None else round(math.radians(float(to_deg)), 4), "from_deg": plan.get("from_deg"),
                       "to_deg": to_deg}
        else:
            item = args[0] if args else None
            target = args[1] if len(args) > 1 else None
        multi = len(stations) > 1
        if cls == "door" and instrument in self.leaves:           # (leaves.py): two leaves, two verbs of the one command
            from . import leaves as _LV

            for g in _LV.split(gesture):                           # (the left one keeps the name under which hands have shown it)
                out.append(self._spec(cls, verb, args, item=item if g["part"] == _LV.LEAVES[0] else f"{instrument}:{g['part']}", instrument=instrument, target=target, gesture=g,
                                      station=self.station, stations=stations or [self.station], held=held, plan=plan, source=source))
            return out
        out.append(self._spec(cls, verb, args, item=item, instrument=instrument, target=target, gesture=gesture,
                              station=self.station, stations=stations or [self.station], held=held, plan=plan, source=source,
                              **({"spans_stations": True} if multi else {})))
        if cls == "pour":                  # after the sentence is made: it does not change
            out[-1]["plan"].update({k: v for k, v in self.fill_before(item).items() if k not in out[-1]["plan"]})
            from rua.skills.pour import overflow as _OV
            if _OV.on():                   # HOST2_OVERFLOW: what is in the receiver and what goes into it: the text world alone knows
                out[-1]["plan"].update(_OV.receiver(self.world, out[-1]["plan"].get("target") or target))
        if cls in ("pipette", "scrape"):   # the same for a pipette / a spatula: the tool's work points are planned from these (tool_rua.py)
            f = {c: x for c in (item, target) if isinstance(c, str) and (x := self.fill_now(c))}
            if f:
                out[-1]["plan"].setdefault("fills", f)
        if cls == "pick":                  # 12-22: where it stands by the lab's record (doable.py: out of reach from there); not in the plan
            out[-1]["from_place"] = self.place_of(item)
        if cls in ("pick", "place"):       # 12-22 (reward): what it holds and whether it is closed (rua/skills/_spill.py)
            out[-1]["plan"].update(self.holds(item))
        if cls == "uncap" and os.environ.get("HOST2_UNCAP_SPILL", "0") == "1":      # .. of the container it opens too (a switch of the lists: in the plan as well)
            out[-1]["plan"].update(self.holds(item))
        if cls == "recap" and os.environ.get("HOST2_RECAP_SPILL", "0") == "1":      # .. and of the one it closes (a switch of the lists too)
            out[-1]["plan"].update(self.holds(item))
        if multi:                          # the verb ends at its last station (the text world's walk order)
            self.station = stations[-1]
        elif (sp := getattr(self._table(), "spots", None)) and self.station in sp.values() and (verb == "scrape" or verb == "place" and target in sp):
            self.station = None            # (inventory field text_world_spots only): with the vessel in the hood the lab walked to the pump before this scrape and back to it after; both walks stay steps of their own, so no step changes its number
        if self.collar and cls in ("pick", "place"):       # a tube at an analysis port: its collar unscrewed before, screwed tight after (host2/collar.py)
            from .. import collar as _CL

            out = _CL.with_collar(self, out)
        return out

    def move_host(self, verb, args, plan=None):
        """HAND_MOVES: the instrument a person's step loads or unloads: the one its place names (load), else the one the vessel stood in."""
        return str(args[1] if verb == "person-load" else self._stood(args[0], plan)).split(":", 1)[0]

    def _stood(self, cid, plan) -> str:
        """Where a person's step took the vessel from: such a verb's text effect runs before the executor is asked (world/executor.py _run_plugin), its
        record says where the vessel stood."""
        return str((plan or {}).get("from") or self.place_of(cid) or "")

    def hand_move(self, verb, args, plan=None) -> list:
        """HAND_MOVES: a person's step of a vessel by the robot's hands: a pick where it stood and a place where the command says, with the plan
        fields of the text world's own `pick` / `place`, so both go through the packs as every other vessel does."""
        cid, to = str(args[0]), str(args[1])
        frm, c = self._stood(cid, plan), self.world.containers[cid]
        a, b = self.world.parse_location(frm), self.world.parse_location(to)
        about = {"container": cid, "type_id": getattr(c, "type_id", None), "family": getattr(c, "family", None), "command": verb}

        def station(loc):
            try:
                return _ls().spot_of(self.world, loc) if self._table() is not None else None
            except Exception:  # noqa: BLE001 - a place the room table does not know: the body stays where it is
                return None
        out = self._base_to(station(a), verb)
        out.append(self._spec("pick", "pick", [cid], item=cid, station=self.station, plan=dict(about, from_text=frm, on=None, unscrew=False, verb="pick"),
                              source="hand move", from_place=frm))
        out[-1]["plan"].update(self.holds(cid))
        out += self._base_to(station(b), verb)
        out.append(self._spec("place", "place", [to], item=cid, target=to, station=self.station, held=cid,
                              plan=dict(about, to_text=to, verb="place", to=dict(b)), source="hand move"))
        out[-1]["plan"].update(self.holds(cid))
        return out

    def place_of(self, cid):
        from . import milestones as MS
        try:
            return MS.container_fact(self.world, cid).get("place")
        except Exception:  # noqa: BLE001 - no text world / not a container of it
            return None

    def fill_now(self, cid) -> dict:
        """12-22: what a vessel holds now by the lab's record, in the form of the build's tools.fill_of_world (m3, kg; the solid as a
        packed bed).  The scene's own world is never told what earlier verbs moved: 8 of the 19 pipettings of the lab-1 GC task drew
        from a vessel it still held empty (NO_TOOL_PLAN whatever the hand did)."""
        try:
            from chemlab.world import substances as SUB
            from chemlab.world import workup as WU
            c = self.world.containers[cid]
            liquid, solid = c.phases()[:2]
            return {"liquid_m3": float(c.liquid_volume_phase_m3()), "liquid_kg": sum(liquid.values()), "solid_kg": sum(solid.values()),
                    "solid_m3": sum(m / (SUB.density(s) or 1000.0) for s, m in solid.items()) / (1.0 - WU.CAKE_POROSITY)}
        except Exception:  # noqa: BLE001 - no text world / not a container of it
            return {}

    def fill_before(self, cid) -> dict:
        """12-22: what the source of a pour holds when the verb starts, from the text world, the only place that follows what was pipetted
        in and out: the pour judge's liquid model starts from it (pour_check.fill_ml reads the plan first).  Before, the scene's own world
        was read, which is never told of a transfer: 0 mL in all 7 pours of the lab-1 GC task, so none of them could flow."""
        try:
            c = self.world.containers[cid]
            _liquid, solid, _gas = c.phases()
            return {"src_liquid_ml_before": round(float(c.liquid_volume_m3()) * 1e6, 4), "src_liquid_basis": "the lab's record",
                    **({"src_solid_g_before": round(1e3 * sum(solid.values()), 8), **self._slurry(c, solid), **self._once(c, solid)} if solid else {})}
        except Exception:  # noqa: BLE001 - no text world / not a container of it: the scene's own reading stays
            return {}

    def _once(self, c, solid) -> dict:
        """12-23: the two values above with the solids counted once: liquid_volume_m3 holds their particles already and _slurry adds them again (0.52 g of dry CaO: "0.155 mL of
        liquid", filled to 0.311 mL; there is none, and it stands at 0.298).  The scene takes these with HOST2_PICK_SPILL=1 (rua/skills/_spill.fill_once)."""
        try:
            v, sv = float(c.liquid_volume_phase_m3()), self._solids(c, solid)
        except Exception:  # noqa: BLE001 - the values before stay
            return {}
        return {} if sv is None else {"src_liquid_ml_once": round(1e6 * v, 4), "src_fill_ml_once": round(1e6 * max(v + sv[0], sv[1]), 7)}

    def holds(self, cid) -> dict:
        """12-22: {"holds": {ml, solid_g, solid, capped}}: what a vessel holds when the verb starts and whether it is closed, from the text world: the judges of
        pick and place fail an open vessel tilted so far that its content runs out (rua/skills/_spill.py).  ml: the liquid phase with the solids in it, by the build's rule
        (_solids); None: a solid without a packing record.  "solid": it would leave as a powder, no liquid beyond what the solid soaks up (the lab's own rule for
        a pour).  "capped" None: the lab knows no closure of it.  {} = nothing known."""
        from . import milestones as MS
        try:
            c = self.world.containers[cid]
            _liquid, solid, _gas = c.phases()
            v, g = float(c.liquid_volume_phase_m3()), sum(solid.values())
            sv = self._solids(c, solid) if g > 0.0 else (0.0, 0.0)
            return {"holds": {"ml": None if sv is None else round(1e6 * max(v + sv[0], sv[1]), 7), "solid_g": round(1e3 * g, 8),
                              "solid": g > 0.0 and (v <= 0.0 or bool(self.world.robot._soaked(c))), "capped": MS.container_fact(self.world, cid)["capped"]}}
        except Exception:  # noqa: BLE001 - no text world / not a container of it
            return {}

    @staticmethod
    def _solids(c, solid):
        """(particles' own volume, bulk volume) m3 of the solids in it, by the lab's own densities and packing; None: this chemlab has no packing record."""
        try:
            from chemlab.world import powder as PW
            from chemlab.world import substances as SUB
            vp = vb = 0.0
            for s, m in solid.items():
                rho = SUB.density(s) or 1500.0
                vp, vb = vp + m / rho, vb + m / float(PW.packing(PW._peek(c, s), s, rho)["bulk_density_kg_m3"])
            return vp, vb
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _slurry(c, solid) -> dict:
        """12-22: the volume the vessel is filled to with its solids in it, by the lab's own densities and packing (the build's rule,
        pour_check._contents / _fill_from: a slurry's liquid fills the voids, a powder stands at its bulk volume).  The scene's world never
        holds these solids, so pour_check.fill_ml had no density for them: every pour of a suspension ended NO_LIQUID_MODEL."""
        try:
            from chemlab.world import powder as PW
            from chemlab.world import substances as SUB
            vp = vb = 0.0
            for s, m in solid.items():
                rho = SUB.density(s) or 1500.0
                vp, vb = vp + m / rho, vb + m / float(PW.packing(PW._peek(c, s), s, rho)["bulk_density_kg_m3"])
            return {"src_fill_ml_before": round(1e6 * max(float(c.liquid_volume_m3()) + vp, vb), 7)}      # 12-22: 7 places: 0.05 mg of dust left in a crucible is 0.00004 mL, not 0.0 (a pour of nothing can never be judged OK)
        except Exception:  # noqa: BLE001 - this chemlab has no packing record: the judge's own reading stays
            return {}

    # ------------------------------------------------------------------ instrument operations (the 'before' hook)
    def instrument_op(self, iid, request) -> list:
        """The robot verbs of an agent operation on an instrument: one verb per gesture of the offline gesture planner (the executor's
        own loop); [] = a read or an operation with no gesture (stays text-only; recorded in self.symbolic)."""
        RX = _tables()
        if request.get("query"):
            return []
        calls = list(request.get("calls") or ([{"capability": request["capability"], "arguments": request.get("arguments") or {}}]
                                              if request.get("capability") else []))
        if not calls:
            return []
        for call in calls:                 # HOST2_ATR_SAMPLE: "load the sample" of the infrared spectrometer is a hand's step: a little of the solid onto the crystal
            if p := _ATR.step_after(self.world, iid, call, getattr(self, "atr_sample", None)):
                out = self._base_to(self._instrument_station(iid), f"instrument {iid}")
                f = self.fill_now(p["source"])
                return out + [self._spec("scrape", "scrape", [], item=p["source"], target=p["target"], station=self.station, plan=dict(p, **({"fills": {p["source"]: f}} if f else {})),
                                         source="hand move")]
        gs = []
        for call in calls:                 # per call, in order: a call the planner has no gesture for may have one from the asset
            try:
                g1, n1 = self.planner().gestures_for(self.world, iid, [call])
            except Exception as exc:  # noqa: BLE001
                g1, n1 = [], [f"gesture planner failed: {type(exc).__name__}: {exc}"[:300]]
            g1 = _IK.gestures(iid, call, g1, getattr(self, "ika_knobs", None))       # (HOST2_IKA_KNOBS, rua/host2/ika_knobs.py; off: g1 as it came): the hot plate's stirring / heating press on the key under its own knob, not on the Menu key
            cap = call.get("capability")
            lid_text = _GS.text_only(iid, cap, self.gc_sampler)        # 12-22 gc_sampler: with the sampler on the GC its lid call moves no part of the room
            if not g1 and (iid, cap) in ASSET_GESTURES and not lid_text and any("no gesture model yet" in str(n) for n in n1 or []):
                g1 = self.asset_gestures(iid, call)        # [] = the part already stands there: nothing to do, nothing text-only
                for g in g1:
                    g["asset_gesture"] = True
            elif not g1 and self.hand_parts and (iid, cap) in HAND_PARTS and not waiting(iid, cap, getattr(self, "lids", None), getattr(self, "covers", None), getattr(self, "told", None)):
                g1 = self.hand_part(iid, call)             # [] = the part already stands there
            elif not g1 and n1:            # a P / M call with no gesture: text-only, recorded per call (R reads give no note)
                why = _GS.TEXT_SIDE if lid_text else text_side_reason(iid, cap, self.hand_parts) or ((self.hand_parts and waiting(iid, cap, getattr(self, "lids", None), getattr(self, "covers", None), getattr(self, "told", None))) or None)
                self.symbolic.append({"instrument": iid, "capabilities": [cap], "verb": request.get("verb"),
                                      "notes": list(n1) + ([f"{cap}: text-side: {why}"] if why else [])})
            gs += list(g1 or [])
        if not gs:
            return []
        st = self._instrument_station(iid)
        out = self._base_to(st, f"instrument {iid}")
        for spec in gs:
            cls, g = RX.index_gesture(spec)
            if cls is None:
                self.unexpanded.append({"instrument": iid, "capability": spec.get("capability"), "why": f"gesture kind {spec.get('kind')!r}"})
                continue
            g = {k: v for k, v in (g or {}).items() if isinstance(v, (str, int, float, bool, list, dict, type(None)))}
            out.append(self._spec(cls, "instrument", [iid, "before"], item=g.get("part") or g.get("key"), instrument=iid,
                                  target=g.get("target") if cls != "press" else g.get("key"), gesture=g, station=self.station,
                                  plan={"capability": spec.get("capability"), "verb": request.get("verb")},
                                  source="asset gesture" if spec.get("asset_gesture") else "gesture planner",
                                  capability=spec.get("capability")))
        return out

    def hand_part(self, iid, call) -> list:
        """HAND_PARTS: the part by hand from where the runtime has it to where the request leaves it -> gestures already in the step
        index's form (joint = joint name, target = goal value: executors/rua.index_gesture takes them as they are, class door / press)."""
        cap, args = call.get("capability"), call.get("arguments") or {}
        a = HAND_PARTS[(iid, cap)]
        from rua.host2 import lid_holds as _LH          # a lid whose repair changes how it moves (off: the row as it is)
        a = _LH.hand_parts(HAND_PARTS, getattr(self, "lids", None)).get((iid, cap), a)
        if a.get("repaired"):
            a = {**a, **a["repaired"]} if _cover_on(iid, getattr(self, "covers", None)) else a
        k = self.planner().classify(iid, cap)              # first: the planner sets the build's modules up
        if a["kind"] == "press":
            return [{"kind": "press", "target": a["key"], "label": a["key"].replace("_", " "), "capability": cap, "arguments": args, "cls": k,
                     "asset_gesture": True}]
        from matterix_tasks.chemlab_embodied import gestures as G
        names = {x: str(args.get(x) or "left") for x in re.findall(r"{(\w+)}", a["joint"] + a["state"])}
        joint, state, goal, scale = a["joint"].format(**names), a["state"].format(**names), a["goal"], float(a.get("scale", 1.0))
        cur = G.runtime_state(self.world, iid).get(state)
        if isinstance(cur, bool):
            cur = goal.get("open", 1.0) if cur else goal.get("shut", 0.0)
        else:
            cur = float(cur or 0.0) * scale
        if "value" in goal:
            to = float(goal["value"])
        elif "open" in goal:
            to = float(goal["open"] if args.get(goal["arg"]) else goal["shut"])
        else:
            to = float(args.get(goal["arg"], 0.0) or 0.0) * scale
        if abs(to - cur) < SAME[a["kind"]] or (a.get("way") == "shut" and abs(to) > abs(cur)):
            return []
        part = re.sub(r"_joint$", "", joint)
        return [{"kind": a["kind"], "part": part, "key": None, "target": round(to, 5), "joint": joint, "tol": None, "label": part.replace("_", " ") + " by hand",
                 "capability": cap, "arguments": args, "start": round(cur, 5), "cls": k, "asset_gesture": True}]

    def asset_gestures(self, iid, call) -> list:
        """ASSET_GESTURES: the build's own gesture function for that kind of part (instrument_ops._door_to), on the runtime's state
        now (gestures.runtime_state, as gestures_for reads it) -> gesture specs in gestures_for's shape."""
        a = ASSET_GESTURES[(iid, call.get("capability"))]
        from matterix_tasks.chemlab_embodied import gestures as G
        from matterix_tasks.chemlab_embodied import instrument_ops as IO
        args = call.get("arguments") or {}
        fn = getattr(IO, a["fn"])(a["joint"], a["state"], lambda x: x.get(a["arg"], 0.0))
        out = []
        for g in fn(args, G.runtime_state(self.world, iid)):
            g.update(capability=call.get("capability"), arguments=args, cls=self.planner().classify(iid, call.get("capability")))
            out.append(g)
        return out
