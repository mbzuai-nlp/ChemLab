"""12-22: the verb list of a lab task as its room plays it: rua.host2.labtask.compile (same recorder, same totals) with the inventory's text_world_start and gold_changes, and
in plain words why a robot command has no robot verb and why an instrument operation stays text-side.
    PYTHONPATH=<repo> python compile_campaign.py --task T --out FILE.json --work DIR"""
import argparse
import json
from pathlib import Path

from rua.host2.labtask import compile as CP
from rua.host2.labtask import run as RUN
from rua.host2.room.gold import room_gold

NO_VERB = {
    "person-unload": "done by the lab's person, not the robot (the text world says so): the Mya 4's reflux head (RR40402, 8.8 kg) is bolted over the zones and a flask with its tube is angled in and out "
                     "by hand (Mya 4 manual issue 16, p. 69).  The scene follows: the room port moves flask and tube (POST /rua/labtask/mirror, robot_verb person-unload)",
    "person-load": "as person-unload, the way in (robot_verb person-load)",
    "fit-paper": "a filter paper laid into the funnel and wetted: the paper is no body of the scene and no verb class covers it; the text world records it"}
# why an instrument operation has no hand gesture today.  Joints = the hand parts of the build's own asset (UsdPhysics joints read 2026-12-22, checks/room/room1_1222)
NONE = "the build's gesture table has no entry for it ('no gesture model yet')"
COULD = NONE + "; the model HAS the hand part, so one table entry (labtask/expand.py ASSET_GESTURES, as for the GC's oven door) could make it a robot verb: "
TEXT_SIDE = {
    ("jasco_ftir4700", "lid.set_angle"): COULD + "joint_sample_lid, hinge 0-90 deg",
    ("jasco_ftir4700", "sample.load"): NONE + "; the watch glass is set there by the robot's own place verb just before, and the model's only joint is the lid",
    ("jasco_ftir4700", "power.set"): "the power switch has no geometry in the model",
    ("binder_vd56", "vent.set_valve"): COULD + "vent_valve_joint, 0-90 deg",
    ("binder_vd56", "pressure.set_control"): NONE + "; the model has a hand valve vacuum_valve_joint (0-90 deg) and four controller keys, which of them this operation is was not looked up",
    ("binder_vd56", "thermal.set_temperature"): NONE + "; the model has four controller keys (left, right, OK, I/O)",
    ("binder_vd56", "pressure.set_setpoint"): NONE + "; the model has four controller keys (left, right, OK, I/O)",
    ("binder_vd56", "power.set"): "the power switch has no geometry in the model",
    ("ika_plate_rctdigital", "stirring.set_speed"): COULD + "knob_speed_joint",
    ("ika_plate_rctdigital", "heating.set_temperature"): COULD + "knob_temperature_joint",
    ("mt_mp70", "acquisition.start"): COULD + "btn_button_start (press)",
    ("mt_mp70", "*"): NONE + "; the model's keys are start, stop, cool, power: none for this setting",
    ("vacuubrand_pc3001_vario_select", "*"): NONE + "; the model's hand parts are the gas ballast and the power switch: none for this operation"}


def person_steps(commands, calls) -> list:
    """Where the person's steps stand between the robot verbs: [[k of the last robot verb before it, verb, args], ...]."""
    out, last, calls = [], 0, list(calls)
    for c in commands:
        if "robot person-" in c["command"] and calls:
            u = calls.pop(0)
            out.append([last, u["verb"], u["args"]])
        last = max([v["k"] for v in c["verbs"]] + [last])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--start-seed", type=int, help="the glassware at other places of its groups (room/starts.py)")
    a = ap.parse_args()
    from robot_harness.core.paths import setup_chemlab

    from rua.host2.room.starts import set_start_seed

    set_start_seed(a.task, a.start_seed)

    setup_chemlab()
    from chemlab.rl import l6_eval as L6
    from robot_harness.core import session as SES

    init, start, moved = L6.GoldAgent.__init__, SES.Session.start, {}
    L6.GoldAgent.__init__ = lambda self, task, ep: init(self, room_gold(task, a.task), ep)

    def start2(self):
        intro = start(self)
        moved.update(RUN.text_world_start(a.task, self.world))
        return intro
    SES.Session.start = start2
    ep, ex, steps = CP.run_gold(a.task, a.work)
    out = CP.worklist(a.task, ep, ex, steps)
    from rua.host2.room.port import inventory

    inv = inventory(a.task) or {}
    out["text_world_start"] = {c: v for c, v in moved.items()}
    out["gold_changes"] = inv.get("gold_changes") or []
    ne = out["not_expanded_by_the_executor_tables"]
    n = {}
    for u in ex.ex.unexpanded:
        n[u.get("verb")] = n.get(u.get("verb"), 0) + 1
    ne["why"] = {v: {"calls": n.get(v), "because": NO_VERB.get(v, "")} for v in ne["robot_verbs"]}
    out["person_steps"] = person_steps(out["commands"], [u for u in ex.ex.unexpanded if str(u.get("verb")).startswith("person-")])
    for r in out["symbolic_instrument_ops"]:
        r.setdefault("text_side_because", TEXT_SIDE.get((r["instrument"], r["capability"])) or TEXT_SIDE.get((r["instrument"], "*")) or NONE)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str, ensure_ascii=False))
    t = out["totals"]
    print(json.dumps({"gold_run": out["gold_run"], **{k: t[k] for k in ("commands", "commands_needing_robot", "robot_verbs", "verbs_by_class", "stations_visited", "verbs_spanning_two_stations", "places_put_down_at")},
                      "not_expanded": {k: v["calls"] for k, v in ne["why"].items()}, "moved": len(moved)}, default=str))


if __name__ == "__main__":
    main()
