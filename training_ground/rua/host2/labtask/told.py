"""HOST2_PARTS_TOLD=1 (default 0 = as before): the scene's own world is told of every part a hand (or the helper) moved, and the part stays where it was left.

The lab's record (the driver's text world) runs the command after the hand's verb; the scene's own world was not told ("door verb: the robot moved the part").  It kept
the old value, so a later command of the instrument itself to that old value changed nothing there (12-23 05:05, Litesizer 500: lid shut by hand, lid.set 1.7 by the instrument:
the record 1.7, the scene's lid 0.0; the cuvette came out through the lid).  With 1:
  driver (executor.py)  that call is sent to the scene too, marked by_hand {joint: where the call leaves it}.  A door verb that failed and left its part somewhere: the value read out,
                        by the instrument's own command, to the record and to the scene's world (a runtime that knows only open / shut: open when the part is not shut)
  simulator (here)      the scene's runtime takes the call as anybody's; the joint mirror's rows (joint_coupling.BridgedJointSync) of every state it changes take the new value as
                        seen.  The mirror moves a joint only when its runtime value is a NEW one, so telling moves nothing.  A runtime that takes its own time for the change
                        stays 'by hand' until it has arrived.  A later command of the instrument itself moves the part as ever.
The driver follows the simulator's word (/rua/health parts_told).  Storage doors (fridge, cabinets) have no row in the mirror and no instrument that moves them: not told, as before."""
from __future__ import annotations

import math
import os

ENV = "HOST2_PARTS_TOLD"
OK = ("succeeded", "accepted", "running")
SHUT_SHARE = 0.05          # within this part of its way from its shut end a part is shut (the mirror's own share: joint_coupling, tolerance)


def on(value=None) -> bool:
    """value: what the simulator of this run was started with (its /rua/health), None = this process's own setting."""
    return str(os.environ.get(ENV, "0") if value is None else value) == "1"


def of_specs(specs, iid) -> dict:
    """{joint: where the verb leaves it} of the instrument's parts these verbs give to a hand."""
    out = {}
    for s in specs:
        g = s.get("gesture") or {}
        if s.get("verb_class") == "door" and s.get("instrument") == iid and g.get("joint") and isinstance(g.get("target"), (int, float)):
            out[str(g["joint"])] = float(g["target"])
    return out


# ------------------------------------------------------------------------------------------------ the scene's side (main thread)
def _t(v):
    return v.torch if hasattr(v, "torch") else v


class _Rows:
    """The mirror's rows of the scene's instruments."""

    def __init__(self, port):
        self.port, self.e, self.arts = port, int(getattr(port._inner(), "env_index", 0)), {}

    def of(self, iid):
        if iid not in self.arts:
            a = (self.port._articulation(iid) or (None,))[0] if iid else None
            self.arts[iid] = [(a, sem, r) for sem in (getattr(a, "semantic_list", None) or []) if type(sem).__name__ == "BridgedJointSync"
                              for r in getattr(sem, "_resolved", None) or [] if r.get("kind") != "velocity" and r.get("state")] if a is not None else []
        return self.arts[iid]

    def limits(self, a, r):
        lo, hi = (float(v) for v in _t(a.data.joint_pos_limits)[self.e, r["idx"]])
        return (lo, hi) if math.isfinite(lo) and math.isfinite(hi) and hi - lo <= 1e6 else (-math.pi, math.pi)

    def fresh(self, iid):
        """The runtime's values are kept for one env step (runtime_bridge.observations): read them anew."""
        for _a, sem, _r in self.of(iid):
            c = getattr(getattr(sem, "bridge", None), "_read_cache", None)
            if isinstance(c, dict):
                c.clear()

    def asked(self, a, sem, r):
        """Where the runtime has the joint now, in the joint's own unit."""
        v = sem._to_joint(r, sem._runtime_value(self.e, r["state"]), *self.limits(a, r))
        return None if v is None else float(v)

    def stay(self, a, sem, r) -> dict:
        """The runtime's value of this joint is taken as seen, the joint stays: no ramp under way, a hold is where the part stands."""
        e, q, rt = self.e, float(_t(a.data.joint_pos)[self.e, r["idx"]]), self.asked(a, sem, r)
        if rt is not None:
            r["last_rt"][e] = rt
        r["last_sent"][e], r["q_prev"] = q, None
        for k in ("ramp_to", "ramp_at"):
            if k in r:
                r[k][e] = None
        if "ramp_hold" in r:
            r["ramp_hold"][e] = q if (r.get("ramp_speed") or 0.0) > 0.0 else None
        if "rs_cmd" in r:
            r["rs_cmd"][e], r["rs_t"][e] = None, 0.0
        if isinstance(r.get("phys1214_motor"), dict) and rt is not None:      # the build's motor hold: [hold, the runtime's value, arrived]
            r["phys1214_motor"][e] = [q, rt, True]
        out = {"joint": round(q, 4), "world": None if rt is None else round(rt, 4)}
        lo, hi = self.limits(a, r)
        try:                                               # a drive of its own that still pulls to an old place (port.retarget) lets the part stand
            if float(_t(a.data.joint_stiffness)[e, r["idx"]]) > 0.0:
                was = float(_t(a.data.joint_pos_target)[e, r["idx"]])
                if abs(was - q) > SHUT_SHARE * (hi - lo):
                    import torch

                    pos = _t(a.data.joint_pos)
                    a.set_joint_position_target_index(target=torch.full((1, 1), min(max(q, lo), hi), device=pos.device, dtype=pos.dtype), joint_ids=[int(r["idx"])],
                                                      env_ids=torch.tensor([e], device=pos.device))
                    out["drive_from"] = round(was, 4)
        except Exception as exc:  # noqa: BLE001 - no drive to read: the joint stands as the hand left it
            out["drive"] = f"{type(exc).__name__}: {exc}"[:120]
        return out


def mirror_into(port, world, calls, advance_s=0.0, tag="mirror", own=None) -> dict:
    """scene_port.mirror_into for a scene with joints: the calls marked by_hand move nothing.  own: a set, (instrument, joint) that the instrument itself has moved since
    a hand did is put in, one a hand moved is taken out.  -> as scene_port.mirror_into (changed_any: of what may move a joint), + own: the part of it port.retarget may
    act on, by_hand: one entry per such call {instrument, capability, status, parts: {joint: {joint, world, goal}}}."""
    from .scene_port import advance_world, apply_world_calls, moves

    own = set() if own is None else own
    S = port.__dict__.setdefault("_told", {"world": None, "way": {}})
    if S["world"] is not world:                        # another episode: nothing is on its way
        S.update(world=world, way={})
    way, R = S["way"], _Rows(port)                     # way: (instrument, state) -> {joint: goal}: told by hand, the runtime has not arrived there yet

    def seen(iid, states, hand=None):
        """The rows of these states stay (hand: {joint: goal} of this call)."""
        R.fresh(iid)
        out = {}
        for a, sem, r in R.of(iid):
            j, k = r["joint"], (iid, r["state"])
            if r["state"] not in states:
                continue
            own.discard((iid, j))
            out[j] = R.stay(a, sem, r)
            goal = (hand or way.get(k) or {}).get(j)
            if goal is None:
                continue
            out[j]["goal"] = round(goal, 4)
            rt, (lo, hi) = out[j]["world"], R.limits(a, r)
            if rt is not None and abs(rt - goal) > max(2e-3, 0.02 * (hi - lo)):
                way.setdefault(k, {})[j] = goal
            else:
                way.pop(k, None)
        R.fresh(iid)
        return out

    def moved(iid, states):
        for _a, _sem, r in R.of(iid):
            if r["state"] in states:
                own.add((iid, r["joint"]))

    adv = advance_world(world, advance_s)
    ch = {}
    for iid, d in adv["changed"].items():              # the lab time: what a hand's call still had on its way is the hand's, the rest the instrument's
        hand = {k for i, k in way if i == iid}
        if hand & set(d):
            seen(iid, hand & set(d))
        d = {k: v for k, v in d.items() if k not in hand}
        moved(iid, set(d))
        if d:
            ch[iid] = d
    res, mine, told = [], [], []
    for c in calls or []:
        iid, hand = c.get("instrument"), c.get("by_hand")
        if not hand:
            for k in [k for k in way if k[0] == iid]:
                way.pop(k)
        e = apply_world_calls(world, [c], tag)[0]
        res.append(e)
        if not hand:
            moved(iid, set(e.get("changed") or {}))
            mine.append(e)
            continue
        t = {"instrument": iid, "capability": c.get("capability"), "status": e.get("status") or e.get("skipped")}
        if e.get("status") in OK:
            t["parts"] = seen(iid, set(e.get("changed") or {}) | {r["state"] for _a, _s, r in R.of(iid) if r["joint"] in hand}, {j: float(v) for j, v in hand.items()})
        e["by_hand"] = dict(hand)
        told.append(t)
    return {"advance": adv, "applied": res, "own": {"applied": mine, "advance": dict(adv, changed=ch)}, "by_hand": told,
            "changed_any": any(moves(d) for d in ch.values()) or any(moves(r.get("changed") or {}) for r in mine)}


class Own(set):
    """HOST2_START_DOORS=1: `own` of a whole stretch, and for each part after how many of the stretch's verbs the instrument last moved it (at)."""

    def __init__(self):
        super().__init__()
        self.after, self.at = None, {}

    def add(self, part):
        super().add(part)
        if self.after is not None:
            self.at[part] = self.after


def start_doors() -> bool:
    return os.environ.get("HOST2_START_DOORS", "0") == "1"


def left_to_the_hand(specs, own) -> list:
    """A stretch of the task put into the scene in one go (assist): the door verbs whose part the instrument itself has moved after the hand move nothing (their
    station and place in the stretch stay).
    HOST2_START_DOORS=1: the same for a key that drives a part (the balance's doors): the presses whose call of the instrument is already in the scene's
    world are done; counted once more by assist.net they turned the doors round at every start in the middle that had an odd number of them behind it (acetanilide: the
    balance shut at the first placing on its pan).  The presses after that call count as before."""
    from .assist import PRESS_PART

    mine = lambda s: s.get("verb_class") == "door" and (s.get("instrument"), str((s.get("gesture") or {}).get("joint"))) in own      # noqa: E731
    at = getattr(own, "at", {}) if start_doors() else {}

    def done(i, s):
        j = PRESS_PART.get((s.get("instrument"), (s.get("gesture") or {}).get("key"))) if s.get("verb_class") == "press" else None
        return j is not None and i < at.get((s.get("instrument"), j), 0)

    return [dict(s, verb_class="press", gesture={}) if mine(s) or done(i, s) else s for i, s in enumerate(specs)]
