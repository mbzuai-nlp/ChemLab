"""HOST2_RIGHT_LEAF=1 (default 0 = as before): a cupboard with two leaves is opened and shut leaf by leaf where the task's things stand behind both.

The text world has one command for "the door" of a storage unit (open-door / close-door).  The lab's larger cupboards have two leaves, each with its own handle, and their own data
(storage_index.json, slots[].access) name both as the way to every seat.  The helper moves both; the hand's verb and its judge took the first joint, the left leaf: after a hand's
own opening a thing behind the right leaf was shut in.  With 1 the one command is two verbs here, "door_left" and "door_right", each judged at its own joint by the same rule; the
record says shut only when both are (executor.part_effect reads the leaf that stands furthest open).  Which: the units below, where a thing the task takes or puts back has its
seat behind the right leaf (its middle, or its half, right of the unit's middle, the inventories' own moves included).
The gas cabinets: the cylinder's valve is reached only with both open.

HOST2_OTHER_LEAF=1 (default 0 = as before): the smaller form, no verb and no list changes.  After the one verb of a two-leaf cupboard has been judged done (or was
not asked, because its leaf stood there already) the helper brings the other leaf to the same state, open or shut, as its own set_door does when it does the verb itself; the judge has spoken by
then, the verdict and the reward stay the hand's.  Seen in the exam: sensitiser k 84 judged done with the left leaf, k 85's bottle (waste_org_1) stood behind the right one, shut.  Only the
storage verbs open-door / close-door: an instrument's own doors name their joint."""
from __future__ import annotations

import os

ENV = "HOST2_RIGHT_LEAF"
UNITS = {
    ("l6_lab4_sensitiser_qc_photoox", "flammables_cabinet"): "waste_org_1 0.26 m right of the middle",
    ("l6_lab4_plga_np_size", "flammables_cabinet"): "waste_org_1 0.26 m, acetonitrile_1l 0.18 m right of the middle",
    ("l6_lab2_water_panel", "standards_cabinet"): "toc_std_1000 0.02 m right, std_sulfate_1000 0.06 m left of the middle",
    ("l6_lab5_parr_hydrogenation", "gas_cabinet_flammable"): "cyl_h2_1 0.15 m left, its valve's hand stands in the right leaf's way: shut 0 of 2 with that leaf shut, 2 of 2 with it open",
    ("l6_lab1_gc_monitored_ester", "gas_cabinet_flammable"): "the same seat of cyl_h2_1",
}
LEAVES = ("door_left", "door_right")


def on(value=None) -> bool:
    """value: what the simulator of this run was started with (its /rua/health right_leaf), None = this process's own setting."""
    return str(os.environ.get(ENV, "0") if value is None else value) == "1"


def units(task, value=None) -> frozenset:
    """The units of this task that are opened leaf by leaf (none with the setting off)."""
    return frozenset(u for t, u in UNITS if t == task) if on(value) else frozenset()


def split(gesture) -> list:
    """The one gesture of "the door" -> one per leaf: opened the left one first, shut the right one first."""
    shut = gesture.get("target") is not None and abs(float(gesture["target"])) < 1e-3
    return [dict(gesture, part=p, joint=f"{p}_joint") for p in (reversed(LEAVES) if shut else LEAVES)]


# ------------------------------------------------------------------------------------------------ HOST2_OTHER_LEAF
OTHER = "HOST2_OTHER_LEAF"


def other_on() -> bool:
    return os.environ.get(OTHER, "0") == "1"


def peers(names, row) -> list:
    """The leaves beside the one this storage verb was judged at; [] = one leaf, an instrument's own door, or a verb that names its leaf (HOST2_RIGHT_LEAF)."""
    g = row.get("gesture") or {}
    if row.get("verb_class") != "door" or row.get("verb") not in ("open-door", "close-door") or str(g.get("part") or "door") != "door" or g.get("target") is None:
        return []
    js = [j for j in names if "door" in j]
    mine = g.get("joint") or (js[0] if js else None)             # as room/port.py session picks it
    return [j for j in js if j != mine] if mine in js else []


def follow(port, row):
    """The other leaf of a done storage verb brought to the same state -> what was done, None = nothing to do.  Never a verdict: what goes wrong is said."""
    if not other_on() or row.get("verb_class") != "door" or getattr(port, "Q", None) is None:
        return None
    try:
        art = port._articulation(row.get("instrument"))
        js = peers(art[0].joint_names, row) if art is not None else []
        return port.Q.submit(lambda: _bring(port, row, art, js), timeout=600.0) if js else None
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "why_not": f"{type(exc).__name__}: {exc}"[:300]}


def _bring(port, row, art, js) -> dict:
    """(main thread) The helper's own way with a door (assist.set_door, doors_again), the body and what it holds as they are.  A leaf that does not stay there goes back to where it stood."""
    import torch

    from . import assist as AS

    a, key = art
    inner, names, target = port._inner(), list(a.joint_names), float(row["gesture"]["target"])
    ids = [names.index(j) for j in js]
    read = lambda: [round(float(AS._t(a.data.joint_pos)[int(getattr(inner, "env_index", 0)), i]), 4) for i in ids]      # noqa: E731
    with torch.inference_mode(), AS._Hold(port):
        was, held = read(), AS.hands_hold(port)
        vals = [AS._in_limits(a, i, target) for i in ids]
        out = {"ok": True, "unit": key, "joints": dict(zip(js, [round(v, 4) for v in vals])), "was": dict(zip(js, was))}
        if all(abs(w - v) <= 1e-3 for w, v in zip(was, vals)):
            return dict(out, already=True)
        d = {"ok": True, "_art": a, "_ids": ids, "_vals": vals}
        _set(AS, inner, key, js, d)
        inner.hold(AS.DOOR_STILL_S)
        AS.doors_again(port, {key: d}, out)
        if AS.doors_off(inner, {key: d}):
            out.update(ok=False, why_not=f"the leaf did not stay: {d['now']}; back to where it stood")
            _set(AS, inner, key, js, dict(d, _vals=was))
            inner.hold(AS.DOOR_STILL_S)
        if d.get("set_again"):
            out["set_again"] = d["set_again"]
        now = AS.hands_hold(port)
        return dict(out, now=dict(zip(js, read())), **({"held": held, "held_after": now} if now != held else {}))


def _set(AS, inner, key, js, d) -> None:
    AS._write_joints(inner, d["_art"], d["_ids"], d["_vals"])
    for j, v in zip(js, d["_vals"]):
        AS._mirror_told(inner, key, j, v)
