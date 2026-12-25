"""The needle of a syringe as a step of the task.  Setting HOST2_NEEDLE_STEP=1 (the
same for the host and the driver); default 0 = as before: the text world's `robot fit-needle` / `robot remove-needle` change nothing in the scene.

What the lab had wrong.  Lab 4's NanoAssemblr task fills 10 mL syringes from a 1 L bottle (the water 83 mm under the rim) and from a 20 mL vial (the
solution 55 mm under a 13 mm mouth).  The bare Luer tip of a 10 mL syringe reaches neither; a chemist fits a long needle first.  The text world has the
step (`robot fit-needle SYRINGE --needle BOX`, `robot remove-needle SYRINGE`, the boxes and the sharps container on each zone's needle tray) and the
build has the bodies (below), but the task's answer never fitted one and a room scene was never told when the text world did.

The real parts (all three are the build's own assets, assets/tool_specs.py; sizes are the library's catalogue rows of the same products):
  needle   B. Braun Sterican 0.80 x 120 mm, art. 4665643 (labware.bbraun_sterican_0p80x120_4665643: cannula 120 x 0.8 mm, hub 7.5 x 15 mm, 0.6 g);
           a bevelled single-use cannula, NOT a blunt one: the text world of lab 4 has no blunt needle (see a record of the project for the blunt
           part that would be right, Popper 9872 / Sigma-Aldrich Z261378, and what it needs in the library);
  holder   the box's needles stand sheathed, hub up, in an NMR tube rack (SP Bel-Art F18854-0005) on the needle tray (N1 / N2);
  sharps   B. Braun Medibox 0.8 L, art. 6314344, at N3.

What this module does: one text-world step = one change of the scene's needle state, by the build's own state calls (skills_tools._attach_needle,
needle_at, syringe_needle; the build's step hook carries a fitted needle with its syringe).  No hand does the fitting: the needle is a body without
collision shapes in this build (a kinematic prop), so fitting it is a step of the task, as loading a flask into the Karl Fischer oven is the lab
person's (room/port._person_step, whose route this uses).  Nothing is judged and nothing is rewarded here.
  fit-needle     a free needle of the named box's kind leaves the rack and sits on the syringe's Luer tip (hub 7 mm over the tip: NEEDLE_FIT insert_m,
                 the build's assumption);
  remove-needle  the needle on the syringe lies in the zone's sharps container (the text world's own rule: prep_sharps).
With a needle on, the scene's own test of a draw (skills_tools._needle_in_liquid, used by the two-handed draw rua/host2/syringe_hand.py) takes the
needle's point instead of the Luer tip: the reason for all this.

The driver's side is one branch in labtask/executor.py (the step is sent to the scene in its order, also before a start command)."""
from __future__ import annotations

import math
import os

ENV = "HOST2_NEEDLE_STEP"
VERBS = ("fit-needle", "remove-needle")


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def parse(args) -> tuple:
    """(syringe, box or None) of the text world's arguments: ['syringe_10ml_1', '--needle', 'prep_needles_120mm'] | ['syringe_10ml_1']."""
    a = [str(x) for x in args or []]
    box = None
    if "--needle" in a:
        k = a.index("--needle")
        box = a[k + 1] if k + 1 < len(a) else None
        a = a[:k] + a[k + 2:]
    a = [x for x in a if not x.startswith("--")]
    return (a[0] if a else None), box


def lie_in_box(centre, floor_z, hub_top_m, inner_half_m, k) -> tuple:
    """(position, quaternion xyzw) of the k-th needle lying in a sharps box: its point on the floor, leaning across the box (the build's own
    end state of a removed needle, skills_tools._remove_seq)."""
    th = math.asin(min(1.0, 2.0 * (inner_half_m - 0.004) / hub_top_m))
    return ((centre[0] - hub_top_m * math.sin(th) / 2.0, centre[1] - 0.02 + 0.008 * (k % 5), floor_z + 0.001),
            (0.0, math.sin(th / 2.0), 0.0, math.cos(th / 2.0)))


def step(port, inner, world, c) -> dict:
    """One fit-needle / remove-needle of the text world, put into the scene.  Returns what was done or why nothing was."""
    from matterix_tasks.chemlab_embodied.assets import tool_specs as TS

    verb, args = str(c.get("robot_verb")), [str(a) for a in c.get("args") or []]
    out = {"robot_verb": verb, "args": args}
    cid, box = parse(args)
    sc = inner.scene
    obj = (getattr(sc, "containers", None) or {}).get(cid)
    if obj is None:
        return dict(out, skipped="no such syringe in this scene")
    typ = (sc.spec.containers.get(cid) or {}).get("type")
    if typ not in TS.SYRINGES:
        return dict(out, skipped=f"no syringe model for {typ}")
    objs = getattr(sc, "needle_objs", None) or {}
    if not objs:
        return dict(out, skipped="this scene has no needles (no needle tray of a used zone)")
    states = inner._needle_states()
    if verb == "fit-needle":
        if inner.syringe_needle.get(obj):
            return dict(out, skipped=f"{cid} already carries {inner.syringe_needle[obj]}")
        loc = getattr(world.containers.get(box), "location", None) if box and world is not None else None
        loc = loc if isinstance(loc, dict) else {}
        free = [n for n, i in objs.items() if states[n]["at"] == "rack" and (not loc or i["position"] == loc.get("position"))
                and (not loc.get("place") or TS_tray_station(loc["place"]) in (None, i["station"]))]
        if not free:
            return dict(out, skipped="no needle of that box is left in the rack of this scene")
        nm = sorted(free)[0]
        inner._attach_needle(obj, nm, typ)
        inner._needle_hook()
        return dict(out, needle=nm, kind=objs[nm]["type"], on=cid)
    nm = inner.syringe_needle.get(obj)
    if nm is None:
        return dict(out, skipped=f"no needle on {cid} in the scene")
    st = objs[nm]["station"]
    sobj = sc.sharps_obj(st)
    if sobj is None:
        return dict(out, skipped=f"no sharps container at the {st} in the scene")
    sp, _ = inner.pose(sobj)
    M, nb = TS.SHARPS_INLET, TS.NEEDLE_BODIES[objs[nm]["type"]]
    k = sum(1 for s in states.values() if s.get("at") == "sharps" and s.get("sharps") == sobj)
    lie, q = lie_in_box((float(sp[0]), float(sp[1])), float(sp[2]) + M["floor_top_z"], nb["hub_z"][1], M["inner_half_m"], k)
    states[nm] = {"at": "sharps", "sharps": sobj, "write": (lie, q)}
    inner.syringe_needle.pop(obj, None)
    inner._needle_hook()
    return dict(out, needle=nm, into=sobj)


def TS_tray_station(place):
    """The zone of a needle tray's name (prep_needle_tray -> prep), None for any other place."""
    from matterix_tasks.chemlab_embodied import tools as T

    return (getattr(T, "NEEDLE_TRAYS", None) or {}).get(place)


def rack_of(place, poses) -> list:
    """[the needle rack of this needle tray, then its needles and their sheaths] as the build names them (skills_tools._build_needles), [] when the
    place is no needle tray or the scene has no rack there.  poses: the build's pose table (its keys are enough)."""
    st = TS_tray_station(place)
    rack = f"needle_rack_{st}"
    if st is None or rack not in poses:
        return []
    return [rack] + sorted(k for k in poses if k.startswith((f"needle_{st}_", f"sheath_{st}_")))


def spare_cols(n_syringes, base, n_cols) -> tuple:
    """The rack's columns that hold needles to fit: the build's own (three), and one more for each syringe of the scene beyond them, as far as the
    rack has columns.  A real box holds 100 needles (B. Braun Sterican, 100 a box); the build models three a box, and a task with four syringes that
    each get a needle found the rack empty at the fourth (PLGA, 12-23: the fourth fit was skipped in the scene)."""
    base = tuple(int(c) for c in base)
    more = [c for c in range(max(base) + 1, int(n_cols))][: max(0, int(n_syringes) - len(base))]
    return base + tuple(more)


def widen_racks() -> bool:
    """In memory: tools.needle_rig gives a rack as many needles a box as the scene has syringes (never fewer than the build's three).  The same
    product, asset and seat rule as the build's three: only the list of columns is longer while the rig is computed."""
    from matterix_tasks.chemlab_embodied import tools as T
    from matterix_tasks.chemlab_embodied.assets import tool_specs as TS

    rig0 = T.needle_rig
    if getattr(rig0, "_needle_step", False):
        return True

    def needle_rig(scene, station):
        R = TS.NEEDLE_RACK
        cs = getattr(getattr(scene, "spec", None), "containers", None) or {}
        n = sum(1 for c in cs.values() if isinstance(c, dict) and c.get("type") in TS.SYRINGES)
        keep = R["spare_cols"]
        cols = spare_cols(n, keep, len(R["col_x"]))
        R["spare_cols"] = cols
        try:
            rig = rig0(scene, station)
        finally:
            R["spare_cols"] = keep
        if rig is not None and len(cols) != len(keep):
            print(f"[host2] needle step: rack at the {station}: {len(cols)} needles a box ({n} syringes in the scene; the build models {len(keep)})", flush=True)
        return rig

    needle_rig._needle_step = True
    T.needle_rig = needle_rig
    return True


def install() -> bool:
    """In memory, off = untouched: (1) the room port's handler of a text-only step also takes the two needle steps; (2) a room whose task uses a needle
    tray (inventory 'uses': <zone>_needle_tray:N1 / N2) stands the tray's rack with its needles on the bench as one thing.  The room's rule for 'the body
    a used place lies on' leaves out every name that begins with needle_ (room/hood.SKIP: the rack was never used in a room), so the rack stayed parked
    outside the room; the sharps container at N3 is found by that rule as it is."""
    if not on():
        return False
    widen_racks()
    from rua.host2.room import hood as HD
    from rua.host2.room import port as RP

    found = HD.body_at
    if not getattr(found, "_needle_step", False):
        def body_at(built, scene, place, rest, corners):
            got = found(built, scene, place, rest, corners)
            if got:
                return got
            group = rack_of(place, built.poses)
            if not group:
                return got
            import numpy as np

            cs = corners(built, group[0])
            lo, hi = np.min(cs, axis=0), np.max(cs, axis=0)
            return group if bool(lo[0] <= rest[0] <= hi[0] and lo[1] <= rest[1] <= hi[1]) else got

        body_at._needle_step = True
        HD.body_at = body_at

    old = RP.RoomPort._person_step
    if getattr(old, "_needle_step", False):
        return True

    def _person_step(self, inner, world, c):
        if str(c.get("robot_verb")) in VERBS:
            return step(self, inner, world, c)
        return old(self, inner, world, c)

    _person_step._needle_step = True
    RP.RoomPort._person_step = _person_step
    return True
