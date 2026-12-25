"""HOST2_CAP_SPOTS=1 (default 0): an uncap: free spots for its cap, by name of place and number, in the first message.

An uncap ends with the cap "off, set down, not on the mouth or the floor".  Where there is room for it was in no line: "Small trays for caps" speaks where a station has some (labs without: nothing), "Free space
around" is about the container.  Lab 5, methanol, styrene, waste_org_1, run4 from round 36, run5 1 to 10 and the second exam: 33 of 133 uncaps lost, 26 of them with the cap off and in the hand: 18 knocked a small
vial over with hand or cap, 5 let the cap fall over the bench's front edge, 3 never let go.
Now: the places the lab's own helper lays a cap at (rua/host2/labtask/cap_spot.find: flat, nothing in the way of the fingers round it, room for the palm over it, one hand reaches it and the mouth from
where the robot stands), nearest first, SAID of them.  Measured at the start of the step; facts only: which to take, or none of them, is not said.
15:05 (an earlier check: at a spot with room "on two opposite sides only" 2 of 2 tipped the vial beside it, the line did not say which sides; an earlier check: at a spot with room on every side the open hand tipped a vial
80 mm away): the room is told as the finder measures it (cap_spot.ALL_ROUND_M from the cap's wall), and every spot with what stands within NEAR_M of the cap's wall there."""
from __future__ import annotations

import math
import os

import numpy as np

HOLD, LOOK = "HOST2_CAP_SPOT_HOLD", 8             # LOOK: at most so many places are asked
ENV, SAID, NEAR_M = "HOST2_CAP_SPOTS", 3, 0.090      # NEAR_M: a hand opened all the way (177 mm) stands about so far out to each side
STEP_M, UP_M, LOW_M = 0.005, 0.20, 0.010      # beside(): how fine, from how high over the spot, and how low a thing is no obstacle for a finger tip (cap_spot.LOW_M over the surface, 2 mm under p)


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def hold_on() -> bool:
    """HOST2_CAP_SPOT_HOLD=1 (default 0): a place is named only where a hand can take the lying cap up again: the same question the recap's line asks of a cap that
    lies there (_cap_room.ways: some turn of a hand, palm down, with room at every opening down to the cap).  Ester, bottle_100ml_1 in the hood: the nearest place was the floor beside the pads; by hand one
    hold from the side takes the cap up there and the recap failed 0 of 9.  Where none of the LOOK nearest places has a hold: named as before."""
    return os.environ.get(HOLD, "0") == "1"


def held_there(sess, d, p) -> bool:
    """Whether some turn of a hand has room round d's cap if it lay on its rim at p (scene, the surface under it).  Not to be asked: True."""
    from rua.skills import _cap_room as CR, _facts as F, _levels as LV

    C, c = F.closing(sess), d["cap"]
    if C is None or not hasattr(C, "meets"):
        return True
    h, z = abs(float(c["hi"][2]) - float(c["lo"][2])), float(p[2]) - 0.002      # the finder names 2 mm over the surface
    at = lambda up: np.array([float(p[0]), float(p[1]), z + up])      # noqa: E731
    lying = {**d, "held": None, "cap": {**c, "p": at(0.5 * h), "c": at(0.5 * h), "lo": at(0.0), "hi": at(h), "axis": np.array([0.0, 0.0, 1.0]), "on": False}}
    mem = getattr(sess, "reward_mem", None)
    was = mem.pop("cap_levels", None) if isinstance(mem, dict) else None        # that memory is the cap's as it is now
    try:
        k = LV._scene(sess, lying)
        rows = LV.ways(C, k)[0] if k else []
        for hand in ("left", "right"):      # the first turn found is the answer: 8 to 15 s a start were for a list nobody reads (labs 1 and 4)
            w = CR.ways(sess, hand, k, rows, F.at(sess, lying["cap"]["c"]), f"{d['n']}_cap", there=False, one=True)
            if w is None or w:
                return True
        return False
    finally:
        if isinstance(mem, dict):
            mem.pop("cap_levels", None)
            if was is not None:
                mem["cap_levels"] = was


def with_hold(near, holds) -> list:
    """near: () -> the next place outwards or None; holds: place -> bool.  The first SAID places with a hold; none of LOOK has one: the first SAID as they come.  Pure."""
    seen, good = [], []
    while len(seen) < LOOK and len(good) < SAID:
        at = near()
        if at is None:
            break
        seen.append(at)
        if holds(at):
            good.append(at)
    return good or seen[:SAID]


def spots(port, n, item, holds=None) -> list:
    """[((x, y, z) in the scene's frame, the words of the finder)], nearest to the container first."""
    from rua.host2.labtask import cap_spot as CS

    inner, taken = port._inner(), []
    try:
        from matterix_tasks.chemlab_embodied import crosswalk as X
        rc = float(X.asset_spec(X.asset_spec(inner.scene.assets[n])["cap"])["radius_m"])
    except Exception:  # noqa: BLE001 - as the finder: a cap without a spec of its own
        rc = 0.03

    def near():
        at, _no = CS.find(port, n, item, tuple(taken))
        if at is not None:
            taken.append((float(at[0][0]), float(at[0][1]), rc))
        return at
    if holds is not None:
        return with_hold(near, holds)
    out = []
    while len(out) < SAID and (at := near()) is not None:
        out.append(at)
    return out


def line(sess, d, port=None) -> str | None:
    from rua.skills import _facts as F

    if not on() or d.get("cap") is None or d.get("held"):
        return None
    if port is None:
        from rua.host2.labtask.scene_port import PORT as port
    def holds(at) -> bool:
        try:
            return held_there(sess, d, at[0])
        except Exception as exc:  # noqa: BLE001 - not to be asked: named as before
            print(f"[rua] free spots: whether a hand takes the cap up again there was not reckoned: {exc!r}"[:300], flush=True)
            return True
    got = spots(port, d["n"], (getattr(sess, "step", None) or {}).get("item"), holds if hold_on() else None)
    return text([(F.at(sess, p), "every side" in w, beside(sess, d, p)) for p, w in got])


def beside(sess, d, p) -> str:
    """What stands within NEAR_M of the wall of d's cap, if it lay at p (scene), looked at from above as the finder looks and as a finger comes (a pad's plate 40 mm over the bench is in a finger's way, a level ray
    at the cap's height goes under it): the directions of "Free space around" and the names there, "" when nothing is met or it cannot be measured."""
    from rua.isaac import clearance as CL, observe as OB

    from . import _facts as F
    try:
        r0, Rb, o = float(d["cap"]["r"]), OB.T_world_base(sess.inner), OB.env_origin(sess.inner)
        skip, out = CL._skip(sess.inner, (f"{d['n']}_cap",)), []
        for name, deg in CL.DIRS:
            best = None
            for a in (deg - 15.0, deg, deg + 15.0):
                c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
                x, y = float(Rb[0][0]) * c + float(Rb[0][1]) * s, float(Rb[1][0]) * c + float(Rb[1][1]) * s
                n = math.hypot(x, y) or 1.0
                for k in range(1, int(round(NEAR_M / STEP_M)) + 1):
                    if best is not None and k * STEP_M * 1e3 >= best[0]:
                        break
                    r = r0 + k * STEP_M
                    hit = CL.first_other(CL._rays((float(o[0]) + p[0] + x / n * r, float(o[1]) + p[1] + y / n * r, float(o[2]) + p[2] + UP_M), (0.0, 0.0, -1.0), UP_M - LOW_M), skip)
                    if hit is not None:
                        best = (k * STEP_M * 1e3, hit[1])
                        break
            out.append((name, best))
        return F._say(out, NEAR_M) if any(b for _n, b in out) else ""
    except Exception as exc:  # noqa: BLE001 - the spot is said without it
        print(f"[rua] free spots: what stands beside one was not measured: {exc!r}"[:300], flush=True)
        return ""


def text(rows) -> str | None:
    """rows: [((x, y, z) of the surface in the frame of the calls, room on every side, what stands beside the cap there)].  Pure."""
    from rua.host2.labtask.cap_spot import ALL_ROUND_M
    if not rows:
        return None
    mm = f"{ALL_ROUND_M * 1e3:.0f} mm"

    def say(p, all_, near=""):
        more = ([] if all_ else [f"{mm} free on two opposite sides only"]) + ([f"from the cap's wall there, seen from above: {near}"] if near else [])
        return f"[{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}]" + (" (" + "; ".join(more) + ")" if more else "")

    return (f"Free spots for the cap near the container, as the lab stands now (z: the surface; the cap lies flat there with {mm} free from its wall on every side where nothing else is said, and one hand reaches "
            "the spot and the mouth from here): " + "; ".join(say(*r) for r in rows) + ".")
