"""(HOST2_HOLD_SHAPES, rua/skills/_tool_hold.py): what each hand shape does on a tool as thin as a spatula, reckoned from the robot's own hand model and written once into rua/bodies/<body>/thin_hold.json.

    python -m rua.bodies.thin_hold unitree_g1d_dex3 [shape ..]        (about four minutes a robot, one processor, no simulator)

For a straight upright rod (3 mm across) and a blade (0.6 mm thick, its flat sides to the digits) that is free to go to and fro between the digits: the first step of the closing at which the thumb and the fingers it closes
against all touch it, or as many of them as can; on what stretch of it each digit then lies (within NEAR_M of its nearest point), from the grip point along the tool, + away from the spoon; how far the thumb's push and the fingers' are
from being straight against each other.  None: they do not come to touch it from two sides.  Two ways to hold the hand, those a spatula in its stand is offered in: the palm to the side, the palm down with pitch 15.
The digits are the last links' hulls, the very shapes that touch things in the simulator.  Steps of 1 mm: good to 1 or 2 mm."""
from __future__ import annotations

import importlib
import json
import math
import os
import sys
from pathlib import Path

WAYS = {"palm to the side": (0.0, -90.0), "palm down": (15.0, 0.0)}
THIN_M = {"rod": 0.0015, "blade": 0.0003}          # half of what is between the digits
NEAR_M, SIDE_M, STEP_M = 0.0007, 0.012, 0.001


def closed_on(m, fingers, shape, half, up) -> dict | None:
    import numpy as np

    u, g = np.asarray(up, float), np.asarray(m._open_points(shape)[1], float)
    a = np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    b, dig, best = np.cross(u, a), ("thumb", *fingers), None
    grid = np.arange(-SIDE_M, SIDE_M + 1e-9, STEP_M)

    def seen(i, f):
        o, M = m._ends(shape, i)[f]
        P, N = m._skin(f)
        d = o + P @ M - g
        return d @ a, d @ b, d @ u, N @ M
    for i in range(m.STEPS):
        L = {f: seen(i, f) for f in dig}
        for ox in grid:
            for oy in grid:
                on = [f for f in dig if (np.hypot(L[f][0] - ox, L[f][1] - oy) - half).min() <= 0.0]
                if "thumb" in on and len(on) > 1 and (best is None or (len(on), -math.hypot(ox, oy)) > best[0]):
                    best = ((len(on), -math.hypot(ox, oy)), ox, oy, on)
        if best is not None:
            break
    if best is None:
        return None
    _, ox, oy, on = best
    lies, push = {}, {}
    for f in on:
        x, y, z, N = L[f]
        r = np.hypot(x - ox, y - oy)
        w, n = z[r <= r.min() + NEAR_M], N[int(np.argmin(r))]
        n = n - (n @ u) * u
        lies[f], push[f] = [round(1e3 * float(w.min())), round(1e3 * float(w.max()))], n / (np.linalg.norm(n) + 1e-9)
    q = np.mean([push[f] for f in on if f != "thumb"], axis=0)
    return {"lies_mm": lies, "off_deg": round(180.0 - math.degrees(math.acos(max(-1.0, min(1.0, float(push["thumb"] @ q) / float(np.linalg.norm(q)))))))}


def table(body, only=()) -> dict:
    for k in ("HOST2_REACH_GRIP", "HOST2_RARE_FACTS"):          # the second robot's closing.py says these only then
        os.environ[k] = "1"
    C = importlib.import_module(f"rua.bodies.{body}.closing")
    S, m = C.S, C._shared() if hasattr(C, "_shared") else C
    out = {}
    for s in C.ends_at():
        if only and s not in only:
            continue
        out[s] = {w: {k: closed_on(m, S.OPPOSING.get(s, ("index", "middle")), s, h, tuple(C.up_in_hand(p, r))) for k, h in THIN_M.items()} for w, (p, r) in WAYS.items()}
        print(s, out[s], flush=True)
    return out


def written(d) -> str:
    """One line a shape."""
    row = lambda x: "{\n" + ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in x.items()) + "\n }"      # noqa: E731
    return "{\n" + ",\n".join(f" {json.dumps(k)}: {row(v) if isinstance(v, dict) and v else json.dumps(v)}" for k, v in d.items()) + "\n}\n"


if __name__ == "__main__":
    f = Path(__file__).parent / sys.argv[1] / "thin_hold.json"
    was = json.loads(f.read_text()) if f.is_file() else {}
    was["shapes"] = {**(was.get("shapes") or {}), **table(sys.argv[1], sys.argv[2:])}
    f.write_text(written({"_what": "rua/bodies/thin_hold.py", "shapes": was["shapes"]}))
