"""HOST2_CAP_TURNED=1 (default 0): a recap: a loose cap in the hand with its open side up, and one that a hand holds from under.

run4 rounds 41 to 61 and run5 1 to 8: of 42 recaps that began with the cap lying open side up one was done.  The text says "it goes on with its open side down"; for a cap that leans over 60 deg in the hand it
named no place of that hand, and no single grip has room both at the lying cap and over the mouth (0 of 150 grips of a 58 mm cap, 0 of 68 of a 20 mm one).  By hand (simulator) a person's way works: the hand
that has it by the rim turns over in free air, the other hand takes it from above: 3 of 3 on a 100 mL bottle.  What was in no line, and is now, for the cap as it really sits in the fingers:
  open side up in the hand: the place and turn of that hand, before the chest, at which its top is up (looked at: room for the hand, reached by the arm; the fingers a little to its other side, so that the other hand's can come across them);
  top up with the hand under it (its palm up): that this hand is under it, and where the other, empty hand has room round it from above, its digits across the first hand's.
Facts only; the body is asked once while the hand keeps the cap so (0.3 to 3 s).  0 = as before."""
from __future__ import annotations

import importlib
import math
import os

OVER_DEG, LEVEL_DEG = 60.0, 25.0          # a cap that leans more than the first is not told a place over the mouth (_now.cap_hand_at); less than the second counts as top up here
UNDER = 0.35                              # the palm looks up at least this much (cosine): the hand is under what it holds


def on() -> bool:
    return os.environ.get("HOST2_CAP_TURNED", "0") == "1"


def body(sess):
    from rua.skills import _terms as TM
    try:
        return importlib.import_module(f"rua.bodies.{TM.body_of(sess)}.hand_over")
    except Exception:  # noqa: BLE001 - a body without one: as before
        return None


def _ypr(R) -> list:
    from rua.host2 import hand_words as HW
    return [round(a) for a in HW.angles(HW.quat([list(map(float, r)) for r in R]))]


def of(sess, h, n, c) -> dict | None:
    """h holds the loose cap c (_facts.item's "cap") of the container n.  {"over": {"xyz", "ypr", "under": that hand is then under it}} | {"over": None} (open side up or on its side in the hand: where that hand has its top up; None: at no spot
    looked at) | {"under": {"hand", "shape", "xyz", "ypr"} or None, "other": the other hand, "busy": it holds something} | None: neither, nothing said."""
    from rua.host2 import hand_words as HW
    from rua.skills import _cap_over as CO, _facts as F

    B = body(sess)
    v = (sess.ad.observe(sess.bs).get("hands") or {}).get(h) or {}
    if B is None or not v.get("quat_xyzw"):
        return None
    a = [float(x) for x in F.way(sess, c["axis"], 4)]
    mid = [0.5 * (float(x) + float(y)) for x, y in zip(F.at(sess, c["lo"]), F.at(sess, c["hi"]))]
    x, R, t = [float(q) for q in F.model_xyz(sess, h)], HW.rot(v["quat_xyzw"]), CO.tilt_of(a)
    kind = "over" if t > OVER_DEG else "under" if t <= LEVEL_DEG and -float(R[2][2]) >= UNDER else ""
    if not kind:
        return None
    paths = CO._wall_body(sess).paths_of(sess.bs, (f"{n}_cap",))
    mem = getattr(sess, "reward_mem", None)
    mem = mem if isinstance(mem, dict) else {}
    was = mem.get("cap_turned")
    if kind == "over":
        key = CO._key(h, x, R, mid, a)
        if was is None or was["kind"] != kind or was["n"] != n or not CO._same(was["key"], key):
            got = B.turn_over(sess.bs, h, mid, a, paths)
            r = None
            if got is not None:                       # the grip point goes with the cap's middle: where move() has to bring it
                D, at = got["D"], got["at"]
                d = [x[i] - mid[i] for i in range(3)]
                R2 = [[sum(float(D[i][k]) * float(R[k][j]) for k in range(3)) for j in range(3)] for i in range(3)]
                r = {"xyz": [round(float(at[i]) + sum(float(D[i][j]) * d[j] for j in range(3)), 3) for i in range(3)], "ypr": _ypr(R2), "under": -R2[2][2] >= UNDER}
            was = mem["cap_turned"] = {"kind": kind, "n": n, "key": key, "r": r}
        return {"over": was["r"]}
    o = "right" if h == "left" else "left"
    ov = (sess.ad.observe(sess.bs).get("hands") or {}).get(o) or {}
    if ov.get("holding"):
        return {"under": None, "other": o, "busy": True}
    key = (h, tuple(round(q, 2) for q in mid), tuple(round(q, 1) for q in a))
    if was is None or was["kind"] != kind or was["n"] != n or was["key"] != key:
        was = mem["cap_turned"] = {"kind": kind, "n": n, "key": key, "r": B.other_hand(sess.bs, o, mid, 2.0 * float(c["r"]), rows(sess, mid, c), paths)[0]}
    return {"under": was["r"], "other": o, "busy": False}


def rows(sess, mid, c) -> list:
    """[(shape, pitch, roll of a left hand, lowest, highest z of the grip point)] at which thumb and a finger end on the side of a cap that stands top up in the air with its middle at mid (_levels.ways)."""
    from rua.skills import _facts as F, _levels as LV
    C = F.closing(sess)
    if C is None or not hasattr(C, "meets"):
        return []
    half = 0.5 * float(c["h"])
    k = {"lo": mid[2] - half, "hi": mid[2] + half, "wide": 2.0 * float(c["r"]), "rim": None, "on": False, "level": lambda d: None}
    way, out = {LV._words_of(w): (p, r) for w, p, r in getattr(C, "CAP_WAYS", C.WAYS)}, []
    for words, got in LV.ways(C, k)[0]:
        if words in way and abs(way[words][1]) < 45.0:             # from above only
            out += [(s, *way[words], lo, hi) for s, lo, hi in got]
    out.sort(key=lambda q: ({"pinch": 0, "nip": 1, "tip": 2}.get(q[0], 3), abs(q[1] - 15.0)))
    return out


def words(r, h) -> str:
    """Pure."""
    from rua.skills._now import xyz
    if not r:
        return ""
    if "over" in r:
        g = r["over"]
        return f"; its top is up with the {h} hand at {xyz(g['xyz'])}, ypr {g['ypr']}{' (that hand is then under it)' if g.get('under') else ''}" if g else ""
    s = f"; the {h} hand is under it, so it does not get onto the mouth in that hand"
    if r.get("busy"):
        return s
    g = r["under"]
    return s + (f"; the {r['other']} hand has room round it from above, open and closing: {g['shape']}, grip point {xyz(g['xyz'])}, ypr {g['ypr']}" if g else "")
