"""HOST2_MOUTH_ROOM=1 (default 0; needs HOST2_CAP_ROOM's grips): a recap: in which turns a hand has room at the cap's place ON THE MOUTH, as the container stands now.

The start says in which turns a hand has room round the loose cap where it lies (_cap_room.py) and ends "not looked at: .. over the mouth".  The model takes the cap in one of these turns and learns at the mouth
that this turn has no room there: round_h5, both 50 mL tubes in the balance (ICP 69, 205) 7 of 7 lost and the 100 mL bottle there (ester 73) 3 of 3; in all ten the move to the mouth was refused again and again, the
hand or its wrist 5 to 42 mm inside the balance's frame or doors (ester 73: 14 to 17 of 19 answers, the cap 130 to 156 mm from its seat; ICP 205: 14 to 16 of 19, 58 to 81 mm).  Nothing before the cap was taken said so.
Now the same is asked for the mouth: the same ways of holding a hand (pitch, shape) turned about the vertical in the same steps, the hand as it holds the cap: the grip point as far over the cap's middle as in the
loose cap's line, the fingers closed on the cap, and opened as far as turn() with regrip opens them between two grips.  Every turn that has room is named, none left out, none preferred; for a hand with none
with the fingers forward what stands there.  Facts only: which hand, which turn, or that the container may stand elsewhere is not said.  Nothing moves; the judge is not touched."""
from __future__ import annotations

import os

import numpy as np

ENV = "HOST2_MOUTH_ROOM"
OPEN_M = 0.018                                 # so much wider than on the cap turn() with regrip opens the fingers to swing back (spec.REGRIP_OPEN_RAD: "about 18 mm at the pads"; REGRIP_OPEN_M 16 and 20 mm)


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def scene(sess, d) -> dict | None:
    """The loose cap on the thread start of its container as that stands now: {"p": its middle there (action frame), "rows": [(words, [(shape, height of the grip point over the cap's middle)])], "wide"};
    None: it is on, the container leans, or no grips are known."""
    from rua.skills import _facts as F, _levels as LV
    from rua.skills.recap.reward import seat

    C, c = F.closing(sess), d.get("cap")
    if c is None or c["on"] or C is None or not hasattr(C, "meets") or float(d["axis"][2]) < 0.94:
        return None
    k = LV._scene(sess, d)
    if k is None or k["on"] or F.holder(sess, f"{d['n']}_cap"):
        return None
    foot, pr = seat(sess.inner, d["n"])                                                # (as _turn_over.add: where the cap's foot is when it is on)
    p = F.at(sess, [float(q) + float(a) * (0.5 * float(c["h"]) + float(getattr(pr.cfg, "thread_start_m", 0.005))) for q, a in zip(foot, d["axis"])])
    mid = 0.5 * (k["lo"] + k["hi"])
    return {"p": [float(v) for v in p], "wide": k["wide"], "rows": [(w, [(s, 0.5 * (a + b) - mid) for s, a, b in got]) for w, got in LV.ways(C, k)[0] if "palm down" in w]}


def openings(C, shape, wide) -> list:
    """[m]: on the cap, and as turn() with regrip opens to swing back."""
    most = 1e-3 * float(C.low_table()[shape]["opens_mm"])
    return [wide] if wide + 0.002 >= most else [wide, min(most, wide + OPEN_M)]


def turns(sess, h, k) -> tuple | None:
    """({(pitch, roll, shape): [yaws with room]}, what a hand with the fingers forward has in the way or None); None: the body does not say."""
    from rua.host2 import hand_words as HW, one_word as OW
    from rua.host2.step_session import thing
    from rua.skills import _cap_room as CR, _facts as F, _levels as LV

    C, pts, out, front = F.closing(sess), F.shape_points(sess), {}, None
    so = getattr(sess.ad, "stands_so", None)
    if not pts or not hasattr(sess.ad, "stand_look"):
        return None
    way = {LV._words_of(w): (pi, ro) for w, pi, ro in getattr(C, "CAP_WAYS", C.WAYS)}
    pics = {}
    for words, got in k["rows"]:
        if words not in way:
            continue
        pi, ro = way[words]
        for s, up in got:
            if s not in pts:
                continue
            Q = [HW.quat(HW.rot_ypr(float(y), pi, ro)) for y in CR.turned()]
            X, R = [HW.shift([k["p"][0], k["p"][1], k["p"][2] + up], q, C.of_hand(pts[s], h), -1.0) for q in Q], [HW.rot(q) for q in Q]
            opens = openings(C, s, k["wide"])
            for o in opens:
                if (s, o) not in pics:
                    pics[(s, o)] = sess.ad.stand_look(sess.bs, h, s, o) if hasattr(sess.ad, "stand_look") else None
            looks = [pics[(s, o)] for o in opens]
            if any(v is None for v in looks):                                          # the second body's own look
                if not hasattr(sess.ad, "room_so"):
                    return None
                yes = [y for y, good in zip(CR.turned(), sess.ad.room_so(sess.bs, h, s, opens)(X, R)) if good]
            else:
                ok = np.ones(len(Q), bool)
                for v in looks:
                    ok &= np.asarray(v.hand(X, R), bool)
                yes = [y for y, x, r, good in zip(CR.turned(), X, R, ok) if good and looks[0].whole(x, r)]
            if yes:
                out[(int(round(pi)), int(round(ro)), s)] = sorted(yes)
            if front is None and 0 not in yes and so is not None:
                i = CR.turned().index(0)
                for o in opens:
                    r = so(sess.bs, h, X[i], R[i], s, o)
                    if not r.get("room") and r.get("thing"):
                        front = f"with pitch_deg {pi:.0f}, {s} open {1e3 * o:.0f} mm, the {OW.part_name({'one_word': 1}, r.get('part'))} would be {float(r.get('mm') or 0.0):.0f} mm inside {thing(r['thing'])}"
                        break
    return out, front


def line(sess, d) -> str | None:
    if not on():
        return None
    k = scene(sess, d)
    if k is None or not k["rows"]:
        return None
    from rua.skills import _facts as F
    own = F.holder(sess, d["n"])                                                       # a vial in one hand: the cap goes on with the other
    W = {h: turns(sess, h, k) for h in ("left", "right") if h != own}
    return None if any(v is None for v in W.values()) else text(d["n"], k, W, own)


def _say(got) -> str:
    """'pitch_deg 15: yaw -60, -30 (tip, nip), yaw -60 (pinch); pitch_deg 25: ..'.  Pure."""
    if not got:
        return "in none of the turns looked at"
    by = {}
    for (pi, ro, s), ys in got.items():
        by.setdefault((pi, ro), {}).setdefault(tuple(ys), []).append(s)
    return "; ".join(f"pitch_deg {pi}" + (f", roll_deg {ro}" if ro else "") + ": " + ", ".join(f"yaw {', '.join(str(y) for y in ys)} ({' and '.join(ss)})" for ys, ss in v.items()) for (pi, ro), v in sorted(by.items()))


def text(n, k, W, own=None) -> str:
    """Pure.  W: {hand: (turns(), front)}."""
    from rua.skills import _cap_room as CR
    p, looked = k["p"], sorted({w for w, _g in k["rows"]})
    s = (f"Room for the hand at the cap's place on the mouth of {n}, as {n} {'stands' if own is None else 'is in the ' + own + ' hand'} now (the cap on the thread start, its middle at [{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}]): with the cap between its fingers, the grip point as far over the "
         f"cap's middle as half way up the heights named for the loose cap, the fingers closed on it and opened {1e3 * OPEN_M:.0f} mm wider (or as far as that shape opens), its arm too, a hand has room there turned so: "
         + "; ".join(f"{h} hand {_say(W[h][0])}" for h in W)
         + f" (looked at: palm down, every {CR.STEP_DEG} deg about the vertical from yaw -90 to 90, in the {len(looked)} pitches of these heights; not looked at: the way there).")
    for h, (got, front) in W.items():
        if front and not any(0 in ys for ys in got.values()):
            s += f" The {h} hand with fingers forward (yaw 0) has none there: {front}."
    return s
