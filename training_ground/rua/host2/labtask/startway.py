"""A pipetting begins only where the way from the source to the receiver exists (HOST2_START_WAY, default 0).  Asked by heldstart.py when the helper gives the tool into the hand.

The held start asked whether the hand has room over the source and in it, never whether it gets from there to the receiver.  In run4, rounds 1 to 8, ten of 34 lost pipettings began where that way does not
exist, though the model went where the text says: k 30 and k 180 of lab 2 (a balance between), k 72 (the receiver 425 mm out of reach), k 172 (the robot's own trunk), k 53 (a tube in the way down);
16 to 20 other free grips and places of the wheels were there each time, and nobody asked them.
1: the hand that would take the tool, the tool in it, goes through the way in the robot's model before it is closed: out of the source's draw place, up to the height of the higher rim + 10 mm, level over the receiver, down
over its mouth and into the release place, for all turns of the hand (rua/bodies/<body>/startway.py).  Grips and places of the wheels with a way go first.  When the tool is in the hand it is asked once more
with the hand as it is, and the hand turns as the way wants it.  Where nothing has a way the start is as before, and its record says what stands in it ("way": {"none": ..}).
With HOST2_WAY_CLEAR=1 the level is the one that the text will name (its rays say it in milliseconds), and 50 mm higher.  Nothing is said to the model, no judge knows of it.  A body without that file, a vessel whose inside is not known: not asked."""
from __future__ import annotations

import importlib
import os
import time

import numpy as np

SETTING = "HOST2_START_WAY"
ASK_S = 5.0                     # of asking, all grips together; then the rest is taken as before
SEEK_S = 25.0                   # after so long (from the start's beginning) no other place is looked for, for the sake of the way
RIM_M = 0.010                   # over the higher rim, over the receiver's rim (skills/_now.py OVER_RIM_M)
FREE_M, NEAR_M, ACROSS_M = 0.009, 0.003, 0.001      # so deep the tool's balls (coarser than the tool) may be in a thing: where it stands over the source, straight up and down, level
FIRST = 7                       # turns of the hand (the small ones, to 65 deg) are asked together, the other seven only where none of these has a way
PAIRS = 3                       # of source and receiver, at most


def on() -> bool:
    return os.environ.get(SETTING, "0") == "1"


def pairs(t, inner) -> list:
    """[(source, receiver, its work point, z of its rim, the receiver's work point, z of its rim)], env frame; the first stroke first, each pair once."""
    from rua.skills.pipette import reward as PR

    out, k0 = {}, int(t.done_strokes)
    for tp in t.plans[k0:]:
        a, b = tp.phases[0], tp.phases[1]
        key = (a.holder.cid, b.holder.cid)
        if key in out or len(out) >= PAIRS:
            continue
        g, h = (np.array([float(c) for c in PR.work_target(inner, ph)]) for ph in (a, b))
        ra, rb = PR.opening(t, a, list(g))[0], PR.opening(t, b, list(h))[0]
        if ra is not None and rb is not None:
            out[key] = (*key, g, float(ra), h, float(rb))
    return list(out.values())


def places(pair, up=0.0) -> list:
    """[(where the tool's end is, how deep the tool may be in a thing on the way there)]: in the source's draw place, over the source, up, level, over the receiver, in its release place."""
    _a, _b, g, ra, h, rb = pair
    top = max(ra, rb) + RIM_M + up
    return [(tuple(g), FREE_M), ((g[0], g[1], ra + RIM_M), NEAR_M), ((g[0], g[1], top), NEAR_M), ((h[0], h[1], top), ACROSS_M), ((h[0], h[1], rb + RIM_M), NEAR_M), (tuple(h), NEAR_M)]


class Ask:
    """The question of one start."""

    def __init__(self, go, w):
        self.go, self.goes, self.spent, self.spare, self.why, self.rows, self.known, self.dead = go, w["goes"], 0.0, {}, {}, {}, {}, None
        self.o0 = np.array([float(c) for c in go.port.SC.env_origin(go.inner)])
        self.BW = importlib.import_module(go.body.__name__.rsplit(".", 1)[0] + ".startway")
        self.pairs = pairs(go.sess.tooluse, go.inner)
        objs, prim = go.bs.objects, lambda v: v if isinstance(v, str) else v[1]                  # (the second body keeps (index, prim))
        self.rays = {}
        names = [go.inner.scene.containers.get(c) for p in self.pairs for c in p[:2]]
        self.tool, self.vessels = [prim(objs[go.sess.tooluse.name])], [prim(objs[n]) for n in dict.fromkeys(names) if n in objs]

    def late(self, t0) -> bool:
        return bool(self.dead) or time.time() - t0 > SEEK_S

    def level(self, off_z) -> list:
        """How much higher than the two rims the text will name the way across for each pair (HOST2_WAY_CLEAR: skills/_tool_words.py between), a hand off_z over the tool's end: by the rays alone."""
        from rua.skills import _facts as F, _tool_words as TW

        key = round(float(off_z), 2)
        if key not in self.rays:
            out, sess, up = [], self.go.sess, np.array([0.0, 0.0, float(off_z)])
            for src, dst, g, ra, h, rb in self.pairs if TW.clear_on() else ():
                a, b = (np.asarray(F.at(sess, (float(p[0]), float(p[1]), max(ra, rb) + RIM_M)), float) + up for p in (g, h))
                out.append(next((u for u in TW.HIGHER_M if TW.between(sess, sess.tooluse.name, a, b, up, u, (src, dst)) is None), 0.0))
            self.rays[key] = out or [0.0] * len(self.pairs)
        return self.rays[key]

    def ways(self, side, hand, now, axis, limit_s=None, only=None, **kw) -> list:
        """[(turn (deg), up (m), R of the hand, from the tool's end to the hand)]: the turns of the hand with which every pair has a way, in the order of SPINS; self.last: why not.  only: just these turns."""
        from rua.skills import _tool_words as TW

        from . import heldstart as HS

        t0, (Rh, ph), F = time.perf_counter(), hand, HS.onto(axis, (0.0, 0.0, 1.0))
        way, turns, self.last = self.BW.Way(self.go.bs, side, self.tool, leave=self.vessels, **kw), [], {}
        for deg in HS.SPINS:
            D = HS.rot_z(deg) @ F
            if only is None or deg in only:
                turns.append((deg, D @ Rh, D @ (np.asarray(ph, float) - np.asarray(now, float))))
        left_s = lambda: None if limit_s is None else limit_s - (time.perf_counter() - t0)      # noqa: E731
        lift = self.level(float(ph[2]) - float(now[2])) if turns else []
        for more in (0.0, TW.MORE_M) if any(lift) else (0.0,):
            for here in (turns[:FIRST], turns[FIRST:]):
                for pair, up in zip(self.pairs, lift):
                    say = way.walk([(R, [(self.o0 + np.asarray(p, float) + d, deep) for p, deep in places(pair, up + more)]) for _deg, R, d in here], left_s()) if here else []
                    for t, (why, i) in zip(here, say):
                        if why:
                            self.last[t[0]] = f"{('in', 'over', 'up over', 'level to', 'down to', 'into')[i]} {pair[0] if i < 3 else pair[1]}: {why}"
                    here = [t for t, (why, _i) in zip(here, say) if not why]
                if here:
                    return [(deg, max(lift) + more, R, d) for deg, R, d in here]
        return []

    def timed(self, *a, **kw):
        """ways(), its time counted; a fault of it ends the asking, never the start."""
        t = time.perf_counter()
        try:
            return self.ways(*a, limit_s=max(0.0, ASK_S - self.spent), **kw)
        except Exception as exc:  # noqa: BLE001
            self.dead = f"{type(exc).__name__}: {exc}"[:200]
            print(f"[start_way] {self.dead}", flush=True)
            return None
        finally:
            self.spent += time.perf_counter() - t

    def no(self, c) -> bool:
        """The grip of this candidate posture, closed there, has no way (not asked: False)."""
        side, h = next(iter(c["goal"]["hands"].items()))
        key = (c["goal"]["id"], c["root"][0])
        if key not in self.rows:
            if self.dead or not self.pairs or self.spent > ASK_S:
                return False
            got = self.timed(side, self.go.body.frame_of(self.go.bs, side, h), *self.goes["now"], root=c["root"], took=self.go.body.frame_of(self.go.bs, side, h), fingers=h["fingers"], q=c.get("q2"))
            self.rows[key], self.known[key] = got is not None and not got, [g[0] for g in got or ()]
            if self.rows[key]:
                self.why[key] = self.main()
        return self.rows[key]

    def main(self) -> str:
        """What is wrong with most of the turns."""
        w = [x for x in self.last.values()]
        cut = lambda x: x.split(" mm too deep in ")[-1] if " mm too deep in " in x else x      # noqa: E731
        return max(w, key=lambda x: sum(cut(y) == cut(x) for y in w)) if w else ""

    def carry(self, s, now, axis, to, then, r) -> dict | None:
        """What the hand holds brought over its source, the hand turned so that the way goes on from there; None: no turn has one (then as before).  r: the start's record."""
        if self.dead or not self.pairs:
            return None
        self.spent = min(self.spent, ASK_S - 2.0)                                             # the hand as it is now is asked in any case
        known = self.known.get((r.get("grip"), r.get("base")))
        got = (self.timed(s, self.go.hand(s), now, axis, only=known) if known else None) or self.timed(s, self.go.hand(s), now, axis)      # what was found before the grip first: a tenth of the time
        o, no = None, []
        for deg, up, R, d in got or ():
            why = next((w for x in (then, to) if (w := self.go.body.fits(self.go.bs, s, R, np.asarray(x, float) + d, **(self.go.along if x is to else {})))), "")
            if why:
                no.append(f"{deg}: {why}")
                continue
            o = self.go.move(s, R, np.asarray(to, float) + d)
            if o.get("status") == "reached":
                r["way"] = {"turn": deg, "up_mm": round(1e3 * up), "s": round(self.spent, 2)}
                return o
            no.append(f"{deg}: {o.get('status')} {o.get('reason') or ''}")
            if len(no) >= 3:
                break
        r["way"] = {"none": self.dead or (self.main() if not got else "over the source: " + "; ".join(no))[:300], "s": round(self.spent, 2)}
        return None                                                                           # (a refusal handed on would end the grip; as before the hand is carried there)


def begin(go, w, vc):
    """The Ask of this start, or None (switched off, no pipetting, not known here)."""
    if vc != "pipette" or not on() or not w.get("goes"):
        return None
    try:
        a = Ask(go, w)
        return a if a.pairs else None
    except Exception as exc:  # noqa: BLE001 - as before
        print(f"[start_way] {type(exc).__name__}: {exc}"[:200], flush=True)
        return None


def rounds(turns, way) -> list:
    """[(only with a way, turn number)]: with the question all of them first with it, then as before."""
    turns = sorted(turns)
    return ([(True, t) for t in turns] if way is not None else []) + [(False, t) for t in turns]
