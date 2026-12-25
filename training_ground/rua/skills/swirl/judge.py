"""swirl: reads the held container's horizontal path sampled during the episode - how many turns it made, how wide and
how tilted - and where the container ended.

check(inner, ctx) -> the read-out {success, code, progress, ...} (rua.skills.check; collateral is added by
rua.isaac.checks.check).  Moved verbatim from rua/isaac/checks.py on 12-17."""
from __future__ import annotations

import math
import os

from rua.skills import _on_its_own as OO
from rua.skills.swirl import around as AR
from rua.skills._in_hand import still_in_hand


# RUA_SWIRL_COUNT=1 (default 0 = as before): how the turns are summed; what is asked (2 turns, 10 mm, 20 deg) is the same.
#   A hand that stops at each point swings 2 to 3 mm back there.  That reversal was not counted, but its direction was kept as "the direction before", so the
#   next corner of +76 deg counted -104: the same 2.5 turns were read as 0.50, 0.68 and 1.67 (icp k 148).  With 1:
#   - the direction before a reversal is the one the next is compared with; steps under 1 mm (before: 0.3) have no direction;
#   - a way back of BACK_MM or more is a stroke of its own: it counts nothing and the sum goes on from its direction (a swirl with one step back in it stays one:
#     run2, slot 12, 2.6 turns).  Strokes out and back in 8 or more directions no longer count as turns; in 3 to 6 directions they still do, as before;
#   - the largest sum counts: the way back to the resting place takes no turns away.
COUNT = os.environ.get("RUA_SWIRL_COUNT", "0") == "1"
# RUA_SWIRL_STROKES=1 (the project's order of 02:36 to look for progress made by going to and fro; needs RUA_SWIRL_COUNT=1; default 0 = as before): a stroke straight back
#   is followed by something that goes round only when more than ROUND_DEG of turn follow without another such stroke; what is less is not summed.  Before, strokes out and back in 3 to 6
#   directions summed up like a circle (24 strokes of 3 cm, 61 deg apart: 7.6 turns, 60 deg apart: 4.7; done): one corner between two of them is 120 deg at most.  A circle has no stroke
#   back in it, its count stays the same to the last digit, and a swirl with a step back in it (run2, slot 12) stays the one it is.
STROKES = COUNT and os.environ.get("RUA_SWIRL_STROKES", "0") == "1"
ROUND_DEG = 150.0
# RUA_SWIRL_STEP_MM=3 (needs RUA_SWIRL_COUNT=1; default 1 = as before): how far the container has to go before its direction is read.  A hand that is moved
#   at 0.15 m/s round a circle of 50 mm swings 3 to 6 mm at each stop, some of it sideways: read every 1 mm, that swing turned the sum back by up to 100 deg, and a policy that drove 3.0 rounds
#   was told 1.0 (icp k 148), 3.2 told 1.2 (run2, slot 10).  Recorded path of 2.00 rounds: read as 1.53 with 1 mm, 1.94 with 3; what is asked (2 turns, 10 mm, 20 deg) and
#   strokes to and fro (rua/tests/test_swirl_step_1223.py: 0.0 to 0.1) are the same.
STEP = float(os.environ.get("RUA_SWIRL_STEP_MM", "1") or 1.0)


class SwirlWatch:
    """12-10 (amendment SW): the swirl as model-driven motion.  The container's horizontal path is sampled during the episode; its
    swirl count is the signed turn of its direction of travel (steps under SWIRL_STEP_MIN_MM and reversals over 120 deg ignored) over
    360 deg, counted only while the container is in the hand, tilted under SWIRL_TILT_MAX_DEG and the path spans SWIRL_SPAN_MIN_MM.
    The scripted swirl (matterix SwirlCfg: a 12 mm circle at 1 Hz) is the reference; the mixing time is the text world's."""
    REVS_MIN = 2.0
    SPAN_MIN_MM = 10.0
    STEP_MIN_MM = STEP if COUNT else 0.3
    BACK_MM = 6.0                                     # over the 2 to 3 mm of a hand's stop, under the 10 mm the path must span
    TILT_MAX_DEG = 20.0

    hold = None                                       # _in_hand.HoldWatch of the container (HOST2_HELD_STEADY_ALL); None: held()'s one reading

    def _held(self) -> bool:
        return bool(self.inner.held(self.n)) if self.hold is None else self.hold.carried()

    def __init__(self, inner, n: str, held0: bool, rest_xy=None):
        self.inner, self.n, self.held0, self.rest_xy = inner, n, held0, rest_xy
        self.last = None
        self.head = None
        self.turn_deg = 0.0
        self.best_deg = self.back_mm = 0.0
        self.since = None                                 # STROKES: the turn made since the last stroke straight back, while it is not yet a way round,
        self.round_deg = self.best_round = 0.0            # and the sum without it; the smaller of the two counts
        self.max_tilt = 0.0
        self.xs, self.ys = [], []
        self.samples = 0
        self.around = AR.Around() if AR.on() else None    # RUA_SWIRL_AROUND: how far it went round one point; the larger count is told and judged

    def sample(self):
        inner = self.inner
        try:
            held = self._held()
        except Exception:  # noqa: BLE001
            held = False
        p, q = inner.pose(self.n)
        tl = float(inner.tilt_deg(q))
        if self.around is not None and (not held or tl >= self.TILT_MAX_DEG):
            self.around.lost()
        if not held:
            self.last, self.head = None, None
            return
        self.samples += 1
        self.max_tilt = max(self.max_tilt, tl)
        x, y = float(p[0]), float(p[1])
        self.xs.append(x)
        self.ys.append(y)
        if self.around is not None and tl < self.TILT_MAX_DEG:
            self.around.put(1e3 * x, 1e3 * y)
        if self.last is None:
            self.last = (x, y)
            return
        dx, dy = x - self.last[0], y - self.last[1]
        if math.hypot(dx, dy) * 1e3 < self.STEP_MIN_MM:
            return
        self.last = (x, y)
        h = math.degrees(math.atan2(dy, dx))
        if self.head is not None and tl < self.TILT_MAX_DEG:
            d = (h - self.head + 180.0) % 360.0 - 180.0
            if COUNT and abs(d) > 120.0:
                self.back_mm += 1e3 * math.hypot(dx, dy)
                if self.back_mm < self.BACK_MM:
                    return
                if STROKES:
                    self.since = 0.0
            self.back_mm = 0.0
            if abs(d) <= 120.0:
                self.turn_deg += d
                self.best_deg = max(self.best_deg, abs(self.turn_deg))
                if self.since is not None:
                    self.since += d
                    d = 0.0
                    if abs(self.since) > ROUND_DEG:
                        d, self.since = self.since, None
                self.round_deg += d
                self.best_round = max(self.best_round, abs(self.round_deg))
        self.head = h

    def readout(self, ctx) -> dict:
        inner = self.inner
        self.sample()
        span = 0.0
        if self.xs:
            span = 1e3 * min(max(self.xs) - min(self.xs), max(self.ys) - min(self.ys))
        revs = (min(self.best_deg, self.best_round) if STROKES else self.best_deg if COUNT else abs(self.turn_deg)) / 360.0
        if self.around is not None:
            revs = max(revs, self.around.rounds())
        swirled = revs >= self.REVS_MIN and span >= self.SPAN_MIN_MM and self.max_tilt < self.TILT_MAX_DEG
        p, q = inner.pose(self.n)
        tl = float(inner.tilt_deg(q))
        held = self._held()
        out = {"revolutions": round(revs, 2), "span_mm": round(span, 1), "max_tilt_deg": round(self.max_tilt, 1), "tilt_deg": round(tl, 1),
               "held": held, "held_at_start": self.held0, "transfer": None}
        if self.held0:
            end_ok, why = held and tl < 20.0, "the container is still in the hand, under 20 deg tilt"
        else:
            off = 1e3 * math.dist((float(p[0]), float(p[1])), self.rest_xy) if self.rest_xy is not None else None
            out["off_rest_mm"] = None if off is None else round(off, 1)
            held = out["held"] = still_in_hand(inner, self.n, {"hold_watch": self.hold})
            end_ok = (not held) and tl < 10.0 and off is not None and off < 30.0
            why = "back where it stood (within 30 mm), upright (under 10 deg) and out of the hand"
        if not swirled:
            code = "NOT_SWIRLED" if self.max_tilt < self.TILT_MAX_DEG else "TILTED"
        elif not end_ok:
            code = "STILL_HELD" if (held and not self.held0) else ("DROPPED" if not held and self.held0 else "NOT_BACK")
        else:
            code = "OK"
            if not self.held0 and (up := OO.held_up(inner, self.n)):       # (HOST2_ON_ITS_OWN)
                code, out["message"] = OO.CODE, OO.says(up)
        prog = 1.0 if code == "OK" else round(0.9 * min(1.0, revs / self.REVS_MIN) * (1.0 if span >= self.SPAN_MIN_MM else 0.5), 3)
        return dict(out, success=code == "OK", code=code, progress=prog, end_rule=why)


def check(inner, ctx: dict):
    if ctx.get("swirl_watch") is None:
        return None
    return ctx["swirl_watch"].readout(ctx)          # 12-10 (amendment SW)
