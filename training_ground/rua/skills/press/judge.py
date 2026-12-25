"""press: reads the panel samples taken during the episode - whether the named key(s) met the gesture's own pressed
condition (held long enough for a long press) and whether any other key of the panel was pressed.

check(inner, ctx) -> the read-out {success, code, progress, ...} (rua.skills.check; collateral is added by
rua.isaac.checks.check).  Moved verbatim from rua/isaac/checks.py on 12-17."""
from __future__ import annotations

import math


class PressWatch:
    """Samples of the panel during the episode (called from the primitives' step loops): the gesture post-condition of the target key
    and of every other key of the panel the fingertip comes near (gate 30 mm), and every key joint's travel."""

    GATE_M = 0.03
    HOLD_FRAC = 0.9                         # a long press counts when held >= 90 % of its hold time (sampling every 2 physics steps)
    period = 2                              # physics steps between samples (primitives.SAMPLE_EVERY; the gold watch samples as often)

    def __init__(self, inner, iid: str, key: str, keys=None, holds=None):
        from matterix_tasks.chemlab_embodied import gestures as G

        self.inner, self.iid, self.key = inner, iid, key
        # 12-10 (amendment PR): a step may name several keys (one call that presses them in turn: the XPR204E door.operate 'both')
        # and a hold time per key (a long press: standby key 2.2 s); every named key must meet its post-condition, held that long
        self.keys = list(keys or [key])
        self.holds = {k: float(h or 0.0) for k, h in zip(self.keys, list(holds or []) + [0.0] * len(self.keys))}
        self.met = {}                       # key -> first sample that met it (the named keys)
        self.run = {k: 0 for k in self.keys}            # consecutive pressed samples now
        self.dwell = {k: 0.0 for k in self.keys}        # longest continuous pressed time (s)
        self.order = []                     # named keys in the order they were first pressed
        self.dt = float(getattr(inner, "dt", 0.0) or 0.0)
        self.runner = inner.attach_gestures().runner
        self.G = G
        self.plans = {}
        self.targets = list(G._press_targets(iid).keys())
        self.best = None                    # the target key's sample that met the post-condition (or the nearest one)
        self.min_dist = None
        self.d0 = None
        self.others = {}                    # key -> first sample that met it
        self.max_travel = {}
        # 12-22: keys the finger still rests on from the step before (a host that begins a step with the hands where they are: end_fn set, found pressed by the very first
        # sample).  That press was made and judged in that step; counted here it made the verb fail before a control was used (WRONG_KEY at turn 0), or be done already.  Such a
        # key counts from the moment the finger has been off it: pressed again after that it is a press of this step like any other.
        self.resting = set()
        self.n = 0
        self.end_fn = None                  # 12-09 WT-2: () -> the held press tool's tip (env frame) or None (closed fingertips)

    def plan(self, key):
        if key not in self.plans:
            try:
                self.plans[key] = self.G.plan("press", self.iid, key, lays=self.inner.scene.lays, pl=self.runner.placement(self.iid))
            except Exception:  # noqa: BLE001
                self.plans[key] = None
        return self.plans[key]

    def _post(self, gp, end):
        try:
            return self.runner._press_post(gp, end)
        except Exception as exc:  # noqa: BLE001
            return {"pressed": False, "why": f"post error {type(exc).__name__}: {exc}"[:200]}

    def sample(self):
        self.n += 1
        end = self.end_fn() if self.end_fn is not None else None
        if end is None:
            end, _z = self.runner.fingertip_end()
        for key in self.targets:
            gp = self.plan(key)
            if gp is None:
                continue
            m = gp.meta
            if m.get("joint"):
                fr = self.runner.key_travel_frac(self.iid, m["joint"])
                if fr is not None:
                    self.max_travel[key] = max(self.max_travel.get(key, 0.0), float(fr))
            pt = m.get("point_w")
            if pt is None:
                continue
            d = math.dist(end, pt)
            if key == self.key:
                if self.d0 is None:
                    self.d0 = d
                self.min_dist = d if self.min_dist is None else min(self.min_dist, d)
            if d > self.GATE_M and not (m.get("joint") and self.max_travel.get(key, 0.0) >= 0.5):
                if key in self.run:
                    self.run[key] = 0
                self.resting.discard(key)
                continue
            post = self._post(gp, end)
            if self.n == 1 and self.end_fn is not None and post.get("pressed"):
                self.resting.add(key)
            if key in self.resting:
                if post.get("pressed"):
                    continue
                self.resting.discard(key)
            if key in self.run:                   # the named keys: continuous pressed time, first press, order
                if post.get("pressed"):
                    self.run[key] += 1
                    self.dwell[key] = max(self.dwell[key], self.run[key] * self.period * self.dt)
                    if key not in self.met:
                        self.met[key] = {k: post.get(k) for k in ("end_past_face_mm", "lateral_mm", "decided_by", "key_travel_frac")}
                        self.order.append(key)
                else:
                    self.run[key] = 0
            if key == self.key:
                if post.get("pressed") or self.best is None or (not self.best.get("pressed") and d <= (self.best.get("_d") or 1e9)):
                    if not (self.best or {}).get("pressed"):
                        self.best = dict(post, _d=d, _sample=self.n)
            elif post.get("pressed") and key not in self.others and key not in self.keys:
                self.others[key] = {k: post.get(k) for k in ("end_past_face_mm", "lateral_mm", "decided_by", "key_travel_frac")}

    def readout(self) -> dict:
        self.sample()
        b = self.best or {}
        pressed = bool(b.get("pressed"))
        wrong = sorted(self.others)
        prog = 1.0 if pressed else (0.0 if not self.d0 or self.min_dist is None else max(0.0, min(1.0, 1.0 - self.min_dist / self.d0)))
        code = "WRONG_KEY" if wrong else ("OK" if pressed else "NO_PRESS")
        # 12-10 (amendment PR): several named keys: each must have been pressed (the first key's best sample stays the 'post' below);
        # a long press: each key held pressed at least HOLD_FRAC of its hold time (continuous samples, physics time)
        missing = [k for k in self.keys if k not in self.met and not (k == self.key and pressed)]
        short = [k for k in self.keys if self.holds.get(k, 0.0) > 0.0 and self.dwell.get(k, 0.0) < self.HOLD_FRAC * self.holds[k]]
        if len(self.keys) > 1 and not wrong:
            pressed = not missing
            code = "OK" if pressed else ("NO_PRESS" if len(missing) == len(self.keys) else "KEY_MISSED")
            prog = 1.0 if pressed else round((len(self.keys) - len(missing)) / len(self.keys), 3)
        if pressed and short and not wrong:
            pressed, code = False, "SHORT_PRESS"
            prog = min(prog, 0.9)
        return {"success": pressed and not wrong, "code": code, "progress": round(prog, 3), "instrument": self.iid, "key": self.key,
                "keys": list(self.keys), "keys_pressed": list(self.order), "keys_missing": missing,
                "hold_s": {k: v for k, v in self.holds.items() if v > 0}, "held_s": {k: round(v, 2) for k, v in self.dwell.items() if self.holds.get(k)},
                "post": {k: v for k, v in b.items() if k in ("end_past_face_mm", "lateral_mm", "key_travel_frac", "in_zone", "touch_force_n",
                                                               "decided_by", "why", "pressed", "rocker")},
                "other_keys_pressed": wrong, "keys_resting": sorted(self.resting), "max_key_travel": {k: round(v, 3) for k, v in self.max_travel.items() if v > 0.05},
                "min_fingertip_dist_m": None if self.min_dist is None else round(self.min_dist, 4), "samples": self.n}


def check(inner, ctx: dict):
    return ctx["press_watch"].readout()
