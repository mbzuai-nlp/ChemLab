"""Cap rule, once per env step: the hand reads of a cap far from both hands are owed, not made (12-21, setting cap_defer,
HOST2_CAP_DEFER; off 0, proof mode 'shadow').  Host only; nothing of a build file, a rule, a threshold or the physics changes.

What it replaces.  At every env step the lab's cap rule is asked for every cap.  For a cap nothing grips, on its container, at
rest, the build's rest skip (rest_skip.cap_idle) already leaves the rule's body out - but to say 'idle' it reads the cap's arm
(the host's CapHand stand-in: a full hand read with its turn sum and frame, ~0.17 ms), works the hand frame's angle out
(~0.06 ms) and re-asks a dozen small tensor questions, for each cap: 94 caps = 34 ms per env step, most of it Python call
overhead on 3-number vectors.

What is done instead.  While a cap is idle, far from both hands (CapHand.NEAR_M), named by no hand's grip, and neither it nor its
container has moved a bit since its last hand read, its step is answered here: the same 'idle' conditions, asked on the same
objects at the cap's own turn (NumPy views of the same tensors, the pose rows as bytes), and the hand read is put on a list
(the physics step it belongs to; the hands as they were at that step are kept once for all caps).  Nothing reads that cap's
hand frame meanwhile.  The moment anything would - a hand comes near (CapHand.idle_update -> update), the cap or its container
moves, a grip names it, an API request, any idle condition fails - the owed reads are made first, in order, by the same
CapHand._read on the kept hands and the cap's unchanged pose, and what the lab's skip would have stored for the last one
(rest_skip._settle: _was_closed, _last_yaw, the zero grip) is stored; then the step before runs.  So every value is the one the
code before made whenever something reads it; an owed read that nothing ever needs (the verb ends) is not made.

Proof mode (HOST2_CAP_DEFER=shadow): the code before runs at every step and is kept; the deferral runs on a copy of each cap's
hand reader and is compared with it - the 'idle' answer at every step, the copy's replayed state and the stored values bit for
bit at intervals of 1..8 steps and when the cap wakes (report(): compared / mismatches).

Valid for the lab build whose two files it relies on (caps.py, rest_skip.py: _KNOWN); another build: off, the code before.
"""
from __future__ import annotations

import copy
import hashlib
from functools import lru_cache

import numpy as np

STATS = dict(caps=0, started=0, deferred=0, woken=0, replayed=0, dropped=0, refused=0, compared=0, mismatches=0,
             raw_checks=0, raw_compared=0, raw_mismatches=0)
NOTES = []
_KNOWN = {"caps.py": "b9fba78ce6f4826c8e0bc805721a0d0108491094b0f592379b70a413e35af1db",
          "rest_skip.py": "ce75046a4f8320f18853a4d65542150ec758122d785272c2d82292eeaba39a88"}
_SHADOW = ("shadow",)                    # CapHand._owed of a cap whose copy is deferred in proof mode (truthy: update() asks here)


def report() -> dict:
    return dict(STATS, notes=list(NOTES))


def _note(s):
    if len(NOTES) < 12 and str(s)[:200] not in NOTES:
        NOTES.append(str(s)[:200])


def _miss(what, cap):
    STATS["mismatches"] += 1
    _note(f"mismatch {what}: {cap}")


def mode() -> str:
    from .fastpaths import setting

    v = setting("cap_defer")
    return "off" if v == "0" else ("shadow" if v == "shadow" else "on")


@lru_cache(maxsize=8)
def _known(*files) -> bool:
    for f in files:
        want = _KNOWN.get(str(f).rsplit("/", 1)[-1])
        try:
            with open(f, "rb") as fh:
                if want is None or hashlib.sha256(fh.read()).hexdigest() != want:
                    return False
        except OSError:
            return False
    return True


def _t(v):
    return v.torch if hasattr(v, "torch") else v


def _not_owing():
    from .session import _NOT_OWING

    return _NOT_OWING


def _copy(v):
    if isinstance(v, np.ndarray):
        return v.copy()
    if isinstance(v, (tuple, list)):
        return type(v)(_copy(x) for x in v)
    return v


def _snap(ch):
    hist = sorted((str(k), st["theta"], st["Rlast"].tobytes(), st["R0"].tobytes()) for k, st in ch._h.items())
    return (ch._n, ch.closed, ch.switched, ch.hand, ch.turn_rad, hist, *(np.asarray(a).tobytes() for a in (ch._g, ch.p, ch.v, ch.w, ch.E)))


def _bits(t):
    return (str(t.dtype), tuple(t.shape), t.detach().cpu().numpy().tobytes())


class _Cap:
    __slots__ = ("sem", "ch", "prev", "inner", "memo", "had", "name", "on", "dead", "twin", "busy", "due", "seen", "hv", "k")

    def __init__(self, sem, ch, prev, had):
        self.sem, self.ch, self.prev, self.had = sem, ch, prev, had
        _s, self.inner, self.memo = prev.__defaults__
        self.name = ch.cap
        self.on = self.dead = self.busy = False
        self.twin, self.due, self.seen, self.hv, self.k = None, 1, None, {}, 0


def install(session, e):
    """Called by TwoHandSession._bridge_caps after the cap stand-ins are on.  -> a CapDefer, or None (setting off, another build,
    a hand interface or settings the owed reads cannot be made for)."""
    from . import session as SES

    m = mode()
    if m == "off" or not getattr(session, "_cap_saved", None):
        return None
    CH = SES.CapHand
    if not (CH.HAND_MEMO and CH.TURN_MEMO and 0 < CH.NEAR_M < float("inf")) \
            or getattr(type(session.ad), "turn_angle", None) is not SES._hand_turn_default():
        return None                                         # the turn of an owed read is worked out on the kept hand rotation only
    cd = CapDefer(session.ad, session.bs, session.proxy, int(e), m == "shadow")
    for sem, ch, _saved in session._cap_saved:
        cd.add(sem, ch)
    if not cd.caps:
        return None
    STATS["caps"] += len(cd.caps)
    return cd


class CapDefer:
    def __init__(self, ad, bs, proxy, e, shadow):
        settings = getattr(proxy, "fast", {}).get("settings", {})
        env = getattr(proxy, "env", None)
        self.raw = None
        if (settings.get("idle_batch", "0") != "0" and settings.get("rule_batch") != "0"
                and e == 0 and getattr(env, "num_envs", 0) == 1):
            self.raw = getattr(env.scene, "_host2_rule_raw", None)
        self.check_raw = shadow or settings.get("idle_batch") == "shadow"
        self.ad, self.bs, self.proxy, self.e, self.shadow = ad, bs, proxy, e, shadow
        self.caps = []
        self.log = {}                                       # physics step -> the hands as CapHand read them at that step
        self.at, self.names = None, None
        self.RS = None
        self.owing = 0

    def info(self):
        return {"mode": "shadow" if self.shadow else "on", "caps": len(self.caps)}

    # ---- wiring
    def add(self, sem, ch) -> bool:
        prev = sem.step
        d = getattr(prev, "__defaults__", None)
        if not getattr(prev, "_rest_skip", False) or not d or len(d) != 3 or d[0] is not sem or not isinstance(d[2], dict):
            return False                                    # not the build's rest-skip wrapper on top: the step as it is
        G = prev.__globals__
        try:
            import sys

            caps_file = sys.modules[type(sem).__module__].__file__
            if not _known(caps_file, G["__file__"]):
                _note("another lab build: off")
                return False
        except (KeyError, AttributeError, TypeError):
            return False
        if self.RS is None:
            self.RS = G
        elif self.RS is not G:
            return False
        c = _Cap(sem, ch, prev, sem.__dict__.get("step", _MISSING))
        ch._defer, ch._dc, ch._owed = self, c, _not_owing()

        def step(_c=c, _turn=self._turn_shadow if self.shadow else self._turn):
            return _turn(_c)

        step._rest_skip = True
        step._cap_defer = True
        sem.step = step
        self.caps.append(c)
        return True

    def uninstall(self):
        for c in self.caps:
            if c.sem.__dict__.get("step") is not None and getattr(c.sem.__dict__["step"], "_cap_defer", False):
                if c.had is _MISSING:
                    c.sem.__dict__.pop("step", None)
                else:
                    c.sem.step = c.had
            if c.on:
                STATS["dropped"] += len(c.ch._owed)         # reads nothing needed: the hand readers end with the verb
            c.on, c.twin = False, None
            c.ch._owed, c.ch._defer, c.ch._dc = _not_owing(), None, None
        self.caps, self.log = [], {}

    def flush_all(self):
        """Every owed read made now (tests; the values are then the code before's at this step)."""
        for c in self.caps:
            if c.on:
                self.flush(c.ch)

    # ---- the hands at a physics step, kept once for all caps
    def _entry(self, n, ch):
        if self.at == n:
            return self.names
        self.at, self.names = n, None
        ad, bs = self.ad, self.bs
        from .session import CapHand

        try:
            names = set()
            for h in ch._hand(n, "hands", None, lambda: list(ad.hands(bs))):
                ch._hand(n, "grasp_w", h, lambda: np.asarray(ad.grasp_w(bs, h), float))
                ch._hand(n, "grasp_pose_w", h, lambda: ad.grasp_pose_w(bs, h))
                names.add(ch._hand(n, "gripped", h, lambda: ad.gripped(bs, h)))
        except Exception as exc:  # noqa: BLE001 - a grip question the body cannot answer now: the code before, for every cap
            _note(f"hands not kept ({type(exc).__name__})")
            return None
        live = CapHand._HANDS
        if live.get("at") != (id(bs), n):
            return None
        self.log[n] = {k: _copy(v) for k, v in live.items()}
        self.names = names
        return names

    # ---- 'still idle, nothing it reads has changed': the build's cap_idle conditions on the same objects, and the pose rows
    def _state(self, c) -> bool:
        """Keep the cap's state tensors (as the build's skip left them) with NumPy views; False = not the idle state."""
        sem, RS = c.sem, self.RS
        try:
            g = sem._grip
            if sem._last_held is not g or sem.held is not g:
                return False
            react = getattr(sem.cfg, "thread_torque_nm", None) is not None \
                and getattr(sem.parent_asset, "permanent_wrench_composer", None) is not None
            zero = [g, sem._was_closed, sem._blocked]
            tw = sem.twist
            bitz = [tw]
            if str(tw.dtype) != "torch.float32":
                return False
            if react:
                rn = getattr(sem, "reaction_nm", None)
                if rn is None or str(getattr(rn, "dtype", "")) != "torch.float32" or rn.shape != tw.shape:
                    return False
                zero.append(sem._torq_on)
                bitz.append(rn)
            views = [t.numpy() for t in zero] + [t.numpy().view(np.int32) for t in bitz]
            onv = sem.on.numpy()
            if any(v.any() for v in views) or not onv.all():
                return False
            c.seen = (tuple(zero), tuple(bitz), sem.on, tuple(views), onv, react)
            return True
        except (AttributeError, TypeError, ValueError, RuntimeError):
            return False

    def _still(self, c, n) -> bool:
        sem, ch, memo, RS = c.sem, c.ch, c.memo, self.RS
        from .session import CapHand

        try:
            k = c.k
            if (sem._api or ch.closed or sem._cap is None or sem._ee is not k[0] or sem._robot is not k[1]
                    or sem._grip_ids is not k[2] or RS["MODE"]["m"] != "on"
                    or not (CapHand.HAND_MEMO and CapHand.TURN_MEMO and CapHand.NEAR_M == k[3])):
                return False
            d = sem.__dict__
            if (d.get("_write_cap") is not k[4] or d.get("_thread_reaction") is not k[5] or d.get("_eb_pads_nowrite")
                    or memo.get("chain_of") is not c.inner or memo.get("gas") is not k[6] or memo.get("wk") is not k[7]
                    or memo.get("wc_of") is not k[4] or memo.get("tr_of") is not k[5] or not memo.get("tr_ok")
                    or not memo.get("plain") or memo.get("seat") is not k[8] or not float(sem.cfg.unscrew_rad) > 0.0):
                return False
            zero, bitz, on, views, onv, react = c.seen
            g = zero[0]
            if (sem._grip is not g or sem._last_held is not g or sem.held is not g or sem._was_closed is not zero[1]
                    or sem._blocked is not zero[2] or sem.twist is not bitz[0] or sem.on is not on):
                return False
            if (getattr(sem.cfg, "thread_torque_nm", None) is not None
                    and getattr(sem.parent_asset, "permanent_wrench_composer", None) is not None) is not react:
                return False
            if react and (sem._torq_on is not zero[3] or getattr(sem, "reaction_nm", None) is not bitz[1]):
                return False
            for v in views:
                if (v.item() if v.size == 1 else v.any()):
                    return False
            if not (onv.item() if onv.size == 1 else onv.all()):
                return False
            for i, ga in enumerate(k[6]):
                if ga is None or getattr(ga, "_robot", None) is not None or not self._none_set(c, i, getattr(ga, "held", None)):
                    return False
            wk = k[7]
            if wk[0] == "rest":
                _k, ga, pinned, cont = wk
                if ga is not None and not self._none_set(c, -1, getattr(ga, "held", None)):
                    return False
                if pinned is not None and cont and any(bool(pinned(cont, int(e))) for e in range(int(on.shape[0]))):
                    return False
            # what the hand read reads of the scene: the cap's pose row, the container's orientation, the seat rotation
            if sem._seat_rot is not k[12] or not self._same_pose(sem, k):
                return False
            names = self._entry(n, ch)
            return names is not None and c.name not in names
        except (AttributeError, TypeError, ValueError, RuntimeError, IndexError, KeyError) as exc:
            c.dead = True
            _note(f"{c.name}: not deferred ({type(exc).__name__}: {exc})")
            return False

    def _same_pose(self, sem, k):
        # A raw row is xyz, xyzw, velocity. The seat depends only on the
        # container's orientation. Missing rows and multi-env keep the old path.
        raw, same = self.raw, None
        if raw is not None:
            i = raw.rows.get((id(sem._cap), 0))
            j = raw.rows.get((id(sem.parent_asset), 0))
            if i is not None and j is not None:
                try:
                    rows = raw.read()
                    same = rows[i, :7].tobytes() == k[9] + k[10] and rows[j, 3:7].tobytes() == k[11]
                    STATS["raw_checks"] += 1
                    if not self.check_raw:
                        return same
                except (AttributeError, TypeError, IndexError, RuntimeError, ValueError) as exc:
                    self.raw = None
                    _note(f"using individual cap reads ({exc})")
        dd, e = sem._cap.data, self.e
        result = (_t(dd.root_link_pos_w)[e].numpy().tobytes() == k[9]
                  and _t(dd.root_link_quat_w)[e].numpy().tobytes() == k[10]
                  and _t(sem.parent_asset.data.root_link_quat_w).numpy().tobytes() == k[11])
        if same is not None:
            STATS["raw_compared"] += 1
            STATS["raw_mismatches"] += int(same != result)
        return result

    def _none_set(self, c, i, h) -> bool:
        if h is None:
            return True
        k = c.hv.get(i)
        if k is None or k[0] is not h:
            try:
                k = c.hv[i] = (h, h.numpy())
            except (AttributeError, TypeError, RuntimeError):
                return not bool(h.any())
        return not (k[1].item() if k[1].size == 1 else k[1].any())

    def _begin(self, c, n) -> bool:
        """After a step the build's skip answered 'idle' at physics step n: may this cap's reads be owed from now on?"""
        sem, ch, memo = c.sem, c.ch, c.memo
        from .session import CapHand

        try:
            if c.dead or n is None or ch._n != n or ch.closed or ch._g is None or ch._in is None or not ch._raw or ch._raw[0] is None:
                return False
            if getattr(getattr(sem._ee, "data", None), "ch", None) is not ch or getattr(getattr(sem._robot, "data", None), "ch", None) is not ch:
                return False
            seat = memo.get("seat")
            if not memo.get("plain") or seat is None or memo.get("gas") is None or memo.get("wk") is None or not memo.get("tr_ok"):
                return False
            names = self._entry(n, ch)
            if names is None or c.name in names:
                return False
            r2, hands = CapHand.NEAR_M ** 2, self.log[n]
            for h in hands["hands", None]:
                dv = hands["grasp_w", h] - ch._g
                if not float(dv @ dv) >= r2:                # near a hand: read at every physics step anyway (idle_update)
                    return False
            e, dd = self.e, sem._cap.data
            P, Q, cq = _t(dd.root_link_pos_w)[e], _t(dd.root_link_quat_w)[e], _t(sem.parent_asset.data.root_link_quat_w)
            if P.tolist() != ch._raw[0][0] or Q.tolist() != ch._raw[0][1]:
                return False                                # moved since this step's hand read
            import torch

            if not torch.equal(seat[0], cq):
                return False
            d = sem.__dict__
            c.k = (sem._ee, sem._robot, sem._grip_ids, CapHand.NEAR_M, d.get("_write_cap"), d.get("_thread_reaction"), memo["gas"],
                   memo["wk"], seat, P.numpy().tobytes(), Q.numpy().tobytes(), cq.numpy().tobytes(), sem._seat_rot)
            if memo.get("wc_of") is not c.k[4] or memo.get("tr_of") is not c.k[5] or memo.get("chain_of") is not c.inner:
                return False
            c.hv = {}
            return self._state(c)
        except (AttributeError, TypeError, ValueError, RuntimeError, IndexError, KeyError) as exc:
            c.dead = True
            _note(f"{c.name}: not deferred ({type(exc).__name__}: {exc})")
            return False

    # ---- the owed reads, made
    def _replay(self, ch, owed):
        from .session import CapHand

        live = CapHand._HANDS
        try:
            for n in owed:
                CapHand._HANDS = self.log[n]
                ch._read(n, kept=ch._in)
        finally:
            CapHand._HANDS = live
        STATS["replayed"] += len(owed)

    def _idle_values(self, c, ch, store=True):
        """What the build's cap_idle works out for this cap's hand as read last (its lines on the same stand-in rows): closed, yaw."""
        import torch

        sem, memo = c.sem, c.memo
        ee_q = sem._ee.data._rows(list(ch.quat()), [0.0, 0.0, 0.0, 1.0]).unsqueeze(1)[:, 0, :].to(torch.float32)
        closed = sem._robot.data._rows([ch.width], [type(ch).OPEN_W])[:, sem._grip_ids].to(torch.float32).sum(-1) < sem.cfg.gripper_closed_m
        seat = c.k[8]
        axis, ref = seat[2], seat[3]
        ym = memo.get("yaw")
        if ym is not None and ym[1] is axis and torch.equal(ee_q, ym[0]):
            yaw = ym[2].clone()
        else:
            yaw = sem._yaw_about(ee_q, axis, ref)
            if store and memo.get("plain") and memo.get("seat") is not None and memo["seat"][2] is axis:
                memo["yaw"] = (ee_q.clone(), axis, yaw.clone())
        return closed, yaw

    def flush(self, ch):
        """CapHand.update() of a cap with owed reads (and every wake here): they are made, and the lab's fields set as its skip
        would have left them after the last one."""
        c = ch._dc
        if self.shadow:
            if c.twin is not None and not c.busy:           # a read outside the rule's step (a hand came near): the copy wakes
                n = ch.step_fn()
                if n is None or n != ch._n:                 # (update() at the step already read returns at once: no read)
                    self._wake_shadow(c)
            return
        owed, ch._owed = ch._owed, _not_owing()
        if not c.on:
            return
        c.on = False
        self.owing -= 1
        STATS["woken"] += 1
        if owed:
            self._replay(ch, owed)
            closed, yaw = self._idle_values(c, ch)
            if bool(closed.any()):
                _miss("closed after owed reads", c.name)    # cannot be: no hand's grip named it at any owed step
            self.RS["_settle"](c.sem, closed, yaw)
        if not self.owing:
            self.log.clear()
            self.at = None

    # ---- the cap's step
    def _turn(self, c):
        S = self.RS["STATS"]
        n = getattr(self.proxy, "n", None)
        ch = c.ch
        if c.on:
            if n is not None and self._still(c, n):
                owed = ch._owed
                if n != (owed[-1] if owed else ch._n):      # the rule asked twice in one physics step: one read, as before
                    owed.append(n)
                S["cap_calls"] += 1
                S["cap_skipped"] += 1
                STATS["deferred"] += 1
                return None
            self.flush(ch)
        k0 = S["cap_skipped"]
        out = c.prev()
        if S["cap_skipped"] == k0 + 1 and not c.dead:
            if self._begin(c, n):
                c.on, ch._owed = True, []
                self.owing += 1
                STATS["started"] += 1
            else:
                STATS["refused"] += 1
        return out

    # ---- proof mode: the code before is kept; the deferral runs on a copy of the hand reader
    def _twin(self, ch):
        tw = copy.copy(ch)
        tw._h = {h: {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()} for h, st in ch._h.items()}
        tw._activity = tw._cell = tw._defer = tw._dc = None
        tw._owed = []
        return tw

    def _compare(self, c, settled=True):
        tw, ch, sem = c.twin, c.ch, c.sem
        owed, tw._owed = tw._owed, []
        if owed:
            self._replay(tw, owed)
        STATS["compared"] += 1
        if _snap(tw) != _snap(ch):
            _miss("hand reader after owed reads", c.name)
            return
        if settled and owed:
            closed, yaw = self._idle_values(c, tw, store=False)
            g = sem._grip
            if (_bits(closed) != _bits(sem._was_closed) or _bits(yaw) != _bits(sem._last_yaw) or bool(g.any())
                    or sem.held is not g or sem._last_held is not g):
                _miss("values stored after owed reads", c.name)

    def _wake_shadow(self, c):
        self._compare(c, settled=False)
        c.twin = None
        c.ch._owed = _not_owing()
        self.owing -= 1
        STATS["woken"] += 1
        if not self.owing:
            self.log.clear()
            self.at = None

    def _turn_shadow(self, c):
        S = self.RS["STATS"]
        n = getattr(self.proxy, "n", None)
        ch = c.ch
        still = False
        if c.twin is not None:
            still = n is not None and self._still(c, n)
            if not still:
                self._wake_shadow(c)
        k0 = S["cap_skipped"]
        c.busy = True
        try:
            out = c.prev()
        finally:
            c.busy = False
        idle = S["cap_skipped"] == k0 + 1
        if still:
            tw = c.twin
            STATS["deferred"] += 1
            if n != (tw._owed[-1] if tw._owed else tw._n):
                tw._owed.append(n)
            if not idle:
                _miss("the lab's skip did not answer idle", c.name)
                STATS["compared"] += 1
                c.twin, ch._owed = None, _not_owing()
                self.owing -= 1
                return out
            c.due -= 1
            if c.due <= 0:
                self._compare(c)
                c.due = 1 + (STATS["compared"] * 5 + len(self.caps)) % 8
            if not self._state(c):                          # the lab's skip stores new tensors at every step: followed
                _miss("idle state after the lab's skip", c.name)
        elif idle and not c.dead and c.twin is None:
            if self._begin(c, n):
                c.twin, ch._owed, c.due = self._twin(ch), _SHADOW, 1
                self.owing += 1
                STATS["started"] += 1
            else:
                STATS["refused"] += 1
        return out


_MISSING = object()
