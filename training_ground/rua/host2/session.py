"""TwoHandSession: one step episode of a two-handed body in the lab scene.

The bookkeeping, the read-outs, the skill packs' scene set-up and judges, the collateral rule and the clean-up are the body-neutral
episode's (rua/episode.py EpisodeBase, 12-19: extracted from the parked Franka session); the physics of every primitive is the body's own session (rua/bodies/<body>/
session.py) stepping the lab env through scene.SimProxy.  Actions are validated by the two-handed contract against the body's Spec.

FRANKA_ASSUMPTIONS lists every place where a rule of the scene or of the RUA read-outs assumes the Franka, and how it is bridged here
(a small adapter on THIS episode's executor / tracker / watch; the scene's rule itself is unchanged).
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

from rua.bodies._twohand import contract as TC
from rua.bodies._twohand.picture_keep import calculates
from rua.isaac import checks as CH
from rua.episode import EpisodeBase, EpisodeOver, abstention

from . import scene as SC

FRANKA_ASSUMPTIONS = {
    "executor.held(obj) / where() / holding()": "held = the Franka's GraspAttach (a symbolic attach of the item to the Franka hand) "
        "and its finger joints. Bridged: this episode's executor answers held(obj) True when the body's hand holds obj by "
        "contact (the body's own hold rule, adapter.holding: the hold the state's 'holding' names); the item is "
        "never attached. pick / place / collateral / tool rules read where() and so see the body's hold.",
    "executor._finger_width()": "the Franka finger joints. Bridged: the opening of the body's hand nearest the step's item.",
    "PressWatch end point (gestures.GestureRunner.fingertip_end)": "the Franka's closed fingertips (ee_frame + finger length). "
        "Bridged: the watch's end_fn returns the body's pressing fingertip (the hand / finger of the last press action; before any "
        "press, of the hand nearest the key).",
    "gestures panel_touch sensors (zone keys)": "ContactSensors filtered to the Franka finger bodies (GestureRunner.finger_contacts). "
        "Bridged: finger_contacts of the episode's runner reads, per panel_touch sensor of the instrument, a PhysX contact view of the "
        "sensor's link filtered to the body's finger links (same keys, force_n per finger link, force_w).",
    "checks.CollatTracker._hand_points (SYNC collateral)": "the Franka's hand / finger / wrist links. Bridged: the body's hand, wrist "
        "and finger links.",
    "the Franka session's tcp_world / closed_cmd in the read-out context": "the Franka TCP and gripper command. Bridged: the grasp point of the "
        "body's hand nearest the step's item; closed = that hand's last shape command was a closing one.",
    "observe.robot_state / camera_geometry / pose_packet": "Franka state, wrist camera on panda_hand. Bridged: the body's own state; "
        "cameras: none served (the host never renders).",
    "executor robot spot (stations.Spot.base_pose)": "the Franka base on the bench top at the front line. Bridged: the body stands on "
        "the floor in front of the same front line at the Franka's u (scene.swap_in); base moves along the same line (u along -y).",
    "executor.station (base judge)": "set by the Franka's base verb. Bridged: a base action of the body that ends 'reached' sets the "
        "executor's station to the station it reached.",
    "observe.T_world_base (the 'action frame' of the step facts, clearance and truth)": "the Franka's root pose (parked off the "
        "floor on host2). Bridged (12-19): while this episode's facts() / truth() run, it answers the body's own action frame "
        "(from the adapter's to_action), so their points and directions are in the frame the body's manual states.",
    "step facts / success rules worded for the Franka hand": "TCP, gripper, finger pads, panda_joint7 ... Bridged (12-19): such a "
        "step-fact line or success-rule sentence is not served (host2.manual.body_neutral; facts_withheld.json in the episode folder).",
    "gold replay before the step": "none. host2 starts an episode only at a task's first step (call 1: nothing of the "
        "gold runs before it); a reset of any other step is refused (host.r_reset, FIRST_STEP_ONLY). The scene's Franka is parked off "
        "the floor at the swap.",
    "GraspAttach (the Franka's symbolic hold) during the episode": "Bridged (12-19, bridges1 U1a): switched off for the whole episode on "
        "a two-handed body (scene.ga_off: no hold of the Franka is kept or started; restored at the end) - held() is the body's contact "
        "hold only.",
    "an item in the Franka's hand at the step's start": "does not occur - episodes start at a task's first step, before "
        "any gold call (the hand-over at reset of bridges1 U1b is parked in _parked/franka_panda_2f).",
    "SlotAttach release (item in an instrument slot / seat / stand)": "the Franka's GraspAttach hold. Bridged (bridges1 U4): also "
        "released when a hand of the body grips the item (the body's own grip rule, adapter.gripped).",
    "executor.hold (the decapping clamp's waits)": "the env stepped with the Franka's hold action. Bridged (bridges1 U10): the body "
        "holds every target through its own controller for the same env steps.",
    "truth container / clearance skip / base read-out fields": "the Franka session by class name; the Franka prim; the Franka's spot. Bridged "
        "(bridges1 U13-U15): the verb's container passed; the body's links skipped; u_m / v_m of the body, spot / z_m not served.",
    "ScrewCap grip and counted turn (uncap / recap) and the cap carry": "the Franka's ee frame target pose and its two finger joints "
        "(caps.ScrewCap._ee / _robot / _grip_ids; cap_hold, clamps and the uncap read-out read the same). Bridged (bridges2 U2/U17): per "
        "ScrewCap, for this episode, CapHand answers them from the body (HandBody only): the hand whose grasp point is nearest the cap's "
        "grasp point (kept while its grip is on), its grasp point as the frame's position, a frame that turns about the container's "
        "axis by exactly that hand's turn_angle about the axis (and otherwise moves with the hand), and 'fingers shut' while the body's "
        "own grip rule (gripped) names the cap, 'open' otherwise. The lab's cap rule, its window, thresholds and counts are unchanged; "
        "its own carry (cap_hold) then carries a freed cap with that hand. The cap gate (grip_force, U3) needs nothing more: with "
        "GraspAttach off (U1a) it reduces to the container's GraspAttach hold, never on.",
    "PanelInput virtual keys (chemsim/panel_ui.py: ee_frame_robot tip in the key zone + panel_touch finger contact)": "the Franka's "
        "ee frame and its finger bodies. Bridged (bridges3, host2/panel_bridge.py): per PanelInput with virtual keys, for the episode, "
        "the frame is a stand-in put on each pressing tip of the body in turn (fingertip_w of every hand x spec.fingertips; a held "
        "press tool's tip) and the rule's own _zone_pressed runs per tip; a filtered panel_touch sensor is read as a contact view of its "
        "link filtered to the body's finger links (+ held press tool). Zone, margin, threshold, timing unchanged. NOTE (live 12-21): "
        "the lab build pt1214_c16d_balfront_s1 attaches NO PanelInput to any instrument (0 found at every step), so on _s1 this "
        "bridge installs on nothing; instrument state follows the gold's held call at /rua/next, never a key press (checks/bridges3).",
    "PressWatch end point with a held press tool": "Bridged (bridges2 U9): the press tool's tip when a hand of the body holds a press "
        "tool (EpisodeBase._tool_end_w: the tool's own pose + the catalogue tip, held = the bridged held()); else the fingertip.",
}

_MISSING = object()
SAMPLE_EVERY_ENV_STEPS = 1        # the press watch / tool / tracker sample every env step of the body (watch.period set to match)
CLOSED_BELOW = 0.0                # a hand command counts as closed when its value is below this (contract: +1 open .. -1 closed)


HOLLOW_M = 0.080           # how far a container's wall can be from a point inside it (the widest thing a hand holds: 140 mm across)
AT_GRIP_M = 0.025          # how near a thing is to a hand's grip point to count as "at" it (45 mm until 12-22 18:43: "power" asked for 35 mm over a vial closed on nothing)


def _TURNED() -> tuple:
    """HOST2_RARE_SAYS=1 (default 0): a wheel and a knob too: a hand that opens or comes back turns them back, and nothing said so (8 of 28 such losses in run3 without any turn call)."""
    return ("valve", "regulator") if os.environ.get("HOST2_RARE_SAYS", "0") == "1" else ()


def _at_goal() -> bool:
    """HOST2_ROOM_AT_GOAL=1 (0 = as before): what is said about the room and the reach at a goal is said of the place that was asked for, whatever shape the hand has.  A hand in the
    shape a press leaves it in (point), or set joint by joint, is sent by its own point; the answer took it for a pinching hand's and looked 72 mm beside the place: at an oven door 12 deg open 33 of
    the 78 moves to its edge were told that no shape stands clear there, beside a [target] line that names the one that does."""
    return os.environ.get("HOST2_ROOM_AT_GOAL", "0") == "1"


class TwoHandSession(EpisodeBase):
    def __init__(self, inner, *, step_task, split, episode_dir, queue, adapter, body_ses, proxy, station, ga_saved=None):
        self.ga_saved = ga_saved          # bridges1 U1a: every GraspAttach switched off by host.swap_in (scene.ga_off); restored in _unbridge
        self.inner = inner
        self.step = dict(step_task or {})
        self.split = split
        self.dir = episode_dir
        os.makedirs(self.dir, exist_ok=True)
        self.q = queue
        self.cam_px = (0, 0)
        self.sa = None
        self.grip = 0.0
        self.part_w = None
        self.closed_cmd = None
        self.n_prims = 0
        self.counts = {}
        self.env_steps = 0
        self.sim_s = 0.0
        self.wall_prims = 0.0
        self.t_first = None
        self.log = []
        self.over = None
        self.final = None
        self.ctx = {}
        self.watch = None
        self.ik_mode = None
        self.ik_off = None
        from rua import api as A

        self.max_prims, self.wall_s = A.episode_caps(None)
        self._cleaned = False
        self._mirror_rel = []
        self._ga_suspended = None
        self.ad, self.bs, self.proxy, self.station = adapter, body_ses, proxy, station
        from . import fastpaths as _FP

        _FP.body_settings(body_ses)                        # a body's own contact memo follows the host's speed setting
        self.spec = adapter.spec
        self.press_hand = None            # (hand, finger) of the last press action
        self.shape_cmd = {h: None for h in adapter.hands(body_ses)}
        self.hand_told = {}                                          # HOST2_NOT_OPENED: hand -> its last order of the fingers in this step, hand or fingers; none: they hold as the step began
        self.cams = {}
        self.bridges = {}
        self._contact_paths = {} if _FP.setting("idle_batch") == "1" else None
        proxy.on_env_step = self._on_env_step
        try:
            self._main(self._start)
        except BaseException:
            self._cleanup()
            raise

    # ---------------------------------------------------------------- set-up
    def _start(self):
        inner = self.inner
        self._bridge_executor()
        self.ad.set_contact_namer(self.bs, self._key_of_path)   # the body's contact stops name objects by their scene keys
        cls = self.step.get("verb_class")
        cid = self.step.get("container")
        plan = self.step.get("plan") or {}
        if cid is None and plan.get("container"):
            cid = plan.get("container")
        own = CH.scene_name(inner, cid) if cid else None
        if own is not None and own not in inner.env.scene.keys():
            own = None
        self.own = own
        ctx = {"container": cid, "plan": plan, "gesture": self.step.get("gesture"), "instrument": self.step.get("instrument")}
        from . import held_loss as _HL
        if _HL.on():                                       # what already falls beside a hand comes to rest before the lab writes down how things stand
            try:
                ctx["stood_first"] = _HL.before(self)
            except Exception as exc:  # noqa: BLE001 - then the baseline as before
                ctx["stood_first"] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
        ctx["collateral"] = CH.snapshot(inner, skip=[own, f"{own}_cap"] if own else [])
        tr = inner.__dict__.get("_sync_collat")
        if tr is not None:
            tr._hand_points = self._hand_points_env          # FRANKA_ASSUMPTIONS: CollatTracker._hand_points
            self.bridges["collateral_tracker"] = True
        if own:
            ctx["pre_pos"] = {own: [float(c) for c in inner.pose(own)[0]]}
        args = [str(x) for x in (self.step.get("args") or [])]
        from rua import skills as SK

        SK.begin(cls, self, ctx, cid, own, plan, args)
        from . import asked as _ASK

        self.bs.asked = lambda: _ASK.parts(self)                # what a hand may push aside on its way is what this step asks to be moved
        if self.watch is not None:
            if getattr(self.watch, "runner", None) is not None:  # bridges1 U5: only the press watch has a panel runner (pour / swirl: none)
                self._bridge_panel_touch(self.watch.runner)
                self.watch.end_fn = self._press_end_env         # FRANKA_ASSUMPTIONS: PressWatch end point
                self.bridges["press_end"] = True
            self.watch.period = SAMPLE_EVERY_ENV_STEPS          # dwell = samples x period x env dt
        self.ctx = ctx
        from . import let_fall as _LF
        _LF.see(self)                                               # HOST2_LET_FALL: the first place, also on a host without the training signal
        self._reward_at("start")

    reward_hook = None                # 12-22 (rua/host2/reward_route.py): fn(what, session, read-out), the training signal's own moments

    def _reward_at(self, what, readout=None):
        """The verb's start (what the training signal measures distances from) and its verdict (read while the body's bridges are still
        on).  Read only; a failure is recorded and never reaches the verb."""
        f = type(self).reward_hook
        if f is None:
            return
        try:
            f(what, self, readout)
        except Exception as exc:  # noqa: BLE001
            self.reward_error = f"{what}: {type(exc).__name__}: {exc}"[:300]

    def _bridge_executor(self):
        inner, ad, bs = self.inner, self.ad, self.bs
        orig_held = type(inner).held

        def held(obj, _inner=inner):
            if any(ad.holding(bs, s) == obj for s in ad.hands(bs)):
                return True
            # bridges2 U12: a hand tool (the scene's tool_list: on a dock / stand) counts as held while a hand grips it by the body's
            # own grip rule (adapter.gripped) - the Franka rule's counterpart (GraspAttach: closed at the grasp point, no 'off its
            # support' test), so the dock rule (_dock_hook: undocked while held) lets a docked tool go to the hand that grips it
            if obj in (getattr(_inner, "tool_list", None) or ()) and obj in self._body_grips():
                return True
            return orig_held(_inner, obj)

        def finger_width(_inner=inner):
            return round(ad.opening(bs, self._hand_near()), 4)

        inner.held = held
        inner.hand_grips = self._body_grips          # 12-22: "out of the hand" at a step's end = neither held nor gripped (rua/skills/_in_hand.py)
        inner._finger_width = finger_width
        self._bridge_stand()
        self.bridges.update(held=True, finger_width=True, graspattach_off=len(getattr(self, "ga_saved", None) or []))
        self._bridge_hold()
        self._bridge_slots()
        self._bridge_caps()
        self._bridge_panel_input()

    TOOL_OFF_S = float(os.environ.get("HOST2_TOOL_OFF_S", "0.2"))      # 0 = as before: one reading without a grip and the stand had the tool
    TOOL_STILL_M = 0.003                                               # fingers within this of where they gripped have not moved

    def _bridge_stand(self):
        """12-22 (picks): the stand's own rule (_dock_hook) takes back a tool that no hand holds near its place, with a fixed joint.  It looks
        once a lab step; round a shaft the closed fingers' grip reads empty for a single look now and then, and the joint then held the tool
        in the closed hand (203 to 241 N at the lift, 3 of 26 grips).  For that rule alone a tool stays held while the fingers stand where they
        gripped it, for at most TOOL_OFF_S without a grip.  Fingers that opened, or closed on nothing, have let go: the stand decides at once,
        as before.  What held() answers to the verbs and the judges is unchanged.  Restored in _unbridge."""
        inner, ad, bs = self.inner, self.ad, self.bs
        orig, tools = getattr(type(inner), "_dock_hook", None), getattr(inner, "tool_list", None)
        if orig is None or not tools or self.TOOL_OFF_S <= 0:
            return
        last, steps = {}, round(self.TOOL_OFF_S * 120)
        from . import stand_takes as _ST

        def dock_hook(_inner=inner):
            n, held = getattr(self.proxy, "n", 0), _inner.held

            def lately(t):
                if _ST.looks(self):                                 # HOST2_STAND_TAKES: the last finger has just left it
                    last.pop(t, None)
                    return held(t)
                if held(t):
                    hands = [s for s in ad.hands(bs) if t in (ad.gripped(bs, s), ad.holding(bs, s))] or ad.hands(bs)
                    last[t] = n, {s: ad.opening(bs, s) for s in hands}
                    return True
                if t in last:
                    n0, at = last[t]
                    if 0 <= n - n0 < steps and all(abs(ad.opening(bs, s) - w) <= self.TOOL_STILL_M for s, w in at.items()):
                        return True
                    del last[t]
                return False
            _inner.held = lately
            try:
                return orig(_inner)
            finally:
                _inner.held = held

        inner._dock_hook = dock_hook
        self.bridges["stand"] = steps

    def _bridge_panel_input(self):
        """bridges3: the instruments' own virtual-key registration (PanelInput) reads the body's pressing tips and finger
        contact (host2/panel_bridge.py; HandBody only); restored in _unbridge."""
        from . import panel_bridge as _PB

        self._panel_saved = _PB.install_all(self)
        self.bridges["panel_input"] = len(self._panel_saved)

    def _bridge_caps(self):
        """bridges2 U2 / U3 / U17: every ScrewCap of the env reads its grip and turn from a CapHand of this body for the episode
        (module doc of CapHand); restored in _unbridge."""
        from . import activity, scene as _SC

        e = int(getattr(self.inner, "env_index", 0))

        self._cap_saved = []
        mode = activity.mode()
        index = None
        if mode != "off" and CapHand.HAND_MEMO and 0 < CapHand.NEAR_M < math.inf:
            index = activity.CapActivity(CapHand.NEAR_M, shadow=mode == "shadow")
        for sem in _SC.semantics_of(self.inner.env, "ScrewCap"):
            if getattr(sem, "_cap", None) is None:
                continue
            ch = CapHand.for_sem(sem, self.ad, self.bs, self.proxy, e)
            ch._activity = index
            self._cap_saved.append((sem, ch, CapHand.install(sem, ch, e)))
        self.cap_hands = {sem.cfg.cap: ch for sem, ch, _s in self._cap_saved}
        self.bridges["cap_hands"] = len(self._cap_saved)
        from . import own_bottle as _OB

        if _OB.on():
            _OB.install(self.bs, self.inner, [sem for sem, _ch, _s in self._cap_saved], e)      # the hand feels the open bottle whose cap it carries
        from . import turn_to_free as _TF

        if _TF.on():
            _TF.install(self.bs, [sem for sem, _ch, _s in self._cap_saved], e)      # a turn that asks for all a cap still needs ends where its thread lets go
        from . import turn_to_closed as _TC

        if _TC.on():
            _TC.install(self.bs, [sem for sem, _ch, _s in self._cap_saved], e)      # a turn that closes a cap on the vessel in the other hand ends where its thread is closed
        from . import turn_follows as _TD, turn_words as _TWD

        if _TD.on() or os.environ.get(_TWD.KEEPS, "0") == "1":
            _TD.install(self.bs, [sem for sem, _ch, _s in self._cap_saved], e)      # a hand that screws a cap on goes down with it
        from . import stood as _SD

        if os.environ.get(_TWD.KEEPS, "0") == "1":
            _SD.install(self.bs, self.inner, [str(sem.cfg.cap)[:-4] for sem, _ch, _s in self._cap_saved if str(sem.cfg.cap).endswith("_cap")])      # a tube lifted a hair in its rack does not fall
        self.bridges["cap_activity"] = mode if index is not None else "off"
        from . import capdefer

        self.cap_defer = capdefer.install(self, e)      # caps far from both hands: their hand reads are owed, not made (capdefer.py)
        self.bridges["cap_defer"] = self.cap_defer.info() if self.cap_defer is not None else "off"
        from . import cap_two_way as _TW

        self.cap_two_way = _TW.install([(sem, ch) for sem, ch, _s in self._cap_saved], e) if CapHand.TWO_WAY and not CapHand.TRUE_TURN else []      # turned back in the grip = taken back
        from . import cap_thread as _CT

        self.cap_thread = _CT.install(self.inner, [(sem, ch) for sem, ch, _s in self._cap_saved], e) if _CT.counts() or _CT.holds() or _CT.stays() or _CT._RT.on() else []      # counted only from where the cap sits on the thread
        from . import cap_true as _TT

        self.cap_true = _TT.install(self.inner, [(sem, ch) for sem, ch, _s in self._cap_saved], e) if CapHand.TRUE_TURN else []      # a cap going on counts what it turns itself against its container
        from . import neck_cover as _NK

        self.neck_cover = _NK.install(self.inner.env.scene, [sem for sem, _ch, _s in self._cap_saved], e) if _NK.by_state() else []      # (HOST2_NECK_COVER, default 0: nothing): what a closed cap covers of a neck is no collider while the cap is on

    def _bridge_hold(self):
        """bridges1 U10: executor.hold(seconds) - the scene's own wait of the decapping clamp's drive (executor _dclamp_wait / _close /
        _open, run by _clamp_auto and _dclamp_arm_done) - steps the env with the Franka's hold action.  For this episode it holds the
        body instead: the same number of env steps (int(seconds / env dt), as executor.hold counts), each one env step of physics through
        scene.SimProxy with every target of the body held (adapter.hold), so the body's controller runs while the clamp moves."""
        inner, ad, bs, proxy = self.inner, self.ad, self.bs, self.proxy

        def hold(seconds, _inner=inner):
            n_env = max(1, int(float(seconds) / float(getattr(_inner, "dt", proxy.dec * float(ad.physics_dt)))))
            ad.hold(bs, n_env * int(proxy.dec))

        inner.hold = hold
        self.bridges["clamp_hold"] = True

    def _body_grips(self) -> set:
        """The scene names the body's hands grip now (the body's own grip rule, adapter.gripped), cached per physics step."""
        k = getattr(self.proxy, "n", None)
        c = getattr(self, "_grips_cache", None)
        if c is not None and c[0] == k:
            return c[1]
        g = set()
        for s in self.ad.hands(self.bs):
            try:
                o = self.ad.gripped(self.bs, s)
            except Exception:  # noqa: BLE001
                o = None
            if o:
                g.add(o)
        from . import tongs_hinge as _TH

        if _TH.STATE["bodies"]:                          # (HOST2_TONGS_HINGE; empty without a pair of tongs in the room): a pair is one thing in two bodies,
            try:                                         # gripped when the thumb and one more finger press on it, whichever half each is on
                g |= _TH.grips_of(self.ad, self.bs)
            except Exception:  # noqa: BLE001
                pass
        self._grips_cache = (k, g)
        return g

    def _bridge_slots(self):
        """bridges1 U4: SlotAttach (an item attached to an instrument slot / seat / stand) lets its item go only when the Franka's
        GraspAttach holds it (attachments.py SlotAttach._held, grasp_hold_only).  Per SlotAttach instance for this episode: _held() is
        the scene's own answer OR 'a hand of the body grips the item' (adapter.gripped: the body's own grip rule - the
        Franka rule's counterpart, which also asked no 'off its support': closed at the grasp point).  Restored in _unbridge."""
        from . import activity, ice_hold, seat_lift, scene as _SC

        e = int(getattr(self.inner, "env_index", 0))

        self._slot_saved = []
        active = lifts = 0
        for sa in _SC.semantics_of(self.inner.env, "SlotAttach"):
            names = list(getattr(sa, "object_names", []) or [])
            if not names:
                continue
            ice_hold.install(sa)                                 # (HOST2_ICE_HOLD; nothing at 0)
            orig = sa._held
            had = sa.__dict__.get("_held", _MISSING)

            schedule = activity.slot_bridge(sa, orig)
            active += int(schedule is not None)
            lift = seat_lift.hook(self, sa, names, e)            # (HOST2_SEAT_LIFT; None at 0)
            lift = ice_hold.hook(self, sa, names, e, lift)       # (HOST2_ICE_HOLD; lift as it is at 0)
            lifts += int(lift is not None)

            def _held(_orig=orig, _names=names, _activity=schedule, _lift=lift):
                h = _activity.held(_orig) if _activity is not None else _orig()
                g = self._body_grips()
                if g:
                    h = h.clone()
                    for i, nm in enumerate(_names):
                        if nm in g and i < h.shape[1]:
                            h[e, i] = True
                if _lift is not None:
                    h = _lift(h, g)
                if _activity is not None:
                    _activity.schedule(h)
                return h

            sa._held = _held
            self._slot_saved.append((sa, had))
        self.bridges["slot_release"] = len(self._slot_saved)
        self.bridges["slot_activity"] = active
        if lifts:
            self.bridges["seat_lift"] = lifts

    def _unbridge(self):
        for k in ("held", "hand_grips", "_finger_width", "hold", "_dock_hook"):
            self.inner.__dict__.pop(k, None)
        for sa, had in getattr(self, "_slot_saved", []) or []:          # bridges1 U4
            if had is _MISSING:
                sa.__dict__.pop("_held", None)
            else:
                sa._held = had
        self._slot_saved = []
        if getattr(self, "neck_cover", None):
            from . import neck_cover as _NK

            _NK.uninstall(self.neck_cover)
            self.neck_cover = []
        if getattr(self, "cap_true", None):
            from . import cap_true as _TT

            _TT.uninstall(self.cap_true)
            self.cap_true = []
        if getattr(self, "cap_thread", None):
            from . import cap_thread as _CT

            _CT.uninstall(self.cap_thread)
            self.cap_thread = []
        if getattr(self, "cap_two_way", None):
            from . import cap_two_way as _TW

            _TW.uninstall(self.cap_two_way)
            self.cap_two_way = []
        if getattr(self, "cap_defer", None) is not None:                   # before the stand-ins go: the caps' steps as they were
            self.cap_defer.uninstall()
            self.cap_defer = None
        from . import own_bottle as _OB, stood as _SD, turn_follows as _TD, turn_to_closed as _TC, turn_to_free as _TF

        _TC.uninstall(self.bs)
        _SD.uninstall(self.bs)
        _TD.uninstall(self.bs)
        _OB.uninstall(self.bs)
        _TF.uninstall(self.bs)
        for sem, _ch, saved in getattr(self, "_cap_saved", []) or []:     # bridges2 U2
            CapHand.uninstall(sem, saved, int(getattr(self.inner, "env_index", 0)))
            _ch._activity = _ch._cell = None  # release the shared index and its cap readers at the verb boundary
        self._cap_saved = []
        if getattr(self, "ga_saved", None):                                 # bridges1 U1a
            from . import scene as _SC

            _SC.ga_restore(self.ga_saved)
            self.ga_saved = None
        if self.ad.contact_namer(self.bs) == self._key_of_path:
            self.ad.set_contact_namer(self.bs, None)
        r = getattr(self, "_panel_runner", None)
        if r is not None:
            r.__dict__.pop("finger_contacts", None)
        if getattr(self, "_panel_saved", None):                            # bridges3
            from . import panel_bridge as _PB

            _PB.uninstall_all(self._panel_saved, self)
            self._panel_saved = []

    def _bridge_panel_touch(self, runner):
        """FRANKA_ASSUMPTIONS: panel_touch sensors.  runner.finger_contacts(iid) answered from the body's finger links: per panel_touch
        sensor of that instrument, a contact view of the sensor's link filtered to the body's finger links (made once per sensor)."""
        import torch
        from isaaclab_physx.physics import PhysxManager

        fingers = self.ad.finger_link_paths(self.bs)
        views = {}
        e = int(getattr(self.inner, "env_index", 0))

        def finger_contacts(iid, _r=runner):
            out = {}
            try:
                for name, sen in (getattr(_r.env.scene, "sensors", {}) or {}).items():
                    if "panel_touch" not in name or iid not in name:
                        continue
                    if name not in views:
                        link = sen.cfg.prim_path.replace("env_.*", f"env_{e}")
                        views[name] = PhysxManager.get_physics_sim_view().create_rigid_contact_view([link], filter_patterns=[fingers])
                    fm = views[name].get_contact_force_matrix(self.ad.physics_dt)
                    fm = np.asarray(fm.torch if hasattr(fm, "torch") else fm, float).reshape(-1, 3)
                    out[name] = {"force_n": [round(float(np.linalg.norm(v)), 3) for v in fm], "force_w": [[round(float(c), 3) for c in v] for v in fm],
                                 "source": "host2: body finger links"}
            except Exception as exc:  # noqa: BLE001
                out["_error"] = f"{type(exc).__name__}: {exc}"
            return out
        del torch
        runner.finger_contacts = finger_contacts
        self._panel_runner = runner
        self.bridges["panel_touch"] = len(fingers)

    # ---------------------------------------------------------------- frames
    def _o0(self):
        return np.array(SC.env_origin(self.inner))

    def _hand_points_env(self):
        o0 = self._o0()
        return [list(map(float, p - o0)) for p in self.ad.hand_points_w(self.bs)]

    def _hand_near(self, pt_env=None):
        if pt_env is None and self.own:
            pt_env = np.array([float(c) for c in self.inner.pose(self.own)[0]])
        if pt_env is None:
            return self.ad.default_hand
        o0 = self._o0()
        d = {s: float(np.linalg.norm(self.ad.grasp_w(self.bs, s) - o0 - pt_env)) for s in self.ad.hands(self.bs)}
        return min(d, key=d.get)

    def _press_end_env(self):
        """The press watch's end point (env frame): the tip of a press tool a hand of the body holds (bridges2 U9: the scene's own
        EpisodeBase._tool_end_w - the tool's pose and its catalogue tip, 'held' = the bridged held()), else the pressing fingertip."""
        t = EpisodeBase._tool_end_w(self)
        if t is not None:
            return t
        if self.press_hand is not None:
            hand, finger = self.press_hand
        else:
            key_pt = None
            try:
                gp = self.watch.plan(self.watch.key)
                key_pt = np.array(gp.meta.get("point_w"), float)
            except Exception:  # noqa: BLE001
                pass
            hand, finger = self._hand_near(key_pt), self.spec.fingertips[0]
        return tuple(float(c) for c in (self.ad.fingertip_w(self.bs, hand, finger) - self._o0()))

    def _tool_end_w(self):
        return self._press_end_env()

    # ---------------------------------------------------------------- stepping hooks
    def _on_env_step(self, k):
        self.env_steps += 1
        if self._peak_on:                                       # the strongest contact of the body with anything but the floor
            try:
                for h in self._hits(top=4, skip_floor=True):
                    if h["force_n"] > (self._peak[0]["force_n"] if self._peak else 0.0):
                        self._peak = [dict(h, sim_s=round(self.sim_s, 3))]
            except Exception:  # noqa: BLE001
                pass
        self.sim_s += float(self.proxy.dec) * float(self.ad.physics_dt)
        if k % SAMPLE_EVERY_ENV_STEPS == 0:
            for w in (self.watch, getattr(self, "tooluse", None), getattr(self, "boat", None), getattr(self, "tongs", None),
                      getattr(self, "door_latch", None), getattr(self, "plug", None), getattr(self, "spill_watch", None), getattr(self, "hold_watch", None), getattr(self, "loss_felt", None)):     # plug = the tube ends' judge (room/plug2.py)
                if w is not None:
                    w.sample()

    # ---------------------------------------------------------------- state
    def _state_now(self) -> dict:
        st = self.ad.observe(self.bs)
        st.update({"body": self.ad.name, "instruction": self.step.get("instruction"), "verb_class": self.step.get("verb_class"),
                   "controls": list(TC.CONTROLS), "remaining_steps": max(0, self.max_prims - self.n_prims), "max_primitives": self.max_prims,
                   "wall_cap_s": self.wall_s, "wall_used_s": round(self.wall_prims, 1), "over": self.over, "env_step": self.env_steps,
                   "sim_s": round(self.sim_s, 3), "physics_dt_s": float(self.ad.physics_dt)})
        fixed = self._between() if self.step.get("verb_class") in ("door", "valve", "regulator") else {}
        for s, v in (st.get("hands") or {}).items():                  # 12-22: what stands where this hand's digits close (None: nothing)
            if isinstance(v, dict) and fixed.get(s) and not v.get("holding"):      # a door's bar, a knob: nothing it carries, but not nothing either
                v.update(fixed[s])                                     # {"between": thing}, or {"one_side": ["thumb" | "fingers", thing]}
            if isinstance(v, dict):
                if "gripped" not in v:                                 # a body whose observation leaves it out: a cap between its digits, still on its bottle, read "holding nothing"
                    v["gripped"] = self.ad.gripped(self.bs, s)
                if v["gripped"] and not v.get("holding"):              # HOST2_ONE_WORD: how much of its weight the robot carries
                    from . import one_word as _OW
                    if (w_ := _OW.share(self, v["gripped"])) is not None:
                        v["grip_share"] = w_
                if not v.get("holding") and not v["gripped"]:
                    from . import cap_and_glass as _CG                 # HOST2_CAP_AND_GLASS: its thumb on the bottle, its fingers on the bottle's own cap
                    v.update(_CG.each_on(self, s))
                if v.get("holding"):
                    from . import below_it as _BI                      # HOST2_BELOW_IT: what lies under it and how far down
                    if _BI.on() and (b_ := _BI.of(self, v["holding"])):
                        v["below"] = b_
                v["at_grip"] = v.get("holding") or v["gripped"] or self._at_grip(s, v)
                v["at_grip_of"] = {} if v.get("holding") or v["gripped"] else self._at_grip_of(s, v)
                from . import near_it as _NI                           # HOST2_NEAR_SAID: the loose things within 30 mm of this hand or of what it holds
                if n_ := _NI.of(self, s, v):
                    v["near_said"] = n_
        if getattr(self, "plug", None) is not None and hasattr(self.plug, "pressed") and os.environ.get("HOST2_TUBE_HELD", "0") == "1":      # room/plug2.py pressed
            for s, v in (st.get("hands") or {}).items():
                no = self.plug.pressed(s, v.get("holding") or v.get("gripped"), v.get("opening_m")) if isinstance(v, dict) else None
                if no:
                    v.update(holding=None, gripped=no["thing"], pressed=no)
        if getattr(self, "plug", None) is not None:
            from rua.skills import _rare as _RA                        # HOST2_RARE_SAYS: a tube end the judge has in this hand is in it
            _RA.judge_has(self.plug, st.get("hands"))
        own = self._self_contacts()                                   # 12-22: one arm on the other: nothing said it, a hand stood still 'for no reason'
        for s, v in (st.get("hands") or {}).items() if own is not None else ():
            if isinstance(v, dict):
                v["touches_robot"] = [{"part": c["part"], "on": c["on"], "force_n": round(c["n"], 1)} for c in own if c["hand"] == s and c["n"] >= 0.3]
        return st

    def _between(self) -> dict:
        """{hand: the fixed thing between its thumb and its fingers, or that one side of the hand presses on} (rua/skills/door/facts.py on_hands)."""
        try:
            from rua.skills.door import facts as DF
            return self._in_body_frame(lambda: DF.on_hands(self))
        except Exception:  # noqa: BLE001 - a fact for the state, never the end of a motion
            return {}

    def _at_grip(self, hand, v) -> str | None:
        """12-22: the thing at this hand's grip point, by its name in the scene: a part of it lies within a third of the hand's opening (12 .. 25 mm)
        of that point; the thing the step works on comes first.  None: nothing (a place's marker, the room's benches and the robot do not count)."""
        def point():                                                   # the point the state calls this hand's xyz
            from rua.skills import _facts as AF
            return AF.model_xyz(self, hand)
        return self._near_point(point, float(v.get("opening_m") or 0.0))

    def _at_grip_of(self, hand, v) -> dict:
        """12-22: the same for the other shapes that close, the hand where it is: {shape: thing | None}.  Every shape has its grip point elsewhere (tip and nip some 30 mm
        beside the open hand's): "nip" asked for with the open hand 24 mm over a vial closed on nothing, "tip" with the open hand round a vial closed 24 mm beside it."""
        try:
            from rua.host2 import hand_words as HW
            from rua.skills import _facts as AF
            C, pts, out = AF.closing(self), AF.shape_points(self) or {}, {}
            from . import shape_place as SP
            kept = SP.points(self, hand, v) or {} if SP.on() else {}          # where hand() would bring it
            for s, row in C.low_table().items():
                if s != v.get("shape") or s in kept:
                    p = kept.get(s) or HW.shift(v["xyz"], v["quat_xyzw"], C.of_hand(pts.get(s) or C.grip_from_point(s), hand))
                    out[s] = self._near_point(lambda p=p: p, 1e-3 * row["opens_mm"])
            return out
        except Exception:  # noqa: BLE001 - a body without such a table
            return {}

    def _near_point(self, point, opening_m) -> str | None:
        try:
            from omni.physx import get_physx_scene_query_interface
            at = {}

            def world():
                from rua.isaac import observe as OB
                T = np.asarray(OB.T_world_base(self.inner), float)
                at["env"] = T[:3, :3] @ np.asarray(point(), float) + T[:3, 3]
                return at["env"] + np.asarray(OB.env_origin(self.inner), float)

            def inside(k) -> bool:
                """A container is hollow: from a point in its middle the wall is further off than the radius asked (a 250 ml bottle: 35 mm), so its cylinder is looked at."""
                try:
                    from rua.skills import _facts as AF
                    d = AF.item(self, k)
                    v = at["env"] - d["base"]
                    t = float(v @ d["axis"])
                    return bool(d["r"] > 0.0 and 0.0 <= t <= d["h"] and float(np.linalg.norm(v - t * d["axis"])) <= d["r"])
                except Exception:  # noqa: BLE001 - no container
                    return False
            p, roots, hit = self._in_body_frame(world), list(SC.STATE["spawn"]), []

            def rep(h):
                path = str(h.rigid_body or h.collision)
                k = None if any(path.startswith(r) for r in roots) else self._key_of_path(path)
                if k and not str(k).startswith("pad_") and str(k) not in hit:
                    hit.append(str(k))
                return True
            q, p = get_physx_scene_query_interface(), tuple(float(c) for c in p)
            q.overlap_sphere(min(AT_GRIP_M, max(0.012, opening_m / 3.0)), p, rep, False)
            near = list(hit)
            q.overlap_sphere(HOLLOW_M, p, rep, False)
            near += [k for k in hit if k not in near and inside(k)]
            mine = [k for k in near if any(k in (x, f"{x}_cap") for x in ((self.ctx or {}).get("container"), self.step.get("item"), self.step.get("container")) if x)]
            return (mine or near or [None])[0]
        except Exception:  # noqa: BLE001 - a fact for the state line, never the end of a motion
            return None

    def observe(self) -> dict:
        return self._main(lambda: {"state": self._state_now(), "cameras": {}, "pose_packet": None})

    # ---------------------------------------------------------------- act
    def _act_main(self, a):
        c = a["control"]
        from rua.skills import _tool_words as TW
        tool0 = TW.in_hand(self) if TW.shift_on() else None                   # HOST2_TOOL_SHIFT: how the step's pipette sits in the hand before this call
        if c == "actuate":
            o = self._actuate2(a)
            from . import let_fall as _LF
            _LF.see(self)
            if tool0 and (sh := TW.shifted(tool0, TW.in_hand(self))):
                o["tool_shift"] = sh
            return o
        if c == "press":
            self.press_hand = (a["hand"], a.get("finger") or self.spec.fingertips[0])
        cmd0, told0 = self.shape_cmd.get(a.get("hand")), dict(getattr(self, "hand_told", None) or {})
        order0 = dict(getattr(self, "hand_order", None) or {})
        if c in ("hand", "fingers") and a.get("hand"):
            self.hand_told = {**told0, a["hand"]: c}
            self.hand_order = {**order0, a["hand"]: (a.get("shape"), a.get("value"), order0.get(a["hand"], (0,))[-1] + 1)}      # HOST2_ICE_HOLD that order, and the how-manieth: ice_hold.Told
        if c == "hand":
            self.shape_cmd[a["hand"]] = a.get("value")            # +1 open .. -1 closed until the fingers stop (None: no opening)
        if c == "base" and a.get("v_m") is None:
            a = dict(a, v_m=self.ad.v_default)                     # the body's own standoff in this lab (adapter.v_default = spec.base_v_default_m)
        from . import shape_place as _SP                            # HOST2_SHAPE_KEEPS_PLACE: hand() keeps the place the hand was sent to
        outer = _SP.on() and not self._in_place
        if outer and c == "hand":
            self._in_place = True
            try:
                r = _SP.hand(self, a, self._act_main)
            finally:
                self._in_place = False
            if r is not None:
                if r.get("reason") == "no_room":                     # the fingers stayed: what they were told before holds
                    self.shape_cmd[a["hand"]], self.hand_told, self.hand_order = cmd0, told0, order0
                return r
        v0 = _SP._hand(self, a["hand"]) if outer and c == "move" else None
        self._peak_on, self._peak = True, []
        was = self._item_now()
        from . import held_loss as _HL
        had = _HL.in_hands(self) if _HL.on() or _HL.words_on() else {}
        from . import not_opened as _NO
        wide0 = _NO.before(self, had)                               # (HOST2_NOT_OPENED)
        self.loss_felt = _HL.Felt(self, had) if had and _HL.by_on() else None                    # (HOST2_HELD_LOSS_BY)
        from rua.skills.pour import more as _PM
        to0, lean0 = _PM.receiver(self), _PM.lean_start(self)       # HOST2_POUR_FACTS: where the receiver of a pour stands; how far the vessel leans
        asked_, a = a, _PM.one_grip(self, a)                        # HOST2_POUR_ONE_GRIP: a vessel that is poured from is not let go to be gripped again
        at_lip = _PM.lip_watch(self, a)                             # HOST2_POUR_LIP: None but for a pour's turn
        if at_lip is not None:
            self.bs.lip_watch = at_lip
        from . import left_behind as _LB
        grip0 = _LB.before(self, a)                                 # (HOST2_LEFT_BEHIND)
        from . import free_thing as _FT
        _FT.tell(self, was)                                         # HOST2_THING_FELT: the thing an arm feels before it goes over
        from . import near_things as _NT
        _NT.tell(self)                                              # HOST2_NEAR_FELT: and the vessels that stand round it
        from . import stand_takes as _ST
        _ST.begin(self, a)                                          # (HOST2_STAND_TAKES)
        try:
            r = self.ad.act(self.bs, a)
        finally:
            _ST.end(self)
            self._peak_on, felt, self.loss_felt = False, self.loss_felt, None
            self._felt_last = felt                                    # (HOST2_HELD_MET)
            if at_lip is not None:
                self.bs.lip_watch = None
        o = r["outcome"]
        if o.get("reason") == "liquid_at_lip":
            o["message"] = _PM.at_lip(self)
        if tool0 and c != "hand" and (sh := TW.shifted(tool0, TW.in_hand(self))):
            o["tool_shift"] = sh
        if c == "turn" and _HL.words_on() and had.get(a["hand"]) and _HL.alone(self, had[a["hand"]], a["hand"]):      # HOST2_HELD_WORDS: nothing but this hand carried it
            o["carries"] = had[a["hand"]]
        gone = _HL.left(had, _HL.in_hands(self), a, _HL.grips(self), _HL.shut(self, had)) if had and _HL.on() else {}           # a thing that slipped out of a hand during this call
        from . import let_fall as _LF
        _LF.see(self)                                               # HOST2_LET_FALL: where a carried thing was when the hand last had it
        if gone:
            o["left_hand"] = gone
            if still := _NO.after(self, gone, wide0, o):
                o["not_opened"] = still
            if felt is not None and (by := {n: b for n in gone.values() if (b := felt.before(n))}):
                o["left_by"] = by
            from rua.skills._now import stands_where
            if on_ := {n: w for n in gone.values() if (w := stands_where(self, n))}:             # HOST2_TRUE_WORDS: it was set down, not lost
                o["left_on"] = on_
        _NO.keep(self, gone, o.get("not_opened"), o)                 # (HOST2_NOT_OPENED=2)
        if grip0 and (stays := _LB.after(self, a, grip0)):
            o["left_behind"] = stays
            if (mm := _LB.moved_mm(self, grip0)) is not None:      # (HOST2_LEGS_SAID)
                o["left_mm"] = mm
        now = self._item_now() if was is not None else None
        if now is not None and not (was["held"] and now["held"]):       # 12-22: what this call did to the thing the step works on (step_session.say words it)
            o["item"] = {"name": now["name"], "moved_mm": round(1e3 * float(np.linalg.norm(np.array(now["p"]) - np.array(was["p"]))), 1),
                         "tilt_deg": round(now["tilt"], 1), "tilt0_deg": round(was["tilt"], 1), "held": bool(now["held"] or was["held"])}
        if "item" not in o and (to1 := _PM.moved(self, to0)):
            o["item"] = to1
        if most := _PM.leaned(self, lean0):
            o["leaned"] = most
        if a is not asked_:
            o["leaned"] = dict(o.get("leaned") or {"name": self.ctx["container"]}, one_grip=True)
        key, gone = id((self.ctx or {}).get("collateral")), self._knocked()                       # which other container this call knocked over or shoved to another place (as the judge counts it)
        new, self._knocked_told = [n for n in gone if n not in self._knocked_told.get(key, ())], {key: gone}
        if new:
            o["knocked"] = new
        if self._peak:
            o["hit_peak"] = self._peak[0]                        # the strongest non-floor contact during the primitive (env-step samples)
        if (o.get("status") == "stopped" and o.get("reason") in ("contact", "no_progress")) or o.get("status") == "contact":
            o["hit"] = self._hits(skip_floor=True)
        if c == "base" and o.get("status") == "reached":
            self.inner.station = o.get("station") or a["station"]      # FRANKA_ASSUMPTIONS: executor.station
            self.bridges["station"] = self.inner.station
            if self.inner.station != self.station:
                o["watched"] = self._rewatch(self.inner.station)
        if outer:
            _SP.remember(self, a, o, v0)
        return o

    _in_place = False

    _knocked_told = {}

    def _knocked(self) -> list:
        """The other containers that count as knocked now (rua/isaac/checks.py collateral, the judge's own rule), by name; [] also when it cannot be read."""
        try:
            c = (self.ctx or {}).get("container")
            own = [CH.scene_name(self.inner, c)] if c else []
            return [str(e["container"]) for e in CH.collateral(self.inner, (self.ctx or {}).get("collateral") or {}, own=own + [f"{o}_cap" for o in own if o])]
        except Exception:  # noqa: BLE001 - a fact for the feedback line, never the end of a motion
            return []

    _peak_on, _peak = False, []

    def _item_now(self):
        """{name, p, tilt, held} of the container the open step works on, or None (a step without one)."""
        cid = (self.ctx or {}).get("container") or (self.step or {}).get("container")
        if not cid:
            return None
        try:
            n = CH.scene_name(self.inner, cid)
            p, q = self.inner.pose(n)
            return {"name": cid, "p": [float(c) for c in p], "tilt": float(self.inner.tilt_deg(q)), "held": bool(self.inner.held(n))}
        except Exception:  # noqa: BLE001 - a fact for the feedback line, never the end of a motion
            return None

    def _hits(self, top=6, skip_floor=False):
        """What the body touches now, by name: PhysX's contact report of the last physics step (every body link reports, threshold 0),
        the pairs with one side under the body's root - the body link, the other prim (its scene key when it is one), the force
        (impulse / dt) and the contact point (env frame) and the deepest penetration."""
        try:
            from omni.physx import get_physx_simulation_interface
            from pxr import PhysicsSchemaTools

            heads, data = get_physx_simulation_interface().get_contact_report()
        except Exception as exc:  # noqa: BLE001
            return {"error": repr(exc)[:200]}
        roots = list(SC.STATE["spawn"])
        o0 = SC.env_origin(self.inner)
        key_of = self._key_of_path
        dt = float(self.ad.physics_dt)
        agg = {}
        paths = getattr(self, "_contact_paths", None)

        def path(key):
            if paths is None:
                return str(PhysicsSchemaTools.intToSdfPath(key))
            if key not in paths:
                paths[key] = str(PhysicsSchemaTools.intToSdfPath(key))
            return paths[key]

        for h in heads:
            a0, a1 = path(h.actor0), path(h.actor1)
            in0, in1 = any(a0.startswith(r) for r in roots), any(a1.startswith(r) for r in roots)
            if in0 == in1:
                continue
            link, other = (a0, a1) if in0 else (a1, a0)
            if skip_floor and "solid_floor" in other:
                continue
            ocol = path(h.collider1 if in0 else h.collider0)
            k = (link.rsplit("/", 1)[-1], other)
            e = agg.setdefault(k, {"body_link": k[0], "other": key_of(other) or other.split("/env_0/")[-1], "other_prim": other.split("/env_0/")[-1], "other_collider": ocol.split("/env_0/")[-1],
                                   "impulse": 0.0, "imp_v": [0.0, 0.0, 0.0], "at_env": None, "depth_mm": 0.0})
            sgn = 1.0 if in0 else -1.0                            # 12-22: the impulse as PhysX gives it acts on actor 0 (worldcontact.py)
            for j in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                d = data[j]
                imp = (d.impulse[0] ** 2 + d.impulse[1] ** 2 + d.impulse[2] ** 2) ** 0.5
                e["impulse"] += imp
                e["imp_v"] = [x + sgn * float(d.impulse[i]) for i, x in enumerate(e["imp_v"])]
                e["depth_mm"] = max(e["depth_mm"], -float(d.separation) * 1000)
                if e["at_env"] is None or imp > 0:
                    e["at_env"] = [round(float(d.position[i]) - o0[i], 3) for i in range(3)]
        out = sorted((e for e in agg.values() if e["impulse"] > 0 or not skip_floor), key=lambda e: -e["impulse"])[:top]
        for e in out:
            e["force_n"] = round(e.pop("impulse") / dt, 2)
            e["force_on_body"] = [round(x / dt, 2) for x in e.pop("imp_v")]
            e["depth_mm"] = round(e["depth_mm"], 2)
        return out

    def _key_of_path(self, path):
        """The scene key of the asset a prim path belongs to (None when it is no scene asset) - also given to the body session, so its
        contact stops name objects as the scene does (adapter.set_contact_namer, round 4)."""
        if getattr(self, "_keys_by_path", None) is None:          # scene key of every asset by its root prim path (env 0 of this env index)
            e = int(getattr(self.inner, "env_index", 0))
            kp = {}
            sc = self.inner.env.scene
            frames = set(getattr(sc, "sensors", None) or {})     # 12-22 (eyes): a frame on an instrument's link is no thing one can touch
            for k in sc.keys():
                if k in frames:
                    continue
                try:
                    pp = sc[k].cfg.prim_path
                except Exception:  # noqa: BLE001
                    continue
                if isinstance(pp, str):
                    kp[pp.replace("env_.*", f"env_{e}").replace("{ENV_REGEX_NS}", f"/World/envs/env_{e}")] = k
            for fam in ("articulations", "rigid_objects"):       # 12-22: several entries (frames of a planned pose) share a body's prim: the
                for k, o in (getattr(sc, fam, None) or {}).items():       # body's own key names it, not whichever entry comes last
                    pp = getattr(getattr(o, "cfg", None), "prim_path", None)
                    if isinstance(pp, str):
                        kp[pp.replace("env_.*", f"env_{e}").replace("{ENV_REGEX_NS}", f"/World/envs/env_{e}")] = k
            self._keys_by_path = sorted(kp.items(), key=lambda kv: -len(kv[0]))
        for pp, k in self._keys_by_path:
            if path == pp or path.startswith(pp + "/"):
                return k
        return None

    def _rewatch(self, station):
        """Contact watching follows the body: the movable objects within scene.STATION_BAND_M of the new station's line (plus what a
        hand holds now) become the body's watched objects."""
        st = SC.stations(self.inner)[station]
        objs = SC.objects(self.inner, station_x=st["origin_xy"][0])
        held = {self.ad.holding(self.bs, h) for h in self.ad.hands(self.bs)} - {None}
        if held:
            for n, v in SC.objects(self.inner).items():
                if n in held:
                    objs[n] = v
        r = self.ad.rewatch(self.bs, objs)
        self.station = station
        self.bridges["rewatch"] = {"station": station, "objects": len(objs)}
        return {"station": station, "objects": len(objs), "held_kept": sorted(held), "body": r}

    def _actuate2(self, a):
        """The held tool's plunger / scoop (symbolic by the contract): the scene's own tool rule (rua/isaac/tool_rua.py ToolUse.actuate,
        its work check at the working point), after the body held still ACTUATE_S - as the one-arm body's actuate does."""
        from rua.isaac import tool_rua as TU

        tu = getattr(self, "tooluse", None) or getattr(self, "boat", None) or getattr(self, "tongs", None)
        if tu is None:
            return {"control": "actuate", "status": "refused", "reason": "NO_TOOL_PLAN", "steps": 0,
                    "message": "this step has no tool episode in the scene: nothing was actuated"}
        from rua.skills.pipette import plunger as PL            # HOST2_PLUNGER_HAND: the thumb reaches the plunger from the handle, not from the bare shaft
        no = PL.refusal(self, tu, a)
        if no is not None:
            return no
        n = max(1, int(round(TU.ACTUATE_S / float(self.ad.physics_dt))))
        motion = getattr(self.ad, "actuate_motion", None)       # the body's hand during the actuate (bodies.HandBody.actuate_motion);
        if getattr(tu, "verb", None) == "scrape" or getattr(tu, "no_stroke", False):   # (nor do tongs that are a true pair, HOST2_TONGS_HINGE) 12-22: a spatula has no plunger; a thumb stroke on its 3 mm rod only turned it in the fingers
            motion = None                                       # (17 deg, the spoon 47 mm beside the vessel): the arm and the hand are still, as the card says
        m = motion(self.bs, a, n) if motion is not None else self.ad.hold(self.bs, n)   # an adapter without it: hold still as before
        from rua.skills import _tool_words as TW
        from rua.skills.scrape import bowl as BW                # HOST2_SPOON_BOWL: a spoon empties when it is turned over
        from rua.skills.pipette import level as LV              # HOST2_DRAW_LEVEL: a draw takes what stands above the tip's end
        with TW.only_open(tu), LV.by_level(tu), BW.tips_out(tu, a["action"]):                 # HOST2_TIP_CLOSED: the place is right, but is the vessel open? (here, not in rua/isaac: its files are the code identity)
            r = tu.actuate(a["tool"], a["action"])
        out = {"control": "actuate", "steps": n}
        if motion is not None and isinstance(m, dict):
            out.update(m)
        out.update(r)
        ev = (getattr(tu, "events", None) or [{}])[-1]          # what the tool rule made of it ("done" alone was read as success with the tool still in its stand)
        if r.get("status") == "done" and isinstance(ev, dict) and ev.get("effect"):
            out["effect"] = str(ev["effect"])
            if TW.why_on():                                     # HOST2_STROKE_WHY: what was off, by the lab's own check
                out["effect"] += TW.effect(tu, ev)
        out.setdefault("message", "")
        return out

    def act(self, action: dict) -> dict:
        if self.over is not None:
            raise EpisodeOver(f"the episode is over ({self.over})")
        a = self.ad.validate_action(action)
        c = a["control"]
        if self.t_first is None:
            self.t_first = time.time()
        t0 = time.time()
        if c == "done":
            out = {"control": "done", "status": "done", "steps": 0, "env_step": self.env_steps, "sim_s": round(self.sim_s, 3), "message": ""}
            self.over = "done"
        else:
            from matterix_tasks.chemlab_embodied.executor import SimDiverged

            try:
                part0 = self._main(self._part_note) if self.step.get("verb_class") in ("door", "press", *_TURNED()) else None      # what a call did to the part
                turn0 = self._main(self._turn_parts) if c == "turn" and self.step.get("verb_class") in ("uncap", "recap") else None      # 12-22 an earlier check
                from . import one_word as _OW                        # HOST2_ONE_WORD: how open the hand is, how far the cap is counted, before the call
                was_ = self._main(_OW.begin, self, a) if _OW.on() else None
                gap = self._main(self._in_the_gap, a["hand"], a) if c == "hand" and float(a.get("value") or 0.0) <= -1.0 else None      # 12-22 an earlier check
                out = self._main(self._along if c == "move" and self.step.get("verb_class") == "door" else
                                 self._onto_mouth if c == "move" and self.step.get("verb_class") == "recap" else self._act_main, a)
                if gap and out.get("status") == "reached" and not out.get("kept"):
                    out["in_gap"] = gap
                if part0 is not None:
                    self._call_now = a                               # HOST2_HINGE_BESIDE: what was asked, for after_call
                    out.update(self._main(self._part_note, part0, out))
                if out.get("reason") == "contact" and str(out.get("contact_on") or "").startswith("held ") and not out.get("contact_with"):      # what the held thing met
                    out.update(self._main(self._held_met, str(out["contact_on"])[5:]))
                if out.get("contact_at") is not None:                # how high the thing that was met reaches there
                    out["contact_top_z"] = self._main(self._contact_top, out["contact_at"])
                if out.get("reason") == "IK_UNREACHABLE" and a.get("xyz") is not None and a.get("hand"):     # and how far that hand gets at that height and side
                    out.update(self._main(self._reach_here, a["hand"], a, out))
                if c == "move" and any(x in str((out.get("goal_inside") or {}).get("part")) for x in ("_hand_", "_wrist_")) and a.get("xyz") is not None:     # how open the hand could stand there
                    out.update(self._main(self._opens_here, a["hand"], a))
                    from . import shape_place as _SP
                    _SP.room(self, a["hand"], out.get("clear_open"))
                if c == "move":
                    from . import shape_place as _SP
                    if _SP.on():
                        out["keeps_place"] = True                    # (the reply need not say where the other shapes would close)
                from rua.skills.pipette import release_at as RA      # HOST2_RELEASE_AT: a loaded pipette's tip that is not in its release place now
                off_ = self._main(RA.look, self) if RA.on() else None
                if off_:
                    out["off_place"] = off_
                if c in ("hand", "fingers") and any((out.get("fingers_stopped") or {}).values()):            # what each finger stopped on
                    out["stopped_on"] = self._main(self._stopped_on, a["hand"], out["fingers_stopped"])
                if c == "hand":
                    from . import left_behind as _LB                 # (HOST2_LEFT_BEHIND)
                    g_ = self._main(_LB.grip, self, a, out) if _LB.on() else None
                    if g_:
                        out["grip"] = g_
                if c in ("turn", "hand", "fingers") and self.step.get("verb_class") in ("uncap", "recap"):   # the thread's count (the facts promise it)
                    out.update(self._main(self._cap_count))
                    now_ = self._main(self._turn_parts) if turn0 else None
                    if now_:
                        out["cap_container_turned_deg"], out["cap_itself_turned_deg"] = round(now_[0] - turn0[0], 1), round(now_[1] - turn0[1], 1)
                if was_ is not None:
                    self._main(_OW.end, out, was_, self)
            except SimDiverged as exc:
                self.over = "diverged"
                out = {"control": c, "status": "diverged", "steps": 0, "env_step": self.env_steps, "sim_s": round(self.sim_s, 3),
                       "message": f"physics diverged: {exc}"}
        dt = time.time() - t0
        self.wall_prims += dt
        from . import one_call as _OC
        self.n_prims += 0 if _OC.free(self, a, out) else 1               # HOST2_ONE_CALL: refused, and asked again at once by the driver as far as it goes: one call, not two
        self.counts[c] = self.counts.get(c, 0) + 1
        out["wall_s"] = round(dt, 3)
        rec = {"i": self.n_prims + getattr(self, "n_free", 0), "action": a, "outcome": out, "t": time.strftime("%H:%M:%S")}
        self.log.append(rec)
        with open(os.path.join(self.dir, "primitives.jsonl"), "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        if self.over is None and self.n_prims >= self.max_prims:
            self.over = "step_cap"
        if self.over is None and self.wall_prims > self.wall_s:
            self.over = "wall_cap"
        if self.over is not None:
            try:
                if self.final is None:
                    self.final = self._final()
            finally:
                self._cleanup()
        return {"outcome": out, "state": self.state()}

    def _along(self, a):
        """A move of a hand that holds the bar of the step's hinged part (rua/skills/door/along.py, HOST2_PULL_ARC); any other move as it is."""
        from rua.skills.door import along
        try:
            t = self._in_body_frame(lambda: along.turn_for(self, a))
        except Exception:  # noqa: BLE001 - then it is the move that was asked
            t = None
        return along.run(self, a, t, self._act_main)

    def _onto_mouth(self, a):
        """(rua/skills/recap/above.py, HOST2_CAP_FROM_ABOVE): a move of a hand that carries the step's loose cap onto the mouth comes over the mouth first; any other move as it is."""
        from rua.skills.recap import above
        return above.run(self, a, self._act_main) if above.on() else self._act_main(a)

    def _part_note(self, *args):
        """() -> the part's value now (None: nothing to say); (value before, outcome) -> what the call did to the part the step works and which piece of its
        instrument was met (rua/skills/<class>/facts.py part_now / after_call)."""
        try:
            import importlib
            F = importlib.import_module(f"rua.skills.{self.step['verb_class']}.facts")
            return self._in_body_frame(lambda: F.after_call(self, *args) if args else F.part_now(self))
        except Exception:  # noqa: BLE001 - facts for the feedback line, never the end of a motion
            return {} if args else None

    def _in_the_gap(self, hand, a) -> dict | None:
        """12-22: the thing at the grip point of the shape that is about to close, when it is narrower than the free space between the two fingers that shape closes with
        and they pass it one on each side: {"thing", "gap_mm"}.  "Closed to its end, nothing between its fingers" was all a pinch round a vial's cap had to say (it met it with no digit)."""
        try:
            from rua.skills import _facts as AF
            C = AF.closing(self)
            v = (self.ad.observe(self.bs).get("hands") or {}).get(hand) or {}
            if v.get("holding"):
                return None
            near = self._at_grip(hand, v) if v.get("shape") == a["shape"] else self._at_grip_of(hand, v).get(a["shape"])
            if not near and v.get("shape") != a["shape"] and (was := self._at_grip(hand, v)):
                from rua.host2 import hand_words as HW
                p, q = AF.model_xyz(self, hand), HW.shift(v["xyz"], v["quat_xyzw"], C.of_hand((AF.shape_points(self) or {}).get(a["shape"]) or C.grip_from_point(a["shape"]), hand))
                d = [float(y) - float(x) for x, y in zip(p, q)]
                return {"thing": was, "passed": f"but in the shape the hand had before ({v['shape']}): {a['shape']} closes {1e3 * math.hypot(*d):.0f} mm beside that point ({HW.beside(d, 0.005)}), on nothing"}
            if a.get("shape") not in AF.free_shapes(self):
                return None
            if not near:
                return None
            wide, tall = self._size_of(near)                       # 58 mm caps under a hand that closed 13 .. 52 mm over them were called "narrower than the 31 mm between its two fingers"
            if (tall if self._stacked(v) else wide) < getattr(C, "FINGER_GAP_M", 0.0):            # (no such gap: fingers that lie side by side)
                return {"thing": near, "gap_mm": round(1e3 * C.FINGER_GAP_M)}
            if near.endswith("_cap") and self.step.get("verb_class") in ("uncap", "recap"):
                from rua.skills import _levels as LV
                s = self._in_body_frame(lambda: LV.passed(self, self.ctx["container"], hand, a["shape"]))
                return {"thing": near, "passed": s} if s else None
            return None
        except Exception:  # noqa: BLE001 - a body without such a table
            return None

    def _size_of(self, name) -> tuple:
        """(how wide, how tall) a thing is (m): a container, or its cap by the name the scene gives it."""
        from rua.skills import _facts as AF
        cap = name.endswith("_cap")
        d = self._in_body_frame(lambda: AF.item(self, name[:-4] if cap else name))
        d = d["cap"] if cap else d
        return 2.0 * float(d["r"]), float(d["h"])

    @staticmethod
    def _stacked(v) -> bool:
        """The palm looks sideways: the hand's two fingers stand one above the other."""
        from rua.host2 import hand_words as HW
        return abs(float(HW.rot(v["quat_xyzw"])[2][1])) > 0.7

    def _self_contacts(self):
        """Where the robot presses on itself now (bodies.py self_contacts); None: its parts pass through each other, or it cannot be read."""
        try:
            return self.ad.self_contacts(self.bs)
        except Exception:  # noqa: BLE001 - a fact for the texts, never the end of a motion
            return None

    def _stopped_on(self, hand, stopped) -> dict:
        """{finger: what it presses on hardest} of the fingers that stopped, by the contact report of the last physics step."""
        try:
            from rua.skills import _reward as RW
            from . import one_word as _OW, syringe_plunger as _SPL
            best = {}
            for c in RW.touches_of(self)():
                f = next((f for f, v in stopped.items() if v and f"_{f}_" in str(c.get("link"))), None)
                n = float(c.get("n") or 0.0)
                if f and c.get("hand") == hand and c.get("item") and n > best.get(f, (0.0, ""))[0]:
                    best[f] = (n, _SPL.said(_OW.piece(c) or str(c["item"])))      # (HOST2_ONE_WORD: knob, wheel or fixed body of a valve head)
            own = getattr(self, "_self_contacts", None)               # 12-22: on the other hand
            for c in (own() if own else None) or ():
                for link, n in c["links"].items() if c["hand"] == hand else ():
                    f = next((f for f, v in stopped.items() if v and f"_{f}_" in link), None)
                    if f and n > best.get(f, (0.0, ""))[0]:
                        best[f] = (n, c["on"])
            return {f: n for f, (_n, n) in best.items()}
        except Exception:  # noqa: BLE001 - a fact for the feedback line, never the end of a motion
            return {}

    def _held_met(self, name) -> dict:
        try:
            from rua.skills import _facts as AF
            from . import held_met as _HM                             # HOST2_HELD_MET: where that finds nothing
            return self._in_body_frame(lambda: AF.held_met(self, name)) or _HM.of(self, name, getattr(self, "_felt_last", None))
        except Exception:  # noqa: BLE001 - a fact for the feedback line, never the end of a motion
            return {}

    def _contact_top(self, p):
        try:
            from rua.skills import _facts as AF
            return self._in_body_frame(lambda: AF.contact_top(self, p))
        except Exception:  # noqa: BLE001 - a fact for the feedback line, never the end of a motion
            return None

    def _turn_parts(self) -> tuple | None:
        """(deg the step's own container has turned about its axis since the first read, deg its cap has: + counter-clockwise from above)."""
        try:
            n = CH.scene_name(self.inner, self.ctx.get("container") or self.step.get("container"))
            ch = self.cap_hands[str(self.inner.P(f"{n}/ScrewCap").cfg.cap)]
            return math.degrees(ch.along), math.degrees(ch.around)
        except Exception:  # noqa: BLE001 - no screw cap here
            return None

    def _cap_count(self) -> dict:
        try:
            from rua.skills.uncap.scene import grip_why, outcome_count
            n = CH.scene_name(self.inner, self.ctx.get("container") or self.step.get("container"))
            r = outcome_count(self.inner, n, self.ctx.get("thread0"))
            ch = (getattr(self, "cap_hands", None) or {}).get(str(self.inner.P(f"{n}/ScrewCap").cfg.cap))
            if r and getattr(ch, "letting", False):
                r = dict(r, cap_gripped=False)                                       # opened, a digit still on it: no grip
            try:
                why = grip_why(self, n) if r and not r.get("cap_gripped") else ""
            except Exception:  # noqa: BLE001 - the count is said without the reason
                why = ""
            return dict(r, **({"cap_grip_why": why} if why else {"cap_gripped": True} if why is None else {}))
        except Exception:  # noqa: BLE001 - a fact for the feedback line, never the end of a motion
            return {}

    @calculates                                                # (HOST2_PICTURE_KEEP; 0: as it is)
    def _opens_here(self, hand, a) -> dict:
        """For a goal that something stands in, an empty hand: {"clear_open": {shape: the openings (m) with which the hand would stand clear with its grip point there},
        "clear_ways": when there is none, how else it would (_clear_ways)}."""
        try:
            from rua.host2 import hand_words as HW
            from rua.skills import _facts as AF, _ways_looked as WL
            v = (self.ad.observe(self.bs).get("hands") or {}).get(hand) or {}
            if v.get("holding") or v.get("gripped"):
                return {}
            C, q, shape = AF.closing(self), HW.orientation(a, v.get("quat_xyzw")) or v.get("quat_xyzw"), v.get("shape")
            pts, wide = AF.shape_points(self) or {}, self._thing_wide()
            of = lambda s: C.of_hand(pts.get(s) or C.grip_from_point(s), hand)          # noqa: E731
            p = HW.shift(a["xyz"], q, of(shape if shape in ("power", "open", "pinch", "tip", "nip", "tripod") else "pinch"))
            if _at_goal():
                p = HW.shift(a["xyz"], q, HW.offset(pts, hand, v))
            ss = self._shapes_for(C, wide, HW.rot(q), *(() if self.step.get("verb_class") == "pick" else (False,))) if wide else ("pinch", "power")
            r = self.ad.openings(self.bs, hand, {s: (HW.shift(p, q, of(s), -1.0), HW.rot(q)) for s in ss})
            if r is not None and not any(r.values()):            # HOST2_OPENS_SURE: before "however far open" is said, the look that refuses a move is asked
                from rua.skills import _opens_sure as OS
                r = OS.look(self.ad, self.bs, hand, {s: (HW.shift(p, q, of(s), -1.0), HW.rot(q)) for s in ss}, r)
            out = {} if r is None else dict({"clear_open": r, "clear_words": [self.ad.open_words(s, v) for s, v in r.items() if v]}, **({} if any(r.values()) else {"clear_ways": self._clear_ways(hand, p, C, of, wide, q), **self._same_turn(r), "clear_tried": "sideways, down, back or forward" if self.step.get("verb_class") == "door" else "sideways, down or back"
                                  + (f", nor turned about the vertical by {'30, 60 or 90' if t_ is True else t_} deg to either side" if (t_ := self.__dict__.pop("_turns_asked", False)) else "")}))
            if self.step.get("verb_class") == "pick":            # HOST2_EARLY_TOUCH=1, default 0: clear only far over the thing's width: not the pads meet it first
                from rua.skills import _early_touch as ET
                e = ET.sentence(ET.flat((out.get("clear_words") or []) + (out.get("clear_same") or []) + (out.get("clear_same_z") or []), out.get("clear_ways")), wide, self.step.get("container") or "the thing")
                out.update({"clear_early": e} if e else {})
                from rua.host2 import tongs_tie as TT                # HOST2_TONGS_WAYS: the crucible is not at the tongs' handles: its width is not said there
                h_ = self.__dict__.pop("_at_tongs", None) or self._in_body_frame(lambda: TT.asked_only(self, [float(c) for c in p], q))
                if h_ is not None:
                    out.pop("clear_early", None)
                    out.update({"clear_early": w_} if (w_ := TT.asked_words(h_)) else {})
            return WL.mark(self, hand, out, {s: (HW.shift(p, q, of(s), -1.0), HW.rot(q)) for s in ss}, r)             # (HOST2_WAYS_LOOKED)
        except Exception:  # noqa: BLE001 - a fact for the feedback line
            return {}

    def _same_turn(self, denied=None) -> dict:
        """denied: {shape: openings} just looked at for the goal itself: a shape without one is not offered in that turn (HOST2_WAYS_OPEN=2, 19:39: a turn asked 1 to 3 deg beside a standard one)."""
        w, z = self.__dict__.pop("_as_asked", None), self.__dict__.pop("_as_asked_z", None)
        over = self.__dict__.pop("_ways_over", None)
        if w and denied and os.environ.get("HOST2_WAYS_OPEN") == "2":
            w = [x for x in w if x.split(" ")[0] not in denied or denied[x.split(" ")[0]]]
        return dict({"clear_same": w} if w else {}, **({"clear_same_z": z} if z else {}), **({"clear_over": over} if over else {}))

    def _thing_wide(self) -> float:
        """How wide (m) what this step closes a hand on is: the container of a pick, the cap of an uncap / recap; 0: another step."""
        cls = self.step.get("verb_class")
        try:
            from rua.skills import _facts as AF
            d = AF.item(self, self.ctx["container"]) if cls in ("pick", "uncap", "recap") else None
            return 0.0 if d is None else 2.0 * float(d["cap"]["r"] if cls != "pick" and d["cap"] else d["r"])
        except Exception:  # noqa: BLE001 - a step without a container
            return 0.0

    @staticmethod
    def _shapes_for(C, wide, R, pick=True) -> list:
        """The shapes that close on an upright thing this wide with the hand turned so: open wide enough, and not with the thing going in between the two fingers side by side."""
        T, stacked = C.low_table(), abs(float(R[2][1])) > 0.7                                      # the palm sideways: the two fingers one above the other
        ss = [s for s in T if T[s]["opens_mm"] >= 1e3 * wide + 3.0 and (stacked or not (wide and C.between_fingers(s, "palm down", wide)))]
        if stacked and pick:                                                                       # (HOST2_SIDE_PINCH)
            from rua.skills import _press_ways as PW
            ss = PW.sideways(C, ss, wide)
        return ss

    def _clear_ways(self, hand, p, C, of, wide, asked=None) -> list:
        """how an empty hand would stand clear with its grip point at p, fingers open: [[way of turning it, in the words of the calls, [shapes]]] over the ways of
        closing.WAYS (no yaw) and the shapes that close on the step's thing.  (27B: 2 ml vials gone at with the palm sideways, 33 mm short, then with the fingers down, 80 mm short.)
        (HOST2_WAYS_OPEN=1; default 0): with the openings.  Of run3's moves to the same point in a told turn 34 of 55 arrived in the told shape and more than 3/4 open, 14 of 49 in it and closed
        or half open.  asked: the turn asked for; what stands clear in that one goes to _as_asked, not among the other turns."""
        from rua.host2 import hand_words as HW
        from rua.skills import _near_ways as NW, _ways_looked as WL
        out, opens = [], os.environ.get("HOST2_WAYS_OPEN", "0") in ("1", "2") and hasattr(self.ad, "open_words")
        if self.step.get("verb_class") in ("connect", "disconnect"):          # HOST2_TUBE_WAYS: on a tube end's free tube the turns in which it lies between thumb and index
            from rua.skills import _tube_ways as TW
            t = self._in_body_frame(lambda: TW.refused(self, hand, p, asked))
            if t:
                return [[w, [self.ad.open_words(TW.SHAPE, op) if opens else TW.SHAPE]] for w, op in t]
        if self.step.get("verb_class") == "pick" and getattr(self, "tongs", None) is not None:      # HOST2_TONGS_WAYS: at the handles of a furnace's tongs the turns in which a hand closes across them too
            from rua.host2 import tongs_tie as TT
            t = self._in_body_frame(lambda: TT.refused(self, hand, [float(c) for c in p], asked))
            if t is not None:
                self._at_tongs = t
                return [[w, [self.ad.open_words(s, op) if opens else s for s, op in fit]] for w, fit in t["ways"]]
        for way, pitch, roll in C.ways_of(hand):
            q = HW.quat(HW.rot_ypr(0.0, pitch, roll))
            ss = self._shapes_for(C, wide, HW.rot(q), *(() if self.step.get("verb_class") == "pick" else (False,)))
            at = {s: (HW.shift(p, q, of(s), -1.0), HW.rot(q)) for s in ss}
            r = NW.roomy(self.ad, self.bs, hand, at, self.ad.openings(self.bs, hand, at)) or {}
            fit = [self.ad.open_words(s, r[s]) if opens else s for s in ss if r.get(s)]
            if fit:
                out.append([HW.facing(q) if way != "pitch 15" else "fingers forward, palm down with pitch_deg 15", fit])
                WL.keep(self, out[-1][0], at, r, ss)
                if opens and asked is not None and abs(sum(float(a_) * float(b_) for a_, b_ in zip(q, asked))) > math.cos(math.radians(1.5)):          # the turn asked for itself (3 deg)
                    self._as_asked = out.pop()[1]
        from rua.skills._clear_turn import loose as _loose
        alone = None if out else _loose(self)                                   # HOST2_LOOSE_TURN: a put-down whose thing stands in no hand
        if not out and (alone or wide and self.step.get("verb_class") == "pick"):          # HOST2_PICK_TURN=1: "nor in any closing shape" was asked without a turn about the vertical;
            from rua.skills import _clear_turn as CT, _facts as AF              # at the balance's pan every such answer was a dead end that is none
            d = alone or AF.item(self, self.ctx["container"]) if CT.pick_turn_on() else None
            r = self._in_body_frame(lambda: AF.turned_in(self, d, hand)) if d is not None and not d["held"] else None      # (AF.at: in the frame of the calls only in there)
            if r is not None and math.hypot(float(p[0]) - r[0][0], float(p[1]) - r[0][1]) <= 0.03:         # the hand was meant for the thing itself (3 cm): the answer over it
                self._turns_asked = CT.asked_words(CT.turns_for(self)) if alone else True
                ways = r[1]
                if opens and os.environ.get("HOST2_WAYS_OPEN") == "2":          # the turn asked for is no other turn
                    if math.hypot(float(p[0]) - r[0][0], float(p[1]) - r[0][1]) > 0.004:      # the answer is of the point over the thing, the goal was up to 30 mm beside it
                        self._ways_over = [float(r[0][0]), float(r[0][1])]
                    ways, else_z, here = CT.apart(r[1], asked, float(p[2]))
                    if here:                                                    # just refused, and the kept answer calls it clear: what stands round the thing has moved since; asked once more
                        self.__dict__.get("_turned_in", {}).pop((d["n"], hand), None)
                        r = self._in_body_frame(lambda: AF.turned_in(self, d, hand))
                        ways, else_z, _still = CT.apart(r[1] if r is not None else [], asked, float(p[2]))
                    if else_z:
                        self._as_asked_z = [w for _t, ws in CT.by_ways(else_z, float(p[2]), self.ad, opens=opens) for w in ws]
                out += CT.by_ways(ways, float(p[2]), self.ad, opens=opens)
        if self.step.get("verb_class") == "door":         # a grip stands out of a leaf or a pane: also across it and along it, the palm to it (door/facts.py fits_line)
            from rua.skills.door.facts import FITS
            for f in [f for f, m in FITS if m == "forward"]:
                q = HW.orientation({"fingers": f, "palm": "forward"}, [0.0, 0.0, 0.0, 1.0])
                at = {s: (HW.shift(p, q, of(s), -1.0), HW.rot(q)) for s in ("pinch", "power")}
                r = NW.roomy(self.ad, self.bs, hand, at, self.ad.openings(self.bs, hand, at)) or {}
                fit = [self.ad.open_words(s, r[s]) if opens else s for s in ("pinch", "power") if r.get(s)]
                if fit:
                    out.append([f"fingers {f}, palm forward", fit])
        return out

    def _reach_here(self, hand, a, out) -> dict:
        """What the joints can do instead of the pose that was refused: the same pose with column and waist ("reach_whole", for a move of the arm alone),
        else the same grip point with the hand turned about the vertical ("reach_turned": in the call's words), else how far that hand gets there ("reach_x")."""
        try:
            from rua.host2 import hand_words as HW
            from rua.skills import _facts as AF
            v = (self.ad.observe(self.bs).get("hands") or {}).get(hand) or {}
            now, C, g, xyz = v.get("quat_xyzw"), AF.closing(self), AF.grip_point(self), a["xyz"]
            q = HW.orientation(a, now) or now
            if g is not None:            # the facts give the reach of the point between the fingers; so does the refusal, at the height and side of that point in the pose asked
                g1 = C.of_hand((AF.shape_points(self) or {}).get(v["shape"]) or C.grip_from_point(v["shape"]) if v.get("shape") in ("power", "open", "pinch", "tip", "nip", "tripod") else g, hand)
                if _at_goal():
                    g1 = HW.offset(AF.shape_points(self) or {}, hand, v)
                xyz = HW.shift(xyz, q, g1)
                if a.get("use") == "arm" and self.ad.reaches(self.bs, hand, a["xyz"], HW.rot(q)):
                    return {"reach_whole": True}
                r = AF.turned_ways(self, hand, xyz, q, g1)
                if r:
                    return {"reach_turned": [w for _d, w in r]}
            return {"reach_x": AF.reach_here(self, hand, xyz, g)}
        except Exception:  # noqa: BLE001 - a fact for the feedback line
            return {}

    # ---------------------------------------------------------------- read-out
    final_hold_s = 0.5                # how long the scene stands before the verdict (0 for a walk the lab-task driver placed: it stood already)

    def _final(self) -> dict:
        def f():
            if self.over != "diverged" and self.final_hold_s > 0:
                try:
                    self.ad.hold(self.bs, max(1, int(round(self.final_hold_s / float(self.ad.physics_dt)))))
                except Exception:  # noqa: BLE001
                    pass
            from . import held_loss as _HL
            slid = None
            if _HL.on() and self.over != "diverged":                          # what slipped out of a hand in this verb comes to rest before the verdict
                try:
                    slid = _HL.settle(self)
                except Exception as exc:  # noqa: BLE001 - then the verdict as before
                    slid = {"error": f"{type(exc).__name__}: {exc}"[:200]}
            r = self._readout()
            if slid:
                r["held_loss"] = slid
            from rua.skills import _in_hand as _IH
            if kept := _IH.shares((self.ctx or {}).get("hold_watch")):         # HOST2_HOLD_SHARES: the record only
                r["hold_window"] = kept
            r["final"] = True
            r["end"] = self.over
            self._reward_at("final", r)
            return r
        return self._main(f)

    def _readout(self) -> dict:
        arm = getattr(self, "_clamp_arm", None)
        if arm is not None and self.final is None and self.over is not None:
            try:
                self.ctx["clamp"] = dict(self.ctx.get("clamp") or {}, done=self.inner._dclamp_arm_done(*arm))
            except Exception as exc:  # noqa: BLE001
                self.ctx["clamp"] = dict(self.ctx.get("clamp") or {}, done_error=f"{type(exc).__name__}: {exc}"[:200])
            self._clamp_arm = None
        ctx = dict(self.ctx)
        hand = self._hand_near()
        ctx["tcp_world"], ctx["tcp_hand"] = list(map(float, self.ad.grasp_w(self.bs, hand) - self._o0())), hand     # (env frame: the frame of pose())
        v = self.shape_cmd.get(hand)
        ctx["closed_cmd"] = bool(v is not None and v < CLOSED_BELOW)
        if self.over == "diverged":
            return {"success": False, "code": "DIVERGED", "progress": 0.0, "infra": True}      # 12-22: the simulator broke, not a verdict on the robot: no reward,
            #                                                                                    the driver opens the room again at this verb (labtask/gate.py)
        if self.step.get("verb_class") == "base" and os.environ.get("HOST2_CARRY_JOINED", "0") == "1":     # a bottle on its closed cap in the hand came along
            from .room import carry as _CY

            ctx["collateral"] = _CY.bystanders(self.inner, ctx.get("collateral"))
        r = CH.check(self.step.get("verb_class"), self.inner, self.step, ctx)
        from . import let_fall as _LF
        r = _LF.judge(self, r)                                      # (HOST2_LET_FALL; 0: as it is): a carried thing let fall counts, also when it ends upright
        from . import not_opened as _NO
        r = _NO.judge(self, r)                                      # HOST2_NOT_OPENED=2: let go means that the hand has opened
        if getattr(self, "boat", None) is not None and isinstance(r, dict):
            r = self.boat.readout(r)
        if getattr(self, "tongs", None) is not None and isinstance(r, dict):
            r = self.tongs.readout(r)
        if isinstance(r, dict):
            r["held_by_body"] = {s: self.ad.holding(self.bs, s) for s in self.ad.hands(self.bs)}
            if self.step.get("verb_class") == "base":
                self._base_fields(r)
        return abstention(r, self.over, self.counts)

    def _base_fields(self, r):
        """bridges1 U15: the base read-out's informational fields spot / u_m / z_m / v_m come from the Franka's spot (observe.base_state:
        inner.spot, its station layout) - stale on host2.  They are replaced by the body's own (the u of its action frame on the line
        of the station it stands at, its standoff from that line; no spot: the body stands anywhere on the line); success, code and
        progress are the judge's, unchanged."""
        b = {}
        try:
            b = (self.ad.observe(self.bs).get("base") or {})
        except Exception:  # noqa: BLE001
            pass
        r["franka_fields_replaced"] = {k: r.get(k) for k in ("spot", "u_m", "z_m", "v_m")}
        r["spot"], r["z_m"] = None, None
        r["u_m"] = b.get("u_m")
        r["v_m"] = b.get("v_m")
        r["base_fields"] = "host2: the body's own base (u_m, v_m); spot / z_m are the Franka's and not served"

    # ---------------------------------------------------------------- facts / truth in the body's own frame
    def _T_env_body(self):
        """(main thread) the body's action frame as a pose in the env frame - what rua.isaac.observe.T_world_base gives for the Franka
        root - read from the body's own to_action (an affine map: the frame its state and actions use, its manual's FRAME), now."""
        o0 = self._o0()
        a0 = np.asarray(self.ad.to_action(self.bs, o0), float)                     # the env origin in the action frame
        R = np.stack([np.asarray(self.ad.to_action(self.bs, o0 + e), float) - a0 for e in np.eye(3)], axis=1)   # env -> action
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R.T, -R.T @ a0
        return T

    def _action_frame(self):
        """EpisodeBase hook: the body's action frame in the env frame (the step facts, clearance and truth use it)."""
        return self._T_env_body()

    def _own_prims(self) -> list:
        """EpisodeBase hook: the body's own prim roots (bridges1 U14: never an obstacle in the clearance text)."""
        return list(SC.STATE["spawn"])

    def _in_body_frame(self, fn):
        """fn() in the body's action frame (EpisodeBase._in_action_frame with this body's hooks)."""
        return self._in_action_frame(fn)

    def facts(self):
        """The step's physical facts (rua.isaac.step_facts -> the class's skill pack) in the body's frame, worded in the body's terms
        (rua/skills/_terms.py: a sentence whose term has no true wording for this body is withheld and recorded in
        self.facts_withheld_terms); a line still using a word of another body's hand is withheld too (host2.manual.body_neutral, the
        safety net).  Both are written to facts_withheld.json in the episode folder."""
        from . import manual as MAN

        self.facts_withheld_terms = []
        text = self.step_facts_raw()
        from rua.skills import _facts as AF
        kept, self.facts_withheld = MAN.body_neutral(text, words=MAN.OTHER_BODY_WORDS if AF.agent_form(self) else None)      # 12-22: the short facts say fingers and mean them
        self.facts_withheld = list(self.facts_withheld_terms) + list(self.facts_withheld)
        if self.step.get("verb_class") in ("uncap", "recap") and "Thread: " not in (kept or ""):     # bridges2 U2: the bridged cap rule's live numbers (the term says 'below'); the short facts have them
            try:
                n = CH.scene_name(self.inner, (self.ctx or {}).get("container") or self.step.get("container"))
                pr = self.inner.P(f"{n}/ScrewCap")
                if pr is not None:
                    for ln in MAN.cap_rule_lines(pr.cfg, int(getattr(self.proxy, "dec", 0)) or None):
                        kept = (kept + "\n- " + ln) if kept else "- " + ln
            except Exception:  # noqa: BLE001
                pass
        try:
            with open(os.path.join(self.dir, "facts_withheld.json"), "w") as f:
                json.dump({"body": self.ad.name, "verb_class": self.step.get("verb_class"), "withheld": self.facts_withheld}, f, indent=1)
        except OSError:
            pass
        return MAN.agent_facts(kept) or None          # 12-22: one frame (the action frame), no function the session does not have

    def _cleanup(self):
        self.bs.asked = list                                    # no step open: nothing gives way
        try:
            super()._cleanup()
        finally:
            try:
                self._main(self._unbridge)
            except Exception:  # noqa: BLE001
                pass


# ---------------------------------------------------------------- bridges2: the cap rule's hand (U2 / U3 / U17)
def _unit(v):
    v = np.asarray(v, float)
    return v / max(1e-12, float(np.linalg.norm(v)))


def _rot(k, a):
    """Rotation by angle a (rad) about unit axis k (Rodrigues)."""
    k = _unit(k)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * (K @ K)


def _azimuth(v, k, ref, fixed_xyz=False):
    """Signed angle (rad) about unit axis k from ref to v, both projected on the plane normal to k (as caps.ScrewCap._yaw_about)."""
    k = _unit(k)
    v = np.asarray(v, float) - float(np.dot(v, k)) * k
    r = np.asarray(ref, float) - float(np.dot(ref, k)) * k
    if fixed_xyz:
        # Two float64 vectors, no broadcasting or axis moves. Same component
        # operations as np.cross; preserve the original dot reduction.
        x, y, z = r
        a, b, c = v
        cross = np.array((y * c - z * b, z * a - x * c, x * b - y * a))
    else:
        cross = np.cross(r, v)
    return math.atan2(float(np.dot(cross, k)), float(np.dot(r, v)))


def _quat_xyzw(R):
    """Rotation matrix -> unit quaternion (x, y, z, w), w >= 0."""
    R = np.asarray(R, float)
    t = float(np.trace(R))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, m = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(max(1e-12, 1.0 + R[i, i] - R[j, j] - R[m, m])) * 2
        q = [0.0, 0.0, 0.0, (R[m, j] - R[j, m]) / s]
        q[i] = 0.25 * s
        q[j] = (R[j, i] + R[i, j]) / s
        q[m] = (R[m, i] + R[i, m]) / s
    q = np.array(q)
    q = q / np.linalg.norm(q)
    return -q if q[3] < 0 else q


def _qmat(q):
    x, y, z, w = (float(c) for c in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _rotvec(R):
    """Rotation matrix -> rotation vector (axis * angle)."""
    c = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))
    a = math.acos(c)
    if a < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = math.sin(a)
    if s < 1e-6:                                   # ~180 deg: axis from the symmetric part
        k = _unit(np.sqrt(np.maximum(0.0, (np.diag(R) + 1.0) / 2.0)))
        return k * a
    return v / (2.0 * s) * a


def _hand_turn_default():
    from .bodies import HandBody

    return HandBody.__dict__["turn_angle"]


_NOT_OWING = ()                    # CapHand._owed of a cap whose hand reads are all made (capdefer.py)


SIDE_N = 0.3                      # ours: a part of the hand presses on a cap from the side with this or more across its axis (the bodies' bound for a digit that presses)
OPPOSED_DEG, OPPOSED_KEEP_DEG = 90.0, 60.0


def opposed_deg(parts, k) -> float | None:
    """The widest angle (deg, seen along the axis k) between the directions in which two parts of one hand press on a thing from the side; None: fewer than two do.  A part presses from
    the side when its force across the axis is SIDE_N or more and at least its force along it: what a digit on the thing's top puts across is friction (an earlier check: thumb and index
    pressing on the top of a cap while the hand turns made 180 deg; measured, across / along: rim 10.3 / 0.0, 11.8 / 0.2, 11.3 / 0.3 N, top 0.1 / 23.8, 0.4 / 29.4, 9.0 / 23.3 N).  Pure."""
    k, side = np.asarray(k, float), []
    for f in (parts or {}).values():
        v = np.asarray(f, float)
        along = float(v @ k)
        v = v - along * k
        n = float(np.linalg.norm(v))
        if n >= SIDE_N and n >= abs(along):
            side.append(v / n)
    return max((math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b))))) for i, a in enumerate(side) for b in side[:i]), default=None)


class CapHand:
    """What one ScrewCap reads from 'its arm', answered from a two-handed body through HandBody only (bridges2 U2, project rule 12-19:
    no body named).  The scene's cap rule (Matterix caps.ScrewCap.step, grip_force's gate, cap_hold's carry, clamps' thread joint)
    reads, per env:
      _ee.data.target_pos_w / target_quat_w   the hand frame (the cap grip's window is measured from its position; the counted turn is
                                              the turn of its x axis about the container's axis, against the container's reference)
      _robot.data.joint_pos[:, _grip_ids]     the finger opening (closed: under the rule's gripper_closed_m)
    For this body:
      hand      the hand whose grasp point (HandBody.grasp_w) is nearest the cap's grasp point (cap origin + cap_grasp_m along its axis);
                kept while it grips the cap, and a change of hand reads 'open' for that step (no turn spans two hands)
      position  that hand's grasp point (HandBody.grasp_pose_w)
      frame     a frame whose x axis turns about the container's axis by exactly the hand's turn about that axis - the sum of
                HandBody.turn_angle(hand, axis, R_last) over the steps - and that otherwise moves with the hand (its rotation since the
                first read, so the cap carry follows the hand's tilt too)
      fingers   SHUT_W (shut) while HandBody.gripped(hand) names the cap (the body's own grip rule: thumb + one more finger on it),
                OPEN_W (open) otherwise; the command equals the opening (no closing / opening command is read)
      velocity  the frame's velocity (finite difference between physics steps) for cap_hold's carry (its 'hand link')
    The rule, its window, thresholds and counts are the lab's, unchanged, but for one thing: while a cap is being screwed on, one
    grip counts for the furthest it has turned the cap, not for every clockwise stretch again (NET_TURN, _net_turn)."""

    NET_TURN = os.environ.get("HOST2_CAP_NET_TURN", "1") != "0"      # 0 = as before: turning to and fro with the grip closed screwed a cap on
    TWO_WAY = os.environ.get("HOST2_CAP_TWO_WAY", "0") == "1"         # cap_two_way.py takes a turn back in the grip off the count: no furthest angle needed
    TRUE_TURN = os.environ.get("HOST2_CAP_TRUE_TURN", "0") in ("1", "2")     # cap_true.py counts the cap's own turn against its container, both ways: neither of the two above is needed, and they do nothing
    AT_CONTACT = os.environ.get("HOST2_CAP_GRIP", "window") == "contact"      # default as before: see _feels
    OPEN_W = 0.08                    # the opening the shim reads 'open' as (any value at or over the rule's closed threshold would do)
    along, around, _ref = 0.0, 0.0, None      # how far (rad) the container and the cap itself have turned about the container's axis since the first read; their directions then
    SHUT_W = 0.0
    LET_GO = os.environ.get("HOST2_CAP_LET_GO", "0") == "1"       # see _let_go; 0 = as before
    LET_GO_MIN_G = float(os.environ.get("HOST2_CAP_LET_GO_MIN_G", "0"))     # caps lighter than this are let go as before _let_go; 0 = all caps wait
    mass_g = math.inf                                               # for_sem: the cap's mass in the running simulator
    WALK, _on = False, None                   # (room/carry.py walking()): during a walk that is set the hand's turn counts against the container, which turns with it; _on (for_sem): () -> the cap is on
    letting, _at_mouth = False, None                                # for_sem: () -> the loose cap is on its container's thread start (the rule's own zone)

    def __init__(self, ad, bs, cap, cap_grasp_m, cap_pose_fn, seat_fn, step_fn, dt):
        self.ad, self.bs, self.cap = ad, bs, cap
        self.cap_grasp_m = float(cap_grasp_m)
        self.cap_pose_fn, self.seat_fn, self.step_fn, self.dt = cap_pose_fn, seat_fn, step_fn, float(dt)
        self.hand, self.closed, self.switched = None, False, False
        self._n = None
        self._g = None
        self._activity = self._cell = None
        self._engaged = None                             # for_sem: () -> the cap is off its container and its thread has begun to count
        self._defer, self._dc, self._owed, self._in, self._raw = None, None, _NOT_OWING, None, None   # capdefer.py: owed reads
        self._h = {}
        self.p = np.zeros(3)
        self.E = np.eye(3)
        self.v = np.zeros(3)
        self.w = np.zeros(3)
        self.turn_rad = 0.0
        self.writes_ignored = 0

    HAND_MEMO = True                 # what every cap asks of the hands in one physics step is asked of the body once
    _HANDS: dict = {}

    def _hand(self, n, what, hand, fn):
        if n is None or not CapHand.HAND_MEMO:
            return fn()
        c = CapHand._HANDS
        if c.get("at") != (id(self.bs), n):
            c.clear()
            c["at"] = (id(self.bs), n)
        k = (what, hand)
        if k not in c:
            c[k] = fn()
        return c[k]

    NEAR_M = 0.30                    # (setting hand_read): 0 = every cap reads the hands at every physics step
    TURN_MEMO = False                # (setting cap_turn_memo): see _turn
    TURN_STATS = {"calls": 0, "memo": 0, "compared": 0, "mismatches": 0}

    def _turn(self, n, hand, k, R_last, R):
        """HandBody.turn_angle(hand, k, R_last).  an earlier check: the hand interface's own turn_angle reads grasp_pose_w again (the hand's
        forward kinematics and grip point, for every cap at every read); when the adapter keeps that default, the same lines are
        run here on the rotation this read already has from grasp_pose_w at the same physics step (R: the memo above, the same
        call's answer) - so the body is asked once per step, not once per cap.  Proof mode (HOST2_FAST_SHADOW=1): both, compared."""
        st = CapHand.TURN_STATS
        st["calls"] += 1
        f = getattr(type(self.ad), "turn_angle", None)
        if not CapHand.TURN_MEMO or n is None or f is not _hand_turn_default():
            return self.ad.turn_angle(self.bs, hand, k, R_last)
        from .bodies import _twist

        D = np.asarray(R, float) @ np.asarray(R_last, float).T
        kk = np.asarray(k, float)
        kk = kk / max(1e-12, float(np.linalg.norm(kk)))
        out = _twist(D, kk)
        st["memo"] += 1
        if os.environ.get("HOST2_FAST_SHADOW") == "1":
            lab = self.ad.turn_angle(self.bs, hand, k, R_last)
            st["compared"] += 1
            if np.asarray(lab, float).tobytes() != np.asarray(out, float).tobytes():
                st["mismatches"] += 1
                return lab
        return out

    def idle_update(self):
        """The read asked for a cap the lab's hold is idle for (no grip on it).  With NEAR_M: made only while a hand's grasp point
        is within NEAR_M of the cap's (as last read); a cap no hand is near is read when the lab's rule reads it (every env step).
        What a skipped read leaves out is the turn summed step by step while nothing holds the cap - an offset of the frame's angle
        the rule never uses (it counts the turn between two env steps with the cap held, and a held cap is read at every step)."""
        if not CapHand.NEAR_M or self._g is None or self.closed:
            return self.update()
        n = self.step_fn()
        if self._owed is not _NOT_OWING and n is not None and n == (self._owed[-1] if self._owed else self._n):
            return self                                  # capdefer.py: this step's read is made or owed - update() would return at once
        if n is None or n == self._n:
            return self.update()
        r2 = CapHand.NEAR_M ** 2
        hands = self._hand(n, "hands", None, lambda: list(self.ad.hands(self.bs)))
        if self._activity is not None and self._activity.far(self, n, hands):
            return self
        for h in hands:
            d = self._hand(n, "grasp_w", h, lambda: np.asarray(self.ad.grasp_w(self.bs, h), float)) - self._g
            if float(d @ d) < r2:
                return self.update()
        return self

    def _orientation(self, n, hand, k, st, R, fixed_xyz=False):
        theta = st["theta"] + float(self._turn(n, hand, k, st["Rlast"], R))
        return theta, self._frame(k, st, R, theta, fixed_xyz)

    @staticmethod
    def _frame(k, st, R, theta, fixed_xyz=False):
        D = R @ st["R0"].T
        phi = _azimuth(D @ st["x0"], k, st["x0"], fixed_xyz)
        return _rot(k, theta - phi) @ D @ st["S0"]

    def _net_turn(self, k, st, R, E, same):
        """The lab counts only clockwise steps while a cap is screwed on (made for a wrist that turns back between two grips with the fingers
        not yet clear).  With the grip kept closed that also counts a cap turned to and fro: 60 deg on, 60 back, 60 on = 120.  Here the hand
        frame of one uninterrupted grip stays at the furthest clockwise angle it had: turning back takes nothing away, and turning on
        counts again only beyond it.  A new grip starts afresh; unscrewing is not touched (the lab counts both ways there)."""
        if not same or not self._engaged():
            st.pop("cw", None)
            return E
        if st["theta"] <= st.get("cw", math.inf):
            st["cw"] = st["theta"]
            return E
        return self._frame(k, st, R, st["cw"])

    # ---- the body read, once per physics step
    def update(self):
        if self._owed is not _NOT_OWING:                 # capdefer.py: the reads this cap owes are made first, in their order
            self._defer.flush(self)
        n = self.step_fn()
        if n is not None and n == self._n:
            return self
        return self._read(n)

    def _read(self, n, kept=None):
        """The read of physics step n.  kept (capdefer.py, a read made later): the cap pose and seat axes this cap's last read
        was made with - they are what a read at step n got, because the cap and its container have not moved a bit since - and
        the hands as they were at step n (CapHand._HANDS, set by the caller)."""
        dn = 1 if (self._n is None or n is None) else max(1, int(n) - int(self._n))
        self._n = n
        kept_grip = (self.p, self.E, self.turn_rad)
        if kept is None:
            cp, cR = self.cap_pose_fn()
            k, ref = self.seat_fn()
            self._in = (cp, cR, k, ref)
        else:
            cp, cR, k, ref = kept
        k = _unit(k)
        ref = np.asarray(ref, float)
        x = np.asarray(cR, float)[:, 0]
        da = 0.0                                         # the container's own turn about its axis since the last read
        if self._ref is not None:
            da = math.atan2(float(np.dot(np.cross(self._ref[0], ref), k)), float(np.dot(self._ref[0], ref)))
            self.along += da
            self.around += math.atan2(float(np.dot(np.cross(self._ref[1], x), k)), float(np.dot(self._ref[1], x)))
        self._ref = (ref, x)
        g = self._g = np.asarray(cp, float) + np.asarray(cR, float)[:, 2] * self.cap_grasp_m
        if self._activity is not None and kept is None:
            self._activity.moved(self)
        hands = self._hand(n, "hands", None, lambda: list(self.ad.hands(self.bs)))
        prev = self.hand
        if prev is None or not self.closed:
            self.hand = min(hands, key=lambda h: float(np.linalg.norm(
                self._hand(n, "grasp_w", h, lambda: np.asarray(self.ad.grasp_w(self.bs, h), float)) - g)))
        self.switched = prev is not None and self.hand != prev
        hand = self.hand
        p, R, _ax = self._hand(n, "grasp_pose_w", hand, lambda: self.ad.grasp_pose_w(self.bs, hand))
        p, R = np.asarray(p, float), np.asarray(R, float)
        st = self._h.get(hand)
        if st is None:
            x0 = _unit(np.asarray(ref, float) - float(np.dot(ref, k)) * k)
            S0 = np.stack([x0, np.cross(k, x0), k], axis=1)
            st = self._h[hand] = {"R0": R.copy(), "Rlast": R.copy(), "theta": 0.0, "x0": x0, "S0": S0}
            E = self._frame(k, st, R, st["theta"])
        else:
            th0 = st["theta"]
            if (self._activity is not None and kept is None and n is not None and self.TURN_MEMO
                    and getattr(type(self.ad), "turn_angle", None) is _hand_turn_default()):
                st["theta"], E = self._activity.orientation(self, n, hand, k, st, R)
            else:
                st["theta"], E = self._orientation(n, hand, k, st, R)
            if CapHand.WALK and da and self._on is not None and self._on():
                st["theta"] = th0 + math.remainder(st["theta"] - th0 - da, 2 * math.pi)
                E = self._frame(k, st, R, st["theta"])
            st["Rlast"] = R.copy()
            if self.NET_TURN and not self.TWO_WAY and not self.TRUE_TURN and self._engaged is not None:
                E = self._net_turn(k, st, R, E, same=self.closed and prev == hand)
        if prev == hand and self._n is not None:
            self.v = (p - self.p) / (dn * self.dt)
            self.w = _rotvec(E @ self.E.T) / (dn * self.dt)
        else:
            self.v, self.w = np.zeros(3), np.zeros(3)
        self.p, self.E, self.turn_rad = p, E, st["theta"]
        try:
            gname = self._hand(n, "gripped", hand, lambda: self.ad.gripped(self.bs, hand))
        except Exception:  # noqa: BLE001
            gname = None
        shut, let = self.closed, self.letting
        was, self.closed = shut and not let, (gname == self.cap) and not self.switched
        if self.AT_CONTACT and self._feels(k, hand, was and prev == hand):
            self._at_contact(st, p, R, g, was and prev == hand, prev == hand, dn)
        self.letting = False
        if self.LET_GO and shut and not self.closed and prev == hand and self.mass_g >= self.LET_GO_MIN_G:
            self._let_go(st, hand, kept_grip)
        return self

    def _let_go(self, st, hand, kept):
        """HOST2_CAP_LET_GO=1.  A cap set on the mouth is moved by the lab onto the container's axis as soon as no hand grips it (the thread centres it).  A grip
        ends here when the opposition of the digits ends, that is with the digits still pressing on the cap: the cap, held 2 .. 4 mm beside the axis, was written into a digit, thrown
        off the mouth, and the thread's count began again at 0.  The lab waits with that for its own gripper ("held still until the pads are clear", cap_hold row 811).  So here:
        a cap on the thread start counts as in the hand until no part of that hand presses on it any more; nothing the hand turns in that time counts, nothing carries the cap.
        Not for a cap under HOST2_CAP_LET_GO_MIN_G: the opening fingers tip a 2 ml vial's cap (0.24 g) from 1 to 23 deg inside one lab step, out of the lab's zone (20 deg): count 0.
        Without the wait the thread's own joint (clamps.py CAP_THREAD_JOINT) takes it in the step in which the grip ends."""
        fn = getattr(self.ad, "part_forces_w", None)
        if fn is None or self._at_mouth is None or not self._at_mouth():
            return
        parts = fn(self.bs, hand, self.cap) or {}
        if not any(float(np.linalg.norm(np.asarray(v, float))) > 0.0 for v in parts.values()):
            return
        self.letting = self.closed = True
        self.p, self.E, self.turn_rad = kept
        self.v, self.w = np.zeros(3), np.zeros(3)
        st["theta"] = kept[2]
        st.pop("cw", None)

    def _feels(self, k, hand, goes_on) -> bool:
        """HOST2_CAP_GRIP=contact.  The lab's window (19 mm along, 25 mm across for a GL45 cap) stands in for "the gripper has the cap between its fingers" with a gripper that
        knows only its opening.  A body that feels its parts says it itself: the thumb and one more digit press on the cap (HandBody.gripped: its own contact rule, which names the
        container when that hangs in the same hand), and two parts of the hand press on it from sides OPPOSED_DEG or more apart round the cap's axis (OPPOSED_KEEP_DEG while the
        grip lasts), each with SIDE_N or more across it: digits on its top or on one side do not turn it.  (A cap wrapped against the palm - palm 37, thumb 24, index 14 N - lies
        57 mm from the middle of the pads: by the window it never counted.)  False: this body does not feel its parts, the window stays."""
        fn = getattr(self.ad, "part_forces_w", None)
        parts = fn(self.bs, hand, self.cap) if fn is not None else None
        if parts is None:
            return False
        if self.closed:
            deg = opposed_deg(parts, k)
            self.closed = deg is not None and deg >= (OPPOSED_KEEP_DEG if goes_on else OPPOSED_DEG)
        return True

    def _at_contact(self, st, p, R, g, goes_on, same_hand, dn):
        """While the hand grips the cap its position for the rule is the point of the hand that was at the cap's grasp point when they closed on it."""
        loc = st.get("grip") if goes_on else None
        st["grip"] = None
        if self.closed:
            loc = st["grip"] = R.T @ (g - p) if loc is None else loc
            self.p = p + R @ loc
            if same_hand and st.get("pR") is not None:
                p0, R0 = st["pR"]
                self.v = (self.p - (p0 + R0 @ loc)) / (dn * self.dt)
        st["pR"] = (p, R)

    @property
    def width(self):
        return self.SHUT_W if self.closed else self.OPEN_W

    def quat(self):
        return _quat_xyzw(self.E)

    # ---- the ScrewCap wiring
    @classmethod
    def for_sem(cls, sem, ad, bs, proxy, e):
        raw = [None]

        def cap_pose():
            import torch

            with torch.inference_mode():
                d = sem._cap.data
                P, Q = d.root_link_pos_w, d.root_link_quat_w
                P, Q = (P.torch if hasattr(P, "torch") else P), (Q.torch if hasattr(Q, "torch") else Q)
                pl, ql = P[e].tolist(), Q[e].tolist()
                raw[0] = (pl, ql)                                              # capdefer.py: the rows this read was made with
                return np.array(pl), _qmat(ql)                                # the same floats, read in one call

        seat_memo = {}

        def seat():
            """the seat's axes change only when the container's orientation does - the lab's seat_pose_w() is
            asked again only then (same call, same result; this runs for every cap before every physics step)."""
            import torch

            with torch.inference_mode():
                cq = getattr(getattr(getattr(sem, "parent_asset", None), "data", None), "root_link_quat_w", None)
                cq = cq.torch if hasattr(cq, "torch") else cq
                rot = getattr(sem, "_seat_rot", None)
                if cq is not None and seat_memo.get("rot") is rot and rot is not None and torch.equal(seat_memo["cq"], cq):
                    return seat_memo["out"]
                _p, q = sem.seat_pose_w()
                Rq = _qmat(q[e].tolist())
                out = (Rq[:, 2], Rq[:, 0])
                if cq is not None and rot is not None:
                    seat_memo.update(cq=cq.clone(), rot=rot, out=out)
            return out

        ch = cls(ad, bs, str(sem.cfg.cap), float(getattr(sem.cfg, "cap_grasp_m", 0.0)), cap_pose, seat,
                 lambda: getattr(proxy, "n", None), float(ad.physics_dt))
        ch._raw = raw
        if cls.LET_GO and cls.LET_GO_MIN_G > 0:
            ch.mass_g = _mass_g(sem._cap)
        ch._engaged = lambda: not bool(sem.on[e]) and float(sem.twist[e]) < 0.0
        ch._on = lambda: bool(sem.on[e])

        def at_mouth():
            """The rule's own zone (ScrewCap.step: near), for a cap that is off and not just unscrewed."""
            import torch

            if bool(sem.on[e]) or bool(sem._blocked[e]) or raw[0] is None:
                return False
            with torch.inference_mode():
                P, q = sem.seat_pose_w()
                P, k = np.asarray(P[e].tolist(), float), _qmat(q[e].tolist())[:, 2]
            d = np.asarray(raw[0][0], float) - P
            up = float(d @ k)
            c = float(np.clip(_qmat(raw[0][1])[:, 2] @ k, -1.0, 1.0))
            return (float(np.linalg.norm(d - up * k)) < float(sem.cfg.capture_radial_m) and -0.005 < up < float(sem.cfg.capture_axial_m)
                    and math.acos(c) < float(sem.cfg.capture_tilt_rad))

        ch._at_mouth = at_mouth
        return ch

    @staticmethod
    def install(sem, ch, e):
        """The ScrewCap's arm references replaced by this CapHand's shims for the episode; its grip state cleared (a grip of the
        parked arm does not carry over).  -> what uninstall restores."""
        saved = {f: getattr(sem, f, None) for f in ("_robot", "_ee", "_grip_ids")}
        saved["_eb_hand"] = sem.__dict__.get("_eb_hand", _MISSING)
        n, dev = sem.env.num_envs, sem.env.device
        sem._ee = _CapEE(ch, e, n, dev)
        sem._robot = _CapArm(ch, e, n, dev)
        sem._grip_ids = [0]
        sem.__dict__["_eb_hand"] = 0                         # cap_hold's carry: the shim's one body (the hand frame)
        _clear_grip(sem, e)
        return saved

    @staticmethod
    def uninstall(sem, saved, e):
        for f in ("_robot", "_ee", "_grip_ids"):
            setattr(sem, f, saved.get(f))
        if saved.get("_eb_hand", _MISSING) is _MISSING:
            sem.__dict__.pop("_eb_hand", None)
        else:
            sem.__dict__["_eb_hand"] = saved["_eb_hand"]
        _clear_grip(sem, e)


def _mass_g(asset) -> float:
    """g, as the running simulator has it (room/light_caps.py raises some); inf when it cannot be read"""
    from rua.host2.room.light_caps import _torch

    try:
        v = asset.root_view if hasattr(asset, "root_view") else asset.root_physx_view
        return 1e3 * float(_torch(v.get_masses())[0].flatten()[0])
    except Exception:  # noqa: BLE001
        return math.inf


def _clear_grip(sem, e):
    for f in ("_was_closed", "_grip", "_last_held", "held"):
        t = getattr(sem, f, None)
        try:
            t[e] = False
        except Exception:  # noqa: BLE001
            pass


class _CapEEData:
    def __init__(self, ch, e, n, dev):
        self.ch, self.e, self.n, self.dev = ch, e, n, dev

    def _rows(self, row, fill):
        import torch

        if self.n == 1 and self.e == 0:                  # one env = the row itself (the same tensor, built once)
            return torch.tensor([row], dtype=torch.float32, device=self.dev)
        t = torch.tensor([fill] * self.n, dtype=torch.float32, device=self.dev)
        t[self.e] = torch.tensor(row, dtype=torch.float32, device=self.dev)
        return t

    @property
    def target_pos_w(self):
        return self._rows(list(self.ch.update().p), [0.0, 0.0, 0.0]).unsqueeze(1)

    @property
    def target_quat_w(self):
        return self._rows(list(self.ch.update().quat()), [0.0, 0.0, 0.0, 1.0]).unsqueeze(1)

    # the shim arm's one body (cap_hold: its 'hand link') = the same frame
    @property
    def body_link_pos_w(self):
        return self.target_pos_w

    @property
    def body_link_quat_w(self):
        return self.target_quat_w

    @property
    def body_link_lin_vel_w(self):
        return self._rows(list(self.ch.update().v), [0.0, 0.0, 0.0]).unsqueeze(1)

    @property
    def body_link_ang_vel_w(self):
        return self._rows(list(self.ch.update().w), [0.0, 0.0, 0.0]).unsqueeze(1)

    @property
    def joint_pos(self):
        return self._rows([self.ch.update().width], [CapHand.OPEN_W])

    @property
    def joint_pos_target(self):
        return self.joint_pos

    @property
    def joint_pos_limits(self):
        import torch

        return torch.tensor([[[CapHand.SHUT_W, CapHand.OPEN_W]]] * self.n, dtype=torch.float32, device=self.dev)


class _CapEE:
    def __init__(self, ch, e, n, dev):
        self.data = _CapEEData(ch, e, n, dev)


class _CapArm(_CapEE):
    """The arm the cap rule reads (one 'joint' = the opening, one 'body' = the hand frame).  A finger-limit write (cap_hold's pad stop,
    for a two-finger gripper) changes nothing on this body and is counted (CapHand.writes_ignored)."""

    def find_bodies(self, names, preserve_order=False):
        return [0], [names if isinstance(names, str) else list(names)[0]]

    def find_joints(self, names, preserve_order=False):
        return [0], [names if isinstance(names, str) else list(names)[0]]

    def write_joint_position_limit_to_sim_index(self, *a, **kw):
        self.data.ch.writes_ignored += 1
