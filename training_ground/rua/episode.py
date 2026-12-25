"""The body-neutral step episode (park the Franka, stage 6): what every body's episode on the lab scene shares.

EpisodeBase holds the parts of the old Franka session (rua/isaac/primitives.py RuaSession, parked in _parked/franka_panda_2f) that
never touched a robot: the main-thread plumbing, the skill packs' scene hooks (tongs / tweezers episodes, the decapping clamp's own
drive, the bridged-joint mirror rows, the press tools of the scene), the read-out route twins (check, diagnostics, end, close) and the
clean-up of what an episode changed in the scene.  The methods are those of RuaSession, statement for statement.

A body's episode class (rua/host2/session.py TwoHandSession) subclasses it and gives:
  _state_now() / observe() / act(action) / _final() / _readout()   the body's own state, controls and read-out context
  _action_frame()   (main thread) the body's action frame as a 4x4 pose in the env frame: the frame the step facts, the clearance
                    text and the truth queries put their points and directions in (the hook that replaces the scene robot's root)
  _own_prims()      prim roots of the body itself: never an obstacle in the clearance text
Nothing here imports a body, a robot contract or a robot's control code.
"""
from __future__ import annotations

import os

from rua.isaac import checks as CH


class EpisodeOver(RuntimeError):
    pass


def abstention(readout: dict, over, counts: dict) -> dict:
    """12-12 (amendment HS-4): a failed read-out of a verb the program ended with done() before any robot primitive ran reads as an
    abstention (code ABSTAINED, the class's own code kept as physical_code), not as a physical failure of something it never tried.
    A passing read-out (nothing was needed) and every other end stay as they are."""
    if not isinstance(readout, dict) or readout.get("success") or over != "done":
        return readout
    if any(n for c, n in (counts or {}).items() if c != "done"):
        return readout
    return dict(readout, code="ABSTAINED", physical_code=readout.get("code"),
                message="no robot primitive ran in this verb: the program ended it with done()")


class EpisodeBase:
    """One step episode on a bound IntegratedExecutor ``inner`` (the subclass's __init__ sets the bookkeeping: inner, step, split, dir,
    q, counters, over / final / ctx / watch, caps, _cleaned, _mirror_rel, _ga_suspended).  Physics runs on the main thread via ``q``."""

    # ---------------------------------------------------------------- hooks of the body's episode class
    def _action_frame(self):
        raise NotImplementedError

    def _own_prims(self) -> list:
        return []

    def _state_now(self) -> dict:
        raise NotImplementedError

    def _readout(self) -> dict:
        raise NotImplementedError

    def _final(self) -> dict:
        raise NotImplementedError

    # ---------------------------------------------------------------- plumbing
    def _main(self, fn, *a, **k):
        if self.q.on_owner():
            return fn(*a, **k)
        return self.q.submit(fn, *a, timeout=3600.0, **k)

    def _in_action_frame(self, fn):
        """(main thread) fn() with rua.isaac.observe.T_world_base answering this episode's action frame (self._action_frame()) for its
        scene - the step facts, the clearance text and TruthSource put every point and direction they give into 'the action frame'
        through it - and the body's own prims (self._own_prims()) skipped as obstacles.  Both module attributes are restored after fn."""
        from rua.isaac import clearance as CL
        from rua.isaac import observe as OB

        T, orig, inner = self._action_frame(), OB.T_world_base, self.inner
        skip0 = CL._skip
        roots = list(self._own_prims())

        def T_world_base(i):
            return T.copy() if i is inner else orig(i)

        def _skip(i, names, _s0=skip0):              # bridges1 U14: the body's own links are no obstacle
            out = _s0(i, names)
            return out + [p for p in roots if p not in out] if i is inner else out

        OB.T_world_base = T_world_base
        CL._skip = _skip
        try:
            return fn()
        finally:
            OB.T_world_base = orig
            CL._skip = skip0

    # ---------------------------------------------------------------- the skill packs' scene hooks
    def _tongs_start(self, cls, cid, plan):
        """12-13 (amendment TG): the tongs episode of a pick / place the scene's own executor does with a kit's tongs (Matterix
        tools_extra.tongs_step), or None."""
        inner = self.inner
        if cls == "place" and not cid:
            try:
                h = inner.holding()
                cid = inner.scene.cid_of.get(h, h) if h else None
            except Exception:  # noqa: BLE001
                cid = None
        if not cid or not getattr(getattr(inner, "scene", None), "tongs_places", None) or not hasattr(inner, "_tongs_joint_on"):
            return None
        from rua.isaac import tongs_rua as TG

        try:
            t = TG.TongsUse(self, cls, cid, plan)
        except Exception as exc:  # noqa: BLE001 - recorded; the verb runs as a plain pick / place
            self.tongs_error = f"{type(exc).__name__}: {exc}"[:300]
            return None
        return None if t.error == "not a tongs step" else t

    def _boat_start(self, cls, cid, plan):
        """12-13 (amendment TW): the tweezers episode of a pick / place whose item the scene's own verb moves with the tweezers
        (Matterix tools.is_boat), or None (any other item; a place of an item that is not in the tweezers' tips)."""
        inner = self.inner
        if cls == "place" and not cid:
            try:
                h = inner.holding()
                cid = inner.scene.cid_of.get(h, h) if h else None
            except Exception:  # noqa: BLE001
                cid = None
        if not cid or not getattr(inner, "tool_list", None) or not hasattr(inner, "_boat_spec"):
            return None
        try:
            from matterix_tasks.chemlab_embodied import tools as T

            typ = (inner.scene.spec.containers.get(cid) or {}).get("type")
            if not T.is_boat(typ):
                return None
        except Exception:  # noqa: BLE001
            return None
        from rua.isaac import boat_rua as BR

        try:
            b = BR.BoatTweezers(self, cls, cid)
        except Exception as exc:  # noqa: BLE001 - recorded in the read-out context; the verb runs as a plain pick / place
            self.boat_error = f"{type(exc).__name__}: {exc}"[:300]
            return None
        if cls == "place" and not b.error and not b.used:
            return None                                    # not in the tips: the plain place
        return b

    def _mirror_release(self, iid, gesture) -> list:
        """12-12 (amendment HS-6): as the gold's GestureRunner._run_once (Matterix gestures.py, CHEMLAB_MIRROR_RELEASE, default on): while
        the hand works a bridged slide / swing joint, its BridgedJointSync rows (the text world's mirror) are out of the sync, so the
        mirror's hold at the world's value (joint_coupling row 537) does not pin the part the hand moves.  Put back by _mirror_rearm at the
        end of the verb exactly as the gold does.  -> descriptions of the released rows (empty: nothing to release)."""
        if not isinstance(gesture, dict) or gesture.get("kind") not in ("slide", "swing") or not gesture.get("joint"):
            return []
        if os.environ.get("CHEMLAB_MIRROR_RELEASE", "1") != "1":
            return []
        try:
            runner = self.inner.attach_gestures().runner
            rel = runner._mirror_rows(iid, gesture["joint"])
        except Exception as exc:  # noqa: BLE001 - no runner / no articulation: nothing released, recorded
            return [f"not released: {type(exc).__name__}: {exc}"[:200]]
        for sem, r in rel:
            sem._resolved = [x for x in sem._resolved if x is not r]
        self._mirror_rel = [(runner, iid, gesture["joint"], sem, r) for sem, r in rel]
        return [f"{type(sem).__name__}:{r.get('joint')} ({r.get('mode', 'both')})" for sem, r in rel]

    def _mirror_rearm(self):
        """The rows _mirror_release took out go back with last_sent = the joint's value now and q_prev cleared (gestures._run_once)."""
        rel, self._mirror_rel = list(self._mirror_rel or []), []
        for runner, iid, joint, sem, r in rel:
            try:
                v = runner.joint_value(iid, joint)
            except Exception:  # noqa: BLE001
                v = None
            if v is not None:
                r["last_sent"] = [v] * len(r.get("last_sent") or [None])
            r["q_prev"] = None
            if not any(x is r for x in sem._resolved):
                sem._resolved.append(r)

    def _clamp_auto(self, what, cid, n, loc):
        """12-10 (amendment CL): the decapping clamp's own drive around a verb, as the scene's scripted verbs run it (executor _dclamp_*):
        'hold' (uncap / recap of a container standing in a clamp: the jaws close on it and hold it), 'arm' (a place into a clamp: the
        jaws close when the held container arrives on the seat; finished at the read-out), 'pick' (a pick out of a holding clamp: the
        jaws open once the hand holds it).  Not a robot action; nothing when the place is not a clamp.  -> record or None."""
        import types

        inner = self.inner
        if not isinstance(loc, dict) or not hasattr(inner, "_dclamp_close"):
            return None
        try:
            t = inner.scene.target(dict(loc), cid)
        except Exception:  # noqa: BLE001
            return None
        tr = types.SimpleNamespace(target=t)
        try:
            if what == "hold":
                name = inner._dclamp_of(tr)
                if name is None:
                    return None
                r = inner._dclamp_close(name, n)
                return {"clamp": name, "what": what, "held": bool(r.get("held")), "why": r.get("why")}
            if what == "arm":
                name = inner._dclamp_arm(tr, n)
                if name is None:
                    return None
                self._clamp_arm = (name, n)
                return {"clamp": name, "what": what}
            if what == "pick":
                name = inner._dclamp_pick(tr, n)
                return None if name is None else {"clamp": name, "what": what}
        except Exception as exc:  # noqa: BLE001 - the clamp drive is the scene's; a failure is recorded, the verb goes on
            return {"what": what, "error": f"{type(exc).__name__}: {exc}"[:200]}
        return None

    # ---------------------------------------------------------------- press tools (12-09 WT-2)
    def _press_tools(self) -> list:
        """[(cid, scene name, catalogue entry)] of the scene's objects of labware class press_tool that have a measured tip."""
        if getattr(self, "_ptools", None) is None:
            out = []
            try:
                from matterix_tasks.chemlab_embodied import crosswalk as X

                idx = X.labware_index()
                sc = self.inner.scene
                for cid, name in sorted((getattr(sc, "containers", {}) or {}).items()):
                    e = idx.get((getattr(sc, "assets", {}) or {}).get(name, "")) or {}
                    if e.get("class") == "press_tool" and e.get("press_tip_m"):
                        out.append((cid, name, e))
            except Exception:  # noqa: BLE001
                out = []
            self._ptools = out
        return self._ptools

    def _held_press_tool(self):
        """The press tool the body holds now (the scene's held(), as the pick read-out), or None."""
        for cid, name, e in self._press_tools():
            try:
                if self.inner.held(name):
                    return {"cid": cid, "name": name, "tip_local": [float(c) for c in e["press_tip_m"]],
                            "tip_r_m": float(e.get("press_tip_r_m") or 0.0)}
            except Exception:  # noqa: BLE001
                continue
        return None

    def _tool_tip_w(self, tool):
        """(tip xyz, unit direction body centre -> tip) of the tool, env frame, from the tool's own body now."""
        import numpy as np

        from rua.isaac import observe as OB

        p, q = self.inner.pose(tool["name"])
        Rw = OB.qmat([float(c) for c in q])
        tl = np.array(tool["tip_local"], dtype=float)
        return np.array([float(c) for c in p]) + Rw @ tl, Rw @ (tl / max(np.linalg.norm(tl), 1e-9))

    def _tool_end_w(self):
        """PressWatch: the held press tool's tip (env frame), or None (then the body's pressing end is used)."""
        t = self._held_press_tool()
        return None if t is None else tuple(float(c) for c in self._tool_tip_w(t)[0])

    # ---------------------------------------------------------------- the route twins
    def step_facts_raw(self):
        """The step's physical facts (rua.isaac.step_facts -> the class's skill pack) in this episode's action frame."""
        from rua.isaac import step_facts as SF

        return self._main(lambda: self._in_action_frame(lambda: SF.step_facts(self)))

    def facts(self):
        return self.step_facts_raw()

    def state(self) -> dict:
        return self._main(self._state_now)

    def check(self) -> dict:                   # {readout}
        if self.final is not None:
            return {"readout": self.final}
        r = self._main(self._readout)
        r["final"] = False
        return {"readout": r}

    def truth(self, queries: list, camera: str = "scene", oracle: bool = False) -> dict:
        from rua.isaac.truth import TruthSource

        cont = (self.ctx or {}).get("container") or (self.step or {}).get("container")       # bridges1 U13: the verb's own container
        return self._main(lambda: self._in_action_frame(
            lambda: TruthSource(self.inner, oracle=oracle, container=cont).scene_graph(queries, None, cameras={})))

    def diagnostics(self) -> dict:             # train only (SplitViolation otherwise)
        from rua import splits as SPL
        from rua.isaac import observe as OB

        if self.split != "train":
            raise SPL.SplitViolation(f"diagnostics are for training episodes only (this one is {self.split})")
        sid = self.step.get("id") or ""
        if sid:
            SPL.assert_train(sid, self.split, shakedown_ok=True)      # split is 'train' only in a no-model infra episode

        def f():
            r = self.final or dict(self._readout(), final=False)
            inv = [CH.scene_name(self.inner, self.ctx.get("container"))] if self.ctx.get("container") else []
            poses = {}
            for n in inv:
                if n:
                    p, q = self.inner.pose(n)
                    poses[n] = {"pre": (self.ctx.get("pre_pos") or {}).get(n), "post": OB._r(p) + OB._r(q, 5)}
            return {"readout": r, "poses": poses, "primitives": self.log[-60:], "ik_model": getattr(self, "ik_cal", None),
                    "gold_call": {k: self.step.get(k) for k in ("verb", "args", "gold_skill", "gold_message")},
                    "collateral_baseline": len(self.ctx.get("collateral") or {})}
        return self._main(f)

    def _cleanup(self):
        """12-12 (amendment HS-1): what this episode changed in the scene for its own duration goes back, exactly once, however the verb
        ends (done / cap inside act, end(), close() by the host, a failed start): the container's hold start (uncap / recap suspend
        it), the plug-in hold (PL), the tool work-check recorder (TL), the bridged-joint mirror rows (HS-6)."""
        if self._cleaned:
            return
        self._cleaned = True

        def f():
            errs, done_ = [], []
            if getattr(self, "plug", None) is not None:      # 12-10 PL
                try:
                    self.plug.finish()
                    done_.append("plug")
                except Exception as exc:  # noqa: BLE001
                    errs.append(f"plug: {type(exc).__name__}: {exc}")
            if getattr(self, "tooluse", None) is not None:   # 12-10 TL: the work-check recorder off
                try:
                    self.tooluse.finish()
                    done_.append("tooluse")
                except Exception as exc:  # noqa: BLE001
                    errs.append(f"tooluse: {type(exc).__name__}: {exc}")
            if getattr(self, "tongs", None) is not None:     # 12-13 TG: the containers' hold start back (suspended while tongs held)
                try:
                    self.tongs.finish()
                    done_.append("tongs")
                except Exception as exc:  # noqa: BLE001
                    errs.append(f"tongs: {type(exc).__name__}: {exc}")
            gs = getattr(self, "_ga_suspended", None)
            if gs:                                           # the container's hold start back as it was (uncap / recap)
                try:
                    gs[0]._suspend_start = gs[1]
                    done_.append(f"hold start of the container back to suspended={bool(gs[1])}")
                except Exception as exc:  # noqa: BLE001
                    errs.append(f"hold start: {type(exc).__name__}: {exc}")
                self._ga_suspended = None
            if getattr(self, "door_latch", None) is not None:   # a push-button door hangs free again before its mirror row is back
                try:
                    self.door_latch.finish()
                    done_.append("door latch")
                except Exception as exc:  # noqa: BLE001
                    errs.append(f"door latch: {type(exc).__name__}: {exc}")
            try:
                n_ = len(self._mirror_rel or [])
                self._mirror_rearm()
                if n_:
                    done_.append(f"{n_} mirror row(s) back in the sync")
            except Exception as exc:  # noqa: BLE001
                errs.append(f"mirror: {type(exc).__name__}: {exc}")
            self.cleanup_info = {"at_end": self.over, "done": done_, "errors": errs}
        try:
            self._main(f)
        except Exception as exc:  # noqa: BLE001 - a queue that is gone (host shutting down): nothing more to put back
            self.cleanup_info = {"at_end": self.over, "done": [], "errors": [f"queue: {type(exc).__name__}: {exc}"]}

    def end(self, reason: str = "done") -> dict:
        if self.over is None:
            self.over = reason
        try:
            if self.final is None:
                self.final = self._final()
        finally:
            self._cleanup()
        return self.final

    def close(self) -> dict:
        try:
            r = self.end("closed") if self.final is None else self.final
        finally:
            self._cleanup()                        # (idempotent) also when the read-out existed before close
        return {"readout": r, "primitives": len(self.log), "primitive_counts": dict(self.counts), "sim_s": round(self.sim_s, 3),
                "tool_presses": list(getattr(self, "tool_presses", []) or []), "cleanup": getattr(self, "cleanup_info", None),
                "wall_s": round(self.wall_prims, 2), "env_steps": self.env_steps,
                "wall_per_primitive_s": {c: round(sum(x["outcome"].get("wall_s", 0.0) for x in self.log if x["action"]["control"] == c) / n, 3)
                                         for c, n in self.counts.items()}}
