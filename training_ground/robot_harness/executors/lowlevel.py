"""`lowlevel` executor: the RoboWild-style comparison backend.  The LLM moves the arm itself with low-level tools
(profiles/lowlevel.py): ``move_robot(goals)``, ``gripper(command)``, ``get_image(camera)``, ``robot_state()``; the chemlab robot
verbs it still types (``chemlab robot pick X`` ...) only *commit* what the arm physically did into the ledger:

    pick X          ok iff X is physically in the gripper now (IsaacExecutor.where / held: GraspAttach + fingers not shut);
                    else PICK_FAILED with X's physical location (the ledger follows the physics).
    place X at T    ok iff X is out of the hand and physically at T (the executor's own location read-out, same tolerances as the
                    scripted backend); else MISPLACED / DROPPED with where it really is.
    goto STATION    classical navigation: the base moves along the station table (the scripted executor's base move).
    other verbs     (uncap, pour, pipette, instruments, ...) run scripted (the scripted executor) - marked 'scripted_fallback' in
                    the call details; the low-level profile is a plumbing comparison for pick-and-place-type control.

Low-level tools act on the Isaac scene on the main thread through the executor's queue; poses are in the robot base frame
(metres, quaternion x, y, z, w - Isaac Lab 3.0 order).
"""
from __future__ import annotations

import math

from .base import Ctx, Result
from .scripted import ScriptedExecutor

COMMIT_VERBS = ("pick", "place")


def _t(v):
    return v.torch if hasattr(v, "torch") else v


class LowLevelExecutor(ScriptedExecutor):
    name = "lowlevel"
    hooks_instruments = False      # instrument operations stay remote (no gesture between the agent's own arm moves)

    def __init__(self, max_steps_per_goal=240, pos_tol_m=0.004, rot_tol_deg=3.0, **cfg):
        super().__init__(**cfg)
        self.max_steps = int(max_steps_per_goal)
        self.pos_tol, self.rot_tol = float(pos_tol_m), float(rot_tol_deg)
        self.grip = 1.0                # SkillEnv gripper value: 1 open, -2 contact close, 1 < v <= 2 opening of (v-1) x max width
        self.sa = None
        self.tool_log = []

    def bind(self, inner, frame_source=None):
        super().bind(inner, frame_source)
        self.sa = None
        return self

    def _sa(self):
        if self.sa is None:
            from matterix_tasks.chemlab_embodied.agent_backend import SkillAction

            self.sa = SkillAction(self.inner.env, 0.08, 0.5)
        return self.sa

    def _main(self, fn, *a):
        return self.inner.queue.submit(fn, *a, timeout=3600.0)

    # ---------------------------------------------------------------- chemlab verbs: commit what the arm did
    def execute(self, verb, args, ctx: Ctx) -> Result:
        if self.inner is None:
            return Result.failure("EXECUTOR_ERROR", "the embodied executor is not running (no Isaac scene bound).")
        if verb not in COMMIT_VERBS:
            res = super().execute(verb, args, ctx)
            if verb != "goto":
                res.details["scripted_fallback"] = True
            return res
        c = ctx.plan.get("container") or (args[0] if args else None)
        loc, text, _nums = self._main(self.inner.where, c)
        self.n_calls += 1
        if verb == "pick":
            if loc == {"robot": "gripper"}:
                return self._count(Result.success(details={"committed": "pick", "physical": True}))
            return self._count(Result.failure("PICK_FAILED", "%s is not in the gripper: it is %s." % (c, text),
                                              world_delta=None if loc is None or loc == ctx.plan.get("from") else {"location": loc, "container": c}))
        want = ctx.plan.get("to")
        if loc == {"robot": "gripper"}:
            return self._count(Result.failure("MISPLACED", "%s is still in the gripper (open the gripper at the target first)." % c))
        if loc is not None and want is not None and all(loc.get(k) == want.get(k) for k in want):
            return self._count(Result.success(details={"committed": "place", "physical": True}))
        code = "DROPPED" if (loc or {}).get("place") == "floor" or loc is None else "MISPLACED"
        return self._count(Result.failure(code, "%s is %s, not at %s." % (c, text, ctx.plan.get("to_text")),
                                          world_delta={"location": loc if loc is not None else "floor", "container": c}))

    def _count(self, res):
        self.codes[res.status] = self.codes.get(res.status, 0) + 1
        return res

    # ---------------------------------------------------------------- low-level tools (profiles/lowlevel.py)
    def _state(self):
        import numpy as np

        from matterix_tasks.chemlab_embodied.agent_backend import skill_obs

        ex = self.inner
        ex.skill_action = self._sa()
        if ex.obs is None:
            ex.obs = ex.env.observation_manager.compute()
        o = skill_obs(ex, "lowlevel", {})
        objs = []
        for cid, pose in zip(o["objects"]["ids"], o["objects"]["poses"]):
            if float(np.linalg.norm(pose[:3])) < 1.2:          # what is within the arm's reach from the base
                objs.append({"id": cid, "xyz": [round(float(v), 4) for v in pose[:3]], "quat_xyzw": [round(float(v), 4) for v in pose[3:]]})
        ee = o["robot"]["ee_pose"]
        return {"station": getattr(ex, "station", None), "holding": ex.holding(),
                "ee_xyz": [round(float(v), 4) for v in ee[:3]], "ee_quat_xyzw": [round(float(v), 4) for v in ee[3:]],
                "gripper_width_m": round(float(o["robot"]["gripper_width"]), 4),
                "joint_pos": [round(float(v), 3) for v in o["robot"]["joint_pos"]], "objects_in_reach_base_frame": objs[:40]}

    def _move(self, goals, grip=None):
        import torch

        ex = self.inner
        sa = self._sa()
        ex.skill_action = sa
        out = []
        g = self.grip if grip is None else grip
        for gl in goals:
            p_t = torch.tensor([gl["xyz"]], dtype=torch.float32)
            p0, q0 = sa.ee_b()
            q_t = torch.tensor([gl["quat_xyzw"]], dtype=torch.float32) if gl.get("quat_xyzw") else q0.clone().cpu()
            p_t, q_t = p_t.to(p0.device), q_t.to(p0.device)
            n, err_p, err_r = 0, None, None
            with torch.inference_mode():
                while n < self.max_steps:
                    a = sa.abs_action(p_t, q_t, torch.tensor([g], dtype=torch.float32, device=p0.device))
                    ex.step(a)
                    n += 1
                    p, q = sa.ee_b()
                    err_p = float((p - p_t).norm())
                    dot = float((q * q_t).sum().abs().clamp(max=1.0))
                    err_r = math.degrees(2 * math.acos(dot))
                    if err_p < self.pos_tol and err_r < self.rot_tol:
                        break
            out.append({"goal": gl, "reached": bool(err_p is not None and err_p < self.pos_tol and err_r < self.rot_tol), "steps": n,
                        "pos_err_mm": round(1e3 * err_p, 1) if err_p is not None else None,
                        "rot_err_deg": round(err_r, 2) if err_r is not None else None, "sim_s": round(n * ex.dt, 2)})
            if not out[-1]["reached"]:
                break
        return out

    def _gripper(self, cmd):
        if cmd == "open":
            self.grip = 1.0
        elif cmd == "close":
            self.grip = -2.0
        else:
            w = float(cmd)
            from matterix_tasks.chemlab_embodied import gripper_width as GW

            self.grip = 1.0 + max(0.0, min(1.0, w / float(getattr(GW, "WIDTH_MAX_M", 0.08))))
        import torch

        ex, sa = self.inner, self._sa()
        p0, q0 = sa.ee_b()
        with torch.inference_mode():
            for _ in range(40):                       # ~1.3 s: the fingers travel (Franka Hand 0.05 m/s per finger)
                ex.step(sa.abs_action(p0, q0, torch.tensor([self.grip], dtype=torch.float32, device=p0.device)))
        return [{"grip_value": self.grip, "steps": 40}]

    def tool_call(self, tool, args, ctx: Ctx) -> dict:
        """One low-level tool call (host /lowlevel).  Returns {'text': ..., 'frames': [...], 'state': {...}}."""
        if self.inner is None:
            return {"error": "no Isaac scene bound"}
        rec = {"tool": tool, "args": args}
        try:
            if tool == "robot_state":
                st = self._main(self._state)
                out = {"text": "robot state (base frame, m / xyzw): %s" % st, "state": st}
            elif tool == "move_robot":
                goals = args.get("goals") or []
                if isinstance(goals, dict):
                    goals = [goals]
                for gl in goals:
                    if not (isinstance(gl, dict) and isinstance(gl.get("xyz"), list) and len(gl["xyz"]) == 3):
                        return {"error": "move_robot: goals = [{xyz: [x, y, z], quat_xyzw?: [x, y, z, w]}, ...] in the base frame"}
                res = self._main(self._move, goals)
                st = self._main(self._state)
                ok = all(r["reached"] for r in res) and len(res) == len(goals)
                out = {"text": "%s: %s; now ee %s, holding %s" % ("reached" if ok else "NOT reached", res, st["ee_xyz"], st["holding"]),
                       "result": res, "state": st}
            elif tool == "gripper":
                cmd = str(args.get("command", "close"))
                res = self._main(self._gripper, cmd)
                st = self._main(self._state)
                out = {"text": "gripper %s: width %.4f m, holding %s" % (cmd, st["gripper_width_m"], st["holding"]), "result": res, "state": st}
            elif tool == "get_image":
                fr = self._main(lambda: self.look_frames(args.get("camera") or "scene", ctx))
                out = {"text": "%d frame(s)%s" % (len(fr), " (PLACEHOLDER: no render on this host)" if getattr(self.frame_source, "name", "") == "placeholder" else ""),
                       "frames": [f.to_json() for f in fr]}
            else:
                return {"error": "unknown low-level tool %r (move_robot, gripper, get_image, robot_state)" % tool}
        except Exception as exc:  # noqa: BLE001 - a tool failure is the agent's reply, not a crash
            out = {"text": "tool error %s: %s" % (type(exc).__name__, exc), "error_kind": type(exc).__name__}
        rec["text"] = out.get("text", "")[:500]
        self.tool_log.append(rec)
        return out

    def end_episode(self, summary):
        out = super().end_episode(summary)
        out["lowlevel_tool_calls"] = len(self.tool_log)
        return out
