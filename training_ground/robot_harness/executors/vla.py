"""`vla` executor: a robot verb carried out by a VLA skill policy (pi0.5 served by SGLang) in the Isaac scene.

    chemlab validates the verb -> VLAExecutor.execute(verb, args, ctx)
        -> instruction(verb, plan, world)            one line, e.g. "pick up the 100 mL bottle diluent from hood_pad P2"
        -> IntegratedExecutor.execute(...) on a PolicyExecutor class (Matterix chemlab_embodied.agent_backend.policy_executor_class):
           the container verbs' arm motion (pick / place / pour / swirl / uncap / recap) is driven step by step by Pi05SkillPolicy:
               every `exec_horizon` control steps: frames (scene + wrist, 224 px) + robot state -> SGLang /v1/actions/generations
               -> an action chunk; each action -> SkillEnv's 7-d EE-delta action (m, rad; clipped 0.08 m / 0.5 rad) + gripper value
               -> the executor's IK controller -> CPU PhysX step
           until the policy's step budget for that motion; everything else of the verb (the world's validation, the executor's
           pre-checks, holds, clamps, the post-condition that decides success, the effect written to the ledger) stays the executor's.
        -> Outcome (ok | PICK_FAILED / MISPLACED / DROPPED / KNOCKED / UNCAP_FAILED ... from physics) -> Result.
    Verbs without a container skill (goto = base move to the station, instrument gestures, tool verbs) stay scripted.

pi0.5 *base* zero-shot: its action space is not this robot's (no fine-tune, no norm stats for a Franka EE-delta), so the mapping
below (``ActionMap``) is a fixed, documented plumbing choice; the base model will mostly fail and the failures come back as the
executor's physical codes.  That is what acceptance asks of this backend (the verb -> skill -> physics -> ledger loop, failure codes).

Frames: from the env's frame source (envs/embodied/frames.py); on the H200 host that is the marked PLACEHOLDER (no RT cores); real
frames come from the RTX render path (5090 / vast).
"""
from __future__ import annotations

import base64
import io
import json
import time
import urllib.request

import numpy as np

from .base import Ctx, Result
from .scripted import ScriptedExecutor

SKILL_VERBS = ("pick", "place", "pour", "swirl", "uncap", "recap")


def _name(world, cid):
    try:
        c = world.container(cid)
        return "%s %s" % (c.info.get("name") or c.family or "container", cid)
    except Exception:  # noqa: BLE001
        return str(cid)


def instruction(verb, args, plan, world) -> str:
    """The one-line skill instruction for a verb (what a VLA skill policy is conditioned on)."""
    p = plan or {}
    c = p.get("container") or (args[0] if args else "")
    if verb == "pick":
        return "pick up the %s from %s" % (_name(world, c), p.get("from_text") or "where it stands")
    if verb == "place":
        return "place the %s at %s" % (_name(world, c), p.get("to_text") or (args[0] if args else "its target"))
    if verb == "pour":
        return "pour from the %s into %s" % (_name(world, p.get("source") or c), _name(world, p.get("target")))
    if verb == "uncap":
        return "unscrew and remove the cap of the %s" % _name(world, c)
    if verb == "recap":
        return "screw the cap back onto the %s" % _name(world, c)
    if verb == "swirl":
        return "swirl the %s gently" % _name(world, c)
    return "%s %s" % (verb, " ".join(str(a) for a in args))


class ActionMap:
    """pi0.5 action (D-dim, model space) -> SkillEnv action (7): [dx, dy, dz, rx, ry, rz] * scales in the robot base frame, gripper:
    a[6] > 0 -> open (1.0), else contact close (-2.0, the hand's grasp).  A plumbing mapping for the base model (module doc)."""

    def __init__(self, pos_scale=0.01, rot_scale=0.05):
        self.pos_scale, self.rot_scale = float(pos_scale), float(rot_scale)

    def __call__(self, a) -> np.ndarray:
        a = np.asarray(a, dtype=np.float32).reshape(-1)
        a = np.pad(a, (0, max(0, 7 - a.size)))
        out = np.zeros(7, np.float32)
        out[:3] = np.clip(a[:3], -1, 1) * self.pos_scale
        out[3:6] = np.clip(a[3:6], -1, 1) * self.rot_scale
        out[6] = 1.0 if a[6] > 0 else -2.0
        return out


class Pi05Client:
    """SGLang 0.5.23 multimodal_gen action endpoint (JSON envelope; images as base64 PNG, state as a float list)."""

    def __init__(self, url="http://127.0.0.1:30160", model=None, steps=10, timeout_s=120.0):
        self.url, self.model, self.steps, self.timeout_s = url.rstrip("/"), model, int(steps), float(timeout_s)
        self.calls, self.ms = 0, []

    @staticmethod
    def _png(arr):
        from PIL import Image

        b = io.BytesIO()
        Image.fromarray(np.asarray(arr, dtype=np.uint8)).save(b, format="PNG")
        return {"b64_json": base64.b64encode(b.getvalue()).decode()}

    def metadata(self):
        with urllib.request.urlopen(self.url + "/v1/actions/metadata", timeout=10) as r:
            return json.loads(r.read())

    def chunk(self, task: str, images: dict, state) -> np.ndarray:
        if self.model is None:
            try:
                md = self.metadata()
                self.model = md.get("model") or md.get("model_path") or (md.get("data") or [{}])[0].get("id") or "pi05"
            except Exception:  # noqa: BLE001
                self.model = "pi05"
        payload = {"model": self.model,
                   "input": {"task": task, "observation": {"images": {k: self._png(v) for k, v in images.items()},
                                                           "state": {"values": [float(x) for x in state], "dtype": "float32"}}},
                   "parameters": {"num_inference_steps": self.steps},
                   "runtime": {"output_format": "list", "response_format": "envelope", "return_timing": True}}
        t0 = time.time()
        req = urllib.request.Request(self.url + "/v1/actions/generations", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            out = json.loads(r.read())
        self.calls += 1
        self.ms.append(1e3 * (time.time() - t0))
        return np.asarray(_find_actions(out), dtype=np.float32)


def _find_actions(d):
    """The action chunk (H, D) in an SGLang response, whatever the envelope nesting."""
    if isinstance(d, dict):
        for k in ("actions", "action", "output", "data", "result"):
            if k in d:
                v = d[k]
                if isinstance(v, dict) and ("values" in v or "data" in v):
                    arr = np.asarray(v.get("values", v.get("data")), dtype=np.float32)
                    return arr.reshape(v["shape"]) if v.get("shape") else arr
                try:
                    return _find_actions(v)
                except ValueError:
                    continue
        raise ValueError("no actions in response keys %s" % list(d)[:10])
    if isinstance(d, list):
        if d and isinstance(d[0], (int, float)):
            return [d]
        if d and isinstance(d[0], list) and d[0] and isinstance(d[0][0], (int, float)):
            return d
        for v in d:
            try:
                return _find_actions(v)
            except ValueError:
                continue
    raise ValueError("no actions in response")


class Pi05SkillPolicy:
    """A SkillEnv-style skill policy (``start(ctx)``, ``act(obs) -> (7)``, ``done``, ``ok``, ``phase()``) backed by pi0.5."""

    def __init__(self, client: Pi05Client, frame_source, budget_steps=240, exec_horizon=10, action_map=None, cams=("base_0_rgb", "left_wrist_0_rgb")):
        self.client, self.frames = client, frame_source
        self.budget, self.h = int(budget_steps), int(exec_horizon)
        self.amap = action_map or ActionMap()
        self.cams = cams
        self.instruction = "do the task"
        self.log = []

    def start(self, ctx):
        self.ctx = ctx
        self.ex = ctx["ex"]
        self.queue, self.n, self.done, self.ok, self.err = [], 0, False, False, None
        self.rec = {"verb": ctx.get("verb"), "instruction": self.instruction, "chunks": 0, "steps": 0, "error": None}
        self.log.append(self.rec)
        return self

    def _state(self, obs):
        r = obs.get("robot") or {}
        s = np.zeros(32, np.float32)
        q = np.asarray(r.get("joint_pos", np.zeros(7)), np.float32)[:7]
        s[:q.size] = q
        s[7] = float(r.get("gripper_width", 0.0))
        return s

    def act(self, obs):
        if not self.queue:
            try:
                arr = self.frames.arrays(self.ex) if self.frames is not None else {}
                imgs = {self.cams[0]: arr.get("scene", np.zeros((224, 224, 3), np.uint8)),
                        self.cams[1]: arr.get("wrist", np.zeros((224, 224, 3), np.uint8))}
                ch = self.client.chunk(self.instruction, imgs, self._state(obs))
                ch = ch.reshape(-1, ch.shape[-1]) if ch.ndim >= 2 else ch.reshape(1, -1)
                self.queue = [self.amap(a) for a in ch[: self.h]]
                self.rec["chunks"] += 1
            except Exception as exc:  # noqa: BLE001 - a server failure ends this motion (the executor reports the verb's code)
                self.err = "%s: %s" % (type(exc).__name__, exc)
                self.rec["error"] = self.err
                self.done, self.ok = True, False
                return np.zeros(7, np.float32)
        a = self.queue.pop(0)
        self.n += 1
        self.rec["steps"] = self.n
        if self.n >= self.budget:
            # the budget is used: the motion ends and the executor's post-condition (physics) decides success
            self.done, self.ok = True, True
        return a

    def phase(self):
        return "vla:%d" % (self.n // max(1, self.h))


class VLAExecutor(ScriptedExecutor):
    name = "vla"
    wants_skill_policy = True      # the host builds the executor class through agent_backend.policy_executor_class

    def __init__(self, url="http://127.0.0.1:30160", model=None, steps=10, budget_steps=240, exec_horizon=10, pos_scale=0.01, rot_scale=0.05,
                 **cfg):
        super().__init__(**cfg)
        self.client = Pi05Client(url, model, steps)
        self.policy = Pi05SkillPolicy(self.client, None, budget_steps, exec_horizon, ActionMap(pos_scale, rot_scale))

    def bind(self, inner, frame_source=None):
        super().bind(inner, frame_source)
        self.policy.frames = self.frame_source
        if inner is not None:
            from matterix_tasks.chemlab_embodied.agent_backend import SkillAction

            inner.skill_policy = self.policy
            inner.skill_action = SkillAction(inner.env, 0.08, 0.5)
        return self

    def start_episode(self, task_id, world, episode_dir, info):
        super().start_episode(task_id, world, episode_dir, info)
        self.policy.log = []
        self.client.calls, self.client.ms = 0, []

    def execute(self, verb, args, ctx: Ctx) -> Result:
        k0 = len(self.policy.log)
        if verb in SKILL_VERBS:
            self.policy.instruction = instruction(verb, args, ctx.plan, ctx.world)
        res = super().execute(verb, args, ctx)
        motions = self.policy.log[k0:]
        res.details["skill"] = "vla" if verb in SKILL_VERBS else "scripted"
        if verb in SKILL_VERBS:
            res.details["vla"] = {"instruction": self.policy.instruction, "motions": motions,
                                  "chunks": sum(m["chunks"] for m in motions), "steps": sum(m["steps"] for m in motions)}
        return res

    def end_episode(self, summary):
        out = super().end_episode(summary)
        ms = sorted(self.client.ms)
        out.update(vla_chunks=self.client.calls, vla_latency_ms_p50=ms[len(ms) // 2] if ms else None,
                   vla_errors=sorted({m["error"] for m in self.policy.log if m.get("error")})[:5],
                   vla_motions=len(self.policy.log))
        return out
