"""`rua` executor (B5, rua/CONTRACT.md section 7): a whole L4/L5 episode in which every `chemlab robot <verb>` is carried out by the
FROZEN policy program of that verb's class (rua/results/<round>/programs/<class>/frozen.py) through the rua runtime, against the
same host, and then committed to the ledger by the physical read-out.

    chemlab validates the verb -> WorldHook -> RuaExecutor.execute(verb, args, ctx)
        class of the verb (goto -> base, pick, place, uncap, recap, pour, pipette; instrument gestures press -> press,
        slide / swing -> door)
        frozen program of that class?
          yes -> one program episode: X-Harness ProgramHost (an earlier check + deadlines), set_task(instruction, obs, vision) /
                 get_action / update_step, every action through rua.api.validate_action, one session.act per primitive,
                 caps MAX_PRIMITIVES / STEP_WALL_S; then the class check (session.check) -> readout
                 commit: pick / place = the lowlevel rule (executors/lowlevel.py: IsaacExecutor.where(X)); other classes =
                 readout.success; failure code = the readout's code (a physical fact)
          no  -> fallback 'refuse' (default): NO_PROGRAM, nothing moved
                 fallback 'scripted': the scripted gesture / verb runs; the call is marked scripted_fallback (own column)

Sessions (where a program episode runs):
    'isaac' (default, inside the B1 host process): rua.isaac.primitives.RuaSession(inner, step_task=..., ...) on the live scene
    'http'  (CPU plumbing with the B2 mock host): rua.api.HostClient.reset(<mock step task of the class>) per verb; the
            commit is the mock readout (no ledger physics); the non-program verbs go to `fallback_backend` (default 'mock' =
            robot_harness's chemlab MockExecutor at rate 0)

Honesty: obs never carries the pose packet; perception is rua.perception.make(<mode>) and every row records perception_mode and
frame_mode; truth perception / placeholder frames / mock backend make every row a plumbing row (rua.rows.is_plumbing).
policy 'frozen' (default): no model is called here: programs run offline (exec_mode 'offline').

policy 'session' (round 1209_1749, rua/CONTRACT.md amendment WT; isaac session only): a verb of class pick / place / door /
press (session_classes) is carried out by a LIVE session-mode RUA: the RuaSession on the live scene (no reset) is attached to the
host's /rua/* routes (rua/isaac/verb_attach.py) and one `python -m rua.wholetask.verb_session` process (rua-xharness venv) runs
rua/evolve/session.py's SessionEpisode on it (Opus 5.5 medium through Claude Code, the round's call log / budget); then the same
commit as the frozen path (pick / place: the lowlevel where() rule; door / press: readout.success, failure code = readout.code).
Every other verb (goto = base, pour, uncap, recap, pipette, knob, valve, ...) follows `fallback` (scripted -> marked
scripted_fallback).  Exec mode 'session'; per-verb records carry the RUA's turns / model calls / call ids.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

from .base import Ctx, Executor, Result
from .lowlevel import LowLevelExecutor
from .scripted import ScriptedExecutor

FALLBACKS = ("refuse", "scripted")
VERB_CLASS_OF = {"goto": "base", "pick": "pick", "place": "place", "uncap": "uncap", "recap": "recap", "pour": "pour",
                 "pipette": "pipette",
                 # 12-10 (rua/CONTRACT.md amendment AR): the robot plug-in verbs that are arm work
                 "valve": "valve", "regulator": "regulator", "connect": "connect", "disconnect": "disconnect", "scrape": "scrape",
                 "swirl": "swirl"}                  # 12-10 (amendment SW)
GESTURE_CLASS_OF = {"press": "press", "slide": "door", "swing": "door", "knob": "knob", "turn": "knob"}
PLACE_WORDS = ("at", "on", "in", "into", "to")
PORT_VERBS = ("connect", "disconnect")       # 12-11 (amendment PF): their args are ports, not containers the hand takes
# http session (B2 mock host): the stand-in step task of each class (rua/mock_host/world.py; n < 100 train, >= 100 test)
MOCK_STAND_INS = {"train": {"pick": "mock/1/pick", "place": "mock/2/place", "press": "mock/3/press", "door": "mock/4/door"},
                  "test": {"pick": "mock/101/pick", "place": "mock/102/place", "press": "mock/103/press", "door": "mock/104/door"}}
# policy 'session': the classes a live session-mode RUA carries out, and its defaults
SESSION_CLASSES = ("pick", "place", "door", "press")
# 12-10 (amendment AR): every class that has a physical read-out on the host and a RUA (no scripted stand-in for these)
RUA_SESSION_CLASSES = ("pick", "place", "door", "press", "base", "uncap", "recap", "pour", "valve", "regulator", "part", "knob",
                       # 12-10 (amendments PL, TL, SW, round 1210_2158): plug-in tube ends, tool use, swirl
                       "connect", "disconnect", "pipette", "scrape", "swirl")
SESSION_DEFAULTS = {"round": None, "turns": 20, "turns_by_class": {"press": 40, "pipette": 30, "scrape": 60, "connect": 30, "disconnect": 30}, "prims": 12, "max_calls": 400, "truth_tools": True, "truth_noise": "detector",
                    "python": sys.executable, "timeout_s": 5400.0, "caller": "INT",
                    "allow_test": False, "backend": "claude_code"}
SESSION_PROGRAM_ID = "session/claude-opus-5-5-medium"
WT_ID_BASE = 9000



# 12-19 (park the Franka): this executor drives the Franka's RUA session (rua.isaac.primitives.RuaSession), its X-Harness contract
# (rua.xh.contract) and the whole-task verb processes (rua.wholetask), all moved to _parked/franka_panda_2f/ (project decision: the
# two new bodies, rua/host2, start every episode at a task's first step).  The calls below that need them raise this, plainly.
FRANKA_PARKED = ("the Franka RUA path is parked (12-19): %s moved to _parked/franka_panda_2f/ (see its README.txt); live code never "
                 "imports from there - the two-handed bodies are served by rua/host2")


def _franka_parked(what):
    raise RuntimeError(FRANKA_PARKED % what)


# 12-19 (whole task on host2): policy 'session' on a host2 host - the verb's session is the acting body's TwoHandSession on the live
# scene (rua/host2/verb_host.py), worked by the two-handed step session (python -m rua.host2.wholetask verb, rua/host2/step_session.py)
class _Host2Done(Exception):
    pass


def _host2():
    from rua.host2 import verb_host as VH
    return VH.available()


def _va_attach(sess, meta):
    from rua.isaac import verb_attach as VA
    return VA.attach(sess, meta)


def _va_detach(ep):
    from rua.isaac import verb_attach as VA
    return VA.detach(ep)


def _run_host2_verb(meta, cfg, sub):
    """One verb through the step session in its own process (matterix python, no Isaac) -> its row (end, turns, actions, ...).
    cfg backend: 'claude_code' / 'local_qwen' (a model: only when the project runs one), 'standin' (cfg standin_replies), 'spool'
    (cfg spool_dir: replies written by a person or a test)."""
    import subprocess
    from urllib.parse import urlparse

    from rua import REPO
    from rua.host2 import verb_host as VH
    be = str(cfg.get("backend") or "")
    if be == "standin":
        f = os.path.join(sub, "standin_replies.json")
        Path(f).write_text(json.dumps(list(cfg.get("standin_replies") or [])))
        model = "standin:" + f
    elif be == "spool":
        model = "spool:" + str(cfg.get("spool_dir") or os.path.join(sub, "spool"))
    else:
        model = be
    row_out = os.path.join(sub, "verb_row.json")
    py = str(cfg.get("python_host2") or sys.executable)
    cmd = [py, "-B", "-m", "rua.host2.wholetask", "verb", "--port", str(urlparse(VH.url()).port), "--meta", os.path.join(sub, "meta.json"),
           "--row-out", row_out, "--model", model, "--turns", str(int(cfg.get("turns") or 20))]
    env = {k_: os.environ[k_] for k_ in ("HOME", "PATH", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM") if k_ in os.environ}
    env.update(PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    with open(os.path.join(sub, "verb_session.log"), "w") as logf:
        p = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            p.wait(timeout=float(cfg.get("timeout_s") or 5400.0))
        except subprocess.TimeoutExpired:
            import signal
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            return {"end": "infra_error", "error": "the step session did not end within %s s" % cfg.get("timeout_s")}
    if not os.path.exists(row_out):
        return {"end": "infra_error", "error": "the step session ended (rc %s) without a row" % p.returncode}
    return json.loads(Path(row_out).read_text())

def _xh_path():
    from rua import REPO
    p = str(REPO / "third_party" / "x-as-policies")
    if p not in sys.path:
        sys.path.insert(0, p)


def _sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def load_frozen(programs_dir, classes=None, explicit=None):
    """{class: {source, path, program_id, evolution_round, sha256}} of the frozen programs present (B3 freezes them)."""
    from rua.api import VERB_CLASSES
    out = {}
    pd = Path(programs_dir)
    for c in (classes or VERB_CLASSES):
        p = Path((explicit or {}).get(c) or pd / c / "frozen.py")
        if not p.is_file():
            continue
        src = p.read_text()
        sha = _sha(src)
        entry = None
        man = p.parent / "FROZEN.json"                 # X-Harness write_frozen manifest (B3): the text must be the frozen one
        if man.is_file():
            try:
                entry = (json.loads(man.read_text()).get("programs") or {}).get(p.name)
            except ValueError:
                entry = None
            if entry is not None and entry.get("sha256") not in (None, sha):
                raise ValueError("%s differs from its FROZEN.json entry (sha256): not the frozen program" % p)
        pid, rnd = None, None
        for cand in sorted((pd / c).glob("r*_*.py")) if (pd / c).is_dir() else []:
            if cand.name != "frozen.py" and cand.read_text() == src:
                pid = "%s/%s" % (c, cand.stem)
                try:
                    rnd = int(cand.stem[1:].split("_", 1)[0])
                except ValueError:
                    rnd = None
        out[c] = {"source": src, "path": str(p), "program_id": pid or "%s/frozen_%s" % (c, sha[:8]), "evolution_round": rnd,
                  "sha256": sha, "author": (entry or {}).get("author")}
    return out


# ================================================================================================ the scene's inventory (Part 1)
def scene_spawn_set(task_id):
    """The containers the scene of `task_id` was built to hold: the world trace's containers_touched, exactly the set the host's
    HOST.build passes to WorldSpec.from_world(spawn=...) (robot_harness/envs/embodied/host.py).  None = no trace (every container)."""
    try:
        rh = sys.modules.get("rua_rh_host")
        tp = Path(rh.my.trace_dir) / ("world_trace_%s.json" % task_id) if rh is not None else None
        if tp is not None and tp.is_file():
            return set(json.loads(tp.read_text()).get("containers_touched") or {}) or None
    except Exception:  # noqa: BLE001 - no trace: every container
        return None
    return None


def install_scene_inventory(world, inner, spawn=None) -> set:
    """In an embodied episode the lab the scheduler sees must be the scene's physical objects.  The chemlab world keeps every container
    of the text lab (stock bottles, glassware cabinets ...), most without a body in the Isaac scene (only the gold trace's containers are
    spawned).  This hides the body-less ones from the robot-facing views of THIS world object: `chemlab list --inventory` (world.agent_list)
    and `chemlab robot look PLACE` (world.occupant, which also lets a free position be used) - instance attributes only; no chemlab file is
    changed and the ledger keeps them (instrument operations and the checker still see the text lab).  A robot verb naming one is refused
    by the executor as NOT_THERE (RuaExecutor.execute).  -> the set of hidden container ids.

    12-11 (amendment PF): `spawn` = the scene's own spawn set (scene_spawn_set).  A container of that set that the scene could not host
    (its place or its type has no body: the scene table's NOT HOSTED rows) is NOT hidden: the scripted path carries it symbolically
    (NOT_HOSTED) and the executor routes its verbs there (world.rua_not_hosted).  Hidden = no body AND outside the spawn set."""
    have = set((getattr(inner.scene, "containers", None) or {}).keys())
    allc = getattr(world, "containers", None) or {}
    absent = {cid for cid in allc if cid not in have and (spawn is None or cid not in spawn)}
    world.rua_not_hosted = frozenset(cid for cid in allc if cid not in have and spawn is not None and cid in spawn)
    if not absent:
        world.rua_absent = frozenset()
        return absent

    def agent_list(key=None):
        # chemlab world.World.agent_list (12-10 frozen copy), skipping the hidden containers BEFORE their agent_view is read (12-11: the
        # wrapper used to call the original, which read every container's agent_view - and a hidden container's agent_view raises
        # NOT_THERE (amendment PR-4): `chemlab list --inventory` then failed INTERNAL (WorldError) in every episode with a hidden item)
        out = []
        for c in world.containers.values():
            if c.id in absent:
                continue
            v = c.agent_view()
            if key is not None:
                loc = c.location
                st = world.station_of(loc)
                if key not in (loc.get("place"), loc.get("instrument"), st):
                    continue
            v["station"] = world.station_of(c.location)
            out.append(v)
        for bath in (getattr(world, "baths", None) or {}).values():
            if key is None or key in (bath.id, world.station_of({"place": bath.id})):
                out.append(bath.agent_row())
        return out

    def occupant(loc):
        # chemlab world.World.occupant (12-10 frozen copy), skipping the containers without a body
        for c in world.containers.values():
            if c.id in absent:
                continue
            l2 = c.location
            if loc.get("on"):
                if l2.get("on") == loc["on"] and l2.get("position") == loc.get("position"):
                    return c
                continue
            if loc.get("instrument"):
                if l2.get("instrument") == loc["instrument"] and l2.get("slot") == loc.get("slot"):
                    return c
            elif l2.get("place") == loc.get("place") and l2.get("position") == loc.get("position"):
                return c
        return None
    world.agent_list = agent_list
    world.occupant = occupant
    # 12-10 (amendment AR-2): `chemlab robot look X` of a hidden id printed its text record (it reads world.container(X).agent_view(),
    # and world.container is used by instrument code too, so it stays).  agent_view is read only by `robot look` and agent_list (chemlab
    # generic.py / world.py, 12-10 freeze), so the hidden containers' own agent_view raises the world's error instead (instance attribute)
    WorldError = None
    try:
        WorldError = type(world).__module__ and sys.modules[type(world).__module__].WorldError
    except Exception:  # noqa: BLE001
        WorldError = None
    for cid in absent:
        c = world.containers.get(cid)
        if c is None or WorldError is None:
            continue

        def _not_there(_cid=cid):
            raise WorldError("NOT_THERE", "%s is not physically in this lab: there is no such object in the scene." % _cid,
                             "see `chemlab list --inventory` for the containers and where they are.")
        try:
            c.agent_view = _not_there
        except Exception:  # noqa: BLE001 - a slotted object: the look stays as before (reported)
            pass
    # 12-11 (amendment PF): the robot's own verbs check reach before the executor is asked (`robot pick X` of a hidden X at another
    # station answered "X is at the storage ... goto storage first", leaking a place of an object that is not there, and a refusal
    # coming back from the executor is charged the verb's lab time).  The robot verbs of THIS world's robot (instance attributes)
    # refuse a hidden container first, with the world's own error: NOT_THERE, nothing changed, no lab time.
    rob = getattr(world, "robot", None)
    if rob is not None and WorldError is not None:
        def guard(name):
            orig = getattr(rob, name, None)
            if not callable(orig):
                return

            def wrapped(*a, **kw):
                for x in list(a) + list(kw.values()):
                    if isinstance(x, str):
                        for part in (x, x.split(":", 1)[0]):
                            if part in absent:
                                raise WorldError("NOT_THERE", "%s is not physically in this lab: there is no such object in the scene." % part,
                                                 "see `chemlab list --inventory` for the containers and where they are.")
                return orig(*a, **kw)
            wrapped.__wrapped__ = orig
            try:
                setattr(rob, name, wrapped)
            except Exception:  # noqa: BLE001
                pass
        for name in ROBOT_CONTAINER_VERBS:
            guard(name)
    world.rua_absent = frozenset(absent)
    return absent


# chemlab world/robot.py Robot methods whose string arguments name containers (12-10 freeze); goto / status take none
ROBOT_CONTAINER_VERBS = ("pick", "place", "uncap", "recap", "pour", "swirl", "vent", "drain", "fit_needle", "remove_needle", "fit_paper",
                         "scrape", "pipette")


# ================================================================================================ sessions
class _SessionAsClient:
    """A RuaSession seen through rua.api.HostClient's signatures (perception providers are written against the client)."""

    def __init__(self, sess):
        self.s = sess

    def observe(self, ep=None):
        return self.s.observe()

    def truth(self, ep, queries, camera="scene"):
        return self.s.truth(list(queries), camera)


class HttpVerbSession:
    """One program episode on an HTTP host (B2 mock host): reset to a stand-in step task of the class, then the routes."""

    def __init__(self, client, step_task_id, split):
        self.client = client
        r = client.reset(step_task_id, split)
        self.ep = r["ep"]
        self.reset_reply = r

    def observe(self):
        return self.client.observe(self.ep)

    def act(self, action):
        return self.client.act(self.ep, action)

    def check(self):
        return self.client.check(self.ep)

    def truth(self, queries, camera="scene"):
        return self.client.truth(self.ep, queries, camera)

    def close(self):
        return self.client.close(self.ep)

    def as_client(self):
        return self.client


# ================================================================================================ obs
def build_obs(observe_reply, frames, perception_mode, instruction, verb_class):
    """CONTRACT.md section 3: state + camera geometry + rendered frames.  The pose packet only reaches the frame provider."""
    st = dict(observe_reply.get("state") or {})
    cams_geo = observe_reply.get("cameras") or {}
    packet = observe_reply.get("pose_packet") or {}
    rendered = frames.render(packet, cams_geo) if frames is not None else {}
    cams = {}
    for name, g in cams_geo.items():
        r = rendered.get(name) or {}
        cams[name] = {"rgb": r.get("rgb"), "depth": r.get("depth"), "K": g.get("K"), "T_w2c": g.get("T_w2c"),
                      "frame_mode": getattr(frames, "mode", None)}
    st.pop("pose_packet", None)
    st.update(instruction=instruction, verb_class=verb_class, cameras=cams, frame_mode=getattr(frames, "mode", None),
              perception_mode=perception_mode)
    return st


def index_gesture(spec):
    """(verb class | None, gesture in the step-index schema) of an InstrumentOps.gestures_for spec: joint = joint name, target = goal
    value, key = key name (rua.isaac.index.gesture_of; the schema rua.isaac.checks reads).  A spec already in the index schema
    (has 'joint' or 'key') is returned as is."""
    if spec.get("joint") is not None or spec.get("key") is not None:
        k = spec.get("kind")
        return ("press" if k == "press" else GESTURE_CLASS_OF.get(k)), spec
    from rua.isaac import index as IX
    cls, g, _why = IX.gesture_of(spec)
    return cls, (g if g is not None else spec)


def instruction_for(row):
    """The one-sentence instruction of a step (CONTRACT.md section 1 table): B1's index wording (rua.isaac.index.instruction, the
    same sentence training steps carry), ours below only when it cannot be built."""
    c, a, g = row["verb_class"], list(row.get("args") or []), row.get("gesture") or {}
    try:
        from rua.isaac import index as IX
        # 12-09: chemlab's `robot place TARGET` names only the target; the held container comes from the plan / robot (row['held']).
        # (Before: held = a[0], i.e. "Place <target> at <target>." for every one-argument place.)
        held = row.get("held") or (a[0] if c in ("uncap", "recap") and a else None)
        if c == "place" and held is None and len(a) > 1:
            held = a[0]
        s = IX.instruction(c, {"args": a, "instrument": row.get("instrument")}, held, g or None, row.get("plan"))   # 12-17: plan
        if s:
            return s
    except Exception:  # noqa: BLE001 - a gesture without the index fields: our wording below
        pass
    if c == "pick":
        return "Pick up %s." % a[0]
    if c == "place":
        if row.get("held") and a:
            return "Place %s at %s." % (row["held"], a[-1])
        rest = [x for x in a[1:] if x not in PLACE_WORDS]
        return "Place %s at %s." % (a[0], rest[0] if rest else "the target")
    if c == "base":
        return "Move the robot to %s." % a[0]
    if c in ("uncap", "recap"):
        return "%s %s." % (c.capitalize(), a[0])
    if c == "press":
        return "Press the %s key of %s." % (g.get("key") or g.get("target"), row.get("instrument"))
    if c == "door":
        word = "Close" if g.get("target") is not None and abs(float(g["target"])) < 1e-3 else "Open"
        return "%s the %s of %s." % (word, g.get("part") or g.get("joint"), row.get("instrument"))
    return "%s %s." % (row.get("verb", c).capitalize(), " ".join(map(str, a)))


# ================================================================================================ 12-13 (amendment PT): the physics is the only truth
# After every RUA verb (ok or not) the text world is made to say what physically is: container locations (hand / named place / floor /
# loose at its coordinates), posture (lying / upright), items that fell or tipped, instrument parts that moved - through chemlab's own
# physical-outcome effect kinds (world/executor.py apply_effect: location incl. {'loose': ...} / toppled / dropped / broken / posture /
# instrument_call / station / facts).  A verb that reached its own goal stays ok; what else moved goes with note_ok_effect and the ok
# reply ends with 'physically also: ...'.  Before every verb the instruments' own drives come to rest (Matterix settle_parts); a part
# the runtime cannot record where it was pushed is taken back by the instrument's drive (drive_back), so the record stays true.
MOVE_MM, TILT_DEG = 5.0, 5.0           # rua.isaac.checks KNOCK_MOVE_MM / KNOCK_TILT_DEG (a real change, CONTRACT amendment CR)
UPRIGHT_DEG = 15.0                     # where()'s own upright limit
FACTS_MAX = 1200                       # characters of physical facts in one reply


def loc_text(loc) -> str:
    """chemlab's spelling of a location (world/executor.py _text)."""
    if loc in (None, "floor"):
        return "the floor"
    if loc.get("robot"):
        return "the gripper"
    if loc.get("on"):
        return "%s:%s" % (loc["on"], loc.get("position") or "top")
    if loc.get("instrument"):
        return "%s:%s" % (loc["instrument"], loc.get("slot"))
    return "%s:%s" % (loc.get("place"), loc.get("position")) if loc.get("position") else str(loc.get("place"))


def same_loc(a, b) -> bool:
    a, b = a or {}, b or {}
    if a.get("robot") or b.get("robot"):
        return bool(a.get("robot")) and bool(b.get("robot"))
    if a.get("on") or b.get("on"):
        return a.get("on") == b.get("on") and (a.get("position") or "top") == (b.get("position") or "top")
    if a.get("instrument") or b.get("instrument"):
        return a.get("instrument") == b.get("instrument") and a.get("slot") == b.get("slot")
    return a.get("place") == b.get("place") and a.get("position") == b.get("position")


def _is_floor_loc(loc) -> bool:
    return isinstance(loc, dict) and str(loc.get("place") or "").startswith("floor_")


def physical_loc(b: dict):
    """(location in the text world's terms or None, kind) of one body_state (rua.isaac.checks.body_state): kind 'held' | 'named'
    (where() names the place) | 'floor' | 'near' (loose on a surface; the nearest named place on that level) | 'loose' (no named
    place near it)."""
    if b.get("held"):
        return {"robot": "gripper"}, "held"
    if b.get("loc"):
        return dict(b["loc"]), "named"
    if b.get("on_floor"):
        return "floor", "floor"
    if b.get("near"):
        return dict(b["near"]["loc"]), "near"
    return None, "loose"


def body_fact(cid, b: dict) -> str:
    """One physical fact line of a body (no method, no recipe)."""
    tilt = float(b.get("tilt_deg") or 0.0)
    pos = b.get("pos") or [0, 0, 0]
    posture = "lies on its side" if tilt > 45.0 else ("stands tilted %.0f deg" % tilt if tilt >= UPRIGHT_DEG else "stands upright")
    if b.get("held"):
        return "%s is in the gripper" % cid
    if b.get("loc"):
        return "%s %s at %s" % (cid, "lies" if tilt > 45.0 else "is", loc_text(b["loc"]))
    if b.get("on_floor"):
        return "%s lies on the floor (x %.2f, y %.2f)" % (cid, pos[0], pos[1])
    n = b.get("near") or b.get("nearest_any")
    where = "on a surface at height %.2f m (x %.2f, y %.2f)" % (pos[2], pos[0], pos[1])
    if b.get("near"):
        return "%s %s %s, %.0f mm from %s, not in that place" % (cid, posture, where, n["d_mm"], n["key"])
    if n:
        return "%s %s %s, at no named place (nearest: %s, %.0f mm across, %.0f mm in height)" % (cid, posture, where, n["key"], n["d_mm"], n["dz_mm"])
    return "%s %s %s, at no named place" % (cid, posture, where)


INSIDE_M = 0.12
"""A body resting loose within this of an instrument slot's rest point, on that slot's level, is recorded as resting at that instrument
(the text world then applies that instrument's own reach rules to a pick: a closed door refuses it)."""


def loose_spec(b: dict, station_of=None, note: str = "") -> dict:
    """The text world's loose location ({'loose': {...}}, chemlab world/executor.py 12-13) of a body resting at no named place."""
    n = b.get("near") or b.get("nearest_any") or {}
    nloc = n.get("loc") or {}
    d_m = None if n.get("d_mm") is None else float(n["d_mm"]) / 1e3
    at_inst = bool(b.get("near")) and bool(nloc.get("instrument")) and d_m is not None and d_m <= INSIDE_M
    spec = {"xyz": [round(float(v), 3) for v in (b.get("pos") or [0.0, 0.0, 0.0])],
            "surface": "instrument" if at_inst else ("bench" if b.get("near") else "other"),
            "inside_instrument": nloc.get("instrument") if at_inst else None, "near": n.get("key"), "note": note}
    if d_m is not None:
        spec["near_m"] = round(d_m, 3)
    if at_inst and nloc.get("slot"):
        spec["slot"] = nloc["slot"]
    st = None
    if station_of is not None and nloc:
        try:
            st = station_of(nloc)
        except Exception:  # noqa: BLE001 - no station for that place: the text world takes the robot's
            st = None
    if st:
        spec["station"] = st
    return {"loose": spec}


def _is_loose_loc(loc) -> bool:
    return isinstance(loc, dict) and str(loc.get("place") or "").startswith("loose_")


def sync_plan(text: dict, held_text, pre: dict, post: dict, *, skip=(), expressible=None, info=None, station_of=None) -> dict:
    """Pure: what the text world must be told so that its container records ARE the scene (12-13: the physics is the only truth).
        text       {cid: the text world's location dict now}       held_text  the text world's held container (or None)
        pre, post  {cid: body_state} before / after the verb         skip       cids the verb's own ok effect sets (ok verbs only)
        info       {cid: {'posture': 'lying' | None, 'rest': {...} | None}} the record's posture and loose rest of each container
        expressible(cid, loc, leaving) -> True | reason: whether the text world can record cid at the named loc (leaving: cids that
                   leave their recorded place in this same plan)
        station_of(loc) -> station of a named location (for a loose record)
    -> {containers: {cid: SUB} in the order to apply (chemlab effect kinds; a 'fall' SUB = fell to the floor, height in m: the caller
        turns it into world/executor.py fall_effect), facts: [line], changed: [cid] (moved during this verb), unexpressed: [{container,
        physical, recorded, why}] (a named place the record could not take: recorded loose there, with the reason), disagree: [cid]}.
    Every container ends recorded where it physically is: in the hand, at the named place where() gives, on the floor, or loose
    (place loose_<station> with its xyz, the nearest named place and, close to an instrument slot, that instrument); lying or
    upright as it is.  A container that lies and that the record has standing is 'toppled' (an open one loses its contents once)."""
    first, named, hand, facts, changed, unexp = {}, {}, {}, [], [], []
    expressible = expressible or (lambda _c, _l, _leaving=(): True)
    info = info or {}
    rows = []
    for cid, b in (post or {}).items():
        if "error" in b or cid not in text or cid in skip:
            continue
        a = (pre or {}).get(cid) or {}
        T = text.get(cid) or {}
        I = info.get(cid) or {}
        t_held = held_text == cid or bool(T.get("robot"))
        E, kind = physical_loc(b)
        moved = bool(a) and "error" not in a and (
            math.dist(a.get("pos") or [0, 0, 0], b.get("pos") or [0, 0, 0]) * 1e3 >= MOVE_MM
            or abs(float(b.get("tilt_deg") or 0.0) - float(a.get("tilt_deg") or 0.0)) >= TILT_DEG
            or bool(a.get("held")) != bool(b.get("held")))
        if moved:
            changed.append(cid)
        if kind == "held":
            agree = t_held
        elif kind == "floor":
            agree = (not t_held) and _is_floor_loc(T)
        elif kind in ("near", "loose"):
            rxyz = (I.get("rest") or {}).get("xyz")
            agree = (not t_held) and _is_loose_loc(T) and bool(rxyz) and math.dist(rxyz, b.get("pos") or [0, 0, 0]) * 1e3 < MOVE_MM
        else:
            agree = (not t_held) and same_loc(E, T)
        lying = bool(b.get("lying")) and kind != "held"
        t_lying = I.get("posture") == "lying" and not t_held
        if kind == "floor" and agree:
            lying = t_lying                        # on the floor, recorded on the floor: the fall's own kind (dropped / broken) is its
            #                                        posture record; a floor item is not "knocked over" again (round 1213_0823, pt_btex)
        rows.append((cid, b, a, T, E, kind, moved, agree, lying, t_lying))
    leaving = {cid for (cid, _b, _a, _T, _E, _k, _m, agree, _l, _tl) in rows if not agree}
    for cid, b, a, T, E, kind, moved, agree, lying, t_lying in rows:
        if agree and (lying == t_lying or kind == "held"):
            if moved:
                facts.append(body_fact(cid, b))
            continue
        facts.append(body_fact(cid, b))
        if kind == "held":
            hand[cid] = {"location": {"robot": "gripper"}}
            continue
        sub, bucket = {}, first
        if not agree:
            if kind == "floor":
                L = "floor"
                if bool(b.get("on_floor")) and not a.get("on_floor", False) and a.get("pos") and b.get("pos"):
                    sub["fall"] = max(0.0, float(a["pos"][2]) - float(b["pos"][2]))
                elif bool(b.get("on_floor")) and not a.get("on_floor", False):
                    sub["fall"] = None
            elif kind in ("near", "loose"):
                L = loose_spec(b, station_of)
            else:
                ok = expressible(cid, E, leaving - {cid})
                if ok is True:
                    L, bucket = E, named
                else:                              # it stands there, but the record cannot take it there: loose there, with the reason
                    L = loose_spec(b, station_of, note="physically at %s; %s" % (loc_text(E), ok))
                    unexp.append({"container": cid, "physical": body_fact(cid, b), "recorded": loc_text(T), "why": str(ok)})
        else:
            L = None                               # it stays where the record has it: only its posture changes
        if "fall" in sub:
            pass                                   # the fall's own kind (dropped / broken) says where it lies
        elif lying and not t_lying:
            sub["toppled"] = dict({"quiet_if_nothing_lost": True}, **({"location": L} if L is not None else {}))
        elif L is not None:
            sub["location"] = L
        if (not lying) and (t_lying or "fall" in sub):
            sub["posture"] = "upright"             # a fall or a record that has it lying, and it stands
        bucket[cid] = sub
    subs = {}
    subs.update(first)                             # to the floor / loose first (always free), then the hand, then named places
    subs.update(hand)
    subs.update(named)
    return {"containers": subs, "facts": facts, "changed": changed, "unexpressed": unexp, "disagree": []}


def _writer_bool(w: dict, call: dict):
    """The bool state a bool / open-close writer's call records (True = the state's 'open' end), or None."""
    try:
        if w.get("kind") == "bool":
            return bool((call.get("arguments") or {}).get(w["arg"]))
        if w.get("kind") == "open_close":
            return call.get("capability") == w.get("open_capability")
    except Exception:  # noqa: BLE001
        pass
    return None


def part_plan(off: list, writers: dict, call_for=None, own=()) -> tuple:
    """Pure: what to do with instrument parts that do not stand where the runtime's state has them.
        off      [{instrument, joint, value, state, runtime, scale, offset, was (optional)}] (checks.joints_off_runtime)
        writers  {iid: {state id: writer}} (Matterix scene_readback.scene_writers: how the runtime can be told a part's position)
        call_for(iid, writer, value, scale, offset, joint_range) -> {'instrument', 'capability', 'arguments', 'principal'} | None
                 (a row of a bool / open-close state carries runtime_bool and range: a part pushed part-way whose side of half travel
                 is the state the runtime already has needs no record - the instrument's drive takes it back to that end)
        own      (iid, joint) pairs left alone (the joint an ok verb itself moved: its own operation records it)
    -> (instrument_call list, fact lines, back): back = [{instrument, joint, value, runtime}] parts whose position cannot be recorded
    (no writer, or none for that value): the instrument's own drive is to take them back to where the runtime has them."""
    calls, facts, back = [], [], []
    for m in off or []:
        if (m.get("instrument"), m.get("joint")) in set(own):
            continue
        now = float(m["value"] if m.get("value") is not None else m.get("now"))
        w = ((writers or {}).get(m["instrument"]) or {}).get(m.get("state"))
        call = None
        if w is not None and call_for is not None:
            try:
                call = call_for(m["instrument"], w, now, float(m.get("scale") or 1.0), float(m.get("offset") or 0.0), m.get("range"))
            except Exception:  # noqa: BLE001 - no call for that value: the drive takes the part back
                call = None
            if call is not None and w.get("kind") in ("bool", "open_close") and isinstance(m.get("runtime_bool"), bool):
                if _writer_bool(w, call) == m["runtime_bool"]:
                    call = None                       # the record already says that end: only the joint is off -> the drive
        where = "joint %s of %s stands at %.3f (m for a slide, rad for a hinge)" % (m["joint"], m["instrument"], now)
        if m.get("was") is not None:
            where += ", it was at %.3f" % float(m["was"])
        if call is not None:
            calls.append(dict(call, principal=call.get("principal") or "evaluator"))
            facts.append(where)
        else:
            back.append({"instrument": m["instrument"], "joint": m["joint"], "value": now, "runtime": m.get("runtime")})
    return calls, facts, back


def back_facts(done: list, when: str = "") -> list:
    """Fact lines of parts the instrument's own drive took back ([{instrument, joint, was, now, runtime}], Matterix drive_back)."""
    out = []
    for d in done or []:
        try:
            by = d.get("by")             # only overlay part 'sync' says why: a latch / interlock is no drive
            if by == "lock":
                out.append("%sjoint %s of %s had been pushed to %.3f; the instrument did not accept that position (its latch or interlock holds "
                           "the part), and it is back at %.3f" % (when, d["joint"], d.get("instrument"), float(d["was"]), float(d["now"])))
                continue
            if by == "command":
                out.append("%sjoint %s of %s stood at %.3f; the instrument's command under way moved it to %.3f" % (
                    when, d["joint"], d.get("instrument"), float(d["was"]), float(d["now"])))
                continue
            out.append("%sjoint %s of %s had been pushed to %.3f; the instrument's own drive moved it back to %.3f" % (
                when, d["joint"], d.get("instrument"), float(d["was"]), float(d["now"])))
        except Exception:  # noqa: BLE001
            continue
    return out


def _sync_on() -> bool:
    """12-14: overlay part 'sync' is on in this host (rua/isaac/checks.sync_part: Matterix scene_readback marked by the part's apply())."""
    try:
        from rua.isaac import checks as CH
        return CH.sync_part() is not None
    except Exception:  # noqa: BLE001
        return False


def physical_account(verb_class, ro: dict) -> str:
    """One line of what the read-out measured at the end of the verb (physical values only)."""
    ro = ro or {}
    c = verb_class
    try:
        if c == "press":
            s = "key %s of %s: %s" % (ro.get("key"), ro.get("instrument"), "pressed" if (ro.get("post") or {}).get("pressed") else "not pressed")
            if ro.get("keys_missing"):
                s += "; keys not pressed: %s" % ", ".join(ro["keys_missing"])
            if ro.get("other_keys_pressed"):
                s += "; other keys pressed: %s" % ", ".join(ro["other_keys_pressed"])
            if ro.get("min_fingertip_dist_m") is not None:
                s += "; closest approach to the key %.0f mm" % (1e3 * float(ro["min_fingertip_dist_m"]))
            return s
        if c in ("door", "part", "knob"):
            if ro.get("value") is None:
                return ""
            return "%s of %s now at %.4f (asked %s, within %s; it was at %s)" % (
                ro.get("joint"), ro.get("instrument"), float(ro["value"]), ro.get("goal"), ro.get("tol"),
                None if ro.get("start") is None else round(float(ro["start"]), 4))
        if c in ("uncap", "recap"):
            parts = ["the cap is %s its thread" % ("on" if ro.get("cap_on") else "off")]
            if ro.get("cap_in_hand"):
                parts.append("the cap is in the gripper")
            if ro.get("cap_on_floor"):
                parts.append("the cap lies on the floor")
            if ro.get("container_tilt_deg") is not None and float(ro["container_tilt_deg"]) >= UPRIGHT_DEG:
                parts.append("%s is tilted %.0f deg" % (ro.get("container"), float(ro["container_tilt_deg"])))
            return "; ".join(parts)
        if c == "pipette" and ro.get("syringe_draw") == "in the stand's clamp":
            # 12-13 (amendment SY): the syringe draw in a stand's clamp (rua/isaac/syringe_rua.py)
            s = "plunger pulled %s mm of %s mm (%d pull(s))" % (ro.get("plunger_travel_mm"), ro.get("travel_planned_mm"), len(ro.get("pulls") or []))
            bad = [p for p in ro.get("pulls") or [] if not p.get("needle_ok")]
            if bad:
                s += "; needle not in the liquid at a pull (%s)" % (bad[0].get("why") or "")
            s += "; the fingers %s the disc" % ("still hold" if ro.get("plunger_held") else "are off")
            s += "; %s %s" % (ro.get("syringe"), "in the stand's clamp" if ro.get("syringe_in_clamp") and not ro.get("syringe_held") else (
                "in the gripper" if ro.get("syringe_held") else "out of the clamp"))
            return s
        if c in ("pipette", "scrape"):
            s = "strokes done %s of %s" % (ro.get("strokes_done"), ro.get("strokes_needed"))
            s += "; the tool (%s) is %s" % (ro.get("tool"), "in the gripper" if ro.get("tool_held") else (
                "on its dock" if ro.get("tool_docked") else "off its dock (%s mm)" % ro.get("tool_off_dock_mm")))
            if ro.get("spilled"):
                s += "; %s stroke(s) spilled" % ro.get("spilled")
            return s
        if c == "pick" and ro.get("in_the_way") and not ro.get("tongs") and not ro.get("tweezers_used") and _sync_on():
            # 12-14 (part sync, SY-07): a failed pick - the first collider on the straight line from the hand to the item
            w = ro["in_the_way"]
            s = "%s is not in the gripper; the first thing on the straight line from the hand to it, %.2f m from the hand: %s" % (
                ro.get("container"), float(w.get("dist_m") or 0.0), w.get("articulation") or w.get("path"))
            if w.get("shut_parts"):
                s += " (shut: %s)" % ", ".join(w["shut_parts"])
            return s
        if c in ("pick", "place") and ro.get("tongs"):
            # 12-13 (amendment TG): the tongs' state at the end of a furnace pick / place
            s = "%s %s" % (ro.get("container"), "in the tongs' jaws" if ro.get("vessel_in_jaws") else (
                "in the hand" if ro.get("vessel_in_hand") else "at %s" % (ro.get("where_text") or "an unnamed spot")))
            s += "; the tongs (%s) are %s" % (ro.get("tongs"), "in the gripper" if ro.get("tongs_held") else (
                "on their rack" if ro.get("tongs_docked") else "off their rack (%s mm)" % ro.get("tongs_off_dock_mm")))
            return s
        if c in ("pick", "place") and ro.get("tweezers_used"):
            # 12-13 (amendment TW): the tweezers' state at the end of a pick / place of a tweezers item
            s = "%s %s" % (ro.get("container"), "in the tweezers' tips" if ro.get("boat_in_tips") else (
                "in the hand" if ro.get("where") == {"robot": "gripper"} else "at %s" % (ro.get("where_text") or "an unnamed spot")))
            s += "; the tweezers (%s) are %s" % (ro.get("tweezers"), "in the gripper" if ro.get("tweezers_held") else (
                "in a rack hole" if ro.get("tweezers_docked") else "off their rack (%s mm)" % ro.get("tweezers_off_dock_mm")))
            return s
        if c == "pour":
            return "flowed %s mL, into the receiver %s mL, spilled %s mL; source %s" % (
                ro.get("flowed_ml"), ro.get("into_opening_ml"), ro.get("spilled_ml"), "still in the gripper" if ro.get("still_held") else "not in the gripper")
        if c in ("valve", "regulator"):
            return "%s of %s turned %s deg (needs %s deg)" % (ro.get("part"), ro.get("cylinder"), ro.get("turned_deg"), ro.get("need_deg"))
        if c == "swirl":
            return "%s turns over %s mm, max tilt %s deg" % (ro.get("revolutions"), ro.get("span_mm"), ro.get("max_tilt_deg"))
        if c == "base":
            return "the robot stands at the %s" % ro.get("station") if ro.get("station") else ""
    except Exception:  # noqa: BLE001 - an account is an aid; never a reason to fail the commit
        return ""
    return ""


def rua_statement(verb_dir, step_id, primitives) -> str:
    """The RUA's own last words when it ended the verb itself: the note of its done() action, else the prose of its last reply (the
    session trace <verb_dir>/<step id with '/' -> '__'>.json, code block removed).  '' when there is none."""
    for p in reversed(list(primitives or [])):
        a = (p or {}).get("action") or {}
        if a.get("control") == "done" and str(a.get("note") or "").strip():
            return " ".join(str(a["note"]).split())[:400]
    if not verb_dir or not step_id:
        return ""
    try:
        tr = json.loads(Path(verb_dir, str(step_id).replace("/", "__") + ".json").read_text())
    except Exception:  # noqa: BLE001
        return ""
    for t in reversed(tr.get("transcript") or []):
        if t.get("kind") == "reply" and t.get("text"):
            txt = t["text"].split("```", 1)[0]
            return " ".join(txt.split())[:400]
    return ""


TWEEZERS_NOT_BACK = ("TOOL_NOT_RETURNED", "TOOL_DROPPED")      # 12-13 (amendment TW): rua/isaac/boat_rua.boat_code
TONGS_NOT_DONE = ("TOOL_NOT_RETURNED", "TOOL_DROPPED", "STILL_IN_TONGS", "NOT_HELD", "MISPLACED", "TOOL_NOT_TAKEN")  # 12-13 TG: tongs_rua.tongs_code
TOOL_OF_SCRIPTED = {"tweezers": "tweezers (Matterix tools.is_boat: the scene's own pick / place of this item takes the tweezers)"}


def tool_items(world, inner) -> dict:
    """{cid: tool} of the scene's containers whose scripted (gold) pick / place uses a tool the RUA runtime has no verb for."""
    from matterix_tasks.chemlab_embodied import tools as T
    out = {}
    for cid in (getattr(inner.scene, "containers", None) or {}):
        c = (getattr(world, "containers", None) or {}).get(cid)
        tid = getattr(c, "type_id", None)
        if tid and T.is_boat(tid):
            out[cid] = "tweezers"
    return out


def unexpressed_text(unexp) -> str:
    """One clause per physical fact, its reasons joined (a fact the text world misses for two reasons is said once)."""
    order, why = [], {}
    for u in unexp or []:
        if u.get("joint"):
            k = "joint %s of %s at %s" % (u["joint"], u.get("instrument"), u.get("physical"))
        else:
            k = str(u.get("physical") or u.get("container"))
        if k not in why:
            order.append(k)
            why[k] = []
        if u.get("why") and u["why"] not in why[k]:
            why[k].append(str(u["why"]))
    return "; ".join("%s (%s)" % (k, "; ".join(why[k])) if why[k] else k for k in order)


def _clip(s, n=FACTS_MAX):
    return s if len(s) <= n else s[: n - 3] + "..."


# ================================================================================================ one program episode
def run_program(prog, session, *, instruction, verb_class, perception_mode, frames, perception=None, client=None,
                max_primitives=None, wall_s=None, log=None):
    """Run a frozen program to `done` / cap on a session; -> record {end, readout, primitives, primitive_counts, sim_s, wall_s,
    error, program_seconds}.  InfrastructureError / infra HostError -> end 'infra_error' (never scored)."""
    _xh_path()
    from x_harness.core.errors import InfrastructureError, ProgramError
    from x_harness.program.contract import check_action_shape
    from rua import api
    from rua.perception.base import InfraWatch
    _franka_parked("rua.xh.contract.make_host (the Franka program contract)")

    # the session's own caps (RuaSession: api.MAX_PRIMITIVES / STEP_WALL_S) are the ceiling: a larger config cannot let the
    # session's EpisodeOver land where it would be read as infrastructure
    max_primitives = min(int(max_primitives or api.MAX_PRIMITIVES), api.MAX_PRIMITIVES)
    wall_s = min(float(wall_s or api.STEP_WALL_S), api.STEP_WALL_S)
    t0 = time.monotonic()
    prims, counts, end, err, sim_s = [], {}, None, None, 0.0
    vision = perception
    host = make_host(prog["source"], name="%s.py" % verb_class)      # same literal limits as write / evolve / test
    try:
        if vision is None:
            from rua import perception as P
            try:
                vision = P.make(perception_mode, host=client, ep=getattr(session, "ep", None) or "inproc", frames=frames)
            except Exception as exc:  # noqa: BLE001 - no perception provider: infra, not the program's
                raise InfrastructureError("perception %s: %s: %s" % (perception_mode, type(exc).__name__, exc)) from exc
        vision = vision if isinstance(vision, InfraWatch) else InfraWatch(vision)   # faults noted even if the program catches them
        host.new()
        obs = build_obs(session.observe(), frames, perception_mode, instruction, verb_class)
        if hasattr(vision, "start_window"):
            vision.start_window()
        host.call("set_task", instruction, obs, vision)
        while True:
            if len(prims) >= max_primitives:
                end = "step_cap"
                break
            if time.monotonic() - t0 > wall_s:
                end = "wall_cap"
                break
            if hasattr(vision, "start_window"):
                vision.start_window()
            action = check_action_shape(host.call("get_action"))
            try:
                a = api.validate_action(action)
            except api.ContractError as exc:
                end, err = "contract_error", str(exc)
                break
            rep = session.act(a)
            oc = rep.get("outcome") or {}
            sim_s = float(oc.get("sim_s") or sim_s)
            prims.append({"i": len(prims), "action": a, "outcome": oc})
            counts[a["control"]] = counts.get(a["control"], 0) + 1
            if log is not None:
                log(prims[-1])
            if oc.get("status") == "diverged":
                end = "diverged"
                break
            if a["control"] == "done" or oc.get("status") == "done":
                end = "done"
                break
            obs = build_obs(session.observe(), frames, perception_mode, instruction, verb_class)
            host.call("update_step", oc, obs, vision)
    except ProgramError as exc:
        end, err = "program_error", str(exc)[:2000]
    except InfrastructureError as exc:
        end, err = "infra_error", "%s: %s" % (type(exc).__name__, exc)
    except api.HostError as exc:
        end = "infra_error" if exc.infra else ("program_error" if exc.code == "EPISODE_OVER" else "contract_error")
        err = str(exc)[:2000]
    except Exception as exc:  # noqa: BLE001 - perception / frames / session failure: not the program's
        if type(exc).__name__ == "EpisodeOver":       # rua.isaac.primitives: the session's own cap / wall clock, not infra
            over = getattr(session, "over", None) or getattr(getattr(session, "s", None), "over", None)
            end, err = (over if over in ("step_cap", "wall_cap", "diverged", "done") else "step_cap"), str(exc)[:500]
        else:
            end, err = "infra_error", "%s: %s" % (type(exc).__name__, exc)
    faults = list(getattr(vision, "faults", None) or [])
    if faults and end != "infra_error":                # the program caught a perception fault: never the program's failure
        end, err = "infra_error", "perception fault (caught by the program): %s" % faults[0][:500]
    readout = None
    if end != "infra_error":
        try:
            readout = (session.check() or {}).get("readout")
        except Exception as exc:  # noqa: BLE001
            end, err = "infra_error", "check: %s: %s" % (type(exc).__name__, exc)
    closed = {}
    try:
        closed = session.close() or {}
    except Exception as exc:  # noqa: BLE001
        err = (err or "") + " | close: %s: %s" % (type(exc).__name__, exc)
    if readout is None and end != "infra_error":
        readout = closed.get("readout")
    return {"end": end, "readout": readout, "primitives": prims, "primitive_counts": counts,
            "sim_s": float(closed.get("sim_s") or sim_s), "wall_s": round(time.monotonic() - t0, 3), "error": err,
            "program_seconds": {k: round(sum(v), 3) for k, v in host.seconds.items()}}


# ================================================================================================ the executor
class RuaExecutor(LowLevelExecutor):
    """executor_cfg (rua/configs/whole_task_*.yaml):
        programs_dir      default rua/results/<round>/programs
        programs          {class: path} explicit frozen programs (overrides programs_dir)
        classes           classes allowed to run programs (default: every class with a frozen program)
        fallback          'refuse' (default) | 'scripted'
        session           'isaac' (default; in the B1 host) | 'http' (host_url; mock host plumbing)
        host_url          http session: the host
        http_step_tasks   http session: {split: {class: step task id on that host}}, default MOCK_STAND_INS
        fallback_backend  http session: executor for fallback verbs (default 'mock'; chemlab MockExecutor, rate 0)
        perception        'truth' | 'detector'  (truth = debug: every row is plumbing)
        frames            'placeholder' | 'isaac' | 'ue5_5090' (+ frames_cfg)
        rows_path         tasks.jsonl (default rua/results/<round>/tasks.jsonl); per-verb records go to <episode>/rua_verbs.jsonl
        agent             label of the chemlab agent for the task row (gold / react ...)
        instrument_classifier  'ops' (default: Matterix InstrumentOps(None).gestures_for, host only) | 'none' | 'module:function'
        policy            'frozen' (default: the frozen programs above) | 'session' (12-09: a live session-mode RUA per verb)
        session_classes   policy session: the classes the live RUA carries out (default pick, place, door, press)
        session_cfg       policy session: {round (RUA_ROUND of the model log; default the host's), turns (20), prims (12),
                          max_calls (400: the round's react-pool budget, RUA_REACT_BUDGET), truth_tools (true), truth_noise
                          ('detector'), python (rua-xharness), timeout_s (5400), caller ('INT'), allow_test (false)}
    """
    name = "rua"
    hooks_instruments = True
    has_camera = True

    def __init__(self, programs_dir=None, programs=None, classes=None, fallback="refuse", session="isaac", host_url=None,
                 http_step_tasks=None, fallback_backend="mock", perception="truth", frames="placeholder", frames_cfg=None,
                 rows_path=None, agent=None, host_run=None, instrument_classifier="ops", max_primitives=None, wall_s=None,
                 policy="frozen", session_classes=None, session_cfg=None, scene_inventory=None, **cfg):
        super().__init__(**cfg)
        if policy not in ("frozen", "session"):
            raise ValueError("policy must be 'frozen' or 'session', got %r" % policy)
        if policy == "session" and session != "isaac":
            raise ValueError("policy 'session' runs inside the Isaac host only (session 'isaac')")
        self.policy = policy
        self.session_classes = tuple(session_classes or SESSION_CLASSES)
        self._classes_given = session_classes is not None
        # 12-10 (Part 1): in an Isaac episode the scheduler's lab = the scene's bodies (default on for policy 'session')
        self.scene_inventory = (policy == "session") if scene_inventory is None else bool(scene_inventory)
        self.absent = set()
        self.session_cfg = dict(SESSION_DEFAULTS, **(session_cfg or {}))
        # 12-11: a caller's turns_by_class (e.g. wholetask.run's {"press": 40}) adds to the defaults instead of replacing them
        self.session_cfg["turns_by_class"] = dict(SESSION_DEFAULTS["turns_by_class"], **((session_cfg or {}).get("turns_by_class") or {}))
        from rua import REPO, RESULTS

        def _abs(p):                                   # relative paths are repo-relative (the runner's cwd is chemlab's)
            return None if p is None else (str(p) if os.path.isabs(str(p)) else str(REPO / str(p)))
        programs_dir, rows_path = _abs(programs_dir), _abs(rows_path)
        programs = {k: _abs(v) for k, v in (programs or {}).items()}
        if fallback not in FALLBACKS:
            raise ValueError("fallback must be one of %s, got %r" % (FALLBACKS, fallback))
        if session not in ("isaac", "http"):
            raise ValueError("session must be 'isaac' or 'http', got %r" % session)
        self.programs_dir = str(programs_dir or RESULTS / "programs")
        self.frozen = load_frozen(self.programs_dir, None, programs) if policy == "frozen" else {}   # loaded once: frozen for the run
        if classes is not None:
            self.frozen = {c: v for c, v in self.frozen.items() if c in set(classes)}
        self.fallback, self.session_kind = fallback, session
        self.host_url, self.http_step_tasks = host_url, dict(http_step_tasks or {})
        self.perception_mode, self.frame_mode, self.frames_cfg = perception, frames, dict(frames_cfg or {})
        self.rows_path = str(rows_path or RESULTS / "tasks.jsonl")
        self.agent_label, self.host_run = agent, host_run
        self.instrument_classifier = instrument_classifier
        self.max_primitives, self.wall_s = max_primitives, wall_s
        self._frames = None
        self._fb = None
        if session == "http":
            from rua.api import HostClient
            self.client = HostClient(host_url)
            if fallback == "scripted":
                from . import make
                self._fb = make(fallback_backend, **({"rate": 0.0} if fallback_backend == "mock" else {}))
        self._reset_counts()

    # ---------------------------------------------------------------- bookkeeping
    def _reset_counts(self):
        self.verbs = []                 # one record per robot verb / gesture
        self.t_start = time.monotonic()
        self.ep_dir = None

    @property
    def backend(self):
        return "isaac" if self.session_kind == "isaac" else "mock"

    def frames_provider(self):
        if self._frames is None:
            from rua import frames as F
            self._frames = F.make(self.frame_mode, **self.frames_cfg)
        return self._frames

    def start_episode(self, task_id, world, episode_dir, info):
        if self.session_kind == "isaac":
            super().start_episode(task_id, world, episode_dir, info)
        else:
            self.task_id = task_id
            self.n_calls, self.sim_s, self.codes = 0, 0.0, {}
            if self._fb is not None:
                self._fb.start_episode(task_id, world, episode_dir, info)
        self._reset_counts()
        self.ep_dir = episode_dir
        self.world = world
        self.task_split = (info or {}).get("split")
        self.absent = set()
        self.not_hosted = set()
        self.part_off, self._pre_joints, self._gestured = {}, {}, {}
        if self.session_kind == "isaac" and self.scene_inventory and self.inner is not None and world is not None:
            try:
                self.absent = install_scene_inventory(world, self.inner, scene_spawn_set(task_id))
                self.not_hosted = set(getattr(world, "rua_not_hosted", ()) or ())
            except Exception as exc:  # noqa: BLE001 - never a reason to fail the episode; logged in the task row
                self.absent_error = "%s: %s" % (type(exc).__name__, exc)
        self.rua_live = None
        if self.session_kind == "isaac" and self.inner is not None:
            # 12-13 (amendment PT): the Matterix executor runs as a live RUA scene from here on (a cap the thread rule grips rides with
            # the hand through a base move and keeps the fingers' command; Matterix chemlab_embodied/rua_live.py).  Scripted runs
            # never set it.  ccd=False: enabling CCD on the running stage had no measurable effect (RWM probe C)
            try:
                from matterix_tasks.chemlab_embodied import rua_live as RL
                self.rua_live = self._on_main(lambda: RL.start(self.inner, ccd=False))
                if os.environ.get("EB_RUA_CAP_TRACE"):     # 12-13: read-only per-step trace of the ScrewCap rule's gates (diagnosis)
                    from matterix_tasks.chemlab_embodied import rua_cap_trace as CT
                    self.rua_live["cap_trace"] = self._on_main(lambda: CT.install(self.inner.env, label=str(getattr(self, "task_id", ""))))
            except Exception as exc:  # noqa: BLE001 - an older Matterix (the plain freeze): recorded, the episode runs as before
                self.rua_live = {"error": "%s: %s" % (type(exc).__name__, exc)}
            self._diag({"verb": None, "args": [], "verb_class": None, "mode": "rua_live", "status": "ok", "wall_s": 0.0,
                        "rua_live": self.rua_live, "snapshot": os.environ.get("EB_SNAPSHOT")})
        if self.session_kind == "isaac" and self.inner is not None and world is not None:
            # 12-12 (amendment CT): items the scene's own (scripted) verbs move with a tool the RUA runtime has no verb for (Matterix
            # tools.is_boat: weighing / DMA / combustion boats and small flat items -> tweezers).  Recorded (mode 'tool_items') for the
            # preflight; the verbs still go to the RUA (its hand may or may not manage) - an project decision, CONTRACT CT
            try:
                self.tool_items = tool_items(world, self.inner)
                if self.tool_items:
                    self._diag({"verb": None, "args": [], "verb_class": None, "mode": "tool_items", "status": "ok",
                                  "items": self.tool_items, "wall_s": 0.0})
            except Exception as exc:  # noqa: BLE001
                self.tool_items = {}
                self.tool_items_error = "%s: %s" % (type(exc).__name__, exc)

    def _split(self):
        from rua import splits
        if self.task_split:
            return self.task_split
        # 12-13 (amendment SD): a no-model infra episode (probe stand-in: preflight / probes / replay) on a shakedown task runs as a
        # train-for-infra episode (diagnostics and the stand-in need it); with a model such a task is always 'test'
        if (self.session_cfg or {}).get("backend") == "probe" and self.task_id in splits.shakedown_tasks():
            return "train"
        return "test" if self.task_id in splits.eval_tasks() else "train"

    def _diag(self, rec):
        """12-12 (amendment CT): a check record (part_check, tool_items) -> <episode>/rua_checks.jsonl (never a verb record)."""
        self.diag = getattr(self, "diag", [])
        self.diag.append(rec)
        if self.ep_dir:
            with open(os.path.join(self.ep_dir, "rua_checks.jsonl"), "a") as f:
                f.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")

    def _record(self, rec):
        self.verbs.append(rec)
        if self.ep_dir:
            with open(os.path.join(self.ep_dir, "rua_verbs.jsonl"), "a") as f:
                f.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")

    # ---------------------------------------------------------------- one verb of a class through its program
    def _session(self, row):
        if self.session_kind == "http":
            split = "train" if self._split() == "train" else "test"
            sid = (self.http_step_tasks.get(split) or {}).get(row["verb_class"]) or MOCK_STAND_INS[split].get(row["verb_class"])
            if sid is None:
                raise RuntimeError("no stand-in step task for class %s on the http host" % row["verb_class"])
            s = HttpVerbSession(self.client, sid, split)
            return s, self.client
        sub = os.path.join(self.ep_dir or ".", "rua", "%03d_%s" % (len(self.verbs) + 1, row["verb_class"]))
        from rua.host2 import verb_host as VH
        if VH.available():                         # 12-19: a host2 host - the acting body's session on the live scene
            os.makedirs(sub, exist_ok=True)
            s = VH.make(row, sub, self._split())
            return s, _SessionAsClient(s)
        _franka_parked("rua.isaac.primitives.RuaSession (the Franka session; on a host2 host the body's session is used)")

    # ---------------------------------------------------------------- policy 'session'
    def _session_takes(self, verb, args, ctx):
        """12-13 (amendment TG): session_cfg 'only' = 'tongs': the live RUA carries out only the steps the scene's own executor does
        with a furnace's tongs (rua/isaac/tongs_rua.is_tongs_step); every other verb follows `fallback`.  No 'only': every verb of a
        session class (as before)."""
        only = (self.session_cfg or {}).get("only") if self.policy == "session" else None
        if not only:
            return True
        if only == "tongs" and self.session_kind == "isaac" and self.inner is not None:
            from rua.isaac import tongs_rua as TG
            return TG.is_tongs_step(self.inner, getattr(ctx, "world", None), verb, args)
        return False

    def _has_rua(self, verb_class):
        if self.policy == "session":
            if not self._classes_given and _host2():
                return verb_class in RUA_SESSION_CLASSES     # 12-19: on host2 every robot verb is the body's (the scene's arm is parked)
            return verb_class in self.session_classes
        return verb_class in self.frozen

    def _program_id(self, verb_class):
        return SESSION_PROGRAM_ID if self.policy == "session" else self.frozen[verb_class]["program_id"]

    def _live_ledger(self, world):
        """The chemlab text world's ledger NOW (id -> place / type / family; the running world's own records, never simulator poses),
        for the containers the scene spawned (the world trace's containers_touched, as HOST.build), in the shape of
        rua.perception.text_world.ledger."""
        from rua.perception.text_world import FAMILY_WORD, loc_key
        spawn = scene_spawn_set(self.task_id)
        objs = {}
        for cid, c in (getattr(world, "containers", None) or {}).items():
            if spawn is not None and cid not in spawn:
                continue
            fam = getattr(c, "family", None)
            objs[cid] = {"place": loc_key(getattr(c, "location", None)), "type": getattr(c, "type_id", None), "family": fam,
                         "word": FAMILY_WORD.get(fam, (fam or "object").replace("_", " "))}
        held = getattr(getattr(world, "robot", None), "holding", None)
        return {"where": {k: o["place"] for k, o in objs.items()}, "objects": objs, "held": held,
                "source": "chemlab text world: the live ledger of the running whole-task episode (container locations as the "
                          "chemlab world records them now)"}

    def _press_facts(self, row, world, sess):
        """12-09 WT-2: physical facts for a press verb (stated as facts, never as a method): the key's face and travel and its nearest
        neighbour (the panel's articulated model), the closed fingertips' face, the lab's objects of class press_tool (catalogue data,
        the chemlab world's recorded place, the body centre now) and what press() does with a held press tool."""
        g = row.get("gesture") or {}
        iid, key = row.get("instrument"), g.get("key")

        def f():
            import numpy as np

            from rua.isaac import observe as OB
            from rua.isaac import step_facts as SF
            lines = SF.press_key_lines(iid, key)       # 12-17: one source with the single-step press facts (rua.isaac.step_facts._press)
            tools = sess._press_tools()
            Ti = np.linalg.inv(OB.T_world_base(sess.inner))
            for cid, name, e in tools:
                from rua.perception.text_world import loc_key
                c = (getattr(world, "containers", None) or {}).get(cid)
                loc = getattr(c, "location", None) if c is not None else None
                station = None
                if isinstance(loc, dict) and loc.get("place"):
                    pl = (getattr(world, "places", None) or {}).get(loc["place"])
                    station = pl.get("station") if isinstance(pl, dict) else getattr(pl, "station", None)
                loc = loc_key(loc) if loc is not None else "an unknown place"
                p, _q = sess.inner.pose(name)
                pw = np.array([float(x) for x in p])
                pb = Ti[:3, :3] @ pw + Ti[:3, 3]
                try:                                   # the chemlab catalogue row (name, size) where the scene's labware row has none
                    cat = (world.catalog() or {}).get(getattr(c, "type_id", None)) or {}
                except Exception:  # noqa: BLE001
                    cat = {}
                e = dict(cat, **{k_: v_ for k_, v_ in e.items() if v_ not in (None, "", [])})
                sz = e.get("size_m") or []
                lines.append("Object of class press_tool: %s (%s%s%s), recorded at %s%s; its body centre now: world %s, action frame of the "
                             "base as it stands now %s." % (
                                 cid, e.get("name_en") or e.get("name") or "press tool",
                                 "" if len(sz) < 3 else ", %.0f mm long, %.2f mm across" % (1e3 * max(sz), 1e3 * min(sz)),
                                 "" if not e.get("press_tip_r_m") else ", tip radius %.2f mm" % (1e3 * float(e["press_tip_r_m"])),
                                 loc, "" if not station else " (station %s)" % station,
                                 [round(float(x), 3) for x in pw], [round(float(x), 3) for x in pb]))
            if not tools:
                lines.append("There is no object of class press_tool in this lab.")
            lines.append(SF.PRESS_TOOL_RULE)
            lines.append("The collateral read-out compares every other object's recorded place (place and position) at the start and at "
                         "the end of this step: an object that is back at its recorded place, standing as it stood, does not count as moved.")
            return "\n".join("- " + x for x in lines)
        return sess._main(f)

    def _run_session(self, row, world):
        """One live session-mode RUA episode on the live scene -> (row, rec) as _run_class."""
        import subprocess

        from rua.isaac import verb_attach as VA
        cfg = self.session_cfg
        split = self._split()
        if split != "train" and not cfg.get("allow_test"):
            return row, {"end": "infra_error", "readout": None, "primitives": [], "primitive_counts": {}, "sim_s": 0.0, "wall_s": 0.0,
                         "error": "policy session on a %s task needs session_cfg.allow_test" % split}
        t0 = time.monotonic()
        k = len(self.verbs) + 1
        # id in the step-task form '<task>/<n>/<class>' (rua.splits.task_of) with n = 9000 + the whole-task verb index: never a gold
        # call index, so it cannot be mistaken for an index step
        sid = "%s/%d/%s" % (self.task_id, WT_ID_BASE + k, row["verb_class"])
        try:
            sess, _client = self._session(dict(row, id=sid))
        except Exception as exc:  # noqa: BLE001 - the verb session could not be built: infra, the robot did not move
            return row, {"end": "infra_error", "readout": None, "primitives": [], "primitive_counts": {}, "sim_s": 0.0, "wall_s": 0.0,
                         "error": "session: %s: %s" % (type(exc).__name__, exc)}
        sub = sess.dir
        meta = {"id": sid, "task": self.task_id, "n": WT_ID_BASE + k, "verb_index": k, "verb_class": row["verb_class"], "instruction": row["instruction"],
                "split": split, "ledger": self._live_ledger(world), "args": list(row.get("args") or []),
                "ep_dir": self.ep_dir}
        if row["verb_class"] == "press":
            try:
                meta["facts"] = self._press_facts(row, world, sess)
            except Exception as exc:  # noqa: BLE001 - facts are an aid; the verb runs without them
                meta["facts_error"] = "%s: %s" % (type(exc).__name__, exc)
        else:                                      # 12-10 (amendment AR): the new classes' physical facts (rua.isaac.step_facts)
            try:
                f_ = sess.facts()
                if f_:
                    meta["facts"] = f_
            except Exception as exc:  # noqa: BLE001
                meta["facts_error"] = "%s: %s" % (type(exc).__name__, exc)
        turns = int((cfg.get("turns_by_class") or {}).get(row["verb_class"], cfg["turns"]))
        ep = None
        out_row, err, rc = None, None, None
        try:
            ep = _va_attach(sess, meta)
            meta.update(ep=ep, host_url=VA.url() if VA.available() else None)
            Path(sub, "meta.json").write_text(json.dumps(meta, indent=1, default=str))
            row_out = os.path.join(sub, "verb_row.json")
            if _host2():
                # 12-19: the two-handed step session (rua/host2/wholetask.py verb) on the attached episode
                out_row = _run_host2_verb(meta, dict(cfg, turns=turns), sub)
                raise _Host2Done()
            _franka_parked("rua.wholetask.verb_session / rua.wholetask.probe (the whole-task verb processes)")
            cmd = [cfg["python"], "-m", "rua.wholetask.verb_session", "--meta", os.path.join(sub, "meta.json"), "--row-out", row_out,
                   "--turns", str(turns), "--prims", str(int(cfg["prims"])), "--max-calls", str(int(cfg["max_calls"])),
                   "--caller", str(cfg["caller"]), "--out-dir", sub, "--perception", self.perception_mode, "--frames", self.frame_mode,
                   "--model-backend", str(cfg["backend"])]
            if cfg["backend"] == "probe":
                # 12-11 (amendment PF): the no-model stand-in (rua/wholetask/probe.py: hand-written programs or a recorded round's replay)
                cmd = [cfg["python"], "-m", "rua.wholetask.probe", "--meta", os.path.join(sub, "meta.json"), "--row-out", row_out,
                       "--spec", json.dumps(cfg.get("probe") or {"mode": "programs"})]
            elif cfg.get("truth_tools") and self.perception_mode == "truth":
                cmd += ["--truth-tools"] + (["--truth-noise", str(cfg["truth_noise"])] if cfg.get("truth_noise") else [])
            from rua import REPO, ROUND
            env = {k_: os.environ[k_] for k_ in ("HOME", "PATH", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM") if k_ in os.environ}
            env.update(PYTHONPATH=str(REPO), RUA_ROUND=str(cfg.get("round") or ROUND), RUA_REACT_BUDGET=str(int(cfg["max_calls"])),
                       RUA_VLM_BACKEND=str(cfg["backend"]), RUA_SESSION_KEEP="100000", CUDA_VISIBLE_DEVICES="",
                       PYTHONDONTWRITEBYTECODE="1")
            with open(os.path.join(sub, "verb_session.log"), "w") as logf:
                p = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    rc = p.wait(timeout=float(cfg["timeout_s"]))
                except subprocess.TimeoutExpired:
                    import signal
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
                    rc, err = "timeout", "the RUA process did not end within %.0f s" % float(cfg["timeout_s"])
            if os.path.exists(row_out):
                out_row = json.loads(Path(row_out).read_text())
            elif err is None:
                err = "the RUA process ended (rc %s) without a row" % rc
        except _Host2Done:
            if out_row.get("error"):
                err = str(out_row["error"])
        except Exception as exc:  # noqa: BLE001
            err = "%s: %s" % (type(exc).__name__, exc)
        closed = {}
        try:
            closed = (_va_detach(ep) if ep is not None else None) or sess.close()
        except Exception as exc:  # noqa: BLE001
            err = (err or "") + " | close: %s: %s" % (type(exc).__name__, exc)
        r = out_row or {}
        end = r.get("end") if r.get("end") in ("done", "step_cap", "wall_cap", "program_error", "contract_error", "diverged",
                                               "infra_error", "turns_used", "session_wall_cap") else "infra_error"   # 12-19: + the host2 session's ends
        e2 = str(r.get("error") or "")
        if "model budget" in e2 or "budget of" in e2:
            end = "infra_error"                     # the round's model budget ran out: not the robot's failure, never scored
        if err is not None:
            end = "infra_error"
        rec = {"end": end, "readout": closed.get("readout") or r.get("readout"), "primitives": list(getattr(sess, "log", []) or []),
               "primitive_counts": closed.get("primitive_counts") or r.get("primitive_counts") or {},
               "sim_s": float(closed.get("sim_s") or 0.0), "wall_s": round(time.monotonic() - t0, 3), "error": err or (e2 or None),
               "model_calls": int(r.get("model_calls") or 0), "model_call_ids": r.get("model_call_ids") or [],
               "rua_turns": ((((r.get("model") or {}).get("session") or {}).get("stats")) or {}).get("turns"),
               "session_stats": (((r.get("model") or {}).get("session") or {}).get("stats")), "verb_ep": ep, "rc": rc,
               "step_id": sid, "verb_dir": sub}
        tt = (((r.get("model") or {}).get("session") or {}).get("truth_tools")) or {}
        rec.update(truth_twins=bool(tt), truth_noise=tt.get("noise") if tt else None,    # 12-09: noise only where the twins (a place map) ran
                   turns_cap=turns, facts=bool(meta.get("facts")), tool_presses=closed.get("tool_presses") or [])
        return dict(row, id=sid), rec

    def _run_class(self, row, world=None):
        row = dict(row, instruction=row.get("instruction") or instruction_for(row))
        if self.policy == "session":
            return self._run_session(row, world)
        prog = self.frozen[row["verb_class"]]
        try:
            sess, client = self._session(row)
        except Exception as exc:  # noqa: BLE001 - reset of the verb session failed: infra, the robot did not move
            return row, {"end": "infra_error", "readout": None, "primitives": [], "primitive_counts": {}, "sim_s": 0.0,
                         "wall_s": 0.0, "error": "session: %s: %s" % (type(exc).__name__, exc)}
        rec = run_program(prog, sess, instruction=row["instruction"], verb_class=row["verb_class"],
                          perception_mode=self.perception_mode, frames=self.frames_provider(), client=client,
                          max_primitives=self.max_primitives, wall_s=self.wall_s)
        return row, rec

    def _verb_row(self, verb, args, ctx, verb_class, gesture=None):
        return {"id": None, "task": self.task_id, "n": len(self.verbs) + 1, "verb_class": verb_class,
                "call": "goto" if verb == "goto" else ("instrument" if gesture else "execute"), "verb": verb, "args": list(args),
                "instrument": ctx.instrument, "phase": ctx.phase, "gesture": gesture, "station": ctx.station,
                "held": (ctx.plan or {}).get("container") if verb_class in ("place", "uncap", "recap") and (ctx.plan or {}).get("container")
                else (ctx.holding if verb_class == "place" else None),
                "plan": {k: v for k, v in (ctx.plan or {}).items() if isinstance(v, (str, int, float, bool, dict, list, type(None)))}}

    # ---------------------------------------------------------------- 12-12 (amendment CT): the physical state around a verb
    def _on_main(self, fn):
        q = getattr(self.inner, "queue", None)
        if q is None or (hasattr(q, "on_owner") and q.on_owner()):
            return fn()
        return q.submit(fn, timeout=900.0)

    @staticmethod
    def _expressible(world):
        """(cid, loc, leaving=()) -> True | why the text world cannot record cid at the named loc (chemlab resolve_location's own
        conditions, read only: a location it could not take would land elsewhere, which would be false).  leaving: cids that leave
        their recorded place in the same plan (their places count as free)."""
        def f(cid, loc, leaving=()):
            c = (getattr(world, "containers", None) or {}).get(cid)
            if c is None:
                return "the text world has no container %s" % cid

            def free(occ):
                return occ in (None, c) or getattr(occ, "id", None) in set(leaving)
            try:
                if loc.get("on"):
                    if loc["on"] not in world.containers:
                        return "the text world has no container %s to stand on" % loc["on"]
                    occ = world.occupant({"on": loc["on"], "position": loc.get("position")} if loc.get("position") else {"on": loc["on"]})
                    return True if free(occ) else "%s is recorded on %s already" % (getattr(occ, "id", occ), loc_text(loc))
                if loc.get("instrument"):
                    b = (getattr(world, "bridges", None) or {}).get(loc["instrument"])
                    if b is None or loc.get("slot") not in (getattr(b, "slots", None) or {}):
                        return "the text world has no slot %s" % loc_text(loc)
                    occ = world.occupant(loc)
                    if not free(occ):
                        return "%s is recorded in %s already" % (getattr(occ, "id", occ), loc_text(loc))
                    try:
                        b.check_place(c, loc["slot"])
                    except Exception as exc:  # noqa: BLE001 - the bridge's own refusal (cover closed, slot taken ...)
                        return "the text world refuses %s in %s (%s)" % (cid, loc_text(loc), str(exc)[:160])
                    return True
                p = (getattr(world, "places", None) or {}).get(loc.get("place"))
                if p is None:
                    return "the text world has no place %s" % loc.get("place")
                pos = list(p.get("positions") or []) if isinstance(p, dict) else []
                if loc.get("position"):
                    if loc["position"] not in pos:
                        return "the text world has no position %s" % loc_text(loc)
                    occ = world.occupant({"place": loc["place"], "position": loc["position"]})
                    # probe 1212_2040_ct: a position the record has taken keeps the container where it was (the effect is not applied)
                    return True if free(occ) else "%s is recorded at %s already" % (getattr(occ, "id", occ), loc_text(loc))
                if any(free(world.occupant({"place": loc["place"], "position": q})) for q in pos):
                    return True                    # the text world takes the first free position of that place
                return "every position of %s is recorded as taken" % loc.get("place")
            except Exception as exc:  # noqa: BLE001
                return "%s: %s" % (type(exc).__name__, exc)
        return f

    @staticmethod
    def _own_cids(verb, args, ctx, row) -> set:
        out = set()
        for k in ("container", "source"):
            v = (getattr(ctx, "plan", None) or {}).get(k)
            if isinstance(v, str):
                out.add(v)
        if row.get("held"):
            out.add(row["held"])
        if verb in ("pick", "uncap", "recap", "swirl") and args:
            out.add(str(args[0]).split(":", 1)[0])
        return out

    # ---------------------------------------------------------------- 12-13: the physics is the only truth (CONTRACT amendment PT)
    def _mx(self):
        """(Matterix scene_readback module, the Matterix executor its 12-13 functions take), (None, None) off Isaac or on an older
        Matterix."""
        if self.session_kind != "isaac" or self.inner is None:
            return None, None
        try:
            from matterix_tasks.chemlab_embodied import scene_readback as SR
        except Exception:  # noqa: BLE001
            return None, None
        if not all(hasattr(SR, n) for n in ("scene_writers", "writer_call", "settle_parts", "drive_back")):
            return None, None
        return SR, self.inner

    @staticmethod
    def _note_ok(world, eff):
        """Hand the side effects of a verb that reached its goal to the text world (chemlab world/executor.py note_ok_effect, 12-13:
        applied after the verb's own effect; the ok reply ends with 'physically also: ...')."""
        from chemlab.world import executor as EX
        EX.note_ok_effect(world, eff)

    def _drive_back(self, SR, ex, back) -> list:
        """Main thread: the instrument's own drive takes the parts of `back` to where the runtime has them -> [{instrument, joint,
        was, now, runtime}]."""
        by, done = {}, []
        for o in back or []:
            by.setdefault(o["instrument"], []).append(o["joint"])
        for iid, joints in by.items():
            for d in SR.drive_back(ex, iid, joints) or []:
                done.append(dict(d, instrument=iid))
        return done

    def _keep_hand(self, SR, ex, back) -> tuple:
        """Part sync: -> (the entries of `back` the instrument's drive takes back, the ones that stay where the hand left them)."""
        by = {}
        for o in back:
            by.setdefault(o["instrument"], []).append(o["joint"])
        stay = self._on_main(lambda: {(iid, k["joint"]) for iid, js in by.items() for k in SR.keep_hand(ex, iid, js)})
        return ([o for o in back if (o["instrument"], o["joint"]) not in stay], [o for o in back if (o["instrument"], o["joint"]) in stay])

    def _catch_up(self, world) -> list:
        """Before a robot action: the instruments' own drives finish (a lid the last command opened is physically open before the
        arm moves), then any part that still does not stand where the runtime has it (the runtime refused to record it there) is
        taken back by the instrument's drive.  -> fact lines for this action's reply."""
        SR, ex = self._mx()
        if SR is None or world is None:
            return []
        from rua.isaac import checks as CH

        def f():
            st = SR.settle_parts(ex)
            off = CH.joints_off_runtime(CH.joint_state(self.inner, world))
            done = self._drive_back(SR, ex, off) if off else []
            return st, off, done
        try:
            st, off, done = self._on_main(f)
        except Exception as exc:  # noqa: BLE001 - a catch-up never fails the verb (recorded)
            self._diag({"verb": None, "args": [], "verb_class": None, "mode": "catch_up", "status": "ok",
                        "error": "%s: %s" % (type(exc).__name__, exc), "wall_s": 0.0})
            return []
        if off or float((st or {}).get("waited_s") or 0.0) > 0.5:
            self._diag({"verb": None, "args": [], "verb_class": None, "mode": "catch_up", "status": "ok", "settle": st, "off": off,
                        "driven_back": done, "wall_s": 0.0})
        return back_facts(done, "before this action ")

    def _drift_check(self, world, phys, verb=None, args=()):
        """The invariant of amendment PT, checked where it must hold: at the start of a verb (and at the end of the episode) the text
        world's records ARE the scene.  What still differs is logged (mode 'record_drift': the plan that would make them equal, the
        parts off their runtime state); the next commit's plan corrects the containers anyway.  -> the drift dict or None."""
        if world is None or not phys or "error" in phys:
            return None
        try:
            from rua.isaac import checks as CH
            cs = getattr(world, "containers", None) or {}
            text = {cid: dict(getattr(c, "location", None) or {}) for cid, c in cs.items()}
            cinfo = {cid: {"posture": (getattr(c, "info", None) or {}).get("posture"), "rest": (getattr(c, "info", None) or {}).get("rest")}
                     for cid, c in cs.items()}
            held = getattr(getattr(world, "robot", None), "holding", None)
            bodies = phys.get("bodies") or {}
            sp = sync_plan(text, held, bodies, bodies, expressible=self._expressible(world), info=cinfo,
                           station_of=getattr(world, "station_of", None))
            off = CH.joints_off_runtime(phys.get("joints") or {})
        except Exception as exc:  # noqa: BLE001 - a check never fails the verb
            self._diag({"verb": verb, "args": list(args or []), "verb_class": None, "mode": "record_drift", "status": "ok",
                        "error": "%s: %s" % (type(exc).__name__, exc), "wall_s": 0.0})
            return None
        if not sp["containers"] and not off:
            return None
        last = self.__dict__.get("_last_post_bodies") or {}

        def since(cid):
            """Did the body move after the last commit's read (the instrument's own motion carried it, or it had not come to rest)?
            None: no earlier read.  A drift on a body that did NOT move is the commit's own miss."""
            a_, b_ = last.get(cid) or {}, bodies.get(cid) or {}
            if not a_.get("pos") or not b_.get("pos"):
                return None
            return (math.dist(a_["pos"], b_["pos"]) * 1e3 >= MOVE_MM
                    or abs(float(b_.get("tilt_deg") or 0.0) - float(a_.get("tilt_deg") or 0.0)) >= TILT_DEG
                    or bool(a_.get("held")) != bool(b_.get("held")))
        drift = {"containers": {cid: {"plan": sub, "recorded": loc_text(text.get(cid) or {}) if text.get(cid) else None,
                                      "physical": body_fact(cid, bodies[cid]), "moved_since_commit": since(cid)}
                                for cid, sub in sp["containers"].items()},
                 "parts": off}
        self._diag({"verb": verb, "args": list(args or []), "verb_class": None, "mode": "record_drift", "status": "ok", "wall_s": 0.0, **drift})
        return drift

    def _phys_read(self, world, settle=False):
        """{bodies: {cid: body_state}, joints: {iid: {joint: ...}}} of the live scene now (None off Isaac).  settle: the
        instruments' own drives finish first (a part a key press of this verb set moving is read where it comes to rest)."""
        if self.session_kind != "isaac" or self.inner is None or getattr(self.inner, "scene", None) is None:
            return None
        from rua.isaac import checks as CH
        SR, ex = self._mx() if settle else (None, None)

        def f():
            if SR is not None:
                try:
                    SR.settle_parts(ex)
                except Exception:  # noqa: BLE001 - no settle: the read as it is
                    pass
            try:                               # 12-13 (wave 2): the hand-moved parts' record := their joints, BEFORE where() is read
                hp = CH.refresh_part_pos(self.inner)
            except Exception:  # noqa: BLE001 - an older Matterix without part_moves
                hp = {}
            return {"bodies": CH.scene_state(self.inner), "joints": CH.joint_state(self.inner, world), "hand_parts": hp}
        try:
            return self._on_main(f)
        except Exception as exc:  # noqa: BLE001 - no read: the commit falls back to the read-out alone (recorded)
            return {"error": "%s: %s" % (type(exc).__name__, exc)}

    def _parts_after(self, world, pre, post, own=()):
        """The instrument parts after a verb: every bridged part that does not stand where the runtime has it is recorded where it
        physically is (the runtime's own capability, as evaluator), or, when the runtime has no way to record it, taken back by the
        instrument's drive.  -> (instrument_call list, fact lines, info)."""
        from rua.isaac import checks as CH
        SR, ex = self._mx()
        joints = (post or {}).get("joints") or {}
        off = CH.joints_off_runtime(joints)
        for o in off:
            a = (((pre or {}).get("joints") or {}).get(o["instrument"]) or {}).get(o["joint"])
            if a is not None:
                o["was"] = a.get("value")
        still = []
        if getattr(CH, "sync_part", None) is not None and CH.sync_part() is not None and getattr(CH, "off_not_moved", None) is not None:
            # 12-14 (part sync, cert CE-sync): the record follows a part only when the part MOVED during this verb; a part that stood off
            # its record already when the verb began (the scene's start pose not set to the task's start record) is not written
            off, still = CH.off_not_moved(off, joints)
        moved = CH.joints_moved((pre or {}).get("joints") or {}, joints)
        facts = ["joint %s of %s moved from %.3f to %.3f (m for a slide, rad for a hinge; the lab record does not track this part)" % (
            m["joint"], m["instrument"], float(m["was"]), float(m["now"])) for m in moved if m.get("runtime") is None]
        if getattr(CH, "sync_part", None) is not None and CH.sync_part() is not None:
            # 12-14 (part sync, SY-04 / SY-07): the parts the lab record does not track (unbridged parts with no runtime state, storage
            # leaves, the desiccator lid) as they physically stand after this verb: one line per part open more than 5 % of its travel
            facts += [f for f in CH.untracked_facts(joints) if f not in facts]
            if getattr(CH, "moved_other_facts", None) is not None and getattr(self, "inner", None) is not None:
                # 12-14 (part sync, LW-07): bodies that moved during this verb but not by it (already moving / nothing near them)
                facts += CH.moved_other_facts(self.inner)
        info = {"off": off, "moved": moved, "calls": [], "driven_back": [], "error": None}
        if still:
            info["off_not_moved"] = still
        if not off:
            return [], facts, info
        if SR is None:
            info["error"] = "no scene write-back in this Matterix"
            facts += ["joint %s of %s stands at %.3f; the lab record has it at %.3f" % (o["joint"], o["instrument"], float(o["value"]),
                                                                                         float(o["runtime"])) for o in off
                      if (o["instrument"], o["joint"]) not in set(own)]
            return [], facts, info
        writers = {}
        for iid in {o["instrument"] for o in off}:
            try:
                writers[iid] = SR.scene_writers(world, iid) or {}
            except Exception:  # noqa: BLE001 - no description: the drive takes its parts back
                writers[iid] = {}
        calls, pf, back = part_plan(off, writers, call_for=lambda iid, w, v, sc, of, rg=None: SR.writer_call(iid, w, v, sc, of, rg), own=own)
        facts += pf
        info["calls"] = calls
        if back and getattr(CH, "sync_part", None) is not None and CH.sync_part() is not None and getattr(SR, "keep_hand", None) is not None:
            # 12-14 (part sync, cert CE-sync-c07): a part no drive of the product moves stays where the hand left it
            try:
                back, kept = self._keep_hand(SR, ex, back)
            except Exception as exc:  # noqa: BLE001
                kept, info["error"] = [], "%s: %s" % (type(exc).__name__, exc)
            if kept:
                info["kept"] = kept
                facts += ["joint %s of %s stands at %.3f and stays there; the lab record has it at %.3f" % (
                    k["joint"], k["instrument"], float(k["value"]), float(k["runtime"])) for k in kept if k.get("runtime") is not None]
        if back:
            try:
                done = self._on_main(lambda: self._drive_back(SR, ex, back))
            except Exception as exc:  # noqa: BLE001
                done, info["error"] = [], "%s: %s" % (type(exc).__name__, exc)
            info["driven_back"] = done
            facts += back_facts(done)
        return calls, facts, info

    def _sync(self, world, pre, post, skip=(), own_joints=()):
        """sync_plan + _parts_after against the live chemlab world -> (effect or None, info)."""
        cs = getattr(world, "containers", None) or {}
        text = {cid: dict(getattr(c, "location", None) or {}) for cid, c in cs.items()}
        cinfo = {cid: {"posture": (getattr(c, "info", None) or {}).get("posture"), "rest": (getattr(c, "info", None) or {}).get("rest")}
                 for cid, c in cs.items()}
        held = getattr(getattr(world, "robot", None), "holding", None)
        sp = sync_plan(text, held, (pre or {}).get("bodies") or {}, (post or {}).get("bodies") or {}, skip=set(skip),
                       expressible=self._expressible(world), info=cinfo, station_of=getattr(world, "station_of", None))
        calls, jfacts, pinfo = self._parts_after(world, pre, post, own=own_joints)
        subs = {}
        for cid, sub in sp["containers"].items():
            if "fall" in sub:
                rest = {k: v for k, v in sub.items() if k != "fall"}
                try:
                    from chemlab.world import executor as EX
                    h = sub["fall"]
                    fe = dict(EX.fall_effect(world, cid, height_m=h if h is not None else None))
                except Exception:  # noqa: BLE001 - an older chemlab: the E1 kind
                    fe = {"dropped": {}}
                if "dropped" in fe:
                    fe["dropped"] = dict(fe["dropped"] if isinstance(fe["dropped"], dict) else {}, quiet_if_nothing_lost=True)
                subs[cid] = dict(fe, **rest)
            else:
                subs[cid] = sub
        eff = {}
        if subs:
            eff["containers"] = subs
        if calls:
            eff["instrument_call"] = calls
        hfacts, hrows = [], []
        try:                                   # 12-13 (wave 2): a drawer / head the arm moved: the lab record follows the joint
            from chemlab.world import part_moves_world as PMW
            from rua.isaac import checks as CH
            ps, hfacts, hrows = CH.part_sync_plan((post or {}).get("hand_parts") or {}, lambda k: PMW.value(world, k), PMW.part_key)
            if ps:
                eff["part_state"] = ps
        except Exception:  # noqa: BLE001 - an older chemlab without hand-moved parts
            pass
        pinfo = dict(pinfo, hand_parts=hrows)
        jfacts = jfacts + hfacts
        info = {"facts": sp["facts"] + jfacts, "unexpressed": sp["unexpressed"], "changed": sp["changed"], "disagree": sp["disagree"],
                "effect": eff or None, "parts": pinfo}
        return (eff or None), info

    def _commit(self, verb, args, ctx, row, rec):
        """The physics is the only truth (amendment PT; before: CT 12-12).  The verb's result is its OWN goal, read from the
        scene: pick / place on Isaac by the lowlevel where() rule, every other class by its read-out.  Whatever else physically
        happened - another container moved, tipped, fell or left the hand, an instrument part pushed - never changes that result: it
        is recorded.  After EVERY verb, ok or not, the text world's records are made to say what the scene says: containers (in the
        hand / at a named place / on the floor / loose with their coordinates / lying or upright) and instrument parts (recorded
        through the runtime's own capability where it has one; else the instrument's drive takes the part back, so the record stays
        true).  ok: the verb's own effect is the text world's and the rest goes with chemlab's note_ok_effect ('physically also:
        ...'); not ok: through the outcome's effect, and the reply states the physical facts."""
        ro = rec.get("readout") or {}
        vc = row["verb_class"]
        world = getattr(ctx, "world", None)
        pre = rec.get("phys_pre")
        post = self._phys_read(world, settle=True) if (pre is not None and "error" not in pre and world is not None) else None
        phys = post is not None and "error" not in post
        if phys:
            self._last_post_bodies = post.get("bodies") or {}      # the drift check's reference: what the commit read
        cplan = (ctx.plan or {}).get("container") or (args[0] if args else None)
        code, legacy = None, None
        if rec["end"] == "infra_error":
            ok, code = False, "EXECUTOR_ERROR"
        elif verb in ("pick", "place") and self.session_kind == "isaac" and self.inner is not None and phys and cplan in post["bodies"]:
            b = post["bodies"][cplan]                      # where(X) now: the physics, not the program, decides (lowlevel rule)
            if verb == "pick":
                ok = bool(b.get("held"))
                code = None if ok else "PICK_FAILED"
                if ok and ro.get("tongs") and ro.get("own_code") in TONGS_NOT_DONE:
                    # 12-13 (amendment TG): the scene's own tongs pick ends with the vessel in the hand, the tongs back on their rack
                    ok, code = False, ro["own_code"]
            else:
                want = (ctx.plan or {}).get("to")
                ok = (not b.get("held")) and b.get("loc") is not None and want is not None and all(b["loc"].get(k) == want.get(k) for k in want)
                if not ok:
                    code = "STILL_HELD" if b.get("held") else ("DROPPED" if b.get("on_floor") else ("TOPPLED" if b.get("lying") else "MISPLACED"))
                elif ro.get("tongs") and ro.get("own_code") in TONGS_NOT_DONE:
                    # 12-13 (amendment TG): the scene's own tongs place: set down by its test, out of the jaws, tongs back on their rack
                    ok, code = False, ro["own_code"]
                elif ro.get("tweezers_used") and ro.get("own_code") in TWEEZERS_NOT_BACK:
                    # 12-13 (amendment TW): the scene's own place of a tweezers item ends with the tweezers back in a rack hole
                    ok, code = False, ro["own_code"]
        elif verb in ("pick", "place") and self.session_kind == "isaac" and self.inner is not None and not phys:
            legacy = LowLevelExecutor.execute(self, verb, args, ctx)       # no scene read: the lowlevel commit as before
            ok, code = legacy.ok, (None if legacy.ok else legacy.status)
        else:
            # the verb's OWN goal (checks.check own_success: before collateral); a diverged simulation is never a success
            own_ok = ro.get("own_success") if "own_success" in ro else ro.get("success")
            ok = bool(own_ok) and not ro.get("diverged")
            if not ok:
                c0 = ro.get("code") if (ro.get("diverged") or "own_code" not in ro) else ro.get("own_code")
                code = c0 if c0 not in (None, "OK") else {
                    "diverged": "SIM_DIVERGED", "program_error": "PHYSICAL_FAILURE", "contract_error": "PHYSICAL_FAILURE"}.get(rec["end"], "PHYSICAL_FAILURE")
        g = row.get("gesture") or {}
        own_joint = [(row.get("instrument"), g.get("joint"))] if g.get("joint") else []
        before = list(rec.get("catch_up") or [])
        sync = None
        if legacy is not None:
            res = legacy
        elif ok:
            res = Result.success()
            if phys:
                # the verb's own containers follow its own text effect; its own joint follows its own operation (sent after 'before')
                eff, sync = self._sync(world, pre, post, skip=self._own_cids(verb, args, ctx, row), own_joints=own_joint)
                if before:
                    eff = dict(eff or {}, facts=before)
                sync["applied"] = False
                if eff:
                    try:
                        self._note_ok(world, eff)
                        sync["applied"] = True
                    except Exception as exc:  # noqa: BLE001 - an older chemlab without ok effects: logged, the record may lag
                        sync["note_error"] = "%s: %s" % (type(exc).__name__, exc)
        else:
            eff, facts = None, []
            if phys:
                eff, sync = self._sync(world, pre, post)
                sync["applied"] = bool(eff)
                facts = sync["facts"]
            if vc == "base" and ro.get("station") and ro.get("station") != getattr(getattr(world, "robot", None), "station", None):
                eff = dict(eff or {}, station=ro["station"])   # 12-10: the base stands elsewhere: the ledger follows the physics
            if code == "EXECUTOR_ERROR":
                msg = "EXECUTOR_ERROR: the control program could not run (%s)." % (rec.get("error") or "infra")[:200]
            else:
                msg = "%s: the %s did not succeed (%s)." % (code, vc, rec["end"])
            acct = physical_account(vc, ro)
            if acct:
                msg += " Read-out: %s." % acct
            if facts:
                msg += " Physically now: %s." % "; ".join(facts)
            elif phys:
                msg += " Nothing else moved."
            if before:
                msg += " Earlier: %s." % "; ".join(before)
            if sync and sync["unexpressed"]:
                msg += " Recorded loose where they stand: %s." % unexpressed_text(sync["unexpressed"])
            counts = rec.get("primitive_counts") or {}
            abstained = rec["end"] == "done" and not any(n for c_, n in counts.items() if c_ not in ("done",))
            stmt = rua_statement(rec.get("verb_dir"), rec.get("step_id"), rec.get("primitives")) if (abstained or ro.get("code") == "ABSTAINED") else ""
            if stmt:
                msg += ' The arm ended this step itself without moving and gave as its reason: "%s"' % stmt
            elif abstained or ro.get("code") == "ABSTAINED":
                msg += " The arm ended this step itself without moving."
            res = Result.failure(code, _clip(msg, FACTS_MAX + 600), eff)
            if sync is not None:
                sync["abstained"] = bool(abstained or ro.get("code") == "ABSTAINED")
                sync["statement"] = stmt or None
        res.sim_s = float(rec.get("sim_s") or 0.0)
        res.details.update(rua=True, program_id=self._program_id(row["verb_class"]), end=rec["end"],
                           readout_code=ro.get("code"), primitives=len(rec.get("primitives") or []))
        if sync is not None:
            res.details["sync"] = sync
        elif pre is not None and "error" in (pre or {}):
            res.details["sync_error"] = pre["error"]
        if self.policy == "session":
            res.details.update(model_calls=rec.get("model_calls"), rua_turns=rec.get("rua_turns"))
        return res

    def _fallback(self, verb, args, ctx, verb_class, run):
        if self.fallback == "refuse":
            res = Result.failure("NO_PROGRAM", "no frozen control program for %s; the robot did not move." % (verb_class or "this verb"))
            res.details.update(rua=False, fallback="refused")
            return res, "refused"
        res = run()
        if res is None:
            return None, "scripted_fallback"
        res.details["scripted_fallback"] = True
        return res, "scripted_fallback"

    @staticmethod
    def _named(verb, args, ctx) -> list:
        """Container-ish names a robot verb acts on: its args and the plan's container / source / target.  12-11 (amendment PF): the
        port arguments of connect / disconnect ('saturator:gas_in') name ports, not bodies the hand takes: the verb's own rule decides
        which end has a port body (rua/isaac/plugin_rua.py physical_ends, the scripted verb's selection; NOT_HOSTED / unmeasured end)."""
        names = [] if verb in PORT_VERBS else [str(a) for a in (args or [])]
        for k in ("container", "source", "target", "from", "to_container"):
            v = (getattr(ctx, "plan", None) or {}).get(k)
            if isinstance(v, str):
                names.append(v)
        out = []
        for n in names:
            for part in (n, n.split(":", 1)[0]):     # 'beaker_1:top' names the container beaker_1
                if part not in out:
                    out.append(part)
        return out

    def _absent_named(self, args, ctx, verb=None) -> list:
        """The containers a robot verb names (its args, the plan's container / source / target) that have no body in the scene."""
        if not getattr(self, "absent", None):
            return []
        return [n for n in self._named(verb, args, ctx) if n in self.absent]

    def _instrument_unbuilt(self, iid) -> bool:
        """True when the Isaac scene has no body of instrument `iid` (not in scene.instruments and not a station fixture of the scene,
        e.g. the fume hood: the scene's own test, plugin_acts_stub.connect)."""
        if self.session_kind != "isaac" or self.inner is None:
            return False
        built = getattr(getattr(self.inner, "scene", None), "instruments", None)
        if built is None or iid in built:
            return False
        try:
            self.inner.env.scene[iid]
            return False
        except Exception:  # noqa: BLE001
            pass
        try:
            from matterix_tasks.chemlab_embodied import stations_more as SM
            if iid == SM.HOOD_IID:
                self.inner.env.scene[SM.HOOD_IID]
                return False
        except Exception:  # noqa: BLE001
            pass
        return True

    def _not_hosted(self, verb, args, ctx):
        """12-11 (amendment PF): why this verb has nothing physical to act on in the scene, or None.  (a) goto a station the scene did not
        build (the scripted goto: NOT_HOSTED, travel symbolic; before, the RUA was sent to a station missing from its station list and
        the base read-out compared the scene station it chose with the asked one: NOT_AT_STATION); (b) a verb on a container of the
        scene's spawn set that the scene could not host (world.rua_not_hosted).  Such verbs follow the scripted path (its NOT_HOSTED)."""
        if self.session_kind != "isaac" or self.inner is None:
            return None
        if verb == "goto":
            st = (args[0] if args else None) or (getattr(ctx, "plan", None) or {}).get("to")
            lays = getattr(getattr(self.inner, "scene", None), "lays", None)
            if st and isinstance(lays, dict) and st not in lays:
                return "station %s is not built in this scene" % st
            return None
        nh = [n for n in self._named(verb, args, ctx) if n in (getattr(self, "not_hosted", None) or ())]
        if nh:
            return "%s has no body in this scene (not hosted)" % " and ".join(nh)
        return None

    def _scripted_execute(self, verb, args, ctx):
        if self.session_kind == "http":
            return self._fb.execute(verb, args, ctx)
        return ScriptedExecutor.execute(self, verb, args, ctx)

    def _one(self, verb, args, ctx, verb_class, gesture, run_fallback):
        t0 = time.monotonic()
        base = {"verb": verb, "args": list(args), "verb_class": verb_class, "gesture": gesture, "instrument": ctx.instrument,
                "phase": ctx.phase, "t_lab_s": ctx.t_lab_s}
        if self._has_rua(verb_class) and self._session_takes(verb, args, ctx):
            w = getattr(ctx, "world", None)
            caught = self._catch_up(w) if w is not None else []     # 12-13: the instruments' own motions finish before the arm moves
            pre = self._phys_read(w) if w is not None else None
            self._drift_check(w, pre, verb, args)
            row, rec = self._run_class(self._verb_row(verb, args, ctx, verb_class, gesture), w)
            rec["phys_pre"] = pre
            rec["catch_up"] = caught
            res = self._commit(verb, args, ctx, row, rec)
            extra = {"sync": res.details.get("sync"), "message": (res.message or "")[:2000] if not res.ok else None}
            if self.policy == "session":
                extra.update({k: rec.get(k) for k in ("model_calls", "model_call_ids", "rua_turns", "session_stats", "verb_ep", "rc",
                                                      "step_id", "verb_dir", "truth_twins", "truth_noise", "turns_cap", "facts", "tool_presses")})
            self._record(dict(base, mode="program", policy=self.policy, program_id=self._program_id(verb_class),
                              evolution_round=(self.frozen.get(verb_class) or {}).get("evolution_round"), instruction=row["instruction"],
                              status=res.status, end=rec["end"], readout=rec.get("readout"), primitives=rec["primitives"],
                              primitive_counts=rec["primitive_counts"], sim_s=rec["sim_s"], error=rec.get("error"),
                              wall_s=round(time.monotonic() - t0, 3), **extra))
            return res
        res, mode = self._fallback(verb, args, ctx, verb_class, run_fallback)
        self._record(dict(base, mode=mode, status=res.status if res is not None else "ok", wall_s=round(time.monotonic() - t0, 3)))
        return res

    # ---------------------------------------------------------------- the contract
    def execute(self, verb, args, ctx: Ctx) -> Result:
        if self.session_kind == "isaac" and self.inner is None:
            return Result.failure("EXECUTOR_ERROR", "the embodied executor is not running (no Isaac scene bound).")
        gone = self._absent_named(args, ctx, verb)
        if gone:                                   # 12-10 (Part 1): a container with no body in the scene is a plain physical fact
            res = Result.failure("NOT_THERE", "%s is not physically in this lab: there is no such object in the scene; nothing moved."
                                 % " and ".join(gone))
            self._record({"verb": verb, "args": list(args), "verb_class": VERB_CLASS_OF.get(verb), "mode": "refused_not_there",
                          "status": res.status, "absent": gone, "wall_s": 0.0})
            return res
        vc = VERB_CLASS_OF.get(verb)
        why = self._not_hosted(verb, args, ctx)
        if why is not None:                        # 12-11 (amendment PF): nothing physical to act on: the scripted path (NOT_HOSTED)
            t0 = time.monotonic()
            res = self._scripted_execute(verb, args, ctx)
            if res is not None:
                res.details["not_hosted"] = why
            self._record({"verb": verb, "args": list(args), "verb_class": vc, "mode": "not_hosted", "why": why,
                          "status": res.status if res is not None else "ok",
                          "message": (getattr(res, "message", "") or "")[:300] if res is not None else None, "wall_s": round(time.monotonic() - t0, 3)})
            return res
        return self._one(verb, args, ctx, vc, None, lambda: self._scripted_execute(verb, args, ctx))

    def _gestures(self, iid, request, ctx):
        """[gesture spec] the instrument operation needs (kind press / slide / swing, target, goal ...); [] = no gesture (a read,
        a symbolic capability)."""
        k = self.instrument_classifier
        if k == "none" or request.get("query"):
            return []
        calls = list(request.get("calls") or ([{"capability": request["capability"], "arguments": request.get("arguments") or {}}]
                                              if request.get("capability") else []))
        if k == "ops":
            if self.session_kind != "isaac":
                return []
            from matterix_tasks.chemlab_embodied.instrument_ops import InstrumentOps
            gs, _notes = InstrumentOps(None).gestures_for(ctx.world, iid, calls)
            return gs
        import importlib
        mod, _, fn = k.partition(":")
        return getattr(importlib.import_module(mod), fn)(ctx.world, iid, calls)

    def _part_check(self, iid, request, ctx, phase, pre_joints=None, gestured=None):
        """12-12 (amendment CT): after an instrument operation the runtime has answered, its movable parts in the scene vs the runtime's
        state (bridged joints): a part that does not stand where the text world now has it is recorded (mode 'part_check'), and the
        instrument's parts that disagree are kept in self.part_off (the next robot verb's reply states them)."""
        if self.session_kind != "isaac" or self.inner is None or getattr(ctx, "world", None) is None:
            return None
        from rua.isaac import checks as CH
        try:
            js = self._on_main(lambda: CH.joint_state(self.inner, ctx.world, [iid]))
        except Exception as exc:  # noqa: BLE001
            js, off = {}, [{"error": "%s: %s" % (type(exc).__name__, exc)}]
        else:
            off = CH.joints_off_runtime(js)
        rec = {"verb": "instrument", "args": [iid, phase], "verb_class": None, "mode": "part_check", "status": "ok",
               "capability": request.get("capability"), "arguments": request.get("arguments"), "command": request.get("command"),
               "class_verb": request.get("verb"), "gestured": gestured, "joints": js.get(iid), "joints_before": (pre_joints or {}).get(iid),
               "off_runtime": off, "wall_s": 0.0}
        self.part_off = getattr(self, "part_off", {})
        if off:
            self.part_off[iid] = off
        else:
            self.part_off.pop(iid, None)
        if js.get(iid):
            self._diag(rec)
        return rec

    def instrument(self, iid, phase, request, ctx: Ctx):
        if phase != "before":                         # 'after' = the scene / runtime settle, not an arm action
            if self.session_kind == "http":
                return self._fb.instrument(iid, phase, request, ctx) if self._fb is not None else None
            out = super().instrument(iid, phase, request, ctx)
            try:                                      # 12-13: the part the runtime just set moving comes to rest before anything else
                SR, ex = self._mx()
                if SR is not None:
                    self._on_main(lambda: SR.settle_parts(ex))
            except Exception as exc:  # noqa: BLE001 - a settle never fails the operation
                self._diag({"verb": "instrument", "args": [iid, phase], "mode": "settle", "status": "ok",
                            "error": "%s: %s" % (type(exc).__name__, exc), "wall_s": 0.0})
            try:
                self._part_check(iid, request, ctx, phase, getattr(self, "_pre_joints", {}).pop(iid, None),
                                 getattr(self, "_gestured", {}).pop(iid, None))
            except Exception as exc:  # noqa: BLE001 - a check never fails the operation
                self._diag({"verb": "instrument", "args": [iid, phase], "mode": "part_check", "status": "ok",
                              "error": "%s: %s" % (type(exc).__name__, exc), "wall_s": 0.0})
            return out
        if self.session_kind == "isaac" and self.inner is not None and getattr(ctx, "world", None) is not None:
            try:                                      # the instrument's parts before the operation (part_check after it)
                from rua.isaac import checks as CH
                self._pre_joints = getattr(self, "_pre_joints", {})
                self._pre_joints[iid] = self._on_main(lambda: CH.joint_state(self.inner, ctx.world, [iid]))
            except Exception:  # noqa: BLE001
                pass
        gs = self._gestures(iid, request, ctx)
        self._gestured = getattr(self, "_gestured", {})
        self._gestured[iid] = bool(gs)
        if not gs:
            if self.session_kind == "http":
                return self._fb.instrument(iid, phase, request, ctx) if self._fb is not None else None
            return super().instrument(iid, phase, request, ctx)
        if self._instrument_unbuilt(iid):
            # 12-11 (amendment PF): an instrument the scene does not host: no body to touch; the scripted path decides (as goto above)
            t0 = time.monotonic()
            res = ScriptedExecutor.instrument(self, iid, phase, request, ctx) or Result.success()
            res.details["not_hosted"] = "instrument %s is not built in this scene" % iid
            self._record({"verb": "instrument", "args": [iid, phase], "verb_class": None, "mode": "not_hosted",
                          "why": res.details["not_hosted"], "status": res.status, "wall_s": round(time.monotonic() - t0, 3)})
            return res
        mapped = [index_gesture(g) for g in gs]         # gestures_for schema -> the step-index schema the checks read
        classes = [c for c, _g in mapped]
        gs = [g for _c, g in mapped]
        if not all(self._has_rua(c) for c in classes):
            # any gesture of this operation without a program: the whole operation falls back as one call (scripted plans it whole)
            miss = next(c for c in classes if not self._has_rua(c))

            def run():
                if self.session_kind == "http":
                    return self._fb.instrument(iid, phase, request, ctx) if self._fb is not None else Result.success()
                return ScriptedExecutor.instrument(self, iid, phase, request, ctx) or Result.success()
            return self._one("instrument", [iid, phase], ctx, miss, {"gestures": gs}, run)
        out = None
        for g, c in zip(gs, classes):
            out = self._one("instrument", [iid, phase], ctx, c, g, None)
            if not out.ok:
                return out
        return out

    # ---------------------------------------------------------------- end of episode: the task row (rua/rows.py TASK_ROW_KEYS)
    def counts(self):
        v = self.verbs
        prog = [x for x in v if x["mode"] == "program"]
        by_class = {}
        for x in v:
            d = by_class.setdefault(x.get("verb_class") or "-", {"program": 0, "program_ok": 0, "scripted_fallback": 0, "refused": 0})
            d[x["mode"]] = d.get(x["mode"], 0) + 1
            if x["mode"] == "program" and x["status"] == "ok":
                d["program_ok"] += 1
        return {"verb_calls": len(v), "verb_ok": sum(1 for x in v if x["status"] == "ok"),
                "program_calls": len(prog), "program_ok": sum(1 for x in prog if x["status"] == "ok"),
                "program_infra_errors": sum(1 for x in prog if x.get("end") == "infra_error"),
                "fallback_calls": sum(1 for x in v if x["mode"] == "scripted_fallback"),
                "refused_no_program": sum(1 for x in v if x["mode"] == "refused"),
                "refused_not_there": sum(1 for x in v if x["mode"] == "refused_not_there"), "by_class": by_class}

    def end_episode(self, summary):
        out = {"executor": self.name}
        try:                                          # 12-13 (amendment PT): the records at the end of the episode vs the scene
            w = getattr(self, "world", None)
            if self.session_kind == "isaac" and w is not None and self.inner is not None:
                self._drift_check(w, self._phys_read(w, settle=True), "end_episode", [])
        except Exception:  # noqa: BLE001
            pass
        if self.session_kind == "isaac" and self.inner is not None:
            try:
                self.inner.rua_live = False            # the scene goes back to the scripted behaviour (the host may run a gold next)
            except Exception:  # noqa: BLE001
                pass
        if self.session_kind == "isaac":
            try:
                out = LowLevelExecutor.end_episode(self, summary) or out
            except Exception:  # noqa: BLE001
                pass
        from rua.rows import append_row, make_row
        c = self.counts()
        ids = {k: p["program_id"] for k, p in self.frozen.items()}
        if self.policy == "session":
            ids = {k: SESSION_PROGRAM_ID for k in self.session_classes}
        rua_calls = sum(int(x.get("model_calls") or 0) for x in self.verbs if x.get("mode") == "program")
        # a task in which a verb's program could not run (infra_error) is not scored: passed None, outside every pass rate
        # (the chemlab verdict stays in programs.chemlab_passed)
        infra = c["program_infra_errors"] > 0 or bool(summary.get("end_episode_error"))
        passed = None if infra else summary.get("passed")
        # `programs` carries the ids and the program / fallback split (rua/CONTRACT.md Amendments, B5 12-05)
        row = make_row("task", task=self.task_id, split=self._split(), backend=self.backend, host_run=self.host_run,
                       agent=self.agent_label, programs={"ids": ids, "fallback": self.fallback, **{k: c[k] for k in (
                           "program_calls", "program_ok", "program_infra_errors", "refused_no_program", "by_class")},
                                 "chemlab_passed": summary.get("passed"), "infra": infra, "policy": self.policy,
                                 "session_classes": list(self.session_classes) if self.policy == "session" else None,
                                 "hidden_containers": len(getattr(self, "absent", ()) or ()),
                                 "refused_not_there": c["refused_not_there"]},
                       exec_mode="session" if self.policy == "session" else "offline", perception_mode=self.perception_mode,
                       frame_mode=self.frame_mode,
                       passed=passed, score=None if infra else summary.get("score"), verb_calls=c["verb_calls"], verb_ok=c["verb_ok"],
                       fallback_calls=c["fallback_calls"], model_calls=rua_calls, lab_time_s=summary.get("lab_time_s"),
                       wall_s=round(time.monotonic() - self.t_start, 2), error=summary.get("end_episode_error"))
        if self.rows_path:
            os.makedirs(os.path.dirname(self.rows_path) or ".", exist_ok=True)
            append_row(self.rows_path, row)
        if self.ep_dir:
            Path(self.ep_dir, "rua_task_row.json").write_text(json.dumps(row, indent=1, default=str, ensure_ascii=False))
            try:
                from rua.report.viewer import write_task_viewer
                write_task_viewer(self.ep_dir, programs_dir=self.programs_dir)
            except Exception as exc:  # noqa: BLE001 - a viewer is never a reason to fail the episode
                out["rua_viewer_error"] = repr(exc)
        out.update(rua_counts=c, rua_programs=ids, rua_fallback=self.fallback, rua_plumbing=row["plumbing"])
        return out
