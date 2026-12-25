"""What the room scene serves the lab-task session (the interface note is rua/host2/checks/room/TASK_SIDE_NEEDS.md).

The room code sets PORT once its scene is up in the host process (as rua/host2/verb_host.HOOK); the host's lab-task routes
(host_side.py) use nothing else of the scene.  StandInPort below is the offline stand-in (no simulator): a verb's session answers
from a verdict function, and the end read-out mirrors the text world unless a test overrides a name.  Nothing here names a robot."""
from __future__ import annotations

PORT = None

METHODS = ("open", "session", "station_ids", "body_of", "readout", "close")


# 12-21 (labtask3): two lookups the facts of a verb need that the port's first interface did not name.  A port may serve them
# itself (methods of the same names); else the defaults below answer from what the port already serves (body_of) and from the
# build's own asset tables.  Requested from the room side in rua/host2/checks/room/REQUESTS.md (round 4).
OPTIONAL = ("scene_key", "facts_context")


def scene_key(port, name):
    """The live scene's key of a chemlab unit / instrument name (a storage unit may be a shared build unit: acids_cabinet ->
    acids_bases_cabinet), from the port's body_of ('scene:<key>'); the name itself when the port answers nothing else."""
    f = getattr(port, "scene_key", None)
    if callable(f):
        return f(name)
    try:
        b = port.body_of(name)
    except Exception:  # noqa: BLE001
        b = None
    if isinstance(b, str) and b.startswith("scene:"):
        return b[len("scene:"):].split(":")[0] or name
    X = _crosswalk()                       # a storage place the build hosts as a shared unit (crosswalk.furniture_id)
    if X is not None and name in (getattr(X, "PLACE_FURNITURE", None) or {}):
        return X.furniture_id(name)
    return name


def _crosswalk():
    """The build's crosswalk module when the build is loaded in this process (the host); None elsewhere (no import of the build
    from here: offline its package needs the simulator)."""
    import sys

    return sys.modules.get("matterix_tasks.chemlab_embodied.crosswalk")


def furniture_urdf_rel(name):
    """The model.urdf (relative to the Chemistry-Sim root, part_moves.FURNITURE_URDF's form) of a storage unit's furniture asset:
    the build's own place -> asset table (crosswalk.PLACE_FURNITURE: 'flammables_cabinet' -> furniture.asecos_q90_195_120) -> the
    asset folder's model.urdf; None when the build names no furniture asset for it."""
    X = _crosswalk()
    a = (getattr(X, "PLACE_FURNITURE", None) or {}).get(name) if X is not None else None
    if not a or not str(a[0]).startswith("furniture."):
        return None
    return f"assets/labware/furniture/{str(a[0]).split('.', 1)[1]}/model.urdf"


class _FactsLookups:
    """While one verb's facts are built (the host lock is held, no control runs): a storage unit's furniture URDF is known to the
    build's gesture geometry (part_moves.FURNITURE_URDF, the table the build already uses for its freezer drawers), so the door
    pack's own builder finds the door joint's type, limits and grip box as it does for an instrument.  Taken back right after; the
    judge, the gesture planner and every rule keep the build's table as it was."""

    def __init__(self, row, sess=None):
        self.row, self.sess, self.added, self.station = row, sess, [], None

    def __enter__(self):
        if self.row.get("verb_class") == "base":
            # the base pack states the station the body stands at from the build's executor station; the room body's station is
            # the session's (the host session itself writes it there after every base move; at the episode's start the build still
            # names its own zone): the room station while the facts are built
            inner = getattr(self.sess, "inner", None)
            room = getattr(self.sess, "station", None)
            if inner is not None and isinstance(room, str) and room and getattr(inner, "station", None) != room:
                try:
                    self.station = (inner, inner.station)
                    inner.station = room
                except Exception:  # noqa: BLE001
                    self.station = None
            return self
        if self.row.get("verb_class") != "door":
            return self
        key, name = self.row.get("instrument"), self.row.get("unit") or (self.row.get("gesture") or {}).get("unit")
        if not key or not name:
            return self
        import sys

        PM = sys.modules.get("matterix_tasks.chemlab_embodied.part_moves")
        G = sys.modules.get("matterix_tasks.chemlab_embodied.gestures")
        if PM is None or G is None:                                # the build is not loaded here (offline): nothing to add
            return self
        if G.joint_info(key, (self.row.get("gesture") or {}).get("joint") or "") is not None:
            return self                                            # the build knows the part already (an instrument)
        rel = furniture_urdf_rel(name)
        if rel and key not in PM.FURNITURE_URDF:
            PM.FURNITURE_URDF[key] = rel
            self.added.append((PM, key))
        return self

    def __exit__(self, *exc):
        for pm, key in self.added:
            pm.FURNITURE_URDF.pop(key, None)
        if self.station is not None:
            inner, was = self.station
            inner.station = was
        return False


def facts_context(port, row, sess=None):
    f = getattr(port, "facts_context", None)
    if callable(f):
        return f(row, sess)
    return _FactsLookups(row, sess)


def runtime_obs(world, iid) -> dict:
    """{state id: value} of an instrument's runtime in ``world`` (evaluator view), {} when it has none."""
    try:
        obs = (world.backend.evaluator_read(iid) or {}).get("observations") or {}
    except Exception:  # noqa: BLE001
        return {}
    return {k: (v.get("value") if isinstance(v, dict) else v) for k, v in obs.items()}


_RID = [0]


def _scalar_diff(before, after):
    return {k: [before.get(k), v] for k, v in after.items() if before.get(k) != v and not isinstance(v, (dict, list))}


def advance_world(world, seconds) -> dict:
    """The lab time that passed in the text world since the last mirror, passed in the scene's world too (chemlab's own clock:
    backend.advance - the runtimes and the world's processes step as in any wait) -> {advanced_s, changed {iid: {state: [b, a]}}}."""
    b = getattr(world, "backend", None)
    if b is None or not seconds or float(seconds) <= 0:
        return {"advanced_s": 0.0, "changed": {}}
    iids = list(getattr(b, "instruments", {}) or {})
    before = {i: runtime_obs(world, i) for i in iids}
    done = b.advance(float(seconds))
    ch = {}
    for i in iids:
        d = _scalar_diff(before[i], runtime_obs(world, i))
        d.pop("clock.time_s", None)
        if d:
            ch[i] = d
    return {"advanced_s": round(float(done or 0.0), 3), "changed": ch}


def apply_world_calls(world, calls, tag="mirror") -> list:
    """12-21 (mirror1): instrument calls the lab task's text world completed, applied to another chemlab world (the scene's) the way
    chemlab applies an 'instrument_call' effect with principal 'evaluator' (world/executor.py _do_instrument_call: before_invoke,
    backend.evaluator_invoke, after_invoke).  The runtime does what it does with it (its own model, interlocks); an instrument the
    world does not have is skipped.  -> one entry per call: status, the runtime states it changed {state: [before, after]}."""
    out = []
    b = getattr(world, "backend", None)
    for i, c in enumerate(calls or []):
        iid, cap, args = c.get("instrument"), c.get("capability"), dict(c.get("arguments") or {})
        e = {"instrument": iid, "capability": cap}
        if b is None or iid not in (getattr(b, "instruments", None) or {}):
            out.append(dict(e, skipped="the scene's world has no such instrument"))
            continue
        before = runtime_obs(world, iid)
        try:
            world.before_invoke(iid, cap, args)
            _RID[0] += 1                   # a request id is used once (the runtime answers a repeated id as a conflict)
            r = b.evaluator_invoke(iid, cap, args, f"{tag}-{_RID[0]}") or {}
            world.after_invoke(iid, cap, args, r)
        except Exception as exc:  # noqa: BLE001 - the runtime / a world rule refused: recorded, nothing else done
            r = {"status": "failed", "error": {"code": type(exc).__name__, "message": str(exc)[:300]}}
        after = runtime_obs(world, iid)
        e["status"] = r.get("status")
        if (r.get("error") or {}).get("code"):
            e["code"] = r["error"]["code"]
        e["changed"] = _scalar_diff(before, after)
        out.append(e)
    return out


def moves(changed) -> bool:
    """A joint can follow only a number / flag: a change of text alone (a clock string) needs no physics settle."""
    return any(not isinstance(v[1], str) for v in changed.values())


def mirror_into(world, calls, advance_s=0.0, tag="mirror") -> dict:
    """The text world's lab time first (advance_world), then its completed calls (apply_world_calls)."""
    adv = advance_world(world, advance_s)
    res = apply_world_calls(world, calls, tag=tag)
    return {"advance": adv, "applied": res,
            "changed_any": any(moves(d) for d in adv["changed"].values()) or any(moves(r.get("changed") or {}) for r in res)}


def get():
    if PORT is None:
        raise RuntimeError("no room scene port in this host (rua/host2/labtask/scene_port.PORT is set by the room scene at start)")
    missing = [m for m in METHODS if not callable(getattr(PORT, m, None))]
    if missing:
        raise RuntimeError(f"the room scene port lacks {missing}")
    return PORT


def part_of(spec):
    """(the read-out's name of the part a door / valve verb moves, {"open": as the verb leaves it}); None for the other classes."""
    g, it, tgt = spec.get("gesture") or {}, str(spec.get("item")), spec.get("target")
    if spec.get("verb_class") == "valve":
        return it, {"open": tgt != "close"}
    if spec.get("verb_class") != "door":
        return None
    part = str(g.get("part") or it).split(":")[-1]
    shut = tgt in ("shut", "close") or (isinstance(g.get("target"), (int, float)) and abs(g["target"]) < 1e-6)
    return it if ":" in it else f"{spec.get('instrument')}:{part}", {"open": not shut}


class StandInSession:
    """One verb's session with no simulator: every control is 'reached'; done() ends it; close() judges by the verdict function
    (did(row, readout): told of every judged verb)."""

    def __init__(self, row, verdict, did=lambda row, readout: None):
        self.row, self.verdict, self.log, self.over, self.did = dict(row), verdict, [], None, did

    def state(self):
        return {"over": self.over, "hands": {}, "base": {"station": self.row.get("station")}}

    def facts(self):
        return f"- (stand-in scene) {self.row.get('verb_class')} at {self.row.get('station')}"

    def observe(self):
        return {"state": self.state()}

    def act(self, action):
        a = dict(action or {})
        if self.over:
            from rua.episode import EpisodeOver
            raise EpisodeOver("the step is over")
        self.over = "done" if a.get("control") == "done" else None
        o = {"control": a.get("control"), "status": "done" if self.over else "reached", "steps": 1}
        self.log.append({"i": len(self.log) + 1, "action": a, "outcome": o})
        return {"outcome": o, "state": self.state()}

    def _readout(self):
        v = self.verdict(self.row)
        if v is True or v is None:
            return {"success": True, "code": "OK", "progress": 1.0, "final": True}
        if v is False:
            return {"success": False, "code": "SKILL_FAILED", "progress": 0.0, "final": True}
        return dict({"success": v.get("code") == "LOST_LATE", "code": "SKILL_FAILED", "progress": 0.0, "final": True}, **v)

    def check(self):
        return {"readout": dict(self._readout(), final=bool(self.over))}

    def close(self):
        ro = self._readout()
        self.did(self.row, ro)
        return {"readout": ro, "primitives": len(self.log), "primitive_counts": {}, "sim_s": 0.0, "wall_s": 0.0}


class StandInPort:
    """verdict(row) -> True | False | {code, message}; world() -> the chemlab world (for the mirrored end read-out); overrides =
    {name: facts} the scene reports instead of the mirror (a test's physical disagreement)."""

    def __init__(self, verdict=lambda row: True, world=None, overrides=None, stations=(), carrier=None):
        """carrier: the stand-in scene's own world (or a callable giving it) that apply_calls changes (as the room's carrier world);
        None: the calls are only recorded."""
        self.verdict, self.world, self.overrides, self._stations = verdict, world, dict(overrides or {}), list(stations)
        self.rows, self.opened, self.closed = [], None, False
        self.carrier, self.applied = carrier, []
        self.assists, self.assist_fails, self.keeps = [], None, True       # 12-22: the helper's calls; why one fails; a held item stays held
        self.parts, self.fell = {}, False              # doors, lids, valves as the last done verb left them; a walk lost what the hand held

    def arrive(self):
        return {"arrival": "ready", "hands": {}, **({"lost": ["(stand-in) the item"]} if self.fell else {})}

    def _did(self, spec, readout=None):
        if readout is not None:                       # lost on the walk, or (LOST_LATE) held to the station and lost when the arms went up
            self.fell = readout.get("code") in ("CARRY_LOST", "LOST_LATE")
        p = part_of(spec) if readout is None or readout.get("success") else None
        if p is not None:
            self.parts[p[0]] = p[1]

    def apply_calls(self, calls, advance_s=0.0):
        w = self.carrier() if callable(self.carrier) else self.carrier
        out = mirror_into(w, calls, advance_s, tag="standin") if w is not None else {"applied": [{"recorded": True} for _ in calls]}
        self.applied += [dict(c, result=r) for c, r in zip(calls, out["applied"])]
        return out

    grips = ()                                    # the items this stand-in body has a grip for (hand_over); none = as a body without a library

    def assist(self, specs, snap=None, holding=None, mirror=(), hand_over=False):
        """The helper with no simulator (assist.py's answer form): every asked state is reached unless assist_fails(spec) gives why not."""
        from . import assist as AS
        self.assists.append({"specs": [dict(s) for s in specs], "holding": holding, "mirror": list(mirror or []), "hand_over": bool(hand_over)})
        N = AS.net(specs)
        why = [w for w in (self.assist_fails(s) for s in specs) if w] if self.assist_fails else []
        for s in specs if not why else ():
            self._did(s)
        one = specs[0].get("verb_class") if len(specs) == 1 else None
        held = holding if holding and one is not None and one not in ("pick", "place") and self.keeps and not self.fell else None
        helper = N["held"] or (holding if holding and holding not in N["items"] and not held else None)
        handed = {"handed": {"ok": helper in self.grips, "kind": helper}} if helper and hand_over else {}
        if handed and handed["handed"]["ok"]:
            held, helper, self.fell = helper, None, False
        return {"done": not why, "why_not": "; ".join(why) or None, "how": "stand-in", "n_specs": len(specs), "station": N["station"],
                "held": held, "helper": helper, **handed}

    def open(self, task_id, start_station):
        self.opened = {"task": task_id, "station": start_station}
        return {"station": start_station, "scene": "stand-in (no simulator)"}

    def session(self, row, out_dir=None):
        self.rows.append(dict(row))
        return StandInSession(row, self.verdict, self._did)

    def station_ids(self):
        return list(self._stations)

    def body_of(self, name):
        return f"/standin/{name}"

    def readout(self, names):
        from .milestones import container_fact
        w = self.world() if callable(self.world) else self.world
        out = {}
        for n in names:
            if n in self.overrides:
                out[n] = dict(self.overrides[n])
                continue
            if w is None:
                out[n] = {"missing": True}
            elif n in (getattr(w, "containers", None) or {}):
                out[n] = dict(container_fact(w, n), held=False, upright=True)
            elif n.endswith(":sash"):
                iid = n.split(":", 1)[0]
                h = ((w.backend.evaluator_read(iid) or {}).get("observations") or {}).get("sash.height_m")
                h = h.get("value") if isinstance(h, dict) else h
                out[n] = {"open": None if h is None else float(h) >= 0.01, "joint": h}
            elif n.endswith(":door"):                                      # an instrument's own door
                iid = n.split(":", 1)[0]
                try:
                    h = ((w.backend.evaluator_read(iid) or {}).get("observations") or {}).get("door.angle_rad")
                except Exception:  # noqa: BLE001 - a storage cabinet: not an instrument
                    h = None
                h = h.get("value") if isinstance(h, dict) else h
                out[n] = dict(self.parts.get(n) or {"missing": True}) if h is None else {"open": abs(float(h)) >= 0.05, "joint": h}
            elif n in self.parts:
                out[n] = dict(self.parts[n])
            else:
                net = w.__dict__.get("gas")
                cy = (getattr(net, "cylinders", None) or {}).get(n) if net is not None else None
                out[n] = {"open": bool(cy.valve_open)} if cy is not None else {"missing": True}
        return out

    def close(self):
        self.closed = True
        return {}
