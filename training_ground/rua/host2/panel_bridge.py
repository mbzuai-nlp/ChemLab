"""bridges3: the instruments' own key registration (Matterix chemsim/panel_ui.py PanelInput, virtual keys) heard from the body.

PanelInput registers a virtual key (a control modelled as a static mesh: the XPR204E balance's draft-shield keys, tare, ...) when
  (a) the robot's fingertip point - the scene frame ``<ee_frame>_<agent>`` (the Franka's ee_frame_robot) moved ``tip_offset_m`` along
      its z axis - lies inside the key's zone box (+ ``zone_margin_m``), and
  (b) when the key's carrying link has a ``panel_touch_<link>_<asset>`` ContactSensor: that sensor's force from the robot's finger
      bodies (the sensor's filter: the Franka fingers) is above ``zone_contact_threshold_N``.
On host2 the Franka is parked off the floor, so (a) and (b) never hold and no key of any instrument registers (room round 3 R2).

The bridge, per PanelInput instance with virtual keys, for one episode (installed by session.TwoHandSession, removed in _unbridge):
  * ``_ee`` is a stand-in frame whose point, after the rule's own ``tip_offset_m`` along its z axis, is exactly one pressing tip of
    the body: every fingertip the body reports for pressing (``adapter.fingertip_w`` for each hand and each ``spec.fingertips`` -
    the same source the press judge's end point uses, session._press_end_env) and, when a hand holds a press tool, the tool's tip
    (EpisodeBase._tool_end_w, as bridges2 U9).  The rule's own ``_zone_pressed`` runs once per tip (unchanged code, zone box,
    margin); a key is down when it is down for any tip.
  * ``_finger_contact(link)`` answers, for a link with a panel_touch sensor that is filtered (the Franka fingers), from a PhysX contact
    view of the sensor's link filtered to the body's finger links (``adapter.finger_link_paths``; plus a held press tool's prim):
    the same max-over-filters force norm against the rule's own ``zone_contact_threshold_N``.  A link without a sensor: None, as
    before; an unfiltered sensor: the scene's own reading, as before.
Nothing else of the rule changes: zone sizes, margin, thresholds, long-press times, debounce (min_press_s), chords, what is sent.
No robot, link or joint name is written here; the body is read only through bodies.HandBody.
"""
from __future__ import annotations

_MISSING = object()
FAR_M = 1.0e6                     # where the stand-in frame stands when the body reports no tip (never inside a zone)


def _np():
    import numpy as np

    return np


class _TipData:
    """What PanelInput reads of its ee frame: target_pos_w / target_quat_w, (num_envs, 1, 3) / (num_envs, 1, 4), quat (x, y, z, w)."""

    def __init__(self, n, device):
        import torch

        self.target_pos_w = torch.full((n, 1, 3), FAR_M, dtype=torch.float32, device=device)
        q = torch.zeros((n, 1, 4), dtype=torch.float32, device=device)
        q[..., 3] = 1.0                                        # identity: the frame's z axis is the world's z axis
        self.target_quat_w = q


class TipFrame:
    """The stand-in for the scene's ``<ee_frame>_<agent>`` frame: set(e, p_w, offset) puts its point so that the rule's own
    ``tip + tip_offset_m * z`` lands exactly on the body's tip p_w (identity rotation: z = world z)."""

    def __init__(self, n, device):
        self.data = _TipData(n, device)

    def set(self, e, p_w, offset_m):
        import torch

        d = self.data.target_pos_w
        d.fill_(FAR_M)
        if p_w is not None:
            d[e, 0] = torch.tensor([float(p_w[0]), float(p_w[1]), float(p_w[2]) - float(offset_m or 0.0)], dtype=d.dtype, device=d.device)


def zone_semantics(env) -> list:
    """Every PanelInput of the env that has virtual keys (zone detection)."""
    from . import scene as SC

    return [s for s in SC.semantics_of(env, "PanelInput") if list(getattr(getattr(s, "cfg", None), "virtual_keys", None) or [])
            and getattr(s, "bridge", None) is not None]


def _zone_records(sem, frame) -> tuple:
    """The rule's own zone-key records.  When the scene had no ee frame at init(), init() left the virtual keys out ('virtual keys
    disabled'); then init() runs once more on a copy whose ee-frame lookup answers the stand-in frame, and only its zone records
    (with _frames / the panel_touch sensors) are taken.  -> (records added, saved _frames, saved _link_sensors)."""
    if any(k.get("detect") == "zone" for k in sem._keys):
        return [], _MISSING, None
    import copy

    tmp = copy.copy(sem)
    tmp._keys, tmp._knobs, tmp._levers, tmp._link_sensors = [], [], [], dict(sem._link_sensors)
    ee_key = f"{sem.cfg.ee_frame}_{sem.cfg.agent}"
    tmp._scene_item = lambda key, _s=sem: frame if key == ee_key else type(_s)._scene_item(_s, key)
    tmp.print_status = lambda *a, **k: None
    tmp.init()
    added = [k for k in tmp._keys if k.get("detect") == "zone"]
    saved_frames, saved_sensors = sem.__dict__.get("_frames", _MISSING), dict(sem._link_sensors)
    sem._keys.extend(added)
    if getattr(sem, "_frames", None) is None:
        sem._frames = tmp._frames
    sem._link_sensors.update(tmp._link_sensors)
    return added, saved_frames, saved_sensors


class PanelHand:
    """The body's pressing tips and finger contact for PanelInput, for one episode (only bodies.HandBody is read).

    tips_fn() -> list of world points; contact_fn(sensor_prim_path, threshold_n) -> bool for env e (cached per physics step)."""

    def __init__(self, tips_fn, contact_fn, env_index=0, step_key=None):
        self.tips_fn, self.contact_fn, self.e = tips_fn, contact_fn, int(env_index)
        self.step_key = step_key or (lambda: None)
        self._tips = (_MISSING, [])
        self._contact = {}
        self.counts = {"zone_calls": 0, "zone_down": 0, "contact_reads": 0}

    def tips(self):
        k = self.step_key()
        if k is None or self._tips[0] != k:
            try:
                t = [p for p in (self.tips_fn() or []) if p is not None]
            except Exception:  # noqa: BLE001  (a body not ready yet reports no tip: no key is down)
                t = []
            self._tips = (k, t)
        return self._tips[1]

    def contact(self, path, threshold_n):
        k = (self.step_key(), path)
        if k[0] is None or k not in self._contact:
            if k[0] is not None and len(self._contact) > 256:
                self._contact.clear()
            self.counts["contact_reads"] += 1
            self._contact[k] = bool(self.contact_fn(path, threshold_n))
        return self._contact[k]


def install(sem, ph: PanelHand) -> dict:
    """Bridge one PanelInput instance for the episode -> saved state for uninstall."""
    orig_zone = type(sem)._zone_pressed
    orig_contact = type(sem)._finger_contact
    n = int(sem.env.num_envs)
    frame = TipFrame(n, sem.env.device)
    saved = {"_ee": sem.__dict__.get("_ee", _MISSING), "_zone_pressed": sem.__dict__.get("_zone_pressed", _MISSING),
             "_finger_contact": sem.__dict__.get("_finger_contact", _MISSING)}
    sem._ee = frame
    added, saved_frames, saved_sensors = _zone_records(sem, frame)
    saved.update(added=added, frames=saved_frames, sensors=saved_sensors, log_at=len(getattr(sem, "log", []) or []))
    off = float(getattr(sem.cfg, "tip_offset_m", 0.0) or 0.0)
    thr = float(getattr(sem.cfg, "zone_contact_threshold_N", 0.0))

    def _finger_contact(link, _sem=sem):
        s = _sem._link_sensors.get(link)
        if s is None:
            return None                                          # the rule's own answer: no sensor, no contact needed
        filt = list(getattr(getattr(s, "cfg", None), "filter_prim_paths_expr", None) or [])
        if not filt:
            return orig_contact(_sem, link)                      # an unfiltered sensor counts any contact: the scene's own reading
        path = str(s.cfg.prim_path).replace("env_.*", f"env_{ph.e}")
        down = ph.contact(path, thr)
        return [bool(down) if e == ph.e else False for e in range(n)]

    def _zone_pressed(k, _sem=sem):
        ph.counts["zone_calls"] += 1
        out = [False] * n
        for p in ph.tips():
            frame.set(ph.e, p, off)
            r = orig_zone(_sem, k)
            out = [a or bool(b) for a, b in zip(out, r)]
            if out[ph.e]:
                ph.counts["zone_down"] += 1
                break
        frame.set(ph.e, None, off)
        return out

    sem._finger_contact = _finger_contact
    sem._zone_pressed = _zone_pressed
    return saved


def uninstall(sem, saved: dict):
    saved = dict(saved)
    added, frames, sensors = saved.pop("added", []), saved.pop("frames", _MISSING), saved.pop("sensors", None)
    saved.pop("log_at", None)
    if added:
        sem._keys[:] = [k for k in sem._keys if not any(k is a for a in added)]
        if frames is _MISSING:
            sem.__dict__.pop("_frames", None)
        else:
            sem._frames = frames
        if sensors is not None:
            sem._link_sensors.clear()
            sem._link_sensors.update(sensors)
    for k, v in saved.items():
        if v is _MISSING:
            sem.__dict__.pop(k, None)
        else:
            setattr(sem, k, v)


# ------------------------------------------------------------------------------------------------ the episode's side (HandBody only)
def body_tips_fn(ses):
    """World points of the body's pressing tips: every hand x spec.fingertips (adapter.fingertip_w, the press judge's source) and a
    held press tool's tip (EpisodeBase._tool_end_w, env frame -> world)."""
    np = _np()
    from rua.episode import EpisodeBase

    def tips():
        out = []
        for h in ses.ad.hands(ses.bs):
            for f in tuple(getattr(ses.spec, "fingertips", ()) or ()):
                out.append(np.asarray(ses.ad.fingertip_w(ses.bs, h, f), float))
        try:
            t = EpisodeBase._tool_end_w(ses)
        except Exception:  # noqa: BLE001
            t = None
        if t is not None:
            out.append(np.asarray(t, float) + ses._o0())
        return out

    return tips


def body_contact_fn(ses):
    """Contact of the body's finger links (adapter.finger_link_paths; + a held press tool's prim) on a sensor's link prim: a PhysX
    contact view per (link, filter set), the force matrix's largest norm above the rule's threshold."""
    np = _np()
    views = {}

    def tool_prims():
        try:
            t = ses._held_press_tool()
        except Exception:  # noqa: BLE001
            t = None
        if not t:
            return []
        try:
            p = ses.inner.env.scene[t].cfg.prim_path
            return [str(p).replace("env_.*", f"env_{int(getattr(ses.inner, 'env_index', 0))}")]
        except Exception:  # noqa: BLE001
            return []

    def contact(path, threshold_n):
        from isaaclab_physx.physics import PhysxManager

        filt = tuple(ses.ad.finger_link_paths(ses.bs)) + tuple(tool_prims())
        key = (path, filt)
        if key not in views:
            views[key] = PhysxManager.get_physics_sim_view().create_rigid_contact_view([path], filter_patterns=[list(filt)])
        fm = views[key].get_contact_force_matrix(ses.ad.physics_dt)
        fm = np.asarray(fm.torch.cpu() if hasattr(fm, "torch") else fm, float).reshape(-1, 3)
        return bool(fm.size) and float(np.linalg.norm(fm, axis=1).max()) > float(threshold_n)

    return contact


def install_all(ses) -> list:
    """All PanelInputs with virtual keys of the episode's env -> [(sem, saved)]; ses.panel_hand keeps the counts."""
    e = int(getattr(ses.inner, "env_index", 0))
    ph = PanelHand(body_tips_fn(ses), body_contact_fn(ses), e, step_key=lambda: getattr(ses.proxy, "n", None))
    ses.panel_hand = ph
    from . import scene as SC

    every = SC.semantics_of(ses.inner.env, "PanelInput")
    pairs = [(s, install(s, ph)) for s in zone_semantics(ses.inner.env)]
    try:                                                       # evidence only: what the bridge found at the episode's start
        import json
        import os

        with open(os.path.join(ses.dir, "panel_input_install.json"), "w") as f:
            json.dump({"panel_inputs": len(every), "with_virtual_keys": len(pairs),
                       "panels": {getattr(s, "name", "?"): {"zone_keys": [k["input"] for k in s._keys if k.get("detect") == "zone"],
                                                            "added_by_bridge": len(sv.get("added") or [])} for s, sv in pairs}}, f, indent=1)
    except Exception:  # noqa: BLE001
        pass
    return pairs


def record(pairs, ph=None) -> dict:
    """What the bridge saw this episode: per PanelInput, its zone keys (and whether the bridge had to add them), the gestures the
    rule sent since install (its own log), and the bridge's counters."""
    out = {"counts": dict(getattr(ph, "counts", {}) or {}), "panels": []}
    for s, saved in pairs or []:
        out["panels"].append({"panel": getattr(s, "name", None), "zone_keys": [k["input"] for k in s._keys if k.get("detect") == "zone"],
                              "zone_keys_added_by_bridge": [k["input"] for k in saved.get("added", [])],
                              "sent": list((getattr(s, "log", []) or [])[saved.get("log_at", 0):])})
    return out


def uninstall_all(pairs, ses=None):
    if ses is not None:
        try:
            import json
            import os

            rec = record(pairs, getattr(ses, "panel_hand", None))
            rec["panels"] = [p for p in rec["panels"] if p["sent"]] + [{"panel": p["panel"], "zone_keys": len(p["zone_keys"]),
                                                                       "added": len(p["zone_keys_added_by_bridge"])}
                                                                      for p in rec["panels"] if not p["sent"]]
            with open(os.path.join(ses.dir, "panel_input.json"), "w") as f:
                json.dump(rec, f, indent=1, default=str)
        except Exception:  # noqa: BLE001  (the record is evidence only)
            pass
    for s, saved in pairs or []:
        uninstall(s, saved)
