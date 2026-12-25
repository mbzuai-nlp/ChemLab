"""Lab-physics sweep 1214 (agent dyn_sweep): rua/isaac/host.py plus read-only / test-only routes for the model-free physics check
(rua/physcheck).  Started like host.py, only through rua/isaac_guard.sh (rua/isaac/pool.py), with RUA_HOST_SCRIPT=host_phys.py in the
environment (rua/isaac/launch.sh runs rua/isaac/$RUA_HOST_SCRIPT, default host.py).  host.py is unchanged: its source is executed up to
its final ``RH.main()`` block (as host_export.py does), the routes are added to its ROUTES_POST, then the same block runs.  Every
existing route, the scripted / gold path and text mode behave exactly as on host.py (nothing here runs unless one of these routes is
called).

    POST /rua/x/phys/inventory   {ep}                                         bodies, joints (limits, drive, friction), places, dt
    POST /rua/x/phys/settle      {ep, seconds=5}                              hold untouched: per body / joint motion, sink at rest
    POST /rua/x/phys/record      {ep, full?}                                  text record vs scene read-out per container / joint
    POST /rua/x/phys/joint_hold  {ep, articulation, joint, frac, hold_s, nudge_v, nudge_s}
    POST /rua/x/phys/drop        {ep, body, x, y, height_m, seconds, support_hint}
    POST /rua/x/phys/surface     {ep, points: [[key, x, y, z_rest], ...]}    visible surface vs collider top (static)
    POST /rua/x/phys/drop        {..., z_rest, from_rest: true}                place into an instrument slot (lowered to its rest point)
    POST /rua/x/phys/parts       {ep}                                         parts the instruments' own state moves, with the seats on them
    POST /rua/x/phys/instrument_cycle {ep, articulation, moves: {joint: value}, loads: [{cid, loc}]}   one out-and-back cycle of such parts
    POST /rua/x/phys/grip_hold   {ep, container, hold_s}                       the scene's own pick, a base move, a still hold

Instead of {ep} (an open RUA step episode) the routes also take {rh_ep}: the episode of the host's own POST /reset {task_id,
gold_shim: true} (the start scene as built, no gold call run; rua/physcheck/run.py --open rh, the default).
All run on the main thread (RH.Q) inside the open episode; they move only the scene's own joints / bodies through the asset API and
put them back; the episode is closed afterwards by the client (the next reset rebuilds the scene).
"""
from __future__ import annotations

from pathlib import Path

_HOST = Path(__file__).resolve().parent / "host.py"
_src = _HOST.read_text()
_cut = _src.rindex("\ntry:\n    RH.main()")
NS = {"__name__": "rua_host_phys", "__file__": str(_HOST)}
exec(compile(_src[:_cut], str(_HOST), "exec"), NS)          # noqa: S102 - our own repo file, read-only
RH, HostErr = NS["RH"], NS["HostErr"]

from rua.physcheck import sim as SIM  # noqa: E402


def _on_main(req, fn):
    import time as _time

    t0 = _time.time()
    try:
        return _on_main_inner(req, fn)
    finally:
        NS["log"](f"[phys] {req.get('_route', '?')} {req.get('body') or req.get('joint') or ''} wall {_time.time() - t0:.1f} s")


def _on_main_inner(req, fn):
    if req.get("rh_ep"):
        # 1214 pilot: the start scene opened through the host's own POST /reset {task_id, gold_shim: true} (scene built, world
        # attached, no gold turn run): no RUA step episode; the physics routes work on the host's scene directly
        if NS["EP"]["id"] is not None:
            raise HostErr("BUSY", "a RUA step episode holds the scene")
        if req["rh_ep"] != RH.CUR.get("ep") or RH.CUR.get("done") or RH.HOST.ex is None:
            raise HostErr("NO_EPISODE", f"{req['rh_ep']!r} is not the host's open episode")
        return RH.Q.submit(lambda: fn(RH.HOST.ex), timeout=3600.0)
    sess = NS["_need_ep"](req)
    if NS["EP"].get("kind") == "verb":
        raise HostErr("CONTRACT", "physics routes are for step episodes only")
    if NS["EP"].get("split") != "train":
        raise HostErr("SPLIT_VIOLATION", "physics routes run on train steps only")
    return sess._main(lambda: fn(sess.inner))


def r_inventory(req):
    return _on_main(req, SIM.inventory)


def r_settle(req):
    return _on_main(req, lambda inner: SIM.settle(inner, float(req.get("seconds", 5.0)), bool(req.get("sink_probe", True))))


def r_record(req):
    return _on_main(req, lambda inner: SIM.record(inner, bool(req.get("full"))))


def r_spin_probe(req):
    return _on_main(req, lambda inner: SIM.spin_probe(inner, str(req["articulation"]), str(req["joint"]), str(req["body"]),
                                                      float(req.get("seconds", 3.0)), str(req.get("variant", "as_is"))))


def r_joint_hold(req):
    return _on_main(req, lambda inner: SIM.joint_hold(inner, str(req["articulation"]), str(req["joint"]), float(req.get("frac", 0.9)),
                                                      float(req.get("hold_s", 3.0)), req.get("nudge_v"), float(req.get("nudge_s", 2.0))))


def r_drop(req):
    return _on_main(req, lambda inner: SIM.drop(inner, str(req["body"]), float(req["x"]), float(req["y"]), float(req.get("height_m", 0.03)),
                                                float(req.get("seconds", 1.5)), req.get("support_hint"),
                                                None if req.get("z_rest") is None else float(req["z_rest"]), bool(req.get("from_rest"))))


def r_seat_place(req):
    return _on_main(req, lambda inner: SIM.seat_place(inner, str(req["cid"]), dict(req["loc"]), float(req.get("seconds", 1.5)),
                                                      float(req.get("lift_m", 0.002)), keep=bool(req.get("keep"))))


def r_parts(req):
    return _on_main(req, lambda inner: {"parts": SIM.part_rows(inner)})


def r_instrument_cycle(req):
    return _on_main(req, lambda inner: SIM.instrument_cycle(inner, str(req["articulation"]), dict(req["moves"]), req.get("loads") or [],
                                                            float(req.get("dwell_s", 1.0)), float(req.get("max_s", 20.0)),
                                                            float(req.get("spin_s", 4.0))))


def r_unplace(req):
    return _on_main(req, lambda inner: {"taken_away": SIM.unplace(inner)})      # items left by seat_place {keep: true}


def r_grip_hold(req):
    return _on_main(req, lambda inner: SIM.grip_hold(inner, str(req["container"]), float(req.get("hold_s", 2.0))))


def r_slide(req):
    return _on_main(req, lambda inner: SIM.slide(inner, str(req["body"]), float(req.get("v0", 0.3)), float(req.get("seconds", 2.0)),
                                                 tuple(float(c) for c in (req.get("direction") or (1.0, 0.0)))))


def r_breakaway(req):
    return _on_main(req, lambda inner: SIM.breakaway(inner, str(req["articulation"]), str(req["joint"]), float(req.get("frac", 0.5)),
                                                     [float(x) for x in req.get("efforts") or [1, 2, 4, 8, 16]], float(req.get("seconds", 0.5)),
                                                     float(req.get("move_tol", 0.001))))


def r_handset_verb(req):
    return _on_main(req, lambda inner: SIM.handset_verb(inner, req.get("articulation"), req.get("joint"), req.get("q"), req.get("body"),
                                                        req.get("pos"), req.get("quat"), str(req.get("verb", "goto")), req.get("station"),
                                                        float(req.get("wait_s", 1.0))))


def r_surface(req):
    return _on_main(req, lambda inner: {"points": SIM.surface_probe(inner, [tuple(p) for p in req.get("points") or []])})


for _k, _f in (("inventory", r_inventory), ("settle", r_settle), ("record", r_record), ("spin_probe", r_spin_probe), ("joint_hold", r_joint_hold), ("drop", r_drop),
               ("surface", r_surface), ("grip_hold", r_grip_hold), ("slide", r_slide), ("breakaway", r_breakaway), ("handset_verb", r_handset_verb), ("seat_place", r_seat_place),
               ("parts", r_parts), ("unplace", r_unplace), ("instrument_cycle", r_instrument_cycle)):
    NS["ROUTES_POST"]["/rua/x/phys/" + _k] = (lambda f, k: (lambda req: f(dict(req, _route=k))))(_f, _k)
NS["log"]("physics check routes on: POST /rua/x/phys/{inventory,settle,record,joint_hold,drop,surface,grip_hold,slide,breakaway,handset_verb}")

try:
    RH.main()
except BaseException:  # noqa: BLE001
    RH.log("FATAL\n" + __import__("traceback").format_exc())
    raise
finally:
    RH.B.simulation_app.close()
