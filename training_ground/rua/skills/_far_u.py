"""HOST2_FAR_U=1: a vessel or tool of the step that stands at another station is told with its place along that station's line, in base()'s own number.

run4, lab 1: pipettings from the chromatograph's bench into a vessel of the analysis bench (3.6 m away): 2 of 7 done, 0 of 3 into the 2 mL vial.  The line named the station, not where along it the vessel
stands; all 11 walks went to u_m 0.0, the station's middle, where the vial stands 0.28 m to the right and the left hand with the pipette gets to it only round the robot's own head (by the body's look from
u_m 0.5: straight).  A fact of the room, no place is advised.

value 2: and where the room's own floor map has that place taken, the line says so and names the nearest one on the line that it has free.  run5 (value 1), lab 1: the pipette's stand at the
chromatograph is straight ahead from u_m -0.19, where the room's stool stands (the station's u_m 0 is the first free place beside it): 5 of 6 drives to a place left of 0 met the stool with up to 97 N and
turned or shifted the robot, 0 of 3 of those tries were done.  run4 (no such words) drove to u_m 0.0 there: 25 of 25 that set out arrived."""
from __future__ import annotations

import math
import os


def on() -> bool:
    return os.environ.get("HOST2_FAR_U", "0") in ("1", "2")


STEP_M, FAR_ALONG_M = 0.05, 0.8                              # places asked along the line, as the room places its stations (room/nav.free_u0); base() takes u_m to 0.8


def _floor(st):
    """u -> has the room's floor map the robot's outline free there, facing the station at the distance a walk ends at; None: no room, or a body without an outline."""
    from rua.host2 import scene as SC
    ad, fp = SC.STATE.get("adapter"), SC.body_footprint()
    if ad is None or fp is None:
        return None
    occ, f, o, v = SC.room_nav()[1], float(st["facing_yaw"]), st["origin_xy"], st["direction_xy"]
    return lambda u: bool(occ.box_free(SC.to_room_xy(SC.STATE["inner"], ad.frame_from_front(o[0], o[1], u, ad.v_default, f, v)), math.atan2(math.sin(f), math.cos(f)), fp))


def free_near(st, u) -> dict:
    """{"free": the place of the line nearest to u that the floor map has free} where u itself is taken; {}: it is free, nothing is free, or it cannot be asked."""
    ok = _floor(st)
    if ok is None or ok(u):
        return {}
    r = st.get("u_range") or (-FAR_ALONG_M, FAR_ALONG_M)
    n = int(round(FAR_ALONG_M / STEP_M))
    got = [round(i * STEP_M, 2) for i in range(-n, n + 1) if float(r[0]) - 1e-9 <= i * STEP_M <= float(r[1]) + 1e-9 and ok(round(i * STEP_M, 2))]
    return {"free": min(got, key=lambda x: (abs(x - u), abs(x)))} if got else {}


def add(sess, f, p) -> dict | None:
    """f: {m, at} of the point p (world).  With "u": the wheels' place along that station's line at which the point is straight ahead; f as it is where the switch is off, no station is named, or no such
    place is on the line."""
    if not on() or not f or not f.get("at"):
        return f
    try:
        st = sess.bs.stations[f["at"]]
        o, v, r = st["origin_xy"], st["direction_xy"], st.get("u_range")
        u = (float(p[0]) - float(o[0])) * float(v[0]) + (float(p[1]) - float(o[1])) * float(v[1])
    except Exception:  # noqa: BLE001 - a fact for a line, never the end of a turn
        return f
    if r is not None and not float(r[0]) <= u <= float(r[1]):
        return f
    f = dict(f, u=round(u, 2) + 0.0)
    if os.environ.get("HOST2_FAR_U") == "2":
        try:
            f.update(free_near(st, f["u"]))
        except Exception:  # noqa: BLE001 - as above: the place stays named as with 1
            pass
    return f


def words(f) -> str:
    """' (straight ahead of the robot there at u_m 0.28)' behind the station's name."""
    if f.get("u") is None:
        return ""
    free = "" if f.get("free") is None else f"; the room's floor map has that place taken, the nearest free one on the line is u_m {f['free'] + 0.0:g}"
    return f" (straight ahead of the robot there at u_m {f['u'] + 0.0:g}{free})"
