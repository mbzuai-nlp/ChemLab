"""The gas sorption analyser's port takes a cell that is pushed home, a hand on it or not (12-23; "how does a person set the
cell into the real instrument's port ... and does our station ask the same?").  Setting HOST2_AUTOSORB_PORT_FIT=1; default 0 = exactly as before.  Not with
the collars as joints (HOST2_AUTOSORB_COLLAR): there the collar's own rule decides (rua/host2/collar_hold.py).

The real port: the stem goes up into the port's fitting through a sleeve nut with an O-ring; the O-ring's fit carries the cell from the moment the stem is
in, while the hand still holds it, and the hand then lets go of a cell that does not move (the build's own assumption for the row of ports without
collars: "the seat that holds it in the real instrument", occupant_follow).

What was wrong: the lab holds a cell at a port by a fixed joint only once NO hand holds it, and only if at that very look the cell's mouth is within 5 mm
of the port's axis (the build's own numbers: 5 mm across, 8 mm under to 12 mm over the port's point, 10 deg).  Nothing guides the stem on the way: the
port is a point under the head, not a bore.  Fingers that open on a 28 g cell push it as they leave: in the records of 12-23 every cell that was let go
with its base on the port's axis within 0.2 to 4.4 mm was refused, its mouth 5.4 to 12.6 mm off at 1 to 2 deg ("[occupant] row 536: ... not held at hang
slot", 12 of 12 such lines in a record of the project and a record of the project), and fell 340 mm.  Places into a port: the model 0 of 21, hands of
three agents 3 of 17.

Here, only for the analyser's cells at its three analysis ports:
  * a cell a hand holds in a free port's seat (the build's own seat test and numbers, nothing loosened), standing still there for STILL_S, is taken by
    the port: the joint goes on where the cell is, no pose is written;
  * the hand that brought it home does not take it off again: it opens and leaves a cell that hangs;
  * any later grip takes it out, as before (the pick), and the port does not take it back before it has left the seat or the hand has let go.
NOT modelled: the sleeve nut itself (that is HOST2_AUTOSORB_COLLAR); the stem's way up into a bore (the port stays a point: a cell may come to it from
the front at its own height); the pull that draws a seated cell out of the fit in the hand that seated it (the build's own: 30 mm from its joint).

No judge, tolerance or amount changes.  One wrap around the build's rule 'a hand holds it' (OccupantFollow._held), made once per process, as
rua/host2/collar_hold.py and glass_repairs.clip_release do; each keeps the other's answer."""
from __future__ import annotations

import math
import os

ENV = "HOST2_AUTOSORB_PORT_FIT"
ENV_TEXT = "HOST2_AUTOSORB_PORT_TRUE"     # the text alone: the port's own numbers in the place step, the port itself as built
IID = "antonpaar_autosorb6100"
KIND = "instrument_part.autosorb_tube_"
STILL_S = 0.2
STILL_M = 0.003                      # standing still: within 3 mm of where it stood when the count began.  A held cell's speed reads 4 to 50 mm/s by itself (measured 23:22 to 23:34), and with
                                     # 1 mm the fit took a cell held at the seat in 1 try of 2; a cell on its way at 20 mm/s or more moves 4 mm in that time and is not taken
_SEEN: list = []                      # the holders this process has asked (for the step's text)


def on() -> bool:
    if os.environ.get(ENV, "0") != "1":
        return False
    try:
        from rua.host2 import collar as CL

        return not CL.on()
    except Exception:  # noqa: BLE001 - no collar module: the row of ports as built
        return True


def text_on() -> bool:
    """the place step says the port's own numbers: with HOST2_AUTOSORB_PORT_TRUE=1 (nothing else changes) or with the fit itself; never with collars (their own rule)"""
    if os.environ.get(ENV_TEXT, "0") != "1" and os.environ.get(ENV, "0") != "1":
        return False
    try:
        from rua.host2 import collar as CL

        return not CL.on()
    except Exception:  # noqa: BLE001
        return True


def holder_of(inner):
    """the build's holder of hanging things in that executor (for the text when the fit itself is off and has asked none), or None"""
    try:
        return next((v for v in vars(inner).values() if type(v).__name__ == "OccupantFollow"), None)
    except Exception:  # noqa: BLE001
        return None


def is_port(s) -> bool:
    """one of the analyser's ports a cell hangs from"""
    return s.get("iid") == IID and bool(s.get("hang"))


def is_cell(follow, name) -> bool:
    try:
        return str(follow.scene.assets.get(name) or "").startswith(KIND)
    except Exception:  # noqa: BLE001
        return False


def looks(follow) -> int:
    """how many looks of the holder STILL_S is (it looks every physics step)"""
    n = follow.__dict__.get("_cell_fit_looks")
    if n is None:
        dt = 0.0
        for get in (lambda: follow.env.physics_dt, lambda: follow.env.sim.get_physics_dt(), lambda: follow.env.sim.cfg.dt):
            try:
                dt = float(get())
            except Exception:  # noqa: BLE001
                continue
            if dt > 0:
                break
        n = follow._cell_fit_looks = max(1, int(math.ceil(STILL_S / dt))) if dt > 0 else 24
    return n


def _in_seat(follow, s, name) -> bool:
    """the build's own seat test, nothing added"""
    return bool(follow._seat(s, name, False)[0])


def _pos(follow, name):
    """where the cell is now (the simulator's own frame), or None"""
    try:
        from matterix_tasks.chemlab_embodied import occupant_follow as OF

        return tuple(float(c) for c in OF._t(follow.env.scene[name].data.root_link_pos_w)[follow.e])
    except Exception:  # noqa: BLE001
        return None


def keeps(follow, name, held: bool) -> bool:
    """Is the cell `name` the port's and not the hand's?  held: the build's own answer to 'a hand holds it'."""
    st = follow.__dict__.setdefault("_cell_fit", {"home": set(), "taken": set(), "still": {}, "gone": {}})
    st.setdefault("gone", {})
    if not held:                                                  # no hand on it.  Closed fingers read empty for a single look now and then (session._bridge_stand's
        g = st["gone"][name] = st["gone"].get(name, 0) + 1        # note; seen here 23:25: the fit was on, one empty look, and the same hand counted as a later grip):
        if g >= looks(follow):                                    # the hand has let go when it has read empty for STILL_S
            st["home"].discard(name)
            st["taken"].discard(name)
            st["still"].pop(name, None)
        return False
    st["gone"].pop(name, None)
    j = (follow.joints or {}).get(name)
    if j and j.get("on"):
        if name in st["home"] and is_port(follow.slots[j["slot"]]):
            return True                                           # the hand that brought it home does not take it off
        if is_port(follow.slots[j["slot"]]):
            st["taken"].add(name)                                 # a later grip: out of the port, as before
        return False
    seat = next((s for s in follow.slots if is_port(s) and s.get("occupant") is None and _in_seat(follow, s, name)), None)
    if name in st["taken"]:
        if seat is None:
            st["taken"].discard(name)                             # it has left the seat: the next time it is pushed home the port takes it
        return False
    if seat is None:
        st["still"].pop(name, None)
        st["home"].discard(name)
        return False
    p, c = _pos(follow, name), st["still"].get(name)
    if c is None or (p is not None and c[1] is not None and math.dist(p, c[1]) > STILL_M):
        c = st["still"][name] = [0, p]                            # it has moved: standing still begins anew (a cell on its way through the seat is not taken)
    c[0] += 1
    if c[0] < looks(follow):
        return False
    st["home"].add(name)
    st["still"].pop(name, None)
    follow._was_held.discard(name)                                # the joint where the cell is: the hand brought it, no pose is written
    return True


def wrap(C) -> bool:
    """`keeps` put before the holder's rule 'a hand holds it' (C._held), once."""
    if getattr(C._held, "_cell_fit", False):
        return False
    orig = C._held

    def _held(self, name, _o=orig):
        h = bool(_o(self, name))
        if not on() or not self.__dict__.get("_cell_fit_ports", True):
            return h
        try:
            if "_cell_fit_ports" not in self.__dict__:
                self._cell_fit_ports = any(is_port(s) for s in self.slots)
                if not self._cell_fit_ports:
                    return h
                _SEEN[:] = [self]
            if not is_cell(self, name):
                return h
            return False if keeps(self, name, h) else h
        except Exception as exc:  # noqa: BLE001 - the build's answer stands
            if not self.__dict__.get("_cell_fit_said"):
                self._cell_fit_said = True
                print(f"[host2] cell fit: no answer for {name} ({type(exc).__name__}: {str(exc)[:160]}); the build's rule stands", flush=True)
            return h

    _held._cell_fit = True
    for k in ("_collar_hold",):                                   # the marks of the wraps under this one stay readable
        if getattr(orig, k, False):
            setattr(_held, k, True)
    C._held = _held
    return True


def install() -> bool:
    if not on():
        return False
    from matterix_tasks.chemlab_embodied import occupant_follow as OF

    new = wrap(OF.OccupantFollow)
    if new:
        print(f"[host2] cell fit on: a port of {IID} takes a cell that stands still in its seat for {STILL_S:g} s, a hand on it or not; the hand that brought it "
              f"does not take it off, a later grip does", flush=True)
    return new


def seat_now(name, inner=None) -> dict | None:
    """For the step's text: the free port seats as the holder has them now: [{"slot", "point" (the port's point, the executor's frame), "up", "across_m", "down_m", "up_m",
    "tilt_deg"}]; None when neither setting is on or no holder is known (the one the fit has asked, else the executor's own)."""
    if not text_on():
        return None
    f, out = (_SEEN[0] if _SEEN else holder_of(inner)), []
    if f is None:
        return None
    from matterix_tasks.chemlab_embodied import occupant_follow as OF

    for s in f.slots:
        if not is_port(s):
            continue
        pl, Rl = f._link(s)
        point = OF._add(pl, OF._mv(Rl, s["p_link"]))              # the holder's own frame: the executor's (as a target's rest point)
        out.append({"slot": s["slot"]["name"], "point": tuple(float(c) for c in point), "up": tuple(float(c) for c in OF._mv(Rl, s["up_link"])), "occupant": s.get("occupant"),
                    "across_m": OF.HANG_ACROSS_M, "down_m": OF.HANG_ALONG_DOWN_M, "up_m": OF.ALONG_UP_M, "tilt_deg": OF.HANG_TILT_DEG})
    return {"seats": out, "still_s": STILL_S}
