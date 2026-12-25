"""How hard a held base may push (setting HOST2_BASE_REAL_PUSH=1, off = as before).

A carried base (the body's session writes the root's velocity in every physics step: the wanted speed plus a pull back onto the held place)
had no limit: with something in its way it pushed with whatever the solver gave, 18 to 56 kN on the floor under a robot of 72 kg.  Writing a
root velocity changes the speed of the whole robot (its joint rates stay), so it is an impulse of mass x change on it: the change per
physics step is what is limited here, to what the real robot can do: along the floor the thrust of its two wheel motors, up and down its
weight, tipping its weight about the edge of its feet, turning the wheels' thrust at half the track.  Under the limit the written velocity is
the asked one, number for number.  Past it the base gives way like a real one, and comes back with a speed it can still brake from.

Used while the base drives, for the thrust and the turning (the session leaves the other two out): a standing robot is carried by the floor, which this one hovers over.  With all four
limits on all the time (tried 12-22 in lab 4) the arms' own swing tilted the body until a caster met the floor, 85 N, and the arm's move stopped."""
import os

import numpy as np

GROUPS = (("push_n", slice(0, 2)), ("weight_n", slice(2, 3)), ("tip_nm", slice(3, 5)), ("turn_nm", slice(5, 6)))
BRAKE = 0.7                                   # of the speed from which the limit still stops it at its place


def on() -> bool:
    return os.environ.get("HOST2_BASE_REAL_PUSH", "0") == "1"


class BaseHold:
    """limits: {push_n, weight_n, tip_nm, turn_nm}; mass kg; inertia (tipping, turning) kg m2 about the root's origin."""

    def __init__(self, mass, inertia, limits, dt):
        m = {"push_n": mass, "weight_n": mass, "tip_nm": inertia[0], "turn_nm": inertia[1]}
        self.dv = {k: float(limits[k]) * dt / float(m[k]) for k, _s in GROUPS if k in limits}      # largest change of speed in one physics step; a limit not given: none
        self.dt, self.back = float(dt), set()                                           # back: what is on its way back after a limit was met
        self.steps, self.worst = 0, {}                                                   # physics steps in which a limit was met; asked change / limit, the largest

    def write(self, now, want, feed, gain):
        """The velocity to write (world, 3 linear + 3 angular).  now: the root's; want: asked for (feed + gain x how far it is off its place);
        feed: the commanded part; gain: 1/s."""
        now, want, feed = (np.asarray(x, float) for x in (now, want, feed))
        out, met = want.copy(), False
        for k, s in GROUPS:
            if k not in self.dv:
                continue
            w, a = want[s], self.dv[k]
            if k in self.back:                            # it was pushed off its place: back no faster than the limit can brake
                e = w - feed[s]
                n = float(np.linalg.norm(e))
                cap = BRAKE * float(np.sqrt(2.0 * a / self.dt * n / gain[k]))
                if n > cap:
                    w = feed[s] + e * cap / n
                else:
                    self.back.discard(k)
            d = w - now[s]
            n = float(np.linalg.norm(d))
            if n > a:
                self.back.add(k)
                self.worst[k] = max(self.worst.get(k, 0.0), n / a)
                w, met = now[s] + d * a / n, True
            out[s] = w
        self.steps += met
        return out
