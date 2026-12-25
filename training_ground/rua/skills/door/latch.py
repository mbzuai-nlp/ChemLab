"""A door that a push button opens: its latch and its spring, while a hand works the door.

Some instrument doors have no handle: a button on the instrument releases a latch, the door springs ajar, and the hand swings it on.
In the build's scene the door hangs on a free hinge and the button is a part with its own return spring; what links the two is the
instrument's runtime (button event -> door angle) and the joint mirror that carries that angle to the joint.  A door step takes the
joint out of the mirror so that the hand can move it (EpisodeBase._mirror_release), and with that the button did nothing and the shut
door had nothing to hold it.  Here the two parts are linked in physics for the length of a door step:

  shut (within SHUT_RAD of 0) and not released: the latch holds the door (a stiff joint drive to 0);
  the button goes down (half of its travel, the panel rule's own level: gestures.key_travel_frac): the latch opens and a spring takes
  the door to the ajar angle (a soft joint drive); once there the drive is off and the door hangs free, as before;
  the door is brought back to shut: the latch holds it again.

Nothing here knows a robot: anything that pushes the button or the door does.  Setting HOST2_DOOR_LATCH: "1" on, else the doors as before
(default).  DOORS says which pairs of joints are such a door, with the source of each number."""
from __future__ import annotations

import os

SETTING = "HOST2_DOOR_LATCH"
SHUT_RAD = 0.01                  # ours: the latch takes the door within this of shut
AJAR_SLACK_RAD = 0.01            # ours: the spring has done its work this far before the ajar angle
BUTTON_DOWN = 0.5                # the panel rule's level for a key no other rule watches (Matterix gestures.key_travel_frac)
LATCH_NM_PER_RAD = 2000.0        # ours: a latch does not give (15 N at the free edge of a 0.3 m door: 0.002 rad)

# door joint -> its button joint, the angle it springs to and the spring.  The Agilent 8890 has no door handle: "press the oven door button to
# open the column oven" (Agilent 8890 GC Operation Manual); it springs ajar and is opened on by hand.  0.2 rad = the runtime's own ajar angle
# (asset instrument.agilent_gc8890b, asset.contract.json model_bindings.joint_oven_door_button).  Spring: not published; 4 N m/rad against the
# door's inertia 0.18 kg m2 and hinge damping 0.9 N m s/rad (same asset, fix e2_oven_door_friction) opens it in about half a second.
DOORS = {"oven_door_joint": {"button": "oven_door_button_joint", "ajar_rad": 0.2, "spring_nm_per_rad": 4.0}}


def on() -> bool:
    return os.environ.get(SETTING, "0") == "1"


def _t(x):
    return x.torch if hasattr(x, "torch") else x


class DoorLatch:
    """One door for one step: sample() after every env step, finish() at the end of the step."""

    def __init__(self, art, door, row):
        self.art, self.row = art, row
        names = list(art.joint_names)
        self.i, self.b = names.index(door), names.index(row["button"])
        lim = _t(art.data.joint_pos_limits)[0, self.b]
        self.lo, self.hi = float(lim[0]), float(lim[1])
        self.k0 = float(_t(art.data.joint_stiffness)[0, self.i])
        self.state, self.released = "free", 0
        self.sample()

    def _drive(self, stiffness, target):
        import torch

        a = self.art
        e = torch.arange(1, device=_t(a.data.joint_pos).device)
        with torch.inference_mode():
            a.write_joint_stiffness_to_sim_index(stiffness=torch.full((1, 1), float(stiffness), device=e.device), joint_ids=[self.i], env_ids=e)
            a.set_joint_position_target_index(target=torch.full((1, 1), float(target), device=e.device), joint_ids=[self.i], env_ids=e)
            a.write_data_to_sim()

    def _to(self, state):
        if state == self.state:
            return
        self.state = state
        if state == "latched":
            self._drive(LATCH_NM_PER_RAD, 0.0)
        elif state == "spring":
            self.released += 1
            self._drive(self.row["spring_nm_per_rad"], self.row["ajar_rad"])
        else:
            self._drive(0.0, 0.0)

    def sample(self):
        if self.state == "over":                                     # the step has ended: the door is its instrument's again
            return
        q = _t(self.art.data.joint_pos)[0]
        door, down = float(q[self.i]), (float(q[self.b]) - self.lo) / max(self.hi - self.lo, 1e-9) >= BUTTON_DOWN
        if self.state == "spring":
            if door >= self.row["ajar_rad"] - AJAR_SLACK_RAD:
                self._to("free")
        elif down and door < SHUT_RAD:
            self._to("spring")
        elif self.state == "free" and door < SHUT_RAD:
            self._to("latched")
        elif self.state == "latched" and door >= 5 * SHUT_RAD:       # moved by something else than a hand (a scene write)
            self._to("free")

    def finish(self):
        self.state = "over"
        self._drive(self.k0, 0.0)

    def record(self) -> dict:
        return {"state": self.state, "released": self.released, **{k: v for k, v in self.row.items()}}


def lines(sess, iid, joint) -> list:
    """For the step's facts: the button that opens this door and what holds the door now.  Nothing for any other door, nor without the setting
    (then nothing links the two while a hand works the door)."""
    row = DOORS.get(joint) if on() else None
    if row is None:
        return []
    import math

    from rua.host2.vision import names as N
    from rua.skills import _facts as F

    runner = sess.inner.attach_gestures().runner
    f = N.key_faces(sess, iid)[row["button"][:-6]]
    shut = abs(float(runner.joint_value(iid, joint) or 0.0)) < SHUT_RAD
    ajar = f"a spring turns the door to {math.degrees(row['ajar_rad']):.0f} deg; from there on it hangs free"
    where = (f"its button: centre of the face {F.at(sess, f['c'])}, {2e3 * f['hu']:.0f} mm across, pushed along {F.way(sess, -f['n'])}, {1e3 * f['travel']:.0f} mm of travel "
             f"(half of it is enough)")
    if shut:
        return [f"A latch holds it shut now. What lets it go is {where}: then {ajar}."]
    return ["It hangs free now. Brought back to 0 deg, its latch takes it."]


def install(runner, iid, gesture):
    """The latch of the door this step works, or None (setting off, no such door, no articulation)."""
    row = DOORS.get((gesture or {}).get("joint")) if on() else None
    art = runner._art(iid) if row is not None else None
    if art is None or row["button"] not in list(art.joint_names):
        return None
    return DoorLatch(art, gesture["joint"], row)
