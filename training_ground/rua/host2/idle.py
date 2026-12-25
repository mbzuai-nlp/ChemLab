"""CPU scene optimizations. Never force a body to sleep or change collision filters."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from . import steplight as _SL

STATS = dict(drive_checks=0, drive_skips=0, drive_fallbacks=0,
             follow_checks=0, follow_skips=0, follow_compared=0, follow_mismatches=0)


def report():
    return dict(STATS)


class DriveSleep:
    """Let PhysX decide when an unchanged fixed-base drive can sleep.

    Re-sending even a stationary command wakes an articulation. Keep computing
    actuator telemetry on every normal write. Require zero velocity command
    and zero applied effort, and check actual PhysX targets as other writers
    can change them. The first command after a change always goes through.
    """

    def __init__(self, art, strict):
        self.art = art
        self.strict = strict
        self.previous = None
        self.disabled = False
        self.groups = tuple(art.actuators.values())
        self.light, self.light_no = None, 0                  # HOST2_STEP_LIGHT: steplight.Still, and how often none could be made

    def ready(self):
        a = self.art
        return (not self.disabled and len(a.actuators) == len(self.groups)
                and all(g is old and g.is_implicit_model for g, old in zip(a.actuators.values(), self.groups)))

    def _unchanged(self, view, p, v, f):
        from .fastpaths_rest import _np

        # Staging buffers are CPU float32, just like the PhysX views.
        pos, vel, effort = _np(p), _np(v), _np(f)
        if (vel.any() or effort.any() or not np.isfinite(pos).all()):
            self.previous = None
            return False
        key = (pos.shape, pos.tobytes(), vel.tobytes())
        old, self.previous = self.previous, key
        if old != key:
            return False
        if self.strict:
            data = self.art.data
            if _np(data.joint_vel).any() or _np(data.joint_pos).tobytes() != key[1]:
                return False
        return (_np(view.get_dof_position_targets()).tobytes() == key[1]
                and _np(view.get_dof_velocity_targets()).tobytes() == key[2])

    def write(self):
        # Isaac Lab's implicit CPU path, with no active wrench. Do this exactly
        # once, even if the target read fails and the setters must all run.
        a = self.art
        a._instantaneous_wrench_composer.reset()
        how, held = _SL.MODE["drives"], False
        if how != "0" and self.light is not None and not self.strict and self.light.holds(self, a):
            if how != "shadow":
                STATS["drive_checks"] += 1
                STATS["drive_skips"] += 1
                _SL.STATS["drives"]["done"] += 1
                return
            held = True
            _SL.STATS["drives"]["compared"] += 1
        a._apply_actuator_model()
        view = a.root_view
        p, v, f = a._joint_pos_target_sim, a._joint_vel_target_sim, a._joint_effort_target_sim
        STATS["drive_checks"] += 1
        try:
            if self._unchanged(view, p, v, f):
                STATS["drive_skips"] += 1
                if how != "0" and self.light_no < 20:
                    self.light = _SL.Still(self, a, self.previous)
                    self.light_no += self.light.key is None
                return
        except (AttributeError, TypeError, ValueError, RuntimeError):
            self.disabled = True
            STATS["drive_fallbacks"] += 1
        self.light = None
        if held:
            _SL.STATS["drives"]["mismatches"] += 1           # proof mode: the short way would have left this command out
        view.set_dof_actuation_forces(f, a._ALL_INDICES)
        view.set_dof_position_targets(p, a._ALL_INDICES)
        view.set_dof_velocity_targets(v, a._ALL_INDICES)


_RUNTIME = "81efe175596c242f6e7078faa95b053ff21e1609b1701fe95a9fdb03db3ff1dc"
_FOLLOW = "b577c8daf528192100791e74b8c21525d888e20c89b886da409faa26967bfd37"


def install_follow(module, hook, mode):
    """Use the previous fixed point only for the audited room rule."""
    if mode == "0" or getattr(hook, "follow", None) is None:
        return False
    try:
        for m, expected in ((module, _RUNTIME), (module.CF, _FOLLOW)):
            if hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() != expected:
                return False
    except (OSError, AttributeError, TypeError):
        return False
    follow = hook.follow
    follow.after_step = RestingRoom(follow, mode == "shadow")
    return True


class RestingRoom:
    """The room's contact-follow rule at rest. Check ALL poses every step.

    A full pass that changes only still by +1 establishes a fixed point
    for the next step with identical inputs. A flag, carrier, seat or
    transform change always re-enters the original rule immediately.
    """

    def __init__(self, follow, shadow):
        self.f, self.original, self.shadow = follow, follow.after_step, shadow
        self.previous = None

    def _key(self):
        f = self.f
        st = f.st
        if st["flag"].any():
            return None
        return (f.view.get_transforms().tobytes(), f.carrier.tobytes(), f.seat.tobytes(),
                st["p"].tobytes(), st["u"].tobytes(), st["eps"].tobytes(), st["r"].tobytes())

    def __call__(self):
        STATS["follow_checks"] += 1
        key = self._key()
        st = self.f.st
        if key is not None and key == self.previous:
            expected = st["still"] + 1
            STATS["follow_skips"] += 1
            if not self.shadow:
                st["still"] = expected
                return
            self.original()
            STATS["follow_compared"] += 1
            if self._key() != key or not np.array_equal(st["still"], expected):
                self.previous = None
                STATS["follow_mismatches"] += 1
            return
        self.previous = None
        before = st["still"]
        self.original()
        if key is not None and np.array_equal(st["still"], before + 1) and self._key() == key:
            self.previous = key
