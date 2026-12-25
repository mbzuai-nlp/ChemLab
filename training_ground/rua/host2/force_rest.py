"""a bottle whose cap a hand has turned stays awake for the rest of the episode.  HOST2_FORCE_REST: 0 = as before (default), 1 = mended.

The lab's cap rule (caps.py ScrewCap._thread_reaction) lets the turned cap drag its bottle: a torque on the bottle while the cap is turned, taken away when the
turn ends (composer.reset(env_ids=...)).  Isaac Lab's composer empties its buffers for the rooms named, but takes back its mark 'a force is set' only when it is
reset without a name.  So a force of exactly zero is worked out and handed to PhysX before every physics step from then on, and PhysX keeps a body awake that is
handed a force, zero or not: the bottle, its cap and what they touch are never at rest again.  One such bottle cost 0.5 to 0.7 ms a physics step (measured, lab 1), until
the next episode.

With 1: 1200 physics steps (10 s) after such a reset by name of the only room, if nobody has set a force meanwhile, the composer is reset without a name.  Same
buffers, all zero, and the mark is gone.  Until then nothing at all is different: a hand that turns, lets go and takes hold again turns the same bottle by the same numbers
(15:14: made at once, one of 25 motions of lab 2, a cap turned in many holds, went another way).  No force, torque, contact, rate, threshold or judge is changed; a
bottle that lies still may fall asleep again, as every bottle nobody has opened does, and PhysX wakes it when it is touched or what it stands on moves.
"""
from __future__ import annotations

WAIT = 1200                                                # physics steps without a force before the mark goes
SETTERS = ("add_forces_and_torques_index", "set_forces_and_torques_index", "add_forces_and_torques_mask", "set_forces_and_torques_mask", "add_raw_buffers_from")
STATS = dict(ended=0, partial=0)


def on() -> bool:
    from .fastpaths import setting

    return setting("force_rest").strip() == "1"             # (HOST2_FAST=0 switches this off with the rest)


def names_all(ids, n) -> bool:
    """Do these room numbers name every one of the n rooms?  (one room only: with more, the reset stays as it is)"""
    if n != 1 or ids is None:
        return False
    if isinstance(ids, slice):
        return ids == slice(None)
    v = ids.numpy() if hasattr(ids, "numpy") and not hasattr(ids, "detach") else ids
    v = v.tolist() if hasattr(v, "tolist") else list(v)
    return len(v) > 0 and all(type(x) is int and x == 0 for x in v)


def _waiting(cls, r0):
    """The composer's class while it waits: only this one body is asked to count, all others stay as fast as they are."""

    class Waiting(cls):
        @property
        def active(self):                                   # asked once before every physics step (RigidObject.write_data_to_sim)
            self._fr_left -= 1
            if self._fr_left < 0:
                self.__class__ = cls
                r0(self)
                STATS["ended"] += 1
            return self._active

        def reset(self, env_ids=None, env_mask=None):
            self.__class__ = cls
            return self.reset(env_ids, env_mask)

    def forced(k):
        def g(self, *a, **kw):
            self.__class__ = cls                            # a force again: the wait starts anew at its end
            return getattr(self, k)(*a, **kw)
        return g

    for k in SETTERS:
        setattr(Waiting, k, forced(k))
    return Waiting


def install(cls=None) -> dict:
    if cls is None:
        from isaaclab.utils.wrench_composer import WrenchComposer as cls
    r0 = getattr(cls.reset, "_fr_orig", None)
    if not on():
        if r0 is not None:
            cls.reset = r0
        return {"force_rest": "0"}
    if r0 is not None:
        return {"force_rest": "1"}
    r0 = cls.reset
    W = _waiting(cls, r0)

    def reset(self, env_ids=None, env_mask=None):
        r = r0(self, env_ids, env_mask)
        if env_ids is not None and env_mask is None:
            if self._active and names_all(env_ids, self.num_envs):
                self._fr_left = WAIT
                self.__class__ = W
            else:
                STATS["partial"] += 1
        return r

    reset._fr_orig = r0
    cls.reset = reset
    return {"force_rest": "1"}


def report() -> dict:
    return {"mode": "1" if on() else "0", **STATS}
