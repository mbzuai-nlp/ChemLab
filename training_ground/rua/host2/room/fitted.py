"""glass fitted on a vessel goes with the vessel.

The Mya 4's reflux tube is screwed onto its flask by the connecting cap of the joint (the flask's thread, manual issue 16 p. 69), a Buchner funnel sits in the
neck of its flask: the scene keeps such a piece in the vessel's own seat (SlotAttach, as one fixed joint or a pose write per step) until a hand takes the piece
itself.  Two readers did not know that:
- the contact rule of a body took the piece for a foreign thing the arm had met: a hand round the neck, one finger on the connecting cap, was stopped, and what
  the two press on each other counted as something else that carries the vessel ('holding' stayed empty);
- where() looked for the piece at the vessel's old place: the vessel in the hand, the tube on it was 'elsewhere', which failed the pick as KNOCKED.
Both now ask the seat: a piece counts as on the vessel while the vessel's seat holds it, and only then.  Nothing is held, moved or released here.
Setting HOST2_HAND_PARTS=2 (labtask/expand.py: the moves of such a vessel are verbs of the hand); 0 / 1: not installed.

12-23 HOST2_GLASS_SCREWED=1 (default 0; alone it installs the module too): the joint is the maker's.  Radleys Mya 4 manual issue 16 p. 60-61: the tube's cone
stands in the flask's Rodaviss joint, the red connecting cap is screwed down on the thread of the flask's neck, "a rigid assembly"; "to remove the reflux tube
from the flask, simply unscrew the red connecting cap".  No joint clip (Keck) belongs on it.  The scene's seat let the tube go as soon as two fingers pressed on
the cap, wherever the flask was: a flask carried by the cap fell off its tube.  Now a hand that carries the flask by the tube carries both, and the tube comes
off a flask that stands (a seat, a support) or that the other hand holds, to a hand that touches the tube alone.  The turning of the cap is not modelled: the
cap is one body with the tube in the asset.
"""
import os


def on(inner) -> bool:
    """install() was made on this executor (HOST2_HAND_PARTS=2)."""
    return bool(getattr(getattr(inner, "where", None), "_fitted", False))


def _slots(inner) -> dict:
    """{vessel's scene name: its SlotAttach} of the task's vessels that something can be fitted on (made once per executor)."""
    d = inner.__dict__.get("_room_fitted")
    if d is None:
        d = {n: inner.P(f"{n}/SlotAttach") for n in dict.fromkeys((getattr(inner.scene, "containers", None) or {}).values())}
        d = inner.__dict__["_room_fitted"] = {n: p for n, p in d.items() if p is not None}
    return d


def riders(inner, name) -> tuple:
    """Scene names of what the vessel's own seat holds now."""
    p, e = _slots(inner).get(name), int(getattr(inner, "env_index", 0))
    return () if p is None else tuple(o for i, o in enumerate(p.object_names) if int(p.attached[e, i]) >= 0)


SCREWED = ("labware.radleys_rr99918_1_reflux_tube",)     # catalogue types with a connecting cap for the thread of a flask's neck (a funnel in a filter flask only sits there)


def screws() -> bool:
    return os.environ.get("HOST2_GLASS_SCREWED", "0") == "1"


def screwed(inner, name) -> tuple:
    """Those riders of a vessel that are screwed on it."""
    if not screws():
        return ()
    ids = {n: c for c, n in (getattr(inner.scene, "containers", None) or {}).items()}
    world = getattr(getattr(inner, "world", None), "containers", None) or {}
    return tuple(t for t in riders(inner, name) if getattr(world.get(ids.get(t)), "type_id", None) in SCREWED)


def seated(inner, name) -> bool:
    """A seat of the scene (a ring, a block, a surface place) has the named thing now."""
    d, e = inner.__dict__.setdefault("_room_seats", {}), int(getattr(inner, "env_index", 0))
    if name not in d:
        sem = getattr(inner.env.semantic_manager, "full_semantic_predicates", {}) or {}
        d[name] = [(p, list(p.object_names).index(name)) for k, p in sem.items() if k.endswith("/SlotAttach") and name in (getattr(p, "object_names", None) or ())]
    return any(int(p.attached[e, i]) >= 0 for p, i in d[name])


def said(inner, name) -> list:
    """The fact lines of a vessel with a piece screwed on it, or of such a piece."""
    if not (screws() and on(inner)):
        return []
    ids = {n: c for c, n in (getattr(inner.scene, "containers", None) or {}).items()}
    out = [f"{ids.get(t, t)} is screwed on {ids.get(name, name)} by its red connecting cap (on the thread of the neck): the two move as one piece." for t in screwed(inner, name)]
    t = seat_of(inner, name)
    if t is not None and name in screwed(inner, t.scene_obj):
        v = ids.get(t.scene_obj, t.scene_obj)
        out.append(f"{ids.get(name, name)} is screwed on {v} by its red connecting cap: it comes off while {v} stands somewhere or the other hand holds it, to a hand that "
                   f"touches {ids.get(name, name)} and not {v}; lifted in the air by it, {v} comes along.")
    return out


def seat_of(inner, name):
    """The place 'vessel:seat' of a piece that a vessel's seat holds now, else None."""
    e = int(getattr(inner, "env_index", 0))
    for h, p in _slots(inner).items():
        k = int(p.attached[e, list(p.object_names).index(name)]) if name in p.object_names else -1
        if k >= 0:
            return next((t for t in inner._candidate_targets(name) if t.kind == "seat" and t.scene_obj == h and t.holder_seat == p.slot_names[k]), None)
    return None


def install(inner, bs) -> dict:
    """On the build's executor (its where() is an attribute of the object: hang_judge) and on the body's session class (a new session of the same body has it
    too); a second open: nothing is wrapped twice."""
    out = {}
    if not on(inner):
        where0 = inner.where

        def where(obj):
            t = seat_of(inner, obj)
            loc, text, nums = where0(obj)
            return (loc, text, nums) if t is None else (dict(t.world_loc), t.key, nums)

        where._fitted = True
        inner.where = where
    out["where"] = True
    cls = next((c for c in type(bs).__mro__ if "fitted" in c.__dict__), None)
    if cls is not None:                                  # a body whose contact rule asks for it
        cls.fitted = staticmethod(lambda name: riders(inner, name))
        if "screwed" in cls.__dict__:
            cls.screwed, cls.seated = staticmethod(lambda name: screwed(inner, name)), staticmethod(lambda name: seated(inner, name))
            out["screwed"] = screws()
        out["body"] = cls.__name__
    return out
