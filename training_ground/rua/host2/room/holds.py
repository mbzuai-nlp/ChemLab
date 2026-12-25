"""a decapping clamp's hold ends with its record, and when its item is taken away by a write.

The clamp pins its item with a fixed joint (executor._dclamp_joint_sync, 'eb_pin_joint').  Two gaps of the build, measured on lab 4 (an NMR tube still pinned to the
hood clamp while the record said it held nothing; written at the spectrometer 13 m away it left with 1900 m/s):
- executor._dclamp_open drops the record when the hold has not let go within its wait, and nothing switches the joint off after that: the item stays welded to the
  clamp, also for a hand that picks it;
- mya4_setup._detach, 'release obj from every slot hold' (what every write of an item elsewhere calls first), does not know the clamp.
- executor._dclamp_open on a clamp that holds clears 'hold_set', and the clamp's next step then sends the jaws back to where they held: they never open (measured: jaws at
  67 mm for the rest of the run after the first tube had left), and the next tube, written between closed jaws, is pushed out and falls.
And two rules the build has for its own arm only (executor._dclamp_arm: the clamp closes on what a hand brings to its seat; open_on_grip: it opens for the hand that
picks what it holds), here for any body's hand, during the lab task's own place / pick verb (port.session says which: inner._room_verb).
Nothing is clamped when a room opens, so no start pose depends on this."""
import os


def takes_back() -> bool:
    """HOST2_SEAT_TAKES_BACK (found by an earlier check; default 0 = as it was): see mark_off"""
    return os.environ.get("HOST2_SEAT_TAKES_BACK", "0") == "1"


def mark_off(ex, obj, key):
    """A seat that lets go of a thing by a write (_detach) marks it 'must leave this seat first' (SlotAttach._blocked), so that it does not take it again at once; the mark goes when the
    thing is seen loose away from the seat.  A thing set again into the seat where it stands is given to the seat by _seat with the mark still on: a hand that then lifts it out and
    puts it straight back never lets go of it elsewhere, and the seat does not take it (the reflux tube stood loose in the flask's joint, 3 of the loops).  Given to the seat
    = the mark has done its work: it goes."""
    pr = (ex.env.semantic_manager.full_semantic_predicates or {}).get(key)
    names = list(getattr(pr, "object_names", None) or [])
    if obj not in names or getattr(pr, "_blocked", None) is None:
        return False
    e, i = int(getattr(ex, "env_index", 0)), names.index(obj)
    if int(pr._blocked[e, i]) < 0 or int(pr.attached[e, i]) != int(pr._blocked[e, i]):
        return False
    import torch

    with torch.inference_mode(False):            # an ordinary tensor: the rule writes into it (self._blocked[e, i] = ...) in and out of inference mode; one made
        b = pr._blocked.clone()                  # inside that mode (this call comes from there) may not be written outside it: every later step failed
        b[e, i] = -1
    pr._blocked = b
    return True


def install(inner) -> dict:
    from matterix_tasks.chemlab_embodied import mya4_setup as M4

    out = {}
    if hasattr(inner, "_dclamp_step") and not inner.__dict__.get("_room_pins"):
        step0, open0 = inner._dclamp_step, inner._dclamp_open

        def step():
            v = inner.__dict__.get("_room_verb")                      # (verb class, body name, session) of the open pick / place at a clamp, else None
            for key, c in inner.dclamps.items():
                if v and v[0] == "pick" and c.get("hold") is not None and c.get("closing") and c.get("obj") == v[1] and v[1] in v[2]._body_grips():
                    c["closing"] = False
                    inner._dclamp_jaws(c.get("name", key), (0.0, 0.0), int(c.get("env", 0)))
            step0()
            for key, c in inner.dclamps.items():
                h = c.get("hold")
                if h is not None and not c.get("closing") and getattr(h, "state", None) == "free":
                    h = None
                    c.update(hold=None, obj=None, hold_set=False)
                if h is None and c.get("joint_on"):
                    inner._dclamp_joint_sync(c.get("name", key), c)

        def opened(name, env_i=0):
            c = inner._dclamp_state(name, env_i)
            h = c["hold"]
            if h is not None and h.held:                              # 'hold_set' stays on until the jaws have let go
                c["closing"] = False
                inner._dclamp_jaws(name, (0.0, 0.0), env_i)
                inner._dclamp_wait(name, lambda: h.state == "free", inner.CLAMP_OPEN_S)
            return open0(name, env_i)

        inner._dclamp_step, inner._dclamp_open, inner.__dict__["_room_pins"] = step, opened, True
        out["pin_joint"] = "off with its record"
    if not getattr(M4._detach, "_rooms", False):
        det0 = M4._detach

        def detach(ex, obj, keep=""):
            out_ = det0(ex, obj, keep)
            for key, c in list((ex.__dict__.get("dclamps") or {}).items()):
                if c.get("obj") == obj and c.get("hold") is not None:
                    ex._dclamp_open(c.get("name", key), int(c.get("env", 0)))
                    out_.append(f"{c.get('name', key)}/clamp")
            mj = ex.__dict__.get("_mount_joints")                     # an axis mount's joint (bores.py): the same gap
            if mj is not None and obj in mj.on:
                iid = mj.on[obj].get("iid")
                mj.joint_off(obj)
                out_.append(f"{iid}/mount")
            return out_

        detach._rooms, M4._detach = True, detach
        out["detach"] = "a clamp too"
    if not getattr(M4._seat, "_rooms", False):
        seat0 = M4._seat

        def seat(ex, obj, p):                                        # held in its port by the port's joint: the instrument's slot must not take it too (it would turn it round)
            mj = ex.__dict__.get("_mount_joints")
            j = mj.on.get(obj) if mj is not None else None
            if j is not None:
                return {"mount": f"{j.get('iid')}:{j.get('slot')}"}
            r = seat0(ex, obj, p)
            if takes_back() and isinstance(r, dict) and r.get("slot_hold"):
                mark_off(ex, obj, r["slot_hold"])
            return r

        seat._rooms, M4._seat = True, seat
        out["seat"] = "not what a port's joint holds"
    return out


def verb(inner, cls, item, target, sess):
    """The open verb's hand and a clamp: a place whose target is a clamp arms it (the build's order: it closes on arrival, while the hand still holds the item), a
    pick is remembered for step().  -> the call that ends it, or None when the verb has nothing to do with a clamp."""
    n = (getattr(inner.scene, "containers", None) or {}).get(item)
    if n is None or cls not in ("pick", "place"):
        return None
    if cls == "place":
        t = inner.scene.target(target, item) if isinstance(target, dict) else None
        if getattr(t, "kind", None) != "clamp" or t.scene_obj not in inner.env.scene.keys():
            return None
        c = inner._dclamp_state(t.scene_obj)
        c["arm"] = n

        def end():
            c["arm"] = None
        return end
    if not any(c.get("obj") == n for c in (inner.__dict__.get("dclamps") or {}).values()):
        return None
    inner.__dict__["_room_verb"] = (cls, n, sess)
    return lambda: inner.__dict__.pop("_room_verb", None)
