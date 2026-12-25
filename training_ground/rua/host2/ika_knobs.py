"""(found by an earlier check): the hot plate's stirring and heating are started and stopped at its two knobs, not at the Menu key.
HOST2_IKA_KNOBS (default 0 = nothing, every verb, text and scene exactly as before; 1 = on).

IKA RCT digital (ika_plate_rctdigital), the acetanilide task's four steps "stir at 300 rpm", "heat on", "heat off", "stir off": each was asked as
"Press the menu_key key of ika_plate_rctdigital."

What the maker says (operating instructions 20014388a of 2018, saved under Chemistry-Sim/references/manuals/ika_plate_rctdigital; page numbers only):
p. 12, Stirring: the speed is set with the rotating knob (D), and pressing that knob starts the stirring function; Heating: the target temperature
is set with the rotating knob (C), and pressing that knob starts the heating function.  The "Menu" key (E) enters and leaves the menu and
nothing else (p. 12, Menu), and enters it only if stirring and heating are switched off.  Our own twin of the panel says the same, and that the
same press ends the function again: a press of speed_push_key toggles stirring, of temp_push_key heating, the Menu key is refused while one runs
(Chemistry-Sim tests/test_panel_ui_ika_plate_rctdigital.py, test_intermittent_1_min_on_10_s_pause).

Why the lab asked for the Menu key: for a command of this kind the build's planner takes the first panel input of the class table's evidence that
is a key of the 3D model (instrument_ops._power_switch).  The table's line for stirring.set AND for heating.set reads
"panel_ui: input:menu_key,input:speed_push_key,menu": menu_key stands first, and heating.set's line does not name temp_push_key at all.  The same
table names the right part beside it (comps: speed_push_key, temp_push_key), and so does the asset's contract.  Of every command of the 33
instruments and storage units of the ten whole-lab tasks these two are the only ones with more than one input that is a key.

What the build's model has (asset expansion_batch05/t4_measure/ika_plate_rctdigital, model_2): under each knob a spring key on a slide of 1.5 mm
(speed_push_key_joint, temp_push_key_joint; own collision: a stem of 8 mm x 3 mm), and the knob (collision: a cylinder of 31 mm x 17 mm) turns on
that key and rides on it.  A finger that pushes the top of the knob down pushes the key: both ARE press targets of the build already.  But the
build takes a key's face from the key's own collision, so the face of these two is told at the top of the 3 mm stem: 15.3 mm inside the knob.

Three things, all in the process that needs them, nothing on disk, no file of rua/isaac, nothing of the frozen lab:
  * gestures()  (the driver, rua/host2/labtask/expand.py): the press the planner made for stirring.set / heating.set of the plate names the key
                under the command's own knob instead of menu_key.  Same number of verbs, same places in the list.
  * words()     (rua/skills/press/instruction.py): "Press the speed knob (key speed_push_key) of ika_plate_rctdigital."  It goes by the verb
                itself (the key under the knob of the verb's own command), not by a setting, so the driver and a compiled list say the same.
                The driver takes the SIMULATOR's word for the switch (/rua/health "ika_knobs" -> HostRunner -> Expander), as for the hand parts.
  * index()     (the simulator, rua/host2/scene.py, before a scene is planned): the face of the two keys in the build's press targets is the
                top of the knob that rides on them (the knob link's own collision, read by the build's own function).  Every reader of the
                targets then sees it: the step's facts, the keys painted into the pictures, the judge's distance read-out, the build's own
                press gesture.  The judge's rule is not touched: the key's own travel, half of it, and the fingertip within 4 mm of the key's
                axis, as for every key on a slide.

ESTIMATES, not the maker's numbers (IKA publishes neither; the manual gives the case only, 160 x 85 x 270 mm, p. 29): the knob's size (31 mm
across, 17 mm high: the asset's estimate from the product photograph), the key's travel (1.5 mm: the asset's engineering estimate; the push
switches of common rotary encoders have 0.5 or 1.5 mm, said from memory, no data sheet saved) and its spring (the build's general key spring).
None of them is changed here.

The verb lists of the task with the switch on: rua/host2/checks/room/lab1_acetanilide*_knobs_verbs.json (in_list(); rua/rl_lab/fleet.py verbs_file).
"""
from __future__ import annotations

import copy
import os

ENV = "HOST2_IKA_KNOBS"
IID = "ika_plate_rctdigital"
# (instrument, command) -> the key under the command's knob, the knob link that rides on it, what the sentence calls it, the key asked until now
KNOBS = {
    (IID, "stirring.set"): {"key": "speed_push_key", "knob": "knob_speed", "words": "speed knob", "was": "menu_key"},
    (IID, "heating.set"): {"key": "temp_push_key", "knob": "knob_temperature", "words": "temperature knob", "was": "menu_key"},
}
BY_KEY = {(i, r["key"]): r for (i, _c), r in KNOBS.items()}
LIST_TAG = "knobs"                                  # <list>_knobs_verbs.json
DONE = {}


def on(word=None) -> bool:
    """word: another process's setting (None = this process's own)."""
    return str(os.environ.get(ENV, "0") if word is None else word).strip() not in ("", "0")


# ---------------------------------------------------------------------------------------------------------------- the driver: which key
def _is_key(iid, key) -> bool:
    """Is that input a key of the lab this process plans with?  (Another lab, another model of the plate: then nothing is changed.)"""
    try:
        from matterix_tasks.chemlab_embodied import gestures as G

        T = G._press_targets(iid)
        return isinstance(T, dict) and key in T
    except Exception:  # noqa: BLE001
        return False


def gestures(iid, call, specs, word=None, is_key=_is_key) -> list:
    """The planner's gesture specs of one call: the plate's press for stirring.set / heating.set on the key under that command's knob.  Everything
    else, and everything while the switch is off, is given back as it came (the same list object)."""
    row = KNOBS.get((iid, (call or {}).get("capability")))
    if row is None or not specs or not on(word):
        return specs
    hit = [g for g in specs if g.get("kind") == "press" and str(g.get("target")).split("@")[0] == row["was"]]
    if not hit or not is_key(iid, row["key"]):
        return specs
    return [dict(g, target=row["key"], label=f"{call['capability']} {row['key']}", asked_before=g.get("target")) if g in hit else g for g in specs]


def words(iid, key, capability):
    """What the sentence calls the key of a press verb: "speed knob" when the verb presses the key under the knob of its own command (such a verb
    exists only where gestures() made it: with the switch off the planner asks the Menu key for these commands) | None: the sentence as before."""
    row = BY_KEY.get((iid, key))
    return row["words"] if row is not None and KNOBS.get((iid, capability)) is row else None


def sentence(iid, key) -> str:
    """The one sentence of such a step (the press pack's instruction() gives this very text with the switch on)."""
    return f"Press the {BY_KEY[(iid, key)]['words']} (key {key}) of {iid}."


def in_list(doc: dict) -> tuple:
    """A compiled verb list (rua/host2/checks/room/<name>_verbs.json) as it is with the switch on -> (the new document, the changed verb numbers).
    Only the plate's presses for the two commands change: key, item, target, sentence.  The document given is not touched."""
    out, ks = copy.deepcopy(doc), []
    for c in out.get("commands") or []:
        for v in c.get("verbs") or []:
            row = KNOBS.get((v.get("instrument"), v.get("capability")))
            g = v.get("gesture") or {}
            if row is None or v.get("verb_class") != "press" or g.get("key") != row["was"]:
                continue
            g["key"] = g["target"] = v["item"] = v["target"] = row["key"]
            if "label" in g:
                g["label"] = f"{v['capability']} {row['key']}"
            v["instruction"] = sentence(v["instrument"], row["key"])
            ks.append(v.get("k"))
    return out, ks


# ---------------------------------------------------------------------------------------------------------------- the simulator: the face
def face_rows(iid, T, support) -> dict:
    """The press targets T of an instrument with the two keys' face on the top of their knob.  support(iid, link, point, axis) -> how far that
    link's own collision reaches outward from the point against the press axis (the build's gestures._own_collider_support) | None.
    T itself is not touched; another instrument's T is given back as it came."""
    if iid != IID or not isinstance(T, dict):
        return T
    out = None
    for (_i, key), row in BY_KEY.items():
        t = T.get(key)
        if not isinstance(t, dict) or t.get("kind") != "joint" or t.get("point") is None or t.get("axis") is None or t.get("face_from_knob"):
            continue
        p, a = [float(x) for x in t["point"]], [float(x) for x in t["axis"]]
        try:
            up = support(iid, row["knob"], tuple(p), tuple(a))
        except Exception:  # noqa: BLE001
            up = None
        if up is None or not 0.0 < float(up) < 0.05:              # no knob over the key in this model: the key's own face stays
            continue
        out = dict(T) if out is None else out
        out[key] = dict(t, point=tuple(p[q] - a[q] * float(up) for q in range(3)), face_from_knob=row["knob"], point_of_key=tuple(p))
    return T if out is None else out


def index() -> dict:
    """The build's press targets as this process reads them from now on (gestures._press_targets, wrapped once): the two keys' face on their knob.
    -> what was set, for the log.  Called before a scene is planned; off = never called."""
    from matterix_tasks.chemlab_embodied import gestures as G

    inner = G._press_targets
    if not getattr(inner, "_ika_knobs", False):
        def _press_targets(iid, _inner=inner):
            return face_rows(iid, _inner(iid), G._own_collider_support)

        _press_targets._ika_knobs = True
        _press_targets._inner = inner
        _press_targets.__doc__ = inner.__doc__
        G._press_targets = _press_targets
    try:                                                          # the pictures' copy of the panel (rua/host2/vision/names.py keeps one a process)
        from rua.host2.vision import names as _N

        _N._KEYS.pop(IID, None)
    except Exception:  # noqa: BLE001
        pass
    out = {}
    try:
        T = G._press_targets(IID) or {}
        for (_i, key), row in BY_KEY.items():
            t = T.get(key) or {}
            out[key] = {"face": None if t.get("point") is None else [round(float(x), 4) for x in t["point"]], "on": t.get("face_from_knob"),
                        "key's own": None if t.get("point_of_key") is None else [round(float(x), 4) for x in t["point_of_key"]],
                        "travel_mm": None if t.get("travel") is None else round(1e3 * float(t["travel"]), 2)}
    except Exception as exc:  # noqa: BLE001
        out["not read"] = repr(exc)[:160]
    DONE.update(out)
    return out


def restore() -> None:
    """The build's own function back (tests)."""
    from matterix_tasks.chemlab_embodied import gestures as G

    if getattr(G._press_targets, "_ika_knobs", False):
        G._press_targets = G._press_targets._inner
