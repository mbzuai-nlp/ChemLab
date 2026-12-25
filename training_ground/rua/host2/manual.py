"""What the model is told on a host2 episode: the selected body's own manual (rua.bodies.<body>.manual.parts) + the step's success rule
in that body's words and the collateral rule as rua/xh/facts.py words it (read, not changed).  Served at POST /rua/x/manual {verb_class?}.

rua/xh/facts.describe() takes the body from info['body'] (rua.bodies.current) and, since 12-19, passes `carry` to a body manual's
parts() only when it accepts it, so an info naming unitree_g1d_dex3 / unitree_h2plus gets that body's text through describe() too.

12-19 (body terms): the skill packs' success rules and step facts name the body's parts through body terms (rua/skills/_terms.py;
the words are in rua/bodies/<body>/terms.py): success_rule() gives a class's rule in the words of the body that is judged, and the
packs' facts.py take the words from the session's body.  A sentence whose term has no wording true of the body (None) is withheld.

12-22: serve() is what /rua/x/manual answers: the SHORT form by default (the body's short(), a short success rule per class,
the meanings of the controls for the function list), the full text above with form 'full' (the driver asks for the form RUA_MANUAL
names; a body without short() gets the full text).  agent_facts() is the last step of a step's facts: one frame (the action frame), no
reference to a function the session does not have.

body_neutral() stays as the last safety net: a step-fact line or success-rule sentence that still uses a word of the Franka's hand
(FRANKA_WORDS) is withheld whole - the text is not reworded here - and returned, which TwoHandSession.facts() writes to the
episode folder (facts_withheld.json) and text() leaves out.  Words that come from the body's own terms are not counted as Franka
words (a two-handed body has fingers and fingertips too); since 12-19 the step facts written by rua/isaac (the hand / wrist
lines, the tool episodes) use body terms too (w_tcp, w_fingers, ...: rua/skills/_terms.worded).  withheld() reports, per body and class, what the success
rule still leaves out."""
from __future__ import annotations

import importlib
import math
import os
import re

from rua.host2 import room_loose as _RL
from rua.skills import _terms as TM

# words that only describe the Franka's hand and arm (the parked body); a step fact / success-rule sentence that uses one is withheld.
# 12-19: 'pad' only as the Franka's finger pads - a lab place called a pad (a cap pad, its pad, on a pad) is not the hand
FRANKA_WORDS = re.compile(r"(?i)\b(?:tcp|gripper|grippers|fingers?|fingertips?|finger pads?|(?<!cap )(?<!its )(?<!\ba )(?<!reachable )pads?|"
                          r"panda\w*|franka|two-finger|wrist|graspattach|ee frame|ik point)\b|obs\['(?:tcp|joints)'\]")
# 12-22: the short facts (rua/skills/_facts.py) are written for a two-handed body: its fingers, pads and wrists are meant.  In them only words that can be no
# hand's of such a body are caught (the wide filter above had dropped the reach line of every verb without a word: lead).
OTHER_BODY_WORDS = re.compile(r"(?i)\b(?:tcp|grippers?|panda\w*|franka|two-finger|graspattach|ee frame|ik point)\b|obs\['(?:tcp|joints)'\]")
_SENTENCE_END = TM.SENTENCE_END
TWO_HANDED = ("unitree_g1d_dex3", "unitree_h2plus")      # = rua.host2.bodies.NAMES (rua/tests/test_body_terms_1219.py keeps them equal)
_PH = re.compile(r"(\{cid\}|\{agent\}|%\.\d+f)")
_PH_RX = {"{cid}": r"[^\s]+?", "{agent}": r"[^\s']+", }


def _term_patterns(body=None) -> list:
    """Regexes of the body's own term wordings (a two-handed body's; None = every two-handed body's): text they match is the body's
    word, true of how it is judged, and is not taken for a Franka word."""
    out = []
    for b in ([body] if body else TWO_HANDED):
        if b == TM.FRANKA:
            continue
        for v in TM.terms(b).values():
            if isinstance(v, str) and len(v) > 12:
                out.append(re.compile("".join(_PH_RX.get(p, r"[-0-9.]+") if _PH.fullmatch(p) else re.escape(p) for p in _PH.split(v) if p)))
    return out


def franka_word(piece, body=None, pats=None):
    """The first Franka word of a piece of text outside the body's own term wordings, or None."""
    for rx in (_term_patterns(body) if pats is None else pats):
        piece = rx.sub(" ", piece)
    m = FRANKA_WORDS.search(piece)
    return m.group(0) if m else None


def body_neutral(text, *, by="line", body=None, words=None):
    """(kept text, withheld pieces) of a fact text.  by='line': the step-facts form ('- ' items, a continuation line belongs to its
    item); by='sentence': a paragraph cut at sentence ends.  A piece that uses a word of FRANKA_WORDS outside the body's own term
    wordings (body None: any two-handed body's) is withheld whole."""
    if not text:
        return text, []
    if by == "line":
        items = []
        for ln in str(text).split("\n"):
            if ln.startswith("- ") or not items:
                items.append(ln)
            else:
                items[-1] += "\n" + ln
        joint = "\n"
    else:
        items, joint = _SENTENCE_END.split(str(text)), " "
    if words is not None:                                      # words: this pattern alone decides (the short facts: OTHER_BODY_WORDS)
        return joint.join(s for s in items if not words.search(s)), [s for s in items if words.search(s)]
    pats = _term_patterns(body)
    kept = [s for s in items if not franka_word(s, pats=pats)]
    withheld = [s for s in items if franka_word(s, pats=pats)]
    return joint.join(kept), withheld


def _numbers() -> dict:
    """The judge's numbers rua.xh.facts.check_text fills into a success rule (the same names and values; rua/tests/
    test_body_terms_1219.py checks that the Franka's rule comes out as check_text's)."""
    from rua.xh import facts as F

    return dict(pk_frac=F.PRESS_KEY_FRAC * 100, pk_lat=F.PRESS_KEY_LATERAL_MM, pk_hold=F.PRESS_HOLD_FRAC * 100, capz=F.CAP_FLOOR_Z_M,
                tip=F.TIP_KNOCK_DEG, loc_tilt=F.PLACE_RULE_TILT_DEG, drop=F.POUR_DROP_ML)


def success_rule(verb_class, body) -> tuple:
    """(the class's success rule in the body's words with the judge's numbers, the sentences withheld).  Withheld: the sentences
    whose body term has no true wording for this body, then (safety net) those still using a Franka word."""
    from rua import skills as SK

    rule = SK.success_text(verb_class, body).format(**_numbers())
    w_terms = [s.replace("${", "<").replace("}", ">") for s in SK.success_withheld(verb_class, body)]
    if body == TM.FRANKA:
        return rule, w_terms
    kept, w_net = body_neutral(rule, by="sentence", body=body)
    return kept, w_terms + w_net


def withheld(bodies=TWO_HANDED) -> dict:
    """{body: {class: [success-rule sentences not served]}} - only the classes that withhold something."""
    from rua import skills as SK

    out = {}
    for b in bodies:
        per = {c: success_rule(c, b)[1] for c in SK.NAMES}
        out[b] = {c: w for c, w in per.items() if w}
    return out


def cap_rule_lines(cfg, physics_steps_per_rule_step=None) -> list:
    """bridges2 U2: the live numbers of a cap's thread rule (Matterix caps.ScrewCapCfg, read, not changed) as the bridged rule
    uses them for a two-handed body (host2.session.CapHand): the window around the cap's grasp point the gripping hand's grasp point
    must be in when its grip starts, the turn that frees / seats the cap, how often the rule runs.  Added to an uncap / recap step's
    facts by TwoHandSession.facts.  Pure."""
    from . import cap_thread as _CT, cap_true as _TT

    g = float(getattr(cfg, "cap_grasp_m", 0.0)) * 1e3
    r = float(cfg.grasp_radius_m) * 1e3
    rad = getattr(cfg, "grasp_radial_m", None)
    win = (f"within {r:.0f} mm along and {float(rad) * 1e3:.0f} mm across the cap's axis of" if rad is not None else f"within {r:.0f} mm of")
    rate = (f" The rule runs once per env step ({int(physics_steps_per_rule_step)} physics steps)."
            if physics_steps_per_rule_step else "")
    return [f"The thread rule's numbers for this cap: a grip starts with the gripping hand's grasp point {win} the cap's grasp point "
            f"({g:.0f} mm above the cap's origin along its axis); counter-clockwise turns free the cap at "
            f"{math.degrees(float(cfg.unscrew_rad)):.0f} deg counted, clockwise turns of a cap {'that sits on the thread' if _CT.on() else 'held over the mouth'} seat it at "
            f"{math.degrees(float(cfg.screw_rad)):.0f} deg{' net, the turn of the cap itself against the container' if _TT.on() else ' net of what the hand turns back in its grip' if os.environ.get('HOST2_CAP_TWO_WAY', '0') == '1' else ''}.{rate}"]


def parts(body: str, info=None, backend: str = "isaac") -> list:
    m = importlib.import_module(f"rua.bodies.{body}.manual")
    return list(m.parts(info, backend=backend))


def text(body: str, verb_class=None, info=None, backend: str = "isaac") -> str:
    out = parts(body, info, backend)
    from rua.host2 import bodies as B

    ad = B.get(body)
    out.append(f"In this lab: base without v_m stands the body {ad.v_default:.2f} m from the station line (its start standoff).")
    if verb_class:
        from rua.xh import facts as F

        if verb_class in F.CHECKS:
            kept, _withheld = success_rule(verb_class, body)
            if kept:
                out.append(kept + " " + F.collateral_text(info or {}))
            else:
                out.append(F.collateral_text(info or {}))
    return "\n\n".join(out)


# ---------------------------------------------------------------------------------------------- the short form
# The judges' rules of rua/skills/<class>/success, said shorter (the same conditions and codes, the same numbers: _numbers()); a class
# that is not listed keeps its full rule.
SUCCESS_SHORT = {
    "pick": "Success: at the end (after done() and 0.5 s of holding still) the named thing is held by a hand: 'holding' in the state names it. That is so only when nothing else carries it any more: a thing the fingers grip while it still stands on something is not held.",
    "place": "Success: the thing is out of the hand (neither held nor gripped) and stands at the named place, within that place's tolerance (see the facts), in its rest "
             "orientation (within 15 deg; upright if it stands). Codes: MISPLACED, STILL_HELD, DROPPED (on the floor), TOPPLED.",
    "press": "Success: the named key was pressed at some moment of the step and no other key of that panel was (WRONG_KEY). A touch key is pressed "
             "when the fingertip touches it inside its face (+- 2 mm), the finger's end at most 2.5 mm from the face (a finger's side lying on it does not count). A key that moves is pressed when it went in at least {pk_frac:.0f} % of its "
             "travel with the fingertip within {pk_lat:.0f} mm of the line through its centre. The fingertip = the end of the finger press() uses (or "
             "the tip of a press tool the hand holds). With a hold time in the step the key must stay pressed for {pk_hold:.0f} % of it (SHORT_PRESS).",
    "door": "Success: 0.5 s after the end the named door / drawer / lid / sash stands within the tolerance of the asked opening (see the facts).",
    "base": "Success: the robot stands at the named station (any place on its line) and still holds what it held at the start.",
    "uncap": "Success: the cap is off its thread (else CAP_ON), in no hand (else CAP_IN_HAND: a hand holds or grips it, or the hand nearest the "
             "container has it within 50 mm of its xyz and is open less than 35 mm) not on the floor (CAP_DROPPED) and no longer on the container's mouth (CAP_ON_MOUTH: lying there loose does not open it); the container stands at the place where it stood, out of the "
             "hand (else CONTAINER_MOVED: the lab names another place for it now, or none; a shift that leaves it at the same place does not count), tilted no more than {tip:.0f} deg (TIPPED).",
    "recap": "Success: the cap is on its thread again: turned closed by as many deg as the facts name (else CAP_OFF, also for one that only sits on the mouth); the container and its cap are out of the "
             "hand (neither held nor gripped, else STILL_HELD), the container stands at the place where it stood (else CONTAINER_MOVED: the lab names another place for it now, or none; a shift that leaves "
             "it at the same place does not count), tilted no more than {tip:.0f} deg (TIPPED).",
    # 12-22: 93 % of these verbs ended TOOL_NOT_TAKEN and the text never said what the codes are
    "pipette": "Success: every load the step needs was drawn and released at the places the facts name, in order, none of it lost (SPILLED), and at the end the "
               "pipette is back in its stand and out of the hand. Codes: TOOL_NOT_TAKEN (it never was in a hand), STROKES_SHORT (a load is missing), "
               "TOOL_NOT_RETURNED, TOOL_DROPPED, NO_TOOL_PLAN (this scene has no tool for the step: the facts say so).",
    "scrape": "Success: every spoonful the step needs was scooped and tipped out at the places the facts name, in order, none of it lost (SPILLED), and at the end "
              "the spatula is back in its stand and out of the hand. Codes: TOOL_NOT_TAKEN (it never was in a hand), STROKES_SHORT (a load is missing), "
              "TOOL_NOT_RETURNED, TOOL_DROPPED, NO_TOOL_PLAN (this scene has no tool for the step: the facts say so).",
}
NEAREST = ", or the hand nearest the container has it within 50 mm of its xyz and is open less than 35 mm"       # the uncap's line that HOST2_HELD_STEADY_ALL does without
NEAREST_TOUCH = ", or the hand nearest the container has it within 50 mm of its xyz, is open less than 35 mm and has touched it within the last 0.5 s or holds something else"       # .. with HOST2_UNCAP_TOUCH=1
COLLATERAL_SHORT = ("The step also fails (KNOCKED) when another container ends at another place or tips over (more than {tip:.0f} deg). A shift under "
                    "{kmm:.0f} mm and {ktilt:.0f} deg never counts.")


def success_short(verb_class, body) -> str:
    """The class's success rule and the collateral rule, short; the full rule for a class without a short one."""
    from rua.xh import facts as F

    n = dict(_numbers(), kmm=F.KNOCK_MOVE_MM, ktilt=F.KNOCK_TILT_DEG)
    t = SUCCESS_SHORT.get(verb_class)
    from rua.skills import _in_hand as IH
    from rua.skills import _spill as SP
    if t and IH.on(verb_class) and verb_class in IH.SHORT:          # 12-23: the sentences of HOST2_HELD_STEADY and HOST2_PICK_SPILL, with their settings on only
        t = IH.SHORT["pick"] if verb_class == "pick" else t.replace(NEAREST, "", 1) + IH.SHORT[verb_class]
    elif t and verb_class == "uncap" and IH.TOUCH:
        t = t.replace(NEAREST, NEAREST_TOUCH, 1)
    if verb_class in ("pick", "place"):
        t += SP.SHORT if SP.ON else ""
    if t and verb_class == "uncap":                                 # (HOST2_CAP_RESTS, HOST2_UNCAP_SPILL)
        t += (IH.LAID if IH.RESTS else "") + (SP.UNCAP_RULE if SP.UNCAP else "")
    if t and verb_class == "recap":                                 # (HOST2_RECAP_SPILL)
        from rua.skills import _recap_spill as RS
        t += RS.SHORT if RS.ON else ""
    if t and verb_class in ("uncap", "recap", "place"):             # (HOST2_ON_ITS_OWN; a swirl has no short rule: its pack's says it)
        from rua.skills import _on_its_own as OO
        t += OO.RULE
    if t and verb_class == "place":                                 # (HOST2_SET_DOWN)
        from . import let_fall as LF
        t += LF.place_rule()
    if t and verb_class == "pipette":                       # (HOST2_DRAW_LEVEL)
        from rua.skills.pipette import level as LV
        t += LV.RULE
    if t and verb_class in ("pipette", "scrape"):
        from rua.skills import _on_its_own as OO
        t += OO.RULE_FROM
    if t:                                                           # (HOST2_NOT_OPENED=2; a swirl: as above)
        from . import not_opened as NO
        t += NO.rule(verb_class)
    rule = t.format(**n) if t else (success_rule(verb_class, body)[0] if verb_class in F.CHECKS else "")
    return (rule + " " + COLLATERAL_SHORT.format(**n)).strip()


# a control the kind of step has little use for is said in one sentence (the model reads the list before every reply); all of it where it is the work
BRIEF = {
    "press": ("press part knob door", "one push with the index fingertip (point shape) on the point xyz of a face, along axis (the way the push goes), depth_m deep or until it presses with "
                                      "force_n, and back. Ends: contact, no_contact."),
    "turn": ("uncap recap valve regulator knob door part pour connect disconnect", "turns the hand by angle_deg about axis (a direction; + = right-handed) through the point center (default "
                                      "its grip point). When the joints allow only a part of it, that part is made."),
    "actuate": ("pipette scrape", "the thumb works a tool the hand holds (action 'draw' or 'release'); refused NO_TOOL_PLAN in a step without one."),
}


def brief(controls: dict, verb_class) -> dict:
    return {c: BRIEF[c][1] if verb_class and c in BRIEF and verb_class not in BRIEF[c][0].split() else t for c, t in controls.items()}


_NOT_ITSELF = "collides with everything except itself."


def solid_words(text_, body) -> str:
    """HOST2_TRUE_WORDS=1: since 12-22 the two arms are solid for each other (host2/bodies.py solid; HOST2_HANDS_COLLIDE, on for both bodies); the manuals still said otherwise."""
    from rua.bodies._twohand.worldcontact import hands_collide

    if os.environ.get("HOST2_TRUE_WORDS", "0") != "1" or not hands_collide(importlib.import_module(f"rua.bodies.{body}.spec").HANDS_COLLIDE):
        return text_
    return text_.replace(_NOT_ITSELF, "collides with everything around it. Of its own body, each arm from the elbow down meets the other arm from the elbow down, and each hand the torso and the head.", 1)


def serve(body: str, verb_class=None, form=None, info=None) -> dict:
    """/rua/x/manual's answer: {"form", "text"} and, in the short form, "controls" {control: meaning} for the function list."""
    m = importlib.import_module(f"rua.bodies.{body}.manual")
    if (form or "short") == "full" or not hasattr(m, "short"):
        return {"form": "full", "text": text(body, verb_class, info)}
    s = m.short(verb_class)
    if os.environ.get("HOST2_CIRCLE", "0") == "1":                 # the line of one control more
        from rua.bodies._twohand import circle as _CI
        s["controls"] = {**s["controls"], **_CI.words(verb_class)}
    from rua.host2 import turn_words as _TW                       # 12-23 an earlier check
    from rua.host2 import system_true as _ST                      # (HOST2_SYSTEM_TRUE)
    from rua.skills import _turn_over as _TO                      # (HOST2_TURN_OVER)
    return {"form": "short", "text": solid_words(_ST.robot(s["robot"], body, verb_class), body) + ("\n\n" + _ST.success(success_short(verb_class, body), verb_class) if verb_class else ""), "controls": _TO.tool(_TW.tool(brief(_ST.controls(s["controls"], body), verb_class))),
            **({"points": s["points"]} if s.get("points") else {})}                          # 12-22: the hand's grip point per shape (rua/host2/hand_words.py)


# ------------------------------------------------------------------------------------------- the facts as the model reads them
_VEC = r"\[[^\[\]]*\]"
_BOTH = re.compile(rf"world ({_VEC}), action\s+frame ({_VEC})")
_ROOM = re.compile(r"\bL6Room\w*(?:/\w+)*")
_NAMES = ((re.compile(r"\bValveHead_valvehead_(\w+?)/(\w+)"), r"the \2 of \1"), (re.compile(r"\bProp_pad_(\w+)_(\w+?)(?:/\w+)?\b"), r"\1:\2"),
          (re.compile(r"\bProp_(\w+)/\w+"), r"\1"), (re.compile(r"\b(\w+)/(?:base_link|root|base|body)\b"), r"\1"),
          (re.compile(r"\b([A-Za-z]\w*)/((?:door|lid|sash|cover|hatch|shield|drawer|flap|window)\w*)"), r"\2 of \1"))
_TOOL_PART = re.compile(r"\b(?:Dressing/(\w+)|(tool_\w+)/\w+|(\w+)/phys\w+)")
_PART = re.compile(r"\b([A-Za-z]\w*)/(?:c\d+|col\w*|box\w*|[a-z]\d+)\b")


_OWN = ((re.compile(r"\bValveHead_valvehead_(cyl_\w+)"), r"the valve head of \1"), (re.compile(r"(?<!\w)valvehead_(cyl_\w+)"), r"the valve head of \1"),
        (re.compile(r"\bClamp_(?=clamp_)|\bStorage_(?=[a-z])"), ""))
_NAMELESS = re.compile(r"\b(?:collision|Colliders?)\w*/\w+")


_TUBE_PART = re.compile(r"(?<!tube end )\b(stub_(?!pad_)\w+?_\d+)/(?:tube|nut)\w*")


def true_names(ln):
    """HOST2_TRUE_WORDS=1: the lab's own names for what the shapes belong to, as every other line has them ("the valve head of cyl_n2_rb", clamp_fume_hood, desiccator_a2);
    a shape whose thing is not known once and for all is a fixed part there.  run3: 46 of 789 first texts and 21 of 789 first outcomes had such a name, explained nowhere."""
    from rua.bodies._twohand.worldcontact import OWNER

    for rx, to in _OWN:
        ln = rx.sub(to, ln)
    ln = _TUBE_PART.sub(r"the tube end \1", ln)              # "+x 46 mm (stub_fume_hood_2/nut_2)" in a recap that tells of no tube end
    ln = re.sub(r"\bstub_pad_\w+", "the pad of the tube ends", ln)

    def whose(m):
        w = OWNER.get(m.group(0)) or ()
        return next(iter(w)) if len(w) == 1 and not str(next(iter(w))).startswith(("L6", "Room")) else "a fixed part there"
    return _NAMELESS.sub(whose, ln)


def agent_facts(text_):
    """A step's facts as the model is shown them: every 'world [..], action frame [..]' pair says its action-frame value alone, the names of
    the lab's collision shapes are the things' own names, and a sentence that points to a function the session does not have
    (scene_graph) is left out.  The measured values are not touched."""
    if not text_:
        return text_
    from rua.host2 import told_plain as _TP                       # (HOST2_TOLD_PLAIN)
    from rua.skills import _small_column as _SC
    from rua.host2 import one_word as _OW                         # HOST2_ONE_WORD: one name for the fixed shapes of the room
    out = []
    for ln in str(text_).split("\n"):
        ln = _SC.named(_BOTH.sub(lambda m: m.group(2), ln))        # (HOST2_SMALL_COLUMN)
        ln = _ROOM.sub(lambda m: _RL.said(m.group(0)) or _TP.room_part(m.group(0)) or _OW.room_words(), ln)     # HOST2_ROOM_LOOSE: its loose bottles by their name
        for rx, to in _NAMES:
            ln = rx.sub(to, ln)
        ln = _PART.sub(r"\1", ln)
        if os.environ.get("HOST2_COLD_READ", "0") == "1":                                           # (the 27): "tool_pipette200_bench/tip_16_ngon"
            ln = _TOOL_PART.sub(lambda m: m[1] or m[2] or m[3], ln)
        if os.environ.get("HOST2_TRUE_WORDS", "0") == "1":
            ln = true_names(ln)
        ln = _OW.valve_head(ln)
        if "scene_graph" in ln or "scene graph" in ln:
            ln = re.sub(r"\s*\((?:[^()]|\([^()]*\))*scene.graph(?:[^()]|\([^()]*\))*\)", "", ln)
            if re.search(r"scene.graph", ln):
                lead = "- " if ln.startswith("- ") else ""
                ln = " ".join(s for s in _SENTENCE_END.split(ln[len(lead):]) if not re.search(r"scene.graph", s))
                ln = lead + ln if ln.strip() else ""
        if ln.strip() and ln.strip() != "-":
            out.append(ln)
    return "\n".join(out)
