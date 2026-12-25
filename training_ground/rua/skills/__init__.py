"""The skill packs: one folder per kind of lab step, see rua/skills/_base.py for what a pack holds.

This module is the one door the rest of RUA uses:

    names()                         the packs, in rua.api.RUA_CLASSES order
    pack(name)                      its card (SkillPack)
    instruction(name, v, held, gest, plan)   the step's sentence            <- rua.isaac.index.instruction
    step_facts(name, sess, ctx, args)        the step's physical facts      <- rua.isaac.step_facts.step_facts
    begin(name, sess, ctx, cid, own, plan, args)  the scene's set-up of the step <- rua.isaac.primitives.RuaSession
    check(name, inner, ctx)                  the judge's read-out           <- rua.isaac.checks.check
    success_text(name)              the success rule template the model reads <- rua.xh.facts.CHECKS
    success_text(name, body)        the same in another body's terms (rua/skills/_terms.py) <- rua.host2.manual

Import-light: importing this module (or a pack's __init__) needs the standard library only; a pack's instruction / facts /
scene / judge module is imported when first used (they need the simulator's Python).
"""
from __future__ import annotations

import importlib

from ._base import ABILITIES, SkillPack  # noqa: F401

NAMES = ("pick", "place", "press", "door", "base", "uncap", "recap", "pour", "valve", "regulator", "part", "knob", "pipette",
         "scrape", "connect", "disconnect", "swirl")          # = rua.api.RUA_CLASSES (rua/skills/test_skills.py keeps them equal)
PARTS = ("instruction", "facts", "scene", "judge")
_MODS: dict = {}


def names() -> tuple:
    return NAMES


def pack(name) -> SkillPack:
    if name not in NAMES:
        raise KeyError(f"no skill pack {name!r}; packs: {', '.join(NAMES)}")
    return importlib.import_module(f"{__name__}.{name}").PACK


def packs() -> list:
    return [pack(n) for n in NAMES]


def load(name, which):
    """The pack's module for one part (instruction | facts | scene | judge), or None when the pack has no such file.
    (Not called `part`: a pack is named part, and importing rua.skills.part binds that name on this package.)"""
    if name not in NAMES or which not in PARTS:
        return None
    key = (name, which)
    if key not in _MODS:
        full = f"{__name__}.{name}.{which}"
        try:
            _MODS[key] = importlib.import_module(full)
        except ModuleNotFoundError as exc:
            if exc.name != full:                 # the file exists and something it imports is missing: that is an error, not "no part"
                raise
            _MODS[key] = None
    return _MODS[key]


def success_text(name, body=None) -> str:
    """The pack's success rule (a template: rua.xh.facts.check_text fills in the judge's numbers) in the words of a body (default
    rua.bodies.DEFAULT; the Franka's words are parked with it, 12-19).  A sentence that uses a term the body has no true wording for is left out
    (success_withheld says which)."""
    from . import _terms

    return _terms.render(pack(name).success, body)[0]


def success_withheld(name, body=None) -> list:
    from . import _terms

    return _terms.render(pack(name).success, body)[1]


def instruction(name, v, held, gest, plan=None):
    """The step's sentence, or None when the pack has no instruction part (the caller then has its own wording)."""
    m = load(name, "instruction")
    return None if m is None else m.instruction(v, held, gest, plan)


_FACTS_LOADED = []


def _load_facts() -> None:
    """Every pack's facts and instruction at the first step of a process: a host keeps one version of these files for its whole life, also while they
    are edited on disk (12-22: a host that had an older rua/skills/_facts.py in memory could not load a newer pack's facts)."""
    if _FACTS_LOADED:
        return
    _FACTS_LOADED.append(True)
    for n in NAMES:
        for which in ("instruction", "facts"):
            try:
                load(n, which)
            except Exception:  # noqa: BLE001 - said when a step of that pack opens
                pass


def step_facts(name, sess, ctx, args):
    """The lines of the step's physical facts, or None when the pack has none for this step.  12-22: for a live two-handed body the pack's
    short_facts, when it has them (short lines, action frame only: rua/skills/_facts.py)."""
    _load_facts()
    m = load(name, "facts")
    if m is not None and hasattr(m, "short_facts"):
        from rua.skills import _facts as AF
        if AF.agent_form(sess):
            from rua.bodies._twohand.picture_keep import calculates
            from rua.host2 import let_fall as LF
            return LF.facts(sess, ctx, calculates(lambda s: m.short_facts(s, ctx, args))(sess))      # (HOST2_PICTURE_KEEP; 0: as it is); an earlier check (HOST2_LET_FALL; 0: the same list)
    return None if m is None else m.step_facts(sess, ctx, args)


def begin(name, sess, ctx, cid, own, plan, args) -> None:
    m = load(name, "scene")
    if m is not None:
        m.begin(sess, ctx, cid, own, plan, args)
    from rua import api
    if hasattr(sess, "max_prims"):
        sess.max_prims += api.more_calls(name)                      # HOST2_VERB_CALLS (0: nothing)


def check(name, inner, ctx):
    """The judge's read-out, or None when the pack has no judge for this step (the caller answers NOT_IMPLEMENTED)."""
    m = load(name, "judge")
    return None if m is None else m.check(inner, ctx)
