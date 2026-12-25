"""Body terms: the words a pack's success rule and step facts use for the body's own parts, taken from the body.

A pack's text names the hand, what "held" means, which point presses a key ... in the terms of the body that is judged.  Those words
live in the body pack, rua/bodies/<body>/terms.py (TERMS: {key: text}); a pack's success rule (PACK.success) and the step facts of
rua/isaac (step_facts.py, the tool episodes *_rua.py) write ${key} where such a word goes, and take TERMS from the body of the
session (terms_of(sess)).  The Franka's TERMS (the words the packs used before 12-19) are parked with its body pack
(_parked/franka_panda_2f); a call that names no body gets the default body (rua.bodies.DEFAULT).

A term whose value is None has no wording that is true of that body yet (host2 does not bridge what it describes, or what it does
there was not established from the code): the sentence that uses it is withheld, never reworded by guess.  Standard library only.
"""
from __future__ import annotations

import importlib
import re
import string

FRANKA = "franka_panda_2f"                                   # the parked body's name (its terms are not served)
SENTENCE_END = re.compile(r"(?<=\.)\s+(?=[A-Z(])")          # = rua.host2.manual's sentence cut


def _default() -> str:
    from rua.bodies import DEFAULT

    return DEFAULT


def body_of(sess) -> str:
    """The body a session drives: host2's TwoHandSession names it (sess.ad.name); a session that names none: the default body."""
    return getattr(getattr(sess, "ad", None), "name", None) or _default()


def terms(body=None) -> dict:
    if body == FRANKA:
        raise KeyError(f"body {FRANKA}: parked (12-19, _parked/franka_panda_2f); its terms are not served")
    return dict(importlib.import_module(f"rua.bodies.{body or _default()}.terms").TERMS)


def worded(sess, lines) -> list:
    """Lines of step facts written with ${key} body terms, in the words of the session's body: a sentence whose term has no true
    wording for that body is left out and recorded in sess.facts_withheld_terms (TwoHandSession.facts writes it to the episode
    folder).  Lines without a term are returned unchanged."""
    out, body = [], body_of(sess)
    for ln in lines or []:
        if "${" not in ln:
            out.append(ln)
            continue
        text, withheld = render(ln, body)
        if withheld:
            try:
                sess.__dict__.setdefault("facts_withheld_terms", []).extend(withheld)
            except AttributeError:
                pass
        if text:
            out.append(text)
    return out


def terms_of(sess) -> dict:
    return terms(body_of(sess))


def keys(template: str) -> list:
    return [m.group("braced") or m.group("named") for m in string.Template.pattern.finditer(template)
            if m.group("braced") or m.group("named")]


def render(template: str, body=None) -> tuple:
    """(text, withheld sentences) of a template with ${key} body terms.  With every term worded, the template is filled whole; a
    sentence that uses a term worded None is left out."""
    T = terms(body)
    missing = [k for k in keys(template) if k not in T]
    if missing:
        raise KeyError(f"body {body or _default()}: no term {missing}")
    if all(T[k] is not None for k in keys(template)):
        return string.Template(template).substitute(T), []
    kept, withheld = [], []
    for s in SENTENCE_END.split(template):
        ks = keys(s)
        if any(T[k] is None for k in ks):
            withheld.append(s)
        else:
            kept.append(string.Template(s).substitute(T))
    return " ".join(kept), withheld
