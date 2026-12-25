"""A room's hand-made arrangement that the room did not take: said aloud, and the start check fails.

An inventory may name where the things of a station stand (field `arrange`: a person tidied the bench; room/spots.py).  The named places pass the same checks
as places the room finds itself; when one fails, the room drops the WHOLE arrangement of that station and packs it by its own search.  Until now only the
record said so (task_pads.arrange_refused), no log line and no check: the PLGA room `needle` lost the prep bench that way (two new bodies had no asked
place) and every pad of the bench stood 0.9 m from where the hand proofs had been made.

HOST2_ARRANGE_CHECK=1 (default 0 = the open as it was): at the end of every room open the record is read for every station whose inventory has an
arrangement.  Refused, or its things found no place at all: one loud line, and the open's start check is not ok (its line is written again with 'ok': False first,
so that whoever reads the start checks of a version sees it).  Names of the arrangement that no thing of the station answers to are said in a line of their
own and fail nothing (a thing may exist only with another setting); so does a station of the arrangement that has no thing at all in this room.  Nothing in the scene is touched."""
from __future__ import annotations

import os

SETTING = "HOST2_ARRANGE_CHECK"


def on() -> bool:
    return str(os.environ.get(SETTING, "0")).strip() == "1"


def refused(report, inv) -> dict:
    """{station: {"thing", "why"}} for every station of the inventory's `arrange` that the room did not arrange as asked."""
    rec = (report or {}).get("task_pads") or {}
    want = (inv or {}).get("arrange") or {}
    out = {}
    for st, c in (rec.get("arrange_refused") or {}).items():
        c = list(c) if isinstance(c, (list, tuple)) else [None, c]
        out[str(st)] = {"thing": None if not c or c[0] is None else str(c[0]), "why": str(c[1] if len(c) > 1 else "")[:200]}
    for st in want:
        if st in out:
            continue
        got = rec.get(st)
        if isinstance(got, dict) and got.get("fixed") is False:          # the station has things here and the room found no place for them at all
            out[str(st)] = {"thing": None, "why": str(got.get("why_not") or "the room did not fit this station")[:200]}
    return out


def no_thing(report, inv) -> list:
    """Stations of the arrangement that the room's record does not know: no thing of theirs exists in this room (the record has an entry for every station
    that has one; e.g. the loose vial stand of lab 1's GC, which HOST2_GC_SAMPLER=1 replaces).  Said, and fails nothing: the rule of names without a thing."""
    rec = (report or {}).get("task_pads") or {}
    if not rec:
        return []
    return sorted(str(st) for st in ((inv or {}).get("arrange") or {}) if not isinstance(rec.get(st), dict) and st not in (rec.get("arrange_refused") or {}))


def unknown_names(report, inv) -> dict:
    """{station: [names]} that the arrangement names and no thing of the station answers to (the room ignores them without a word)."""
    rec = (report or {}).get("task_pads") or {}
    out = {}
    for st, w in ((inv or {}).get("arrange") or {}).items():
        things = (rec.get(st) or {}).get("things") if isinstance(rec.get(st), dict) else None
        if things is None:
            continue
        miss = sorted(n for n in (w.get("at") or {}) if n not in things)
        if miss:
            out[str(st)] = miss
    return out


def check(stood, report, inv, log) -> dict:
    """The start check's answer; with a refused arrangement: not ok, the stations in it, both lines written.  Without one: `stood` as it came."""
    bad = refused(report, inv)
    miss = unknown_names(report, inv)
    if miss:
        log(f"[host2 room] arrangement: names without a thing at their station (not placed, nothing said by the room): {miss}"[:600])
    gone = no_thing(report, inv)
    if gone:
        log(f"[host2 room] arrangement: stations named by the inventory's arrange that have no thing in this room (nothing to place, nothing wrong): {gone}"[:600])
    if not bad:
        return stood
    said = "; ".join(f"{st}: {b['thing'] + ': ' if b['thing'] else ''}{b['why']}" for st, b in sorted(bad.items()))
    out = {"ok": False, **{k: v for k, v in (stood or {}).items() if k != "ok"}, "arrange_refused": bad}
    log(f"[host2 room] start check: {out}"[:1500])
    log("[host2 room] !!!!!!!! START CHECK FAILED: the room did not take the hand-made arrangement of " + said[:700]
        + " -- every thing of such a station stands where the room's own search put it, not where the inventory's arrange says")
    return out
