"""Whole-task verb episodes (round 1209_1749; rua/CONTRACT.md amendment WT): the `rua` executor with policy 'session' runs
INSIDE the B1 host (POST /run_episode).  For one robot verb it builds a RuaSession on the LIVE scene (no reset) and attaches it here,
so the host's /rua/observe /act /check /truth /close routes serve it to a session-mode RUA process (rua/wholetask/verb_session.py)
exactly as they serve a step episode.  No gold is held (nothing to release at close), /rua/gold_call /diagnostics /state_dump are
refused for such an episode, /rua/reset answers BUSY while it is open.

host.py fills HOOK at start; the executor calls attach / detach.  Import-light (no Isaac import)."""
from __future__ import annotations

HOOK = None          # host.py: {"attach": fn(sess, meta) -> ep, "detach": fn(ep) -> closed dict | None, "url": str}


def available() -> bool:
    return HOOK is not None


def url() -> str:
    if HOOK is None:
        raise RuntimeError("no RUA host in this process (verb episodes need rua/isaac/host.py)")
    return HOOK["url"]


def attach(sess, meta: dict) -> str:
    """Register `sess` as the host's open episode (kind 'verb') -> its episode id."""
    if HOOK is None:
        raise RuntimeError("no RUA host in this process (verb episodes need rua/isaac/host.py)")
    return HOOK["attach"](sess, dict(meta))


def detach(ep: str):
    """The /rua/close output of that verb episode ({readout, primitives, ...}); closes it now when the RUA process did not."""
    if HOOK is None:
        raise RuntimeError("no RUA host in this process")
    return HOOK["detach"](ep)
