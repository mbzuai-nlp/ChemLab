"""12-19 (chemlab terminal side of the whole task): the step sessions a chemlab whole-task run asks for, on the live scene of a host2
host.  robot_harness/executors/rua.py (policy 'session') calls make(row, sub, split) for a robot verb of the chemlab shell: the
host's body session on the RUNNING scene (no reset: the body is swapped in at the run's first robot verb, exactly as a reset's swap,
and kept for the run) and a TwoHandSession of that body for the verb; the executor attaches it to the host's /rua/* routes
(rua/isaac/verb_attach.py) where the step session (python -m rua.host2.wholetask verb) works it, then detaches and commits by the
read-out.  rua/host2/host.py fills HOOK at start; import-light (no Isaac import)."""
from __future__ import annotations

HOOK = None          # host2: {"make": fn(row, sub, split) -> session, "url": str}


def available() -> bool:
    return HOOK is not None


def make(row: dict, sub: str, split: str):
    if HOOK is None:
        raise RuntimeError("no host2 host in this process (verb sessions on the live scene need rua/host2/host.py)")
    return HOOK["make"](row, sub, split)


def url() -> str:
    if HOOK is None:
        raise RuntimeError("no host2 host in this process")
    return HOOK["url"]
