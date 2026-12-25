"""The one sentence a step of kind 'disconnect' is given (v = the recorded call: args, instrument, plan; held = what the hand holds;
gest = the panel / part gesture of the step, when it has one; plan = chemlab's resolved plan)."""
from __future__ import annotations


def instruction(v, held, gest, plan=None) -> str:
    a = [str(x) for x in v.get("args") or []]
    return f"Disconnect {' '.join(a)}." if a else "Disconnect."
