"""The one sentence a step of kind 'regulator' is given (v = the recorded call: args, instrument, plan; held = what the hand holds;
gest = the panel / part gesture of the step, when it has one; plan = chemlab's resolved plan)."""
from __future__ import annotations


def instruction(v, held, gest, plan=None) -> str:
    a = [str(x) for x in v.get("args") or []]
    return f"Set the regulator of {a[0] if a else '?'} to {' '.join(a[1:]) or '?'}."
