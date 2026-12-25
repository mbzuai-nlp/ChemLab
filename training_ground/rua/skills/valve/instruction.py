"""The one sentence a step of kind 'valve' is given (v = the recorded call: args, instrument, plan; held = what the hand holds;
gest = the panel / part gesture of the step, when it has one; plan = chemlab's resolved plan)."""
from __future__ import annotations


def instruction(v, held, gest, plan=None) -> str:
    a = [str(x) for x in v.get("args") or []]
    return f"{'Close' if any(x in ('close', 'closed') for x in a[1:]) else 'Open'} the valve of {a[0] if a else '?'}."
