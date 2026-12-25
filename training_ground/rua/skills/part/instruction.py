"""The one sentence a step of kind 'part' is given (v = the recorded call: args, instrument, plan; held = what the hand holds;
gest = the panel / part gesture of the step, when it has one; plan = chemlab's resolved plan)."""
from __future__ import annotations


def instruction(v, held, gest, plan=None) -> str:
    unit = "rad" if gest.get("kind") == "swing" else "m"
    tgt = f" to {float(gest['target']):.3f} {unit}" if gest.get("target") is not None else ""
    return f"Move the {gest['part']} of {v.get('instrument')}{tgt}."
