"""The one sentence a step of kind 'door' is given (v = the recorded call: args, instrument, plan; held = what the hand holds;
gest = the panel / part gesture of the step, when it has one; plan = chemlab's resolved plan)."""
from __future__ import annotations


def instruction(v, held, gest, plan=None) -> str:
    verb = "Close" if gest.get("target") is not None and abs(float(gest["target"])) < 1e-3 else "Open"
    unit = "rad" if gest.get("kind") == "swing" else "m"
    tgt = f" to {float(gest['target']):.3f} {unit}" if gest.get("target") is not None else ""
    return f"{verb} the {gest['part']} of {v.get('instrument')}{tgt}."
