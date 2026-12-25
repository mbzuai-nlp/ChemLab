"""The one sentence a step of kind 'knob' is given (v = the recorded call: args, instrument, plan; held = what the hand holds;
gest = the panel / part gesture of the step, when it has one; plan = chemlab's resolved plan)."""
from __future__ import annotations


def instruction(v, held, gest, plan=None) -> str:
    return f"Turn the {gest['part']} of {v.get('instrument')} to {gest.get('target')}."
