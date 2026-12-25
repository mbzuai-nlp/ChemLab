"""The one sentence a step of kind 'press' is given (v = the recorded call: args, instrument, plan; held = what the hand holds;
gest = the panel / part gesture of the step, when it has one; plan = chemlab's resolved plan)."""
from __future__ import annotations


def instruction(v, held, gest, plan=None) -> str:
    keys = gest.get("keys") or [gest["key"]]
    holds = gest.get("key_holds") or [gest.get("hold_s") or 0.0]
    if len(keys) > 1:
        return f"Press the {' key, then the '.join(keys)} key of {v.get('instrument')}."
    hold = float(holds[0] or 0.0)
    from rua.host2 import ika_knobs as _IK          # (HOST2_IKA_KNOBS; a verb that it did not make: None and the sentence as before): the hot plate's key under a knob is called by its knob
    knob = _IK.words(v.get("instrument"), gest["key"], gest.get("capability") or (plan or {}).get("capability"))      # (the driver's verb names its command in the plan, a recorded step in the gesture)
    if knob:
        return f"Press the {knob} (key {gest['key']}) of {v.get('instrument')}" + (f" and hold it pressed for {hold:.1f} s." if hold > 0 else ".")
    return f"Press the {gest['key']} key of {v.get('instrument')}" + (f" and hold it pressed for {hold:.1f} s." if hold > 0 else ".")
