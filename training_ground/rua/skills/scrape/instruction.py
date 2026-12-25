"""The one sentence a step of kind 'scrape' is given (v = the recorded call: args, instrument, plan; held = what the hand holds;
gest = the panel / part gesture of the step, when it has one; plan = chemlab's resolved plan)."""
from __future__ import annotations

from .._transfer import transfer_instruction


def instruction(v, held, gest, plan=None) -> str:
    a = [str(x) for x in v.get("args") or []]
    from rua.host2.room import atr_unit as _ATR           # HOST2_ATR_SAMPLE: it goes by the plan itself; every other scrape: None

    s = _ATR.sentence(plan if plan is not None else v.get("plan"))
    if s:
        return s
    s = transfer_instruction("scrape", plan if plan is not None else v.get("plan"))
    if s:
        return s
    # no plan here (the offline index: the recorded rows carry the positional args only): the host states the sentence from
    # the intercepted call's plan at the reset (host.rua_reset); never "Scrape ." with a hanging space
    return ("Scrape " + " ".join(a)).rstrip() + "."
