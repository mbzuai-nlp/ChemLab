"""What a person can READ in the lab is what somebody WROTE there, never the ledger.

A vessel shows its label, the list of what the solver put into it (from which vessel, how much was asked), volume, phases, closure.
An instrument, the robot or a refusal never says what an unknown consists of: finding that out is the work of the tasks.  Texts that
name a vessel's true contents go through ``said``; the label of a waste bottle is ``label``.

CHEMLAB_NAME_CONTENTS=1 gives the replies as they were up to version 2.0.x."""
import os
import re


def on():
    return os.environ.get('CHEMLAB_NAME_CONTENTS', '0') != '1'


def said(names, instead='something else'):
    """names (a str, a number text or a list of str) that come from a vessel's TRUE contents: as they are with CHEMLAB_NAME_CONTENTS=1; otherwise ``instead`` - one entry for a list, nothing for an empty one."""
    if not on() or not names:
        return names
    return instead if isinstance(names, str) else [instead]


_NAMES = []


def why(text):
    """A runtime's own words for a refusal (an exception, an error message): here without any substance's name, whichever it is
    ("substance 'zinc_oxide' has no melting-point reference" would say what is in the vessel)."""
    if not on() or text is None:
        return text
    if not _NAMES:
        from . import substances as S
        f = {x for sid in S.table() if len(sid) > 4 for x in (sid, sid.replace('_', ' '))} - {'water', 'argon', 'helium', 'oxygen', 'nitrogen'}
        _NAMES.append(re.compile(r"(?<![\w-])['\"]?(?:%s)['\"]?(?![\w-])" % '|'.join(sorted(map(re.escape, f), key=len, reverse=True)), re.I))
    return _NAMES[0].sub('(not named)', str(text))


# state an instrument shows although nobody told it: the bridge gives the runtime the main liquid of the vessel for its physics
MASKS = {'newera_ne1000': ('liquid_id',),               # the syringe pump: pressure from the liquid's viscosity
         'ika_plate_rctdigital': ('substance_id',)}     # the hotplate: heat capacity, vapour pressure
UNKNOWN = 'not known to the instrument'


def masked(iid, response):
    """An instrument's answer to a caller without the names of MASKS (a copy, the runtime's own state stays)."""
    keys = MASKS.get(iid)
    if not keys or not on() or not isinstance(response, dict):
        return response

    def walk(x):
        if isinstance(x, dict):
            return {k: UNKNOWN if k in keys and isinstance(v, str) and v else walk(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [walk(v) for v in x]
        return x
    return walk(response)


def label(c):
    """What is written on a waste bottle: its start label (the log sheet as the lab left it) and what went in since, as asked."""
    log = list(c.agent_log)
    return '; '.join([c.label or 'no label'] + (['since then: ' + ', '.join(log)] if log else []))
