"""The body packs: one folder per robot body, see rua/bodies/_base.py.  Two are served: the two-handed bodies
unitree_g1d_dex3 and unitree_h2plus, which share one action contract (rua/bodies/_twohand/contract.py) and are run by rua/host2.
The first body, franka_panda_2f (one arm, a two-finger gripper), is parked with its contract and harness in _parked/franka_panda_2f
(12-19: not used any more); it is not in NAMES.

    current(info)   the body the host runs (info['body'] when the host names one, else DEFAULT = unitree_g1d_dex3 since 12-19) - its package; .BODY is the card,
                    .manual the text the model is told about it
    names()         the bodies that exist
    runs(name)      {pack: (usable, missing abilities, abilities only symbolic)} - which skill packs a body can run by its card
"""
from __future__ import annotations

import importlib

from ._base import Body  # noqa: F401

DEFAULT = "unitree_g1d_dex3"   # 12-19 (park the Franka): the two-handed bodies are the main line
NAMES = ("unitree_g1d_dex3", "unitree_h2plus")


def names() -> tuple:
    return NAMES


def get(name):
    if name not in NAMES:
        raise KeyError(f"no body pack {name!r}; bodies: {', '.join(NAMES)}")
    m = importlib.import_module(f"{__name__}.{name}")
    importlib.import_module(f"{__name__}.{name}.manual")
    return m


def current(info=None):
    name = (info or {}).get("body") if isinstance(info, dict) else None
    return get(name if name in NAMES else DEFAULT)


def runs(name) -> dict:
    from .. import skills

    b = get(name).BODY
    return {p.name: b.can_run(p) for p in skills.packs()}
