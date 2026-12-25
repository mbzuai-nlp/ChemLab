"""disconnect: reads the tube end's read-out (the plug watch set up when the step began: rua/isaac/plugin_rua.py) - whether
the tube end was pulled off its port.

check(inner, ctx) -> the read-out {success, code, progress, ...} (rua.skills.check; collateral is added by
rua.isaac.checks.check).  Moved verbatim from rua/isaac/checks.py on 12-17."""
from __future__ import annotations


def check(inner, ctx: dict):
    if ctx.get("plug") is None:
        return None
    return ctx["plug"].readout()                    # 12-10 (amendment PL): rua/isaac/plugin_rua.py
