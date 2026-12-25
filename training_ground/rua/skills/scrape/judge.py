"""scrape: reads the hand tool's own read-out (the tool watch set up when the step began: rua/isaac/tool_rua.py,
syringe_rua.py) - the spatula tool's read-out: where the tool went and what it moved.

check(inner, ctx) -> the read-out {success, code, progress, ...} (rua.skills.check; collateral is added by
rua.isaac.checks.check).  Moved verbatim from rua/isaac/checks.py on 12-17."""
from __future__ import annotations

from rua.skills import _on_its_own as OO


def check(inner, ctx: dict):
    if ctx.get("tooluse") is None:
        return None
    return OO.taken_from(inner, ctx, ctx["tooluse"].readout(False))            # 12-10 (amendment TL): rua/isaac/tool_rua.py (collateral in checks.check)
