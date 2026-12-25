"""scrape: the pipette's measure, with the spatula's scoop and tip as its strokes."""
from __future__ import annotations

import os

from rua.skills import _reward as RW
from rua.skills.pipette.reward import tool_phi


@RW.judged("scrape")
def phi(inner, ctx, r):
    return tool_phi(inner, ctx, r, detours=os.environ.get("HOST2_PHI_SCRAPE", "0") == "1")
