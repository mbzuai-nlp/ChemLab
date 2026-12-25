"""(a PROPOSAL for the project): HOST2_SPOON_BOWL; default 0 = as before.

What is short today.  The spoon is filled and emptied by a word (actuate) with the spatula hanging straight down: in 21 paid scrapes the rod leaned 0 to 3 deg, the bowl stood on edge all the way.
Powder does not stay on a spoon so.
What a person does.  The spoon leaves the powder with its bowl up, is carried near level, and is turned over or tapped above the vessel.
What counts now (1).
  - on the way (the spoon loaded, out over neither vessel's mouth): the bowl's opening stands at most KEEPS_DEG from straight up; more, and the spoonful is lost there (SPILLED).
  - tipping out: at 'release', in the place the lab asks for, the opening is turned at least TURNED_DEG from straight up; less, and nothing falls: the spoon stays loaded, no fault.
  - inside a vessel nothing is asked: a jar's neck lets the rod lean 35 deg and no more.
Where and how much the lab asks (depth, side, amount, order) is the same: nothing is looser.  Read from the tool's own pose; the bowl opens to the tool's second axis (tool_specs: "opening +z")."""
from __future__ import annotations

import contextlib
import math
import os

ENV = "HOST2_SPOON_BOWL"
KEEPS_DEG = 45.0          # fine powders slide off a face at 30 to 55 deg (USP <1174>: 31 - 35 good, 46 - 55 poor); a hand has held the rod at 54 deg of lean, the bowl then 36 deg from up
TURNED_DEG = 90.0
RIM_M = 0.010             # over a mouth: within its radius and this much more


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def ours(tu) -> bool:
    return on() and getattr(tu, "verb", None) == "scrape" and not getattr(tu, "error", None) and getattr(tu, "tool", None) is not None


def off_up(R, second_local) -> float:
    """deg between straight up and the side the bowl opens to; R: the tool's rotation (rows)."""
    z = sum(float(R[2][k]) * float(second_local[k]) for k in range(3)) / math.sqrt(sum(float(c) ** 2 for c in second_local))
    return math.degrees(math.acos(max(-1.0, min(1.0, z))))


def bowl_deg(tu) -> float:
    return off_up(tu.inner._tool_pose(tu.name)[1], tu.tool.second_local)


def over_a_mouth(tu) -> bool:
    """Is the spoon's centre over (or in) the mouth of the vessel it was filled from or of the one it is for?"""
    w = tu.tool_now()[1]
    for which in ("draw", "release"):
        ph = tu.phase(min(int(tu.done_strokes), len(tu.plans) - 1), which)
        if ph is not None and math.hypot(float(w[0]) - float(ph.holder.base_w[0]), float(w[1]) - float(ph.holder.base_w[1])) <= float(tu.T.interior(ph.holder.type_id).mouth_r()) + RIM_M:
            return True
    return False


class Way:
    """Sampled from the body's step loop: a loaded spoon whose bowl stands too far from up, away from both vessels, has lost its powder."""

    def __init__(self, tu):
        self.tu, self.worst, self.error = tu, 0.0, None

    def sample(self):
        tu = self.tu
        if not tu.loaded:
            return
        try:
            if over_a_mouth(tu):
                return
            d = bowl_deg(tu)
        except Exception as exc:  # noqa: BLE001 - a step is not ended by its watch
            self.error = f"{type(exc).__name__}: {exc}"[:200]
            return
        self.worst = max(self.worst, d)
        if d > KEEPS_DEG:
            tu.loaded, tu.spilled = False, tu.spilled + 1
            tu.events.append({"event": "carry", "stroke": int(tu.done_strokes) + 1, "ok": False, "check": None, "loaded_before": True,
                              "effect": f"on the way the spoon's bowl opened {d:.0f} deg from straight up (it keeps its powder up to {KEEPS_DEG:.0f}): the load is lost (spilled)"})


def watch(tu):
    return Way(tu) if ours(tu) else None


@contextlib.contextmanager
def tips_out(tu, action):
    """While an actuate runs: a release in the right place with the bowl still up lets nothing fall."""
    keep = None
    if action == "release" and ours(tu) and tu.loaded:
        d = bowl_deg(tu)
        if d < TURNED_DEG:
            keep, tu.loaded = d, False                       # the scene's own rule then says "not loaded: nothing" and counts nothing
    try:
        yield
    finally:
        if keep is not None:
            tu.loaded = True
            if tu.events:
                tu.events[-1].update(loaded_before=True, effect=f"nothing fell: the spoon's bowl opens {keep:.0f} deg from straight up, it empties from {TURNED_DEG:.0f} on; the spoon is still loaded")


def fact() -> str:
    return (f"The spoon keeps its powder on the way between the vessels while its bowl opens at most {KEEPS_DEG:.0f} deg from straight up (more: the spoonful is lost), and lets it fall at 'release' "
            f"when the bowl is turned at least {TURNED_DEG:.0f} deg from straight up (less: nothing falls, it stays loaded). In a vessel's mouth no angle is asked.")
