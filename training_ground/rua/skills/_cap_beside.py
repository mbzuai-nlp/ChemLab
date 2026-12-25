"""HOST2_CAP_BESIDE=1, default 0: the [target] line of an uncap whose loose cap is in a hand says from where on cap and container stand beside each other, and how far apart they are now.
Records of run4 (rounds 30 to 61, its exam) and run5 (1 to 10): 1,352 moves that lowered a held cap: goal nearer to the container's axis than the two half widths together: 212 of 316 met that same
container; 0 to 25 mm further 90 of 247; 25 to 60 mm 39 of 259; further 8 of 530.  The line named neither the axis nor that distance.  A fact of the two bodies; no place is named.
Seen from above, measured: the cap's middle against the container's axis, half the cap's width + half the container's.  Nothing is said of a container that leans or lies, or of a width the lab has not."""
import math
import os

LEAN_MOST = 20.0         # deg: beyond this "beside" is not the distance from an upright axis


def on() -> bool:
    return os.environ.get("HOST2_CAP_BESIDE", "0") == "1"


def of(it) -> dict | None:
    """it: _facts.item of the container.  {"need_mm", "now_mm", "cap_mm", "body_mm"} (widths across), or None"""
    c = it.get("cap")
    if not c or not float(it.get("r") or 0.0) > 0.0 or not float(c.get("r") or 0.0) > 0.0 or float(it.get("tilt") or 0.0) > LEAN_MOST:
        return None
    now = math.hypot(float(c["c"][0]) - float(it["top"][0]), float(c["c"][1]) - float(it["top"][1]))
    return {"need_mm": 1e3 * (float(it["r"]) + float(c["r"])), "now_mm": 1e3 * now, "cap_mm": 2e3 * float(c["r"]), "body_mm": 2e3 * float(it["r"])}


def text(d) -> str:
    b = d.get("beside")
    if not b or not d.get("hand") or d.get("on"):
        return ""
    return (f"; seen from above its centre is {b['now_mm']:.0f} mm from the axis of {d['name']}: from {b['need_mm']:.0f} mm on the two stand beside each other "
            f"(half of {b['cap_mm']:.0f} mm + half of {b['body_mm']:.0f} mm; the fingers round the cap not counted)")
