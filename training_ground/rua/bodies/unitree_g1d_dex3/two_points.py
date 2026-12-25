"""counted by an earlier check: HOST2_TWO_POINTS=1 (default 0; read in the simulator by skills/_two_points.py: a pour whose vessel is held in tip or nip).

359 pouring turns of 15 deg and more of run5 and run6; "turned": 10 deg or more in the fingers; by the weight's moment about the line between the two finger ends.
tip under 14 mN m 15 of 238, from 14 on 13 of 33; nip under 8 mN m 2 of 57, from 8 on 18 of 31.  A 2 mL vial has 0.4, a crucible 4.4, a full 15 mL tube 9.8, the 50 mL flask 33 to 42.
The counts of tip are of a tip that presses with 5 N: with HOST2_TIP_FIRM=1 (more on things 16 mm and wider) they are not said."""
import os

COUNTS = {"tip": ("48 g x 30 mm", "15 of 238", "13 of 33"), "nip": ("27 g x 30 mm", "2 of 57", "18 of 31")}


def on() -> bool:
    return os.environ.get("HOST2_TWO_POINTS", "0") == "1"


def words(shape) -> str:
    """What is so of a vessel held in this shape, with the counts where they are of today's hand; "" for a shape that touches at more than two points."""
    from . import tip_firm as TF
    if shape not in COUNTS:
        return ""
    lim, under, over = COUNTS[shape]
    return (f"{shape} touches it at two points, the ends of thumb and index finger: leaned, it can turn about the line between them." + ("" if shape == "tip" and TF.on() else
            f" In earlier pours of this hand a vessel in {shape} turned so by 10 deg or more {under} times while its weight times the distance of its middle of mass from the hold was under {lim}, {over} times over it."))
