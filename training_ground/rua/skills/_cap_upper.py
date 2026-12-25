"""HOST2_CAP_UPPER_END=1 (default 0; the simulator reads it): a loose cap that lies open side up has its own top underneath.

A recap's lines about the loose cap took that end for its highest point: "The way in from the front, straight along x to the loose cap (y -0.39, z 0.90): in the way itself a fixed part of the room", where 0.900 is the
bench it lies on and the cap reaches to 0.927; and "60 mm beside its middle stands a fixed part of the room, as high as its top or higher", the same bench.  Of the 186 first messages of a recap read
here (run6) 8 begin with a cap that lies so; 7 of them had the way at the wrong end.  Measured places only."""
from __future__ import annotations

import os

import numpy as np

ENV = "HOST2_CAP_UPPER_END"


def ends(c) -> tuple:
    """(the cap's end that is higher now, the direction from its other end to it), env frame."""
    if os.environ.get(ENV, "0") == "1" and float(c["hi"][2]) < float(c["lo"][2]):
        return c["lo"], -np.asarray(c["axis"], float)
    return c["hi"], c["axis"]
