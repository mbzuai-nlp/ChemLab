"""poses.py - runs INSIDE the simulator: where every exported rigid body is now (PhysX's own pose, not the stage's), as x y z qx qy
qz qw rows in the export's body order; a body PhysX does not know keeps its stage pose."""
from __future__ import annotations

import numpy as np

_PX = None


def read(bodies, pose0):
    global _PX
    if _PX is None:
        import omni.physx
        _PX = omni.physx.get_physx_interface()
    out = np.array(pose0, np.float32, copy=True)
    missing = 0
    for i, p in enumerate(bodies):
        r = _PX.get_rigidbody_transformation(p)
        if r and r.get("ret_val"):
            out[i, :3] = tuple(r["position"])
            out[i, 3:] = tuple(r["rotation"])
        else:
            missing += 1
    return out, missing
