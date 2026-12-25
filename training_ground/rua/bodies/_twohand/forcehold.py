"""The held push of a press (round 5): while a press holds, the fingertip pushes along the press axis with the force the action
asked for - not with whatever the position drives make of a target that lies inside the pressed face.

BORROWED, used as it is: Isaac Lab's operational-space controller (isaaclab.controllers.operational_space.OperationalSpaceController,
BSD-3-Clause, the installed isaaclab package) in its contact-force mode - target type "wrench_abs", no motion-controlled axis, the
force-controlled axis = z of a task frame laid along the press axis, closed loop on the measured force:
    joint efforts = J^T S_f ( F_des + K_f (F_des - F_measured) )
(its compute(), "closed-loop control with feedforward term").  The efforts are added to the joints' feed-forward effort while the joints'
position targets stay at the pose in which the stroke ended, so the position drives hold the pose and add no push of their own.

OURS (this file): the wrapper below - the task frame from the axis, numpy in / out, and two bounds on the measured force handed to the
controller: (1) it is capped at F_des (1 + 1 / K_f), where the controller's command reaches zero, so that the command never PULLS the
fingertip off the face (a contact cannot pull; the first reading of a stiff contact is an impact several times F_des); (2) a reading
at or below `touch_n` (the fingertip is off the face: it rebounded from the first touch) and a missing reading (the hold's first
step, when the only reading is that impact) count as "no information" - the command is then F_des alone, not F_des (1 + K_f), so the
fingertip comes back to the face gently instead of being driven into it (measured in the H2 Plus check scene: 25 N on the way back
with the full law, see checks/SUMMARY round5); (3) optional, `integral` > 0: the controller's law is proportional only, so a constant
load it does not know of (measured on the G1-D in the lab: a balance key held at 6.6 N for force_n 5, the command at 4.2 N) stays as
an error of that load / (1 + K_f).  The wrapper then moves the DESIRED force it hands to the controller by integral x (F_des -
F_measured) per call (bounded to 0 .. 2 F_des; unchanged while there is no reading), which takes that error out.

numpy at import; torch and isaaclab are imported when a ForceHold is made (the controller does not need the simulator)."""
from __future__ import annotations

import math

import numpy as np


def frame_quat_xyzw(axis) -> list:
    """Quaternion (x, y, z, w) of a frame whose z axis is `axis` (the smallest turn from the world's z)."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    c = np.cross([0.0, 0.0, 1.0], a)
    s, d = float(np.linalg.norm(c)), float(a[2])
    if s < 1e-9:
        return [0.0, 0.0, 0.0, 1.0] if d > 0 else [1.0, 0.0, 0.0, 0.0]
    ang = math.atan2(s, d)
    u = c / s
    return [float(u[0] * math.sin(ang / 2)), float(u[1] * math.sin(ang / 2)), float(u[2] * math.sin(ang / 2)), float(math.cos(ang / 2))]


class ForceHold:
    """force_n along `axis` (unit, the frame the Jacobian is in); gain = K_f of the closed loop (0: open loop, the feed-forward alone);
    touch_n: a measured push at or below this is "not touching" (no feedback from it); integral: share of the force error by which
    the desired force handed to the controller moves per call (0: none)."""

    def __init__(self, axis, force_n: float, gain: float, touch_n: float = 0.0, integral: float = 0.0):
        import torch
        from isaaclab.controllers.operational_space import OperationalSpaceController
        from isaaclab.controllers.operational_space_cfg import OperationalSpaceControllerCfg

        self._t = torch
        self.axis = np.asarray(axis, float) / float(np.linalg.norm(axis))
        self.force_n, self.gain, self.touch_n, self.integral = float(force_n), float(gain), float(touch_n), float(integral)
        self.desired_n = self.force_n                       # what the controller is asked for (= force_n without the integral part)
        cfg = OperationalSpaceControllerCfg(target_types=["wrench_abs"], motion_control_axes_task=[0, 0, 0, 0, 0, 0],
                                            contact_wrench_control_axes_task=[0, 0, 1, 0, 0, 0],
                                            contact_wrench_stiffness_task=[0.0, 0.0, self.gain, 0.0, 0.0, 0.0] if self.gain > 0 else None)
        self.osc = OperationalSpaceController(cfg, num_envs=1, device="cpu")
        self._frame = torch.tensor([[0.0, 0.0, 0.0] + frame_quat_xyzw(self.axis)], dtype=torch.float32)
        self.osc.set_command(torch.tensor([[0.0, 0.0, self.force_n, 0.0, 0.0, 0.0]], dtype=torch.float32), current_task_frame_pose_b=self._frame)
        self.measured_cap_n = self.force_n * (1.0 + 1.0 / self.gain) if self.gain > 0 else float("inf")
        self.commanded_n = self.force_n

    def efforts(self, jac_pos, applied) -> np.ndarray:
        """jac_pos: 3 x n Jacobian of the fingertip point (linear rows); applied: the force (3) the fingertip puts ON the world, same
        frame, or None (no usable reading).  Returns the n joint efforts (N m, or N for a sliding joint) to add as feed-forward."""
        t = self._t
        J = np.zeros((1, 6, np.shape(jac_pos)[1]), np.float32)
        J[0, :3] = jac_pos
        push = None if applied is None else float(np.asarray(applied, float) @ self.axis)
        if push is not None and push <= self.touch_n:
            push = None                                     # off the face
        if push is not None and self.integral > 0:
            self.desired_n = min(max(self.desired_n + self.integral * (self.force_n - push), 0.0), 2.0 * self.force_n)
            self.osc.set_command(t.tensor([[0.0, 0.0, self.desired_n, 0.0, 0.0, 0.0]], dtype=t.float32), current_task_frame_pose_b=self._frame)
            self.measured_cap_n = self.desired_n * (1.0 + 1.0 / self.gain) if self.gain > 0 else float("inf")
        if push is None:
            push = self.desired_n                           # no information: the feed-forward alone
        push = min(push, self.measured_cap_n)
        self.commanded_n = self.desired_n + self.gain * (self.desired_n - push)
        out = self.osc.compute(jacobian_b=t.from_numpy(J), current_ee_force_b=t.tensor(np.array([push * self.axis]), dtype=t.float32))
        return out[0].numpy().astype(float)
