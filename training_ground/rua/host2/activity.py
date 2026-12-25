"""Per-session work selection for the hand and slot bridges.

Keep the simulation clocks, contacts, rule order and writes. Only omit work for
which the current inputs determine the old answer. Nothing here depends on the
name of the robot, the verb or the room.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import hashlib
import math
import os
import struct

import numpy as np

from . import fastpaths_perf6 as _P6


STATS = dict(grid_queries=0, far_reads=0, nearby_reads=0, frames=0, shared_frames=0,
             slot_holds=0, slot_pairs=0, slot_far=0, slot_raw=0, fallbacks=0, compared=0, mismatches=0)
NOTES = []


def report():
    return dict(STATS, notes=list(NOTES))


def _fallback(exc):
    STATS["fallbacks"] += 1
    if len(NOTES) < 5:
        NOTES.append(str(exc)[:160])


def mode():
    from .fastpaths import setting

    if setting("asset_sleep") == "0":
        return "off"
    if os.environ.get("HOST2_FAST_SHADOW") == "1" or setting("asset_sleep") == "shadow":
        return "shadow"
    return "on"


def _check(ok):
    STATS["compared"] += 1
    if not ok:
        STATS["mismatches"] += 1


class CapActivity:
    """Index the last grasp points used by CapHand.idle_update, local to one bridge.

    Every full read updates the index, including the environment step's forced
    reads. A cell has width twice the hand radius. Only the nine surrounding
    cells can contain a point in the original 3D open ball. The original norm
    test still decides at boundaries. Unindexed and held caps stay live.
    """

    def __init__(self, radius, shadow=False):
        self.radius = radius
        self.shadow = shadow
        self.grid = defaultdict(set)
        self.at = None
        self.near = set()
        self.frames = {}
        self.frame_step = None

    def _cell(self, p):
        return math.floor(p[0] / (2 * self.radius)), math.floor(p[1] / (2 * self.radius))

    def moved(self, ch):
        try:
            cell = self._cell(ch._g)
        except (ValueError, OverflowError):
            cell = None
        if ch._cell == cell:
            return
        if ch._cell is not None:
            group = self.grid[ch._cell]
            group.discard(ch)
            if not group:
                del self.grid[ch._cell]
        if cell is not None:
            self.grid[cell].add(ch)
        ch._cell = cell
        self.at = None

    def far(self, ch, n, hands):
        if ch._cell is None or ch.NEAR_M != self.radius:
            return False
        if n != self.at:
            nearby = set()
            for hand in hands:
                p = ch._hand(n, "grasp_w", hand, lambda: np.asarray(ch.ad.grasp_w(ch.bs, hand), float))
                try:
                    x, y = self._cell(p)
                except (ValueError, OverflowError):
                    return False
                for i in (x - 1, x, x + 1):
                    for j in (y - 1, y, y + 1):
                        nearby.update(self.grid.get((i, j), ()))
            self.at, self.near = n, nearby
            STATS["grid_queries"] += 1
        if ch in self.near:
            STATS["nearby_reads"] += 1
            return False
        STATS["far_reads"] += 1
        if self.shadow:
            # Independently evaluate the original predicate and always keep its path.
            for hand in hands:
                d = ch._hand(n, "grasp_w", hand, lambda: np.asarray(ch.ad.grasp_w(ch.bs, hand), float)) - ch._g
                _check(not float(d @ d) < self.radius ** 2)
            return False
        return True

    def orientation(self, ch, n, hand, k, st, R):
        # Share only the pure rotation calculation. Different axes, histories
        # (including switching hands), or any bit of the input give a new entry.
        # Position, velocities, grip and the time of the read remain per cap.
        if n != self.frame_step:
            self.frames.clear()
            self.frame_step = n
        key = (hand, k.tobytes(), R.tobytes(), st["Rlast"].tobytes(), st["R0"].tobytes(),
               struct.pack("d", st["theta"]), st["x0"].tobytes(), st["S0"].tobytes())
        got = self.frames.get(key)
        STATS["frames"] += 1
        if got is not None:
            STATS["shared_frames"] += 1
            if not self.shadow:
                return got[0], got[1].copy()
        else:
            theta, E = ch._orientation(n, hand, k, st, R, fixed_xyz=True)
            self.frames[key] = got = (theta, E.copy())
            if not self.shadow:
                return theta, E
        theta, E = ch._orientation(n, hand, k, st, R)
        _check(struct.pack("d", theta) == struct.pack("d", got[0]) and E.tobytes() == got[1].tobytes())
        return theta, E


# The host's slot shortcut relies on the exact hold and scan predicates of
# the current lab. An unknown build keeps its own path.
@lru_cache(maxsize=8)
def _known(module):
    for file, expected in (
        (module.__file__, "35198fb060b505c83a04d1028c3501a1d7aa576de08164c3074092c852f11d07"),
        (module._RS.__file__, "ce75046a4f8320f18853a4d65542150ec758122d785272c2d82292eeaba39a88"),
    ):
        with open(file, "rb") as fh:
            if hashlib.sha256(fh.read()).hexdigest() != expected:
                return False
    return True


def slot_bridge(sa, original):
    import sys

    m = mode()
    if m == "off":
        return None
    A = sys.modules.get(type(sa).__module__)
    if getattr(A, "SlotAttach", None) is not type(sa) or getattr(original, "__func__", None) is not A.SlotAttach._held:
        return None
    try:
        if not A.SCAN_FAST or not _known(A) or str(sa.env.device) != "cpu" or not sa._objects:
            return None
        return SlotActivity(sa, A, m == "shadow")
    except (AttributeError, TypeError, ValueError, OSError) as exc:
        _fallback(exc)
        return None


class SlotActivity:
    """Schedule expensive slot work only for active item/slot pairs.

    After the existing bit-equality pass, a moving item can still be far from
    this instrument. Compute a conservative box of the slots once per pose
    epoch. A loose item outside the box cannot be captured or written. Pass
    its actual rest flags to the existing counter code. Held, blocked, pinned,
    refused and attached items always take the original path.
    """

    def __init__(self, sa, A, shadow):
        from . import fastpaths

        batch = fastpaths.setting("idle_batch")
        self.use_raw = batch != "0"
        self.check_raw = batch == "shadow" or shadow
        self.sa, self.A, self.shadow = sa, A, shadow
        self.epoch_key = None
        self.enabled = True
        # The anchor offset is base, base-height/2 or base-height (immutable
        # per object, like the build's _scan_static). Use the largest.
        self.offset = 0.
        for name in sa.object_names:
            spec = sa.cfg.objects[name]
            base, height = float(spec.get("base_offset_m", 0)), float(spec.get("height_m", 0))
            if not (math.isfinite(base) and math.isfinite(height)):
                raise ValueError("nonfinite dimensions")
            self.offset = max(self.offset, abs(base), abs(base - height))

    def held(self, original):
        import torch

        sa = self.sa
        rs = sa.__dict__.get("_rest_skip_live")
        if not self.enabled or rs is None or sa._robot is None or sa._ee is None or sa._grip_ids is None:
            return original()
        # Keep the sensor reads (including their order). An open gripper leaves
        # exactly the individual GraspAttach bits. No per-item Torch assignment.
        try:
            t = self.A._t
            if _P6.P6["slot_batch"]["on"]:       # HOST2_SLOT_BATCH: the same two reads, once per physics state
                if _P6.hand_closed(sa, self.A):
                    return original()
            else:
                t(sa._ee.data.target_pos_w)[:, 0, :].to(torch.float32)
                jp = t(sa._robot.data.joint_pos)[:, sa._grip_ids].to(torch.float32).sum(dim=-1)
                if bool((jp < sa.cfg.gripper_closed_m).any()):
                    return original()
            if len(sa._grasp_hold) != rs.N:
                return original()
            # current_held() is a pure read for the parked gripper only.
            if sa.cfg.grasp_hold_only and any(ga is not None and getattr(ga, "_grip_ids", None) is not None for ga in sa._grasp_hold):
                return original()
            empty = torch.zeros_like(sa.held[:, 0])
            cols = [empty if ga is None else (ga.current_held() if sa.cfg.grasp_hold_only else ga.held) for ga in sa._grasp_hold]
            got = torch.stack(cols, dim=1)
            if got.shape != sa.held.shape or got.dtype != torch.bool:
                return original()
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            _fallback(exc)
            self.enabled = False
            return original()
        STATS["slot_holds"] += rs.N
        if self.shadow or rs.shadow:
            want = original()
            _check(torch.equal(want, got))
            return want
        self.A._RS.STATS["hand_tests_skipped"] += rs.N
        return got

    def _box(self, rs):
        import torch

        # Let d be the displacement used by _scan_slots. If it is near,
        # |d| <= across + |along| * |axis|. With |q| <= 1.01, quat_apply
        # stretches a unit vector by < 1.05. Allow 2x for that factor,
        # anchor rotation (including top anchors) and rounding. Never prune
        # malformed or unbounded inputs, even in just one environment.
        if self.epoch_key != (rs, rs.epoch):
            p, q = rs.pose_now
            cap = self.sa._capture
            if not (torch.isfinite(p).all() and (p.abs() < 1e4).all() and
                    (q.square().sum(-1) <= 1.02).all() and (cap >= 0).all() and (cap < 1e3).all()):
                return None
            pad = 2 * self.offset + 3 * (float(cap.max()) + self.A.SCAN_MARGIN_M) + 0.06
            self.bounds = p.amin(dim=1) - pad, p.amax(dim=1) + pad
            self.epoch_key = (rs, rs.epoch)
        return self.bounds

    def schedule(self, held):
        sa = self.sa
        rs = sa.__dict__.get("_rest_skip_live")
        if rs is None or not self.enabled:
            return
        try:
            self._select(rs, held)
        except (AttributeError, IndexError, TypeError, ValueError, RuntimeError) as exc:
            _fallback(exc)
            self.enabled = False

    def _select(self, rs, held):
        import torch

        sa, A = self.sa, self.A
        # The existing plan already skips stationary loose items. Only examine
        # changed rows. With a new slot pose, all previous decisions expire.
        changed = [i for i in range(rs.N) if not rs.same[i] or rs.ep[i] != rs.epoch]
        if not changed:
            return
        box = self._box(rs)
        if box is None:
            return
        skip = (held | (sa.attached >= 0) | (sa._blocked >= 0)).any(dim=0).tolist()
        for entry in sa._seat_refused:
            skip[entry[1]] = True
        ids = [i for i in changed if not skip[i]]
        if not ids:
            return
        # begin() already collected these exact float32 rows from PhysX.
        # The hand bridge only reads state between begin() and schedule().
        raw = sa.__dict__.get("_host2_slot_rows") if self.use_raw else None
        rows = None
        if raw is not None and raw.dtype == np.int32 and raw.shape == (rs.N, 13 * rs.n):
            rows = torch.from_numpy(raw.view(np.float32).reshape(rs.N, rs.n, 13)[ids])
            STATS["slot_raw"] += len(ids)

        def read(indices, items, key, cols):
            if items is not None and not self.check_raw:
                return items[:, :, cols]
            actual = torch.stack([A._t(getattr(rs.objs[i].data, key)) for i in indices]).float()
            if items is not None:
                _check(torch.equal(actual, items[:, :, cols]))
            return actual

        pos = read(ids, rows, "root_link_pos_w", slice(0, 3))
        if A.TOP_OWN_AXIS and "top" in sa._anchor:
            quat = read(ids, rows, "root_link_quat_w", slice(3, 7))
            valid = (quat.square().sum(-1) <= 1.02).all(dim=1)
        else:
            valid = torch.ones(len(ids), dtype=torch.bool)
        lo, hi = box
        outside = ((pos < lo) | (pos > hi)).any(dim=-1).all(dim=1)
        valid &= (pos.abs() < 1e4).all(dim=-1).all(dim=1)
        selected = [j for j, ok in enumerate((valid & outside).tolist()) if ok]
        far = [ids[j] for j in selected]
        STATS["slot_pairs"] += len(ids)
        if not far:
            return
        rest = None
        if A.SURFACE_REST:
            # Keep the same contiguous tensors and Torch norms at the threshold.
            if rows is not None and len(selected) != len(rows):
                rows = rows[selected]
            v = read(far, rows, "root_lin_vel_w", slice(7, 10)).contiguous().norm(dim=-1)
            w = read(far, rows, "root_ang_vel_w", slice(10, 13)).contiguous().norm(dim=-1)
            rest = (v < A.SURFACE_REST_V_M_S) & (w < A.SURFACE_REST_W_RAD_S)
        STATS["slot_far"] += len(far)
        if self.shadow and not rs.shadow:
            # The host's independent shadow mode leaves the build untouched.
            for j, i in enumerate(far):
                d = rs.objs[i].data
                pos_i = A._t(d.root_link_pos_w).float()
                quat_i = A._t(d.root_link_quat_w).float()
                ks = sa._scan_slots(i, sa.cfg.objects[sa.object_names[i]], pos_i, quat_i, ~held[:, i])
                ok = not ks
                if rest is not None:
                    v0 = A._t(d.root_lin_vel_w).float().norm(dim=-1)
                    w0 = A._t(d.root_ang_vel_w).float().norm(dim=-1)
                    ok &= torch.equal(rest[j], (v0 < A.SURFACE_REST_V_M_S) & (w0 < A.SURFACE_REST_W_RAD_S))
                _check(ok)
            return
        # _held has finished. The only consumer of same[] left in this step
        # is rest_skip.plan. Its existing proof mode verifies every prediction
        # against the full rule, including writes to _rest_n. begin() refreshes
        # every same[] entry on the next step.
        if rest is not None:
            rs.rver += 1
        for j, i in enumerate(far):
            rs.same[i] = rs.lf[i] = True
            rs.ep[i] = rs.epoch
            if rest is not None:
                rs.R[i] = rest[j]
