"""HOST2_SNAP_DELTA - the per-container snapshot reuse gives the lab snapshot's entries exactly, on a scripted
scene whose where() reads other containers the way the build's does (carriers within 0.08 m and lower), with moves, a carry onto
another container, a hold, a text-world location change, a new target in the cache and a slot table change."""
from __future__ import annotations

import math

import numpy as np
import pytest


class _Arr:
    def __init__(self, a):
        self.a = np.asarray(a, np.float32)

    def numpy(self):
        return self.a

    def __getitem__(self, k):
        return float(self.a[k])


class _Loc:
    def __init__(self, loc):
        self.location = loc


class _Scene:
    def __init__(self, names):
        self.containers = {f"c_{n}": n for n in names}
        self._target_cache = {"a": 1}
        self.current_locs = {}
        self.needle_box_pins = {}


class _Env:
    class _Sc:
        articulations = {}

        def keys(self):
            return []

    def __init__(self):
        self.scene = self._Sc()


class _World:
    def __init__(self, names):
        self.containers = {f"c_{n}": _Loc({"place": "bench", "position": n}) for n in names}
        self.places = {"bench": {}}


class FakeInner:
    """where(): nearest of a few fixed places + the names of the containers it stands on (within 0.08 m, lower) + the text world's
    location of its own entry + the size of the target cache: every input kind the key has to see."""

    def __init__(self, n=12):
        self.names = [f"o{i}" for i in range(n)]
        self.handled = list(self.names)
        self.P = {nm: [0.3 * i, 0.0, 1.0] for i, nm in enumerate(self.names)}
        self.Q = {nm: [0.0, 0.0, 0.0, 1.0] for nm in self.names}
        self.hold = None
        self.scene = _Scene(self.names)
        self.env = _Env()
        self.world = _World(self.names)
        self.calls = 0

    def pose(self, n):
        return _Arr(self.P[n]), _Arr(self.Q[n])

    def held(self, n):
        return n == self.hold

    @staticmethod
    def tilt_deg(q):
        x, y, z, w = (float(c) for c in q)
        return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))))

    def where(self, n):
        self.calls += 1
        if self.held(n):
            return {"robot": "gripper"}, "in the robot gripper", {}
        p = self.P[n]
        on = sorted(o for o in self.names if o != n and not self.held(o) and math.dist(p[:2], self.P[o][:2]) <= 0.08 and self.P[o][2] < p[2])
        cid = f"c_{n}"
        loc = {"pad": round(p[0] / 0.3), "on": on, "text": self.world.containers[cid].location["position"], "cache": len(self.scene._target_cache)}
        return loc, f"pad {loc['pad']}", {"pos": [round(c, 4) for c in p]}


@pytest.fixture()
def delta(monkeypatch):
    from rua.host2 import fastpaths_perf6 as F6
    from rua.host2 import scene as SC
    from rua.isaac import checks as CH

    monkeypatch.setattr(SC, "semantics_of", lambda env, cls: [])
    monkeypatch.setattr(CH, "sync_part", lambda: None)
    lab = CH.snapshot
    while getattr(lab, "_h4_orig", None) is not None:      # the lab's own snapshot under any host memo another test put on
        lab = lab._h4_orig
    monkeypatch.setattr(CH, "snapshot", lab)
    monkeypatch.setitem(F6.P6["snap_delta"], "on", False)
    for k in list(F6.P6["snap_delta"]):
        if isinstance(F6.P6["snap_delta"][k], (int, float)) and not isinstance(F6.P6["snap_delta"][k], bool):
            F6.P6["snap_delta"][k] = 0
    F6.P6["first_mismatch"] = None
    yield F6, CH, lab
    F6.uninstall_snapshot_delta()


def _script(inner):
    """(what changes, before each snapshot)."""
    def mv(n, dx=0.0, dz=0.0):
        def f():
            inner.P[n] = [inner.P[n][0] + dx, inner.P[n][1], inner.P[n][2] + dz]
        return f

    def carry(n, onto):
        def f():
            inner.P[n] = [inner.P[onto][0] + 0.01, inner.P[onto][1], inner.P[onto][2] + 0.1]
        return f

    def hold(n):
        def f():
            inner.hold = n
        return f

    def text(n, v):
        def f():
            inner.world.containers[f"c_{n}"].location = {"place": "bench", "position": v}
        return f

    def cache():
        inner.scene._target_cache["b"] = 2

    nothing = lambda: None  # noqa: E731
    return [nothing, nothing, mv("o3", dx=1e-7), nothing, carry("o5", "o6"), nothing, mv("o6", dx=0.02), hold("o2"), hold(None),
            text("o7", "z"), cache, nothing, mv("o6", dx=0.3), mv("o9", dz=-0.5), nothing]


def _run(snap, inner, skips):
    out = []
    for k, f in enumerate(_script(inner)):
        f()
        skip = skips[k % len(skips)]
        out.append(snap(inner, skip=skip, track=(k % 2 == 0)))
    return out


def test_delta_equals_lab(delta):
    F6, CH, lab = delta
    ref = _run(lab, FakeInner(), [(), ("o1",), ("o4", "o5")])
    F6.P6["snap_delta"]["on"] = False
    r = F6.install_snapshot_delta()
    assert r["snap_delta"] in ("on", "shadow")
    inner = FakeInner()
    got = _run(CH.snapshot, inner, [(), ("o1",), ("o4", "o5")])
    assert got == ref
    S = F6.P6["snap_delta"]
    assert S["kept"] > 0 and S["fresh"] > 0
    assert S["g_changed"] >= 3          # hold on, hold off, text world, cache
    # fewer where() calls than the lab's
    lab_inner = FakeInner()
    _run(lab, lab_inner, [(), ("o1",), ("o4", "o5")])
    assert inner.calls < lab_inner.calls


def test_delta_shadow_counts(delta, monkeypatch):
    F6, CH, lab = delta
    monkeypatch.setenv("HOST2_SNAP_SHADOW", "1")
    F6.install_snapshot_delta()
    ref = _run(lab, FakeInner(), [()])
    got = _run(CH.snapshot, FakeInner(), [()])
    assert got == ref
    S = F6.P6["snap_delta"]
    assert S["compared"] > 0 and S["mismatches"] == 0


def test_delta_sees_a_forged_entry(delta, monkeypatch):
    F6, CH, lab = delta
    monkeypatch.setenv("HOST2_SNAP_SHADOW", "1")
    F6.install_snapshot_delta()
    inner = FakeInner()
    CH.snapshot(inner)
    inner.__dict__["_p6_snap"]["ent"]["o4"] = {"loc": None, "text": "forged", "tilt_deg": 0.0, "pos": [0, 0, 0]}
    CH.snapshot(inner)
    assert F6.P6["snap_delta"]["mismatches"] == 1


def test_setting_default_off_and_exported():
    from pathlib import Path

    from rua.host2 import fastpaths as FP

    assert FP.SETTINGS["snap_delta"][:3] == ("HOST2_SNAP_DELTA", "0", "0")
    root = Path(__file__).resolve().parents[2]
    assert "HOST2_SNAP_DELTA" in (root / "rua/host2/env_host2.sh").read_text()
    assert "HOST2_SNAP_DELTA" in (root / "rua/host2/SPEED.md").read_text()


def test_perf6_names_no_robot():
    from pathlib import Path

    words = ("unitree", "g1d", "g1_d", "g1-d", "h2plus", "h2_plus", "h2 plus", "dex3", "franka", "panda")
    text = (Path(__file__).resolve().parents[2] / "rua/host2/fastpaths_perf6.py").read_text().lower()
    assert not [w for w in words if w in text]
