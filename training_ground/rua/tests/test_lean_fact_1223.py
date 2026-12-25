"""a load's place in the scrape's facts lies on the axis of the vessel as it stands (HOST2_LEAN_FACT), where the lab's own check wants the spoon."""
from rua import where as WH
import importlib.util
import math
import os
import sys
import types

import numpy as np
import pytest

from rua.skills import _facts as F
from rua.skills.scrape import facts as SF

LAB = f"{WH.SNAPSHOT}/matterix_root/source/matterix_tasks/matterix_tasks/chemlab_embodied"
TOL = {"scoop": (-0.004, 0.012), "tip": (-0.008, 0.020)}                 # skills_tools.WORK_TOL


class Inside:                                                              # tools.Interior of a cell with a 17 mm mouth (r_in the same all the way)
    def __init__(self, floor=0.010, top=0.308, r=0.0083, box=None):
        self.floor, self.top, self.r, self.box = floor, top, r, box

    def r_in(self, z):
        return self.r if self.floor <= z <= self.top + 1e-9 else 0.0

    def mouth_r(self):
        return self.r


def quat(deg, way):
    """xyzw of a lean of deg towards the heading way (deg)."""
    a, w = 0.5 * math.radians(deg), math.radians(way + 90.0)
    return [math.sin(a) * math.cos(w), math.sin(a) * math.sin(w), 0.0, math.cos(a)]


def places(monkeypatch, on, deg, way=200.0, box=None, b_off=0.02, solid=0.09):
    monkeypatch.setenv("HOST2_LEAN_FACT", on)
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    q = quat(deg, way)
    pose = (np.array([0.745, 0.013, 0.908 + b_off]), q)
    pkg = types.ModuleType("matterix_tasks.chemlab_embodied")
    pkg.crosswalk = types.SimpleNamespace(asset_spec=lambda a: {"base_offset_m": b_off})
    pkg.skills_tools = types.SimpleNamespace(WORK_TOL=TOL)
    monkeypatch.setitem(sys.modules, "matterix_tasks", types.ModuleType("matterix_tasks"))
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied", pkg)
    hold = types.SimpleNamespace(cid="cell", type_id="cell", base_w=(0.745, 0.013, 0.908))
    ph = lambda n, z=None: types.SimpleNamespace(name=n, holder=hold, level_z=z)  # noqa: E731
    tu = types.SimpleNamespace(plans=[types.SimpleNamespace(phases=[ph("scoop", 0.908 + solid), ph("tip")])], T=types.SimpleNamespace(interior=lambda t: Inside(box=box)),
                               tool=types.SimpleNamespace(spec={"spoon_half_len_m": 0.004}))
    inner = types.SimpleNamespace(scene=types.SimpleNamespace(containers={"cell": "cell"}, assets={"cell": "x"}), pose=lambda n: pose)
    return SF._places(types.SimpleNamespace(inner=inner), tu, F), pose, b_off


def R_of(q):
    from rua.isaac import observe as OB

    return np.asarray(OB.qmat(q))


def test_the_named_place_is_the_mouth_of_a_cell_that_leans(monkeypatch):
    (draw, rel), (p, q), b_off = places(monkeypatch, "1", 2.0)
    R = R_of(q)
    foot = p - b_off * R[:, 2]
    rim = foot + 0.308 * R[:, 2]
    assert abs(rel["rim"] - rim[2]) < 1e-9 and 10.0 < rel["rim_off_mm"] < 11.5 and abs(rel["lean_deg"] - 2.0) < 1e-6
    for z in (rel["z0"], 0.5 * (rel["z0"] + rel["z1"]), rel["z1"]):                         # over the whole band the named xy lies inside the window, in the vessel's own frame
        lc = R.T @ (np.array([rel["x"], rel["y"], z]) - foot)
        assert math.hypot(lc[0], lc[1]) < 0.001 and -0.0081 <= 0.308 - lc[2] <= 0.0201
    s = SF._place_line(rel, 1, "the spoon's centre")
    assert f"x {rel['x']:.3f}, y {rel['y']:.3f}" in s and s.endswith("It leans 2.0 deg: the middle of its rim is 11 mm beside its foot.")
    lc = R.T @ (draw["c"] - foot)                                                          # the draw: both of the lab's tests hold everywhere in the named radius
    near = np.array([foot[0] + 0.0, foot[1], 0.0])[:2]
    for a in np.linspace(0, 2 * math.pi, 24, endpoint=False):
        w = draw["c"] + 0.98e-3 * draw["r_mm"] * np.array([math.cos(a), math.sin(a), 0.0])
        own = R.T @ (w - foot)
        assert math.hypot(own[0], own[1]) < 0.0083 and math.dist(w[:2], p[:2]) < 0.0083, (lc, near)


def test_off_nothing_changes_and_an_upright_vessel_reads_as_before(monkeypatch):
    old, _, _ = places(monkeypatch, "0", 2.0)
    assert [(round(w["x"], 6), round(w["y"], 6)) for w in old] == [(0.745, 0.013)] * 2 and all("lean_deg" not in w for w in old)
    assert "leans" not in SF._place_line(old[1], 1, "the spoon's centre")
    up_off, _, _ = places(monkeypatch, "0", 0.0)
    up_on, _, _ = places(monkeypatch, "1", 0.0)
    assert [SF._place_line(w, 1, "the spoon's centre") for w in up_off] == [SF._place_line(w, 1, "the spoon's centre") for w in up_on]


def test_a_small_lean_moves_the_place_and_is_not_said(monkeypatch):
    (_d, rel), _, _ = places(monkeypatch, "1", 0.9)
    assert math.dist((rel["x"], rel["y"]), (0.745, 0.013)) > 0.004 and "leans" not in SF._place_line(rel, 1, "the spoon's centre")


def test_a_boat_is_measured_from_its_foot(monkeypatch):
    (_d, rel), _, _ = places(monkeypatch, "1", 2.0, box=(0.042, 0.007))
    assert (round(rel["x"], 6), round(rel["y"], 6)) == (0.745, 0.013) and "lean_deg" not in rel


@pytest.mark.skipif(not os.path.isdir(LAB), reason="the lab's code is not here")
@pytest.mark.parametrize("deg", [0.0, 0.5, 2.0, 4.6])
def test_the_labs_own_check_says_inside_at_the_named_place(monkeypatch, deg):
    """bet2_recv._inside_frame itself (the check of a release), cut loose from its package: the pose of a tool whose spoon is at the named place."""
    (_d, rel), (p, q), b_off = places(monkeypatch, "1", deg)
    T = types.SimpleNamespace(interior=lambda t: Inside(), quat_mat=lambda q: tuple(map(tuple, R_of(q))), add=lambda a, b: tuple(x + y for x, y in zip(a, b)),
                              sub=lambda a, b: tuple(x - y for x, y in zip(a, b)), mat_vec=lambda R, v: tuple(sum(R[i][j] * v[j] for j in range(3)) for i in range(3)))
    pkg = types.ModuleType("lab_lean_x")
    pkg.__path__, pkg.tools = [LAB], T
    monkeypatch.setitem(sys.modules, "lab_lean_x", pkg)
    monkeypatch.setitem(sys.modules, "lab_lean_x.tools", T)
    spec = importlib.util.spec_from_file_location("lab_lean_x.bet2_recv", os.path.join(LAB, "bet2_recv.py"))
    B = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "lab_lean_x.bet2_recv", B)
    spec.loader.exec_module(B)
    m = types.SimpleNamespace(WORK_TOL=TOL, SK=types.SimpleNamespace(X=types.SimpleNamespace(asset_spec=lambda a: {"base_offset_m": b_off})))

    def inside(xyz):
        me = types.SimpleNamespace(scene=types.SimpleNamespace(assets={"cell": "x"}), pose=lambda n: (xyz, [0.0, 0.0, 0.0, 1.0]) if n == "tool" else (p, q))
        return B._inside_frame(me, "cell", "tool", types.SimpleNamespace(work_local=(0.0, 0.0, 0.0)), types.SimpleNamespace(name="tip", holder=types.SimpleNamespace(type_id="cell")), m)["inside"]

    assert inside([rel["x"], rel["y"], 0.5 * (rel["z0"] + rel["z1"])]) and inside([rel["x"], rel["y"], rel["z1"] - 0.0002]) and inside([rel["x"], rel["y"], rel["z0"] + 0.0002])
    if deg == 4.6:                                                                         # and over the foot, as the text said before, it says no
        assert not inside([0.745, 0.013, rel["z1"] - 0.0015])
