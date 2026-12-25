"""HOST2_TOOL_RACK: the station's tool rack.  Pure checks of rua/host2/tool_rack.py: off by default, the holes it adds, their distances."""
import itertools
import json
import math
import os
from pathlib import Path

import pytest

from rua.host2 import tool_rack as TK

REPO = Path(__file__).resolve().parents[2]


def row():
    """the library's row of the rack as the build has it (columns 1, 3, 5, 7 of the three rows)"""
    px, py = 0.03427, 0.03263
    return {"seats": {f"{r}{c}": {"pos": [round((c - 4) * px, 5), y, 0.003], "rot": [0.0, 0.0, 0.0, 1.0], "fits": ["tube_30mm"], "item_yaw_deg": 0.0}
                      for r, y in (("A", -py), ("B", 0.0), ("C", py)) for c in (1, 3, 5, 7)}}


def test_off_unless_one(monkeypatch):
    monkeypatch.delenv(TK.ENV, raising=False)
    assert not TK.on()
    monkeypatch.setenv(TK.ENV, "0")
    assert not TK.on()
    monkeypatch.setenv(TK.ENV, "1")
    assert TK.on()


def test_the_holes_go_into_the_racks_row_once_and_nowhere_else():
    ix = {TK.RACK: row(), TK.OLD: {"seats": {"4": {"pos": [-0.009, -0.045, 0.003]}}}}
    old = json.dumps(ix[TK.OLD])
    assert TK.into(ix) and not TK.into(ix)
    s = ix[TK.RACK]["seats"]
    assert set(TK.HOLES) <= set(s) and len(s) == 12 + len(TK.HOLES)
    assert json.dumps(ix[TK.OLD]) == old                       # the old rack's row is not touched
    assert s["4"]["pos"] == [0.0, 0.03263, 0.003]              # the spatula: the middle hole of the row nearest the robot
    assert s["A1"]["pos"] == [-0.10281, -0.03263, 0.003]       # the library's own holes stay


def test_another_rack_or_grid_changes_nothing():
    assert TK.grid(None) is None and TK.grid({"seats": {}}) is None
    r = row()
    r["seats"]["A7"]["pos"][0] = 0.5                           # not the grid this was made for
    assert TK.grid(r) is None and not TK.into({TK.RACK: r})
    assert not TK.into({TK.OLD: row()})


def test_the_scrape_tools_stand_every_third_hole_and_nothing_nearer_than_65_mm():
    g = TK.grid(row())
    at = {k: TK.hole(g, *TK.HOLES[k])[:2] for k in ("8", "4", "1", "14", "44")}
    at["spoon"] = TK.hole(g, *TK.SPOON)[:2]
    d = {(a, b): math.dist(at[a], at[b]) for a, b in itertools.combinations(at, 2)}
    assert min(d.values()) > 0.065
    front = sorted(at[k][0] for k in ("8", "4", "spoon"))
    assert all(at[k][1] == pytest.approx(0.03263) for k in ("8", "4", "spoon"))                 # micro spatula, spatula, spoon: the row nearest the robot
    assert front[1] - front[0] == pytest.approx(0.10281, abs=1e-4) and front[2] - front[1] == pytest.approx(0.10281, abs=1e-4)
    assert all(abs(c) <= 0.10281 + 1e-6 for c, _y in at.values())                                # every hole is one of the rack's 21
    for k, (c, r) in {**TK.HOLES, "spoon": TK.SPOON}.items():
        assert 1 <= c <= TK.COLS and r in (-1, 0, 1), k
    assert len({v for v in TK.HOLES.values()} | {TK.SPOON}) == len(TK.HOLES) + 1                  # no two tools in one hole


def test_scene_asks_the_switch_before_it_changes_a_number():
    s = (REPO / "rua" / "host2" / "scene.py").read_text()
    i = s.index("tool_rack as _TK")
    assert "if _TK.on() or _TK.alone():" in s[i:i + 120] and "_TK.index()" in s[i:i + 700]
    assert f"{TK.ENV}=${{{TK.ENV}:-0}}" in (REPO / "rua" / "rl_lab" / "host_up.sh").read_text() or os.environ.get("RACK7_TREE") == "1"


# ---------------------------------------------------------------------------------------------- the longer rack's place on a room's bench
np = pytest.importorskip("numpy")
ALONG, ACROSS, C = np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([2.0, 5.0, 0.9])


def test_a_free_foot_stays_and_a_blocked_end_slides_the_least_way():
    assert TK.slide(lambda p: True, [], [], C, ALONG, ACROSS) == 0.0
    wall = 5.0 + TK.FOOT_M[0] / 2 - 0.040                       # something 40 mm inside the foot's + end
    s = TK.slide(lambda p: p[1] < wall, [], [], C, ALONG, ACROSS)
    assert s == pytest.approx(-0.05) and all(p[1] < wall for p in TK.foot_points(C + s * ALONG, ALONG, ACROSS))
    assert TK.slide(lambda p: False, [], [], C, ALONG, ACROSS) is None


def test_no_pad_lies_under_the_rack():
    pad = np.array([2.0, 5.0 + TK.FOOT_M[0] / 2 + 0.030, 0.9])   # a pad's middle 30 mm beyond the foot's + end: its 150 mm square reaches under it
    assert TK.pad_under(C, ALONG, ACROSS, pad)
    s = TK.slide(lambda p: True, [pad], [], C, ALONG, ACROSS)
    assert s == pytest.approx(-0.05) and not TK.pad_under(C + s * ALONG, ALONG, ACROSS, pad)
    corner = np.array([2.0 + TK.FOOT_M[1] / 2 + 0.048, 5.0 - TK.FOOT_M[0] / 2 - 0.064, 0.9])      # lab 5's storage bench: 80 mm from the foot on the diagonal, its corner 11 x 27 mm under the rack
    assert TK.pad_under(C, ALONG, ACROSS, corner) and TK.slide(lambda p: True, [corner], [], C, ALONG, ACROSS) == pytest.approx(0.02)
    assert not TK.pad_under(C, ALONG, ACROSS, np.array([2.0, 5.0 + TK.FOOT_M[0] / 2 + 0.081, 0.9]))


def test_fit_moves_the_rack_and_what_stands_in_it_but_not_the_pipette_stand():
    class Tz:
        R = np.eye(3)

        @staticmethod
        def p(v):
            return tuple(float(c) for c in v)

    group = {"tool_rack_bench": (2.0, 5.0, 0.9), "tool_stand_bench": (2.24, 5.0, 0.9), "tool_spatula_bench": (1.97, 5.0, 0.91), "tool_pipette_bench": (2.16, 5.0, 1.1)}
    poses = {"tool_rack_bench": {"asset": TK.RACK}, "tool_spatula_bench": {"on": "tool_rack_bench:4"}, "tool_stand_bench": {"on": "bench_bench"}, "tool_pipette_bench": {"on": "tool_stand_bench"}}
    wall = 5.0 + TK.FOOT_M[0] / 2 - 0.040
    r = TK.fit(lambda p: p[1] < wall, [], [], group, poses, Tz, np.zeros(3))
    assert sorted(r["keys"]) == ["tool_rack_bench", "tool_spatula_bench"] and r["mm"] == -50 and r["shift"] == pytest.approx([0.0, -0.05, 0.0])
    assert TK.fit(lambda p: True, [], [], group, poses, Tz, np.zeros(3))["keys"] == []                      # free where it is: nothing moves
    assert TK.fit(lambda p: True, [], [], group, dict(poses, tool_rack_bench={"asset": TK.OLD}), Tz, np.zeros(3)) is None      # the old rack: not this module's


def test_a_tasks_own_vial_beside_the_rack_is_not_a_pad_and_a_spot_on_a_shelf_does_not_count():
    vial = np.array([2.0 + TK.FOOT_M[1] / 2 + 0.068, 5.0 + TK.FOOT_M[0] / 2 + 0.052, 0.9])      # lab 4's characterization bench: 86 mm from the foot's corner
    assert TK.slide(lambda p: True, [], [vial], C, ALONG, ACROSS) == 0.0 and TK.slide(lambda p: True, [vial], [], C, ALONG, ACROSS) != 0.0
    near = np.array([2.0, 5.0 + TK.FOOT_M[0] / 2 + 0.021, 0.9])                                 # 21 mm from the foot's end: too near
    assert TK.slide(lambda p: True, [], [near], C, ALONG, ACROSS) == pytest.approx(-0.02)

    class Tz:
        R = np.eye(3)

        @staticmethod
        def p(v):
            return tuple(float(c) for c in v)

    group, poses = {"tool_rack_bench": (2.0, 5.0, 0.9)}, {"tool_rack_bench": {"asset": TK.RACK}}
    shelf = np.array([2.0, 5.0, 1.45])                                                          # a bottle's place on the shelf over the bench
    assert TK.fit(lambda p: True, [shelf], [shelf], group, poses, Tz, np.zeros(3))["mm"] == 0
    assert TK.fit(lambda p: True, [], [near], group, poses, Tz, np.zeros(3))["mm"] == -20 and TK.SLID["tool_rack_bench"]["at_0"]["spots_near"] == [[2.0, 5.144, 0.9]]
