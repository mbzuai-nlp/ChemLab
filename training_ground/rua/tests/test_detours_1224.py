"""HOST2_PHI_PLACE, _PIPETTE, _SCRAPE, _UNCAP, _SWIRL and HOST2_RECAP_TOP_UP=2: detours a step needs, and states nobody finished from; every one default 0, every one a value of the state alone."""
import importlib
import math
from types import SimpleNamespace as NS

import pytest

from rua.skills import _reward as RW
from rua.skills.pipette import reward as PR
from rua.skills.place import reward as PL
from rua.skills.recap import reward as RC
from rua.tests.test_rl_reward_1222 import BOTTLE, MISS, Inner, bottle, boxes, claw, run  # noqa: F401 (boxes: the fixture of the made-up scene)

SW = ("HOST2_PHI_PLACE", "HOST2_PHI_PIPETTE", "HOST2_PHI_SCRAPE", "HOST2_PHI_UNCAP", "HOST2_PHI_SWIRL", "HOST2_RECAP_TOP_UP")


@pytest.fixture(autouse=True)
def off(monkeypatch):
    for k in SW:
        monkeypatch.delenv(k, raising=False)


# ---------------------------------------------------------------- place
def placing(monkeypatch, seat=True, start=(0.0, 0.0, 0.2)):
    monkeypatch.setattr(PL, "seat_at", lambda *a: {"across": 0.005, "along": 0.01, "off": 0.0} if seat else None)
    to, mem = {"at": [0.0, 0.6, 0.9]}, {}

    def f(at, held=True, r=MISS, **ctx):
        by = [a - b for a, b in zip([0.0 + at[0], 0.6 + at[1], 0.9 + at[2]], BOTTLE[1][0])]
        return run("place", bottle(by=by), [claw([at[0], 0.6 + at[1], 0.95 + at[2]], holding="bottle" if held else None)], r, mem, container="bottle", plan={"to": to}, **ctx)["phi"]
    f(start)
    return f


def test_a_seat_is_come_into_from_above(monkeypatch):
    low, high, over, down = (0.024, 0.0, 0.013), (0.024, 0.0, 0.045), (0.0, 0.0, 0.045), (0.0, 0.0, 0.012)
    f = placing(monkeypatch, start=(0.25, 0.0, 0.1))
    assert f(high) < f(low)                                                          # as it was: lifting it out from beside the hole costs
    monkeypatch.setenv("HOST2_PHI_PLACE", "1")
    f = placing(monkeypatch, start=(0.25, 0.0, 0.1))
    assert f(low) < f(high) < f(over) < f(down)
    f = placing(monkeypatch, seat=False, start=(0.25, 0.0, 0.1))
    new = [f(x) for x in (low, high, over)]
    monkeypatch.setenv("HOST2_PHI_PLACE", "0")
    f = placing(monkeypatch, seat=False, start=(0.25, 0.0, 0.1))
    assert new == [f(x) for x in (low, high, over)]                                  # a pad, a pan, a rack: untouched


def test_a_thing_let_fall_onto_its_place_is_worth_taking_up_again(monkeypatch):
    fell, owed = dict(MISS, code="DROPPED", fell_mm=60), {"bottle": {"owed": (60, [0, 0, 0])}}
    f = placing(monkeypatch, seat=False, start=(0.3, 0.0, 0.2))
    assert f((0, 0, 0), False, fell) == pytest.approx(0.9)
    monkeypatch.setenv("HOST2_PHI_PLACE", "1")
    f = placing(monkeypatch, seat=False, start=(0.3, 0.0, 0.2))
    way = [f((0, 0, 0), False, fell), f((0, 0, 0), True, MISS, let_fall=owed), f((0, 0, 0.03), True), f((0, 0, 0.004), True), f((0, 0, 0), False)]
    assert way[0] <= 0.5 and all(a <= b + 1e-9 for a, b in zip(way, way[1:])) and way[-1] == pytest.approx(0.9)      # never down on the way to the end that counts


# ---------------------------------------------------------------- pipette, scrape
def tool(cls):
    mem, vial = {}, NS(cid="none", type_id="vial", base_w=(0.0, 0.0, 0.0), part=None)
    inn = NS(top=0.03, mouth_r=lambda: 0.004, r_in=lambda z: 0.006 if z <= 0.03 else 0.007)
    ph = lambda W: NS(W=W, holder=NS(**{**vars(vial), "base_w": (W[0], W[1], 0.99)}))
    st = NS(error=None, name="tool", strokes=1, done_strokes=0, loaded=False, spilled=0, T=NS(interior=lambda _t: inn),
            phase=lambda k, a: ph([0.5, 0.0, 1.0] if a == "draw" else [0.5, 0.4, 1.0]))
    st.tool_now = lambda: (st.grip, st.at, [0, 0, 1], None)

    def f(at, held=True, loaded=False, done=0, lean=0.0, out=100.0, hand=None):
        st.at, st.loaded, st.done_strokes = list(at), loaded, done
        a = math.radians(lean)
        st.grip = [at[0] + 0.15 * math.sin(a), at[1], at[2] + 0.15 * math.cos(a)]
        return run(cls, Inner({"tool": [[at[0], at[1], at[2]], [0.01, 0.01, 0.1], 0]}), [claw(hand or st.grip)], {"success": False, "tool_held": held, "tool_off_dock_mm": out}, mem, tooluse=st)["phi"]
    f([0.0, 0.0, 1.0], False, out=0.0, hand=[0.3, 0.3, 1.3])
    return f


@pytest.mark.parametrize("cls,switch", [("pipette", "HOST2_PHI_PIPETTE"), ("scrape", "HOST2_PHI_SCRAPE")])
def test_beside_a_vessel_the_way_goes_up_over_the_rim(monkeypatch, cls, switch):
    low, up, over, inside = [0.53, 0.0, 1.0], [0.53, 0.0, 1.03], [0.5, 0.0, 1.03], [0.5, 0.0, 1.002]        # rim at 1.02
    f = tool(cls)
    assert f(low) == f(up)
    monkeypatch.setenv(switch, "1")
    g = tool(cls)
    assert g(low) < g(up) < g(over) < g(inside)
    assert g([0.5055, 0.0, 1.0]) == f([0.5055, 0.0, 1.0]) and g(up) == f(up) and g(inside) == f(inside)       # inside the vessel, or above it: as it was


def test_a_loaded_pipette_that_leans_gets_less_of_its_way_and_a_spatula_does_not(monkeypatch):
    at = [0.5, 0.4, 1.03]
    for k in ("HOST2_PHI_PIPETTE", "HOST2_PHI_SCRAPE"):
        monkeypatch.setenv(k, "1")
    f = tool("pipette")
    v = [f(at, loaded=True, lean=x) for x in (0, 4, 15, 30, 60)]
    assert v[0] == v[1] > v[2] > v[3] > v[4] and f(at, lean=30.0) == f(at)                                  # empty: nothing said
    s = tool("scrape")
    assert s(at, loaded=True, lean=30.0) == s(at, loaded=True)


@pytest.mark.parametrize("cls,switch", [("pipette", "HOST2_PHI_PIPETTE"), ("scrape", "HOST2_PHI_SCRAPE")])
def test_a_tool_that_lies_beside_its_stand_is_worth_taking_up(monkeypatch, cls, switch):
    lies, far, near = dict(held=False, done=1, out=70.0, lean=80.0), dict(done=1, out=250.0), dict(done=1, out=70.0)
    f = tool(cls)
    assert f([0.1, 0.0, 1.0], **lies) > f([0.1, 0.0, 1.2], **far)                                           # as it was: lying there was worth more than carried
    monkeypatch.setenv(switch, "1")
    f = tool(cls)
    way = [f([0.1, 0.0, 1.0], hand=[0.4, 0.4, 1.4], **lies), f([0.1, 0.0, 1.0], **lies), f([0.1, 0.0, 1.2], **far), f([0.1, 0.0, 1.0], **near), f([0.0, 0.0, 1.0], held=False, done=1, out=3.0)]
    assert all(a < b for a, b in zip(way, way[1:])), way


# ---------------------------------------------------------------- uncap, swirl
def test_a_container_set_down_elsewhere_pays_its_way_back(monkeypatch):
    r = {"success": False, "code": "CONTAINER_MOVED", "cap_on": False, "cap_body": "bottle_cap", "cap_xyz": [0.8, 0.0, 0.9], "cap_twist_deg": 360.0, "thread_model": {"unscrew_deg": 360.0},
         "container_tilt_deg": 0.0, "container_moved": True, "container_held": False}

    def f(x, mem, **k):
        inner = Inner({"bottle": [[0.5 + x, 0.0, 0.9], *BOTTLE[1][1:]], "bottle_cap": [[0.8, 0.0, 0.9], [0.015, 0.015, 0.01], 0.0]})
        return run("uncap", inner, [claw([0.1, 0.4, 1.1])], dict(r, **k), mem, container="bottle")["phi"]
    start = dict(cap_on=True, cap_twist_deg=0.0, container_moved=False)
    mem = {}
    f(0.0, mem, **start)
    assert f(0.08, mem) == f(0.02, mem) == f(0.0, mem, container_moved=False) == pytest.approx(0.9)            # as it was
    monkeypatch.setenv("HOST2_PHI_UNCAP", "1")
    mem = {}
    f(0.0, mem, **start)
    assert 0.75 <= f(0.08, mem) < f(0.02, mem) < f(0.02, mem, container_held=True) == f(0.0, mem, container_moved=False) == pytest.approx(0.9)
    assert f(0.08, mem) > f(0.08, mem, cap_on=True, cap_twist_deg=355.0) - 0.02                                 # the cap coming off never costs


@pytest.mark.parametrize("tilt,held,less", [(0.0, False, False), (90.0, False, True), (90.0, True, False)])
def test_a_swirled_vessel_that_lies_is_lost_like_a_tilted_one(monkeypatch, tilt, held, less):
    w = NS(n="bottle", REVS_MIN=2.0, SPAN_MIN_MM=10.0, TILT_MAX_DEG=20.0)
    r = {"success": False, "revolutions": 3.0, "span_mm": 20.0, "max_tilt_deg": 5.0, "held": held, "held_at_start": False, "off_rest_mm": 20.0}
    f = lambda: run("swirl", bottle(tilt=tilt), [claw([0.5, 0, 0.95])], r, {}, swirl_watch=w)["phi"]
    was = f()
    monkeypatch.setenv("HOST2_PHI_SWIRL", "1")
    assert f() == (pytest.approx(was / 2, abs=1e-4) if less else was)


# ---------------------------------------------------------------- recap
def test_a_caps_way_counts_by_its_lean(monkeypatch):
    old = [RC.carried(1, 0.14, 0.9, t) for t in (0, 20, 40, 59)]
    assert len(set(old)) == 1 and RC.on_thread(40.0, 0.0)
    monkeypatch.setenv("HOST2_RECAP_TOP_UP", "2")
    v = [RC.carried(1, 0.14, 0.9, t) for t in range(0, 181, 5)]
    assert v[0] == v[4] == old[0] and all(a >= b for a, b in zip(v, v[1:])) and max(a - b for a, b in zip(v, v[1:])) < 0.05 and v[-1] == v[12] == 0.21      # no step anywhere
    assert RC.carried(1, 0.14, 0.9, None) == old[0] and RC.carried(0, 0.1, 0.9, 40.0) == pytest.approx(0.1 + 0.06 * 0.9)
    assert RC.on_thread(15.0, 0.0) and not RC.on_thread(40.0, 0.0) and RC.on_thread(40.0, 90.0) and not RC.on_thread(80.0, 90.0) and RC.on_thread(None, 0.0)


# ---------------------------------------------------------------- all of them
def test_the_switches_reach_the_simulators():
    t = (importlib.import_module("pathlib").Path(RW.__file__).parents[1] / "rl_lab" / "host_up.sh").read_text()
    for k in SW:
        assert any(f"{k}=${{{k}:-{v}}}" in t for v in "012"), k      # a version may have it on


def test_a_cap_that_sits_true_on_a_leaning_container_is_not_askew(monkeypatch):
    from rua.skills.recap import reward as RC
    r = {"cap_tilt_deg": 26.0, "container_tilt_deg": 24.0}
    monkeypatch.setenv("HOST2_RECAP_TOP_UP", "2")
    assert RC.cap_lean(r) == 2.0 and RC.on_thread(RC.cap_lean(r), 0.0)
    assert RC.cap_lean({"cap_tilt_deg": 26.0, "container_tilt_deg": 0.0}) == 26.0 and not RC.on_thread(26.0, 0.0)
    assert RC.cap_lean({"cap_tilt_deg": 5.0, "container_tilt_deg": 24.0}) == 0.0 and RC.cap_lean({"container_tilt_deg": 3.0}) is None
    for v in ("0", "1"):
        monkeypatch.setenv("HOST2_RECAP_TOP_UP", v)
        assert RC.cap_lean(r) == 26.0
