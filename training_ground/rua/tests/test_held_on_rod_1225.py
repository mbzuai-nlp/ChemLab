"""HOST2_HELD_ON_ROD (host2/held_on_rod.py): so many mm of a spatula's rod over its held place."""
import dataclasses
import sys
import types
from pathlib import Path

import pytest

from rua.host2 import held_on_rod as HR
from rua.host2.room import carrier as C

ROD150 = {"grip_x_m": 0.030, "parts": {"rod": ("box", (-0.010, 0.0, 0.00175), (0.090, 0.0035, 0.0035))}}       # the build's own numbers (Bochem 3340: rod to +35 mm)
ROD200 = {"grip_x_m": 0.030, "parts": {"rod": ("box", (-0.043, 0.0, 0.0015), (0.146, 0.003, 0.003))}}          # Bochem 3345: rod to +30 mm


@dataclasses.dataclass(frozen=True)
class Tool:
    spec: dict
    tcp_local: tuple


def test_what_is_asked(monkeypatch):
    monkeypatch.delenv(HR.ENV, raising=False)
    assert not HR.on() and HR.asked() == {}
    assert HR.asked("spatula:10") == {"spatula": 0.010}
    assert HR.asked("spatula:10, longspatula:12") == {"spatula": 0.010, "longspatula": 0.012}
    assert HR.asked("0") == HR.asked("1") == HR.asked("spatula") == HR.asked("spatula:x") == HR.asked("spoon:10") == HR.asked("spatula:0") == {}


def test_the_place():
    assert HR.place(ROD150, 0.010) == pytest.approx(0.025) and HR.place(ROD200, 0.010) == pytest.approx(0.020)
    assert HR.place(ROD150, 0.002) == 0.030                                # never nearer to the blade than the build has it


def _build(monkeypatch):
    pk = "matterix_tasks.chemlab_embodied"
    M = {n: types.ModuleType(n) for n in ("matterix_tasks", pk, f"{pk}.tools")}
    for n, m in M.items():
        monkeypatch.setitem(sys.modules, n, m)
        if "." in n:
            setattr(M[n.rpartition(".")[0]], n.rpartition(".")[2], m)
    T = M[f"{pk}.tools"]
    T.SPATULA, T.LONGSPATULA = (Tool({**d}, (0.030, 0.0, z)) for d, z in ((ROD150, 0.00175), (ROD200, 0.0015)))
    T.TOOLS, T.tool_place = {"spatula": T.SPATULA}, lambda lay: T.TOOLS["spatula"].tcp_local[0]
    monkeypatch.setattr(HR, "WAS", {})
    monkeypatch.setitem(C.STATE, "inv", None)
    monkeypatch.delenv(HR.ENV, raising=False)
    return T


def test_the_setting_reaches_every_room(monkeypatch):
    T = _build(monkeypatch)
    monkeypatch.setenv(HR.ENV, "spatula:10")
    assert HR.index() == {"spatula": (30.0, 25.0), "longspatula": (30.0, 30.0)}
    assert T.TOOLS["spatula"].tcp_local == (0.025, 0.0, 0.00175) and T.SPATULA.spec["grip_x_m"] == 0.025
    assert T.LONGSPATULA.tcp_local == (0.030, 0.0, 0.0015) and T.tool_place("bench") == 0.025
    f = T.tool_place
    assert HR.index() == {"done": True} and T.tool_place is f              # asked twice: nothing more


def test_a_room_that_asks_has_it_and_the_next_room_has_the_builds(monkeypatch):
    T = _build(monkeypatch)
    assert HR.index() == {"spatula": (30.0, 30.0), "longspatula": (30.0, 30.0)} and T.tool_place("bench") == 0.030
    monkeypatch.setitem(C.STATE, "inv", {"held_on_rod": {"spatula": 10}})
    assert T.tool_place("bench") == 0.025 and T.LONGSPATULA.tcp_local[0] == 0.030
    monkeypatch.setitem(C.STATE, "inv", {})
    assert T.tool_place("bench") == 0.030 and T.SPATULA.spec["grip_x_m"] == 0.030


def test_a_scrape_is_planned_with_the_builds_own_place(monkeypatch):
    """the choice of the spatula asks for room for the parked gripper at the held place: 10 mm lower Parr 32's text named another tool"""
    T = _build(monkeypatch)
    monkeypatch.setenv(HR.ENV, "spatula:10,longspatula:10")

    def plan(_scene, verb, tool=None):
        if tool == "none":
            raise ValueError
        return verb, T.SPATULA.tcp_local[0], T.SPATULA.spec["grip_x_m"], T.LONGSPATULA.tcp_local[0]
    T.plan_tool = plan
    HR.index()
    assert T.plan_tool(None, "scrape") == ("scrape", 0.030, 0.030, 0.030)
    assert T.plan_tool(None, "pipette") == ("pipette", 0.025, 0.025, 0.020)
    with pytest.raises(ValueError):
        T.plan_tool(None, "scrape", tool="none")
    assert T.SPATULA.tcp_local[0] == T.SPATULA.spec["grip_x_m"] == 0.025 and T.LONGSPATULA.tcp_local[0] == 0.020       # after it, also after a fault: the new places


def test_only_the_pump_room_asks(monkeypatch):
    monkeypatch.delenv(HR.ENV, raising=False)
    monkeypatch.setenv("HOST2_ROOM_INVENTORY", "l6_lab1_gc_monitored_ester=tools,l6_lab1_acetanilide_campaign=hood_bench")
    assert not HR.on()
    monkeypatch.setenv("HOST2_ROOM_INVENTORY", "l6_lab1_gc_monitored_ester=tools,l6_lab1_acetanilide_campaign=hood_bench_pump")
    assert HR.on() and HR.asked() == {}


def test_it_is_done_before_the_scene_and_named_in_the_start():
    root = Path(HR.__file__).parents[1]
    s = (root / "host2" / "scene.py").read_text()
    assert s.index("held_on_rod as _HR") < s.index("tool_rack as _TK") and "if _HR.on():" in s
    assert "HOST2_HELD_ON_ROD=${HOST2_HELD_ON_ROD:-" in (root / "rl_lab" / "host_up.sh").read_text()
