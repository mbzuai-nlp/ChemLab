"""the tube furnace's hook on its rest (rua/host2/furnace_hook.py): the numbers of the place, and when a task gets it."""
from rua import where as WH
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from rua.host2 import furnace_hook as FH

URDF = Path(f"{WH.TEXTWORLD}/Chemistry-Sim/assets/basic40_batch02/t1_thermal/carbolite_tf1/model.urdf")


def test_only_with_the_setting_and_a_task_that_uses_the_tube(monkeypatch):
    uses = {"uses": [["boat_1", "bench_pad:P3", "pads_bench"], ["boat_1", f"{FH.IID}:tube", FH.IID]]}
    monkeypatch.delenv(FH.ENV, raising=False)
    assert not FH.wanted(uses)
    monkeypatch.setenv(FH.ENV, "1")
    assert FH.wanted(uses)
    assert not FH.wanted({"uses": [["boat_1", "bench_pad:P3", "pads_bench"]]}) and not FH.wanted({}) and not FH.wanted(None)


def test_the_hook_lies_by_its_middle_and_the_rest_carries_it(monkeypatch):
    monkeypatch.delenv(FH.ENV_LINE, raising=False)
    L = FH.layout()
    com_x = L["bend"][0] - FH.COM_FROM_BEND_M
    lo, hi = L["rest"][0] - FH.REST_M[0] / 2, L["rest"][0] + FH.REST_M[0] / 2
    assert lo + 0.015 < com_x < hi - 0.015 and abs(com_x - lo - FH.COM_INSIDE_REST_M) < 1e-9   # the centre of mass well inside the rest, the bar beside it free for a hand
    assert lo - L["plain"][0] > 0.25 and L["bend"][0] - hi > 0.15
    assert abs(L["bend"][0] - L["plain"][0] - FH.LENGTH_M) < 1e-9 and L["bend"][1] == L["plain"][1] == FH.LINE_Y_M
    assert abs(L["rest"][1] - FH.LINE_Y_M) < FH.REST_M[1] / 2 - 0.02                # the rod lies on the rest's top, 20 mm or more from its edges
    assert abs(L["axis_z"] - (FH.REST_M[2] + FH.BAR_M / 2)) < 0.001                 # the bar lies on the rest's top
    assert L["axis_z"] - FH.BAR_M / 2 - FH.BEND_M > 0.03                            # the bent end hangs free of the bench
    bar = 7930.0 * 3.14159 * 0.003 ** 2
    com = (bar * FH.LENGTH_M * FH.LENGTH_M / 2 + bar * FH.BEND_M * 0.0) / (bar * (FH.LENGTH_M + FH.BEND_M))
    assert abs(com - FH.COM_FROM_BEND_M) < 0.001 and abs(bar * (FH.LENGTH_M + FH.BEND_M) - FH.MASS_KG) < 0.002


@pytest.mark.parametrize("back", ["0", "1"])
@pytest.mark.skipif(not URDF.is_file(), reason="the asset library is not on this machine")
def test_the_rod_and_its_rest_stand_clear_of_the_furnace(monkeypatch, back):
    monkeypatch.setenv(FH.ENV_LINE, back)
    """Every collision box of the housing's fixed links ends left of the plain end or behind the rod's line, with room for a hand's fingers round the bar."""
    L, root = FH.layout(), ET.parse(URDF).getroot()
    origin = {j.find("child").get("link"): [float(c) for c in j.find("origin").get("xyz").split()] for j in root.findall("joint") if j.get("type") == "fixed" and j.find("parent").get("link") == "base_link"}
    worst, n = 9.0, 0
    for link in root.findall("link"):
        o = origin.get(link.get("name"))
        if o is None:
            continue
        for c in link.findall("collision"):
            box = c.find("geometry/box")
            if box is None or any(abs(float(a)) > 1e-6 for a in (c.find("origin").get("rpy") or "0 0 0").split()):
                continue
            ctr, size = [float(a) for a in c.find("origin").get("xyz").split()], [float(a) for a in box.get("size").split()]
            lo_x, lo_y, lo_z = o[0] + ctr[0] - size[0] / 2, o[1] + ctr[1] - size[1] / 2, o[2] + ctr[2] - size[2] / 2
            if lo_z > L["axis_z"] + 0.30:                                            # higher than a hand over the rod
                continue
            n += 1
            worst = min(worst, max(lo_x - L["bend"][0], lo_y - (FH.line()[1] + FH.BAR_M / 2)))     # right of the bent end, or behind the rod's line
    assert n > 3 and worst > 0.004
    assert L["rest"][0] + FH.REST_M[0] / 2 < -0.25                                  # the rest stands left of everything of the furnace


def test_the_back_line_is_its_own_setting_and_keeps_the_rod_as_it_lies(monkeypatch):
    monkeypatch.delenv(FH.ENV_LINE, raising=False)
    A = FH.layout()
    assert FH.line() == (FH.BEND_X_M, FH.LINE_Y_M)                                  # the default: the 12-22 place
    monkeypatch.setenv(FH.ENV_LINE, "1")
    B = FH.layout()
    assert FH.line() == (FH.BEND_X_BACK_M, FH.LINE_Y_BACK_M) and abs(B["bend"][1] - A["bend"][1] - 0.1747) < 1e-6
    assert abs((B["bend"][0] - B["rest"][0]) - (A["bend"][0] - A["rest"][0])) < 1e-9 and abs((B["rest"][1] - B["bend"][1]) - (A["rest"][1] - A["bend"][1])) < 1e-9
    assert B["axis_z"] == A["axis_z"] and abs(B["bend"][0] - B["plain"][0] - FH.LENGTH_M) < 1e-9
    assert FH.LINE_Y_BACK_M + FH.REST_BEHIND_LINE_M + FH.REST_M[1] / 2 < -0.015       # the rest ends in front of the work tube's line (its end seal reaches y -0.019, 0.34 m up)


def test_off_nothing_is_built_and_the_waiting_place_is_far_from_the_room(monkeypatch):
    monkeypatch.delenv(FH.ENV, raising=False)
    assert FH.build(None, "/World/envs/env_0/L6Room_l6_room") == {}                 # the setting off: the stage is not even looked at
    monkeypatch.setenv(FH.ENV, "1")
    monkeypatch.delenv(FH.ENV_LINE, raising=False)
    assert FH.build(None, "/World/envs/env_0/L6Room_l6_room") == {}                 # the hook as on 12-22 (the default of tonight): nothing before the physics
    monkeypatch.setenv(FH.ENV_LINE, "1")
    assert "error" in FH.build(None, "/World/envs/env_0/L6Room_l6_room")             # a stage that cannot be read: said, never raised
    assert min(abs(FH.PARK_M[0]), abs(FH.PARK_M[1])) >= 50.0 and FH.PARK_M[2] == 0.0  # beside the room at the same height (the rod lies on its rest there too), never under a floor
