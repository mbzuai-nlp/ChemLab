"""HOST2_SHUT_STANDS: a leaf that is to be shut stands where one hand of this body still gets to its grip when it is shut (run3: shut place in reach 50 of 57 done, none stuck under 35 deg;
out of reach 45 of 58, 10 stuck between 1 and 29 deg).  The rows are asked by the scene's name of the furniture: acids_cabinet is acids_bases_cabinet there, and a row under the text's name is never read."""
import json
from pathlib import Path

import numpy as np
import pytest

from rua.host2.labtask import stand_clear as ST

ROOT = Path(__file__).resolve().parents[2]
B = "unitree_g1d_dex3"
ROWS = json.loads((ROOT / "rua/bodies" / B / "door_stands.json").read_text())["by_switch"]["HOST2_SHUT_STANDS"]["shut"]
# from the hinge line to the grip of the shut leaf [ahead, across], the leaf's width, the grip's height (the furniture's own descriptions)
GRIP = {"fridge_4c": (-0.135, 0.558, 0.595, 1.1), "acids_bases_cabinet": (-0.055, 0.550, 0.590, 1.0), "glassware_cabinet": (-0.057, 0.549, 0.600, 1.0), "reagent_cabinet": (-0.057, 0.549, 0.600, 1.0),
        "flammables_cabinet": (-0.065, 0.505, 0.545, 1.0), "standards_cabinet": (-0.055, 0.480, 0.520, 1.0), "toxics_cabinet": (-0.055, 0.480, 0.520, 1.0), "gas_cabinet_flammable": (-0.035, 0.580, 0.620, 1.0)}


def _reach(y, z):
    t = json.loads((ROOT / "rua/bodies" / B / "reach_table.json").read_text())
    i, best = int(np.argmin(np.abs(np.array(t["z_m"]) - z))), 0.0
    for k in ("side", "palm_down"):
        for s in (1, -1):
            best = max(best, float(np.interp(s * y, t["y_own_side_m"], [v or 0.0 for v in t["max_x_m"][k][i]])))
    return best


@pytest.mark.parametrize("door", sorted(ROWS))
def test_the_shut_grip_is_in_reach_and_the_leaf_passes_the_chassis(door):
    (x, y), unit = ROWS[door]["hinge"], door.split(":")[0]
    ahead, across, wide, z = GRIP[unit]
    s = -1.0 if y > 0 else 1.0                                   # the leaf runs from its hinge toward the robot's other side
    assert _reach(y + s * across, z) - (x + ahead) >= 0.02, door
    out = max(0.0, abs(y) - 0.25)                                # the chassis: 0.27 m ahead of the wheels' axis, 0.25 m to each side
    assert np.hypot(x - 0.27, out) >= wide, door


def test_only_with_the_switch_and_a_leaf_s_own(monkeypatch):
    for n in ("HOST2_SHUT_STANDS", "HOST2_RIGHT_LEAF"):
        monkeypatch.delenv(n, raising=False)
    assert ST.proven(B, "shut", ("fridge_4c", "door")) is None and ST.proven(B, "shut", ("gas_cabinet_flammable", "door_right")) is None
    before = ST.proven(B, "open")
    monkeypatch.setenv("HOST2_RIGHT_LEAF", "1")
    old = ST.proven(B, "shut", ("gas_cabinet_flammable", "door_right"))
    monkeypatch.setenv("HOST2_SHUT_STANDS", "1")
    for d, e in ROWS.items():
        assert ST.proven(B, "shut", tuple(d.split(":"))) == tuple(e["hinge"])
    assert ST.proven(B, "shut", ("gas_cabinet_flammable", "door_left")) == tuple(ROWS["gas_cabinet_flammable:door"]["hinge"])
    assert ST.proven(B, "shut", ("gas_cabinet_flammable", "door_right")) != old
    monkeypatch.delenv("HOST2_RIGHT_LEAF")
    assert ST.proven(B, "open") == before and ST.proven(B, "shut", ("cytiva_nanoassemblrignite", "lid")) == (0.890, 0.044)      # openings and the lid's row stay


def test_the_rows_carry_the_scene_s_names():
    assert "acids_bases_cabinet:door" in ROWS and "acids_cabinet:door" not in ROWS
