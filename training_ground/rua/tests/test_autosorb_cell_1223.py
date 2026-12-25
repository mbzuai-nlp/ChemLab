"""the gas sorption cell as a vessel for the pour's liquid model (rua/host2/autosorb_cell.py)."""
import math

from rua import where
from rua.host2 import autosorb_cell as AC
from rua.tests import needs

BET1 = str(where.SNAPSHOT / "matterix_root/source/matterix_assets/data/chemsim_articulated/_bet1")      # as a simulator finds it: matterix_tasks need not be installed

def test_off_by_default_and_nothing_is_loaded(monkeypatch):
    monkeypatch.delenv(AC.ENV, raising=False)
    assert not AC.on() and AC.install() == {"on": False}
    monkeypatch.setenv(AC.ENV, "1")
    assert AC.on()


def test_the_rows_are_the_builds_own_three_cells(monkeypatch):
    needs.lab()
    monkeypatch.setenv("B1_DATA", BET1)
    rows = AC.build_rows()
    assert set(rows) == set(AC.TYPES)
    for r in rows.values():
        assert r["usd"].endswith("/parts/autosorb_cell.usda") and abs(r["height_m"] - 0.308) < 1e-9 and abs(r["mass_kg"] - 0.028) < 1e-9


def test_the_inner_shape_is_the_bodys_bulb_and_bore(monkeypatch):
    needs.lab()
    monkeypatch.setenv("B1_DATA", BET1)
    r = AC.shaped(AC.build_rows()[AC.TYPES[0]])
    assert r["class"] == "round_bottom_flask" and "brim_ml" not in r and "nominal_ml" not in r
    R, rn, z0, zm = r["inner_radius_m"], r["neck_radius_m"], r["floor_m"], r["mouth_height_m"]
    assert (R, rn, z0, zm) == (0.009, 0.005, 0.001, 0.308)
    assert rn < R < r["radius_m"] and 2 * rn < r["grip_width_m"]                 # bore inside the bulb inside the body; the bore inside the 12 mm stem
    h = R + math.sqrt(R * R - rn * rn)                                            # the bulb up to where the bore begins
    ml = 1e6 * (math.pi * h * h * (3 * R - h) / 3 + math.pi * rn * rn * (zm - z0 - h))
    assert 25.0 < ml < 26.5                                                       # 3.0 mL of bulb + 22.8 mL of bore


def test_the_shoulder_only_narrows_the_top_of_the_bulb(monkeypatch):
    monkeypatch.delenv(AC.ENV_SHOULDER, raising=False)
    assert not AC.shoulder_on() and AC.shoulder_install(None) == {}
    assert AC.shoulder_r(0.030, 0.010) == 0.010 and AC.shoulder_r(AC.SHOULDER_FROM_M, 0.010) == 0.010       # the bulb's width where it passes the grids
    assert abs(AC.shoulder_r(AC.BULB_TOP_M, 0.010) - AC.SHOULDER_TOP_R_M) < 1e-9 and AC.SHOULDER_TOP_R_M > 0.006   # at its top just over the 6 mm stem
    assert AC.shoulder_r(0.065, 0.010) < 0.010 and AC.shoulder_r(0.065, 0.004) == 0.004                       # never wider than built
    assert AC.shoulder_build(None, "/World/envs/env_0/L6Room_l6_room") == {}                                     # off: the stage is not looked at
    monkeypatch.setenv(AC.ENV_SHOULDER, "1")
    assert "error" in AC.shoulder_build(None, "/World/envs/env_0/L6Room_l6_room")                               # a stage that cannot be read: said, never raised
