"""Offline checks of rua/host2 (no simulator): body adapters, frame mapping, rate change, contract validation, manual, launcher env."""
import math
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from rua.bodies._twohand import contract as TC
from rua.host2 import bodies as B
from rua.host2 import manual as M
from rua.host2 import scene as SC
from rua.host2 import session as HS

ROOT = Path(__file__).resolve().parents[2]
NAMES = ("unitree_g1d_dex3", "unitree_h2plus")


def test_get_known_and_unknown_body():
    for n in NAMES:
        a = B.get(n)
        assert a.name == n and a.physics_dt > 0 and a.spec is not None
    with pytest.raises(KeyError):
        B.get("franka")


@pytest.mark.parametrize("name", NAMES)
def test_frame_from_front_moves_along_the_station_line(name):
    a = B.get(name)
    x0, y0 = a.frame_from_front(-6.0, 0.0, 0.0, a.v_default)
    x1, y1 = a.frame_from_front(-6.0, 0.0, 0.5, a.v_default)
    # station line direction (0, -1): u moves the frame along -y only; facing +x: the frame stands before the line (x < origin)
    assert math.isclose(x0, x1) and math.isclose(y1 - y0, -0.5)
    assert x0 < -6.0
    xf, _ = a.frame_from_front(-6.0, 0.0, 0.0, a.v_default + 0.1)
    assert math.isclose(x0 - xf, 0.1, abs_tol=1e-9)


def test_h2plus_frame_uses_the_packs_base_rule():
    a = B.get("unitree_h2plus")
    x, y = a.frame_from_front(1.0, 2.0, 0.3, 0.06)
    assert math.isclose(x, 1.0 - (0.06 + float(a.S.FOOT_X_M[1])))
    assert math.isclose(y, 2.0 - 0.3)


def test_set_rate_keeps_the_env_step():
    cfg = SimpleNamespace(sim=SimpleNamespace(dt=1 / 60, render_interval=5), decimation=5)
    r = SC.set_rate(cfg, 1 / 120)
    assert cfg.decimation == 10 and math.isclose(r["env_step_s"], 5 / 60, abs_tol=1e-6)
    cfg = SimpleNamespace(sim=SimpleNamespace(dt=1 / 60, render_interval=5), decimation=5)
    r = SC.set_rate(cfg, 0.005)
    assert cfg.decimation == 17 and math.isclose(r["env_step_s"], 0.085)


def test_yaw_of():
    assert math.isclose(SC.yaw_of([0, 0, math.sin(0.3), math.cos(0.3)]), 0.6)


@pytest.mark.parametrize("name", NAMES)
def test_contract_validation_with_the_body_spec(name):
    spec = B.get(name).spec
    ok = TC.validate_action({"control": "hold", "steps": 10}, spec)
    assert ok["control"] == "hold"
    with pytest.raises(TC.ContractError):
        TC.validate_action({"control": "hold", "steps": 10 ** 6}, spec)
    with pytest.raises(TC.ContractError):
        TC.validate_action({"control": "fly"}, spec)


def test_load_is_a_stop_reason():
    assert "load" in TC.STOP_REASONS


@pytest.mark.parametrize("name", NAMES)
def test_manual_serves_the_body_text(name):
    t = M.text(name)
    assert len(t) > 200
    t2 = M.text(name, "press")
    assert len(t2) >= len(t)


def test_franka_assumptions_are_listed():
    for k, v in HS.FRANKA_ASSUMPTIONS.items():
        assert isinstance(k, str) and v
    assert HS.CLOSED_BELOW == 0.0


def test_env_script_requires_a_body():
    env = {k: v for k, v in os.environ.items() if k != "RUA_BODY"}
    r = subprocess.run(["bash", "-c", f"source {ROOT}/rua/host2/env_host2.sh"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode != 0
    env["RUA_BODY"] = "unitree_g1d_dex3"
    r = subprocess.run(["bash", "-c", f"source {ROOT}/rua/host2/env_host2.sh && echo $HOST_PY"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.strip().endswith("rua/host2/host.py")


def test_start_standoff_per_body_and_no_floor_pad():
    g, h = B.get("unitree_g1d_dex3"), B.get("unitree_h2plus")
    assert g.v_default == float(g.S.BASE_V_DEFAULT_M) and h.v_default == 0.24      # 12-22: was 0.14, where no station of the rooms took it (test_h2plus_1222.py)
    assert g.S.BASE_MODE == "carried" and g.stand_z == float(g.S.FLOOR_BELOW_ORIGIN_M) + float(g.S.BASE_HOVER_M)
    assert not any(hasattr(SC, n) for n in ("FLOOR_PAD_KEY", "move_pad", "pad_cfg", "_filter_lab_floor"))      # one mechanism: the carried base
    assert not any(getattr(B.get(n), "floor_pad", False) for n in NAMES)


def test_adapters_have_the_coupling_hooks():
    for n in NAMES:
        a = B.get(n)
        for f in ("rewatch", "finger_link_paths", "to_action", "dir_to_action", "grasp_w", "fingertip_w", "hand_points_w"):
            assert callable(getattr(a, f)), (n, f)
    assert "Bridged" in HS.FRANKA_ASSUMPTIONS["gestures panel_touch sensors (zone keys)"]
