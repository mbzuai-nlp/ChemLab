"""12-23 (HOST2_CAP_LAID): after a failed uncap the helper lays an open cap that lies loose on its own mouth, on the floor or on its side at a free place; a recap whose cap lies on the floor
begins with it beside the vessel.  0: word for word as before."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from rua.host2.labtask import cap_spot as CS

SPEC = {"radius_m": 0.0085, "height_m": 0.110, "base_offset_m": 0.0}          # a 15 ml tube


@pytest.fixture(autouse=True)
def spec(monkeypatch):
    import sys
    X = NS(asset_spec=lambda a: SPEC)
    pkg = NS(crosswalk=X)
    monkeypatch.setitem(sys.modules, "matterix_tasks", NS(chemlab_embodied=pkg))
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied", pkg)
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied.crosswalk", X)
    monkeypatch.setenv("HOST2_CAP_LAID", "1")


def port(cap, tilt=0.0, vessel=(0.6, 0.0, 0.905)):
    inner = NS(scene=NS(assets={"tube": "x"}), pose=lambda n: (cap if n.endswith("_cap") else vessel, tilt if n.endswith("_cap") else 0.0), tilt_deg=lambda q: q)
    return NS(_inner=lambda: inner)


@pytest.mark.parametrize("cap,tilt,said", [
    ((0.600, 0.000, 1.015), 0.0, "on the mouth"),
    ((0.606, 0.004, 1.020), 12.0, "on the mouth"),
    ((0.600, 0.090, 0.905), 0.0, None),                 # beside it on the bench: stays
    ((0.600, 0.090, 0.905), 180.0, None),               # top down, as a careful hand lays it: stays
    ((0.600, 0.090, 0.910), 90.0, "on its side"),
    ((0.420, 0.100, 0.006), 180.0, "on the floor"),
    ((0.600, 0.070, 0.795), 0.0, None),                 # the bench beside a balance's pan, 0.11 m lower: stays
    ((0.600, 0.000, 0.905), 0.0, None),
])
def test_where_a_cap_is_astray(cap, tilt, said):
    assert CS.astray(port(cap, tilt), "tube") == said


@pytest.mark.parametrize("v", ["0", "", None])
def test_off_nothing_is_asked(monkeypatch, v):
    monkeypatch.delenv("HOST2_CAP_LAID") if v is None else monkeypatch.setenv("HOST2_CAP_LAID", v)
    assert CS.astray(None, "tube") is None


def test_the_helper_asks_for_an_open_cap_only_and_a_recap_for_the_floor_only():
    src = (Path(CS.__file__).with_name("assist.py")).read_text()
    f = next(ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "set_caps")
    assert f.count("CS.astray(port, n)") == 2
    assert 'elif not was and CS.astray(port, n) == "on the floor":' in f and 'lost = CS.astray(port, n) if want == "off" else None' in f
    assert 'brought.get("astray")' in Path(CS.__file__).with_name("host_side.py").read_text()
