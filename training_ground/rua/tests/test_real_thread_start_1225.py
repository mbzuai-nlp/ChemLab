"""HOST2_CAP_REAL_THREAD_START: the loose cap of the kinds named stands on the thread start where the lab has it, the thread's hold as with HOST2_CAP_REAL_THREAD."""
import sys
import types

import pytest

from rua.host2 import cap_real_thread as RT

V = "agilent_hs_vial_20ml,wheaton_scint_vial_20ml_986546"
ROW = dict(closure=dict(type="screw_cap", unscrew_rad=6.283, pitch_m=0.002, lift_at_detach_m=0.0021), cap_seat_m=[0, 0, 0.066], mouth_height_m=0.0755)


def lab(monkeypatch, kind):
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied.crosswalk", types.SimpleNamespace(labware_index=lambda: {kind: ROW}))
    inner = types.SimpleNamespace(scene=types.SimpleNamespace(assets={"vial_1": kind}))
    return inner, types.SimpleNamespace(cfg=types.SimpleNamespace(thread_start_m=0.005))


@pytest.mark.parametrize("v,start", [("0", 0.0021), (V, 0.005), ("1", 0.005), ("agilent_vial_2ml_screw", 0.0021)])
def test_the_start_and_back(monkeypatch, v, start):
    monkeypatch.setenv(RT.ENV, V)
    monkeypatch.setenv("HOST2_CAP_REAL_THREAD_START", v)
    inner, sem = lab(monkeypatch, "labware.agilent_hs_vial_20ml")
    st = RT.prepare(inner, "vial_1", sem)
    assert st is not None and st.th.lift_m == pytest.approx(0.0021) and sem.cfg.thread_start_m == pytest.approx(start) and RT.words(sem.cfg)
    RT.restore(sem)
    assert sem.cfg.thread_start_m == 0.005


def test_without_the_thread_nothing(monkeypatch):
    monkeypatch.setenv(RT.ENV, "0")
    monkeypatch.setenv("HOST2_CAP_REAL_THREAD_START", V)
    inner, sem = lab(monkeypatch, "labware.agilent_hs_vial_20ml")
    assert RT.prepare(inner, "vial_1", sem) is None and sem.cfg.thread_start_m == 0.005
