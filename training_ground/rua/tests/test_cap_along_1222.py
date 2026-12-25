"""A recap whose open cap lies at another bench than its container: the cap is laid beside the container before the verb begins (HOST2_CAP_ALONG)."""
import math
from types import SimpleNamespace as NS

import pytest

from rua.host2.labtask import assist as AS


def world(monkeypatch, cap_xy, on=False):
    poses = {"tube_1": ((8.0, 1.0, 0.91), (0, 0, 0, 1)), "tube_1_cap": ((*cap_xy, 0.905), (0, 0, 0, 1))}
    writes = []

    def write(_inner, n, p, q):
        poses[n] = (tuple(p), tuple(q))
        writes.append(n)
    ga = NS(_write_pose=write, _vel=lambda _i, _n: (0.0, 0.0), KICK_W_RAD_S=1.0)
    monkeypatch.setattr(AS, "_god", lambda: (ga, None, None))
    monkeypatch.setattr(AS, "_jaws_shut", lambda *a, **k: None)
    cap = NS(on=[on], set_value=lambda *a: pytest.fail("the cap's own rule must not be touched"))
    t = NS(station="pads_prep")
    inner = NS(env_index=0, dt=0.01, pose=lambda n: poses[n], P=lambda _n: cap, hold=lambda _s: None, tilt_deg=lambda _q: 0.0,
               where=lambda _n: ({"place": "prep_pad", "position": "P6"}, "", {}), env=NS(scene={"tube_1": 1, "tube_1_cap": 1}),
               scene=NS(containers={"tube_a": "tube_1"}, target=lambda _loc, _cid: t, cap_target=lambda _s, _n, near=None: NS(rest_w=(8.0, 1.06, 0.903), key="beside")))
    port = NS(_inner=lambda: inner, Q=NS(submit=lambda f, timeout=0: f()))
    return port, poses, writes


ROW = {"verb_class": "recap", "item": "tube_a"}


def test_a_cap_at_another_bench_comes_along(monkeypatch):
    monkeypatch.setenv("HOST2_CAP_ALONG", "1")
    port, poses, _w = world(monkeypatch, (8.05, 3.16))
    r = AS.cap_along(port, ROW)
    assert r["along_m"] == 2.16 and r["cap_at"] == "beside"
    assert math.dist(poses["tube_1_cap"][0][:2], poses["tube_1"][0][:2]) < 0.1


@pytest.mark.parametrize("cap_xy,on", [((8.05, 1.10), False), ((8.6, 1.6), False), ((8.0, 1.0), True)])
def test_a_cap_near_it_or_on_it_stays(monkeypatch, cap_xy, on):
    monkeypatch.setenv("HOST2_CAP_ALONG", "1")
    port, _p, writes = world(monkeypatch, cap_xy, on)
    assert "along_m" not in AS.cap_along(port, ROW) and writes == []


def test_only_before_a_recap_and_only_when_on(monkeypatch):
    monkeypatch.setenv("HOST2_CAP_ALONG", "1")
    port, _p, writes = world(monkeypatch, (8.05, 3.16))
    assert AS.cap_along(port, {"verb_class": "uncap", "item": "tube_a"}) == {}
    monkeypatch.setenv("HOST2_CAP_ALONG", "0")
    assert AS.cap_along(port, ROW) == {} and writes == []
