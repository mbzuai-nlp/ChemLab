"""HOST2_CAP_FREE_SPOT (default 0): the helper lays an open cap where a hand gets round it (labtask/cap_spot.py), found in the scene, no table of places."""
import math
import sys
import types
from types import SimpleNamespace as NS

import pytest

from rua.host2.labtask import assist as A, cap_spot as CS

SPEC = {"b": {"base_offset_m": 0.0, "cap": "c", "radius_m": 0.035, "height_m": 0.15}, "c": {"radius_m": 0.029, "base_offset_m": 0.0},
        "tube": {"base_offset_m": 0.0, "cap": "tc", "radius_m": 0.014, "height_m": 0.11}, "tc": {"radius_m": 0.017, "base_offset_m": 0.0}}


@pytest.fixture
def lab(monkeypatch):
    """A bench (top at z 0.90, x from 0.30 to 0.95) before a robot at x 0 that looks along +x; boxes: [(x0, x1, y0, y1, z_top, body)]; the bottle stands at (0.65, 0.0)."""
    boxes, wall = [(0.30, 0.95, -1.2, 1.2, 0.90, "/room/bench")], []
    poses, assets = {"b1": ((0.65, 0.0, 0.90), (0, 0, 0, 1))}, {"b1": "b"}

    def own():
        out = []
        for n, (p, _q) in poses.items():
            s = SPEC[assets[n]] if n in assets else SPEC[SPEC[assets[n[:-4]]]["cap"]]
            r, h = s["radius_m"], s.get("height_m", 0.027)
            out.append((p[0] - r, p[0] + r, p[1] - r, p[1] + r, p[2] + h, f"/env_0/RigidObjects_{n}"))
        return out

    class Q:
        def raycast_closest(self, o, d, far):
            if d[2] == 0:                                                                                  # along the bench: only the walls of the test
                for i in range(1, 201):
                    x, y = o[0] + d[0] * far * i / 200, o[1] + d[1] * far * i / 200
                    for x0, x1, y0, y1, body in wall:
                        if x0 <= x <= x1 and y0 <= y <= y1:
                            return {"hit": True, "position": (x, y, o[2]), "rigidBody": body, "collision": body}
                return {"hit": False}
            tops = [(z, b) for x0, x1, y0, y1, z, b in boxes + own() if x0 <= o[0] <= x1 and y0 <= o[1] <= y1]
            if not tops:
                return {"hit": False}
            z, b = max(tops)
            z = min(z, o[2])
            return {"hit": o[2] - z <= far, "position": (o[0], o[1], z), "rigidBody": b, "collision": b}

    physx, omni, carb = types.ModuleType("omni.physx"), types.ModuleType("omni"), types.ModuleType("carb")
    physx.get_physx_scene_query_interface = lambda: Q()
    omni.physx, carb.Float3 = physx, lambda *a: tuple(float(v) for v in a)
    X, T, C = types.ModuleType("matterix_tasks.chemlab_embodied.crosswalk"), types.ModuleType("matterix_tasks"), types.ModuleType("matterix_tasks.chemlab_embodied")
    X.asset_spec = lambda a: SPEC[a]
    T.chemlab_embodied, C.crosswalk = C, X
    for n, m in (("omni", omni), ("omni.physx", physx), ("carb", carb), ("matterix_tasks", T), ("matterix_tasks.chemlab_embodied", C), ("matterix_tasks.chemlab_embodied.crosswalk", X)):
        monkeypatch.setitem(sys.modules, n, m)
    loc = {"place": "bench_pad", "position": "P1"}
    ad = NS(name="unitree_g1d_dex3", v_default=0.06, frame_from_front=lambda ox, oy, u, v, yaw, d: (ox + u * d[0] - (v + 0.28) * math.cos(yaw), oy + u * d[1] - (v + 0.28) * math.sin(yaw)))
    st = {"direction_xy": (0.0, -1.0), "facing_yaw": 0.0, "origin_xy": (0.34, 0.0)}
    inner = NS(scene=NS(assets=assets, containers={"bottle": "b1"}), env=NS(scene=NS(rigid_objects=poses, keys=lambda: poses.keys())), pose=lambda n: poses[n], where=lambda n: (loc, "", {}), tilt_deg=lambda q: 0.0)
    port = NS(_inner=lambda: inner, body=(0, 0, "pads"), task="t", SC=NS(stations=lambda i: {"pads": st}, env_origin=lambda i: (0.0, 0.0, 0.0), STATE={"adapter": ad}))
    monkeypatch.setenv(CS.SWITCH, "1")
    return NS(port=port, inner=inner, boxes=boxes, poses=poses, assets=assets, wall=wall, loc=loc)


def gap(at, x0=0.65, y0=0.0, r0=0.035, rc=0.029):
    return math.hypot(at[0] - x0, at[1] - y0) - r0 - rc


def test_on_a_free_bench_beside_the_bottle_with_a_fingers_room_between(lab):
    s, no = CS.find(lab.port, "b1", "bottle")
    assert no is None and 0.045 <= gap(s[0]) <= 0.065 and s[0][0] <= 0.671                                  # before: 30 mm; not behind it
    assert s[0][2] == pytest.approx(0.902) and "every side" in s[1]


def test_things_round_it_push_it_only_as_far_as_needed(lab):
    lab.boxes += [(0.50, 0.80, 0.06, 0.30, 1.05, "/env_0/rack"), (0.50, 0.80, -0.16, -0.12, 1.10, "/env_0/stand")]
    x, y, _z = CS.find(lab.port, "b1", "bottle")[0][0]
    for b in lab.boxes[1:]:                                                                                 # a finger's room to each of them
        assert math.hypot(max(b[0] - x, x - b[1], 0.0), max(b[2] - y, y - b[3], 0.0)) >= 0.029 + 0.035


def test_not_on_the_balance_but_on_the_bench_beside_it(lab):
    """run2: the cap of the tube on the balance's pan lay inside the draft shield, where no hand gripped it."""
    lab.assets["b1"], lab.poses["b1"] = "tube", ((0.65, 0.0, 1.01), (0, 0, 0, 1))
    lab.boxes += [(0.55, 0.80, -0.10, 0.10, 0.99, "/env_0/Articulation_mt_balance/base")]
    lab.wall += [(0.55, 0.80, 0.098, 0.102, "/env_0/Articulation_mt_balance/glass"), (0.55, 0.80, -0.102, -0.098, "/env_0/Articulation_mt_balance/glass")]
    lab.loc.clear()
    lab.loc.update(instrument="mt_balance", slot="pan")
    s, _no = CS.find(lab.port, "b1", "tube")
    assert s[0][2] == pytest.approx(0.902) and "mm lower" in s[1] and not (0.53 <= s[0][0] <= 0.82 and abs(s[0][1]) <= 0.12)


def test_not_outside_a_hoods_wall_and_not_on_another_things_pad(lab):
    lab.wall += [(0.3, 0.95, -0.115, -0.10, "/room/hood_side")]
    s, _no = CS.find(lab.port, "b1", "bottle")
    assert s[0][1] > -0.10
    lab.boxes += [(0.60, 0.70, 0.06, 0.26, 0.905, "/env_0/RigidObjects_Prop_pad_bench_pad_P2")]
    x, y, _z = CS.find(lab.port, "b1", "bottle")[0][0]
    assert y > -0.10 and not (0.571 < x < 0.729 and 0.031 < y < 0.289)


def test_no_place_says_why(lab):
    lab.boxes += [(0.30, 0.95, 0.06, 1.2, 1.05, "/env_0/a"), (0.30, 0.95, -1.2, -0.06, 1.05, "/env_0/b"), (0.30, 0.58, -0.06, 0.06, 1.05, "/env_0/c")]
    s, no = CS.find(lab.port, "b1", "bottle")
    assert s is None and no["looked"] > 100 and sum(v for k, v in no.items() if k != "looked") == no["looked"]


def test_one_hand_reaches_the_cap_and_the_mouth():
    tab, here, turned = CS.reach_of("unitree_g1d_dex3"), [(0.0, 0.0, 0.0)], [(0.0, 0.0, math.pi / 2)]
    assert tab and CS.one_hand(tab, here, (0.65, 0.10, 0.93), (0.65, 0.0, 1.07)) and CS.one_hand(None, here, (9, 9, 9), (0, 0, 0))
    assert not CS.one_hand(tab, here, (1.30, 0.0, 0.93), (0.65, 0.0, 1.07))
    assert CS.one_hand(tab, turned, (0.10, 0.65, 0.93), (0.0, 0.65, 1.07)) and not CS.one_hand(tab, turned, (0.0, 1.30, 0.93), (0.0, 0.65, 1.07))


def world(lab, monkeypatch, on):
    """set_caps itself on the same bench."""
    ga = NS(_write_pose=lambda _i, n, p, q: lab.poses.__setitem__(n, (tuple(p), tuple(q))), _vel=lambda _i, _n: (0.0, 0.0), KICK_W_RAD_S=1.0)
    monkeypatch.setattr(A, "_god", lambda: (ga, None, None))
    monkeypatch.setattr(A, "_jaws_shut", lambda *a, **k: None)
    sc = NS(on=[on], seat_pose_w=lambda: ([(0.65, 0.0, 1.05)], [(0, 0, 0, 1)]))
    sc.set_value = lambda v: sc.on.__setitem__(0, v.value["action"] == "close")
    lab.poses["b1_cap"] = ((0.65, 0.0, 1.05), (0, 0, 0, 1))
    lab.inner.__dict__.update(env_index=0, dt=0.01, P=lambda _n: sc, hold=lambda _s: None)
    lab.inner.scene.__dict__.update(target=lambda *_a: NS(station="pads"), cap_target=lambda *_a, **_k: (_ for _ in ()).throw(KeyError("no cap pad")))
    lab.port.Q = NS(submit=lambda f, timeout=0: f())


def test_the_helpers_uncap_takes_it_and_says_so(lab, monkeypatch):
    world(lab, monkeypatch, True)
    r = A.set_caps(lab.port, {"bottle": "off"})["bottle"]
    assert r["ok"] and "every side" in r["cap_room"] and r["cap_at"] == r["cap_room"] and gap(lab.poses["b1_cap"][0]) >= 0.045


def test_off_the_helper_does_as_before(lab, monkeypatch):
    monkeypatch.setenv(CS.SWITCH, "0")
    world(lab, monkeypatch, True)
    r = A.set_caps(lab.port, {"bottle": "off"})["bottle"]
    assert "cap_room" not in r and r["cap_at"] == "beside it, 94 mm" and "_caps_laid" not in lab.inner.__dict__


def test_a_cap_that_became_crowded_is_laid_anew_only_when_the_helper_laid_it(lab, monkeypatch):
    world(lab, monkeypatch, True)
    A.set_caps(lab.port, {"bottle": "off"})
    x, y, z = lab.poses["b1_cap"][0]
    row = {"verb_class": "recap", "item": "bottle"}
    assert not A.cap_along(lab.port, row).get("crowded") and lab.poses["b1_cap"][0][:2] == (x, y)           # room: it stays
    lab.boxes += [(x - 0.02, x + 0.02, y + 0.036, y + 0.10, 1.05, "/env_0/a"), (x - 0.10, x - 0.036, y - 0.02, y + 0.02, 1.05, "/env_0/b"), (x + 0.036, x + 0.10, y - 0.02, y + 0.02, 1.05, "/env_0/c")]
    laid = lab.inner._caps_laid.pop("b1_cap")
    assert not CS.crowded(lab.port, "b1")                                                                   # the robot laid it: not touched
    lab.inner._caps_laid["b1_cap"] = laid
    assert CS.crowded(lab.port, "b1")
    r = A.cap_along(lab.port, row)
    assert r["crowded"] and math.dist(lab.poses["b1_cap"][0][:2], (x, y)) > 0.05 and not CS.crowded(lab.port, "b1")
