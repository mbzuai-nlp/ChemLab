"""HOST2_CLAMP_TRUE (rua/host2/clamp_reach.py): a bench clamp's place is told and judged by what the clamp takes hold of: 10 mm, 10 mm, 10 deg.  No simulator."""
from rua import where as WH
import ast
import importlib
import math
import pathlib
import re
import sys
from types import SimpleNamespace as NS

import pytest

from rua.host2 import clamp_reach as CR, true_seat as TS
from rua.skills import _facts as F, _now

from . import test_true_seats_1223 as T
from .test_rl_reward_1222 import claw, run
from .test_target_line_1222 import World, thing
from .test_true_seats_1223 import lab  # noqa: F401  (the fake catalogue; HOST2_TRUE_SEATS=1)

C1, ORIGIN = {"place": "hood_clamp", "position": "C1"}, (10.0, 20.0, 0.0)
BUILD = pathlib.Path(f"{WH.SNAPSHOT}/matterix_root/source/matterix_tasks/matterix_tasks/chemlab_embodied")


class ClampHold:
    """The build's signature (test_the_numbers_are_the_builds)"""

    def __init__(self, clamp, jaw_ids, obj, travel_m, radius_m, seat_local, *, width_tol_m=0.004, capture_m=0.010, capture_z_m=0.010, capture_tilt_deg=10.0):
        pass


@pytest.fixture(autouse=True)
def clamps(lab, monkeypatch):  # noqa: F811
    monkeypatch.setattr(sys.modules["matterix_tasks.chemlab_embodied"], "labware_clamp", NS(ClampHold=ClampHold), raising=False)
    monkeypatch.setitem(T.SPECS, "labware.nmr_tube", dict(radius_m=0.0025, stands_upright=False))
    monkeypatch.setitem(T.SPECS, "labware.vial_20ml", dict(radius_m=0.014, stands_upright=True))
    monkeypatch.setenv(CR.ENV, "1")


def room(dx=0.0, dz=0.0, tilt=0.0, to=C1, kind="clamp", seat=(0.0, 0.0, 0.0), asset="nmr_tube"):
    """The thing dx beside the place, the clamp turned a quarter with its seat 0.1 m before its root."""
    i = T.Inner(to, asset, dx=dx, dz=dz, tilt=tilt, kind=kind)
    i.t.scene_obj, h = "clamp_fume_hood", math.sqrt(0.5)
    root = [[T.REST[0] + ORIGIN[0] + seat[0], T.REST[1] + ORIGIN[1] - 0.1 + seat[1], T.REST[2] - 0.05 + seat[2]]]
    env = {"it": None, "clamp_fume_hood": NS(data=NS(root_link_pos_w=NS(torch=root), root_link_quat_w=NS(torch=[[0.0, 0.0, h, h]])))}

    class Scene(dict):
        env_origins = [ORIGIN]

    i.env, i.env_index = NS(scene=Scene(env)), 0
    i.scene.clamp_specs = lambda: {"clamp_fume_hood": {"place": "hood_clamp", "seat_local": (0.1, 0.0, 0.05), "travel_m": 0.07}}
    return i


def judged(**k):
    return T.J.check_place(room(**k), {"container": "it", "plan": {"to": C1}})


@pytest.mark.parametrize("dx,dz,tilt,ok", [(0.0, 0.0, 0.0, True), (0.0099, 0.0, 8.5, True), (0.011, 0.0014, 4.0, False), (0.017, 0.0, 6.0, False), (0.019, 0.0066, 7.0, False), (0.024, -0.0003, 8.0, False),
                                           (0.0, 0.012, 0.0, False), (0.0, 0.0, 12.0, False)])
def test_beside_the_clamp_is_not_in_it(monkeypatch, dx, dz, tilt, ok):
    """The four tubes that were let go 11 to 24 mm off (run4 k 313, 308, 304; next_g5 k 317) counted where they stood; what the clamp takes goes on counting."""
    r = judged(dx=dx, dz=dz, tilt=tilt)
    assert (r["code"], r["seat"]["limits"]) == ("OK" if ok else "MISPLACED", [10.0, 10.0, 10.0])
    monkeypatch.setenv(CR.ENV, "0")
    r = judged(dx=dx, dz=dz, tilt=tilt)
    assert r["code"] == "OK" and "seat" not in r


def test_a_vial_beside_the_seat_is_centred_by_the_jaws_and_counts():
    """run4 k 263: let go upright 11 to 16 mm off, done 3 of 3: as before."""
    r = T.J.check_place(room(dx=0.0163, asset="vial_20ml"), {"container": "it", "plan": {"to": C1}})
    assert r["code"] == "OK" and "seat" not in r


@pytest.mark.parametrize("why", ["off", "seats off", "a pad", "no clamp there", "on a stand", "another point", "stands by itself", "unreadable"])
def test_else_the_lab_rule(monkeypatch, why):
    i = room(kind="pad" if why == "a pad" else "clamp", seat=(0.0, 0.02, 0.0) if why == "another point" else (0.0, 0.0, 0.0), asset="vial_20ml" if why == "stands by itself" else "nmr_tube")
    if why == "off":
        monkeypatch.delenv(CR.ENV)
    if why == "seats off":
        monkeypatch.setenv(T.ENV, "0")
    if why == "no clamp there":
        i.scene.clamp_specs = lambda: {}
    if why == "on a stand":
        i.scene.clamp_specs = lambda: {"clamp_fume_hood": {"place": None, "seat_local": (0.1, 0.0, 0.05)}}
    if why == "unreadable":
        monkeypatch.setattr(sys.modules["matterix_tasks.chemlab_embodied"], "labware_clamp", NS(ClampHold=NS), raising=False)
    assert TS.tighten(i, "it", i.t, 0.04, 0.025, 15.0, C1) == (0.04, 0.025, 15.0)
    assert why == "unreadable" or CR.line(i, "it", i.t, "nmr_tube_5") is None


def test_one_number_for_text_live_line_and_reward(monkeypatch):
    monkeypatch.setenv("HOST2_LIMIT_WORDS", "1")
    monkeypatch.setenv("HOST2_TRUE_WORDS", "1")
    i = room(dx=0.024)
    w = World(monkeypatch, "place", thing(list(T.REST)), ctx={"plan": {"to": C1}, "container": "it"})
    w.item.update(n="it", spec=T.SPECS["labware.nmr_tube"], h=0.178)
    w.sess.inner = i
    now = _now.measure(w.sess, {}, dict(across_m=0.024, above_m=0.0, tilt_deg=8.0))
    assert now["place"]["tol_mm"] == pytest.approx([10.0, 10.0]) and now["place"]["lean_max"] == 10.0
    s = _now.text(now)
    assert "24 mm sideways (asked: at most 10)" in s, s
    for f in [f for f in dir(F) if callable(getattr(F, f)) and f.endswith("_line")] + ["place_beside", "hand_at", "standing_there", "space", "parts_of", "furnace_slot", "furnace_hook", "_stage_clip_lines"]:
        monkeypatch.setattr(F, f, lambda *a, **k: None)
    monkeypatch.setattr(F, "_of_step", lambda sess, ctx: "it")
    monkeypatch.setitem(sys.modules, "rua.isaac.step_facts", NS(_boat_lines=None, _tongs_lines=None))
    first = lambda: "\n".join(x for x in F.place(NS(inner=i, ctx={}), {"container": "it", "plan": {"to": C1}}, {}) if x)  # noqa: E731
    text = first()
    assert re.search(r"within 10 mm sideways and 10 mm in height, tilted less than 10 deg", text), text
    assert ("This place is a clamp: its jaws close on it by themselves while the hand still holds it, once its base centre is within 10 mm sideways and 10 mm in height of that point and it leans less than "
            "10 deg; further off they stay open.") in text and "own record" not in text
    monkeypatch.setenv(CR.ENV, "0")
    text = first()
    assert "within 40 mm sideways and 25 mm in height, tilted less than 15 deg" in text and "at the clamp's place by the clamp's own record" in text
    monkeypatch.setenv(CR.ENV, "1")
    from rua.skills import _reward as RW
    monkeypatch.setattr(RW.CH, "scene_name", lambda inner, cid: cid)
    monkeypatch.setattr(RW.CH, "_local_corners", lambda inner, n: [[x, y, z] for x in (-0.003, 0.003) for y in (-0.003, 0.003) for z in (0.0, 0.17)])
    stage = lambda dx: run("place", room(dx=dx), [claw([0.5, 0, 1.2])], {"success": False, "code": "X"}, {}, container="it", plan={"to": C1})["stage"]  # noqa: E731
    assert (stage(0.0099), stage(0.0101), stage(0.024)) == ("release", "let_go", "let_go")
    monkeypatch.setenv(CR.ENV, "0")
    assert stage(0.024) == "release"


def test_only_the_step_s_own_place_is_told_as_beside(monkeypatch):
    """A tube on a pad while the step asks for the clamp: neither place names an instrument, and the pad's name stays."""
    i, pad = room(dx=0.3), {"place": "hood_pad", "position": "P2"}
    monkeypatch.setattr(F, "item", lambda sess, cid: {"n": "it"})
    monkeypatch.setattr(sys.modules["rua.skills._reward"], "base_point", lambda inner, n: [T.REST[0] + i.dx, T.REST[1], T.REST[2]])
    sess = NS(inner=i, ctx={"container": "it", "plan": {"to": C1}}, tongs=None)
    assert _now._at(sess, "it", (pad, "hood_pad:P2", {})) == F.at_place((pad, "hood_pad:P2", {}))
    i.dx = 0.024
    assert _now._at(sess, "it", (dict(C1), "hood_clamp:C1", {})) == "beside hood_clamp:C1 (24 mm from its centre)"


def test_the_rule_of_the_verb_names_the_clamp(monkeypatch):
    import rua.skills.place as P
    try:
        assert "(a well, a port, a clamp, a balance's pan)" in importlib.reload(P).PACK.success
        monkeypatch.setenv(CR.ENV, "0")
        s = importlib.reload(P).PACK.success
        assert TS.RULE in s and "a clamp, a balance" not in s
    finally:
        monkeypatch.undo()
        importlib.reload(P)


@pytest.mark.skipif(not BUILD.is_dir(), reason="the build is not on this machine")
def test_the_numbers_are_the_builds():
    """What the clamp of the build takes: its class's defaults, no caller gives others, and the step that closes the jaws in a hand asks the same."""
    f = next(n for c in ast.parse((BUILD / "labware_clamp.py").read_text()).body if getattr(c, "name", "") == "ClampHold" for n in c.body if getattr(n, "name", "") == "__init__")
    got = {a.arg: d.value for a, d in zip(f.args.kwonlyargs, f.args.kw_defaults)}
    assert (got["capture_m"], got["capture_z_m"], got["capture_tilt_deg"]) == (0.010, 0.010, 10.0) == tuple(CR.take()[k] for k in ("side", "up", "lean"))
    s = (BUILD / "executor.py").read_text()
    assert 'geom = rel["radial_mm"] < 10.0 and abs(rel["dz_mm"]) < 10.0 and rel["tilt_deg"] < 10.0' in s and "capture_z_m=" not in s
