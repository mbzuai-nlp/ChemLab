"""12-22: how finely a pour is measured; how a flat spatula stands in its hole; a spatula has no plunger."""
from rua import where as WH
import importlib.util
import math
import os
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from robot_harness.core.paths import setup_chemlab

from rua.tests import needs  # noqa: E402
needs.lab()
setup_chemlab()

BOTTLE = "labware.duran_gl45_1000ml_clear"
POUR_CHECK = os.path.join(str(WH.SNAPSHOT), "matterix_root/source/"
                          "matterix_tasks/matterix_tasks/chemlab_embodied/pour_check.py")


def _pour_model(monkeypatch):
    """the build's own liquid model, loaded alone (no simulator)"""
    if not os.path.exists(POUR_CHECK):
        pytest.skip("no build on this machine")
    sp = importlib.util.spec_from_file_location("pour_check_alone", POUR_CHECK)
    PC = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(PC)
    if PC.profile(BOTTLE) is None:
        pytest.skip("no labware data on this machine")
    pkg = NS(pour_check=PC)
    monkeypatch.setitem(sys.modules, "matterix_tasks", NS(chemlab_embodied=pkg))
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied", pkg)
    return PC


def _watch(monkeypatch, asked, fill=947.0, end=76.0, step=0.02):
    """the bottle tilted from upright to `end` in small steps, the watch asked at each"""
    PC = _pour_model(monkeypatch)
    from rua.skills.pour.judge import PourWatch

    at = [0.0]
    inner = NS(scene=NS(assets={"s": BOTTLE, "t": BOTTLE}), pose=lambda n: ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)), tilt_deg=lambda q: at[0])
    w = PourWatch(inner, "s", "t", fill, asked) if asked is not None else PourWatch(inner, "s", "t")
    pr, worst = PC.profile(BOTTLE), 0.0
    left = lambda d: min(fill, 1e6 * PC.retained_m3(pr, math.radians(d)))      # noqa: E731
    while at[0] < end:
        at[0] += step
        w.sample()
        out = fill - left(at[0])
        if 0.0 < out <= 12.0:
            worst = max(worst, abs(left(w.max_tilt) - left(at[0])))
    return w, worst


def test_the_amount_that_left_is_known_much_finer_than_the_accepted_band(monkeypatch):
    w, worst = _watch(monkeypatch, {"asked_ml": 10.0, "sd": None, "kind": "volume"})
    assert worst < 0.7                                   # one 0.02 deg step of this full bottle is 0.6 mL; asked 10 +- 0.6 mL
    assert len(w.track) < 420                            # 0.25 deg while nothing flows, fine for the asked amount only, coarse after it
    _, coarse = _watch(monkeypatch, None)
    assert coarse > 5.0                                  # as it was: up to 8 mL of a full bottle unseen


def test_entries_only_at_new_largest_tilts(monkeypatch):
    w, _ = _watch(monkeypatch, {"asked_ml": 20.0, "sd": None, "kind": "volume"})
    t = [e[0] for e in w.track]
    assert t == sorted(t) and len(set(t)) == len(t)


def test_a_flat_blade_faces_the_robot_and_stands_as_before(monkeypatch):
    from rua.host2.room import place as P

    build = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])       # the build's: x of the tool up, its flat's normal sideways (+y)
    for kind in ("spatula", "microspatula", "longspatula"):
        R = np.array(P._flat_to_front(kind, build))
        assert np.allclose(R[:, 0], build[:, 0]) and abs(R[0, 2]) > 0.999 and np.isclose(np.linalg.det(R), 1.0)
    for kind in ("spoon", "tweezers", "pipette", "capillary", None):
        assert np.allclose(P._flat_to_front(kind, build), build)
    monkeypatch.setenv("HOST2_SPATULA_FRONT", "0")
    assert np.allclose(P._flat_to_front("spatula", build), build)


def _actuated(verb):
    from rua.host2 import session as S

    done = []
    ad = NS(physics_dt=1 / 120.0, actuate_motion=lambda bs, a, n: done.append("thumb") or {"thumb_stroke": {}}, hold=lambda bs, n: done.append("still"))
    tu = NS(verb=verb, events=[{"effect": "loaded"}], actuate=lambda tool, action: {"status": "done"})
    cls = next(c for c in vars(S).values() if isinstance(c, type) and "_actuate2" in vars(c))
    out = cls._actuate2(NS(tooluse=tu, ad=ad, bs=None), {"hand": "right", "tool": "t", "action": "draw"})
    return done, out


def test_a_spatula_is_held_still_and_a_pipette_gets_its_thumb():
    done, out = _actuated("scrape")
    assert done == ["still"] and out["effect"] == "loaded" and "thumb_stroke" not in out
    assert _actuated("pipette")[0] == ["thumb"]


# ------------------------------------------------------------------------------------------------- the scrape's facts (rua/skills/scrape/facts.py)
SPEC = {  # the Bochem 3345 as the build has it (tool_specs.LONGSPATULA): along x from the spoon to the flat blade
    "parts": {"rod": ("box", (-0.043, 0.0, 0.0015), (0.146, 0.003, 0.003)), "blade": ("box", (0.0525, 0.0, 0.0003), (0.045, 0.005, 0.0006)),
              "spoon": ("box", (-0.1205, 0.0, 0.00075), (0.009, 0.005, 0.0015))},
    "spoon_m": (-0.1205, 0.0, 0.00075), "spoon_half_len_m": 0.0045, "spoon_r_m": 0.0025, "mass_kg": 0.0093}


def test_a_spatula_is_said_by_what_it_is_along_its_length():
    from rua.skills.scrape import facts as SF

    assert SF.shape_words(SPEC, "forward and back") == ("the rod, 3 mm across, to 150 mm, then a flat blade, 5 mm wide and 0.6 mm thick, to its end at 196 mm "
                                                        "(its flat sides face forward and back)")
    s = SF.spans(SPEC)
    assert abs(s["blade"][0] - 0.1505) < 1e-9 and abs(s["blade"][1] - 0.1955) < 1e-9
    spoon = dict(SPEC, parts={"rod": SPEC["parts"]["rod"], "spoon": ("cyl", (-0.0705, 0.0, 0.00125), (0.0045, 0.0025))})      # no blade: the rod is what is held
    assert SF.shape_words(spoon) == "the rod, 3 mm across, to 150 mm (its end)"


def test_the_same_place_is_said_once_for_all_the_loads():
    from rua.skills.scrape import facts as SF

    def row(kind, cid, k, z):
        return {"kind": kind, "cid": cid, "loads": [k], "z0": z, "z1": z + 0.016, "x": 0.445 if kind == "draw" else 0.59, "y": 0.175}

    rows = [r for k in range(1, 11) for r in (row("draw", "watch_glass_1", k, 0.754), row("release", "vial_3", k, 0.820))]
    g = SF.grouped(rows)
    assert [(p["kind"], p["loads"]) for p in g] == [("draw", list(range(1, 11))), ("release", list(range(1, 11)))]
    assert SF.loads_words(g[0]["loads"], 10) == ""
    # the powder sinks by the load: heights that differ by more than 2 mm are two places, each with its loads
    g = SF.grouped([row("draw", "jar", 1, 0.754), row("draw", "jar", 2, 0.7535), row("draw", "jar", 3, 0.750), row("draw", "jar", 4, 0.7495)])
    assert [p["loads"] for p in g] == [[1, 2], [3, 4]] and g[0]["z0"] == 0.754 and g[0]["z1"] == 0.7695
    assert SF.loads_words([1, 2, 3, 5], 6) == " (loads 1 to 3, 5)" and SF.loads_words([4], 6) == " (load 4)"


def test_the_reach_is_one_line():
    from rua.skills.scrape import facts as SF

    got = {("right", "palm left"): ["the stand", "a", "b"], ("right", "palm down"): ["the stand", "a", "b"], ("left", "fingers down"): ["a"]}
    s = SF.reach_words(got, ["the stand", "a", "b"])
    assert "right hand palm left or palm down: all of them; left hand fingers down: a." in s and "no hand" not in s
    assert SF.reach_words({}, ["the stand", "a"]) == "no hand gets to the stand, a from here."
    assert SF.reach_words({("left", "palm right"): ["a"]}, ["the stand", "a"]).endswith("left hand palm right: a; no hand gets to the stand from here.")


def test_a_scoop_height_said_is_one_the_spoon_can_have():
    from rua.skills import _facts as F

    # a thin layer on a watch glass: 754 .. 770 mm is accepted, the floor at 766 mm holds the end of the spoon, its middle is 4.5 mm above that
    z = F.above_floor(0.754, 0.770, 0.7665, SPEC)
    assert abs(z[0] - 0.771) < 1e-9 and abs(z[1] - 0.775) < 1e-9
    assert F.above_floor(0.800, 0.816, 0.750, SPEC) == (0.800, 0.816)                   # a deep bottle: as the lab's rule says it


def test_a_hold_on_the_flat_blade_is_a_hold_for_the_reward():
    from types import SimpleNamespace as NS

    import numpy as np
    from rua.skills.pipette import reward as PR

    t = NS(name="tool_longspatula_bench", tool=NS(spec=SPEC, grip_width_m=0.003))
    work, grip = np.array([0.0, 0.0, 0.8]), np.array([0.0, 0.0, 0.8 + 0.1505])
    c, _R, half = PR.stem(None, t, grip, work)
    lo, hi = c[2] - half[2], c[2] + half[2]
    assert abs(lo - (0.8 + 0.4 * 0.1505)) < 1e-9 and abs(hi - (0.8 + 0.1955)) < 1e-9         # to the end of the blade
    p = NS(name="tool_pipette_bench", tool=NS(spec={"parts": {"shaft": ()}}, grip_width_m=0.02))
    c, _R, half = PR.stem(None, p, grip, work)
    assert abs(c[2] + half[2] - (0.8 + 1.1 * 0.1505)) < 1e-9                                 # a pipette: as before


def test_nip_on_a_thin_tool_is_aimed_where_its_tips_meet():
    from rua.bodies.unitree_g1d_dex3 import closing as C, manual as M, spec as S

    assert M.points("scrape")["nip"] == list(C.SHUT_AT["nip"]) and M.points("pick")["nip"] == M.points()["nip"] == C.grip_from_point("nip")
    assert {k: v for k, v in M.points("scrape").items() if k != "nip"} == {k: v for k, v in M.points("base").items() if k != "nip"}
    if not hasattr(C, "_pad"):
        pytest.skip("this version of the hand's model does not give the pads")
    pads = [(C._pad("nip", i / 50, "thumb"), C._pad("nip", i / 50, "index")) for i in range(51)]
    a, b = min(pads, key=lambda p: float(np.linalg.norm(p[0] - p[1])))
    assert S.OPPOSING["nip"] == ("index",) and np.linalg.norm(a - b) < 0.002 and np.allclose(0.5 * (a + b), C.SHUT_AT["nip"], atol=6e-4)


# ------------------------------------------------------------------------------------------------- a pour of a few mg of dry powder (rua/skills/pour/judge.py)
BOAT, PLATE = "labware.haldenwanger_alsint_boat_87x17x9", "labware.rigaku_glass_holder_0p2mm"


def _tipped(monkeypatch, asset, fill, end=115.0, solid=True, off_from=None, off_mm=60.0):
    """`asset` with `fill` mL tipped about its lip over a wide mouth, from upright to `end` deg; from `off_from` deg on the lip is off_mm beside the mouth's axis"""
    PC = _pour_model(monkeypatch)
    from rua.skills.pour.judge import PourWatch

    pr = PC.profile(asset)
    if pr is None:
        pytest.skip("no labware data on this machine")
    now = [0.0]

    def pose(n):
        if n == "t":
            return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)
        th = math.radians(now[0])                                               # tilt about +x: the lip goes to -y
        ax, dn = np.array([0.0, -math.sin(th), math.cos(th)]), np.array([0.0, -math.cos(th), -math.sin(th)])
        lip = np.array([0.0, 0.0, 0.5]) + (np.array([1e-3 * off_mm, 0.0, 0.0]) if off_from is not None and now[0] >= off_from else 0.0)
        return tuple(lip - pr["z_lip"] * ax - pr["r_lip"] * dn), (math.sin(th / 2), 0.0, 0.0, math.cos(th / 2))
    inner = NS(scene=NS(assets={"s": asset, "t": BOTTLE}), pose=pose, tilt_deg=lambda q: now[0], held=lambda n: True, world=None)
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied.crosswalk", NS(asset_spec=lambda a: {}))
    sys.modules["matterix_tasks.chemlab_embodied"].crosswalk = sys.modules["matterix_tasks.chemlab_embodied.crosswalk"]
    monkeypatch.setattr(PC, "opening", lambda a: (0.45, 0.022))
    plan = {"all": True, "solid": solid, "src_solid_g_before": 0.058}
    w = PourWatch(inner, "s", "t", fill, {"asked_ml": None, "sd": None, "kind": "all"})
    while now[0] < end:
        now[0] += 0.5
        w.sample()
    return w.readout({"plan": plan, "args": ["--all"], "container": "s", "receiver": "t", "fill0": (fill, "record")})


def test_a_few_mg_of_powder_can_be_poured_and_are_judged(monkeypatch):
    for asset in (BOAT, PLATE):
        r = _tipped(monkeypatch, asset, 0.013)
        assert r["code"] == "OK" and r["success"] and abs(r["into_opening_ml"] - 0.013) < 1e-6 and r["lies_deg"] == 25.0, (asset, r)
        assert _tipped(monkeypatch, asset, 0.013, end=20.0)["code"] == "NO_FLOW"                                     # a dry powder lies still at 20 deg
        assert _tipped(monkeypatch, asset, 0.013, off_from=0.0)["code"] == "SPILLED"                                  # all of it beside the mouth
    r = _tipped(monkeypatch, BOAT, 0.013, end=70.0)
    assert r["code"] in ("NO_FLOW", "WRONG_AMOUNT") and not r["success"]                                              # not tipped far enough: most of it is still in the boat


def test_the_dust_left_in_a_crucible_can_be_tipped_out(monkeypatch):
    r = _tipped(monkeypatch, BOAT, 0.00004)
    assert r["code"] == "OK" and r["into_opening_ml"] == 0.00004 and r["drop_ml"] > 0.0


def test_a_liquid_and_a_whole_fill_of_two_drops_or_more_are_judged_as_before(monkeypatch):
    r = _tipped(monkeypatch, BOAT, 0.5, solid=False)
    assert r["code"] == "OK" and "drop_ml" not in r and "lies_deg" not in r and r["into_opening_ml"] == 0.5


def test_the_words_for_a_solid():
    from rua.skills import _facts as F
    from rua.skills._transfer import transfer_instruction as T

    p = {"container": "boat_1", "target": "waste", "all": True}
    assert T("pour", dict(p, solid=True)) == "Pour all of the solid from boat_1 (in the hand) into waste." and "all of the liquid" in T("pour", p)
    assert F.held_amount(0.013, {"solid": True, "src_solid_g_before": 0.058}) == "0.013 mL (58 mg of solid)" and F.held_amount(947.0, {}) == "947.0 mL"
