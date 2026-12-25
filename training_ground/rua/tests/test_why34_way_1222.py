"""a slim tube in the hand and an opening it belongs into (the NMR rack of lab 4: 0 of 18 tubes came to stand in it).  The way finder
(rua/bodies/_twohand/around.py) lets it slide along its own axis through the opening, and no longer leads it across a plate only 3 mm thick; the helper hands a tube over upright."""
import math
import types

import numpy as np
import pytest

pytest.importorskip("warp")
from rua.tests.test_around_1222 import BENCH, Z0, box, finder, mover, palm_down, rod, with_hand_at  # noqa: E402

TOP, X, Y = 0.90, 0.40, 0.30                                                     # the plate's middle height, the hole
LONG, R_TUBE, HOLE, THICK = 0.178, 0.0025, 0.0036, 0.003                         # an NMR tube, half a hole, the plate


def plate(x=X, y=Y):
    """A plate 3 mm thick with one square hole."""
    w = 0.05
    return [box("/r/rack/a", -1, (x - HOLE - w / 2, y, TOP), (w, 2 * w, THICK)), box("/r/rack/b", -1, (x + HOLE + w / 2, y, TOP), (w, 2 * w, THICK)),
            box("/r/rack/c", -1, (x, y - HOLE - w / 2, TOP), (2 * HOLE, w, THICK)), box("/r/rack/d", -1, (x, y + HOLE + w / 2, TOP), (2 * HOLE, w, THICK))]


def tube(foot, lean_deg=0.0):
    name, body, kind, size, m = rod("/r/tube/glass", 0, (0, 0, 0), R_TUBE, LONG)
    a = math.radians(lean_deg)
    m[:3, :3] = [[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]]
    m[3, :3] = np.array([*foot[:2], foot[2] - Z0]) + 0.5 * LONG * m[2, :3]
    return (name, body, kind, size, m)


def ask(foot, move, lean_deg=0.0, rack=None):
    """The finder's word on a straight move of the left hand (palm down) by `move` with a tube in it whose foot is at `foot` now."""
    grip = np.array(foot) + [0.0, 0.0, 0.165]
    F = finder([BENCH] + (plate() if rack is None else rack) + [tube(foot, lean_deg)], ["/r/tube"])
    q, J, h = with_hand_at(F, "left", grip), F.b["arms"]["left"], F.b["palms"]["left"]
    mv, R = mover(F, q, J), palm_down("left")
    x, path = np.array([q[n] for n in J]), []
    for s in np.linspace(0.0, 1.0, 25):
        near = np.array([x] + [x + d for d in np.random.default_rng(0).normal(0.0, 0.15, (15, len(J)))])
        g = np.repeat((grip + s * np.array(move) - [0, 0, Z0])[None], len(near), 0)
        s_, ok = mv.solve(near, [h], [(g, np.repeat(R[None], len(near), 0))], np.array([F.b["cost"].get(n, 1.0) for n in J]), iters=100)
        assert ok.any()
        x = min((v for v, o in zip(s_, ok) if o), key=lambda v: float(np.abs(v - x).max()))
        path.append(x)
    p, R0 = mv.at(mv.fk(np.array(path[:1])), "left_hand_palm_link", (0.0, 0.0, 0.0))
    kw = dict(held={"left": ["/r/tube"]}, palm_w={"left": (R0[0], p[0])})
    w = F.way(J, q, np.array(path), [("left", grip + np.array(move) - [0, 0, Z0], R)], (np.eye(3), np.zeros(3)), limit_s=4.0, **kw)
    return w, F, q, J, kw


@pytest.mark.parametrize("lean", [0.0, 1.5])
@pytest.mark.parametrize("down", [(TOP + 0.02, -0.06), (TOP - 0.02, -0.04), (TOP - 0.05, 0.08)])            # into the hole, further down in it, up and out of it
def test_a_tube_goes_through_its_hole(down, lean):
    z, dz = down
    at_plate = math.tan(math.radians(lean)) * max(0.0, TOP - z)                    # it leans about the hole, not about its foot
    w, *_ = ask((X - at_plate, Y, z), (0.0, 0.0, dz), lean)
    assert w is None, w and w.info


def test_beside_the_hole_the_plate_is_in_the_way():
    w, *_ = ask((X + 0.02, Y, TOP + 0.02), (0.0, 0.0, -0.06))
    assert w is not None and w.info["in_the_way"]


def rubs(w, F, q, J, kw):
    """Where on the plate (mm beside the hole) the tube touches anything along the way, and how deep the foot is at its end."""
    mv, sc = F.picture(J, q, (np.eye(3), np.zeros(3)), kw["held"], kw["palm_w"])
    Q, _s = F._dense(mv, np.array(w.Q), np.array([F.b["lever"][n] for n in J]))
    d = np.array(sc.pairs(Q), float)[:, sc.is_held].min((1, 2))
    P, R = mv.at(mv.fk(Q), *F.b["palms"]["left"])
    foot = np.array([p + r @ R[0].T @ np.array([0.0, 0.0, -0.165]) for p, r in zip(P, R)])
    return 1e3 * np.hypot(foot[:, 0] - X, foot[:, 1] - Y)[d < -0.0005], foot[-1] + [0, 0, Z0]


@pytest.mark.parametrize("foot,move,lean", [((X - 0.12, Y, TOP - 0.02), (0.12, 0.0, 0.0), 0.0), ((X - 0.12, Y, TOP + 0.03), (0.12, 0.0, -0.08), 0.0),
                                            ((X - 0.12, Y, TOP + 0.03), (0.12, 0.0, -0.08), 2.0), ((X, Y, TOP - 0.05), (-0.12, 0.0, 0.0), 0.0)])
def test_a_tube_is_not_led_across_a_thin_plate(foot, move, lean):
    """From in front of the rack to its place in the hole, and out of the hole to the front: over the plate and along the tube's own axis; never through 3 mm of plate because that is "not deep"."""
    w, *rest = ask(foot, move, lean)
    assert w is not None and w.Q is not None and not w.goals and "along its own axis" in w.info["way"], w and w.info
    off, end = rubs(w, *rest)
    assert not len(off) or off.max() < 8.0, off.round(1).tolist()
    assert np.allclose(end, np.array(foot) + move, atol=0.002)


def test_an_askew_tube_further_down_in_its_hole_is_not_led_around_the_rack():
    assert ask((X, Y, TOP + 0.02), (0.0, 0.0, -0.06), 5.0)[0] is None            # (before: 0.38 m around)
    assert ask((X - 0.005, Y, TOP - 0.02), (0.0, 0.0, -0.04), 8.0)[0] is None    # (before: "went around" though it stood in the hole)


def test_a_bottle_does_not_slide():
    """Only a long thing goes into openings: a bottle on its way into a wall is stopped as before."""
    F = finder([BENCH, rod("/r/bottle/glass", 0, (X, Y, 1.0), 0.03, 0.12)], ["/r/bottle"])
    assert not np.abs(F._line_of(np.array([[0.0, 0.0, z, 0.02] for z in np.linspace(-0.04, 0.04, 9)] + [[0.03, 0.0, 0.0, 0.01], [-0.03, 0.0, 0.0, 0.01]]))).any()
    u = F._line_of(np.array([[0.0, 0.0, z, R_TUBE] for z in np.linspace(-0.08, 0.08, 60)]))
    assert abs(abs(u[2]) - 1.0) < 1e-6


def test_only_a_tube_is_set_upright_in_the_hand(monkeypatch):
    from rua.host2.labtask import assist as AS

    spec = {"tube": {"height_m": 0.178, "radius_m": 0.0025}, "bottle": {"height_m": 0.12, "radius_m": 0.03}}
    X_ = types.SimpleNamespace(asset_spec=lambda a: spec[a])
    mod = types.ModuleType("matterix_tasks.chemlab_embodied")
    mod.crosswalk = X_
    import sys

    monkeypatch.setitem(sys.modules, "matterix_tasks", types.ModuleType("matterix_tasks"))
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied", mod)
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied.crosswalk", X_)
    inner = types.SimpleNamespace(scene=types.SimpleNamespace(assets={"t": "tube", "b": "bottle"}))
    assert AS._slender(inner, "t") and not AS._slender(inner, "b") and not AS._slender(inner, "gone")


# ------------------------------------------------------------------------------------------------ the free space round a thing in a holder
def test_free_space_is_measured_where_the_thing_stands_free(monkeypatch):
    """An NMR tube in its rack: at half its height the rays went under the rack's handle plate, 35 mm behind the part a hand can get at, so the text said "more than 400 mm" and every hand met it."""
    from rua.skills import _facts as FA
    seen = []
    monkeypatch.setattr(FA, "at", lambda s, p: [round(float(c), 3) for c in p])
    monkeypatch.setattr(FA, "holder_top", lambda s, base, top, r, skip: {"name": "rack", "z": 1.06} if base[0] == 0.5 else None)
    monkeypatch.setattr(FA, "space", lambda s, what, top, axis, r, mid, skip, mm: seen.append((round(float(mid[2]), 4), round(mm))) or f"Free space around {what} (x forward, y left; from its wall, {mm:.0f} mm above its base): nothing.")
    base = np.array([0.5, 0.0, 0.94])
    d = dict(n="t", base=base, top=base + [0, 0, 0.18], axis=np.array([0, 0, 1.0]), r=0.0025, h=0.18, tilt=1.0, held=False, cap=None, spec={})
    s = FA.item_space(None, "t", d)
    assert seen == [(1.09, 150)] and "150 mm above its base, where it is free of rack)" in s
    for other in (dict(d, base=base + [0.3, 0, 0], top=base + [0.3, 0, 0.18]), dict(d, held=True), dict(d, r=0.04), dict(d, tilt=40.0)):          # on the bench, in a hand, a bottle, lying: half its height, as before
        seen.clear()
        assert "where it is free" not in FA.item_space(None, "t", other) and seen == [(1.03, 90)]


# ------------------------------------------------------------------------------------------------ the round end of a tube
def test_only_the_flat_end_of_a_tube_is_replaced_by_a_ball(monkeypatch):
    from rua.host2.room import round_ends as RE

    tube_ = [("disc", 0.0, 0.0015)] + [(f"cone{i}", 0.0009, 0.0026) for i in range(8)] + [(f"wall{i}", 0.0021, 0.170) for i in range(8)] + [("mouth", 0.170, 0.178)]          # as the build has it
    assert RE.end_pieces(tube_, 0.0, 0.0025) == ["disc"] + [f"cone{i}" for i in range(8)]
    assert RE.end_pieces([("one", 0.0, 0.178)], 0.0, 0.0025) == []                                      # one hull: nothing to replace
    assert RE.end_pieces([("disc", 0.0, 0.0015), ("wall", 0.02, 0.17)], 0.0, 0.0025) == []              # a ball would not reach the wall
    assert RE.install(None, {}) == {} and RE.install(None, None) == {}                                  # not asked for: nothing
    monkeypatch.setenv("HOST2_ROUND_ENDS", "0")
    assert RE.install(None, {"round_ends": ["nmr_tube_*"], "items": {"nmr_tube_1": {}}}) == {}          # switched off: nothing is touched


def test_lab_4_asks_for_round_tubes_and_has_no_rear_row():
    import json
    from pathlib import Path

    d = Path(__file__).resolve().parents[1] / "host2/room"
    inv = json.loads((d / "inventories/l6_lab4_sensitiser_qc_photoox.json").read_text())
    assert inv["round_ends"] == ["nmr_tube_*"] and {k for k in inv["add"] if k.startswith("nmr_tube_")} == {f"nmr_tube_{k}" for k in range(1, 7)}
    assert "RE.install(r[\"inner\"], inv)" in (d / "port.py").read_text()
