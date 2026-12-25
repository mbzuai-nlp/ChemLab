"""a hollow vessel that stands in the straight way in is told as standing in the way, not as something left and right of a free lane (Parr's reactor room: hood_pad:P5 stands behind the
500 mL bottle on P3; "on its left methanol_hplc_500ml from y 0.44 on, on its right methanol_hplc_500ml from y 0.40 on")."""
import math
import types

import numpy as np
import pytest

from rua.skills import _facts as F

P3, R_OUT, R_IN, TOP = (0.417, 0.42), 0.043, 0.039, 1.081                                      # the bottle on hood_pad:P3 (action frame), its wall 4 mm


def _walls(o, d, name, c, r_out, r_in, top):
    """Level and upward rays against a hollow upright cylinder made of wall pieces (nothing in its cavity)."""
    hits = []
    ox, oy = o[0] - c[0], o[1] - c[1]
    rho = math.hypot(ox, oy)
    if d[2] > 0.5:
        return [(top - o[2], name, name)] if rho < r_out and o[2] < top else []
    if o[2] > top:
        return []
    if r_in <= rho <= r_out:
        return [(0.0, name, name)]
    b = ox * d[0] + oy * d[1]
    for r in ((r_in,) if rho < r_in else (r_out,)):
        q = b * b - (rho * rho - r * r)
        if q >= 0:
            t = (-b + math.sqrt(q)) if rho < r_in else (-b - math.sqrt(q))
            if t > 0:
                hits.append((t, name, name))
    return hits


def _look(monkeypatch, things, vessels, p):
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB
    monkeypatch.setattr(F, "at", lambda s, q: [float(v) for v in q])
    monkeypatch.setattr(F, "front_x", lambda s: 0.28)
    monkeypatch.setattr(OB, "T_world_base", lambda i: np.eye(4))
    monkeypatch.setattr(OB, "env_origin", lambda i: (0.0, 0.0, 0.0))
    monkeypatch.setattr(CL, "_skip", lambda i, n: [])
    monkeypatch.setattr(CL, "_rays", lambda o, d, far: sorted(h for t in things for h in t(o, d) if h[0] <= far))
    monkeypatch.setattr(CL, "body_label", lambda path, coll="": path)
    sess = types.SimpleNamespace(inner=types.SimpleNamespace(scene=types.SimpleNamespace(containers={v: v for v in vessels})))
    return F.way_in(sess, p)


BOTTLE = lambda o, d: _walls(o, d, "methanol_hplc_500ml", P3, R_OUT, R_IN, TOP)      # noqa: E731


def test_the_bottle_before_the_place_is_in_the_way(monkeypatch):
    monkeypatch.setenv("HOST2_TRUE_WORDS", "1")
    r = _look(monkeypatch, [BOTTLE], ["methanol_hplc_500ml"], (0.537, 0.42, 0.94))
    assert [q[:2] for q in r] == [("in the way", "methanol_hplc_500ml")]
    assert 0.37 <= r[0][3] <= 0.40 and 0.43 <= r[0][4] <= 0.46
    monkeypatch.setattr(F, "way_in", lambda *a: r)
    t = F.way_in_line(types.SimpleNamespace(), [("the place", (0.537, 0.42, 0.94))])
    assert "(y 0.42, z 0.94): in the way itself methanol_hplc_500ml (at x 0.3" in t and "on its left" not in t


def test_beside_the_way_and_frames_stay_as_they_were(monkeypatch):
    monkeypatch.setenv("HOST2_TRUE_WORDS", "1")
    r = _look(monkeypatch, [BOTTLE], ["methanol_hplc_500ml"], (0.60, 0.33, 0.94))                    # the bottle stands to the left of this way
    assert [q[:2] for q in r] == [("on its left", "methanol_hplc_500ml")]
    frame = lambda o, d: [(abs((0.36 if d[1] > 0 else -0.36) - o[1]), "hood", "hood")] if abs(d[1]) > 0.5 and o[0] > 0.44 else []      # noqa: E731 - a hood's side posts: a way through, no vessel
    r = _look(monkeypatch, [frame], ["methanol_hplc_500ml"], (0.60, 0.0, 0.94))
    assert sorted(q[0] for q in r) == ["on its left", "on its right"]


@pytest.mark.parametrize("env", ["0", None])
def test_without_the_true_words_as_before(monkeypatch, env):
    monkeypatch.delenv("HOST2_TRUE_WORDS", raising=False) if env is None else monkeypatch.setenv("HOST2_TRUE_WORDS", env)
    r = _look(monkeypatch, [BOTTLE], ["methanol_hplc_500ml"], (0.537, 0.42, 0.94))
    assert {q[0] for q in r} == {"above it", "on its left", "on its right"}
