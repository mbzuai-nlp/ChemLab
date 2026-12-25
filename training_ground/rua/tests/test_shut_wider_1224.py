"""HOST2_SHUT_WIDER: a leaf that stands open wider than about 93 deg and is to be shut: the body stands so far to the grip's side that the hold which takes the leaf round is in the arm's reach."""
import math

import numpy as np
import pytest

from rua.host2.labtask import stand_clear as ST
from rua.tests import test_shut_stands_1223 as T


def _at(door, deg):
    (x, y), unit = T.ROWS[door]["hinge"], door.split(":")[0]
    ah, ac, _w, z = T.GRIP[unit]
    s = -1.0 if y > 0 else 1.0
    r, a = math.hypot(ah, ac), math.atan2(s * ac, ah) + s * math.radians(deg)
    return x, y, z, y + r * math.sin(a), y + s * ac, x + ah


@pytest.mark.parametrize("door", sorted(T.ROWS))
def test_at_ninety_nothing_moves_and_wider_the_grip_comes_in_reach(door):
    assert ST.wider(_at(door, 90)[3]) == 0.0
    for deg in (96, 98, 100):
        *_, z, g, shut_y, shut_x = _at(door, deg)
        to = ST.wider(g)
        assert to * g > 0.0 and abs(g - to) <= ST.WIDER_M and abs(to) <= ST.WIDER_MOST_M
        assert T._reach(shut_y - to, z) - shut_x >= 0.02, (door, deg)          # the shut leaf's grip stays in reach from there


def test_never_further_than_the_most_and_to_the_grip_s_side():
    assert ST.wider(0.43) == ST.wider(-0.43) == 0.0
    assert np.isclose(ST.wider(0.45), 0.04) and np.isclose(ST.wider(-0.45), -0.04)
    assert ST.wider(0.70) == ST.WIDER_MOST_M and ST.wider(-0.70) == -ST.WIDER_MOST_M


def test_the_grip_of_the_shut_leaf_stays_in_reach(monkeypatch):
    """the reach past the body's side is asked too: 10 mm past the shut grip or the body goes less far, or not at all (the right leaves of the narrow cabinets stand 0.40 m to the side already)."""
    import json
    from types import SimpleNamespace as NS

    from rua.skills import _facts as AF

    tab = json.loads((T.ROOT / "rua/bodies" / T.B / "reach_table.json").read_text())
    monkeypatch.setattr(AF, "reach_table", lambda _s: tab)
    ok, got = ST._reach(NS(spec=None), None, None), {}
    for door, (hx, hy) in {**{d: r["hinge"] for d, r in T.ROWS.items()}, "flammables_cabinet:door_right": (0.988, -0.402), "standards_cabinet:door_right": (0.988, -0.404)}.items():
        ah, ac, _w, z = T.GRIP[door.split(":")[0]]
        s = -1.0 if hy > 0 else 1.0
        for deg in (90, 95, 100):
            r, a = math.hypot(ah, ac), math.atan2(s * ac, ah) + s * math.radians(deg)
            wide = ST.wider(hy + r * math.sin(a))
            fit = [w for w, db in ST.wider_ways(wide) if ok(np.array([[hx + ah + db + ST.WIDER_SPARE_M, hy + s * ac - w, z]]))[0]] if wide else [0.0]
            got[door, deg] = round(fit[0], 3) if fit else None
    assert all(got[d, 100] for d in T.ROWS), got                                 # the doors of the proven places: moved
