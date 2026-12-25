"""HOST2_AUTOSORB_BULB_STRAIGHT: the cell's colliding bulb is as wide as drawn (20 mm) up to where its shoulder begins (58 mm); the build's hull has points at 10 and 72 mm only, so
the shoulder alone (HOST2_AUTOSORB_SHOULDER) made it a cone over its whole length (measured in the running lab 21:50: 16.3 mm at 40 mm, 14.1 mm at 58 mm)."""
import math

from rua.host2 import autosorb_cell as AC


def hull():
    """the build's bulb hull as it is: a ring at 10 mm and one at 72 mm above the foot, 20 mm across, the foot's and the top's middle"""
    ring = [(0.010 * math.cos(a), 0.010 * math.sin(a)) for a in (2 * math.pi * i / 16 for i in range(16))]
    return [(0.0, 0.0, 0.0)] + [(x, y, 0.010) for x, y in ring] + [(x, y, 0.072) for x, y in ring] + [(0.0, 0.0, 0.072)]


def drawn(points):
    """what _shoulder does with the points (the part without the stage)"""
    out = []
    for q in points:
        r = math.hypot(q[0], q[1])
        r1 = AC.shoulder_r(q[2], r)
        out.append((q[0] * r1 / r, q[1] * r1 / r, q[2]) if r1 < r else q)
    return out


def width_mm(points, z):
    """the width at height z of the hull of points that lie round one axis: the upper rim of (z, r)"""
    zr = sorted({(round(q[2], 6), round(math.hypot(q[0], q[1]), 6)) for q in points})
    best = 0.0
    for z0, r0 in zr:
        for z1, r1 in zr:
            if z0 <= z <= z1 and z1 > z0:
                best = max(best, r0 + (r1 - r0) * (z - z0) / (z1 - z0))
            elif z0 == z == z1:
                best = max(best, r0)
    return 2e3 * best


def test_off_is_the_body_as_it_was(monkeypatch):
    monkeypatch.delenv(AC.ENV_STRAIGHT, raising=False)
    assert not AC.straight_on()
    monkeypatch.setenv(AC.ENV_STRAIGHT, "0")
    assert not AC.straight_on()
    cone = drawn(hull())
    assert abs(width_mm(cone, 0.040) - 16.3) < 0.1 and abs(width_mm(cone, 0.058) - 14.1) < 0.1 and abs(width_mm(cone, 0.072) - 12.4) < 0.05      # what the rays measured in the running lab


def test_on_the_bulb_is_as_wide_as_drawn_up_to_its_shoulder(monkeypatch):
    monkeypatch.setenv(AC.ENV_STRAIGHT, "1")
    assert AC.straight_on()
    ring = AC.ring_at_shoulder(hull())
    assert len(ring) == 16 and all(abs(q[2] - AC.SHOULDER_FROM_M) < 1e-12 and abs(math.hypot(q[0], q[1]) - 0.010) < 1e-9 for q in ring)
    assert [math.atan2(q[1], q[0]) for q in ring] == sorted(math.atan2(q[1], q[0]) for q in ring)                  # in order round the axis: a flat fan of true triangles
    body = drawn(hull()) + ring
    for z in (0.010, 0.030, 0.040, 0.050, 0.058):
        assert abs(width_mm(body, z) - 20.0) < 1e-6, z
    assert abs(width_mm(body, 0.065) - 2e3 * AC.shoulder_r(0.065, 0.010)) < 1e-6 and abs(width_mm(body, 0.072) - 12.4) < 1e-6            # the shoulder above it as meant
    assert max(math.hypot(q[0], q[1]) for q in body) <= 0.010 + 1e-12 and max(q[2] for q in body) == 0.072                               # never wider or taller than built


def test_points_the_shoulder_leaves_get_no_twin(monkeypatch):
    monkeypatch.setenv(AC.ENV_STRAIGHT, "1")
    low = [q for q in hull() if q[2] <= AC.SHOULDER_FROM_M]
    assert AC.ring_at_shoulder(low) == []
    twice = AC.ring_at_shoulder(hull() + hull())
    assert len(twice) == 16                                                                                                              # each place once
