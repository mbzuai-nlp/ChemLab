"""HOST2_SET_JOINED: what sits in a thing goes along as one piece when the helper sets that thing down."""
from rua.tests.start_default import stands      # 0 in the live repo, a frozen version's own value there
import math
import re
import sys
import types
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parents[1]


def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def qapply(q, v):
    x, y, z, _w = qmul(qmul(q, (*v, 0.0)), (-q[0], -q[1], -q[2], q[3]))
    return x, y, z


def turned(axis, deg):
    s = math.sin(math.radians(deg) / 2)
    return (*(s * a for a in axis), math.cos(math.radians(deg) / 2))


@pytest.fixture
def goes_along(monkeypatch):
    for n in ("matterix_tasks", "matterix_tasks.chemlab_embodied"):
        monkeypatch.setitem(sys.modules, n, types.ModuleType(n))
    r = types.ModuleType("matterix_tasks.chemlab_embodied.reach")
    r.qmul, r.qapply = qmul, qapply
    monkeypatch.setitem(sys.modules, r.__name__, r)
    src = (LAB / "host2/labtask/assist.py").read_text()
    ns = {}
    exec(re.search(r"^def goes_along\(.*?(?=^\S)", src, re.S | re.M)[0], ns)  # noqa: S102 - the function alone: assist.py needs the simulator's packages
    return ns["goes_along"]


def test_the_tube_stands_upright_in_a_flask_that_is_set_upright(goes_along):
    q0 = turned((1, 0, 0), 0.9)                                # the flask hangs 0.9 deg askew in the hand, the tube 0.12 m up its axis
    p, q = goes_along((5, 6, 1), (0, 0, 0, 1), (1, 2, 3), q0, tuple(a + b for a, b in zip((1, 2, 3), qapply(q0, (0, 0, 0.12)))), q0)
    assert p == pytest.approx((5, 6, 1.12), abs=1e-9) and q == pytest.approx((0, 0, 0, 1), abs=1e-9)
    assert abs(qapply(q0, (0, 0, 0.12))[1]) > 0.0018           # before: 1.9 mm beside the axis


def test_what_sits_askew_keeps_its_place_in_the_other(goes_along):
    q0, q, rel, off = turned((0, 1, 0), 30), turned((0, 0, 1), 75), turned((1, 0, 0), 12), (0.01, 0.02, 0.1)
    p, qq = goes_along((0, 0, 0), q, (1, 1, 1), q0, tuple(1 + c for c in qapply(q0, off)), qmul(q0, rel))
    assert p == pytest.approx(qapply(q, off), abs=1e-9) and qq == pytest.approx(qmul(q, rel), abs=1e-9)


def test_the_switch_is_named_and_read_once():
    assert stands("HOST2_SET_JOINED")
    s = (LAB / "host2/labtask/assist.py").read_text()
    assert s.count('os.environ.get("HOST2_SET_JOINED", "0") == "1"') == 1
