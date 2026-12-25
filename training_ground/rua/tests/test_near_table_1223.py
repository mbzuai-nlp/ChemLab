"""the way finder's table of nearest nodes, made in blocks: the same neighbours and times to the last bit as in one piece, and it ends when its time is over."""
from __future__ import annotations

import time

import numpy as np
import pytest

from rua.bodies._twohand import around as AR


def whole(A, fresh, ix, rate, k):
    """As it was until 12-23."""
    D = (np.abs(A[fresh][:, None] - A[ix][None]) / rate).max(2)
    D[fresh[:, None] == ix[None]] = np.inf
    nb = np.argpartition(D, k - 1, axis=1)[:, :k]
    return nb, np.take_along_axis(D, nb, 1)


@pytest.mark.parametrize("n,m,dof", [(2, 2, 7), (13, 13, 7), (300, 300, 9), (900, 161, 17), (1500, 1500, 7), (700, 64, 7), (700, 65, 11)])
def test_the_same_neighbours_to_the_last_bit(n, m, dof):
    rng = np.random.default_rng(n + m + dof)
    A, rate = rng.normal(size=(n, dof)), rng.uniform(0.05, 2.0, dof)
    A[n // 2] = A[0]                                         # two nodes at one place
    ix = np.nonzero(rng.random(n) < 0.9)[0] if n > 20 else np.arange(n)
    fresh = ix[-m:]
    k = min(12, len(ix) - 1)
    a, b = whole(A, fresh, ix, rate, k), AR.Finder._nearest(A, fresh, ix, rate, k, np.inf)
    assert a[0].tobytes() == b[0].astype(a[0].dtype).tobytes() and a[1].tobytes() == b[1].tobytes()


def test_it_ends_in_its_time():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(20000, 9))
    ix = np.arange(len(A))
    clock = AR.time.perf_counter                         # the finder's own clock (in a test: less the time this thread waited for a core, fair_clock.py)
    t = clock()
    nb, c = AR.Finder._nearest(A, ix, ix, np.ones(9), 12, t + 0.2)
    assert clock() - t < 1.0 and 0 < len(nb) == len(c) < len(A)
