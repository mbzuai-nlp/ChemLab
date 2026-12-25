"""HOST2_MARKS_AT_ONCE (rua/host2/fastpaths_rest.py): a resting sensor gets the time marks it missed in one pass: the same bits as
Isaac Lab's own kernel called once for each mark."""
import importlib.util
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from rua.host2 import fastpaths_rest as F


def _kernel():
    spec = importlib.util.find_spec("isaaclab")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("no isaaclab here")
    root = Path(list(spec.submodule_search_locations)[0])
    f = next((p for p in (root / "sensors/kernels.py", root / "source/isaaclab/isaaclab/sensors/kernels.py") if p.exists()), None)
    if f is None:
        pytest.skip("no kernels.py of the sensors")
    s = importlib.util.spec_from_file_location("_kern_1224", f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m.update_timestamp_kernel


@pytest.fixture
def U0(monkeypatch):
    K = _kernel()

    def update(x, dt, force=False):
        wp.launch(K, dim=x._timestamp.shape[0], inputs=[x._is_outdated, x._timestamp, x._timestamp_last_update, dt, 0.0], device="cpu")

    monkeypatch.setitem(F._SB, "U0", update)
    monkeypatch.setitem(F._MARKS, "L", None)
    return update


def _sensor(L, at, t, last, out):
    x = SimpleNamespace(_timestamp=wp.array(np.array(t, np.float32), dtype=wp.float32, device="cpu"),
                        _timestamp_last_update=wp.array(np.array(last, np.float32), dtype=wp.float32, device="cpu"),
                        _is_outdated=wp.array(np.array(out, bool), dtype=wp.bool, device="cpu"))
    x.__dict__["_h3_L"], x.__dict__["_h3_at"] = L, at
    return x


def _bits(x):
    return x._timestamp.numpy().tobytes() + x._timestamp_last_update.numpy().tobytes() + x._is_outdated.numpy().tobytes()


def _both(monkeypatch, L, at, t, last, out):
    r = []
    for v in ("0", "1"):
        monkeypatch.setenv("HOST2_MARKS_AT_ONCE", v)
        x = _sensor(L, at, t, last, out)
        F._catch_up(x, x.__dict__)
        assert x.__dict__["_h3_at"] == len(L)
        r.append(_bits(x))
    return r


def test_off_by_default(U0, monkeypatch):
    monkeypatch.delenv("HOST2_MARKS_AT_ONCE", raising=False)
    monkeypatch.setattr(F, "_apply_at_once", lambda *a: pytest.fail("used at 0"))
    x = _sensor([0.01] * 100, 0, [0.0], [0.0], [False])
    F._catch_up(x, x.__dict__)
    assert x._is_outdated.numpy().all()


def test_same_bits_as_one_call_each(U0, monkeypatch):
    rng = np.random.default_rng(1224)
    for case in range(40):
        n = int(rng.integers(32, 3000))
        dt = float(rng.choice([1 / 120, 1 / 60, 0.005, 0.01]))
        L = [dt * int(rng.integers(1, 9)) for _ in range(n)] if case % 2 else [dt] * n
        t0 = float(rng.uniform(0, 9000))
        envs = 1 + case % 3
        t = [t0 + 0.1 * e for e in range(envs)]
        a, b = _both(monkeypatch, L, int(rng.integers(0, n // 2)), t, t, [bool(case % 2)] * envs)
        assert a == b, (case, n, dt)


def test_a_growing_list_and_sensors_at_different_places(U0, monkeypatch):
    monkeypatch.setenv("HOST2_MARKS_AT_ONCE", "1")
    rng = np.random.default_rng(7)
    L, dt = [], 1 / 120
    A = [_sensor(L, 0, [0.0], [0.0], [False]) for _ in range(6)]
    B = [_sensor(L, 0, [0.0], [0.0], [False]) for _ in range(6)]
    for _ in range(30):
        L += [dt * int(k) for k in rng.integers(1, 5, int(rng.integers(1, 400)))]
        for i in rng.choice(6, 2, replace=False):
            F._catch_up(A[i], A[i].__dict__)
            for k in range(B[i].__dict__["_h3_at"], len(L)):
                U0(B[i], L[k])
            B[i].__dict__["_h3_at"] = len(L)
            assert _bits(A[i]) == _bits(B[i])


def test_another_list_does_not_get_the_first_ones_sum(U0, monkeypatch):
    for L in ([0.01] * 200, [0.02] * 200):
        a, b = _both(monkeypatch, L, 0, [5.0], [5.0], [False])
        assert a == b


def test_unusual_cases_go_mark_by_mark(U0, monkeypatch):
    for L, t, last in (([0.01] * 50 + [-0.02] + [0.01] * 50, [1.0], [1.0]), ([0.01] * 100, [1.0], [9.0]), ([0.01] * 100, [1.0], [1.5])):
        a, b = _both(monkeypatch, L, 0, t, last, [False])
        assert a == b


def test_a_room_of_2260_sensors_is_quick(U0, monkeypatch):
    monkeypatch.setenv("HOST2_MARKS_AT_ONCE", "1")
    L = [1 / 120] * 200000
    X = [_sensor(L, 0, [0.0], [0.0], [False]) for _ in range(2260)]
    t = time.perf_counter()
    for x in X:
        F._catch_up(x, x.__dict__)
    assert time.perf_counter() - t < 5.0
    y = _sensor(L, 0, [0.0], [0.0], [False])
    monkeypatch.setenv("HOST2_MARKS_AT_ONCE", "0")
    t = time.perf_counter()
    y.__dict__["_h3_L"], n = L[:2000], 2000
    F._catch_up(y, y.__dict__)
    print("one call each:", (time.perf_counter() - t) / n * 1e6, "us a mark")
