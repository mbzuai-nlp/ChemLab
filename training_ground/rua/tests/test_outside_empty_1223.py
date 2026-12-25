"""The outside force on a named thing that has no body of its own in the contact table (12-23: sum() over nothing gave the number 0, and its [2] raised in the middle of a verb): no force, three numbers."""
import types

import numpy as np

from rua.bodies.unitree_g1d_dex3 import session as S


def ses(names):
    x = types.SimpleNamespace(obj_names=names, fitted=lambda n: ())
    x._parts = lambda n: S_cls._parts(x, n)
    return x


S_cls = next(c for c in vars(S).values() if isinstance(c, type) and "_outside" in vars(c))


def test_no_body_no_force():
    x = ses(["vial"])
    f_obj, f_mat = np.array([[1.0, 2.0, 3.0]]), np.zeros((4, 1, 3))
    f = S_cls._outside(x, "a door", f_mat, f_obj)
    assert f.shape == (3,) and not f.any() and float(f[2]) == 0.0
    assert S_cls._outside(x, "vial", f_mat, f_obj).tolist() == [1.0, 2.0, 3.0]
