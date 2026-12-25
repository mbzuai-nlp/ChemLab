"""HOST2_IN_MOUTH (rua/skills/_in_mouth.py): an open piece in a vessel's mouth is named where the text said "Above it: more than 600 mm" (the Mya's reflux tube, acetanilide k 121, 123)."""
import sys
import types

import pytest

from rua.skills import _facts as F
from rua.skills import _in_mouth as IM

UP = (0.0, 0.0, 0.0, 1.0)


@pytest.fixture
def sess(monkeypatch):
    X = types.SimpleNamespace(asset_spec=lambda k: spec[k])
    pkg = types.SimpleNamespace(crosswalk=X)
    monkeypatch.setitem(sys.modules, "matterix_tasks", types.SimpleNamespace(chemlab_embodied=pkg))
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied", pkg)
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied.crosswalk", X)
    spec = {"flask": dict(height_m=0.110, base_offset_m=0.0, body_radius_m=0.025, opening_radius_m=0.011), "tube": dict(height_m=0.118, base_offset_m=0.0, radius_m=0.019),
            "stopper": dict(height_m=0.012, base_offset_m=0.0, radius_m=0.012), "vial": dict(height_m=0.075, base_offset_m=0.0, radius_m=0.0115)}
    pose = {"flask_1": (0.70, 0.10, 1.137), "tube_1": (0.701, 0.10, 1.217), "stopper_1": (0.70, 0.10, 1.2405), "vial_1": (0.70, 0.16, 1.137)}
    inner = types.SimpleNamespace(scene=types.SimpleNamespace(containers={"rbf_1": "flask_1", "reflux_1": "tube_1", "stop_1": "stopper_1", "v_1": "vial_1"},
                                                              assets={k: k.rsplit("_", 1)[0] for k in pose}), pose=lambda n: (pose[n], UP), held=lambda n: False)
    s = types.SimpleNamespace(inner=inner, _pose=pose)
    monkeypatch.setattr(F, "at", lambda _s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "item", lambda _s, cid: {"top": (0.70, 0.10, 1.247)})
    monkeypatch.setenv("HOST2_IN_MOUTH", "1")
    return s


def test_the_open_tube_in_the_mouth_is_named(sess):
    assert [v[0] for v in IM.pieces(sess, "flask_1")] == ["tube_1"]
    s = IM.above(sess, ("flask_1", "flask_1_cap"), "more than 600 mm", None)
    assert s == "reflux_1, which stands in its mouth, up to z 1.335 (88 mm over the mouth, 38 mm across at its widest); up through that one's middle more than 600 mm"
    there = IM.above(sess, ("flask_1", "flask_1_cap"), "more than 600 mm", None, (0.40, 0.30, 1.080))                # asked for the place it will stand at: 167 mm lower
    assert there == s.replace("1.335", "1.168")
    assert IM.tool(sess, "flask_1", 0.323) == " reflux_1 stands in that opening, up to z 1.335: an upright tool's end is over it while the held place is above z 1.658."


def test_nothing_else_is_named(sess, monkeypatch):
    assert IM.pieces(sess, "vial_1") == []                                            # the flask beside it is no piece in its mouth
    assert IM.pieces(sess, "tube_1") == [] and IM.above(sess, ("vial_1",), "x", None) is None and IM.tool(sess, "vial_1", 0.3) == "" and IM.tool(sess, None, 0.3) == ""
    assert IM.above(sess, ("flask_1",), "x", (3.0, "/World/env_0/tube_1/body")) is None        # the line upward met it: it is named already
    sess._pose["tube_1"] = (0.70, 0.10, 1.40)
    assert IM.pieces(sess, "flask_1") == []                                           # taken off, over it
    sess._pose["tube_1"] = (0.701, 0.10, 1.217)
    sess.inner.held = lambda n: n == "tube_1"
    assert IM.pieces(sess, "flask_1") == []                                           # in a hand
    monkeypatch.setenv("HOST2_IN_MOUTH", "0")
    sess.inner.held = lambda n: False
    assert IM.above(sess, ("flask_1",), "x", None) is None and IM.tool(sess, "flask_1", 0.3) == ""


def test_the_bore_is_measured(sess, monkeypatch):
    """the data file says 20 mm, the body in the room is open 16 mm."""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB
    monkeypatch.setattr(OB, "env_origin", lambda inner: (0.0, 0.0, 0.0))
    monkeypatch.setattr(CL, "_rays", lambda p, d, n: [(0.008 if p[2] < 1.30 else 0.010, "/World/envs/env_0/tube_1", "c")])
    assert "open inside 16 mm across at its narrowest" in IM.above(sess, ("flask_1",), "x", None) and "open inside 16 mm" in IM.tool(sess, "flask_1", 0.3)
    monkeypatch.setattr(CL, "_rays", lambda p, d, n: [])
    assert IM.bore(sess, "tube_1") is None and "open inside" not in IM.tool(sess, "flask_1", 0.3)
