"""12-19 (park the Franka): host2 serves facts / truth in the acting body's own frame and withholds text worded for the Franka hand.
Offline (no simulator): a fake adapter whose to_action is a known pose; the session is made without its __init__."""
import math
import os
from types import SimpleNamespace

import numpy as np

from rua.host2 import manual as M
from rua.host2 import session as HS
from rua.isaac import observe as OB


def _Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _session(tmp_path, yaw=0.7, base=(3.0, -2.0, 0.1), o0=(10.0, 0.0, 0.0)):
    R, b = _Rz(yaw), np.array(base)
    ad = SimpleNamespace(name="unitree_h2plus", to_action=lambda ses, p: R.T @ (np.asarray(p, float) - b))   # world -> body frame
    s = HS.TwoHandSession.__new__(HS.TwoHandSession)
    s.inner, s.ad, s.bs, s.dir, s.step = SimpleNamespace(env_index=0), ad, None, str(tmp_path), {"verb_class": "pick"}
    s._o0 = lambda: np.array(o0)
    s._main = lambda fn, *a: fn(*a)
    return s, R, b, np.array(o0)


def test_body_frame_is_the_adapters_to_action(tmp_path):
    s, R, b, o0 = _session(tmp_path)
    T = s._T_env_body()
    for p_env in ([0.0, 0.0, 0.0], [0.4, -1.2, 0.9], [-3.0, 2.0, 1.5]):
        want = R.T @ (np.asarray(p_env) + o0 - b)
        got = np.linalg.inv(T) @ np.r_[p_env, 1.0]
        assert np.allclose(got[:3], want)


def test_in_body_frame_answers_only_for_this_scene_and_restores(tmp_path):
    s, R, b, o0 = _session(tmp_path)
    orig = OB.T_world_base
    seen = s._in_body_frame(lambda: (OB.T_world_base(s.inner), OB.T_world_base is orig))
    assert np.allclose(seen[0], s._T_env_body()) and seen[1] is False
    assert OB.T_world_base is orig
    try:
        s._in_body_frame(lambda: 1 / 0)
    except ZeroDivisionError:
        pass
    assert OB.T_world_base is orig


def test_facts_withhold_franka_lines(tmp_path, monkeypatch):
    from rua.isaac import step_facts as SF

    s, *_ = _session(tmp_path)
    monkeypatch.setattr(SF, "step_facts", lambda sess: "- jar_1 stands at [0.5, 0.1, 0.9] in the action frame.\n"
                                                       "- The hand: the finger pads are 50.9 mm long along the TCP's z\n  more\n"
                                                       "- bench_pad:P1 is free.")
    out = s.facts()
    assert out == "- jar_1 stands at [0.5, 0.1, 0.9] in the action frame.\n- bench_pad:P1 is free."
    assert s.facts_withheld == ["- The hand: the finger pads are 50.9 mm long along the TCP's z\n  more"]
    assert os.path.isfile(os.path.join(str(tmp_path), "facts_withheld.json"))


def test_manual_has_no_franka_words():
    for body in ("unitree_g1d_dex3", "unitree_h2plus"):
        base = M.text(body)
        for cls in ("pick", "press", "uncap", "pipette", "place", "pour", "door"):
            t = M.text(body, cls)
            # the success rule as served: no Franka word outside the body's own term wordings (12-19: rua/bodies/<body>/terms.py)
            assert t.startswith(base) and M.franka_word(t[len(base):], body) is None, (body, cls)
    assert M.body_neutral("A b. In the gripper. C (d, e) f.", by="sentence") == ("A b. C (d, e) f.", ["In the gripper."])
