"""numbers of one body are not told of another: the counts of earlier lifts, the digits of a five-fingered hand.  No simulator."""
import importlib
import types

import pytest

from rua import bodies as B
from rua.host2 import grip_slant as GS
from rua.host2 import left_behind as LB

NS = types.SimpleNamespace


def sess(monkeypatch, body, on=("thumb", "index")):
    """A pick's closing by this body on a vial that still stands."""
    from rua.skills import _terms as TM

    monkeypatch.setenv("HOST2_LEFT_BEHIND", "1")
    monkeypatch.setattr(TM, "body_of", lambda _s: body)
    monkeypatch.setattr(LB, "_grip", lambda _s, _h: "vial_1")
    return NS(ad=NS(name=body), bs=NS(lifted_share=lambda n: 0.0), step={"verb_class": "pick"}, ctx={"container": "vial_1"}), {"control": "hand", "hand": "left", "value": -1}, {"stopped_on": dict.fromkeys(on, "vial_1")}


def test_the_count_of_earlier_lifts_is_said_of_the_hand_that_made_them(monkeypatch):
    first = LB.grip(*sess(monkeypatch, "unitree_g1d_dex3"))
    assert first["counted"] and "in earlier runs 312 of 636 straight lifts" in LB.grip_words({"grip": first})
    other = LB.grip(*sess(monkeypatch, "unitree_h2plus"))
    assert not other["counted"] and other["on"] == ["thumb", "index"]
    assert "earlier runs" not in LB.grip_words({"grip": other}) and "0 % of its weight now" in LB.grip_words({"grip": other})


def test_every_further_body_says_whether_the_counts_are_of_its_hand():
    for name in B.NAMES:
        if name != B.DEFAULT:
            assert isinstance(importlib.import_module(f"rua.bodies.{name}.closing").LIFTS_COUNTED, bool), name


def test_the_slant_of_all_five_digits_is_told():
    hits = [{"body_link": f"left_{d}", "other": "vial_1", "force_on_body": f} for d, f in (("thumb", [3, 0, 3]), ("index_DP", [-3, 0, 0]), ("ring_DP", [-1, 0, 0]), ("pinky_DP", [-1, 0, 1]))]
    s = GS.slants(hits, "vial_1")
    assert s == {"thumb": 45, "index": 0, "ring": 0, "pinky": 45}
    assert GS.words(s, 4, False) == "; they press on it 45, 0, 0 and 45 deg off level"



def test_legs_do_not_lean_with_the_trunk():
    from rua.host2 import bodies as HB
    from rua.skills.door import swing as SW

    links = {"left_ankle": (0.02, 0.10), "left_knee": (0.42, 0.60), "left_thigh": (0.55, 0.94), "torso": (1.10, 1.60)}        # from, to, m over the floor

    def hits(c, _R, h):
        return [n for n, (lo, hi) in links.items() if lo < c[2] + h[2] and hi > c[2] - h[2]]
    all_ = ((0.0, 0.0, 1.0), None, (1.0, 1.0, 1.0))
    assert SW.leaning(hits, 0.0, 0.0)(*all_) == ["left_thigh", "torso"]                                                     # a chassis' height, as before
    assert SW.leaning(hits, 0.0, 0.0, under=HB.H2Plus.LEGS_M)(*all_) == ["torso"]
    assert getattr(HB.G1D, "LEGS_M", None) is None



def test_the_fingers_are_no_part_of_the_trunk():
    """Every link of the model that moves with an arm is left out of 'the robot's body' at a door, no other is."""
    import json
    import os

    pytest.importorskip("rua.bodies.unitree_h2plus.model.kin")
    from rua.host2 import bodies as HB
    from rua.skills import _say_all as SA
    from rua.skills.door import swing as SW

    links = list(json.load(open(os.path.join(os.path.dirname(B.__file__), "unitree_h2plus/model/spheres.json")))["links"])
    says = lambda n: HB.H2Plus.link_says(None, n)   # noqa: E731
    arm = {n for n in links if any(w in n for w in ("shoulder", "elbow", "wrist", "hand", "thumb", "index", "middle", "ring_", "pinky"))}
    assert len([n for n in arm if "thumb" in n or "index" in n]) >= 12
    assert {n for n in links if any(w in says(n) for w in SW.NOT_BODY)} == arm
    assert SA.limb(says("left_thumb_DP")) == "the left hand" and SA.limb(says("right_elbow_link")) == "the right arm" and says("torso_link") == "torso_link"
    assert not hasattr(HB.G1D, "link_says")



def test_a_link_of_this_hand_is_told_in_words(monkeypatch):
    from rua.bodies.unitree_h2plus import link_words as LW
    from rua.host2 import one_word as OW
    from rua.host2 import step_session as SS
    from rua.host2 import told_plain as TP

    assert OW.link_words("right_index_DP") == "end of the right index finger" and OW.link_words("left_hand_C_MC") == "left palm" and OW.link_words("left_pinky_MP") == "middle piece of the left pinky"
    assert OW.link_words("right hand middle 0") == "root of the right middle finger" and OW.link_words("right_wrist_yaw_link") == "right wrist"      # the first body's, as before
    assert [LW.say(x) for x in ("torso_link", "right_hand_thumb_2_link", "held b_cap", "right hand's ring", None)] == [""] * 5
    monkeypatch.setenv("HOST2_TOLD_PLAIN", "0")
    assert TP.digit("left", "left_index_DP") == "end of the left index finger" and TP.digit("right", "hand index 0") == ""
    met = {"control": "move", "status": "stopped", "reason": "contact", "contact_with": "fridge_4c", "contact_by": "left", "contact_on": "left_index_DP", "contact_force_n": 24.0}
    said = SS.say({"control": "move", "hand": "left", "xyz": [0.5, 0.0, 1.0]}, met, {}) if SS.say.__code__.co_argcount == 3 else SS.say({"control": "move", "hand": "left", "xyz": [0.5, 0.0, 1.0]}, met)
    assert "the end of the left index finger met fridge_4c" in said and "DP" not in said



def test_the_hand_draws_back_as_far_as_its_own_fingers_reach(monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("rua.bodies.unitree_h2plus.model.kin")
    from rua.bodies.unitree_h2plus import closing as CL
    from rua.host2 import bodies as HB
    from rua.host2 import shape_place as SP

    monkeypatch.setenv("HOST2_BACK_ROOM", "0")
    past = max(float((CL._hand(k, 0.0) - np.array(CL.grip_from_point(k)))[:, 2].max()) for k in ("open", "power", "pinch", "tip", "tripod", "nip"))      # palm frame, z along the straight fingers
    assert 0.110 < past < HB.H2Plus.BACK_M
    far = lambda ad: SP._how_far(NS(ad=ad), "left", None, None, None, 0.02)   # noqa: E731
    assert far(HB.H2Plus) == pytest.approx(0.135) and far(HB.G1D) == far(None) == pytest.approx(0.110)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
