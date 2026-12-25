"""HOST2_TIP_FIRM (rua/bodies/unitree_g1d_dex3/tip_firm.py): the shape "tip" holds a thing 25 mm wide or wider with the closing lead of the other shapes; thin things and every other shape as before."""
import inspect
import json
import os
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import spec as S
from rua.bodies.unitree_g1d_dex3 import tip_firm as TF

GRIPS = json.load(open(os.path.join(os.path.dirname(inspect.getfile(S)), "grips.json")))
GRIPS = {g["id"]: g for g in (GRIPS["grips"] if isinstance(GRIPS, dict) else GRIPS)}
WIDE, THIN, OTHER = ("falcon50_tip_open_right", "rbf50_neck_right", "crucible79mf6_tip_right"), ("falcon15_tip_open_right", "vial2_tip_right", "vial2_tip_left", "cuvette10_tip_right"), ("erlenmeyer100_side_right", "nmr5_side_right")


@pytest.mark.parametrize("name", WIDE + THIN + OTHER)
def test_the_targets_of_a_hand_over(monkeypatch, name):
    g = GRIPS[name]
    monkeypatch.delenv("HOST2_TIP_FIRM", raising=False)
    assert TF.targets(g) is g["targets"]                                          # off: the very same
    monkeypatch.setenv("HOST2_TIP_FIRM", "1")
    t = TF.targets(g)
    assert (t == g["targets"]) is (name not in WIDE)
    for n, v in t.items():
        was, q = g["targets"][n], g["joints"].get(n, g["targets"][n])
        assert v == was if name not in WIDE or n.endswith("thumb_0_joint") else abs((v - q) - max(-S.GRIP_LEAD_RAD, min(S.GRIP_LEAD_RAD, 3.125 * (was - q)))) < 1e-9
        if name in WIDE:                                                          # as far past the joint as the other shapes' lead at most
            assert abs(v - q) <= S.GRIP_LEAD_RAD + 1e-9
    assert set(t) == set(g["targets"])


@pytest.mark.parametrize("shape, wide, held, on, lead", (("tip", 0.0172, "tube", "1", 0.04), ("tip", 0.0265, "tube", "1", 0.125), ("tip", 0.024, "vial", "1", 0.04), ("tip", 0.027, "tube", "0", 0.04), ("tip", 0.0117, "vial", "1", 0.04), ("tip", 0.03, None, "1", 0.04), ("nip", 0.03, "x", "1", 0.07), ("pinch", 0.03, "x", "1", 0.125)))
def test_the_hands_own_closing(monkeypatch, shape, wide, held, on, lead):
    monkeypatch.setenv("HOST2_TIP_FIRM", on)
    pads = {"thumb": np.zeros(3), "index": np.array([0.0, wide, 0.0])}
    ses = types.SimpleNamespace(gripped=lambda s: held, _pad=lambda s, f: pads[f], opening=lambda s: 0.08)          # (opening(): by the shape before, not to be asked)
    assert TF.lead(ses, "right", shape, S.GRIP_LEAD_OF.get(shape, S.GRIP_LEAD_RAD)) == lead


@pytest.mark.parametrize("side", ("left", "right"))
def test_the_width_is_right_when_the_hand_comes_from_another_shape(monkeypatch, side):
    """closed to tip straight from open, pinch or power, opening() still measured by that shape: 37 mm on a 12 mm vial.  The hand's own model, the session's own two functions."""
    from rua.bodies.unitree_g1d_dex3 import kin as KM
    from rua.bodies.unitree_g1d_dex3.session import Session

    monkeypatch.setenv("HOST2_TIP_FIRM", "1")
    K = KM.Kin(); seen = set()                                                    # noqa: E702
    for t in np.linspace(0.0, 1.0, 41):
        Rs = K.fk({**{n: 0.0 for n in K.joints}, **S.shape_joint_q(side, "tip", float(t))})[0]
        for before in ("open", "pinch", "power", "tip"):
            ses = types.SimpleNamespace(gripped=lambda s: "thing", shape={side: before}, link_pose=lambda n: (np.asarray(Rs[n][0]), np.asarray(Rs[n][1])))
            ses._pad = lambda s, f, table=S.PAD_POINTS: Session._pad(ses, s, f, table)
            ses._faced = lambda s: Session._faced(ses, s)
            ses.opening = lambda s: Session.opening(ses, s)
            w = TF.width(ses, side)
            assert TF.lead(ses, side, "tip", 0.04) == (S.GRIP_LEAD_RAD if w >= TF.WIDE_M else 0.04)
            if before == "tip":
                assert abs(w - ses.opening(side)) < 1e-9                          # the same as the hand's own measure once the shape is written
            elif w < 0.015:
                assert ses.opening(side) > TF.WIDE_M; seen.add(before)            # noqa: E702  (what went wrong)
    assert seen >= {"open", "power"}


def test_the_text_says_it(monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import manual as M

    src = inspect.getsource(M)
    assert "tip with about 5 N{tip_firm}. Outcome" in src and "tip_firm=" in src
    monkeypatch.setenv("HOST2_TIP_FIRM", "0"); assert TF.words() == ""            # noqa: E702
    monkeypatch.setenv("HOST2_TIP_FIRM", "1"); assert TF.words() == ", but about 13 N on a thing 25 mm wide or wider"      # noqa: E702
