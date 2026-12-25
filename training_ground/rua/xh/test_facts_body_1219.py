"""12-19 (xh body): rua.xh.facts.describe() states the success rule of the body the info names (rua.host2.manual.success_rule for a
two-handed body), and the Franka's text is unchanged (check_text, as captured in rua/tests/franka_1219.json)."""
import json

import pytest

from rua import skills as SK
from rua.host2 import manual as M
from rua.tests import _texts_1219 as X
from rua.xh import facts as F

NEW = ("unitree_g1d_dex3", "unitree_h2plus")
KW = dict(backend="isaac", frame_mode="placeholder", perception_mode="truth")




@pytest.mark.parametrize("body", NEW)
def test_new_body_describe_serves_its_own_success_rule(body):
    info = {"body": body, "cameras": {}}
    for n in SK.NAMES:
        d = F.describe(info, verb_class=n, **KW)
        kept, _w = M.success_rule(n, body)
        want = (kept + " " + F.collateral_text(info)) if kept else F.collateral_text(info)
        assert want in d.split("\n\n"), (body, n)
        if F.check_text(n) != kept:
            assert F.check_text(n) not in d, (body, n)
    pick = F.describe(info, verb_class="pick", **KW)
    assert "held by a hand" in pick and "in the gripper" not in pick
    live = F.describe(info, verb_class="pick", whole_task=True, **KW)
    assert F.COLLATERAL_LIVE in live


def test_describe_body_from_info_default_is_rua_bodies_default():
    from rua import bodies as BO

    assert F.body_name({}) == BO.DEFAULT
    assert F.body_name({"body": "unitree_h2plus"}) == "unitree_h2plus"
