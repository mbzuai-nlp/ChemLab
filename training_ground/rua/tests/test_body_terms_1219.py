"""12-19 (body terms): the success rules and step facts name the body's parts in the words of the body that is judged
(rua/skills/_terms.py, rua/bodies/<body>/terms.py).  The Franka's text must be byte-identical to the text before the change
(franka_1219.json; 12-19 evening: those tests and the fixture are parked in _parked/franka_panda_2f/); each two-handed body gets its own words."""
import json

import pytest

from rua import skills as SK
from rua.host2 import manual as M
from rua.skills import _terms as TM
from rua.tests import _texts_1219 as X

NEW = ("unitree_g1d_dex3", "unitree_h2plus")






def test_every_body_words_every_term():
    from rua.host2 import bodies as B

    assert tuple(B.NAMES) == M.TWO_HANDED
    keys = set(TM.terms(NEW[0]))                       # 12-19 (park): the Franka's terms are parked with it
    for b in NEW:
        assert set(TM.terms(b)) == keys, b
    used = {k for n in SK.NAMES for k in TM.keys(SK.pack(n).success)}
    assert used <= keys


@pytest.mark.parametrize("body", NEW)
def test_new_body_rules_in_its_own_words(body):
    for n in SK.NAMES:
        rule, withheld = M.success_rule(n, body)
        assert rule.startswith("Success:") and "$" not in rule and "{" not in rule, (body, n)
        assert M.franka_word(rule, body) is None, (body, n)
        assert withheld == ([] if n != "pipette" else withheld) and (n != "pipette" or len(withheld) == 1), (body, n, withheld)
    assert M.success_rule("pick", body)[0] == ("Success: after 'done' and a 0.5 s hold with every joint target held, the named object is "
                                               "held by a hand (one hand's 'holding' in the state names it).")
    assert "grasp point of the hand nearest the container" in M.success_rule("uncap", body)[0]
    press = M.success_rule("press", body)[0]
    assert "pressing finger" in press and "a finger link of this body touching it" in press
    assert "the tip of a press tool a hand holds" in press            # bridges2 U9: a held press tool's tip is read
    assert "syringe" in M.withheld((body,))[body]["pipette"][0]


@pytest.mark.parametrize("body", NEW)
def test_new_body_facts_in_its_own_words(body):
    t = X.texts(body)
    hold = t["pick.hold_facts:cmd=True"]
    assert "GraspAttach" not in hold and "held by contact alone" in hold and hold.endswith("A hand holds beaker_2 now.")
    assert t["pick._pick:cmd=False"].endswith("Read-out: after 'done' and a 0.5 s hold with every joint target held, jar_1 is held: "
                                               "one hand's 'holding' in the state names it.")
    assert "grip, for this body" in t["uncap._thread_facts"] and "pads' centre" not in t["uncap._thread_facts"]    # bridges2 U2
    assert "The fingers open to 80 mm." not in t["valve._cylinder_step:valve"]
    for k, v in t.items():
        if k.startswith(("pick.", "press._press", "valve.")):
            kept, withheld = M.body_neutral("\n".join("- " + ln for ln in v.split("\n")), body=body)
            assert not withheld or k.startswith("pick._pick"), (k, withheld)     # (_pick: the frozen clearance line of the fakes)


def test_thread_grip_line_only_while_the_rule_reads_the_franka():
    from rua.isaac import observe as OB
    import sys
    import numpy as np

    from rua.skills.uncap import facts as UC

    fakes = X._fake_matterix()
    saved = {k: sys.modules.get(k) for k in fakes}
    sys.modules.update(fakes)
    orig = OB.T_world_base
    OB.T_world_base = lambda inner: np.eye(4)
    try:
        s = X._sess("unitree_h2plus", X._Inner(agent="robot_twohand"))
        L = UC._thread_facts(s, "jar_1", s.inner.pr, s.inner.pr.cfg)
    finally:
        OB.T_world_base = orig
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    assert not any("grip:" in ln or "does not hold is set upright" in ln for ln in L)


def test_net_keeps_lab_pads_and_withholds_finger_pads():
    for s in ("This station has a cap pad (pad_1).", "set down on a pad at the station.", "the cap rests on its pad."):
        assert M.franka_word(s) is None, s
    for s in ("both pads in contact with it.", "The fingers open to 80 mm.", "the TCP within 20 mm.", "The closed fingertips' face."):
        assert M.franka_word(s, "unitree_g1d_dex3") is not None, s
