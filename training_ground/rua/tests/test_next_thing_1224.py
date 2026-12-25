"""--next-thing (rl_lab/reward.py thing_shares): a done pick or uncap of the model's gets a share of the next step on the same thing, when the model did that too, above how often that step is done."""
import inspect

from rua.rl_lab import loop as LO
from rua.rl_lab import reward as RL
from rua.tests import test_rl_reward_1222 as T


def verb(cls, k, ok=True, item="vial", phi=None, **kw):
    r = T.row(phi or [0.0, 0.5, 1.0 if ok else 0.3], cls=cls, k=k, **({"ok": True} if ok else {}))
    r.update(end="done", item=item, key=f"{k}|{cls} {item}", start=kw.pop("start", "far"), **kw)
    return dict(RL.verb_of(r), task="t")


def shares(vs, gamma=0.5, history=()):
    out, n = RL.thing_shares(vs, gamma, history)
    return [round(out.get(id(v), 0.0), 3) for v in vs], n


# the place of the vial is done in half of the earlier tries
HIST = [(1, [dict(cls="place", verb="t|2|place vial", done=i % 2 == 0, r=[0.0], phi=[0.0, 1.0], cost=[0.0]) for i in range(40)] + [dict(cls="recap", verb="t|4|recap vial", done=i % 2 == 0, r=[0.0], phi=[0.0, 1.0], cost=[0.0]) for i in range(40)])]


def test_a_good_grip_gains_and_a_bad_one_loses_the_same():
    good, bad = shares([verb("pick", 1), verb("place", 2)], history=HIST)[0], shares([verb("pick", 1), verb("place", 2, ok=False)], history=HIST)[0]
    assert good == [0.25, 0.0] or abs(good[0] - 0.25) < 0.01
    assert abs(good[0] + bad[0]) < 0.01 and bad[1] == 0.0


def test_a_step_that_is_never_done_charges_nobody():
    never = [(1, [dict(cls="place", verb="t|2|place vial", done=False) for _ in range(60)] + [dict(cls="place", verb="t|9|place jar", done=True) for _ in range(60)])]
    assert abs(shares([verb("pick", 1), verb("place", 2, ok=False)], history=never)[0][0]) < 0.03


def test_only_where_the_model_did_both_and_the_thing_stayed_as_it_left_it():
    none = lambda *vs: shares(list(vs), history=HIST)[0][0] == 0.0
    assert none(verb("pick", 1), verb("place", 2, assisted=True))                          # the helper placed it
    assert none(verb("pick", 1, ok=False), verb("place", 2))                               # the helper picked it after the model had not
    assert none(verb("pick", 1), verb("door", 2, item="box", assisted=True), verb("place", 3))      # the helper worked in between
    assert none(verb("pick", 1), verb("place", 2, item="jar"))                             # another thing
    assert none(verb("pick", 1))                                                            # not asked yet
    assert none(verb("uncap", 3), verb("recap", 4, start="held"))                          # the cap was put in place for it
    assert none(verb("pick", 1), verb("place", 2, frozen="it_0001"))                       # the policy the run began with did it
    assert not none(verb("pick", 1), verb("base", 2, item=None), verb("place", 3))         # a walk in between is nothing
    assert not none(verb("uncap", 1), verb("pipette", 2, assisted=True), verb("recap", 4))  # what is drawn from the open vial does not touch its cap


def test_the_share_goes_to_the_answer_that_made_it_done_not_to_the_done():
    v = verb("pick", 1, phi=[0.0, 0.4, 1.0, 1.0])
    a, b = RL.turn_record(v, {})["r"], RL.turn_record(v, {}, thing=0.25)["r"]
    assert [round(y - x, 3) for x, y in zip(a, b)] == [0.0, 0.25, 0.0]


def test_not_set_or_nought_is_as_before_and_the_score_never_changes():
    st = lambda **kw: RL.score([("d", [verb("pick", 1), verb("place", 2, ok=False)], [], "/nonexistent")], None, write=False, credit="gae2", history=HIST, **kw)
    assert st() == st(next_thing=None) == st(next_thing=0.0) and "next_thing" not in st()
    on = st(next_thing=0.5)
    assert on["next_thing"] == {"pick": 1, "pick, no word against its hold": 1} and (on["S"], on["ok"], on["asked"]) == (st()["S"], st()["ok"], st()["asked"])


def test_the_loop_can_ask_for_it():
    src = inspect.getsource(LO)
    assert "next_thing" in LO.CONTROL and '"--next-thing"' in src and 'how += ["--next-thing", self.a.next_thing]' in src
