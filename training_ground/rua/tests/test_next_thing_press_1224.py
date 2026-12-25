"""--next-thing steps over the helper's key presses between a pick and its place (the balance's keys): the thing is still in the same hand, in the same hold (run5: 169 of 176, run4: 298 of 316 read)."""
from rua.tests.test_next_thing_1224 import HIST, shares, verb


def test_a_key_press_between_leaves_the_hold_as_it_was():
    press = lambda k: verb("press", k, item="tare", assisted=True)
    good = shares([verb("pick", 1), press(5), press(6), verb("place", 2 + 5)], history=HIST)[0]
    bad = shares([verb("pick", 1), press(5), verb("place", 7, ok=False)], history=HIST)[0]
    assert good[0] > 0.1 and bad[0] < -0.1


def test_every_other_step_between_still_ends_it():
    for c in ("door", "uncap", "place"):
        assert shares([verb("pick", 1), verb(c, 2, item="box", assisted=True), verb("place", 3)], history=HIST)[0][0] == 0.0
    assert shares([verb("pick", 1), verb("press", 2, item="tare", assisted=True), verb("place", 3, assisted=True)], history=HIST)[0][0] == 0.0
    assert shares([verb("pick", 1), verb("press", 2, item="tare", assisted=True), verb("place", 3, item="jar")], history=HIST)[0][0] == 0.0
