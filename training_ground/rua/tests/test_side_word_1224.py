"""an open leaf's [target] line says that it counts the hands in front of the leaf."""
from rua.host2 import first_text as FT
from rua.skills.door import facts as DF

D = {"value": 1.5708, "asked": 0.0, "goes": [-0.12, -0.99, 0.0], "edge": [0.387, -0.09, 1.0], "gap_mm": 768.0, "side": "outer", "there": []}


def test_words():
    assert "a push on its outer side moves it toward the asked value, one on its inner side away from it; in front of its outer side now: no hand" in DF.now_text(dict(D, faced=True))
    assert DF.now_text(dict(D, faced=True, there=["left"])).endswith("in front of its outer side now: the left hand")
    assert "; on its outer side now: no hand" in DF.now_text(D)                       # the side of the plane alone is counted: the words as before


def test_the_facts_line_still_gives_way():
    f = "- The leaf's outer side looks along [0.0, 1.0, 0.0] now, its inner side the other way. Now on its outer side: the left hand."
    for w in ("on its outer side now: no hand", "in front of its outer side now: no hand"):
        assert FT._leaf([f], "[target] door: now at 90 deg; " + w) == [f.split(" Now on")[0]]
    body = f.replace("the left hand.", "the left hand and the robot's body.")
    assert FT._leaf([body], "[target] door: now at 90 deg; in front of its outer side now: no hand") == [body]
