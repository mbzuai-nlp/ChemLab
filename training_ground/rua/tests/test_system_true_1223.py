"""HOST2_SYSTEM_TRUE: the sentences of the system text that were not so (rua/host2/system_true.py)."""
import pytest

from rua.host2 import manual as MAN

G = "unitree_g1d_dex3"
CLASSES = ("pick", "place", "door", "uncap", "press", "valve", "regulator", "pour", "recap", "pipette", "swirl", "connect", "disconnect", "scrape")


@pytest.mark.parametrize("verb", CLASSES)
def test_off_is_word_for_word_the_old_text(monkeypatch, verb):
    monkeypatch.delenv("HOST2_SYSTEM_TRUE", raising=False)
    s = MAN.serve(G, verb, "short")
    assert "nip 91)" in s["text"] and "height changes at most 0.10 m/s" in s["controls"]["move"]


@pytest.mark.parametrize("verb", CLASSES)
def test_on(monkeypatch, verb):
    monkeypatch.setenv("HOST2_SYSTEM_TRUE", "1")
    monkeypatch.setenv("HOST2_RARE_FACTS", "1")
    s = MAN.serve(G, verb, "short")
    thin = verb in ("connect", "disconnect", "scrape")
    assert ("(pinch 91, tip 102, nip 98)" if thin else "(pinch 91, tip 102, nip 92)") in s["text"]
    assert ("tip 24; nip ends 2 mm short of it)" in s["text"]) == thin and "nip 91)" not in s["text"]
    assert "height changes at most" not in s["controls"]["move"] and "0.10 m/s of it, the arm the rest" in s["controls"]["move"]
    assert "deg one way" not in s["controls"]["turn"]
    assert ("or within what the facts give for its place" in s["text"]) == (verb == "place")


def test_the_two_hands_are_mirror_images(monkeypatch):
    monkeypatch.setenv("HOST2_SYSTEM_TRUE", "1")
    t = MAN.serve(G, "uncap", "short")["controls"]["turn"]
    assert "the right hand 44 deg counter-clockwise and 76 clockwise, the left hand 44 clockwise and 76 counter-clockwise" in t


def test_another_body_keeps_its_words(monkeypatch):
    a = MAN.serve("unitree_h2plus", "place", "short")
    monkeypatch.setenv("HOST2_SYSTEM_TRUE", "1")
    b = MAN.serve("unitree_h2plus", "place", "short")
    assert a["controls"] == b["controls"]


def test_speed_words(monkeypatch):
    monkeypatch.delenv("HOST2_SYSTEM_TRUE", raising=False)
    old = "The faster the harder: a hand coming down on a bench read 85 N at 0.40 m/s and 22 N at 0.05 m/s."
    a, h = MAN.serve(G, "pick", "short")["text"], MAN.serve("unitree_h2plus", "pick", "short")
    monkeypatch.setenv("HOST2_SPEED_WORDS", "1")
    b = MAN.serve(G, "pick", "short")["text"]
    new = ("Where an empty hand met something, half of the stops read over 20 N at 0.05 m/s and slower, over 23 N at 0.06 to 0.15, over 27 N above that; a hand coming down on a bench at 0.40 m/s read 85 N. "
           "A move of 100 mm takes 5.4 s at 0.02 m/s, 2.4 s at 0.05, 1.3 s at 0.15.")
    assert old in a and b == a.replace(old, new) and MAN.serve("unitree_h2plus", "pick", "short") == h
