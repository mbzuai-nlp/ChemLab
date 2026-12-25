"""The scale of the advantages lies halfway between the round's spread and the class's own (reward.class_scales): a class whose tries only get nearer
is heard beside one that ends done or not done; a class with a handful of rows keeps the round's scale; nothing is divided by almost nothing."""
import math

from rua.rl_lab import reward as RW


def rms(xs):
    return math.sqrt(sum(x * x for x in xs) / len(xs))


def test_halfway():
    raw = [("press", x) for x in (0.6, -0.6) * 40] + [("recap", x) for x in (0.06, -0.06) * 100] + [("valve", 0.3)]
    sd, scale = RW.class_scales({"press": [], "recap": [], "valve": []}, raw)
    assert abs(sd - rms([x for _, x in raw])) < 1e-9
    assert abs(scale["press"] - math.sqrt(sd * 0.6)) < 1e-9 and abs(scale["recap"] - math.sqrt(sd * 0.06)) < 1e-9
    assert scale["valve"] == sd                                        # one row says nothing about its class
    one = 0.6 / 0.06                                                   # with one scale: ten times the voice per row; now the root of it
    assert abs((0.6 / scale["press"]) / (0.06 / scale["recap"]) - math.sqrt(one)) < 1e-6


def test_floor_and_nothing():
    sd, scale = RW.class_scales({"pipette": []}, [("pipette", 1e-6)] * 50)
    assert sd == RW.MIN_SPREAD and abs(scale["pipette"] - RW.MIN_SPREAD) < 1e-12
    assert RW.class_scales({}, []) == (1.0, {})
