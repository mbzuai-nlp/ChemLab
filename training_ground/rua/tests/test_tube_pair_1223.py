"""two tube holders at a stand that takes both tube sizes (rua/host2/tube_pair.py, HOST2_TUBE_PAIR)."""
import math
import types

from rua.host2 import tube_pair as TP


class _TH:
    FALCON15, FALCON50 = "labware.falcon_tube_15ml", "labware.falcon_tube_50ml"
    TYPES = {"t15": "labware.belart_18796_tube_holder_15ml", "t50": "labware.belart_18796_tube_holder_50ml"}
    PAD_KINDS, RADIUS_M = ("pad",), 0.0381
    USES = {}

    @staticmethod
    def _uses(scene):
        return _TH.USES

    @staticmethod
    def plan(scene, existing):
        return scene.__dict__.setdefault("_th4370", {})


def _scene(kind="pad"):
    at = {"sample": (1.0, 2.0, 0.9), "blank": (1.0, 2.17, 0.9), "standard": (1.0, 2.34, 0.9)}
    return types.SimpleNamespace(instruments={"shimadzu_icpe9800": 1}, _plain_target=lambda loc: types.SimpleNamespace(
        kind=kind, station="st", spot="s1", rest_w=at.get(loc["slot"], (1.0, 2.0, 0.9)), yaw_w=0.0))


def _sm(monkeypatch):
    import sys
    sm = types.ModuleType("matterix_tasks.chemlab_embodied.stations_more"); sm.STANDS = {"shimadzu_icpe9800": ("standard", "blank", "sample")}
    for n in ("matterix_tasks", "matterix_tasks.chemlab_embodied"):
        monkeypatch.setitem(sys.modules, n, sys.modules.get(n) or types.ModuleType(n))
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied.stations_more", sm)
    monkeypatch.setattr(sys.modules["matterix_tasks.chemlab_embodied"], "stations_more", sm, raising=False)


def test_the_setting(monkeypatch):
    monkeypatch.delenv(TP.ENV, raising=False)
    assert not TP.on() and TP.install(_TH) is False
    monkeypatch.setenv(TP.ENV, "1")
    assert TP.on()


def test_the_two_stand_side_by_side_and_touch_nothing():
    o = TP.origins((1.0, 2.0, 0.9), (0.0, -0.17))                                                           # the row runs towards -y here
    assert TP.row(_scene(), "shimadzu_icpe9800", "sample", _scene()._plain_target({"slot": "sample"}), ("standard", "blank", "sample")) == (0.0, 2.0 - 2.17)
    assert abs(math.dist(o["t15"], o["t50"]) - 2 * TP.HALF_M) < 1e-9 and 2 * TP.HALF_M - 0.0762 > 0.005              # 7.8 mm between the two bodies
    assert abs(o["t15"][1] - (2.0 - 0.042)) < 1e-9 and abs(o["t15"][0] - 1.0) < 1e-9 and o["t50"][2] == 0.9
    assert 0.17 - TP.HALF_M - 2 * 0.0381 > 0.05                                                           # to the next stand's holder (STAND_PITCH_M)


def test_a_pair_only_where_both_tube_sizes_are_used(monkeypatch):
    _sm(monkeypatch)
    both = {_TH.FALCON15, _TH.FALCON50}
    monkeypatch.setattr(_TH, "USES", {("i", "shimadzu_icpe9800", "sample"): [{}, set(both)], ("i", "shimadzu_icpe9800", "blank"): [{}, {_TH.FALCON15}],
                ("i", "shimadzu_icpe9800", "nebuliser"): [{}, set(both)], ("p", "bench_pad", "P1"): [{}, set(both)],
                ("i", "other", "sample"): [{}, set(both)]})
    out = {"tube_shimadzu_icpe9800_blank": {"instrument": "shimadzu_icpe9800", "station": "st", "origin_w": (1.0, 2.17, 0.9), "seats": {"blank": "t15"}}}
    got = TP.pairs(_TH, _scene(), {}, out)
    assert got == ["tube_shimadzu_icpe9800_sample_15", "tube_shimadzu_icpe9800_sample_50"]
    h = out["tube_shimadzu_icpe9800_sample_50"]
    assert abs(h["origin_w"][1] - 2.042) < 1e-9 and abs(out["tube_shimadzu_icpe9800_sample_15"]["origin_w"][1] - 1.958) < 1e-9    # the 15 mL one on the instrument's side
    assert h["type"] == _TH.TYPES["t50"] and h["seats"] == {"sample": "t50"} and h["instrument"] == "shimadzu_icpe9800" and h["kind0"] == "slot"
    assert TP.pairs(_TH, _scene(), {}, out) == []                                                          # they are there: nothing twice
    assert TP.pairs(_TH, _scene("slot"), {}, {}) == []                                                     # a place that is no pad
    near = {"x": {"instrument": "shimadzu_icpe9800", "station": "st", "origin_w": (1.0, 2.06, 0.9), "seats": {"blank": "t15"}}}
    assert TP.pairs(_TH, _scene(), {}, near) == [] and list(near) == ["x"]                                 # no room beside another holder


def test_the_planner_gets_them_once(monkeypatch):
    _sm(monkeypatch)
    monkeypatch.setenv(TP.ENV, "1")
    TH = type("TH2", (_TH,), {"plan": staticmethod(_TH.plan)})
    monkeypatch.setattr(_TH, "USES", {("i", "shimadzu_icpe9800", "sample"): [{}, {_TH.FALCON15, _TH.FALCON50}]})          # (_uses reads _TH's; it stood on what the test before had left there)
    assert TP.install(TH) is True and TP.install(TH) is False
    s = _scene()
    a = TH.plan(s, {}); b = TH.plan(s, {})
    assert a is b and sorted(a) == ["tube_shimadzu_icpe9800_sample_15", "tube_shimadzu_icpe9800_sample_50"] and s.__dict__["_th4370"] is a


def test_the_room_moves_the_pair_and_its_pad_as_one_thing(monkeypatch):
    from rua.host2 import tube_pair as TP

    poses = {"holder_tube_x_sample_15": {"pos": [1.0, 2.0 - 0.042, 0.9]}, "holder_tube_x_sample_50": {"pos": [1.0, 2.0 + 0.042, 0.9]},
             "pad_x_sample": {"pos": [1.0, 2.0, 0.9]}, "pad_other": {"pos": [1.0, 2.3, 0.9]}, "holder_tube_x_blank": {"pos": [1.0, 2.17, 0.9]}}
    mov = list(poses)
    monkeypatch.setenv(TP.ENV, "0")
    assert TP.together(["holder_tube_x_sample_50"], poses, mov, "x", "sample") == ["holder_tube_x_sample_50"]
    monkeypatch.setenv(TP.ENV, "1")
    assert TP.together(["holder_tube_x_sample_50"], poses, mov, "x", "sample") == ["holder_tube_x_sample_50", "holder_tube_x_sample_15", "pad_x_sample"]
    assert TP.together(["holder_tube_x_blank"], poses, mov, "x", "blank") == ["holder_tube_x_blank"]           # a place without a pair stays as found
