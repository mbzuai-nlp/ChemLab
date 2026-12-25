"""HOST2_RIDES - a thing in its seat of a carrier is in that carrier, also while a hand carries it (rua/host2/rides.py).
No simulator: a stand-in for the lab that answers "where" as the build was seen to answer on slots 80 and 75 (a rider reads "on <carrier>, position <seat>" while the carrier
stands at its start pad, "on <carrier>" without a seat while it stands at another place the lab knows, "elsewhere" while a hand carries it), the slot hold's own geometry, and
the REAL check for knocked-over neighbours (rua/isaac/checks.py, unchanged)."""
import math
import types

import pytest

from rua.host2 import rides as RD
from rua.isaac import checks as CK

SEATS = {"pos_1": (0.0245, 0.0, 0.025), "pos_2": (0.0, 0.0245, 0.025), "pos_3": (-0.0245, 0.0, 0.025), "pos_4": (0.0, -0.0245, 0.025)}      # the photoreactor's holder
ID = (0.0, 0.0, 0.0, 1.0)
PAD, BOX = (8.1125, 4.075, 0.905), (7.9028, 3.2278, 0.963)                             # the holder's start pad, its place in the box (slot 75)


def quat(axis, deg):
    a, s = math.radians(deg) / 2, math.sqrt(sum(c * c for c in axis))
    return tuple(c / s * math.sin(a) for c in axis) + (math.cos(a),)


def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def rot(q, v):
    x, y, z, w = q
    R = ((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)), (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
         (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)))
    return tuple(sum(R[i][j] * v[j] for j in range(3)) for i in range(3))


def add(a, b):
    return tuple(a[i] + b[i] for i in range(3))


class Hold:
    """the carrier's own slot hold, as far as rides.py reads it"""
    def __init__(self, lab, carrier, objects):
        self.lab, self.carrier, self.slot_names, self._anchor = lab, carrier, list(SEATS), ["base"] * len(SEATS)
        self.object_names = list(objects)
        self.cfg = types.SimpleNamespace(objects={n: {"base_offset_m": 0.0, "height_m": 0.0585, "fits": list(SEATS)} for n in objects})

    def slot_pose_w(self, k):
        p, q = self.lab.b[self.carrier]
        return [list(add(p, rot(q, SEATS[self.slot_names[k]])))], [list(q)]

    def _anchor_offset(self, k, spec):
        return float(spec.get("base_offset_m", 0.0))


class Lab:
    """the lab's executor, as far as the check and rides.py read it"""
    env_index = 0

    def __init__(self):
        self.b = {"holder": ((8.1125, 4.075, 0.905), ID), "vial": (add((8.1125, 4.075, 0.905), SEATS["pos_1"]), ID), "bottle": ((8.4, 4.0, 0.905), ID)}
        self.in_hand, self.handled, self.calls = set(), ["holder", "vial", "bottle"], 0
        preds = {"holder/SlotAttach": Hold(self, "holder", ["vial", "bottle"]), "holder/GraspAttach": object(), "vial/GraspAttach": object()}
        self.env = types.SimpleNamespace(semantic_manager=types.SimpleNamespace(full_semantic_predicates=preds))
        self.scene = types.SimpleNamespace(cid_of={"holder": "photo_holder", "vial": "scint_vial_20ml_1"})

    def pose(self, n):
        return self.b[n]

    def held(self, n):
        return n in self.in_hand

    @staticmethod
    def tilt_deg(q):
        return math.degrees(math.acos(max(-1.0, min(1.0, RD.axis_of(q)[2]))))

    def where(self, n):                            # the build's rule as seen on slots 80 and 75
        self.calls += 1
        p, q = self.b[n]
        nums = {"pos": list(p), "tilt_deg": round(self.tilt_deg(q), 1)}
        if self.held(n):
            return {"robot": "gripper"}, "in the robot gripper", {}
        if n == "holder":
            for at, loc, text in ((PAD, {"place": "bench_pad", "position": "P1"}, "bench_pad:P1"), (BOX, {"instrument": "hepatochem_photoredoxbox", "slot": "holder"}, "box:holder")):
                if math.dist(p[:2], at[:2]) < 0.04 and abs(p[2] - at[2]) < 0.025 and self.tilt_deg(q) < 15:
                    return loc, text, nums
            return None, "elsewhere", nums
        if not self.held("holder") and self.tilt_deg(q) < 15:
            hloc, hp = self.where("holder")[0], self.b["holder"][0]
            if n == "vial" and hloc is not None and "place" in hloc:              # the carrier at its start pad: the task's own places "holder, position"
                d, s = min((math.dist(p[:2], add(hp, v)[:2]), s) for s, v in SEATS.items())      # the nearest of the four
                if d < 0.04 and abs(p[2] - hp[2] - SEATS[s][2]) < 0.025:
                    return {"on": "photo_holder", "position": s}, "photo_holder:top", nums
            elif hloc is not None and math.dist(p[:2], hp[:2]) < 0.04 and abs(p[2] - hp[2] - 0.025) < 0.025:
                return {"on": "photo_holder"}, "photo_holder:top", nums           # the carrier at another place (and a thing without seat names): right over it, no seat
        return None, "elsewhere", nums

    def _candidate_targets(self, n):               # the task's places of a thing: the vial has the four seats by name, the bottle none
        return [types.SimpleNamespace(world_loc={"on": "photo_holder", "position": s}, key="photo_holder:top") for s in SEATS] if n == "vial" else []

    def carry(self, to, q=ID, riders=("vial",)):
        """the hand has the holder at `to`, turned by q; what rides is moved with it rigidly"""
        p0, q0 = self.b["holder"]
        inv = (-q0[0], -q0[1], -q0[2], q0[3])
        for r in riders:
            rp, rq = self.b[r]
            local = rot(inv, tuple(rp[i] - p0[i] for i in range(3)))
            self.b[r] = (add(to, rot(q, local)), qmul(q, qmul(inv, rq)))
        self.b["holder"] = (to, q)


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.setenv(RD.ENV, "1")
    cls = type("LabOn", (Lab,), {"where": Lab.where})
    assert RD.install(cls)["rides"] == "on"
    return cls()


def knocked(lab, pre):
    return sorted(e["container"] for e in CK.collateral(lab, pre, own=["holder"]))


def test_off_by_default_and_nothing_is_wrapped(monkeypatch):
    monkeypatch.delenv(RD.ENV, raising=False)
    cls = type("LabOff", (Lab,), {"where": Lab.where})
    assert not RD.on() and RD.install(cls) == {"rides": "off"} and cls.where is Lab.where


def test_the_fault_without_the_rule_a_carried_load_counts_as_knocked(monkeypatch):
    monkeypatch.delenv(RD.ENV, raising=False)
    lab = Lab()
    pre = CK.snapshot(lab, skip=["holder"])
    lab.in_hand.add("holder")
    lab.carry((7.5, 4.03, 1.12))
    assert knocked(lab, pre) == ["scint_vial_20ml_1"]                                  # slot 80, 19:47: KNOCKED, own code OK


def test_in_the_seat_by_the_seats_own_numbers():
    seat = {"name": "pos_1", "pos": (1.0, 2.0, 0.9), "quat": ID, "off_m": 0.0}
    assert RD.seat_among((1.0, 2.0, 0.9), ID, [seat]) == {"seat": "pos_1", "side_mm": 0.0, "up_mm": 0.0, "lean_deg": 0.0}
    assert RD.seat_among((1.004, 2.0, 0.908), quat((1, 0, 0), 9), [seat])["seat"] == "pos_1"
    assert RD.seat_among((1.006, 2.0, 0.9), ID, [seat]) is None                         # 6 mm beside
    assert RD.seat_among((1.0, 2.0, 0.912), ID, [seat]) is None                         # 12 mm up: it has left the seat
    assert RD.seat_among((1.0, 2.0, 0.9), quat((1, 0, 0), 11), [seat]) is None          # it leans 11 deg in the seat
    tipped = quat((0, 1, 0), 50)                                                        # the carrier itself hangs at 50 deg: the seat's axis goes with it
    assert RD.seat_among((1.0, 2.0, 0.9), tipped, [dict(seat, quat=tipped)])["lean_deg"] == 0.0
    top = {"name": "port", "pos": (0.0, 0.0, 1.0), "quat": ID, "off_m": -0.05, "top": True}     # a thing that hangs by its top, origin 50 mm under it
    assert RD.seat_among((0.0, 0.0, 0.95), ID, [top])["seat"] == "port" and RD.seat_among((0.0, 0.0, 0.93), ID, [top]) is None


def test_riding_a_loaded_carrier_is_picked_carried_and_set_down(lab):
    assert lab.where("vial")[0] == {"on": "photo_holder", "position": "pos_1"}          # standing: the lab's own answer, untouched
    pre = CK.snapshot(lab, skip=["holder"])
    lab.in_hand.add("holder")
    lab.carry((7.5, 4.03, 1.12), qmul(quat((0, 0, 1), 60), quat((1, 0, 0), 6)))          # lifted, turned 60 deg, hanging 6 deg in the fingers
    loc, text, nums = lab.where("vial")
    assert loc == {"on": "photo_holder", "position": "pos_1"} and text == "photo_holder:top" and nums["rides"] == "the carrier is in a hand" and nums["seat"] == "pos_1"
    assert nums["off_centre_mm"] == 0.0 and nums["lean_to_carrier_deg"] == 0.0 and 5.5 < nums["tilt_deg"] < 6.5
    assert knocked(lab, pre) == []                                                       # the pick of the loaded holder
    mid = CK.snapshot(lab, skip=["holder"])
    lab.in_hand.discard("holder")
    lab.carry((7.6, 3.6, 0.905), quat((0, 0, 1), 60))                                    # set down somewhere the lab's rule does not know as a place of the holder
    assert lab.where("holder")[0] is None and lab.where("vial")[0] == {"on": "photo_holder", "position": "pos_1"}
    assert knocked(lab, mid) == []                                                       # the place of the loaded holder
    assert lab.where("bottle")[0] is None and lab.where("holder")[0] is None              # nothing else reads differently


def test_the_labs_two_names_for_one_sitting_thing_one_is_kept(lab):
    """slot 75: "on photo_holder, position pos_1" at the start pad, "on photo_holder" in the box.  Pad -> hand -> box -> hand -> pad: one name, nothing charged."""
    raw = type(lab).where._rides_orig
    pre = CK.snapshot(lab, skip=["holder"])
    lab.in_hand.add("holder")
    lab.carry((7.5, 4.03, 1.12))
    assert knocked(lab, pre) == []
    mid = CK.snapshot(lab, skip=["holder"])
    lab.in_hand.discard("holder")
    lab.carry(BOX, quat((0, 0, 1), 90))                                                  # set into the box, turned a quarter
    assert lab.where("holder")[0] == {"instrument": "hepatochem_photoredoxbox", "slot": "holder"}
    assert raw(lab, "vial")[0] == {"on": "photo_holder"}                                 # the lab's own second name
    loc, _, nums = lab.where("vial")
    assert loc == {"on": "photo_holder", "position": "pos_1"} and nums["rides"] == "in its seat" and knocked(lab, mid) == []
    box = CK.snapshot(lab, skip=["holder"])
    lab.in_hand.add("holder")
    lab.carry((7.6, 3.4, 1.2))
    assert knocked(lab, box) == []                                                       # the pick out of the box
    air = CK.snapshot(lab, skip=["holder"])
    lab.in_hand.discard("holder")
    lab.carry(PAD)
    assert lab.where("vial")[0] == {"on": "photo_holder", "position": "pos_1"} and knocked(lab, air) == [] and knocked(lab, pre) == []


def test_first_seen_in_the_box_the_name_without_a_seat_is_the_one_kept(lab):
    lab.carry(BOX)
    assert lab.where("vial")[0] == {"on": "photo_holder"}                                # the lab's word there, as it came
    pre = CK.snapshot(lab, skip=["holder"])
    lab.in_hand.add("holder")
    lab.carry((7.6, 3.4, 1.2))
    assert lab.where("vial")[0] == {"on": "photo_holder"} and knocked(lab, pre) == []
    lab.in_hand.discard("holder")
    lab.carry(PAD)
    assert type(lab).where._rides_orig(lab, "vial")[0] == {"on": "photo_holder", "position": "pos_1"}
    assert lab.where("vial")[0] == {"on": "photo_holder"} and knocked(lab, pre) == []     # same seat, same carrier: the name it had


def test_a_thing_the_lab_never_names_by_seat_rides_under_its_own_name(lab):
    lab.b["bottle"] = (add(PAD, SEATS["pos_3"]), ID)
    assert lab.where("bottle")[0] == {"on": "photo_holder"}
    pre = CK.snapshot(lab, skip=["holder"])
    lab.in_hand.add("holder")
    lab.carry((7.5, 4.03, 1.12), riders=("vial", "bottle"))
    assert lab.where("bottle")[0] == {"on": "photo_holder"} and lab.where("vial")[0] == {"on": "photo_holder", "position": "pos_1"} and knocked(lab, pre) == []
    lab.b["bottle"] = (add(lab.b["holder"][0], (0.0, 0.0, 0.06)), ID)                     # lifted out of its seat by something
    assert lab.where("bottle")[0] is None and knocked(lab, pre) == ["bottle"]


def test_a_carried_carrier_near_a_place_of_the_same_height(lab, monkeypatch):
    """within 25 mm of a place's height the lab names that place (the pad the carrier is lifted 10 mm over, the nearest within 0.30 m): for a thing in a seat of
    a carrier that a hand holds the seat goes first.  Standing, the lab's place stands."""
    raw = type(lab).where._rides_orig

    def low(self, n):                                                                     # the lab's rule with that corner: a vial 10 mm over the pad reads the pad
        loc, text, nums = raw(self, n)
        if n == "vial" and loc is None and abs(self.b[n][0][2] - PAD[2]) < 0.045 and math.dist(self.b[n][0][:2], PAD[:2]) < 0.30:
            return {"place": "bench_pad", "position": "P1"}, "bench_pad:P1", dict(nums, nearest=True)
        return loc, text, nums

    cls = type("LabLow", (Lab,), {"where": low})
    assert RD.install(cls)["rides"] == "on"
    lab = cls()
    pre = CK.snapshot(lab, skip=["holder"])
    lab.in_hand.add("holder")
    lab.carry(add(PAD, (0.0, 0.0, 0.010)))                                                # lifted 10 mm
    assert low(lab, "vial")[0] == {"place": "bench_pad", "position": "P1"}                # the lab alone: on the pad = KNOCKED
    assert lab.where("vial")[0] == {"on": "photo_holder", "position": "pos_1"} and knocked(lab, pre) == []
    lab.in_hand.discard("holder")                                                         # the hand lets go there: no longer carried, the lab's own answer stands
    assert lab.where("vial")[0] == low(lab, "vial")[0]
    lab.in_hand.add("holder")
    lab.b["vial"] = (add(PAD, (0.06, 0.0, 0.0)), ID)                                      # out of its seat, standing on the pad beside the lifted holder
    assert lab.where("vial")[0] == {"place": "bench_pad", "position": "P1"} and knocked(lab, pre) == ["scint_vial_20ml_1"]


def test_seat_poses_are_counted_from_the_rooms_origin_like_the_labs_pose(lab):
    lab.env.scene = types.SimpleNamespace(env_origins=[(100.0, -40.0, 0.0)])               # a second room of one simulator: the slot hold answers in the world, pose() in the room
    hold = lab.env.semantic_manager.full_semantic_predicates["holder/SlotAttach"]
    world = hold.slot_pose_w
    hold.slot_pose_w = lambda k: ([list(add(world(k)[0][0], (100.0, -40.0, 0.0)))], world(k)[1])
    lab.in_hand.add("holder")
    lab.carry((7.5, 4.03, 1.12))
    assert lab.where("vial")[0] == {"on": "photo_holder", "position": "pos_1"}


def test_another_seat_is_another_place(lab):
    lab.b["vial"] = (add(PAD, SEATS["pos_2"]), ID)                                        # a hand set it into the next seat, the holder on its pad
    assert lab.where("vial")[0] == {"on": "photo_holder", "position": "pos_2"}            # the lab names the seat itself: its word
    pre = CK.snapshot(lab, skip=["holder"])
    lab.in_hand.add("holder")
    lab.carry((7.5, 4.03, 1.12))
    assert lab.where("vial")[0] == {"on": "photo_holder", "position": "pos_2"} and knocked(lab, pre) == []
    lab.b["vial"] = (add(lab.b["holder"][0], SEATS["pos_4"]), ID)                         # and it ends in another seat of the carried holder
    assert lab.where("vial")[0] is None and knocked(lab, pre) == ["scint_vial_20ml_1"]    # not the seat its name was given for: the lab's word, charged
    lab.in_hand.discard("holder")
    lab.carry(BOX)
    assert lab.where("vial")[0] == {"on": "photo_holder"}                                 # the lab's own name there, not the first one
    lab.carry(PAD)
    assert lab.where("vial")[0] == {"on": "photo_holder", "position": "pos_4"}            # and at the pad the lab names the seat it sits in: its word


def test_a_kept_name_with_a_seat_is_not_tied_to_another_seat(lab):
    """the name "position pos_1" was given standing; the first time the geometry looks (the holder in the hand) the vial sits in pos_2: not the same seat."""
    pre = CK.snapshot(lab, skip=["holder"])
    lab.in_hand.add("holder")
    lab.carry((7.5, 4.03, 1.12))
    lab.b["vial"] = (add(lab.b["holder"][0], SEATS["pos_2"]), ID)
    assert lab.where("vial")[0] is None and knocked(lab, pre) == ["scint_vial_20ml_1"]


def test_set_into_a_carrier_that_the_other_hand_holds_is_not_placed(lab):
    """the place judge is not loosened.  The lab says "elsewhere" for a thing set into a carried carrier (not placed); a name is kept, never made, for a thing
    that a hand has held.  It is placed when the carrier stands on a place of its own and the lab says so."""
    lab.in_hand.update(("holder", "vial"))
    lab.carry((7.5, 4.03, 1.12), riders=())
    lab.b["vial"] = ((7.4, 4.2, 1.2), ID)
    assert lab.where("vial")[0] == {"robot": "gripper"}
    lab.b["vial"] = (add(lab.b["holder"][0], SEATS["pos_2"]), ID)                         # the other hand sets it into pos_2 of the carried holder and lets go
    lab.in_hand.discard("vial")
    assert RD.riding(lab, "vial")[1]["seat"] == "pos_2"                                   # it sits there by the geometry
    assert lab.where("vial")[0] is None and lab.where("vial")[0] is None                  # the lab's word: elsewhere = not placed
    lab.in_hand.discard("holder")
    lab.carry((7.6, 3.6, 0.905))                                                          # the holder set down where the lab knows no place of it: still the lab's word
    assert lab.where("vial")[0] is None
    lab.carry(PAD)                                                                        # on its own place: the lab names the seat, now it is placed
    assert lab.where("vial")[0] == {"on": "photo_holder", "position": "pos_2"}
    pre = CK.snapshot(lab, skip=["holder"])
    lab.in_hand.add("holder")
    lab.carry((7.5, 4.03, 1.12))
    assert lab.where("vial")[0] == {"on": "photo_holder", "position": "pos_2"} and knocked(lab, pre) == []      # and from then on it rides under that name


def test_set_into_a_carried_carrier_near_a_place_of_the_same_height_stays_the_labs_word(monkeypatch):
    monkeypatch.setenv(RD.ENV, "1")

    def low(self, n):                                                                     # the lab's corner: within 25 mm of a pad's height it names that pad
        loc, text, nums = Lab.where(self, n)
        if n == "vial" and loc is None and abs(self.b[n][0][2] - PAD[2]) < 0.045 and math.dist(self.b[n][0][:2], PAD[:2]) < 0.30:
            return {"place": "bench_pad", "position": "P1"}, "bench_pad:P1", dict(nums, nearest=True)
        return loc, text, nums

    cls = type("LabLow2", (Lab,), {"where": low})
    assert RD.install(cls)["rides"] == "on"
    lab = cls()
    lab.in_hand.update(("holder", "vial"))
    lab.carry(add(PAD, (0.0, 0.0, 0.010)), riders=())
    assert lab.where("vial")[0] == {"robot": "gripper"}
    lab.b["vial"] = (add(lab.b["holder"][0], SEATS["pos_1"]), ID)
    lab.in_hand.discard("vial")
    assert lab.where("vial")[0] == {"place": "bench_pad", "position": "P1"}               # the lab's word, whatever it is worth; no seat name is made
    lab.carry((7.5, 4.03, 1.12))
    assert lab.where("vial")[0] is None                                                   # lifted: elsewhere, still not placed


def test_a_task_that_opens_with_the_loaded_carrier_in_a_hand(lab):
    lab.in_hand.add("holder")
    lab.carry((7.5, 4.03, 1.12))
    RD.last_word(lab)                                                                     # an opening: nothing kept
    assert lab.__dict__["_rides_was"] == {}
    pre = CK.snapshot(lab, skip=["holder"])
    assert pre["vial"]["loc"] == {"on": "photo_holder", "position": "pos_1"}              # never named, never in a hand: the task's own name of the seat it sits in
    lab.in_hand.discard("holder")
    lab.carry(PAD)
    assert knocked(lab, pre) == []


def test_the_last_word_on_the_lab_object(lab):
    """The room puts layers of its own on the lab object, above the class's where; slot 75: one of them said "on photo_holder" in the box over this rule's answer."""
    def layer(obj):                                                                       # such a layer: names the sitting vial anew wherever the holder is not at its pad
        loc, text, nums = type(lab).where(lab, obj)
        if obj == "vial" and loc is not None and "on" in loc and not lab.held("holder") and math.dist(lab.b["holder"][0][:2], PAD[:2]) > 0.04:
            return {"on": "photo_holder"}, "photo_holder:top", nums
        return loc, text, nums

    lab.where = layer
    pre = CK.snapshot(lab, skip=["holder"])
    lab.in_hand.add("holder")
    lab.carry((7.5, 4.03, 1.12))
    mid = CK.snapshot(lab, skip=["holder"])
    lab.in_hand.discard("holder")
    lab.carry(BOX)
    assert lab.where("vial")[0] == {"on": "photo_holder"} and knocked(lab, mid) == ["scint_vial_20ml_1"]      # the fault that stayed: charged at the set-down
    out = RD.last_word(lab)
    assert out["rides"] == "last word on the lab object" and lab.where._rides_orig is layer and RD.last_word(lab) == {"rides": "already"}
    lab.carry(PAD)
    lab.in_hand.discard("holder")
    pre = CK.snapshot(lab, skip=["holder"])
    n0 = RD.STATE["calls"]
    lab.where("holder")
    assert RD.STATE["calls"] == n0 + 1                                                    # the rule runs once a reading, on the lab object; the class's wrapper stands back
    lab.in_hand.add("holder")
    lab.carry((7.5, 4.03, 1.12))
    assert knocked(lab, pre) == []
    mid = CK.snapshot(lab, skip=["holder"])
    lab.in_hand.discard("holder")
    lab.carry(BOX)
    assert layer("vial")[0] == {"on": "photo_holder"} and lab.where("vial")[0] == {"on": "photo_holder", "position": "pos_1"} and knocked(lab, mid) == []
    lab.b["vial"] = (add(BOX, (0.0245, 0.0, 0.045)), quat((1, 0, 0), 25))                 # and a vial that stands out of its seat and leans there is charged as before
    assert knocked(lab, mid) == ["scint_vial_20ml_1"]
    assert lab.__dict__["_rides_was"]["vial"] == {"lab_only": True}                       # its name has ended
    RD.last_word(lab)
    assert lab.__dict__["_rides_was"] == {}                                               # a new opening: the names of the task before are dropped


def test_no_last_word_where_the_lab_object_has_no_where_of_its_own(lab, monkeypatch):
    assert RD.last_word(lab)["rides"].startswith("the class's where answers")
    monkeypatch.delenv(RD.ENV, raising=False)
    assert RD.last_word(lab) == {"rides": "off"}


def test_fallen_out_counts(lab):
    pre = CK.snapshot(lab, skip=["holder"])
    lab.in_hand.add("holder")
    lab.carry((7.5, 4.03, 1.12), riders=())                                              # the vial stayed behind
    assert lab.where("vial")[0] is None and knocked(lab, pre) == []                      # it did not move at all: no knock, but it is no longer "in the holder"
    lab.b["vial"] = ((7.9, 4.0, 0.905), quat((1, 0, 0), 90))                             # it fell out on the way and lies on the bench
    assert lab.where("vial")[0] is None and knocked(lab, pre) == ["scint_vial_20ml_1"]
    lab.carry((7.5, 4.03, 1.12))
    lab.b["vial"] = (add(lab.b["holder"][0], (0.0245, 0.0, 0.040)), ID)                  # 15 mm out of its seat, over it
    assert lab.where("vial")[0] is None and knocked(lab, pre) == ["scint_vial_20ml_1"]


def test_leaning_in_the_seat_counts(lab):
    pre = CK.snapshot(lab, skip=["holder"])
    lab.in_hand.add("holder")
    lab.carry((7.5, 4.03, 1.12))
    p, _ = lab.b["vial"]
    lab.b["vial"] = (p, quat((0, 1, 0), 8))                                              # 8 deg: within the seat's own play
    assert lab.where("vial")[0] == {"on": "photo_holder", "position": "pos_1"} and knocked(lab, pre) == []
    lab.b["vial"] = (p, quat((0, 1, 0), 20))                                             # in the seat's place, but 20 deg to the carrier
    assert lab.where("vial")[0] is None and knocked(lab, pre) == ["scint_vial_20ml_1"]
    lab.b["vial"] = (p, quat((0, 1, 0), 8))                                              # read leaning once, its name has ended: only the lab names it again
    assert lab.where("vial")[0] is None
    lab.in_hand.discard("holder")
    lab.carry(PAD)
    lab.b["vial"] = (add(PAD, SEATS["pos_1"]), ID)
    assert lab.where("vial")[0] == {"on": "photo_holder", "position": "pos_1"}           # the lab's word, with the holder on its place


def test_carrier_set_down_askew(lab):
    pre = CK.snapshot(lab, skip=["holder"])
    lab.carry((8.1125, 4.075, 0.915), quat((1, 0, 0), 20))                               # on its pad, but resting 20 deg askew on something: not at its place for the lab
    assert lab.where("holder")[0] is None
    loc, _, nums = lab.where("vial")
    assert loc == {"on": "photo_holder", "position": "pos_1"} and nums["rides"] == "in its seat" and nums["lean_to_carrier_deg"] == 0.0
    assert knocked(lab, pre) == []                                                       # the vial sits in its seat: the HOLDER is what is misplaced (the verb's own judge)
    lab.carry((8.1125, 4.075, 0.93), quat((1, 0, 0), 40))                                # tipped 40 deg with its load
    assert lab.where("vial")[0] == {"on": "photo_holder", "position": "pos_1"}
    assert knocked(lab, pre) == ["scint_vial_20ml_1"]                                    # the check's own 30 deg rule is untouched: nothing is loosened


def test_what_is_answered_anew_and_what_is_returned_as_it_came(lab):
    lab.b["vial"] = (add(lab.b["holder"][0], SEATS["pos_2"]), ID)
    raw = type(lab).where._rides_orig
    for given, want in (((None, "elsewhere", {}), {"on": "photo_holder", "position": "pos_2"}),                # never named there by the lab: the task's own name of that seat
                        (({"on": "photo_holder"}, "photo_holder:top", {}), {"on": "photo_holder"}),             # the lab's word, nothing kept before: as it came
                        (({"on": "another_rack"}, "another_rack:top", {}), {"on": "another_rack"}),
                        (({"place": "hood_pad", "position": "P1"}, "hood_pad:P1", {}), {"place": "hood_pad", "position": "P1"}),
                        (({"instrument": "hepatochem_photoredoxbox", "slot": "pos_1"}, "x", {}), {"instrument": "hepatochem_photoredoxbox", "slot": "pos_1"}),
                        (({"robot": "gripper"}, "in the robot gripper", {}), {"robot": "gripper"})):
        lab.__dict__["_rides_was"] = {}
        assert RD.answer(lab, "vial", given)[0] == want
    lab.__dict__["_rides_was"] = {}
    lab.b["bottle"] = (add(lab.b["holder"][0], SEATS["pos_4"]), ID)
    assert RD.answer(lab, "bottle", (None, "elsewhere", {}))[0] == {"on": "photo_holder"}                       # a thing without seat names in the task: "on <carrier>"
    assert raw is Lab.where


def test_the_wrapper_keeps_what_the_where_filter_knows_itself_by_and_comes_off(monkeypatch):
    monkeypatch.setenv(RD.ENV, "1")
    f = lambda self, obj: (None, "elsewhere", {})                                         # noqa: E731
    f._h5, f._h5_orig = True, "the lab's own"
    cls = type("LabF", (Lab,), {"where": f})
    assert RD.install(cls)["rides"] == "on" and RD.install(cls) == {"rides": "already"}
    assert cls.where._h5 is True and cls.where._h5_orig == "the lab's own" and cls.where._rides_orig is f
    assert RD.uninstall(cls) and vars(cls)["where"] is f and not RD.uninstall(cls)


def test_an_error_inside_leaves_the_labs_answer(lab, monkeypatch):
    monkeypatch.setattr(RD, "riding", lambda ex, obj: 1 / 0)
    lab.in_hand.add("holder")
    lab.carry((7.5, 4.03, 1.12))
    assert lab.where("vial")[0] is None and any("ZeroDivisionError" in n for n in RD.STATE["notes"])
