"""12-23 (the request): a stand pad of an instrument that takes conical tubes of BOTH sizes gets two tube holders.

`HOST2_TUBE_PAIR` (default 0 = as before; set by rua/rl_lab/host_up.sh).

The place: `shimadzu_icpe9800:sample` in lab 2 (l6_lab2_icp_calibration: qtube50_1, qtube15_5, qtube50_2 are set down there to be aspirated).  A conical
tube does not stand on a flat pad; the build gives a place its single-tube holder (SP Bel-Art 18796-0000, tube_holder.py) only where ONE
tube size is used, so `blank` and `standard` have one and `sample` had none ('also takes [] - no holder').

The real thing: the ICPE-9800 brochure (C113-E015) names free aspiration through a suction tube and autosamplers as options, no stand for a single tube: the
tube stands in a bench holder beside the instrument.  The Bel-Art holder is re-set by hand between 15 and 50 mL (its supports are re-inserted), and the build
has it in its two configurations (labware.belart_18796_tube_holder_15ml / _50ml, 76.2 mm across, 67.3 mm high, seats 4.15 / 15.66 mm over the base: the
data sheet cited in tube_holder.py).  One 50 mL holder for both is wrong (tube_holder.py: a 15 mL tube in the open 31.5 mm bore leans 10.3 deg); two holders
side by side is what a chemist puts there.

What changes with the switch: two holders stand on the stand pad, their middles HALF_M left and right of the place's point along the row of stands (84 mm
from middle to middle: 7.8 mm between the two bodies; the next stand is 170 mm away, STAND_PITCH_M; the row's direction: from the nearest other stand of the
instrument to this one, so the 15 mL holder is the one on the instrument's side).  The place keeps its name; where a tube is put there
depends on the tube (the build's own rule, holders._target: the holder of this instrument that holds this kind of tube).  Golds, grading and the texts'
place names do not change.  ESTIMATE: HALF_M (our choice of spacing, nobody's product)."""
from __future__ import annotations

import math
import os

ENV = "HOST2_TUBE_PAIR"
HALF_M = 0.042
SIDE = {"t15": 1.0, "t50": -1.0}           # along the row of stands, + = away from the nearest other stand (towards the instrument)


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def origins(rest_w, along) -> dict:
    """seat -> where its holder stands (world), from the place's point and the row's direction (x, y)."""
    n = math.hypot(float(along[0]), float(along[1])) or 1.0
    ux, uy = float(along[0]) / n, float(along[1]) / n
    return {s: (float(rest_w[0]) + k * HALF_M * ux, float(rest_w[1]) + k * HALF_M * uy, float(rest_w[2])) for s, k in SIDE.items()}


def row(scene, iid, slot, t0, stands) -> tuple:
    """the direction of the row of stands at this place: from the nearest other stand of the instrument to this one; none there: the place's own yaw."""
    best = None
    for other in stands:
        if other == slot:
            continue
        try:
            t = scene._plain_target({"instrument": iid, "slot": other})
        except Exception:  # noqa: BLE001
            t = None
        if t is None or getattr(t, "station", None) != t0.station:
            continue
        d = (float(t0.rest_w[0]) - float(t.rest_w[0]), float(t0.rest_w[1]) - float(t.rest_w[1]))
        if math.hypot(*d) > 1e-4 and (best is None or math.hypot(*d) < math.hypot(*best)):
            best = d
    if best is None:
        y = float(getattr(t0, "yaw_w", 0.0) or 0.0)
        best = (math.cos(y), math.sin(y))
    return best


def pairs(TH, scene, existing, out) -> list:
    """Adds the pairs to the build's plan `out` (name -> entry, the form of tube_holder.plan's instrument entries).  -> names added."""
    from matterix_tasks.chemlab_embodied import stations_more as SM

    uses, added = TH._uses(scene), []
    if uses is None:
        return added
    both = {TH.FALCON15, TH.FALCON50}
    for key, (_loc, assets) in sorted(uses.items(), key=lambda kv: kv[0]):
        if key[0] != "i" or set(assets) != both:
            continue                                     # only a place that takes the two tube sizes and nothing else
        iid, slot = key[1], key[2]
        if slot not in (SM.STANDS.get(iid) or ()) or iid not in (getattr(scene, "instruments", None) or {}):
            continue
        if any(h.get("instrument") == iid and slot in (h.get("seats") or {}) for h in list(out.values()) + list(existing.values())):
            continue
        t0 = scene._plain_target({"instrument": iid, "slot": slot})
        if t0 is None or getattr(t0, "kind", None) not in TH.PAD_KINDS:
            continue
        new = {}
        for seat, o in origins(t0.rest_w, row(scene, iid, slot, t0, SM.STANDS.get(iid) or ())).items():
            new[f"tube_{iid}_{slot}_{seat[1:]}".lower()] = {"type": TH.TYPES[seat], "place": iid, "instrument": iid, "station": t0.station, "spot": t0.spot,
                                                           "origin_w": o, "yaw": 0.0, "seats": {slot: seat}, "kind0": "slot", "ref": None, "lift_m": None, "lift": None}
        others = [h for h in list(out.values()) + list(existing.values()) if h.get("station") == t0.station]
        if any(math.hypot(h["origin_w"][0] - e["origin_w"][0], h["origin_w"][1] - e["origin_w"][1]) < 2 * TH.RADIUS_M + 0.005 for h in others for e in new.values()):
            print(f"[host2] tube pair: {iid}:{slot}: another holder stands within a pair's footprint - none added", flush=True)
            continue
        out.update(new)
        added += list(new)
    return added


def together(ent, poses, movable, iid, slot) -> list:
    """The room moves what stands at one stand place as one thing, found within 20 mm of the first tube's seat (room/spots._things).
    A pair stands 42 mm left and right of the place: its two holders and the place's pad belong to that one thing.  -> ent, widened."""
    if not on():
        return ent
    pair = [k for k in (f"holder_tube_{iid}_{slot}_{n}".lower() for n in ("15", "50")) if k in movable and (poses.get(k) or {}).get("pos") is not None]
    if len(pair) != 2:
        return ent
    mid = [0.5 * (poses[pair[0]]["pos"][i] + poses[pair[1]]["pos"][i]) for i in (0, 1)]
    pads = [k for k in movable if k.startswith("pad_") and math.hypot(poses[k]["pos"][0] - mid[0], poses[k]["pos"][1] - mid[1]) < 0.02]
    return list(dict.fromkeys(list(ent) + pair + pads))


def install(TH) -> bool:
    """tube_holder.plan with the pairs (once per process; the planner keeps its dict as the scene's cache, the pairs go into that dict)."""
    if not on() or getattr(TH.plan, "_pairs", False):
        return False
    fn = TH.plan

    def plan(scene, existing):
        out = fn(scene, existing)
        if "_tube_pairs" not in scene.__dict__:
            scene.__dict__["_tube_pairs"] = pairs(TH, scene, existing, out)
            if scene.__dict__["_tube_pairs"]:
                scene.__dict__["_th4370"] = out
                print("[host2] tube pair: " + "; ".join(f"{n} at ({out[n]['origin_w'][0]:.4f}, {out[n]['origin_w'][1]:.4f}, {out[n]['origin_w'][2]:.4f})" for n in scene.__dict__["_tube_pairs"]), flush=True)
        return out
    plan._pairs = True
    for k in ("_plain",):                                # room/carrier.py cold_tubes marks its own wrapper: keep the mark
        if getattr(fn, k, False):
            setattr(plan, k, True)
    TH.plan = plan
    return True
