"""things stand where a hand of the robot gets them (inventories of labs 1, 4, 5) and the helper lays a cap where a hand can take it up again."""
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

import rua.host2.labtask.assist as AS

INV = Path(__file__).resolve().parents[1] / "host2/room/inventories"
VERBS = Path(__file__).resolve().parents[1] / "host2/checks/room"


def _inv(task):
    return json.loads((INV / f"{task}.json").read_text())


def test_bottles_out_of_the_corners():
    s, p, h = _inv("l6_lab4_sensitiser_qc_photoox"), _inv("l6_lab4_plga_np_size"), _inv("l6_lab5_parr_hydrogenation")
    assert {"rose_bengal_1mm", "rose_bengal_1mm_b", "alpha_terpinene_25ml", "methanol_uvasol_2_5l"} <= set(s["record_shift"])
    assert "acetonitrile_1l" in p["record_shift"] and {"pd_c_10", "styrene_250ml"} == set(h["record_shift"])
    assert _inv("l6_lab1_acetanilide_campaign")["record_shift"] == {"water_ultrapure_1l": [0.56, 0.8925, -0.4215]}


def test_the_methanol_is_used_on_the_storage_bench_with_a_pipette_beside_it():
    inv = _inv("l6_lab4_sensitiser_qc_photoox")
    at = inv["arrange"]["pads_storage"]["at"]
    assert inv["items"]["methanol_uvasol_2_5l"]["location"] == {"place": "storage_pad", "position": "P6"} == inv["text_world_start"]["methanol_uvasol_2_5l"]
    assert inv["tools"]["pads_storage"] == "storage:stand"                                      # the pipettes the scene takes for a container on a storage pad
    bottle, stand, target = at["pad storage_pad:P6"], at["tools storage"], at["pad storage_pad:P3"]
    assert 0.0665 + 0.0965 + 0.10 < math.dist(bottle, stand[:2]) < 0.40 and math.dist(bottle, target) < 0.25      # room for the loose cap between; all of it before one standing place
    for n in ("lab4_sensitiser_qc_photoox_verbs.json", "lab4_sensitiser_qc_photoox_parts_verbs.json"):
        d = json.loads((VERBS / n).read_text())
        assert d["gold_changes"] == inv["gold_changes"] and "methanol_uvasol_2_5l" in d["text_world_start"], n


def _spots(monkeypatch, free, walled, room=lambda x, y: True, station=None):
    import sys
    spec = {"b": {"base_offset_m": 0.0, "cap": "c", "radius_m": 0.028, "height_m": 0.1}, "c": {"radius_m": 0.029}}
    X = NS(asset_spec=lambda a: spec[a])
    for name, mod in (("matterix_tasks", NS()), ("matterix_tasks.chemlab_embodied", NS(crosswalk=X)), ("matterix_tasks.chemlab_embodied.crosswalk", X)):
        monkeypatch.setitem(sys.modules, name, mod)
    inner = NS(scene=NS(assets={"bottle": "b"}), env=NS(scene=NS(rigid_objects={})), pose=lambda n: ((0.31, 0.0, 0.9), None))
    st = {"direction_xy": (0.0, 1.0), "facing_yaw": 0.0, "origin_xy": [0.0, 0.0], **(station or {})}
    port = NS(_inner=lambda: inner, body=(0, 0, "hood"), SC=NS(stations=lambda i: {"hood": st}, env_origin=lambda i: (0.0, 0.0, 0.0)))
    monkeypatch.setattr(AS, "_flat", lambda x, y, z, r, **k: 0.9 if free(x, y) else None)
    monkeypatch.setattr(AS, "_hand_room", lambda x, y, z, rc, **k: room(x, y))
    monkeypatch.setattr(AS, "_walled", lambda x0, y0, z, x, y, r0: walled(x, y))
    return AS._beside(port, "bottle")


def test_a_cap_stays_on_its_bottles_side_of_a_wall(monkeypatch):
    """Lab 1, aniline beside the hood's side wall: the cap lay on the bench outside the hood."""
    s = _spots(monkeypatch, lambda x, y: y < -0.3 or x > 0.55 or (x < 0.25 and y > 0.28), lambda x, y: y < -0.14)
    (x, y, _z), name = s[0]
    assert y > -0.14 and x <= 0.48 and "on the same surface" in name                             # not outside, not 0.55 m deep: a free spot before the body
    assert not _spots(monkeypatch, lambda x, y: True, lambda x, y: y < -0.14)[0][1].endswith("same surface")      # a free spot beside it: as before
