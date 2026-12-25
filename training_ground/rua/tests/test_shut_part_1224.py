"""HOST2_SHUT_PART: a shut door in the way is said by its own name; without the switch not a letter is another."""
import json

import pytest

from rua.bodies._twohand import worldcontact as WC
from rua.host2 import shut_part as SP, step_session as SS

ROOF = "/World/envs/env_0/mt_xpr204e/Geometry/base_link/door_top"
FRAME = "/World/envs/env_0/mt_xpr204e/Geometry/base_link"


def _key(path):
    return "mt_xpr204e" if "/mt_xpr204e" in path else None


def test_the_part():
    assert SP.part(ROOF) == "door_top" and SP.part(ROOF + "/collisions/glass") == "door_top"
    assert SP.part(FRAME) == "" and SP.part("/World/envs/env_0/mt_xpr204e/Geometry/base_link/pan") == ""
    assert SP.part("/World/envs/env_0/lid_20ml_1/Geometry/base_link") == ""                 # a loose lid is a thing of its own, no part
    assert SP.part("/World/L6Room/Colliders/door_1") == "" and SP.part(None) == ""


def test_off_nothing_changes(monkeypatch):
    monkeypatch.delenv("HOST2_SHUT_PART", raising=False)
    assert SP.namer(_key) is _key and SP.words(ROOF, "mt_xpr204e") == "mt_xpr204e"


def test_on(monkeypatch):
    monkeypatch.setenv("HOST2_SHUT_PART", "1")
    f = SP.namer(_key)
    n = f(ROOF)
    assert n == "mt_xpr204e" and n in ("mt_xpr204e",) and json.dumps({"a": n}) == '{"a": "mt_xpr204e"}'      # what things are compared by stays
    assert not isinstance(f(FRAME), WC.Named) and f("/World/envs/env_0/vial_1") is None
    out = WC.said({"control": "move", "status": "stopped", "reason": "in_the_way", "in_the_way": [n], "way_parts": ["held tool_pipette10_bench"], "goal_inside": None, "one_word": {}})
    assert "in its way: door_top of mt_xpr204e (the held tool_pipette10_bench would meet it); no way" in SS._way(out)
    assert WC.said({"goal_inside": {"thing": n, "depth_mm": 7}})["goal_inside"]["thing"] == "door_top of mt_xpr204e"
    assert SP.words(ROOF, "door_top of mt_xpr204e") == "door_top of mt_xpr204e"             # (never said twice)


@pytest.mark.parametrize("path", ["/World/envs/env_0/Articulations_Storage_fridge_4c/Geometry/base_link/door_left/collisions/mesh_0",
                                  "/World/envs/env_0/StaticCarcass_Articulations_Storage_desiccator/base_link/lid_seat/collisions/mesh_0"])
def test_furniture_without_a_key(monkeypatch, path):
    """"door_left of collisions/mesh_0" was said; now the furniture's own name, or what was said before."""
    monkeypatch.setenv("HOST2_SHUT_PART", "1")
    for true_words in ("0", "1"):
        monkeypatch.setenv("HOST2_TRUE_WORDS", true_words)
        was, now = WC.short_name(path), SP.namer(WC.short_name)(path)
        assert now == was and " of coll" not in str(WC.said(now)) and "/" not in str(WC.said(now)).replace(str(was), ""), (was, WC.said(now))
        if getattr(was, "owner", ""):
            assert WC.said(now) == f"{SP.part(path)} of {was.owner}"


@pytest.mark.parametrize("skip, who", [([], "door_top"), ([ROOF], "")])
def test_the_hit_first_other_names(skip, who):
    from rua.isaac import clearance as CL
    hits = [(0.30, FRAME, FRAME + "/collisions/bar"), (0.138, ROOF, ROOF + "/collisions/glass")]
    p = SP.first_path(hits, skip)
    assert SP.part(p) == who and CL.first_other(hits, skip)[0] == (0.138 if who else 0.30)


def test_the_target_line(monkeypatch):
    """The [target] line's reading comes by a route of its own; phi, the events and the verdict beside it are not touched."""
    from rua.host2 import reward_route as RR
    from rua.host2 import session as HS
    from rua.skills import _reward as RW

    monkeypatch.setenv("HOST2_SHUT_PART", "1")
    n = SP.namer(_key)(ROOF)
    sig = lambda s: {"phi": 0.4, "events": [{"kind": "moved", "item": n}], "now": {"next": {"room": {"why": {"why": "goal_inside", "part": "held tool", "thing": n, "mm": 8}}}}}      # noqa: E731
    monkeypatch.setattr(RW, "signal", sig)
    monkeypatch.setattr(HS.TwoHandSession, "reward_hook", None, raising=False)
    ses = type("S", (), {"ad": 1, "_main": lambda self, f: f()})()
    G = {"_need_ep": lambda req: ses, "ROUTES_POST": {}}
    RR.install(G, None, None, lambda m: None)
    r = G["ROUTES_POST"]["/rua/x/reward"]({"ep": "L1"})
    assert r["now"]["next"]["room"]["why"]["thing"] == "door_top of mt_xpr204e"
    assert r["phi"] == 0.4 and r["events"][0]["item"] == "mt_xpr204e"
    monkeypatch.delenv("HOST2_SHUT_PART")
    r = G["ROUTES_POST"]["/rua/x/reward"]({"ep": "L1"})
    assert r["now"]["next"]["room"]["why"]["thing"] == "mt_xpr204e"
