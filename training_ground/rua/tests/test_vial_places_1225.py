"""two room variants of lab 4 that give a 20 mL / 28 mm vial's cap room for the hands: PLGA 'needle_front' (four pads), the sensitiser 'clamp' (one line of the answer)."""
import json
from pathlib import Path

from rua.host2.room import gold as G

INV = Path(G.__file__).resolve().parent / "inventories"
P, S = "l6_lab4_plga_np_size", "l6_lab4_sensitiser_qc_photoox"


def inv(t, v):
    return json.loads((INV / f"{t}.{v}.json").read_text())


def test_needle_front_moves_four_pads_and_nothing_else():
    a, b = inv(P, "needle_c"), inv(P, "needle_front")
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} <= {"arrange", "notes", "about"}
    x, y = a["arrange"], b["arrange"]
    assert {k for k in set(x) | set(y) if x.get(k) != y.get(k)} == {"pads_bench", "pads_storage"}
    p, q = x["pads_storage"]["at"], y["pads_storage"]["at"]
    assert {k for k in p if p[k] != q[k]} == {"pad storage_pad:P2", "pad storage_pad:P6"} and set(p) == set(q)
    assert p["pad storage_pad:P2"] == q["pad storage_pad:P6"] and p["pad storage_pad:P6"] == q["pad storage_pad:P2"]
    at = y["pads_bench"]["at"]
    assert set(at) == {"pad bench_pad:P1", "pad bench_pad:P2", "pad bench_pad:P3", "tools bench"}
    assert at["pad bench_pad:P2"][0] > at["pad bench_pad:P3"][0] + 0.15        # the vial in front of the bottle, seen from the robot


def test_clamp_changes_one_place_of_the_answer():
    a, b = inv(S, "reactor_rack55"), inv(S, "clamp")
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"gold_changes", "notes"}
    assert b["gold_changes"][:-1] == a["gold_changes"]
    old, new, _ = b["gold_changes"][-1]
    x, y = old.split("\n"), new.split("\n")
    assert len(x) == len(y) and [(p, q) for p, q in zip(x, y) if p != q] == [("r robot place hood_pad:P1", "r robot place hood_clamp:C1")]
    script = "\n".join(["r robot place hood_pad:P1", old, "r robot place hood_pad:P1"])
    assert G.changed(script, [b["gold_changes"][-1]]).split("\n").count("r robot place hood_pad:P1") == 2       # another thing's set-down there stays
