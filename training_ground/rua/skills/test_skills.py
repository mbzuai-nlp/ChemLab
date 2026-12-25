"""The skill packs and the body pack hold together: the packs are the 17 classes, each has its card and its four parts, what a
card says is true of the files, the old entry points still answer through the packs, and the generated cards are current."""
import ast
import os
import re
import subprocess
import sys

import pytest

from rua import api, bodies
from rua import skills as SK
from rua.skills import cards

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def test_the_packs_are_the_classes():
    assert SK.NAMES == tuple(api.RUA_CLASSES)
    on_disk = sorted(d for d in os.listdir(HERE) if os.path.isfile(os.path.join(HERE, d, "__init__.py")))
    assert on_disk == sorted(SK.NAMES)


@pytest.mark.parametrize("name", SK.NAMES)
def test_pack_card_and_parts(name):
    p = SK.pack(name)
    assert p.name == name and p.title and p.does and p.chemlab and p.codes
    assert set(p.needs) <= set(SK.ABILITIES)          # 12-19 (park): p.primitives <= the Franka's CONTROLS left with the Franka contract
    for part in SK.PARTS:                                    # every pack has all four parts as files of its own folder
        assert os.path.isfile(os.path.join(HERE, name, part + ".py")), (name, part)
        src = open(os.path.join(HERE, name, part + ".py"), encoding="utf-8").read()
        fn = {"instruction": "instruction", "facts": "step_facts", "scene": "begin", "judge": "check"}[part]
        assert any(isinstance(n, ast.FunctionDef) and n.name == fn for n in ast.parse(src).body), (name, part, fn)
    for m in p.scene_modules + tuple(v[2] for v in p.variants):   # the modules a card points to exist
        path = m.split(".")
        while path and not os.path.isfile(os.path.join(REPO, *path) + ".py"):
            path = path[:-1]
        assert path, m


@pytest.mark.parametrize("name", SK.NAMES)
def test_success_text_and_codes(name):
    from rua.xh import facts as F

    p, text = SK.pack(name), F.check_text(name)
    assert text.startswith("Success:") and "{" not in text and "}" not in text
    assert F.CHECKS[name] == SK.success_text(name)            # the manual's table is read from the packs (the Franka's words)
    named = set(re.findall(r"\b[A-Z][A-Z_]{3,}\b", text)) - {"TCP"}
    assert named <= set(p.codes), (name, named - set(p.codes))     # every code the text names is on the card
    # ... and every code on the card is one the pack's judge (or the scene module it calls) can answer
    srcs = [open(os.path.join(HERE, name, "judge.py"), encoding="utf-8").read()]
    for other in cards.uses(name, "judge"):
        srcs.append(open(os.path.join(HERE, other, "judge.py"), encoding="utf-8").read())
        for o2 in cards.uses(other, "judge"):
            srcs.append(open(os.path.join(HERE, o2, "judge.py"), encoding="utf-8").read())
    for m in p.scene_modules + ("rua.isaac.checks",):
        srcs.append(open(os.path.join(REPO, *m.split(".")) + ".py", encoding="utf-8").read())
    blob = "\n".join(srcs)
    assert not [c for c in p.codes if f'"{c}"' not in blob and f"'{c}'" not in blob], name


def test_sentences():
    s = SK.instruction
    assert s("pick", {"args": ["flask_1"]}, None, None) == "Pick up flask_1."
    assert s("place", {"args": ["flask_1", "bench_a"]}, "flask_1", None) == "Place flask_1 at bench_a."
    assert s("base", {"args": ["hood_1"]}, None, None) == "Move the robot to hood_1."
    assert s("valve", {"args": ["n2_cyl", "close"]}, None, None) == "Close the valve of n2_cyl."
    assert s("press", {"instrument": "hp_1"}, None, {"key": "start", "hold_s": 2.0}) == "Press the start key of hp_1 and hold it pressed for 2.0 s."
    assert s("door", {"instrument": "oven"}, None, {"part": "door", "kind": "swing", "target": 0.0}) == "Close the door of oven to 0.000 rad."
    assert s("swirl", {"args": ["flask_1", "10 s"]}, None, None) == "Swirl flask_1 for 10 s."
    for c in ("pour", "pipette", "scrape"):                   # never the bare verb with a hanging space
        assert s(c, {"args": []}, None, None) == c.capitalize() + "."
    from rua.isaac import index as IX

    for c in SK.NAMES:                                        # the old entry point answers through the packs
        v = {"args": ["a", "b"], "instrument": "i"}
        g = {"key": "k", "part": "p", "kind": "slide", "target": 0.1}
        assert IX.instruction(c, v, "h", g) == SK.instruction(c, v, "h", g)
    assert IX.instruction("no_such_class", {}, None, None) == ""
    assert IX.transfer_instruction is __import__("rua.skills._transfer", fromlist=["x"]).transfer_instruction


def test_sentence_at_reset():
    from rua.skills._transfer import restate, transfer_instruction

    assert restate("pick", "Pick up a.", {}, {}) == "Pick up a."                    # other classes: unchanged
    assert restate("scrape", "Scrape .", {"args": []}, {}) == "Scrape."             # no plan (containers not in the scene)
    assert restate("pour", None, {"args": []}, None) == "Pour."
    assert restate("pipette", "Pipette from a to b.", {}, {}) == "Pipette from a to b."
    plan = {"source": "a", "target": "b", "asked_m3": 2e-6}                         # a plan that names the transfer wins
    assert restate("pour", "Pour .", {}, plan) == transfer_instruction("pour", plan) == "Pour 2 mL from a (in the hand) into b."


def test_scripts_have_no_relative_imports():
    """The host files are started as scripts (rua/isaac/launch.sh: run_frozen.py <build> rua/isaac/host.py), so a relative import in
    them raises at run time; inside a try / except it then silently takes the fallback (12-17: the contact rule was reported "off"
    and the transfer sentence stayed "Pour ." on every real host until the simulator smoke run showed it)."""
    import glob

    for f in sorted(os.path.relpath(p, REPO) for p in glob.glob(os.path.join(REPO, "rua", "isaac", "host*.py"))):
        path = os.path.join(REPO, f)
        if not os.path.isfile(path):
            continue
        tree = ast.parse(open(path, encoding="utf-8").read())
        bad = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level > 0]
        assert not bad, f"{f}: relative imports at lines {bad}"


def test_registry_does_not_hide_a_broken_part(monkeypatch):
    assert SK.load("pick", "nothing") is None and SK.load("nothing", "judge") is None
    assert SK.check("nothing", None, {}) is None and SK.step_facts("nothing", None, {}, []) is None
    SK.begin("nothing", None, {}, None, None, {}, [])         # a class with no pack sets nothing up
    assert callable(SK.load)                                  # importing the pack named part did not replace a registry function
    import importlib

    def boom(full):
        raise ModuleNotFoundError("No module named 'torch'", name="torch")

    monkeypatch.setattr(importlib, "import_module", boom)
    monkeypatch.setattr(SK, "_MODS", {})
    with pytest.raises(ModuleNotFoundError):                  # a part whose own import fails is an error, not "the pack has no such part"
        SK.load("pick", "judge")






def test_old_names_still_answer():
    import importlib.util

    if importlib.util.find_spec("torch") is None:             # checks / primitives need the simulator's Python
        pytest.skip("no torch in this Python")
    from rua.isaac import checks as CH
    from rua.isaac import step_facts as SF

    for n in ("PressWatch", "PourWatch", "SwirlWatch", "check_pick", "check_place", "check_door", "check_uncap", "check_recap", "check_base",
              "check_turn_part", "check_part", "CAP_FLOOR_Z_M", "QUARTER_RAD"):
        assert getattr(CH, n) is not None, n
    for n in ("press_key_lines", "PRESS_TOOL_RULE", "cap_pad_text", "place_tolerance"):
        assert getattr(SF, n) is not None, n


def test_cards_and_registry_need_the_standard_library_only():
    code = ("import sys; sys.path.insert(0, %r); import rua.skills as SK, rua.bodies as B\n"
            "[SK.pack(n) for n in SK.NAMES]; B.current(); from rua.skills import cards; cards.index()\n"
            "bad = [m for m in ('numpy', 'torch', 'scipy') if m in sys.modules]; print(bad); sys.exit(1 if bad else 0)" % REPO)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr


def test_cards_are_current():
    # as a reader asks it: in a process of its own, with this version's settings (the tests themselves run without them)
    r = subprocess.run([sys.executable, "-m", "rua.skills", "--check"], cwd=REPO, env={k: v for k, v in os.environ.items() if k != "RL_SETTINGS"}, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-600:] + r.stderr[-600:] + "run: python -m rua.skills --write-cards"
