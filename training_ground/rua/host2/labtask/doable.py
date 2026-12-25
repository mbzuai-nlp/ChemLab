"""What the body of a run cannot do (rua/rl_lab/doable/<body>.json, CONTRACT.md section 7): the verbs marked "impossible" are not asked of
the model, the helper does them.  Keys are "<class>|<object or part>|<target kind>"; each part may be "*" or a shell pattern.  A fourth
part "|<task>" keeps a row to the tasks whose id it names ("door|gas_cabinet_flammable:door|*|l6_lab5_*": there the cabinet stands in a cage).

    f = impossible(BODY, TASK)    # a body's name, a file, or a function that gives the name once the host answers; the task's id (None:
                                  # rows for one task do not count);
                                  # read again when the file changes; no file = nothing is impossible
    f(spec) -> the key that says so, or None

A verb's object answers to: its item, the item without its number (vial_2ml_3 -> vial_2ml), the instrument / unit, the part (sash, door),
the key or joint of its gesture, "unit:part".  Its target kind to: the target place, the place without the position (bench_pad:P2 ->
bench_pad), the place with the step's number in the task's list (mt_xpr204e:pan#320: two steps with the same words of which only one can be asked;
name the task in the fourth part, numbers are a list's own), open / shut for doors, lids and valves, the gesture's kind (slide, swing, press), the station of a walk or a cap verb, the place a picked
item stands at (rshelf_A1:T1-03, rshelf_A1)."""
from __future__ import annotations

import json
import re
from fnmatch import fnmatchcase
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2] / "rl_lab" / "doable"
LIKE = "_as"        # "_as": "<other body>" in a body's table: what nobody has shown on this body and the other body cannot do is not asked of it either (most of those rows are the lab's
#                     reasons: a cap that does not fit its tube, a place between glasses; the others no hand has done); its own "shown" rows win (opens())
KEPT = "_kept"      # "_kept": [keys] in such a table: every row the other body was ever not asked for.  Given back to that body (its hand has done it) it stays with the helper here, until this
#                     body's own "shown" row says its own hand has done it.  Made by kept_on(), never by hand; tests/test_second_body_1225.py is red while a row is missing


def names_of(spec) -> tuple:
    """(what the object answers to, what the target kind answers to)."""
    g = spec.get("gesture") or {}
    item, unit, tgt = spec.get("item"), spec.get("instrument"), spec.get("target")
    obj = [item, re.sub(r"_\d+$", "", str(item)) if item else None, unit, g.get("part"), g.get("key"), g.get("joint")]
    obj += [f"{unit}:{x}" for x in (g.get("part"), g.get("key"), g.get("joint")) if unit and x]
    kind = [str(tgt) if tgt is not None else None, str(tgt).split(":")[0] if isinstance(tgt, str) else None, g.get("kind")]
    if spec.get("verb_class") in ("door", "valve"):
        v = g.get("target", tgt)
        shut = str(tgt) in ("shut", "close", "closed") or (isinstance(v, (int, float)) and abs(float(v)) < 1e-6)
        kind += ["shut", "close", "closed"] if shut else ["open"]
    if spec.get("verb_class") in ("base", "uncap", "recap"):     # caps: a hand that opens a tube on the bench may have no way to it on a balance pan or in a hood
        kind.append(spec.get("station"))
    if spec.get("verb_class") == "pick" and spec.get("from_place"):
        kind += [str(spec["from_place"]), str(spec["from_place"]).split(":")[0]]
        if spec.get("k") is not None:      # one pick alone, by the place it is taken from and its number
            kind.append(f"{spec['from_place']}#{spec['k']}")
    if isinstance(tgt, str) and spec.get("k") is not None:      # one step alone, by its number in the task's list
        kind.append(f"{tgt}#{spec['k']}")
    if spec.get("verb_class") in ("uncap", "recap") and spec.get("station") and spec.get("k") is not None:      # a cap step has no target: its station and its number (sensitiser k 187 and 282: the same tube at the same hood)
        kind.append(f"{spec['station']}#{spec['k']}")
    return [str(o) for o in obj if o], [str(k) for k in kind if k]


def match(key, spec, task=None) -> bool:
    given = [p.strip() for p in str(key).split("|")]
    parts = given + ["*", "*"]
    if parts[0] != spec.get("verb_class") or (len(given) > 3 and not fnmatchcase(str(task or ""), given[3])):
        return False
    objs, kinds = names_of(spec)
    ok = lambda pat, names: pat in ("", "*") or any(fnmatchcase(n, pat) for n in names)
    return ok(parts[1], objs) and ok(parts[2], kinds)


def barred(table) -> list:
    """The keys of the rows this body is not asked for."""
    return [k for k, v in table.items() if isinstance(v, dict) and v.get("state") == "impossible"]


def kept_on(own, first, before=()) -> dict:
    """The table of a body that goes by another one, with KEPT as it stands once the other body's table is `first`: all it kept until now, what the tables `before` barred, and what `first` bars.  Nothing ever goes
    out of it.  A key with a step's number ("#113") is good for one list only: once `first` no longer has it, it stays for that thing at that place whatever the number ("#*")."""
    now = set(barred(first))
    seen = [*(own.get(KEPT) or []), *(k for t in before for k in barred(t)), *barred(first)]
    return {**own, KEPT: list(dict.fromkeys(k if k in now else re.sub(r"#\d+", "#*", k) for k in seen))}


def opens(shown, key) -> bool:
    """Does what this body's own hand has shown bring back a step that `key` (of the other body, or kept) bars?  A key that names a place or a task (the bottle on the balance's pan) stays until this body's row names it
    too; a key with a step's number says only that the other body's hand has not done that one yet, and yields."""
    said = lambda k: [p.strip() not in ("", "*") for p in (*str(k).split("|"), "", "")[2:4]]      # noqa: E731
    return "#" in key or all(a or not b for a, b in zip(said(shown), said(key)))


def impossible(body_or_file, task=None):
    """-> f(spec) -> key | None."""
    kept = {"t": None, "keys": [], "shown": [], "more": [], "f": None, "as": None}

    def when():
        return tuple(f.stat().st_mtime for f in (kept["f"], kept["as"]) if f)

    def say(spec):
        if kept["f"] is None:
            b = body_or_file() if callable(body_or_file) else body_or_file
            if not b:
                return None
            kept["f"] = Path(str(b)) if str(b).endswith(".json") else FOLDER / f"{b}.json"
        try:
            if when() != kept["t"]:
                d = json.loads(kept["f"].read_text())
                say_of = lambda x, state: [k for k, v in x.items() if isinstance(v, dict) and v.get("state") == state]      # noqa: E731
                like = kept["f"].with_name(f"{d[LIKE]}.json") if isinstance(d.get(LIKE), str) else None
                more = [*(k for k in d.get(KEPT) or [] if isinstance(k, str)), *say_of(json.loads(like.read_text()), "impossible")] if like else []
                kept.update({"as": like, "keys": say_of(d, "impossible"), "shown": say_of(d, "shown") if like else [], "more": more})
                kept["t"] = when()
        except OSError:
            return None
        except ValueError:                              # being written: what was read last stays
            pass
        k = next((k for k in kept["keys"] if match(k, spec, task)), None)
        if k is None and kept["more"]:
            mine = [s for s in kept["shown"] if match(s, spec, task)]
            k = next((k for k in kept["more"] if match(k, spec, task) and not any(opens(s, k) for s in mine)), None)
        return k
    return say


def main():
    """python -m rua.host2.labtask.doable BODY [TABLE ...] : after a change of the table BODY goes by ("_as"): its own table anew (kept_on); TABLE: older tables of that other body whose rows count too."""
    import os
    import sys
    f = FOLDER / f"{sys.argv[1]}.json"
    own, read = json.loads(f.read_text()), lambda p: json.loads(Path(p).read_text())
    new = kept_on(own, read(FOLDER / f"{own[LIKE]}.json"), [read(p) for p in sys.argv[2:]])
    print("kept from now on:", [k for k in new[KEPT] if k not in (own.get(KEPT) or [])])
    if new != own:
        f.with_suffix(".new").write_text(json.dumps(new, indent=1) + "\n")
        os.replace(f.with_suffix(".new"), f)


if __name__ == "__main__":
    main()
