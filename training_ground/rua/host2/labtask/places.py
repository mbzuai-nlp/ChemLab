"""places.py : a verb's number is its PLACE in the task's verb list, also when verbs before it never happened.

The executor counts the verbs it carries out.  When the text world refuses a command (the fridge door did not stay open: DOOR_SHORT, then "the door is shut"), that command's verbs never happen, and every later verb of
the episode was counted 5 to 40 places too low: rest.json, near.json, the tries of rounds before and the stretches of an exam go by that number (run2, rounds 26 to 29: 14 of 100 rows).  With a Places object on the
executor (ex.places; rua/host2/labtask/gate.py and rua/rl_lab/env.py set it, nobody else: without it the count is as before) a verb is looked up by its command's number and its text, behind the last verb found.
A verb that is not in the list (a walk back that only this episode needed) gets a k above OUT, its own one (samples and rows are joined by episode and k), and n = 0 in the rows: it is asked and
scored like any other, but booked on no place of the list."""
from __future__ import annotations

import json
import os
from pathlib import Path


OUT = 1000                             # k of a verb that is not in the list: 1001, 1002, .. (no list is that long)


class Places:
    def __init__(self, verbs):
        """verbs: [(command number, instruction)] in the list's order; the first verb is place 1."""
        self.verbs = [(str(c), str(t)) for c, t in verbs]
        self.last, self.out = 0, OUT

    @classmethod
    def of(cls, file):
        d = json.loads(Path(file).read_text())
        return cls([(c["i"], v["instruction"]) for c in d["commands"] for v in c.get("verbs") or []])

    def find(self, step, instruction):
        """-> the next place with this command and text | 0."""
        w = (str(step), str(instruction))
        return next((n for n in range(self.last + 1, len(self.verbs) + 1) if self.verbs[n - 1] == w), 0)

    def set(self, ex, spec, step):
        """Before a verb: spec["k"] and the executor's count say its place; one that is not in the list: k above OUT, the count stays."""
        n = self.find(step, spec.get("instruction"))
        if n:
            spec["k"] = self.last = n
            ex.n_verb = n - 1
        else:
            self.out += 1
            spec["k"] = self.out
        return n


def number(k, n):
    """The number a row carries: the place n, 0 for a verb that is not in the list."""
    return 0 if isinstance(k, int) and k > OUT else n


def of_task(task, log=print):
    """The Places of the list that the training's own code names for this task (rua/rl_lab/fleet.py verbs_file) | None (no list: the count as before)."""
    try:
        from rua.rl_lab import fleet
        # this process's own settings are the plan's (fleet.driver_up).  With {} the room (HOST2_ROOM_INVENTORY) was not seen: run3 counted the sensitiser by the list of
        # another room, 119 of its first 382 rows had the number of another verb, and rest.json hit the wrong ones
        return Places.of(fleet.verbs_file(task, dict(os.environ))) if task in fleet.VERBS else None
    except Exception as exc:  # noqa: BLE001 - a task without a list, or a repo without the training's part
        log(f"places: no verb list for {task} ({type(exc).__name__}: {exc}); the verbs are counted")
        return None
