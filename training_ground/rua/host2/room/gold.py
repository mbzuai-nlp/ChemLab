"""12-22: a lab task's gold as a room plays it (inventory field 'gold_changes').

The text world knows places a room has no body for (lab 1: the glassware cabinet, the bench beside the hood).  Where the task's gold puts a used,
ungraded thing down at such a place, the inventory names the line and the line used instead: [[line of the gold, line in this room, why], ...].
Chemistry, amounts and grading are the gold's own.  A task without the field gets its gold as it is."""
from __future__ import annotations


def changed(script: str, table) -> str:
    """The script with every line (or run of lines, joined by newlines) of the table replaced wherever it stands; one that is not in the script is an
    error (the gold moved on: look at the table).  Lines are compared without their indentation; the new lines take that of the first old one."""
    lines, bare = script.split("\n"), [ln.strip() for ln in script.split("\n")]
    rows, seen, out, i = [(old, [x.strip() for x in old.split("\n")], new.split("\n")) for old, new, *_ in table], set(), [], 0
    rows.sort(key=lambda r: -len(r[1]))                                  # a run of lines before a single line it contains
    while i < len(lines):
        hit = next((r for r in rows if bare[i:i + len(r[1])] == r[1]), None)
        if hit is None:
            out.append(lines[i])
            i += 1
            continue
        pad = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
        out += [pad + x.strip() for x in hit[2]]
        seen.add(hit[0])
        i += len(hit[1])
    gone = [r[0] for r in rows if r[0] not in seen]
    if gone:
        raise RuntimeError(f"gold_changes: not in the gold: {gone}")
    return "\n".join(out)


def room_gold(task: dict, task_id=None) -> dict:
    """The task (a copy) with its gold as this room plays it; the task itself when its inventory names no change, or when it is such a copy already
    (a new text may contain the old line: put in twice it would be done twice)."""
    from .port import inventory

    tid = task_id or task.get("task_id") or task.get("id") or task.get("name")
    table = [] if task.get("gold_of_room") else (inventory(tid) or {}).get("gold_changes") or []
    return dict(task, gold=changed(task["gold"], table), gold_of_room=True) if table else task
