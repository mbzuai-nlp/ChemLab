"""bodybook.py - a run whose simulators are not all the same robot.  Nothing here does anything unless the plan names bodies:

    fleet.py plan --bodies unitree_g1d_dex3=3,unitree_h2plus=1        (or env RL_BODIES; as for tasks: 3 of 4 simulators of every task, at least one each)

fleet.json then holds "bodies" (what was asked for), "body" (the run's own one: RL_BODY when it is among them, else the first named) and in every slot its "body".  A plan without them is
read, started and counted exactly as before.  One policy learns from all of them; what is kept per body:
  simulator   host_up.sh gets the slot's body (RL_BODY) and the settings that body needs (rua/bodies/<body>/run.json "host_env": they win over the plan's); a simulator that is another
              robot than its slot says gets no driver (RUN/ALERT)
  book        a verb of another body than the run's own is booked under "<task>@<body>" wherever the run's own is booked under "<task>": the verbs that rest and the worth they are chosen by
              (gate/rest.json, curriculum.py), the baseline of a verb and of a task (reward.py, advantage.py), the slopes (progress.py), the lead (lead.py).  The driver says it in every row
              ("body" in verbs.jsonl; its env RL_BOOK_BODY, set by fleet.driver_up), so a slot whose body is changed later does not change what was counted before
  near starts gate/near.json "bodies": {<body>: {"rounds", "state", "said"}}: a body goes its own way from the held start to the far one (nearstart.py)
  exam        evaluate.py --bodies: result.json is the run's own body as before, "bodies": {<other>: its own result}: never one number of two robots
Shared on purpose: the value's fit on phi and the turn, and the scale of a class (advantage.py, reward.class_scales); each body has its own level above the fit, and its own mean is taken off."""
from __future__ import annotations

import json
import os
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / "bodies"
DEFAULT = "unitree_g1d_dex3"                      # as host_up.sh
ENV = "RL_BOOK_BODY"                              # a driver's: the body its rows are booked under; not set = the run's own


def asked(spec) -> dict:
    """"a=3,b=1" or "a,b" -> {body: share}; {} = not set.  A body that has no folder in rua/bodies stops the start."""
    out = {}
    for w in [w.strip() for w in str(spec or "").split(",") if w.strip()]:
        b, _, n = w.partition("=")
        out[b.strip()] = out.get(b.strip(), 0.0) + float(n or 1)
    bad = [b for b, n in out.items() if not (FOLDER / b / "__init__.py").is_file() or n <= 0]
    if bad:
        raise SystemExit(f"--bodies {spec}: no such body, or no share: {', '.join(bad)}")
    return out


def own(bodies) -> str:
    """The run's own body among those asked for."""
    b = os.environ.get("RL_BODY") or DEFAULT
    return b if b in bodies else next(iter(bodies))


def shared(slots, bodies) -> list:
    """[(body, its simulators)] of one task's simulators, in blocks by the shares, at least one each; nothing asked for: [(None, all)]."""
    if not bodies:
        return [(None, list(slots))]
    if len(slots) < len(bodies):
        raise SystemExit(f"{len(bodies)} bodies for {len(slots)} simulators of a task: a simulator is one robot")
    total, out, at, done = sum(bodies.values()), [], 0, 0.0
    for i, (b, n) in enumerate(bodies.items()):
        done += n
        end = len(slots) if i == len(bodies) - 1 else min(len(slots) - (len(bodies) - 1 - i), max(at + 1, round(len(slots) * done / total)))
        out.append((b, list(slots)[at:end]))
        at = end
    return out


def other(plan, s) -> str:
    """The body of a slot when it is not the run's own, else ''."""
    b = ((plan.get("slots") or {}).get(str(s)) or {}).get("body")
    return b if b and b != plan.get("body") else ""


def others(plan) -> list:
    """The bodies beside the run's own, in the plan."""
    return sorted({other(plan, s) for s in plan.get("slots") or {}} - {""})


def book(task, body="") -> str:
    return f"{task}@{body}" if body else task


def body_in(name) -> str:
    """The other body a book's name (or a verb's, "book|key") holds, '' = the run's own."""
    return str(name).split("|", 1)[0].partition("@")[2]


def books(plan) -> list:
    """[(book, task, the slot's body or None)] of a plan, each once."""
    run = (plan.get("driver") or {}).get("task")
    out = {}
    for s, v in (plan.get("slots") or {}).items():
        task = ((v or {}).get("driver") or {}).get("task") or run
        out[book(task, other(plan, s))] = (task, (v or {}).get("body"))
    return [(b, *out[b]) for b in sorted(out, key=str)]


def host_env(body) -> dict:
    """The settings a simulator of this body needs whatever the run's plan says (rua/bodies/<body>/run.json); {} = none, or no body named."""
    f = FOLDER / str(body or "-") / "run.json"
    return {k: str(v) for k, v in json.loads(f.read_text())["host_env"].items()} if body and f.is_file() else {}


def another_robot(body, health) -> str:
    """Why a simulator is not the robot its slot names, '' = it is, or nobody named one."""
    is_ = (health or {}).get("body")
    return f"the simulator is a {is_}, the plan says {body}" if body and is_ and is_ != body else ""
