"""A training try that is as good as lost ends before its turns are used up (training only: off unless GATE_DIR/stop.json is there, which rua/rl_lab/stopplan.py writes).

Why: what a round teaches goes with the number of tries, and a fifth of run4's calls went into tries that were no longer to be done.  From turn FIRST on the chance of "done" is read from a table before every
turn: the class, the turns since the last progress, the furthest the try has come, how often this very step was done before.  Under UNDER the try ends there, one in five (GO_ON) goes on all the same: only
they say whether the table still holds, and they stand in it for the four that were ended (weight 1 / GO_ON), else ending the lost ones would make the table's chances rise by itself.
Replay of run4's rounds 3 to 8, the table from earlier rounds only: rua/rl_lab/stopplan.py replay RUN.

GATE_DIR/stop.json   {"mode": "shadow" | "on", "under", "first", "go_on", "round": the round it was made for, "true": see below, "tried": {class: tries}, "classes": {class|since: [done, tries]}, "cells": {class|since|best|record: [done, tries]},
                      "verbs": {verb: [done, tries]}}      verb: as in turns.json (reward.turn_record): task|key, and |start when it does not begin "far"
the row of a try     "stop": {"turn": the turn that was not asked (or would not have been), "p": the table's chance, "worth": p x true, "goes_on": True (by the lot, or because it is only noted: "mode" "shadow"), "mode"}; the end of one that was
                      ended is "hopeless".  "stop_at": {limit: the turn from which on this limit would have ended it}, for the limits ALSO too: it ends nobody
Never: a try of the frozen policy unless the table says "frozen": true (it is the measure: noted, not ended); an exam (its gate folder has no stop.json); a try that began from a mishap (it is there to practise late rescues); a verb of a chain; a recap of a vessel the
model itself has uncapped in this episode.
What the try earns that was ended: neither a loss nor a success, worth(): its chance of being done as its end value (rua/rl_lab/reward.py).  Not p itself: a try is ended where the table says least, so the table
says too little there (run4's rounds 3 to 10 at a limit of .12: foretold 21, done 41 of 427).  "true" is how many times as many were done as foretold, among the tries under the limit that were played to their end."""
from __future__ import annotations

import hashlib
import json

UNDER, FIRST, GO_ON = 0.05, 4, 0.2
SINCE, BEST, RECORD = (2, 4, 7), (0.1, 0.4), (0.3, 0.7)      # edges: turns since the last progress; the furthest phi so far; the step's own share done
N0 = 5.0                                                      # so many tries the class's mean counts as in a cell
ALSO = (0.08, 0.12)                                           # limits that are only written beside
LEAST = 100.0                                                 # tries of a class the table must know before it ends one of it
END, MODES = "hopeless", ("off", "shadow", "on")


def edge(v, edges) -> int:
    return sum(v >= e for e in edges)


def stand(phi) -> tuple:
    """phi_0 .. phi_t-1, the readings before turn t -> (the furthest so far, turns since it last got further)."""
    best, last = 0.0, 0
    for i, p in enumerate(phi):
        if p > best + 1e-6:
            best, last = p, i
    return best, len(phi) - 1 - last


def record(ab) -> float:
    a, b = ab or (0.0, 0.0)
    return (a + 1.0) / (b + 2.0)


def cells(cls, phi, rec) -> tuple:
    best, since = stand(phi)
    c = f"{cls}|{edge(since, SINCE)}"
    return c, f"{c}|{edge(best, BEST)}|{edge(rec, RECORD)}"


def chance(table, cls, verb, phi) -> float:
    """The chance that this try is still done, before turn len(phi)."""
    c, k = cells(cls, phi, record((table.get("verbs") or {}).get(verb)))
    a, n = (table.get("classes") or {}).get(c) or (0.0, 0.0)
    mean = (a + 0.5) / (n + 1.0)
    a, n = (table.get("cells") or {}).get(k) or (0.0, 0.0)
    return (a + N0 * mean) / (n + N0)


def known(table, cls) -> bool:
    return float((table.get("tried") or {}).get(cls) or 0.0) >= LEAST


def hit(table, cls, verb, phi) -> tuple:
    """(turn, chance) of the first turn that would not be asked, for a whole try's readings; (None, None): none."""
    if not known(table, cls):
        return None, None
    for t in range(int(table.get("first", FIRST)), len(phi) + 1):
        if phi[t - 1] < 1.0 and (p := chance(table, cls, verb, phi[:t])) < float(table.get("under", UNDER)):
            return t, p
    return None, None


def worth(p, phi0, phi, partial=0.5) -> float:
    """The end value of a try that was ended at phi with the chance p: what a done one still gets from there (the way to 1, and 1 for the judge's word) by its chance, what a failed one gets else."""
    p = min(1.0, max(0.0, float(p)))
    return p * (2.0 - phi) + (1.0 - p) * partial * max(0.0, phi - phi0)


def lot(*names) -> float:
    return int(hashlib.sha256("|".join(str(n) for n in names).encode()).hexdigest()[:14], 16) / 16 ** 14


class Watch:
    """One try's watch, asked by the step session before every turn: watch(phis, turn) -> True: this turn is not asked, the try ends."""

    def __init__(self, table, cls, verb, u, log=print):
        self.table, self.cls, self.verb, self.u, self.log, self.row = table, cls, verb, u, log, None
        self.at, self.broken = dict.fromkeys(sorted({float(table.get("under", UNDER)), *ALSO})), False

    def rows(self) -> dict:
        """What the try's row says of it."""
        at = {str(u): t for u, t in self.at.items() if t}
        return {**({"stop": self.row} if self.row else {}), **({"stop_at": at} if at else {})}

    def __call__(self, phis, turn) -> bool:
        """Whatever stands in the table: a fault here ends no try and no driver; it is said once and the try is watched no more."""
        if self.broken:
            return False
        try:
            return self.asked(phis, turn)
        except Exception as exc:  # noqa: BLE001
            self.broken = True
            self.log(f"  the watch for a hopeless try is off for this try: {type(exc).__name__}: {exc}"[:300])
            return False

    def asked(self, phis, turn) -> bool:
        if all(self.at.values()) or turn < int(self.table.get("first", FIRST)) or not phis or phis[-1].get("phi") is None:      # (a reading that was lost says nothing)
            return False
        by, phi = {int(x.get("turn") or 0): x.get("phi") for x in phis}, []
        for t in range(turn):                                      # as reward.verb_of: a reading that was lost is the one before it
            phi.append(float(by[t]) if by.get(t) is not None else phi[-1] if phi else 0.0)
        if phi[-1] >= 1.0:
            return False
        p = chance(self.table, self.cls, self.verb, phi)
        for u in self.at:
            if p < u and not self.at[u]:
                self.at[u] = turn
        if self.row is not None or p >= float(self.table.get("under", UNDER)):
            return False
        on = self.table.get("mode") == "on"
        go = not on or self.u < float(self.table.get("go_on", GO_ON))
        self.row = {"turn": turn, "p": round(p, 4), "worth": round(min(1.0, p * float(self.table.get("true") or 1.0)), 4), "mode": "on" if on else "shadow", **({"goes_on": True} if go else {})}
        if not go:
            self.log(f"  the try ends before turn {turn}: its chance of being done is {p:.2f}")
        return not go


class Stopper:
    """What the driver asks for one task: watch(..) at the start of a try -> its Watch, or None.  gate: gate.py's Gate."""

    def __init__(self, gate, task):
        self.gate, self.task = gate, f"{task}@{gate.body}" if gate.body else str(task)
        self.file, self.kept = gate.file.with_name("stop.json"), {"t": None, "table": None}

    def table(self):
        """The table as it stands now (read again when it changes); None: no file, or none that can be read."""
        try:
            t = self.file.stat().st_mtime_ns
        except OSError:
            return None
        if t != self.kept["t"]:
            try:
                d = json.loads(self.file.read_text())
                self.kept.update(t=t, table=d if isinstance(d, dict) and d.get("mode") in MODES[1:] and d.get("classes") else None)
            except (OSError, ValueError):
                return self.kept["table"]                          # written this moment: the one before
        return self.kept["table"]

    def spared(self, spec, start):
        """Why this try is not even noted; None: it may be ended (the frozen policy's: see watch)."""
        g, k = self.gate, spec.get("k")
        c = getattr(g, "chain", None)
        if (start.get("start") or "far") == "mishap":
            return "mishap"
        if c and c["ep"] == g.p.get("ep") and k in c["ns"]:
            return "chain"
        if spec.get("verb_class") == "recap" and (g.p.get("ep"), spec.get("item")) in getattr(g, "uncapped", ()):
            return "own uncap"
        return None

    def watch(self, spec, start, step, begun="far"):
        """-> Watch or None; a fault here is no reason to end a driver either."""
        try:
            return self.of_try(spec, start, step, begun)
        except Exception as exc:  # noqa: BLE001
            self.gate.log(f"  no watch for a hopeless try: {type(exc).__name__}: {exc}"[:300])
            return None

    def of_try(self, spec, start, step, begun):
        """Asked after gate.marks (which draws the frozen policy's tries).  begun: the row's "start" where it is not start's own (earlier.py: "again")."""
        table = self.table()
        if table is None or not known(table, spec.get("verb_class")) or self.spared(spec, start):
            return None
        if self.gate.drawn and self.gate.drawn[2] and not table.get("frozen"):
            table = dict(table, mode="shadow")
        begun = begun if begun != "far" else start.get("start") or "far"
        verb = f"{self.task}|{step}|{spec.get('instruction')}" + ("" if begun == "far" else f"|{begun}")
        return Watch(table, spec.get("verb_class"), verb, lot(self.gate.out.name, self.gate.p.get("ep"), spec.get("k"), self.gate.p.get("round"), "stop"), self.gate.log)
