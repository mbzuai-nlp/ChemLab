"""HOST2_POUR_ACROSS: a vessel that hangs on two finger ends is leaned across the line between them where a pour's held start looks for its place."""
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NSP

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rua.host2.labtask import heldpour as HP, nearstart as HN  # noqa: E402

ON = {"thumb": 4.5, "index": 4.3, "middle": 0.0}
PADS = {"thumb": np.array([0.0, 0.0, 1.0]), "index": np.array([0.027, 0.0, 1.0]), "middle": np.array([0.027, 0.03, 1.0])}


def hand(on=ON, RA=np.eye(3)):
    return NSP(RA=RA, _finger_on=lambda side, name: dict(on), _faced=lambda side: ({}, ("index",)), _pad=lambda side, f, table=None: PADS[f])


def vessel(line):
    h = HP.Held.__new__(HP.Held)
    h.side, h.z, h.r, h.long, h.fat, h.wide, h.body, h.rim = "right", 0.110, 0.011, 0.110, 0.025, 0.030, 0.045, np.array([0.63, 0.08, 1.15])
    h.Rh, h.ph, h.line, h.vessel = np.eye(3), np.array([0.0, 0.0, 0.16]), line, lambda: (np.zeros(3), np.eye(3))
    return h


def look(monkeypatch, line, bad=lambda *a: ""):
    monkeypatch.setattr(HN, "roots", lambda port, station, places: [("here", np.eye(3), np.zeros(3)), ("u 0.2 v 0.06", np.eye(3), np.zeros(3))])
    go = NSP(bs=NSP(RA=np.eye(3)), port=NSP(body=(None, None, "bench")), body=NSP(fits=lambda bs, side, R, p, root=None, **k: bad(R, p, root), through=lambda bs, side, first, poses, root=None, **k: ("", len(poses))))
    h = vessel(line)
    return list(HP.places(go, h, h.ways(87.0), 102.0, time.time() + 20, {}))


def lean_about(c, line):
    """|cos| between the line, as the vessel stands turned, and the axis it is leaned about."""
    return abs(float(np.dot(c["turn"] @ line, np.cross(HP.UP, c["way"]))))


def test_two_ends_alone_are_an_axle_and_three_are_not():
    assert np.allclose(np.abs(HP.axle(hand(), "right", "flask")), [1, 0, 0])
    assert HP.axle(hand({"thumb": 4.0, "index": 2.0, "middle": 2.0}), "right", "flask") is None
    assert HP.axle(hand({"thumb": 0.0, "index": 2.0, "middle": 2.0}), "right", "flask") is None      # two fingers without the thumb: not this hold
    assert HP.axle(NSP(RA=np.eye(3)), "right", "flask") is None                                       # another hand: as before
    turned = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(np.abs(HP.axle(hand(RA=turned), "right", "flask")), [0, 1, 0])                 # said in the world, not in the robot's frame


def test_the_lean_across_the_line_is_asked_first_and_the_others_stay_behind(monkeypatch):
    line = np.array([1.0, 0.0, 0.0])
    got = look(monkeypatch, line)
    kind = [c["across"] for c in got]
    assert kind[0] and not kind[-1] and kind == sorted(kind, reverse=True)
    assert all((lean_about(c, line) <= HP.ACROSS) == c["across"] for c in got)
    first = [c for c in got if c["across"] and c["heading"] in HP.HEADINGS[0]]
    steep = [c["t"] > HP.LEANS[-1] for c in first if c["root"][0] == "here"]
    assert steep == sorted(steep)                                                                     # the gentle leans before the steep


def test_without_a_line_the_order_is_the_old_one(monkeypatch):
    got = look(monkeypatch, None)
    assert got[0]["spin"] == 0 and all("across" not in c for c in got)


def test_where_nothing_across_fits_the_old_starts_come(monkeypatch):
    line = np.array([1.0, 0.0, 0.0])
    got = look(monkeypatch, line, bad=lambda R, p, root: "" if abs(R[0, 0]) > 0.9 else "wrist 9 mm inside pump")      # only as it is held now
    assert got and not any(c["across"] for c in got if abs(c["way"][0]) < 0.1)


@pytest.mark.parametrize("v,on", [(None, False), ("0", False), ("1", True)])
def test_the_switch(monkeypatch, v, on):
    monkeypatch.delenv("HOST2_POUR_ACROSS", raising=False) if v is None else monkeypatch.setenv("HOST2_POUR_ACROSS", v)
    assert HP.across_on("labware.radleys_rr99070_rbf_50ml") is on


@pytest.mark.parametrize("kind", ["labutopia.erlenmeyer_100ml", "agilent.vial_2ml", "corning.qtube15", None])
def test_it_is_the_50_ml_flask_alone(monkeypatch, kind):
    monkeypatch.setenv("HOST2_POUR_ACROSS", "1")
    assert HP.across_on(kind) is False
