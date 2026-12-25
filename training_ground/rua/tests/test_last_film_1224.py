"""HOST2_LAST_FILM: 0 = the lab's planner as it is; 1 = a draw out of 1.3 to 1.5 mm is planned, the tip's end 0.3 mm over the floor, with the true surface."""
import math
import types

import pytest

from rua.host2.room import last_film as LF

NS = types.SimpleNamespace


class Dish:
    """A round vessel with a flat floor, as wide as the Parr's (0.506 mL a mm)."""
    floor, top, surface = 0.002, 0.10, False
    area = 0.506e-6 / 1e-3

    def level(self, v):
        return self.floor + v / self.area


class Phase(NS):
    pass


IN = Dish()
HOLD = NS(type_id="vessel", base_w=(1.0, 2.0, 0.9))
T = NS(interior=lambda t: IN, holder_of=lambda sc, c, at: (HOLD, None), fill_of_world=lambda w, c: w[c])


def planner(calls):
    def _plan(scene, verb, plan, world, fills, need_ik, base_of, tool, ends):
        fl = (fills or {}).get("src") or world["src"]
        lvl = IN.level(fl["liquid_m3"])
        calls.append(round(1e6 * fl["liquid_m3"], 4))
        if verb == "pipette" and lvl - IN.floor < 0.0015:
            return NS(ok=False, why="cannot be immersed", phases=[], details={"phase": "aspirate", "level_mm": round(1e3 * (lvl - IN.floor), 2)})
        W = (1.0, 2.0, 0.9 + max(IN.floor + 0.001, lvl - 0.003))
        path = [((1.0, 2.0, 1.1), "R"), (W, "R")]
        return NS(ok=True, why=None, phases=[Phase(W=W, path=path, holder=HOLD, level_z=0.9 + lvl)], details={"source_level_z_m": lvl})
    return _plan


def ask(monkeypatch, ml, on="1", verb="pipette", fills=True):
    monkeypatch.setenv(LF.ENV, on)
    calls, log = [], []
    f = LF.wrap(planner(calls), T, log.append)
    fl = {"src": {"liquid_m3": ml * 1e-6, "solid_m3": 0.0}}
    keep = {"src": dict(fl["src"])}
    tp = f(None, verb, {"source": "src", "target": "dst"}, fl, fl if fills else {}, False, None, None, {})
    assert fl == keep                                       # the ledger's own numbers are not written to
    return tp, calls, log


def test_off_is_the_lab_as_it_is(monkeypatch):
    monkeypatch.delenv(LF.ENV, raising=False)
    assert not LF.on() and LF.install() == {}
    tp, calls, _ = ask(monkeypatch, 0.7511, on="0")
    assert not tp.ok and calls == [0.7511]


@pytest.mark.parametrize("fills", [True, False])
def test_the_parrs_rest_is_planned_with_the_true_surface(monkeypatch, fills):
    tp, _, log = ask(monkeypatch, 0.7511, fills=fills)
    ph = tp.phases[0]
    deep = 0.7511 / 0.506 * 1e-3
    assert tp.ok and math.isclose(ph.W[2], 0.9 + IN.floor + LF.OVER_M, abs_tol=1e-9)
    assert ph.path[-1][0] == ph.W and ph.path[0][0] == (1.0, 2.0, 1.1)          # only the working end goes lower
    assert math.isclose(ph.level_z, 0.9 + IN.floor + deep, abs_tol=1e-9)
    assert 0.001 <= ph.level_z - ph.W[2] <= 0.0065                              # the lab's own check of a draw (tools' WORK_TOL)
    assert "0.75 mL" in log[0]


def test_less_than_that_stays_refused_and_more_is_untouched(monkeypatch):
    tp, calls, _ = ask(monkeypatch, 0.5)                                        # 0.99 mm deep: no tip dips 1 mm there
    assert not tp.ok and calls == [0.5]
    tp, calls, log = ask(monkeypatch, 5.0)
    assert tp.ok and calls == [5.0] and not log
    tp, calls, _ = ask(monkeypatch, 0.7511, verb="scrape")
    assert calls == [0.7511]


def test_the_least_depth_leaves_the_labs_least_dip():
    assert LF.LEAST_M - LF.OVER_M >= 0.001 - 1e-12                              # else the plan would be made and the lab's check refuse the draw
    assert LF.LEAST_M < LF.PLAN_M


def test_the_shallowest_planned_draw_passes_the_labs_check(monkeypatch):
    ml = LF.LEAST_M * 1e3 * 0.506 + 1e-4
    tp, _, _ = ask(monkeypatch, ml)
    ph = tp.phases[0]
    assert tp.ok and ph.level_z - ph.W[2] >= 0.001 - 1e-9
