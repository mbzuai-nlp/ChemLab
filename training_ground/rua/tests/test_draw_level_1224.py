"""HOST2_DRAW_LEVEL: 0 = as before; 1: a draw takes what stands above the tip's end."""
import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from rua.isaac import tool_rua as TU
from rua.skills import _now as NW
from rua.skills.pipette import level as LV

NS = types.SimpleNamespace
ROOT = Path(__file__).resolve().parents[2]


class Bore:
    """tools.Interior's level() for a round bore (its own steps); a step in the radius at 30 mm."""
    floor, top, box, vtable = 0.002, 0.115, None, None

    def __init__(self, r=0.0075, low=None):
        self.r, self.low = r, low or r

    def r_in(self, z):
        return self.low if z < 0.03 else self.r

    def mouth_r(self):
        return self.r

    def level(self, v):
        z, s, dz = self.floor, 0.0, 0.0005
        if v <= 0:
            return self.floor
        while z < self.top:
            dv = math.pi * self.r_in(z + dz / 2) ** 2 * dz
            if s + dv >= v:
                return z + dz * (v - s) / dv
            s, z = s + dv, z + dz
        return self.top


class Tu:
    """The lab's own rule for a stroke (rua/isaac/tool_rua.py actuate, unbound) on a tool whose height we set."""
    actuate = TU.ToolUse.actuate
    phase = TU.ToolUse.phase

    def __init__(self, ml_, holds, inn, strokes=1, base=0.9):
        self.T, self.full, self.verb, self.name, self.tool = NS(interior=lambda t: inn), {"volume_m3": ml_ * 1e-6}, "pipette", "pip", NS()
        self.error, self.loaded, self.events, self.done_strokes, self.spilled, self.ever_held, self._in_act, self.strokes = None, False, [], 0, 0, True, False, strokes
        self.src, self.dst, self.base, self.inn, self.x = "tube", "cuv", base, inn, 0.0
        self.plans, v = [], ml_ / strokes
        for k in range(strokes):
            z = base + inn.level((holds - k * v) * 1e-6)
            self.plans.append(NS(phases=(NS(name="aspirate", holder=NS(cid="tube", type_id="t", base_w=(0.0, 0.0, base)), level_z=z, W=(0.0, 0.0, z - 0.003)),
                                         NS(name="dispense", holder=NS(cid="cuv", type_id="t", base_w=(0.3, 0.0, base)), level_z=None, W=(0.3, 0.0, base + 0.11)))))
        self.z = 1.2
        self.inner = NS(held=lambda n: True)
        self.inner._work_check = self._wc

    def _wc(self, name, tool, ph, full, verb):
        loc = [self.x - ph.holder.base_w[0], 0.0, self.z - self.base]
        c = {"work_local_mm": [round(1e3 * v, 1) for v in loc], "held": True, "tilt_deg": 0.0}
        if ph.name == "aspirate":
            d = ph.level_z - self.base - loc[2]
            c["immersion_mm"] = round(1e3 * d, 1)
            c["ok"] = 0.001 <= d <= 0.0065 and loc[2] >= self.inn.floor - 0.0005 and abs(loc[0]) < self.inn.r_in(loc[2])
        else:
            c["ok"] = abs(loc[0]) < self.inn.r and -0.002 <= self.inn.top - loc[2] <= 0.020
        return c

    def do(self, action, dip=None):
        if dip is not None:
            self.x, self.z = 0.0, self.phase(self.done_strokes, "draw").level_z - dip * 1e-3
        with LV.by_level(self):
            self.actuate("pip", action)
        return self.events[-1]["effect"]

    def over_target(self):
        self.x, self.z = 0.3, self.base + 0.110


@pytest.fixture
def one(monkeypatch):
    monkeypatch.setenv(LV.ENV, "1")


def test_off_it_is_as_before(monkeypatch):
    monkeypatch.delenv(LV.ENV, raising=False)
    t = Tu(3, 10, Bore())
    assert t.do("draw", 1.9) == "loaded" and t.loaded and LV.now(t) is None and LV.fact(t, t.phase(0, "draw")) == "" and LV.share(t) == 0.0


@pytest.mark.parametrize("inn", [Bore(), Bore(0.026), Bore(0.0075, 0.003)])
@pytest.mark.parametrize("v", [0.05, 0.5, 3.0, 9.9])
def test_the_volume_is_the_inverse_of_the_vessels_level(inn, v):
    assert LV.volume(inn, inn.level(v * 1e-6)) == pytest.approx(v * 1e-6, rel=1e-6)


def test_box_and_table():
    box = NS(floor=0.002, top=0.05, box=(0.005, 0.005), vtable=None)
    tab = NS(floor=0.0, top=0.05, box=None, vtable=[(0.0, 0.0), (0.01, 1e-6), (0.05, 9e-6)])
    assert LV.volume(box, 0.012) == pytest.approx(1e-6) and LV.volume(tab, 0.03) == pytest.approx(5e-6) and LV.volume(tab, 1.0) == pytest.approx(9e-6)


def test_a_part_is_a_part_and_the_rest_is_drawn_lower(one):
    t = Tu(3, 10, Bore())
    f = LV.falls_mm(t, t.phase(0, "draw"))
    assert f == pytest.approx(3e3 / (math.pi * 7.5 ** 2), abs=0.05)                 # 17.0 mm
    z0 = t.phase(0, "draw").level_z
    say = t.do("draw", 6.0)
    assert not t.loaded and say.startswith("a part of the load: 1.06 mL taken") and "1.06 of 3 mL are in the tip" in say
    assert t.phase(0, "draw").level_z == pytest.approx(z0 - 0.006) and 0.3 < LV.share(t) < 0.4
    assert t.do("draw").startswith("not at the source's work point")                  # the tip stands at the surface: nothing above it
    assert t.do("draw", 6.0).startswith("a part of the load") and t.do("draw", 5.2) == "loaded" and t.loaded and LV.part(t) is None
    t.over_target()
    assert t.do("release") == "delivered" and t.done_strokes == 1 and t.spilled == 0


def test_deep_enough_is_whole_at_once_and_nothing_is_said_of_a_wide_vessel(one):
    t = Tu(5, 200, Bore(0.04))
    assert LV.falls_mm(t, t.phase(0, "draw")) < 1.0 and LV.fact(t, t.phase(0, "draw")) == "" and LV.now(t) is None and t.do("draw", 1.0) == "loaded"
    t = Tu(9.9, 40, Bore(0.026))                                                       # falls 4.7 mm
    assert "by 4.7 mm" in LV.fact(t, t.phase(0, "draw")) and t.do("draw", 4.7) == "loaded"
    t = Tu(9.9, 40, Bore(0.026))
    assert t.do("draw", 4.0).startswith("a part of the load: 8.49 mL taken") and t.do("draw", 1.0) == "loaded"


def test_the_labs_limits_are_asked_of_every_draw(one):
    t = Tu(3, 10, Bore())
    assert t.do("draw", 7.0).startswith("not at the source") and t.do("draw", 0.5).startswith("not at the source") and LV.part(t) is None


def test_the_last_film_runs_to_a_tip_at_the_floor(one):
    t = Tu(0.45, 0.5, Bore(0.0095))                                                    # 1.8 mm stand in it
    t.x, t.z = 0.0, t.base + t.inn.floor + 0.0004
    assert t.do("draw") == "loaded"


def test_a_part_let_out(one):
    for over_target in (False, True):                      # into its own vessel too: a whole load let out there is lost as well
        t = Tu(3, 10, Bore())
        t.do("draw", 6.0)
        assert LV.part(t)
        if over_target:
            t.over_target()
        assert t.do("release").endswith("they are lost (spilled)") and t.spilled == 1 and not t.loaded and t.done_strokes == 0 and LV.part(t) is None


def test_nothing_is_done_that_was_not_done_before(monkeypatch):
    """The same hand movements and calls under the old rule and the new: what the new one counts as done the old one did too."""
    import random

    rnd, n = random.Random(11), {"both": 0, "old only": 0, "new only": 0}
    for _ in range(4000):
        strokes = rnd.choice((1, 1, 2))
        acts, got = [(rnd.choice(("draw", "draw", "release")), rnd.choice((0.0, 0.0, 0.0, 0.3)), rnd.uniform(0.0, 0.0065), rnd.random() < 0.8) for _ in range(rnd.randint(2, 9))], []
        for on in ("0", "1"):
            monkeypatch.setenv(LV.ENV, on)
            t = Tu(1.0 * strokes, 10, Bore(), strokes)
            zs = t.phase(0, "draw").level_z
            for act, x, step, follow in acts:              # the tip comes down by step from where it was in the liquid (follow), or begins again under the first surface; over the target at its rim
                if act == "release":
                    t.x, t.z = x, t.base + t.inn.top - 0.005
                else:
                    zs = zs - step if follow else t.phase(0, "draw").level_z * 0 + t.base + t.inn.level(10e-6) - step
                    t.x, t.z = x, zs
                with LV.by_level(t):
                    t.actuate("pip", act)
            got.append(t.done_strokes >= strokes and not t.spilled)
        n["both" if got[0] and got[1] else "old only" if got[0] else "new only"] += 1 if any(got) else 0
    assert n["new only"] == 0 and n["both"] > 20 and n["old only"] > 20, n


def test_a_closed_vessel_gives_no_part(one, monkeypatch):
    from rua.skills import _tool_words as TW
    monkeypatch.setenv("HOST2_TIP_CLOSED", "1")
    monkeypatch.setattr(TW, "shut", lambda tu, ph: "the cap of tube is on it")
    t = Tu(3, 10, Bore())
    t.x, t.z = 0.0, t.phase(0, "draw").level_z - 0.006
    with TW.only_open(t), LV.by_level(t):
        t.actuate("pip", "draw")
    assert LV.part(t) is None and not t.loaded and t.events[-1]["check"]["shut"]


def test_the_second_load_begins_whole(one):
    t = Tu(12, 60, Bore(0.026), strokes=2)
    t.do("draw", 1.0)
    t.do("draw", 2.0)
    t.over_target()
    assert t.do("release") == "delivered" and LV.part(t) is None and LV.share(t) == 0.0 and t.do("draw", 3.0) == "loaded"


def test_a_draw_with_a_full_tip_takes_nothing_more(one):
    t = Tu(5, 200, Bore(0.04))
    t.do("draw", 2.0)
    z = t.phase(0, "draw").level_z
    assert t.do("draw", 2.0) == "already loaded: nothing" and t.phase(0, "draw").level_z == z


def test_the_words(one):
    t = Tu(3, 10, Bore())
    f = LV.fact(t, t.phase(0, "draw"))
    assert f.startswith(" Taking 3 mL lowers the surface in tube by 17.0 mm. A draw takes what stands above the tip's end and no more;")
    assert LV.now(t) == {"ml": None, "of": "3", "left": "3", "falls": 17.0} and NW._part_words(LV.now(t)) == "empty" and NW._part_words(None) == "empty"
    t.do("draw", 6.0)
    assert NW._part_words(json.loads(json.dumps(LV.now(t)))) == "holding 1.06 of 3 mL of this load, 1.94 mL still to be drawn (that lowers the surface by 11.0 mm)"
    assert LV.fact(t, t.phase(0, "draw")).startswith(" Taking the other 1.94 mL lowers the surface in tube by 11.0 mm.")


def test_the_rule_is_said_only_with_the_switch():
    out = {}
    for v in ("0", "1"):
        code = "import json; from rua.host2 import manual as M; from rua.skills import pipette as R; print(json.dumps([M.success_short('pipette', 'unitree_g1d_dex3'), R.PACK.success]))"
        r = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, HOST2_DRAW_LEVEL=v, PYTHONPATH=str(ROOT)), cwd=ROOT, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        assert r.returncode == 0, r.stderr[-800:]
        out[v] = json.loads(r.stdout.strip().splitlines()[-1])
    assert all("A draw takes what stands above the tip's end" in x for x in out["1"]) and not any("A draw takes" in x for x in out["0"])


def test_a_tip_at_the_surface_is_not_said_with_a_minus():
    from rua.skills import _tool_words as TW
    why = TW.off({"immersion_mm": 0.0, "radial_mm": 1.0, "r_in_mm": 7.6, "tilt_deg": 0.0, "work_local_mm": [0.0, 0.0, 65.0]}, "draw", "tube", {}, (1.0, 6.5))["why"]
    assert "0.0 mm above the liquid's surface" in why
