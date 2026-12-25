"""system_true.py (after the cold reading of 21:13): HOST2_SYSTEM_TRUE=1 (default 0): four sentences of the system text that were not so.  Read by the simulator (manual.py serve()); the
driver takes the text from there.

1. "The palm is 73 mm from it on the other side (pinch, tip, nip 91)": 91 is the pinch's; by the hand's own model (closing.py) the tip's is 101, the nip's 92.
2. connect, disconnect, scrape: there the grip point of nip is where the closed tips meet (manual.points(), HOST2_RARE_FACTS and THIN), 5 mm further out; the open hand's numbers for nip were the others'.
3. "height changes at most 0.10 m/s": that is the column's own speed; the arm adds to it (the count: 64 of 775 first moves of run4 over more than 15 cm of height were faster, up to 0.23 m/s).
4. "Fingers down, about the vertical: 44 deg one way, 76 deg the other": which way: measured with the right hand (checks/primitives_check.py cap_turn: + = counter-clockwise from above 44, - 76); the left
   hand is its mirror image.
5. place: "in its rest orientation (within 15 deg ..)": on a balance's pan 5 deg, on the furnace's hearth 6 (true_seat.py, HOST2_TRUE_SEATS); the step's facts give those.
A sentence that is not found word for word stays as it is (another body, another setting)."""
from __future__ import annotations

import importlib
import os
import re


def on() -> bool:
    return os.environ.get("HOST2_SYSTEM_TRUE", "0") == "1"


def _swap(t: str, a: str, b: str) -> str:
    return t.replace(a, b, 1)


# HOST2_SPEED_WORDS=1 (default 0): what a contact reads by speed, and what a speed costs, as counted, no advice either way.  It was "The faster the harder: a hand coming
# down on a bench read 85 N at 0.40 m/s and 22 N at 0.05 m/s": a comparison with a speed that run4's model asked in 28 of its 14,411 moves; its own two, 0.15 (8,818) and 0.05 and less (3,508), were not told apart.
# Counted: 24,609 stops of an empty hand in run2, run3 and run4 (no push_n): middle 20.2 N (0.02 to 0.05 m/s, 8,034 stops), 22.6 (0.06 to 0.15, 15,123), 27.0 (above, 1,452).  Seconds: whole calls of 80 to 120 mm
# in run3 and run4, made straight to their end: 5.4 (167), 2.4 (530), 1.3 (1,173).  Not claimed: that slow is worse, or that the old sentence brought the slow moves on.
SPEED_WAS = re.compile(r"The faster the harder: (a hand coming down on a bench) read (\d+) N at (0\.40) m/s and \d+ N at 0\.05 m/s\.")
SPEED_NOW = (r"Where an empty hand met something, half of the stops read over 20 N at 0.05 m/s and slower, over 23 N at 0.06 to 0.15, over 27 N above that; \1 at \3 m/s read \2 N. "
             "A move of 100 mm takes 5.4 s at 0.02 m/s, 2.4 s at 0.05, 1.3 s at 0.15.")


def speed(t: str, body: str) -> str:
    return SPEED_WAS.sub(SPEED_NOW, t, count=1) if os.environ.get("HOST2_SPEED_WORDS", "0") == "1" and body == "unitree_g1d_dex3" else t


def robot(t: str, body: str, verb_class=None) -> str:
    """What the manual says of the hand."""
    t = speed(t, body)
    if not on():
        return t
    try:
        m, c = importlib.import_module(f"rua.bodies.{body}.manual"), importlib.import_module(f"rua.bodies.{body}.closing")
        o, p, face = m._open_hand(), m.points(verb_class), c.S.PALM_FACE_M
        tips, g = c._open_points("nip")
        palm = {k: 1e3 * (face - float(p[k][2])) for k in ("pinch", "tip", "nip")}
        ahead, past = 1e3 * float(tips["index"][0] - p["nip"][0]), -1e3 * float(tips["thumb"][2] - p["nip"][2])
        t = _swap(t, f"(pinch, tip, nip {o['palm_pinch_mm']:.0f})", "(pinch {pinch:.0f}, tip {tip:.0f}, nip {nip:.0f})".format(**palm))
        if abs(float(p["nip"][2]) - float(g[2])) > 1e-4:
            t = _swap(t, f"tip {o['tf_ahead']:.0f}, nip {o['nf_ahead']:.0f})", f"tip {o['tf_ahead']:.0f}, nip {ahead:.0f})")
            t = _swap(t, f"tip {o['tt_past']:.0f}, nip {o['nt_past']:.0f})", f"tip {o['tt_past']:.0f}; nip ends {-past:.0f} mm short of it)" if past < 0 else f"tip {o['tt_past']:.0f}, nip {past:.0f})")
    except Exception:  # noqa: BLE001 - another body's hand: its own words
        pass
    return t


def controls(d: dict, body: str) -> dict:
    """What the calls' meanings say of speed and of the wrist."""
    if not on() or not isinstance(d, dict):
        return d
    d = dict(d)
    if isinstance(d.get("move"), str):
        try:
            v = 2 * importlib.import_module(f"rua.bodies.{body}.spec").COLUMN_STAGE_SPEED_MS
            d["move"] = _swap(d["move"], f"height changes at most {v:.2f} m/s", f"up and down the column makes at most {v:.2f} m/s of it, the arm the rest")
        except Exception:  # noqa: BLE001 - a body without a column
            pass
    if isinstance(d.get("turn"), str) and body == "unitree_g1d_dex3":
        a, b = importlib.import_module(f"rua.bodies.{body}.spec").MEASURED["cap_turn_allowed_deg"]
        d["turn"] = _swap(d["turn"], f"Fingers down, about the vertical: {a:.0f} deg one way, {b:.0f} deg the other.",
                          f"Fingers down and palm back, about the vertical, seen from above (measured at one place): the right hand {a:.0f} deg counter-clockwise and {b:.0f} clockwise, the left hand {a:.0f} clockwise and {b:.0f} "
                          "counter-clockwise.")
    return d


def success(t: str, verb_class) -> str:
    return _swap(t, "(within 15 deg; upright if it stands)", "(within 15 deg, or within what the facts give for its place; upright if it stands)") if on() and verb_class == "place" else t
