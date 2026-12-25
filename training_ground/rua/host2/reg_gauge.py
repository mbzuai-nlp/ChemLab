"""The two gauges of a gas cylinder's regulator, as a person reads them.  Setting HOST2_REG_GAUGE=1; default 0 = the lab as it was.

What was wrong: a person sets a regulator by turning the knob and READING the outlet gauge.  The valve head (the build's assets/gas_cylinder_valve_head.usda) carries its two
gauges as bare cylinders: no dial, no needle, nothing that shows a pressure.

The product is the asset's own (its contract and the text world name it): Linde REDLINE C 200/2, two-stage cylinder pressure regulator, Art. 4461 (chrome-plated brass).
  S1  Linde data sheet 0000444_JH_0921_V1, 8 p. (static.prd.echannel.linde.com/wcsstore/DK_REN_Industrial_Gas_Store/pdf/Linde%20REN%20data%20sheet%20REDLINE%20C%20200-2%20v1_tcm575-547262.pdf,
      read 2026-12-23): p.1 Art. 4461 outlet 1 - 10 bar; p.3 maximum primary pressure 230 bar, outlet gauge range -1 - 18 bar (the fourth row of both lists: paired by their
      order, our reading), "manufactured in accordance with ... ISO 2503, EN ISO 5171"; p.4 drawing ~178 x ~150 mm.
  S2  Linde instructions for use "REDLINE 2.0 C 200 cylinder regulator", 76 p. (static.prd.echannel.linde.com/wcsstore/SE_REN_Industrial_Gas_Store/pdf/, read 2026-12-23):
      4.3 "The inlet and outlet pressure are displayed on the inlet and outlet pressure gauge"; 6.5.1 "Adjust pressure with handwheel turning clockwise"; 6.5.2 "Turn handwheel
      of pressure regulator anti clockwise all the way to stop, pressure regulator is closed"; emptied: "inlet and outlet gauge have to show 0".
Linde prints neither the inlet gauge's range, nor the gauges' size, marks or class, nor how many turns the knob has.  No maker's sheet that was read prints a turn count
(Swagelok K series catalogue MS-02-230 rev Q defines "resolution" as that number and prints none; Tescom, Air Liquide HBS ("Handrad mit mehreren Umdrehungen"), Harris: none).
ESTIMATES, each named where it stands below:
  E1  knob: 5 turns from the stop to the top of the outlet range, linear: the asset contract's own assumption ("5 turns over its outlet range") and the joint's limit in the USD.
  E2  inlet gauge 0 - 315 bar: the usual range of a gauge on a 200 / 230 bar regulator built to EN ISO 5171; not from Linde.
  E3  dial 50 mm: the asset's size; 48 mm measured off the drawing of S1 p.4 against its 178 mm.
  E4  marks every 0.5 bar (outlet) and every 10 bar (inlet), numbers every 2 bar and every 50 bar: not readable from Linde's pictures.
  E5  needle sweep 270 deg from the scale's first to its last mark, clockwise.
  E6  class 2.5 (EN ISO 5171 gauges; WIKA 111.11 is listed so, its data sheet could not be fetched): only the judge PROPOSAL uses it, nothing here does.
Not modelled, said so: the free travel of a real knob before its spring bears; gas shut in behind a closed cylinder valve (a real gauge keeps its reading until the line is
emptied; here both gauges read 0 as soon as the cylinder valve stands on its seat, the project's order); droop under flow; the gauge's own error.

What is added (nothing collides, no body is simulated, the valve head's two joints are untouched):
  the dials   on the front of both gauge housings: a face, the marks, the numbers, "bar" (plain coloured shapes: the picture program exports them with the stage), 0.3 to 0.6 mm
              in front of the housing's own collision cylinder.
  the needles one each, a body of its own for the picture program only (a rigid-body prim that is switched off: PhysX never sees it), 1.2 mm in front of the housing.  Where it
              points is worked out from the valve head's two joints each time the pictures' poses are read (vision/poses.read), so a picture shows the reading of its moment.
  the line    fact_line(): what the two gauges read, to half a mark.  No hint, no verdict.

How: index() writes an override layer (the build's own USD as its sublayer + the parts above) and points the build's valve head at it, before a scene is planned."""
from __future__ import annotations

import hashlib
import math
import os

ENV = "HOST2_REG_GAUGE"
STATE: dict = {"usd": None, "source": None, "error": None, "placed": 0, "reads": 0, "key": None, "at": {}}

# ------------------------------------------------------------------------------------------------ the regulator and its gauges
OUT_MIN_BAR, OUT_MAX_BAR = 1.0, 10.0          # S1 p.1 / p.3: the outlet range of Art. 4461 (the text world's REG_MIN / REG_MAX_GAUGE_PA)
OUT_LO, OUT_HI = -1.0, 18.0                   # S1 p.3: the outlet gauge's range
PRIMARY_MAX_BAR = 230.0                       # S1 p.3
IN_LO, IN_HI = 0.0, 315.0                     # E2
OUT_MARK, IN_MARK = 0.5, 10.0                 # E4: one mark
OUT_NUMBER, IN_NUMBER = 2.0, 50.0             # E4: a number every so many bar
SWEEP_DEG = 270.0                             # E5
START_DEG = 225.0                             # E5: the first mark stands at half past seven; angles on the dial count counter-clockwise from "three o'clock", seen from the front
KNOB_FULL_DEG = 1800.0                        # E1 (the USD's regulator_knob_joint: 0 .. 1800 deg)
BAR_PER_DEG = OUT_MAX_BAR / KNOB_FULL_DEG     # E1: 2 bar a turn
SHUT_DEG = 5.0                                # the valve judge's own band (rua/skills/valve/judge.SHUT_RAD): a handwheel this close to its stop is shut
FILL_BAR = 200.0                              # the cylinder asset's service pressure (asset contract, documented): only when no text world says what the cylinder holds
DIAL_M = 0.050                                # E3
# where the gauges are in the valve head's own frame (the USD: regulator at (0, -0.095, 0.055), gauges at x -0.04 / +0.04, z +0.055, their fronts at y -0.015 of it)
REGULATOR = (0.0, -0.095, 0.055)                                      # the regulator's own frame in the valve head (the dials are its children)
FRONT_Y = REGULATOR[1] - 0.015
CENTRES = {"inlet": (-0.04, 0.110), "outlet": (0.04, 0.110)}          # (x, z); seen from the front the outlet gauge is the right one
FACE_M, MARKS_M, NEEDLE_M = 0.0003, 0.0006, 0.0012                    # how far in front of the housing each layer lies
GAUGES = {"outlet": (OUT_LO, OUT_HI, OUT_MARK, OUT_NUMBER), "inlet": (IN_LO, IN_HI, IN_MARK, IN_NUMBER)}
WHITE, BLACK = (0.94, 0.94, 0.91), (0.03, 0.03, 0.03)


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


# ------------------------------------------------------------------------------------------------ what the gauges show (no simulator)
def outlet_bar(knob_deg: float, valve_deg: float, cylinder_bar: float = FILL_BAR) -> float:
    """The outlet pressure (bar, gauge): the knob's own line (E1), never more than the cylinder holds; 0 with the cylinder valve on its seat."""
    if valve_deg <= SHUT_DEG:
        return 0.0
    return max(0.0, min(OUT_MAX_BAR, float(knob_deg) * BAR_PER_DEG, float(cylinder_bar)))


def inlet_bar(valve_deg: float, cylinder_bar: float = FILL_BAR) -> float:
    """What the inlet gauge stands under: the cylinder's pressure once its valve is off the seat."""
    return 0.0 if valve_deg <= SHUT_DEG else max(0.0, float(cylinder_bar))


def knob_deg_for(bar: float) -> float:
    """Where the knob stands for an outlet pressure (E1)."""
    return float(bar) / BAR_PER_DEG


def reads(bar: float, mark: float) -> float:
    """A reading as a person takes it: to half a mark."""
    half = 0.5 * mark
    return math.floor(float(bar) / half + 0.5) * half + 0.0


def dial_deg(bar: float, lo: float, hi: float) -> float:
    """Where a value stands on the dial (deg, counter-clockwise from three o'clock, seen from the front)."""
    return START_DEG - SWEEP_DEG * (float(bar) - lo) / (hi - lo)


def needle_deg(bar: float, lo: float, hi: float) -> float:
    """How far the needle has turned from the 0 mark, clockwise seen from the front; it stops at the scale's ends."""
    return SWEEP_DEG * min(max(float(bar), lo), hi) / (hi - lo)


def readings(knob_deg: float, valve_deg: float, cylinder_bar: float = FILL_BAR) -> dict:
    o, i = outlet_bar(knob_deg, valve_deg, cylinder_bar), min(inlet_bar(valve_deg, cylinder_bar), IN_HI)
    return {"knob_deg": round(float(knob_deg), 1), "valve_deg": round(float(valve_deg), 1), "cylinder_bar": round(float(cylinder_bar), 1),
            "outlet_bar": round(o, 3), "inlet_bar": round(i, 1), "outlet_reads": reads(o, OUT_MARK), "inlet_reads": reads(i, IN_MARK),
            "outlet_needle_deg": round(needle_deg(o, OUT_LO, OUT_HI), 2), "inlet_needle_deg": round(needle_deg(i, IN_LO, IN_HI), 2)}


def line(cid: str, st: dict) -> str:
    """The one line of fact: what a person standing in front of the regulator reads, and how exactly."""
    return (f"The regulator on {cid} has two round gauges above its knob, read to half a mark: the outlet gauge (the right one seen from the front, {OUT_LO:g} to {OUT_HI:g} bar, "
            f"a mark every {OUT_MARK:g} bar) reads {st['outlet_reads']:g} bar, the inlet gauge (the left one, {IN_LO:g} to {IN_HI:g} bar, a mark every {IN_MARK:g} bar) "
            f"reads {st['inlet_reads']:g} bar.")


# ------------------------------------------------------------------------------------------------ the judge PROPOSAL (installed nowhere: see a record of the project)
READ_TOL_BAR = OUT_MARK                       # one mark: half a mark of reading on either side of the gauge's own class (E6: 2.5 % of 19 bar = 0.475 bar)


def proposed_done(asked_bar: float, st: dict) -> dict:
    """Version (b) of the proposal.  A pressure: the outlet gauge READS it within one mark, which it can only with the cylinder valve off its seat (VALVE_SHUT: both gauges
    stand at 0 and nothing can be read).  0 bar: the knob is backed off to its stop (S2 6.5.2 "anti clockwise all the way to stop"), within the valve judge's own 5 deg band."""
    r, a = float(st["outlet_reads"]), float(asked_bar)
    if a <= 0.0:
        ok = float(st["knob_deg"]) <= SHUT_DEG
        return {"success": bool(ok), "code": "OK" if ok else "NOT_BACKED_OFF", "asked_bar": a, "reads_bar": r, "knob_deg": st["knob_deg"], "stop_band_deg": SHUT_DEG}
    if float(st["valve_deg"]) <= SHUT_DEG:
        return {"success": False, "code": "VALVE_SHUT", "asked_bar": a, "reads_bar": r, "tolerance_bar": READ_TOL_BAR}
    ok = abs(r - a) <= READ_TOL_BAR + 1e-9
    return {"success": bool(ok), "code": "OK" if ok else "READS_LOW" if r < a else "READS_HIGH", "asked_bar": a, "reads_bar": r, "tolerance_bar": READ_TOL_BAR}


NEEDLE_TOL_BAR = OUT_MARK / 2.0               # half a mark, on the needle itself


def proposed_done_needle(asked_bar: float, st: dict) -> dict:
    """Version (b) as an earlier check asks for it: the NEEDLE itself (not the reading, which is rounded to half a mark) stands within half a mark (0.25 bar) of the asked pressure.
    By E1: 10 bar = 1755 to 1800 deg, 2 bar = 315 to 405 deg, 1 bar = 135 to 225 deg.  With the reading and one mark, "1 bar" would be done from 67.5 deg on (the needle
    at 0.375 bar reads 0.5): less than today's 72 deg; this rule has no such corner.  0 bar and the shut valve: as proposed_done."""
    a = float(asked_bar)
    if a <= 0.0 or float(st["valve_deg"]) <= SHUT_DEG:
        r = proposed_done(a, st)
        return dict(r, tolerance_bar=NEEDLE_TOL_BAR) if "tolerance_bar" in r else r
    n = float(st["outlet_bar"])
    ok = abs(n - a) <= NEEDLE_TOL_BAR + 1e-9
    return {"success": bool(ok), "code": "OK" if ok else "READS_LOW" if n < a else "READS_HIGH", "asked_bar": a, "reads_bar": float(st["outlet_reads"]), "needle_bar": n,
            "tolerance_bar": NEEDLE_TOL_BAR}


# ------------------------------------------------------------------------------------------------ the shapes (flat, in the dial's own plane: x to the viewer's right, z up)
SEG = {"a": (0, 1, 1, 1), "b": (1, 1, 1, 0.5), "c": (1, 0.5, 1, 0), "d": (0, 0, 1, 0), "e": (0, 0.5, 0, 0), "f": (0, 1, 0, 0.5), "g": (0, 0.5, 1, 0.5)}
GLYPH = {"0": "abcdef", "1": "bc", "2": "abdeg", "3": "abcdg", "4": "bcfg", "5": "acdfg", "6": "acdefg", "7": "abc", "8": "abcdefg", "9": "abcdfg", "-": "g",
         "b": "cdefg", "a": "abcefg", "r": "eg"}
CHAR_W, CHAR_H, CHAR_GAP, STROKE = 0.0019, 0.0034, 0.0006, 0.00045
R_FACE, R_OUT, R_NUM = 0.0225, 0.0215, 0.0142
R_IN = {"minor": 0.0200, "mid": 0.0193, "major": 0.0185}
W_MARK = {"minor": 0.00025, "mid": 0.00035, "major": 0.0005}


def _quad(P, T, a, b, w):
    """a bar of width w from a to b"""
    dx, dz = b[0] - a[0], b[1] - a[1]
    n = math.hypot(dx, dz) or 1.0
    ox, oz = -dz / n * 0.5 * w, dx / n * 0.5 * w
    i = len(P)
    P += [(a[0] + ox, a[1] + oz), (a[0] - ox, a[1] - oz), (b[0] - ox, b[1] - oz), (b[0] + ox, b[1] + oz)]
    T += [(i, i + 1, i + 2), (i, i + 2, i + 3)]


def _text(P, T, s, cx, cz, w=CHAR_W, h=CHAR_H):
    """s in seven-bar characters, its middle at (cx, cz), upright"""
    x = cx - 0.5 * (len(s) * w + (len(s) - 1) * CHAR_GAP)
    for ch in s:
        for k in GLYPH[ch]:
            x0, z0, x1, z1 = SEG[k]
            _quad(P, T, (x + x0 * w, cz + (z0 - 0.5) * h), (x + x1 * w, cz + (z1 - 0.5) * h), STROKE)
        x += w + CHAR_GAP


def _kind(v, mark, number):
    if abs(v / number - round(v / number)) < 1e-6:
        return "major"
    return "mid" if abs(v / (0.5 * number) - round(v / (0.5 * number))) < 1e-6 else "minor"


def marks(name: str) -> list:
    """[(value, kind)] of a dial's marks: every mark from the first to the last value of its scale (the inlet scale ends between two marks: its end is marked too)."""
    lo, hi, mark, number = GAUGES[name]
    n = int(math.floor((hi - lo) / mark + 1e-6))
    vals = [lo + i * mark for i in range(n + 1)]
    if hi - vals[-1] > 1e-6:
        vals.append(hi)
    return [(round(v, 6), _kind(v, mark, number)) for v in vals]


def numbers(name: str) -> list:
    lo, hi, mark, number = GAUGES[name]
    return [round(k * number, 6) for k in range(0, int(hi / number + 1e-6) + 1)]


def dial_shapes(name: str) -> dict:
    """{'face': (points, triangles), 'marks': (points, triangles)} of one dial; points (x, z) from its middle, triangles counter-clockwise for who looks at it."""
    lo, hi, mark, number = GAUGES[name]
    n = 48
    F = [(0.0, 0.0)] + [(R_FACE * math.cos(2 * math.pi * i / n), R_FACE * math.sin(2 * math.pi * i / n)) for i in range(n)]
    FT = [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)]
    P, T = [], []
    for v, kind in marks(name):
        a = math.radians(dial_deg(v, lo, hi))
        _quad(P, T, (R_IN[kind] * math.cos(a), R_IN[kind] * math.sin(a)), (R_OUT * math.cos(a), R_OUT * math.sin(a)), W_MARK[kind])
    for v in numbers(name):
        a = math.radians(dial_deg(v, lo, hi))
        _text(P, T, f"{v:g}", R_NUM * math.cos(a), R_NUM * math.sin(a))
    _text(P, T, "bar", 0.0, -0.0105, 0.0016, 0.0028)
    return {"face": (F, FT), "marks": (P, T)}


def needle_shape(name: str) -> tuple:
    """(points, triangles) of a needle that points at its dial's 0 mark, about its own hub."""
    lo, hi, _m, _n = GAUGES[name]
    a = math.radians(dial_deg(0.0, lo, hi))
    c, s = math.cos(a), math.sin(a)
    P = [(-0.005 * c + 0.0007 * s, -0.005 * s - 0.0007 * c), (0.019 * c + 0.0002 * s, 0.019 * s - 0.0002 * c), (0.019 * c - 0.0002 * s, 0.019 * s + 0.0002 * c),
         (-0.005 * c - 0.0007 * s, -0.005 * s + 0.0007 * c)]
    T = [(0, 1, 2), (0, 2, 3)]
    k = len(P)
    P += [(0.0, 0.0)] + [(0.0022 * math.cos(2 * math.pi * i / 8), 0.0022 * math.sin(2 * math.pi * i / 8)) for i in range(8)]
    T += [(k, k + 1 + i, k + 1 + (i + 1) % 8) for i in range(8)]
    return P, T


# ------------------------------------------------------------------------------------------------ the override layer
def _mesh(name, pts, tris, colour, pad="        "):
    xs, ys, zs = [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]
    return (f'{pad}def Mesh "{name}"\n{pad}{{\n'
            f"{pad}    float3[] extent = [({min(xs):.6f}, {min(ys):.6f}, {min(zs):.6f}), ({max(xs):.6f}, {max(ys):.6f}, {max(zs):.6f})]\n"
            f"{pad}    int[] faceVertexCounts = [{', '.join('3' for _ in tris)}]\n"
            f"{pad}    int[] faceVertexIndices = [{', '.join(str(i) for t in tris for i in t)}]\n"
            f"{pad}    point3f[] points = [{', '.join('(%.6f, %.6f, %.6f)' % p for p in pts)}]\n"
            f"{pad}    color3f[] primvars:displayColor = [({colour[0]:g}, {colour[1]:g}, {colour[2]:g})]\n"
            f"{pad}    uniform bool doubleSided = 1\n"
            f'{pad}    uniform token subdivisionScheme = "none"\n{pad}}}\n')


def layer_text(source: str) -> str:
    """The override layer: the build's valve head as it is (sublayer) + dials on the root link + two needles that no physics sees."""
    dials, needles = "", ""
    for name, (cx, cz) in CENTRES.items():
        sh = dial_shapes(name)
        for part, off, colour in (("face", FACE_M, WHITE), ("marks", MARKS_M, BLACK)):
            pts, tris = sh[part]
            dials += _mesh(f"gauge_{name}_{part}", [(cx + x - REGULATOR[0], FRONT_Y - off - REGULATOR[1], cz + z - REGULATOR[2]) for x, z in pts], tris, colour, pad="            ")
        pts, tris = needle_shape(name)
        needles += (f'    def Xform "gauge_{name}_needle" (\n        prepend apiSchemas = ["PhysicsRigidBodyAPI"]\n    )\n    {{\n'
                    "        # for the picture program only: a body of its own that is switched off (PhysX never makes it); rua/host2/reg_gauge.py turns it about its y\n"
                    "        bool physics:rigidBodyEnabled = 0\n"
                    f"        double3 xformOp:translate = ({cx:.6f}, {FRONT_Y - NEEDLE_M:.6f}, {cz:.6f})\n"
                    '        uniform token[] xformOpOrder = ["xformOp:translate"]\n'
                    + _mesh("needle_visual", [(x, 0.0, z) for x, z in pts], tris, BLACK) + "    }\n")
    return ('#usda 1.0\n(\n    defaultPrim = "gas_cylinder_valve_head"\n    metersPerUnit = 1\n    upAxis = "Z"\n'
            f"    subLayers = [\n        @{source}@\n    ]\n"
            '    doc = """HOST2_REG_GAUGE (rua/host2/reg_gauge.py): the dials and needles of the regulator\'s two gauges over the build\'s own valve head.\n'
            "    Linde REDLINE C 200/2 Art. 4461: outlet gauge -1 .. 18 bar (data sheet p.3); inlet gauge 0 .. 315 bar, marks, numbers and the 270 deg sweep are ESTIMATES\n"
            '    (reg_gauge.py E2, E4, E5).  No collision, no simulated body, the joints untouched."""\n)\n\n'
            'over "gas_cylinder_valve_head"\n{\n    over "valve"\n    {\n        over "regulator"\n        {\n'
            + dials + "        }\n    }\n" + needles + "}\n")


def _dir() -> str:
    from rua import where as WH

    return os.environ.get("HOST2_REG_GAUGE_DIR") or str(WH.CACHE / "host2" / "reg_gauge")


def write_usd(source: str) -> str:
    """The layer as a file beside nothing of the build: RUA_CACHE/host2/reg_gauge/gas_cylinder_valve_head_gauges_<hash>.usda (the hash: the source's bytes and this layer's text)."""
    text = layer_text(source)
    h = hashlib.sha256(open(source, "rb").read() + text.encode()).hexdigest()[:16]
    d = _dir()
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"gas_cylinder_valve_head_gauges_{h}.usda")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    return path


def index() -> dict:
    """Before a scene is planned: the build's valve head is spawned from the override layer, in this process only; the pictures' poses carry the needles."""
    from matterix_tasks.chemlab_embodied import cyl_valve_head as CVH

    if STATE["usd"] and CVH.USD == STATE["usd"]:
        return {"usd": STATE["usd"], "again": True}
    src = CVH.USD
    if not os.path.exists(src):
        return {"skipped": f"no valve head asset at {src}"}
    STATE.update(source=src, usd=write_usd(src))
    CVH.USD = STATE["usd"]
    return {"usd": STATE["usd"], "over": src, "poses": wrap_poses()}


# ------------------------------------------------------------------------------------------------ in the simulator: what the joints say, where the needles point
def cylinder_bar(inner, cid) -> tuple:
    """(bar gauge, where from): what the text world's cylinder holds; the asset's service pressure when there is no text world to ask."""
    import sys

    w = getattr(inner, "world", None)
    w = w() if callable(w) else w
    net = getattr(w, "__dict__", {}).get("gas") if w is not None else None
    cy = (getattr(net, "cylinders", None) or {}).get(cid) if net is not None else None
    if cy is None:
        return FILL_BAR, "asset"
    atm = float(getattr(sys.modules.get(type(cy).__module__), "P_ATM", 101325.0))
    return max(0.0, (float(cy.p_pa(net)) - atm) / 1e5), "text world"


def state(inner, cid) -> dict | None:
    """What the two gauges of cid's regulator show now, from the valve head's own joints; None: no valve head there."""
    from matterix_tasks.chemlab_embodied import cyl_valve_head as CVH

    k, v = CVH.joint_value(inner, cid, "knob"), CVH.joint_value(inner, cid, "handwheel")
    if k is None or v is None:
        return None
    bar, src = cylinder_bar(inner, cid)
    return dict(readings(math.degrees(k), math.degrees(v), bar), cylinder_from=src)


def fact_line(inner, cid) -> str | None:
    st = state(inner, cid) if on() else None
    return None if st is None else line(cid, st)


def fact_lines(inner, cid) -> list:
    s = fact_line(inner, cid)
    return [s] if s else []


def after_words(inner, cid) -> str:
    """For the line that says what one call did to the knob: what the outlet gauge reads after it."""
    st = state(inner, cid) if on() else None
    return "" if st is None else f" (the outlet gauge reads {st['outlet_reads']:g} bar now)"


def turned(q, deg):
    """The pose's turn q (x y z w) turned on by deg about the body's own y: clockwise for who looks along it, from the front."""
    h = math.radians(float(deg)) / 2.0
    x, y, z, w = (float(c) for c in q)
    s, c = math.sin(h), math.cos(h)
    return (x * c - z * s, y * c + w * s, z * c + x * s, w * c - y * s)


def _qmul(a, b):
    x1, y1, z1, w1 = (float(c) for c in a)
    x2, y2, z2, w2 = (float(c) for c in b)
    return (w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2)


def _qrot(q, v):
    x, y, z, _ = _qmul(_qmul(q, (v[0], v[1], v[2], 0.0)), (-q[0], -q[1], -q[2], q[3]))
    return (x, y, z)


def rides(head0, needle0, head):
    """The needle's pose (x y z, qx qy qz qw) when the valve head stands at `head` instead of `head0`, where the stage had the needle at `needle0`: it keeps its place on the head."""
    inv = (-head0[3], -head0[4], -head0[5], head0[6])
    t = _qrot(inv, [float(needle0[k]) - float(head0[k]) for k in range(3)])
    q = _qmul(head[3:7], _qmul(inv, needle0[3:7]))
    return tuple(float(head[k]) + c for k, c in enumerate(_qrot(head[3:7], t))) + q


def _where(inner, bodies) -> dict:
    """{cid: {gauge: row, "valve": row of the head's own body or None}} of the needles among the picture program's bodies (looked up once per export)."""
    from matterix_tasks.chemlab_embodied import cyl_valve_head as CVH

    key = (id(inner), id(bodies), len(bodies))
    if STATE["key"] != key:
        at = {str(b): i for i, b in enumerate(bodies)}
        e, found = int(getattr(inner, "env_index", 0)), {}
        for cid in sorted(getattr(inner.scene, "cylinders", None) or {}):
            n = CVH.art_name(cid)
            if n not in inner.env.scene.keys():
                continue
            root = str(inner.env.scene[n].cfg.prim_path).replace("env_.*", f"env_{e}")
            rows = {g: at.get(f"{root}/gauge_{g}_needle") for g in GAUGES}
            if all(r is not None for r in rows.values()):
                found[cid] = dict(rows, valve=at.get(f"{root}/valve"))
        STATE.update(key=key, at=found)
    return STATE["at"]


def place(bodies, pose0, out) -> int:
    """The needles' rows of the pictures' poses: each turned from where the stage has it (its 0 mark) to what its gauge shows now."""
    from rua.host2 import scene as SC

    inner = SC.STATE.get("inner")
    if inner is None:
        return 0
    n = 0
    for cid, rows in _where(inner, bodies).items():
        st = state(inner, cid)
        if st is None:
            continue
        v = rows.get("valve")
        moved = v is not None and max(abs(float(out[v][k]) - float(pose0[v][k])) for k in range(7)) > 1e-5
        for g in GAUGES:
            i = rows[g]
            at = rides(pose0[v], pose0[i], out[v]) if moved else pose0[i]          # a head that stands elsewhere than at the export takes its needles along
            out[i, 0:3] = at[0:3]
            out[i, 3:7] = turned(at[3:7], st[f"{g}_needle_deg"])
            n += 1
    return n


def wrap_poses() -> bool:
    """vision/poses.read hands the needles' rows through place(); a fault here never stops a picture: it is counted and kept in STATE['error']."""
    from rua.host2.vision import poses as P

    if getattr(P.read, "_reg_gauge", False):
        return False
    orig = P.read

    def read(bodies, pose0):
        out, missing = orig(bodies, pose0)
        STATE["reads"] += 1
        try:
            n = place(bodies, pose0, out)
        except Exception as exc:  # noqa: BLE001
            STATE["error"], n = f"{type(exc).__name__}: {str(exc)[:240]}", 0
        STATE["placed"] = n
        return out, max(0, int(missing) - n)          # the needles are no bodies of PhysX on purpose: not "missing"

    read._reg_gauge = True
    P.read = read
    return True
