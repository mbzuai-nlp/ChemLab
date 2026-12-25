"""A weighing funnel and a powder funnel as parts: how a person gets a powder into a narrow mouth.  Setting HOST2_POWDER_FUNNEL=1; default 0.

NOT FOR ANY VERSION.  New equipment: the project's yes decides.  Nothing here is in any room, any step list, any judge or any start script; no host reads this
file.  It is the parts (sizes, shell, mass, a body for a stage) and the pure numbers of the fit, so that a yes can be carried out at once.

Why: in the ten tasks 8 transfers of a powder go into a mouth under 30 mm: 10.2 mm (the sorption tube), 12.6 mm (the 20 mL
headspace vial), 25.4 mm (the pressure vessel).  Today a spatula's load is let go "within r of the axis".  A person weighs into a weighing funnel (a weighing boat with
a pouring neck: it lies on the balance on its flat side, then the neck goes into the mouth and it is stood up) or pours through a powder funnel set in the mouth.

Every number with its source: "published" (read on the page named) or "estimated" (ours, said why).  No catalogue read prints a wall, a neck length, a cone angle or
a mass for any of the three: those are estimated, and with them the shell's shape.
S1  TWD Scientific, Certificate of Conformity, part ASWF1S (lot 20240504A-12A): "LENGTH: 43.18mm  FUNNEL O.D.: 22.86mm  POURING NECK O.D.: 7.62mm  CAPACITY: 2mL
    SOLID/2mL LIQUID", polypropylene, "FITS INTO 5-50mL Volumetric Flasks", single use (digitalassets.avantorsciences.com; copy: a record of the project)
S2  the same for part ASWF2M (lot 20241005A-12A): "LENGTH: 62.5mm  FUNNEL O.D.: 35mm  POURING NECK O.D.: 10mm  CAPACITY: 10mL SOLID/7mL LIQUID", "FITS INTO 100-250mL
    Volumetric Flasks" (copy: .../twd_b.pdf)
S3  Chemglass, "Funnels, Powder, PTFE", CG-1764-01: "33mm Diameter, Stem 10mm, 50mm Height" (chemglass.com/funnels-powder-ptfe, read 12-23).  The page does not say
    whether "Stem 10mm" is the outside: taken as the outside here; if it is the bore the stem does not pass 12.6 mm, and the weighing funnel M does its work.
Not found with a printed stem under 12.6 mm: any ordinary powder funnel (the smallest read in sellers' listings: 15 mm at a 60 mm top)."""
from __future__ import annotations

import json
import math
import os

ENV = "HOST2_POWDER_FUNNEL"
NOT_FOR = "not for any version: new equipment"
MIN_PLAY_M = 0.0005           # ESTIMATED: a neck "passes" a mouth with at least this much room on each side (the lab's hand is not counted in)
LIFT_CLEAR_M = 0.005          # ESTIMATED: a funnel is lifted this much further than its neck is long inside before it is moved sideways
ALL = {
    "weighing_funnel_s": {
        "maker": "TWD Scientific", "article": "ASWF1S", "material": "polypropylene (anti-static)", "source": "S1",
        "published": {"length_m": 0.04318, "top_od_m": 0.02286, "neck_od_m": 0.00762, "solid_ml": 2.0, "liquid_ml": 2.0},
        "estimated": {"wall_m": 0.0008, "neck_length_m": 0.010, "cone_deg": 60.0, "density_kg_m3": 905.0},
    },
    "weighing_funnel_m": {
        "maker": "TWD Scientific", "article": "ASWF2M", "material": "polypropylene (anti-static)", "source": "S2",
        "published": {"length_m": 0.0625, "top_od_m": 0.035, "neck_od_m": 0.010, "solid_ml": 10.0, "liquid_ml": 7.0},
        "estimated": {"wall_m": 0.0008, "neck_length_m": 0.014, "cone_deg": 60.0, "density_kg_m3": 905.0},
    },
    "powder_funnel_33": {
        "maker": "Chemglass", "article": "CG-1764-01", "material": "PTFE", "source": "S3",
        "published": {"length_m": 0.050, "top_od_m": 0.033, "neck_od_m": 0.010},
        "estimated": {"wall_m": 0.0015, "rim_band_m": 0.0, "cone_deg": 60.0, "density_kg_m3": 2170.0},
    },
}
WHY_ESTIMATED = {
    "wall_m": "not printed.  A moulded single-use polypropylene piece: 0.8 mm; a turned PTFE funnel: 1.5 mm",
    "neck_length_m": "not printed.  The straight end of the weighing funnel: 10 mm (S), 14 mm (M); the rest of the printed length is cone and body",
    "rim_band_m": "not printed.  The powder funnel is taken as cone and stem only: the stem is the printed height less the cone",
    "cone_deg": "not printed.  60 deg between the walls, the angle of the laboratory funnels of ISO 4798",
    "density_kg_m3": "not printed.  Handbook densities of polypropylene (905) and PTFE (2170), not read from a page; the mass follows from them and the wall",
    "shape": "the weighing funnel's flat side (it lies on it on the balance) and its cut open end are not modelled: a round shell, open at the wide end",
}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def parts() -> dict:
    """The parts, or nothing while the setting is off."""
    return dict(ALL) if on() else {}


# ---------------------------------------------------------------------------------------------------------------- the shell (pure)
def shape(name) -> dict:
    """The shell along its axis, z from the neck's end to the wide open end: {"neck": (z0, z1), "cone": .., "body": .., length, top_od, neck_od, wall, half_deg}."""
    P, E = ALL[name]["published"], ALL[name]["estimated"]
    L, D, d, half = P["length_m"], P["top_od_m"], P["neck_od_m"], math.radians(E["cone_deg"] / 2.0)
    hc = (D - d) / 2.0 / math.tan(half)
    ln = E["neck_length_m"] if "neck_length_m" in E else L - hc - E["rim_band_m"]
    if ln <= 0.0 or ln + hc > L + 1e-12:
        raise ValueError(f"{name}: the printed length {L} does not hold a {E['cone_deg']} deg cone and a neck")
    return {"neck": (0.0, ln), "cone": (ln, ln + hc), "body": (ln + hc, L), "length": L, "top_od": D, "neck_od": d, "wall": E["wall_m"], "half_deg": E["cone_deg"] / 2.0}


def r_out(name, z) -> float:
    s = shape(name)
    (a, b), d, D = s["cone"], s["neck_od"], s["top_od"]
    return 0.5 * (d if z <= a else D if z >= b else d + (D - d) * (z - a) / (b - a))


def rings(name, step=0.003) -> list:
    """The shell as rings [(z0, z1, outer radius)]: neck, the cone in steps (each as wide as the cone at its lower end: never outside the true cone), body."""
    s, out = shape(name), []
    out.append((s["neck"][0], s["neck"][1], 0.5 * s["neck_od"]))
    a, b = s["cone"]
    k = max(1, math.ceil((b - a) / step - 1e-9))
    out += [(a + (b - a) * i / k, a + (b - a) * (i + 1) / k, r_out(name, a + (b - a) * i / k)) for i in range(k)]
    if s["body"][1] - s["body"][0] > 1e-9:
        out.append((s["body"][0], s["body"][1], 0.5 * s["top_od"]))
    return out


def boxes(name, n=12, step=0.003) -> list:
    """Collision boxes [(centre xyz, size xyz, yaw rad)]: every ring as n flat pieces whose outer corners lie ON the ring's outer radius (nothing sticks out of
    the printed diameters); the bore stays open."""
    t, out = shape(name)["wall"], []
    for z0, z1, r in rings(name, step):
        rc, w = r * math.cos(math.pi / n) - 0.5 * t, 2.0 * r * math.sin(math.pi / n)
        out += [((rc * math.cos(2 * math.pi * i / n), rc * math.sin(2 * math.pi * i / n), 0.5 * (z0 + z1)), (t, w, z1 - z0), 2 * math.pi * i / n) for i in range(n)]
    return out


def bore_m(name, n=12) -> float:
    """The free diameter through the neck between the collision pieces."""
    s = shape(name)
    return 2.0 * (0.5 * s["neck_od"] * math.cos(math.pi / n) - s["wall"])


def mass_props(name) -> dict:
    """Mass and centre of mass of the true shell (not of the boxes): {"mass_kg", "com_z_m"}; both follow from the estimated wall and density."""
    s, rho, t = shape(name), ALL[name]["estimated"]["density_kg_m3"], shape(name)["wall"]

    def tube(z0, z1, r):
        return math.pi * (r * r - (r - t) ** 2) * (z1 - z0), 0.5 * (z0 + z1)

    def frustum(z0, z1, r0, r1):
        vol = lambda a, b: math.pi * (z1 - z0) * (a * a + a * b + b * b) / 3.0                                     # noqa: E731
        cz = lambda a, b: z0 + (z1 - z0) * (a * a + 2 * a * b + 3 * b * b) / (4.0 * (a * a + a * b + b * b))         # noqa: E731
        vo, vi = vol(r0, r1), vol(r0 - t, r1 - t)
        return vo - vi, (vo * cz(r0, r1) - vi * cz(r0 - t, r1 - t)) / (vo - vi)

    rows = [tube(*s["neck"], 0.5 * s["neck_od"]), frustum(*s["cone"], 0.5 * s["neck_od"], 0.5 * s["top_od"])]
    if s["body"][1] - s["body"][0] > 1e-9:
        rows.append(tube(*s["body"], 0.5 * s["top_od"]))
    v = sum(a for a, _ in rows)
    return {"mass_kg": rho * v, "com_z_m": sum(a * z for a, z in rows) / v}


# ---------------------------------------------------------------------------------------------------------------- the fit in a mouth (pure)
def fit(name, mouth_m, min_play_m=MIN_PLAY_M) -> dict:
    """The neck in a round mouth of this free diameter: {"passes", "play_m" (each side), "seats" (the cone comes to rest on the rim; False: the whole piece is
    narrower than the mouth and must be held), "in_m" (how far the piece reaches below the rim), "top_above_rim_m", "lean_deg" (how far the seated piece can
    lean before its neck's end meets the wall), "lift_off_m"}."""
    s = shape(name)
    play = 0.5 * (float(mouth_m) - s["neck_od"])
    if play < min_play_m:
        return {"passes": False, "play_m": play, "seats": False, "in_m": 0.0, "top_above_rim_m": s["length"], "lean_deg": 0.0, "lift_off_m": 0.0}
    seats = float(mouth_m) < s["top_od"]
    into = s["neck"][1] + (play / math.tan(math.radians(s["half_deg"])) if seats else 0.0)
    return {"passes": True, "play_m": play, "seats": seats, "in_m": into, "top_above_rim_m": s["length"] - into,
            "lean_deg": math.degrees(math.atan2(2.0 * play, s["neck"][1])), "lift_off_m": into + LIFT_CLEAR_M}


def finger() -> dict:
    """The last link of the lab's fingers (rua/bodies/unitree_g1d_dex3/finger_ends.json: the colliders read from the simulator's stage): thick, wide, long, m."""
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bodies", "unitree_g1d_dex3", "finger_ends.json"), encoding="utf-8") as f:
        pts = json.load(f)["finger"]
    ext = sorted(max(p[i] for p in pts) - min(p[i] for p in pts) for i in range(3))
    return {"thick_m": ext[0] / 1e3, "wide_m": ext[1] / 1e3, "long_m": ext[2] / 1e3}


def holds(name, mouth_m=None) -> list:
    """Where a hand can take the piece: [{"where", "across_m" (between the two pads), "straight_m" (straight wall along the axis under a pad), "pad" (which way
    round a pad lies wholly on straight wall: "wide", "thick" or None), "free_when_seated"}].  Sizes only: no reach, no friction."""
    s, f = shape(name), finger()
    body, neck = s["body"][1] - s["body"][0], s["neck"][1]

    def pad(straight):
        return "wide" if straight >= f["wide_m"] else "thick" if straight >= f["thick_m"] else None

    out = [{"where": "body, from two sides", "across_m": s["top_od"], "straight_m": body, "pad": pad(body), "free_when_seated": True},
           {"where": "neck, from two sides", "across_m": s["neck_od"], "straight_m": neck, "pad": pad(neck), "free_when_seated": False}]
    inside = s["top_od"] - 2.0 * s["wall"]
    deep = body + max(0.0, (inside - f["thick_m"]) / 2.0 / math.tan(math.radians(s["half_deg"])))           # how deep a fingertip goes in at the wide end
    if inside >= f["thick_m"]:
        out.append({"where": "wall at the wide end, one finger inside", "across_m": s["wall"], "straight_m": min(deep, s["length"] - neck), "pad": pad(body),
                    "free_when_seated": True, "covers_opening": f["thick_m"] / inside})
    return out


def tip_force_n(vessel_kg, base_r_m, top_z_m, on_it_kg=0.0) -> float:
    """The sideways push at height top_z_m that tips a free-standing round vessel with the piece on it over its foot's edge (rigid, upright, no friction limit)."""
    return (float(vessel_kg) + float(on_it_kg)) * 9.81 * float(base_r_m) / float(top_z_m)


def table(mouths_m) -> dict:
    """{part: {mouth: fit}} for the mouths given ({name: free diameter in m})."""
    return {n: {k: fit(n, v) for k, v in mouths_m.items()} for n in ALL}


# ---------------------------------------------------------------------------------------------------------------- a body on a stage
def author(stage, path, name, n=12):
    """One rigid body at `path`: the shell as collision boxes, its mass and centre of mass, a drawn shell.  None while the setting is off (nothing calls this)."""
    if not on():
        return None
    from pxr import Gf, UsdGeom, UsdPhysics

    root = UsdGeom.Xform.Define(stage, path)
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    m = mass_props(name)
    api = UsdPhysics.MassAPI.Apply(root.GetPrim())
    api.CreateMassAttr().Set(float(m["mass_kg"]))
    api.CreateCenterOfMassAttr().Set(Gf.Vec3f(0.0, 0.0, float(m["com_z_m"])))
    root.GetPrim().CreateAttribute("host2:article", __import__("pxr").Sdf.ValueTypeNames.String).Set(f"{ALL[name]['maker']} {ALL[name]['article']} ({NOT_FOR})")
    bx = boxes(name, n)
    for i, (c, z, yaw) in enumerate(bx):
        b = UsdGeom.Cube.Define(stage, f"{path}/c_{i:03d}")
        b.CreateSizeAttr(1.0)
        b.AddTranslateOp().Set(Gf.Vec3d(*c))
        b.AddRotateZOp().Set(float(math.degrees(yaw)))
        b.AddScaleOp().Set(Gf.Vec3f(*z))
        b.CreatePurposeAttr(UsdGeom.Tokens.guide)                      # the collision pieces are not drawn
        UsdPhysics.CollisionAPI.Apply(b.GetPrim())
    k, pts, cnt, idx = 24, [], [], []
    prof = [(z, r_out(name, z)) for z in sorted({v for key in ("neck", "cone", "body") for v in shape(name)[key]})]
    for z, r in prof:
        pts += [Gf.Vec3f(r * math.cos(2 * math.pi * i / k), r * math.sin(2 * math.pi * i / k), z) for i in range(k)]
    for j in range(len(prof) - 1):
        for i in range(k):
            cnt.append(4)
            idx += [j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i]
    mesh = UsdGeom.Mesh.Define(stage, f"{path}/shell")
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(cnt)
    mesh.CreateFaceVertexIndicesAttr(idx)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateDisplayColorAttr([Gf.Vec3f(0.93, 0.93, 0.90)])
    return {"boxes": len(bx), "mass_kg": m["mass_kg"], "com_z_m": m["com_z_m"], "bore_m": bore_m(name, n)}
