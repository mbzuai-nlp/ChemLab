"""Biotage Selekt (automated flash chromatography, one UV bed, two column channels) in the material world.

What moves the matter and what the runtime does
------------------------------------------------
The runtime (``scripts/asset_runtime/biotage_selekt.py``, BiotageSelektRuntime 1.2.1) models the machine: two sequential column
channels sharing one pump, mixer, UV flow cell and collector; each column is 12 well-mixed cells with the linear retention
``k = k0 * exp(-S * phi)`` (phi = strong-solvent volume fraction of the cell), four solvent inlets, a 144-vessel bed (racks A, B,
C of 48 tubes 13 x 100 mm, 9 mL), threshold / collect-all fractionation, the touch-screen software and the panel.  It takes its
sample once per channel from the trusted host (evaluator ``sample.configure``: at most 8 species, each one of its 60 UV
reference spectra - PhotochemCAD dyes and a few aromatics -, each at most 1 mmol) and its column once (``column.configure``).
This bridge couples it to the ledger without changing it:

* **Cartridge** - a Biotage Sfär Silica D Duo 60 um column (``SFAR``) is a world container of its labware catalog type
  (``labware.biotage_fsrd_0445_00xx``, scripts/labware/flash_ware.py: packed silica, bed, column volume, pressure rating, Duo
  top, masses - every value cited there); it holds its silica, the sample put on it and, during a run, the eluent and what is
  still on the column.  Mounted in the column holder of channel 1 or 2
  (slots ``column_1`` / ``column_2``, the C1 / C2 tubing) it is registered with the runtime as that channel's column
  (``column.configure``: void volume = the catalog's column volume CV, flow resistance from the catalog's bed by
  Kozeny-Carman, the catalog's 17 bar rating).  The Duo top unscrews (the container's cap): the sample is loaded *internally*, as Biotage describes
  for Duo columns (PPS497 p.5): a solution pipetted or poured onto the top of the bed ("internal liquid loading") or a
  dry powder - the crude adsorbed on silica - scraped into the top cavity ("internal dry loading").  The top goes back on
  before the run (a run with the top off is a safety event: solvent under pressure leaves the open column).
* **One-shot load** - the runtime takes the cartridge's contents when solvent first flows through the column: at
  ``method.configure`` (class verb ``method``; the runtime wants the sample before the method), ``run.begin`` (the Sample
  Load dialog's start), a panel gesture while the Sample Load dialog is open, ``run.prepare`` with equilibration or a flush
  through the channel (a sample put on before the equilibration is washed by it, as on the real system).  Nothing else of
  the cartridge reaches the runtime later; more sample is refused once it has its load.
* **Retention** - each loaded species gets the runtime's own retention model with k0 and S fitted to measured TLC Rf values
  on silica in the solvent pair the column runs (``rf_points``): k = 1/Rf - 1, because a compound elutes isocratically after
  1/Rf column volumes of the TLC solvent (Biotage, "Why is TLC Rf important for flash column chromatography optimization?",
  https://www.biotage.com/blog/why-is-tlc-rf-important-for-flash-column-chromatography-optimization); ln k is interpolated
  linearly between the measured solvent ratios and the exponential is least-squares fitted over the strong-solvent range of
  the run's own program (the runtime's model is one exponential; the data are curved over 0-100 %, so the fit is local to
  the gradient actually run - the residual is in the notes).  Rf values: Xu H. et al., Chem 8 (2022) 3202-3214, TLC data set
  (github.com/woshixuhao/Discovery_of_column_chromatography, Apache-2.0), as the shared CAMAG TLC library keeps them
  (assets/reactions/camag_tlcscanner_tlc_library, record and tlc_id per point).  Rf below 0.01 or above 0.99 is clipped to
  that range (the plate cannot measure beyond it).  Assumptions, stated: the solvents of the eluent-strength table
  (``SOLVENT_FRONT``: what a sample is dissolved in) move with the solvent front (k = 0); water, silica and every inorganic
  species stay on the silica; an organic species without Rf data stays on the column (recorded as ``no_retention_data``).
* **UV** - what the detector shows follows the ledger: at the run's two wavelengths the absorbance is sum(eps_s(lambda) c_s)
  over the real species.  The runtime only knows its 60 reference spectra, so each group of species with the same retention
  is represented by one or two of them (``_proxies``): their amounts are solved so that the group's absorbance at both
  wavelengths equals the real one (two equations, non-negative amounts; a species that is itself in the runtime library is
  represented by its own spectrum, exact at every wavelength).  The runtime amounts are internal units (divided by the
  plant's ``uv_response_scale``); the bridge maps every runtime amount back as a share of the group's registered amount, so
  the ledger gets the real masses.  eps_s(lambda): the runtime's own library for its species, else the shared NIST UV
  spectra (assets/reactions/spectral_library/uv_vis.json), else the CAMAG TLC library's (NIST / HSDB); zero outside the
  measured range and for species without UV data (assumption, recorded).  The solvents' own absorbance is not modelled
  (the runtime has none).
* **Fractions** - the rack positions A1 ... C48 are slots holding Chromatography Direct TT-B-13100 tubes (10 mL, 13 x 100 mm,
  borosilicate; catalog type ``TUBE_TYPE``) in Biotage Selekt 13 x 100 mm racks (416301SP, ``RACK_TYPE``): position n of
  rack A, B or C is slot A<n> / B<n> / C<n>, numbered as the catalog rack (front row first, left to right, 8 per row; Selekt
  manual p.12).  The bed starts with clean tubes in every position (the racks are filled from the lab's TT-B-13100 pack, an
  inventory record for this instrument); a tube becomes a ledger container (``frac_A5`` ..., ``world.new_container`` of the
  catalog type) when the runtime first delivers into it.  Every clock step the bridge
  books what the runtime moved: eluent from the plant's inlet bottles (``INLETS``: the lab's plumbing, a world-spec option)
  and the species, into the tubes; what stays on the column into the cartridge; what went to the waste bottle or sits in
  the detector into the evaluator record.  A delivery into a position without a tube spills onto the bed (event).  Tubes
  come out and go back only while no run is going (or it is paused), as the manual says for racks (p.15).
* **Robot access to a tube** - the catalog rack records what the Franka hand needs (``robot_access``, measured on the
  franka_description finger meshes with the rack's 18 mm pitch): its fingers close front-to-back and fit around a tube only
  when the positions one and two rows in front of it and behind it (same rack column) are empty (a full rack leaves -6.5 mm,
  rows 1/3/5 only -5.2 mm, rows 1/4 only +4.8 mm; side and diagonal neighbours +1.0 mm).  Not enforced by default: the
  Selekt fills its racks in consecutive positions (manual p.12) and a rack's rows and columns cannot be changed (only the
  vessel volume, p.26), so a rack the Franka could serve cannot collect, the rack itself (148 x 108 mm) is not graspable,
  and the 18 mm pitch is an assumption (Biotage publishes no drawing) - enforcing it would remove every robot path to a
  fraction.  Each tube pick or place that breaks the rule is recorded (``truth()['finger_rule']``); the world-spec option
  ``{"biotage_selekt": {"rack_finger_rule": true}}`` enforces it (refusal NO_FINGER_ROOM; pooling fractions with the pipette
  from the rack stays possible).
* Mass: per registered species, tubes + cartridge + detector/mixer holdup + waste + spilled = what was loaded (``truth()``).

The inlet bottles and the waste bottle are the lab's plumbed plant (the runtime's finite reservoirs), not ledger containers.
Limits: the runtime's 12 cells are about 12 theoretical plates (real flash columns have more), its load is linear (no
overload, no injection-solvent band broadening), and a channel takes one column and one load per runtime life: a second
cartridge on a channel that already ran is refused (use the other channel).
"""
import math
from functools import lru_cache

import numpy as np

from . import substances as S
from .bridges import BRIDGES, Bridge
from .ledger import is_organic
from .world import WorldError

IID = 'biotage_selekt'
ML = 1e-6
RACK_SIZE, N_TUBES = 48, 144

# ================================================================ cartridges: Biotage Sfär Silica D Duo 60 um (labware catalog)
# Each part is a labware catalog type, 'labware.biotage_' + part (scripts/labware/flash_ware.py; sources there: Biotage Sfär
# brochure PPS497.V.2 p.16-17 - part, silica mass, CV, 17 bar -, PPS385.V.10 p.5 bed inner diameter x length and p.7 CV,
# UI391 p.5 Duo top cavity, body / cap masses).  The bridge reads from the type: packed_silica_kg, bed (inner diameter,
# length), column_volume_m3 (CV), max_pressure_pa, stationary_phase particle size, outer.diameter_m, nominal capacity
# (silica + CV + the Duo top's usable cavity: what a dry column takes up before a load overflows).  Pressure: 17 bar as
# PPS497 p.17 lists for the Silica D columns and the p.8 column label shows; this bridge used the product page's
# "0-300 psi (20 bar)" before 2026-10-26.
# runtime_type: the column type of the Selekt software (runtime COLUMN_TYPES) that the QR code of this part reports (the catalog's
# selekt_column_type).  The 100 g column (CV 150 mL) is not offered: the runtime's column void volume is limited to 100 mL.
SFAR = {
    'FSRD-0445-0005': {'runtime_type': 'Sfar Silica D 5g'},
    'FSRD-0445-0010': {'runtime_type': 'Sfar Silica D 10g'},
    'FSRD-0445-0025': {'runtime_type': 'Sfar Silica D 25g'},
    'FSRD-0445-0050': {'runtime_type': 'Sfar Silica D 50g'},
}
SFAR_PARTICLE_M = 60e-6                # PPS497 p.17: 60 um spherical silica (used when the type does not give stationary_phase)
BED_POROSITY = 0.40                    # interparticle porosity of a packed bed of spheres (assumption: random close packing ~0.36-0.40)
KOZENY_CARMAN = 180.0                  # Carman (1937) constant: dP/L = 180 mu u (1-e)^2 / (e^3 dp^2)
# Not modelled: the band broadening of a large or strong-solvent liquid load (the runtime loads instantly into cell 1).
# solvent viscosities at 20-25 degC (Biotage PPS385 p.11 "Selected viscosity values for common backpressure analysis", cP)
VISCOSITY_PA_S = {'hexane': 0.30e-3, 'ethyl_acetate': 0.43e-3, 'methanol': 0.59e-3, 'acetone': 0.32e-3, 'toluene': 0.59e-3,
                  'acetonitrile': 0.37e-3, 'ethanol': 1.07e-3}
CARTRIDGE_FAMILY = 'flash_cartridge'


def cartridge_type(part):
    """The labware catalog type of a Sfär part number (FSRD-0445-0010 -> labware.biotage_fsrd_0445_0010)."""
    return 'labware.biotage_' + part.lower().replace('-', '_')


def cartridge_spec(world, part):
    """What the bridge uses of a Sfär part, from its catalog type (module comment above)."""
    tid = cartridge_type(part)
    t = world.type_info(tid)
    bed = t.get('bed') or {}
    return {'part': part, 'type_id': tid, 'name': t.get('name_en') or tid, 'runtime_type': SFAR[part]['runtime_type'],
            'silica_kg': float(t['packed_silica_kg']), 'cv_m3': float(t['column_volume_m3']),
            'id_m': float(bed['inner_diameter_m']), 'l_m': float(bed['length_m']), 'max_pressure_pa': float(t['max_pressure_pa']),
            'particle_m': float((t.get('stationary_phase') or {}).get('particle_size_m') or SFAR_PARTICLE_M),
            'od_m': (t.get('outer') or {}).get('diameter_m')}


def part_of(world, c):
    """The Sfär part number of container c (its record, else its catalog type's catalogue number); None for anything else."""
    if c.family != CARTRIDGE_FAMILY:
        return None
    part = c.info.get('part') or (world.catalog().get(c.type_id) or {}).get('catalogue_no')
    return part if part in SFAR else None


def adopt_cartridge(world, c):
    """Fill what the bridge keeps on a Sfär column (part, body diameter, the packed silica as the stationary phase) from its
    catalog type - for a column made by make_cartridge and for one from the lab's inventory alike.  Returns its spec or None."""
    part = part_of(world, c)
    if part is None:
        return None
    s = cartridge_spec(world, part)
    c.info['part'] = part
    if s['od_m']:
        c.info['od_m'] = float(s['od_m'])        # the body (world.new_container puts the widest part there: the Duo top)
    c.info.setdefault('stationary_kg', {'silica': s['silica_kg']})
    return s


def bed_resistance(spec, mu_pa_s):
    """Kozeny-Carman flow resistance of the packed bed (Pa s / m^3): dP = R Q with R = 180 mu L (1-e)^2 / (e^3 dp^2 A)."""
    e, dp = BED_POROSITY, spec.get('particle_m') or SFAR_PARTICLE_M
    L, A = spec['l_m'], math.pi * (spec['id_m'] / 2.0) ** 2
    return KOZENY_CARMAN * mu_pa_s * L * (1 - e) ** 2 / (e ** 3 * dp ** 2 * A)


def make_cartridge(world, cid, part, location, label=None):
    """A new, dry Sfär Silica D Duo column: world.new_container of its catalog type with its packed silica (Duo top on)."""
    s = cartridge_spec(world, part)
    c = world.new_container(cid, s['type_id'], location, masses={'silica': s['silica_kg']},
                            label=label or ('new %s, column volume %g mL, dry; QR id %s' % (s['name'], round(s['cv_m3'] * 1e6, 3), cid.upper())))
    adopt_cartridge(world, c)
    return c


# ================================================================ fraction tubes and racks
# Chromatography Direct TT-B-13100 "Test tube 10ml, 13mm x 100mm, Borosilicate Glass 5.1", pack of 1000: the catalog type
# TUBE_TYPE (scripts/labware/flash_ware.py: 10 mL, brim 10.84 mL, 5.0 g, round bottom; sources there).  The racks: Biotage
# 13 x 100 mm RFID rack 416301SP (48 positions, vessel volume 9 mL), catalog type RACK_TYPE - the runtime's "48x13x100 mm (9 mL)"
# rack; position n of rack A is slot A<n>, the catalog's numbering (front row first, left to right; Selekt manual p.12).
TUBE_TYPE = 'labware.chromatographydirect_tt_b_13100'
TUBE_FIT = 'tube_13x100mm'
TUBE_FAMILY = 'test_tube'
RACK_TYPE = 'labware.biotage_selekt_rack_416301sp'


def _rack_grid():
    """(positions per row, rows) of the 416301SP rack from the labware catalog (8 x 6, its grid); the same without a catalog."""
    try:
        from .. import inventory as INV
        g = ((INV._catalog().get('types') or {}).get(RACK_TYPE) or {}).get('grid') or {}
        return int(g.get('columns') or 8), int(g.get('rows') or 6)
    except Exception:                                                       # noqa: BLE001 - no catalog: the runtime's rows of 8
        return 8, 6


RACK_COLUMNS, RACK_ROWS = _rack_grid()
FINGER_ROWS = 2              # catalog rack robot_access: the Franka fingers need 2 empty rows in front of and behind a tube


def tube_name(j):
    return '%s%d' % ('ABC'[j // RACK_SIZE], j % RACK_SIZE + 1)


def tube_about(j):
    p = j % RACK_SIZE
    return ('rack %s (Biotage 416301SP) position %d (row %d from the front, column %d) on the collection bed: a clean 13 x 100 mm tube '
            'from the start of the day until the collector fills it (then frac_%s)' % ('ABC'[j // RACK_SIZE], p + 1, p // RACK_COLUMNS + 1,
                                                                                    p % RACK_COLUMNS + 1, tube_name(j)))


def tube_index(name):
    try:
        return 'ABC'.index(name[0]) * RACK_SIZE + int(name[1:]) - 1
    except (ValueError, IndexError):
        return None


# ================================================================ plumbing: what is in the plant's inlet bottles S1-S4
# a world-spec option ``{"biotage_selekt": {"inlets": [...]}}``; default: hexane / ethyl acetate on S1 / S2 (the normal-phase
# pair of both channels), methanol and water on S3 / S4 (assumption: a usual teaching-lab plumbing)
INLETS = ['hexane', 'ethyl_acetate', 'methanol', 'water']
SOFTWARE_NAMES = {'hexane': 'Hexane', 'ethyl_acetate': 'Ethyl acetate', 'methanol': 'Methanol', 'water': 'Water', 'acetone': 'Acetone',
                  'cyclohexane': 'Cyclohexane', 'toluene': 'Toluene', 'acetonitrile': 'Acetonitrile', 'ethanol': 'Ethanol',
                  'propan_2_ol': 'Isopropanol'}
FAMILIES = {('hexane', 'ethyl_acetate'): 'hexane/ethyl_acetate'}     # TLC data families (Xu data set) by the column's solvent pair

# ================================================================ retention data
# solvents that move with the solvent front (k = 0): the organic solvents of the Selekt's eluent-strength table (runtime SOLVENTS,
# eps0 after Lange's Handbook) that the shared substance table has.  Assumption: a sample solvent travels with the front.
SOLVENT_FRONT = ('hexane', 'cyclohexane', 'toluene', 'ethyl_acetate', 'acetone', 'acetonitrile', 'propan_2_ol', 'ethanol', 'methanol')
RF_CLIP = (0.01, 0.99)
# Rf data for species the Xu set lacks: {sid: {family: [(phi, rf, 'source, locator'), ...]}} - none yet (requested from the
# lead with citations as they are found)
RF_LITERATURE = {}
TLC_LIBRARY = S.REACTIONS_DIR / 'camag_tlcscanner_tlc_library' / 'templates.json'


@lru_cache(maxsize=1)
def _tlc_by_cas():
    import json
    out = {}
    for r in json.loads(TLC_LIBRARY.read_text(encoding='utf-8'))['templates']:
        for cas in [r.get('cas')] + list(r.get('other_cas') or []):
            if cas:
                out.setdefault(cas, r)
    return out


def tlc_record(sid):
    cas = (S.table().get(sid) or {}).get('cas')
    return _tlc_by_cas().get(cas) if cas else None


def rf_points(sid, family):
    """[(phi, rf, locator)] measured on silica TLC in ``family`` (strong-solvent volume fraction phi), averaged per ratio."""
    lit = (RF_LITERATURE.get(sid) or {}).get(family)
    if lit:
        return [tuple(p) for p in lit]
    r = tlc_record(sid)
    if r is None:
        return []
    by = {}
    for p in r['values']['rf_points']:
        if p.get('family') != family or p.get('conflict') or p.get('rf') is None:
            continue
        by.setdefault(round(float(p['polar_fraction']), 6), []).append((float(p['rf']), p.get('tlc_id')))
    return [(phi, sum(x for x, _ in v) / len(v), 'Xu 2022 TLC set via %s, tlc_id %s' % (r['substance_id'], ','.join(str(t) for _, t in v)))
            for phi, v in sorted(by.items())]


def ln_k_curve(points):
    """(phi array, ln k array) from Rf points: k = 1/Rf - 1 (Rf clipped to RF_CLIP)."""
    ph = np.array([p[0] for p in points], dtype=float)
    rf = np.clip(np.array([p[1] for p in points], dtype=float), *RF_CLIP)
    return ph, np.log(1.0 / rf - 1.0)


def fit_lss(points, lo, hi):
    """(k0, S, rms of ln k) of k = k0 exp(-S phi) fitted to the interpolated ln k over [lo, hi] (module doc)."""
    ph, lk = ln_k_curve(points)
    if hi - lo < 0.02:
        mid = 0.5 * (lo + hi)
        lo, hi = max(0.0, mid - 0.01), min(1.0, mid + 0.01)
    x = np.linspace(lo, hi, 41)
    y = np.interp(x, ph, lk)
    A = np.vstack([np.ones_like(x), -x]).T
    (a, s), *_ = np.linalg.lstsq(A, y, rcond=None)
    s = float(min(30.0, max(0.0, s)))                    # runtime range of solvent_strength_slope
    a = float(np.mean(y + s * x)) if s in (0.0, 30.0) else float(a)
    k0 = float(min(1e4, math.exp(a)))
    rms = float(np.sqrt(np.mean((y - (math.log(k0) - s * x)) ** 2)))
    return k0, s, rms


# ================================================================ UV absorptivities (m^2/mol, decadic)
SELEKT_LIBRARY = S.REACTIONS_DIR / 'biotage_selekt_uv_library' / 'templates.json'
UV_VIS = S.REACTIONS_DIR / 'spectral_library' / 'uv_vis.json'
# world substance -> the runtime's own reference (PhotochemCAD record of the same compound, by name)
RUNTIME_IDS = {'biphenyl': 'pcad_043', 'benzene': 'pcad_042', 'ferrocene': 'pcad_062', 'trans_azobenzene': 'pcad_117',
               'crystal_violet': 'pcad_048'}


@lru_cache(maxsize=1)
def runtime_library():
    import json
    out = {}
    for r in json.loads(SELEKT_LIBRARY.read_text(encoding='utf-8'))['templates']:
        v = r['values']
        out[r['substance_id']] = (np.array(v['wavelength_m'], dtype=float), np.array(v['molar_decadic_absorptivity_m2_mol'], dtype=float))
    return out


@lru_cache(maxsize=None)
def uv_source(sid):
    """(wavelength_m array, epsilon m^2/mol array, source text) or None."""
    import json
    rid = RUNTIME_IDS.get(sid)
    if rid:
        wl, e = runtime_library()[rid]
        return wl, e, 'runtime library %s (PhotochemCAD)' % rid
    try:
        rec = (json.loads(UV_VIS.read_text(encoding='utf-8'))['compounds'].get(sid) or {})
    except (OSError, ValueError):
        rec = {}
    for sp in rec.get('spectra') or []:
        if sp.get('wavelength_nm') and sp.get('y') and 'log' in str(sp.get('y_units', '')).lower():
            wl = np.array(sp['wavelength_nm'], dtype=float) * 1e-9
            e = 0.1 * np.power(10.0, np.array(sp['y'], dtype=float))      # log10 eps [L mol-1 cm-1] -> m^2/mol
            o = np.argsort(wl)
            return wl[o], e[o], 'spectral_library/uv_vis.json (%s, NIST WebBook)' % sp.get('title')
    r = tlc_record(sid)
    u = (r or {}).get('uv_absorption') or {}
    if u.get('wavelength_m') and u.get('epsilon_m2_mol'):
        wl, e = np.array(u['wavelength_m'], dtype=float), np.array(u['epsilon_m2_mol'], dtype=float)
        o = np.argsort(wl)
        return wl[o], e[o], 'camag_tlcscanner_tlc_library %s uv_absorption (%s)' % (r['substance_id'], u.get('basis'))
    return None


def epsilon(sid, wl_m):
    src = uv_source(sid)
    if src is None:
        return 0.0
    wl, e, _ = src
    if wl_m < wl[0] - 1e-12 or wl_m > wl[-1] + 1e-12:
        return 0.0                                  # outside the measured range: assumption, zero
    return float(max(0.0, np.interp(wl_m, wl, e)))


def _lib_eps(rid, wl_m):
    wl, e = runtime_library()[rid]
    if wl_m < wl[0] - 1e-15 or wl_m > wl[-1] + 1e-15:
        return None
    return float(np.interp(wl_m, wl, e))


SILENT_MOL = 1e-12          # a group the detector does not see: the runtime's smallest amount (its absorbance is ~1e-9 AU)
RT_MAX_SPECIES_MOL = 1e-3   # runtime sample.configure: at most 1 mmol per species
RT_MAX_TOTAL_MOL = 0.01     # what the bridge registers as the column's linear-load bound (runtime maximum)
RT_MAX_SPECIES = 8


def plan_proxies(target, wl, avoid, own=None):
    """Runtime species (id -> amount in absorbance units, before the plant scale) whose absorbance at the two wavelengths
    equals ``target`` [A1, A2] (m^2 x mol / mol, i.e. sum eps n).  ``own`` = the group's own runtime id (single species in
    the library).  Returns ({id: amount}, relative error)."""
    lib = runtime_library()
    cand = []
    for rid in sorted(lib):
        if rid in avoid:
            continue
        e = [_lib_eps(rid, w) for w in wl]
        if any(x is None for x in e):
            continue
        cand.append((rid, e))
    if not cand:
        return None, 1.0
    t1, t2 = float(target[0]), float(target[1])
    if t1 <= 0 and t2 <= 0:
        rid = min(cand, key=lambda c: c[1][0] + c[1][1])[0]
        return {rid: 0.0}, 0.0
    if own and own not in avoid:
        e = [_lib_eps(own, w) for w in wl]
        if all(x is not None and x > 0 for x in e):
            a = t1 / e[0] if e[0] > 0 else t2 / e[1]
            err = abs(a * e[1] - t2) / max(t2, 1e-30) if t2 > 0 else 0.0
            if err < 1e-6:
                return {own: a}, 0.0
    # one reference spectrum whose two absorptivities are proportional to the target
    best = None
    for rid, e in cand:
        if e[0] <= 0 and e[1] <= 0:
            continue
        a = (t1 * e[0] + t2 * e[1]) / (e[0] ** 2 + e[1] ** 2)
        err = max(abs(a * e[0] - t1) / max(t1, 1e-30) if t1 > 0 else abs(a * e[0]) / max(t2, 1e-30),
                  abs(a * e[1] - t2) / max(t2, 1e-30) if t2 > 0 else abs(a * e[1]) / max(t1, 1e-30))
        if best is None or err < best[2] - 1e-12 or (abs(err - best[2]) < 1e-12 and a < best[1]):
            best = (rid, a, err)
    if best is not None and best[2] < 1e-3:
        return {best[0]: best[1]}, best[2]
    # two reference spectra: solve [e_p e_q] a = t with a >= 0, the smallest total amount among well-conditioned pairs
    pair = None
    for i in range(len(cand)):
        p, ep = cand[i]
        for j in range(i + 1, len(cand)):
            q, eq = cand[j]
            det = ep[0] * eq[1] - eq[0] * ep[1]
            norm = math.hypot(*ep) * math.hypot(*eq)
            if norm <= 0 or abs(det) < 0.05 * norm:
                continue
            ap = (t1 * eq[1] - eq[0] * t2) / det
            aq = (ep[0] * t2 - t1 * ep[1]) / det
            if ap < -1e-12 or aq < -1e-12:
                continue
            tot = max(ap, 0.0) + max(aq, 0.0)
            if pair is None or tot < pair[0]:
                pair = (tot, {p: max(ap, 0.0), q: max(aq, 0.0)})
    if pair is not None:
        return {k: v for k, v in pair[1].items() if v > 0} or {next(iter(pair[1])): 0.0}, 0.0
    return ({best[0]: best[1]}, best[2]) if best is not None else (None, 1.0)


# ================================================================ the bridge
CHANNEL_FLOW_CAPS = {'method.configure', 'run.begin', 'run.prepare', 'flush.start', 'flush.air', 'acquisition.start',
                     'pressure.release', 'purge.start', 'run.resume', 'run.extend', 'run.end', 'solvents.prime'}


class SelektBridge(Bridge):
    RBF_SLOTS = ()
    COLUMN_SLOTS = ('column_1', 'column_2')
    slots = dict({'column_%d' % (i + 1): {'fits': (CARTRIDGE_FAMILY,),
                                          'about': 'column holder of channel %d (C%d tubing): a Biotage Sfär Duo column' % (i + 1, i + 1)}
                  for i in range(2)},
                 **{tube_name(j): {'fits': (TUBE_FIT,), 'about': tube_about(j)} for j in range(N_TUBES)})

    def __init__(self, world, iid):
        super().__init__(world, iid)
        opts = (world.spec.get(IID) or {}) if isinstance(world.spec, dict) else {}
        self.inlets = list(opts.get('inlets') or INLETS)
        self.clean = set(range(N_TUBES)) if opts.get('clean_tubes', True) else set()
        self.finger_rule = bool(opts.get('rack_finger_rule', False))       # module doc: robot access to a tube
        self.finger_breaks = []               # tube picks / places the Franka hand could not do (rule not enforced)
        rt = self._rt()
        self.demo = [rt.columns[ch] is not None for ch in range(2)]     # set up by the lab before the world (no cartridge)
        self.mounted = [None, None]           # part number registered with the runtime column of each channel (by this bridge)
        self.mount_used = [False, False]
        self.reg = [None, None]               # the load of each channel (dict) once registered
        self.loads = []                       # every registration, in order (evaluator record)
        self.seen_ff = np.array(rt.fractionfluid, dtype=float).copy()
        self.seen_fm = np.array(rt.fractionmol, dtype=float).copy()
        self.tubes = {}                       # container id -> tube index (materialized fraction tubes)
        self.spilled = []
        self.flowing = False
        self._seq = 0
        self._stationary_ids = set()

    # ---------------------------------------------------------------- runtime access (trusted host side; reads only)
    def _rt(self):
        return self.host

    def _call(self, principal, cap, args):
        from ..labbackend import EVALUATOR, OPERATOR
        self._seq += 1
        p = EVALUATOR if principal == 'evaluator' else OPERATOR
        return self.world.backend._invoke_raw(self.inst, p, cap, args, 'world-selekt-%s-%d' % (cap, self._seq))

    @staticmethod
    def _channel_of(slot):
        return int(slot[-1]) - 1 if slot in SelektBridge.COLUMN_SLOTS else None

    def cartridge(self, ch):
        cs = self.holding('column_%d' % (ch + 1))
        return cs[0] if cs else None

    def _running_on(self, ch=None):
        rt = self._rt()
        return rt.phase == 'running' and (ch is None or rt.selected == ch)

    def _paused(self):
        return bool(self._rt().term.get('paused'))

    def _pair(self, ch):
        rt = self._rt()
        c = rt.columns[ch]
        return list(c['solvent_pair']) if c else [0, 1]

    # ---------------------------------------------------------------- the Franka hand at the racks (module doc)
    def finger_blockers(self, j):
        """Rack positions one and two rows in front of and behind position j (same rack, same column) that hold a tube."""
        r, p = divmod(j, RACK_SIZE)
        out = []
        for d in range(-FINGER_ROWS, FINGER_ROWS + 1):
            q = p + d * RACK_COLUMNS
            if d == 0 or not 0 <= q < RACK_SIZE:
                continue
            k = r * RACK_SIZE + q
            if k in self.clean or self.holding(tube_name(k)):
                out.append(tube_name(k))
        return out

    def _finger_check(self, c, slot, verb):
        j = tube_index(slot)
        bl = self.finger_blockers(j) if j is not None else []
        if bl and self.finger_rule:
            raise WorldError('NO_FINGER_ROOM', 'the gripper fingers do not fit between %s:%s and the tubes in front of and behind it (%s): '
                             'they need the positions one and two rows away empty (rack 416301SP, 18 mm pitch).' % (self.iid, slot, ', '.join(bl)),
                             'take the liquid out with the pipette where the tube stands (`chemlab robot pipette --from %s --to ...`).' % c.id)
        return bl

    def _finger_note(self, c, slot, verb, bl):
        if bl:
            self.finger_breaks.append({'t': self.world.backend.now(), 'verb': verb, 'container': c.id, 'position': slot, 'blocked_by': bl})

    # ---------------------------------------------------------------- the questions
    def check_place(self, c, slot):
        ch = self._channel_of(slot)
        if ch is not None:
            if c.family != CARTRIDGE_FAMILY or part_of(self.world, c) is None:
                raise WorldError('DOES_NOT_FIT', '%s:%s holds a Biotage Sfär column, not %s.' % (self.iid, slot, c.info.get('name')))
            adopt_cartridge(self.world, c)
            if self.demo[ch]:
                raise WorldError('CHANNEL_TAKEN', 'channel %d of %s carries the lab\'s demonstration column.' % (ch + 1, self.iid),
                                 'mount the column on the other channel (%s:column_%d).' % (self.iid, 2 - ch))
            if self._running_on(ch):
                raise WorldError('RUNNING', 'channel %d of %s is running.' % (ch + 1, self.iid), 'wait for the end of the run.')
            if self.mounted[ch] is not None and (self.mount_used[ch] or self.mounted[ch] != c.info['part']):
                raise WorldError('CHANNEL_USED', 'channel %d of %s has had its column for this session (the runtime takes one column '
                                 'per channel).' % (ch + 1, self.iid), 'mount it on the other channel if that one is free.')
            return
        j = tube_index(slot)
        if c.type_id != TUBE_TYPE and TUBE_FIT not in (c.fits or ()):
            raise WorldError('DOES_NOT_FIT', 'the rack positions take 13 x 100 mm tubes, not %s.' % c.info.get('name'))
        if j in self.clean:
            raise WorldError('OCCUPIED', '%s:%s holds a clean tube.' % (self.iid, slot), 'choose a free rack position.')
        if self._running_on() and not self._paused():
            raise WorldError('RUNNING', '%s is collecting: keep away from the racks until the run ends or is paused (manual p.15).'
                             % self.iid, 'pause the run (`chemlab call %s run.pause`) or wait.' % self.iid)
        self._finger_check(c, slot, 'place')

    def check_remove(self, c, slot):
        ch = self._channel_of(slot)
        rt = self._rt()
        if ch is not None:
            if self._running_on(ch):
                raise WorldError('RUNNING', 'channel %d of %s is running; its column cannot be taken off.' % (ch + 1, self.iid),
                                 'wait for the end of the run.')
            if float(rt.pressure[ch]) > 0.5e5:
                raise WorldError('PRESSURIZED', 'the column on channel %d is still under %.1f bar.' % (ch + 1, rt.pressure[ch] / 1e5),
                                 'release it first: `chemlab call %s purge.start --channel %d` (Purge).' % (self.iid, ch))
            return
        if self._running_on() and not self._paused():
            raise WorldError('RUNNING', '%s is collecting: keep away from the racks until the run ends or is paused (manual p.15).'
                             % self.iid, 'pause the run (`chemlab call %s run.pause`) or wait.' % self.iid)
        self._finger_check(c, slot, 'pick')

    def check_fill(self, c, slot):
        ch = self._channel_of(slot)
        if ch is None:
            raise WorldError('NOT_HERE', 'fractions are collected by %s; fill a tube elsewhere.' % self.iid)
        if self.reg[ch] is not None:
            raise WorldError('ALREADY_LOADED', 'the column on channel %d already has its load in the run (%s).' % (ch + 1, self.reg[ch]['why']),
                             'one sample per column: load everything before the run starts.')
        if self._running_on(ch):
            raise WorldError('RUNNING', 'channel %d of %s is running.' % (ch + 1, self.iid))

    def on_place(self, c, slot):
        ch = self._channel_of(slot)
        if ch is None:
            self._finger_note(c, slot, 'place', self.finger_blockers(tube_index(slot)))
            return 'tube %s is in rack %s' % (c.id, slot)
        spec = adopt_cartridge(self.world, c)
        part = spec['part']
        rt = self._rt()
        if rt.columns[ch] is None:
            A, B = self.inlets[0], self.inlets[1]
            muA, muB = VISCOSITY_PA_S.get(A, 0.3e-3), VISCOSITY_PA_S.get(B, 0.43e-3)
            args = {'channel': ch, 'void_volume_m3': spec['cv_m3'], 'resistance_pa_s_m3': max(1e8, bed_resistance(spec, muA)),
                    'strong_solvent_resistance_factor': min(10.0, max(0.1, muB / muA)), 'pressure_limit_pa': spec['max_pressure_pa'],
                    'max_sample_amount_mol': RT_MAX_TOTAL_MOL, 'conditioned_strong_fraction': 0.0, 'solvent_pair': [0, 1],
                    'column_compatibility_confirmed': True, 'coefficient_evidence': 'Sfar Silica D Duo %s (catalog %s): CV Biotage PPS385 '
                    'p.7, 17 bar PPS497 p.17; Kozeny-Carman bed resistance (PPS385 p.5 bed, 60 um, porosity 0.4 assumed, PPS385 p.11 '
                    'viscosity)' % (part, spec['type_id']),
                    'part_number': part}             # biotage_selekt 1.2.2 : the plate count of this cartridge
            r = self._call('evaluator', 'column.configure', args)
            if r.get('status') != 'succeeded' and (r.get('error') or {}).get('code') == 'INVALID_ARGUMENT':
                args.pop('part_number')                   # a part the runtime's table does not list: its default cell count
                r = self._call('evaluator', 'column.configure', args)
            self.note(container=c.id, column_configure=args, status=r.get('status'), error=(r.get('error') or {}).get('code'))
            if r.get('status') != 'succeeded':
                return 'mounted, but the instrument did not take the column (%s)' % ((r.get('error') or {}).get('code'))
            self.mounted[ch] = part
        c.agent_log.append('mounted on channel %d of %s' % (ch + 1, self.iid))
        return ('mounted on channel %d (C%d tubing); scan its QR code (`chemlab call %s column.scan --channel %d --column_type '
                '"%s" --column_id %s`) or pick the column type in the run setup' % (ch + 1, ch + 1, self.iid, ch,
                                                                                    SFAR[part]['runtime_type'], c.id.upper()))

    def on_remove(self, c, slot):
        self.sync()
        ch = self._channel_of(slot)
        if ch is None and tube_index(slot) is not None:
            self._finger_note(c, slot, 'pick', self.finger_blockers(tube_index(slot)))
        if ch is not None and (self.reg[ch] is not None or self._rt().gradient_s[ch] > 0):
            self.mount_used[ch] = True
        c.location = {}

    def environment(self, c, slot):
        ch = self._channel_of(slot)
        if ch is not None and self.reg[ch] is not None and self.reg[ch].get('cartridge') == c.id:
            return {'target_K': self.world.ambient_K, 'evaporation': 'bridge'}     # the runtime's column holds its liquid
        return {'target_K': self.world.ambient_K}

    def active(self):
        return self.flowing

    # ---------------------------------------------------------------- the one-shot load
    def _setup(self, ch):
        s = self.ev('run.setups').get('run.setups') or []
        return s[ch] if ch < len(s) else {}

    def _program_from_setup(self, ch):
        st = self._setup(ch)
        wl = [float(st.get('uv1_nm') or 254.0) * 1e-9, float(st.get('uv2_nm') or 280.0) * 1e-9]
        phis = []
        for g in st.get('segments') or []:
            phis += [float(g['start_pct']) / 100.0, float(g['end_pct']) / 100.0]
        return wl, phis or [0.0, 0.5]

    def before_invoke(self, cap, args):
        try:
            self._before(cap, args or {})
        except Exception as exc:                                            # noqa: BLE001 - never break the agent's call
            self.note(error='before_invoke %s: %s: %s' % (cap, type(exc).__name__, exc))

    def _before(self, cap, args):
        rt = self._rt()
        if cap == 'method.configure':
            ch = int(args.get('channel', rt.selected))
            wl = [float(x) for x in (args.get('wavelengths_m') or [254e-9, 280e-9])]
            phis = [float(n.get('strong_fraction', 0.0)) for n in (args.get('gradient') or [])] or [0.0]
            self._register(ch, wl, phis, 'method.configure', blank_ok=True)
        elif cap == 'run.begin':
            ch = rt.term.get('pending')
            if ch is not None:
                wl, phis = self._program_from_setup(ch)
                self._register(ch, wl, phis, 'run.begin (Sample Load)', blank_ok=True)
        elif cap == 'run.prepare':
            ch = int(args.get('channel', rt.selected))
            if self._setup(ch).get('equilibration', True):
                wl, phis = self._program_from_setup(ch)
                self._register(ch, wl, phis, 'run.prepare (equilibration through the column)', blank_ok=False)
        elif cap in ('flush.start', 'flush.air'):
            ch = (int(args['path'][-1]) - 1 if str(args.get('path', '')).startswith('channel_') else None) if cap == 'flush.start' \
                else int(args.get('channel', 0))
            if ch is not None:
                wl, phis = self._program_from_setup(ch)
                self._register(ch, wl, phis + [p / 100.0 for p in (args.get('percents') or [])[1:2]], cap, blank_ok=False)
        elif cap.startswith('panel.') and rt.term.get('pending') is not None:
            ch = rt.term['pending']
            wl, phis = self._program_from_setup(ch)
            self._register(ch, wl, phis, 'panel gesture in the Sample Load dialog', blank_ok=True)

    def after_invoke(self, cap, args, response):
        if response.get('status') in ('succeeded', 'accepted') and (cap in CHANNEL_FLOW_CAPS or cap.startswith('panel.')):
            self.flowing = True
        if cap == 'acquisition.start' or cap == 'run.begin':
            rec = self.reg[self._rt().selected]
            if rec is not None and response.get('status') in ('succeeded', 'accepted'):
                cart = self.world.containers.get(rec['cartridge'])
                if cart is not None and cart.closure and cart.cap == 'off':
                    self.world.event('safety', rule='open_column_under_flow', container=cart.id, instrument=self.iid,
                                     detail='the Duo top of the column is off while the pump runs: solvent leaves the open column')

    def _classify(self, sid, family):
        if sid in (self._stationary_ids or ()):
            return 'stationary', None
        if sid == 'water' or not is_organic(sid):
            return 'stays', None
        if sid in SOLVENT_FRONT:
            return 'front', None
        pts = rf_points(sid, family) if family else []
        if len(pts) >= 2:
            return 'rf', pts
        return 'no_data', None

    def _register(self, ch, wl, phis, why, blank_ok):
        rt = self._rt()
        if self.demo[ch] or self.reg[ch] is not None or rt.samples[ch] is not None or rt.columns[ch] is None:
            return
        cart = self.cartridge(ch)
        if cart is None:
            return
        self._stationary_ids = set((cart.info.get('stationary_kg') or {}))
        pair = self._pair(ch)
        sol = (self.inlets[pair[0]], self.inlets[pair[1]])
        family = FAMILIES.get(sol)
        lo, hi = min(phis), max(phis)
        loaded, fixed, stays, no_data, fits = {}, {}, {}, [], {}
        for sid, kg in cart.masses.items():
            if kg <= 0:
                continue
            kind, pts = self._classify(sid, family)
            if kind == 'stationary':
                fixed[sid] = kg
            elif kind in ('stays', 'no_data'):
                fixed[sid] = kg
                stays[sid] = kg
                if kind == 'no_data':
                    no_data.append(sid)
            else:
                loaded[sid] = kg
                if kind == 'front':
                    fits[sid] = {'k0': 0.0, 'S': 0.0, 'rms_ln_k': None, 'basis': 'solvent front (assumption)'}
                else:
                    k0, s, rms = fit_lss(pts, lo, hi)
                    fits[sid] = {'k0': k0, 'S': s, 'rms_ln_k': rms, 'phi_range': [lo, hi], 'basis': 'Rf fit', 'points': pts}
        if not loaded and not blank_ok:
            return
        # transport groups (same k0, S) and their runtime species
        groups = {}
        for sid, kg in loaded.items():
            f = fits[sid]
            key = (round(f['k0'], 9), round(f['S'], 9))
            groups.setdefault(key, {}).__setitem__(sid, kg / S.molar_mass(sid))
        scale = float((rt.plant or {}).get('uv_response_scale') or 1.0)
        avoid = {rt.ids[j] for j in range(rt.ns) if rt.initialmol[j] > 0}
        species, glist, uv_err = [], [], {}
        for (k0, s), members in sorted(groups.items(), key=lambda kv: -sum(kv[1].values())):
            target = [sum(n * epsilon(sid, w) for sid, n in members.items()) for w in wl]
            if len(species) + len(members) <= RT_MAX_SPECIES and all(self._own_reference(sid) for sid in members):
                # biotage_selekt 1.2.2 : every member is itself in the runtime (its own UV spectrum, registered
                # with the trusted host's register_reference when the built-in library lacks it) - no proxy spectra
                for sid, n in members.items():
                    rid = self._own_reference(sid)
                    prox = {rid: n}
                    amounts = {rid: max(SILENT_MOL, n / scale)}
                    avoid.add(rid)
                    tgt = [n * epsilon(sid, w) for w in wl]
                    glist.append({'members': {sid: n}, 'proxies': amounts, 'k0': k0, 'S': s, 'uv_target': tgt, 'uv_rel_error': 0.0,
                                  'own_reference': rid})
                    uv_err[sid] = 0.0
                    species.append({'substance_id': rid, 'amount_mol': amounts[rid], 'k0': k0, 'solvent_strength_slope': s})
                continue
            own = RUNTIME_IDS.get(next(iter(members))) if len(members) == 1 else None
            prox, err = plan_proxies(target, wl, avoid, own=own)
            if prox is None:
                for sid in members:
                    stays[sid] = loaded.pop(sid)
                    fixed[sid] = stays[sid]
                    no_data.append(sid)
                continue
            if len(species) + len(prox) > RT_MAX_SPECIES:              # the runtime takes 8 species: the smallest stay on the column
                for sid in members:
                    stays[sid] = loaded.pop(sid)
                    fixed[sid] = stays[sid]
                    no_data.append(sid)
                continue
            amounts = {rid: max(SILENT_MOL, a / scale) for rid, a in prox.items()}
            for rid in prox:
                avoid.add(rid)
            glist.append({'members': dict(members), 'proxies': amounts, 'k0': k0, 'S': s, 'uv_target': target, 'uv_rel_error': err})
            for sid in members:
                uv_err[sid] = err
            species += [{'substance_id': rid, 'amount_mol': a, 'k0': k0, 'solvent_strength_slope': s} for rid, a in amounts.items()]
        if not species:
            if not blank_ok:
                return
            rid = plan_proxies([0.0, 0.0], wl, avoid)[0]
            rid = next(iter(rid)) if rid else rt.ids[0]
            species = [{'substance_id': rid, 'amount_mol': SILENT_MOL, 'k0': 0.0, 'solvent_strength_slope': 0.0}]
            glist.append({'members': {}, 'proxies': {rid: SILENT_MOL}, 'k0': 0.0, 'S': 0.0, 'uv_target': [0.0, 0.0], 'uv_rel_error': 0.0})
        # the runtime's bounds (1 mmol per species, the column's linear-load bound): a common factor keeps every share exact
        tot = sum(x['amount_mol'] for x in species)
        big = max(x['amount_mol'] for x in species)
        f = min(1.0, RT_MAX_SPECIES_MOL / big if big > 0 else 1.0, 0.999 * RT_MAX_TOTAL_MOL / tot if tot > 0 else 1.0)
        if f < 1.0:
            for x in species:
                x['amount_mol'] = max(SILENT_MOL, x['amount_mol'] * f)
            for g in glist:
                g['proxies'] = {rid: max(SILENT_MOL, a * f) for rid, a in g['proxies'].items()}
        args = {'channel': ch, 'sample_id': 'world-%s-%d' % (cart.id, len(self.loads) + 1), 'species': species,
                'dilute_linear_load_confirmed': True}
        r = self._call('evaluator', 'sample.configure', args)
        rec = {'n': len(self.loads) + 1, 'channel': ch, 'cartridge': cart.id, 'why': why, 't': self.world.backend.now(), 'status': r.get('status'),
               'error': (r.get('error') or {}).get('code'), 'loaded_kg': dict(loaded), 'fixed_kg': fixed, 'stays_kg': dict(stays),
               'no_retention_data': sorted(set(no_data)), 'fits': fits, 'groups': glist, 'family': family, 'solvents': list(sol),
               'wavelengths_m': list(wl), 'phi_range': [lo, hi], 'uv_scale': scale, 'uv_shrink': f, 'uv_rel_error': uv_err,
               'to_tubes_kg': {}, 'spilled_kg': {}, 'waste_kg': {}, 'holdup_kg': {}, 'on_column_kg': dict(loaded)}
        self.loads.append(rec)
        self.note(load=rec['n'], channel=ch, why=why, status=rec['status'], error=rec['error'], species=species)
        if r.get('status') != 'succeeded':
            return
        self.reg[ch] = rec
        for g in glist:
            g['index'] = [rt.ids.index(rid) for rid in g['proxies']]
        self.mount_used[ch] = True
        self.flowing = True
        cart.agent_log.append('its load went into run %d' % rec['n'])

    def _own_reference(self, sid):
        """The runtime id that is ``sid`` itself: its built-in reference (RUNTIME_IDS), else ``sid`` registered with the runtime's
        trusted-host ``register_reference`` (biotage_selekt 1.2.2) from the spectrum the world has (uv_source: NIST / CAMAG
        library; zero outside the measured range, as ``epsilon`` assumes - the registered table carries those zeros out to
        100-1100 nm so the detector never refuses a wavelength), or with an all-zero spectrum when no UV data exist (a species the
        detector does not see, assumption).  None when the runtime refuses (the proxy route is used then).  The runtime's
        per-species arrays grow by one column: the bridge's own copy of the fraction amounts is padded to match."""
        rid = RUNTIME_IDS.get(sid)
        if rid:
            return rid
        reg = getattr(self, '_registered', None)
        if reg is None:
            reg = self._registered = {}
        if sid in reg:
            return reg[sid]
        rt = self._rt()
        src = uv_source(sid)
        if src is not None:
            wl, e, text = src
            wl, idx = np.unique(np.asarray(wl, dtype=float), return_index=True)
            e = np.maximum(np.asarray(e, dtype=float)[idx], 0.0)
            pts = [(100e-9, 0.0)] if wl[0] > 100.5e-9 else []
            if wl[0] > 101.5e-9:
                pts.append((wl[0] - 1e-9, 0.0))
            pts += [(float(a), float(b)) for a, b in zip(wl, e) if 100e-9 <= a <= 1100e-9]
            if wl[-1] < 1098.5e-9:
                pts.append((wl[-1] + 1e-9, 0.0))
            if wl[-1] < 1099.5e-9:
                pts.append((1100e-9, 0.0))
            ev = 'chemlab world: %s (zero outside the measured range, assumption)' % text
        else:
            pts = [(100e-9, 0.0), (1100e-9, 0.0)]
            ev = 'chemlab world: no UV spectrum known for %s - transparent (assumption)' % sid
        n_before = len(rt.ids)
        try:
            self.host_call('register_reference', substance_id=sid, wavelength_m=[p[0] for p in pts],
                           epsilon_m2_mol=[min(p[1], 1e6) for p in pts], evidence=ev, solvent_description='as measured (source text)')
        except Exception as exc:                                            # noqa: BLE001 - the proxy route stays
            self.note(register_reference_failed=sid, error=str(exc)[:160])
            reg[sid] = None
            return None
        rt = self._rt()
        if sid not in rt.ids:
            reg[sid] = None
            return None
        grow = len(rt.ids) - n_before
        if grow > 0:                                                         # pad the bridge's seen fraction amounts
            self.seen_fm = np.concatenate([self.seen_fm, np.zeros((self.seen_fm.shape[0], grow))], axis=1)
        reg[sid] = sid
        self.note(registered_reference=sid, points=len(pts), evidence=ev)
        return sid

    # ---------------------------------------------------------------- moving matter, every clock step
    def post_step(self, dt):
        if self.flowing:
            self.sync()
            if self._rt().phase != 'running':
                self.flowing = False

    def _deliver(self, j, parcel, by_rec):
        slot = tube_name(j)
        cs = self.holding(slot)
        tube = cs[0] if cs else None
        if tube is None and j in self.clean:
            tube = self._materialize(j)
        if tube is None:
            self.spilled.append({'t': self.world.backend.now(), 'position': slot, 'kg': parcel})
            self.world.event('spill', container=None, instrument=self.iid, position=slot, spilled_kg=parcel,
                             detail='the collector delivered into a rack position without a tube')
            for rec, part in by_rec:
                for sid, kg in part.items():
                    rec['spilled_kg'][sid] = rec['spilled_kg'].get(sid, 0.0) + kg
            return
        tube.put(parcel)
        diss = tube.info.setdefault('dissolved', set())
        for sid in parcel:
            if S.ledger_phase(sid, tube.temperature_K) == 'solid':
                diss.add(sid)
        for rec, part in by_rec:
            for sid, kg in part.items():
                rec['to_tubes_kg'][sid] = rec['to_tubes_kg'].get(sid, 0.0) + kg
            if rec['n'] not in tube.info.setdefault('runs', []):
                tube.info['runs'].append(rec['n'])
        brim = tube.info.get('brim_capacity_m3') or tube.capacity_m3
        if tube.fill_m3() > brim:
            over = tube.take_liquid(tube.fill_m3() - brim)
            self.world.event('spill', container=tube.id, instrument=self.iid, spilled_kg=over, detail='a fraction tube overflowed')

    def _materialize(self, j):
        name = tube_name(j)
        cid = 'frac_%s' % name
        k = 2
        while cid in self.world.containers:
            cid = 'frac_%s_%d' % (name, k)
            k += 1
        c = self.world.new_container(cid, TUBE_TYPE, {'instrument': self.iid, 'slot': name},
                                     label='fraction tube %s of %s (fraction %d; 13 x 100 mm)' % (name, self.iid, j + 1))
        c.info.update(fraction=j + 1, rack=name[0], rack_type=RACK_TYPE, rack_position=j % RACK_SIZE + 1)
        self.clean.discard(j)
        self.tubes[cid] = j
        return c

    def sync(self):
        """Book what the runtime moved since the last call (module doc)."""
        rt = self._rt()
        ff = np.asarray(rt.fractionfluid, dtype=float)
        fm = np.asarray(rt.fractionmol, dtype=float)
        dff = ff - self.seen_ff
        dfm = fm - self.seen_fm
        recs = [r for r in self.loads if r['status'] == 'succeeded']
        rho = [S.density(s) or 1000.0 for s in self.inlets]
        for j in range(N_TUBES):
            if ff[j].sum() < self.seen_ff[j].sum() - 1e-15:        # the software emptied the rack (rack.reinsert): nothing moved
                continue
            vol = dff[j]
            mol = dfm[j]
            if vol.sum() <= 1e-15 and not (mol > 0).any():
                continue
            parcel, by_rec = {}, []
            for k in range(4):
                if vol[k] > 0:
                    sid = self.inlets[k]
                    parcel[sid] = parcel.get(sid, 0.0) + vol[k] * rho[k]
            for rec in recs:
                part = {}
                for g in rec['groups']:
                    reg_amt = sum(g['proxies'].values())
                    got = sum(max(0.0, mol[i]) for i in g['index'])
                    if got <= 0 or reg_amt <= 0:
                        continue
                    for sid, n in g['members'].items():
                        part[sid] = part.get(sid, 0.0) + got / reg_amt * n * S.molar_mass(sid)
                for sid, kg in part.items():
                    parcel[sid] = parcel.get(sid, 0.0) + kg
                if part:
                    by_rec.append((rec, part))
            if parcel:
                self._deliver(j, parcel, by_rec)
        self.seen_ff = ff.copy()
        self.seen_fm = fm.copy()
        # the column, the detector / mixer holdup and the waste of each load (shares of the registered amounts)
        for rec in recs:
            ch = rec['channel']
            on_col, hold, waste = {}, {}, {}
            for g in rec['groups']:
                reg_amt = sum(g['proxies'].values())
                if reg_amt <= 0:
                    continue
                fc = sum(float(rt.colmol[ch, i].sum()) for i in g['index']) / reg_amt
                fh = sum(float(rt.detmol[i]) for i in g['index']) / reg_amt
                fw = sum(float(rt.wastemol[i]) for i in g['index']) / reg_amt
                for sid, n in g['members'].items():
                    m = n * S.molar_mass(sid)
                    on_col[sid] = on_col.get(sid, 0.0) + fc * m
                    hold[sid] = hold.get(sid, 0.0) + fh * m
                    waste[sid] = waste.get(sid, 0.0) + fw * m
            rec['on_column_kg'], rec['holdup_kg'], rec['waste_kg'] = on_col, hold, waste
            cart = self.world.containers.get(rec['cartridge'])
            if cart is None or cart.location.get('instrument') != self.iid or self.cartridge(ch) is not cart:
                continue
            want = dict(rec['fixed_kg'])
            for sid, kg in on_col.items():
                want[sid] = want.get(sid, 0.0) + kg
            colf = np.asarray(rt.colfluid[ch], dtype=float).sum(axis=1)
            for k in range(4):
                if colf[k] > 0:
                    sid = self.inlets[k]
                    want[sid] = want.get(sid, 0.0) + colf[k] * rho[k]
            for sid in set(cart.masses) | set(want):
                d = want.get(sid, 0.0) - cart.masses.get(sid, 0.0)
                if abs(d) > 0:
                    cart.add(sid, max(d, -cart.masses.get(sid, 0.0)))

    # ---------------------------------------------------------------- evaluator view
    def truth(self):
        self.sync()
        out = []
        for rec in self.loads:
            bal = {}
            for sid, kg in rec['loaded_kg'].items():
                parts = {k: rec[k].get(sid, 0.0) for k in ('to_tubes_kg', 'on_column_kg', 'holdup_kg', 'waste_kg', 'spilled_kg')}
                bal[sid] = dict(parts, loaded=kg, closure=sum(parts.values()) - kg)
            out.append({k: v for k, v in rec.items() if k not in ('groups',)} | {'balance_kg': bal,
                                                                                 'runtime_species': [{'proxies': g['proxies'], 'k0': g['k0'], 'S': g['S'],
                                                                                                      'members_mol': g['members']} for g in rec['groups']]})
        tubes = {}
        for cid, j in self.tubes.items():
            c = self.world.containers.get(cid)
            if c is not None:
                tubes[cid] = {'fraction': j + 1, 'where': c.where(), 'masses_kg': dict(c.masses)}
        return {'loads': out, 'tubes': tubes, 'spilled': list(self.spilled), 'inlets': list(self.inlets),
                'finger_rule': {'enforced': self.finger_rule, 'breaks': list(self.finger_breaks)}}

    def fraction_kg(self, sid):
        """{tube container id: kg of sid} for the materialized fraction tubes (wherever they are now)."""
        out = {}
        for cid in self.tubes:
            c = self.world.containers.get(cid)
            if c is not None and c.masses.get(sid, 0.0) > 0:
                out[cid] = c.masses[sid]
        return out


BRIDGES.update({IID: SelektBridge})
