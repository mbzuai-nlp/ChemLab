"""Property meters, rheology, calorimetry, titrators and single-crystal XRD in the material world.

A sample from the ledger goes in, the instrument's runtime measures what is really in it, the instrument's share of the sample
leaves the ledger (or, for a titrator, the titrant it doses arrives in it).  Every coupling uses a call the runtime offers its
trusted host (a host method or an evaluator capability); nature's truth (the ledger) is kept apart from what an operator enters.

* ``metrohm_omnis`` OMNIS Professional Titrator (OmnisBridge): the sample beaker stands on the magnetic stirrer under the
  titration head (OMNIS manual, "Placing beaker and stirring bar", printed p.44): the beaker's solution becomes the runtime's
  template analyte (``host_load_template_sample``: the acid-base systems of the shared pKa library, strong acids and bases, salts
  split into their acid-base system and a strong acid / base; ideal solution, activity coefficients 1 - the runtime's stated
  model; organic co-solvents count as water volume, neutral organics are left out and noted).  The cylinder unit doses from the
  lab's titrant bottle (``omnis_titrant_bottle``, part of the instrument: 1 L of NaOH labelled 0.1 mol/L, as the lab's stock
  naoh_0_1n_1l); its true concentration (from the ledger) goes to the runtime with ``host_set_titrant`` (metrohm_omnis 1.1.1), so
  the curve follows the real titrant while the content calculation uses the concentration the operator declares.  Every dosed
  microlitre leaves the bottle and enters the beaker in the ledger.

* ``knauer_k7400s`` (OsmometerBridge): the KNAUER tube on the thermistor -> evaluator ``sample.load`` (Hamer-Wu 1:1 electrolytes, else
  the world's osmolality from ``colligative``).
* ``aqualab_4te`` (AquaLabBridge): the sample cup in the chamber -> ``host_load_world_sample`` (aqualab 1.3.4; aw from ``colligative``).
* ``rigaku_xtalabsynergy`` (XtalabBridge): a crystal of the main solid -> evaluator ``sample.provide`` (COD structure; stated size and
  purity rule).
* ``ika_c6000`` (C6000Bridge): the crucible in the decomposition vessel -> ``host_prepare_world_sample`` (c6000 1.2.2).
* ``antonpaar_mcr503`` (Mcr503Bridge, plate part ``mcr_plate``) and ``biolin_sigma700`` (Sigma700Bridge): ``viscosity_points`` /
  ``tension_model`` -> ``host_load_world_sample`` (mcr503 1.3.1, sigma700 1.0.3).
* ``antonpaar_ultrapyc5000`` (UltrapycBridge): the sample cell in the cup -> ``host_load_world_sample`` (ultrapyc 1.2.2; ``skeletal``).
* ``hach_tl2300epa`` (TL2300Bridge): the capped 25 mm cell -> ``host_load_world_sample`` (tl2300 1.3.1; ``turbidity``).
* ``velp_udk159`` (UDK159Bridge): the Kjeldahl tube -> ``host_load_world_sample`` / ``host_remove_sample`` (udk159 1.2.2; ``kjeldahl``).
Consumables (tubes, cups, crucibles, vessels, cells, Kjeldahl tubes, two 400 mOsmol/kg vials) stand in ``props_drawer`` (analysis).

Refusals are what the manuals imply; ``chemlab robot look INST`` gives the slot texts (manual-grounded, no answers).
"""
import math

from . import substances as S
from . import written as NW
from .bridges import BRIDGES, Bridge, _num, register_robot_verbs
from .ledger import Container
from .world import WorldError

P_ATM = S.P_ATM_PA


def _liquid_volume_m3(parts):
    return sum(m / (S.density(sid) or 1000.0) for sid, m in parts.items())


def _internal(world, cid, iid, slot, name, capacity_m3, label, graspable=False):
    """A fixed part of an instrument that holds matter (a reagent bottle on its holder, a measuring plate) as a ledger container the
    robot cannot pick up; not in the labware catalog."""
    c = world.containers.get(cid)
    if c is not None:
        return c
    c = Container(cid, 'instrument_part.%s' % cid, capacity_m3=capacity_m3, empty_mass_kg=0.0, closure=None,
                  location={'instrument': iid, 'slot': slot}, label=label, temperature_K=world.ambient_K,
                  family='instrument_sample_space',
                  info={'graspable': graspable, 'name': name, 'brim_capacity_m3': capacity_m3, 'interior': {}, 'part_of': iid})
    world.containers[cid] = c
    return c


def _f(v):
    return _num(v)


def _is_beaker(c, lo_m3=45e-6, hi_m3=260e-6):
    cap = c.capacity_m3 or 0.0
    return 'beaker' in str(c.type_id) and lo_m3 <= cap <= hi_m3


def _need_open(c, iid, what):
    if c.closure and c.cap == 'on':
        raise WorldError('CAPPED', '%s is capped: %s cannot take %s from it.' % (c.id, iid, what),
                         '`chemlab robot uncap %s` first (it must stand: put it down, uncap, pick it up again).' % c.id)


# ======================================================================== the property bench's consumables drawer
DRAWER = 'props_drawer'                        # layout.EXTRA_PLACES (analysis station, M1-M20)
DRAWER_STOCK = {   # kind -> (container id prefix, catalog type (scripts/labware/props_ware.py), drawer positions)
    'osmometer_tube': ('osmo_tube', 'labware.knauer_osmometer_tube_a0272', ['M1', 'M2', 'M3', 'M4']),
    'aw_cup': ('aw_cup', 'labware.aqualab_disposable_cup', ['M5', 'M6', 'M7']),
    'crucible': ('c6000_crucible', 'labware.ika_c7102_va_crucible', ['M8', 'M9', 'M10']),
    'sigma_vessel': ('sigma_vessel', 'labware.biolin_t105_sample_vessel_50mm', ['M11', 'M12']),
    'pyc_cell': ('pyc_cell', 'labware.antonpaar_ultrapyc_cell_medium', ['M13', 'M14']),
    'kjeldahl_tube': ('kjeldahl_tube', 'labware.velp_kjeldahl_tube_42x300', ['M15', 'M16']),
    # two 1 mL vials taken from the lab's pack of KNAUER-type osmolality standards (inventory osmolality_cal_400: NaCl 0.01266 g in
    # 1 mL of water, 0.2166 mol/kg, certificate 400 mOsmol/kg; the pack itself stays in the standards cabinet)
    'osmo_std400': ('osmo_std400', 'labware.agilent_vial_2ml_screw', ['M17', 'M18']),
}
DRAWER_FILL = {'osmo_std400': ({'water': 0.001, 'sodium_chloride': 0.01266e-3}, 'on',
                               'osmolality standard 400 mOsmol/kg (NaCl 0.2166 mol/kg, certificate; from the pack osmolality_cal_400)')}


def stock_drawer(world, *kinds):
    """Put the drawer's clean, empty consumables of ``kinds`` into the ledger: <prefix>_1 ... one per position (nothing for a type
    the catalog lacks or a position already taken)."""
    if DRAWER not in world.places:
        return
    for kind in kinds:
        prefix, tid, positions = DRAWER_STOCK[kind]
        if tid not in world.catalog():
            continue
        for k, pos in enumerate(positions, 1):
            cid = '%s_%d' % (prefix, k)
            if cid in world.containers or pos not in world.places[DRAWER]['positions'] or \
                    world.occupant({'place': DRAWER, 'position': pos}) is not None:
                continue
            fill = DRAWER_FILL.get(kind)
            if fill:
                c = world.new_container(cid, tid, {'place': DRAWER, 'position': pos}, label=fill[2], masses=dict(fill[0]), cap=fill[1])
                c.info['dissolved'] = {s for s in fill[0] if s != 'water'}
            else:
                world.new_container(cid, tid, {'place': DRAWER, 'position': pos},
                                    label='clean, empty %s' % (world.catalog()[tid].get('name_en') or tid))


# ======================================================================== colligative properties of aqueous solutions
# Shared by the osmometer (osmolality) and the water-activity meter (aw):
#   osmolality  Osm = sum_i nu_i m_i phi_i(m_i)  (mol/kg water; additive over the solutes - the K-7400S runtime's own stated
#                                                  "additive particle-effect approximation")
#   aw = exp(-M_w Osm)                            (definition of the practical osmotic coefficient, M_w = 0.018015 kg/mol)
# phi_i(m) of a solute, by source:
#   1. 1:1 electrolytes of the K-7400S library: Hamer & Wu, J. Phys. Chem. Ref. Data 1 (1972) 1047 (doi 10.1063/1.3253108), osmotic
#      coefficients at 298.15 K (assets/expansion_batch04/t4_measure/knauer_k7400s/osmotic_library.json);
#   2. solutes with measured binary aqueous water activities in the AQUALAB 4TE library (NIST/TRC ThermoML records at 298.15 K,
#      assets/reactions/aqualab_4te_water_activity_library/templates.json; each record cites its paper): phi = -ln(aw) / (nu m M_w);
#   points of 1 and 2 above the Hamer-Wu range join it; electrolytes: piecewise-linear interpolation through (0, 1) and the
#   points (binned by 0.05 mol/kg), non-electrolytes: least-squares phi = 1 + a m + b m^2 through the points (several sources
#   scatter by +-0.002 aw); beyond the data phi stays at its last value (stated);
#   3. anything else: ideal, phi = 1, nu = 2 for an inorganic salt and 1 otherwise (the world's freezing rule, unitops._particles).
# Temperature: the data are at 298.15 K; aw and Osm are taken at that temperature (aqueous aw changes little with temperature;
# the K-7400S runtime transfers its 298.15 K coefficients to the freezing point the same way - stated in its contract).
M_W = 0.018015
OSMO_LIB_REL = 'assets/expansion_batch04/t4_measure/knauer_k7400s/osmotic_library.json'
AW_LIB_REL = 'assets/reactions/aqualab_4te_water_activity_library/templates.json'
HW_IDS = {'sodium_chloride': 'NaCl', 'potassium_chloride': 'KCl', 'lithium_chloride': 'LiCl', 'potassium_bromide': 'KBr',
          'potassium_iodide': 'KI', 'sodium_nitrate': 'NaNO3', 'potassium_nitrate': 'KNO3', 'ammonium_chloride': 'NH4Cl',
          'sodium_acetate': 'Na_acetate', 'potassium_dihydrogen_phosphate': 'KH2PO4', 'sodium_dihydrogen_phosphate': 'NaH2PO4',
          'sodium_hydroxide': 'NaOH', 'hydrochloric_acid': 'HCl', 'nitric_acid': 'HNO3', 'potassium_thiocyanate': 'KSCN'}
AW_IDS = {'sucrose': 'd_sucrose', 'glucose': 'd_glucose', 'fructose': 'd_fructose', 'glycine': 'solute_2_aminoacetic_acid', 'urea': 'urea',
          'sodium_chloride': 'sodium_chloride', 'potassium_chloride': 'potassium_chloride', 'sodium_carbonate': 'sodium_carbonate',
          'sodium_sulfate': 'sodium_sulfate', 'sodium_nitrate': 'sodium_nitrate', 'ammonium_chloride': 'ammonium_chloride_nh4cl',
          'sodium_dihydrogen_phosphate': 'sodium_dihydrogen_phosphate', 'disodium_hydrogen_phosphate': 'disodium_hydrogen_phosphate'}
NU = {'sodium_chloride': 2, 'potassium_chloride': 2, 'lithium_chloride': 2, 'potassium_bromide': 2, 'potassium_iodide': 2, 'sodium_nitrate': 2,
      'potassium_nitrate': 2, 'ammonium_chloride': 2, 'sodium_acetate': 2, 'potassium_dihydrogen_phosphate': 2, 'sodium_dihydrogen_phosphate': 2,
      'sodium_hydroxide': 2, 'hydrochloric_acid': 2, 'nitric_acid': 2, 'potassium_thiocyanate': 2, 'sodium_carbonate': 3, 'sodium_sulfate': 3,
      'disodium_hydrogen_phosphate': 3, 'magnesium_sulfate': 2, 'calcium_nitrate': 3, 'magnesium_nitrate': 3, 'zinc_chloride': 3,
      'sucrose': 1, 'glucose': 1, 'fructose': 1, 'glycine': 1, 'urea': 1}
_PHI_CACHE = {}


def _json(rel):
    import json
    return json.loads((S.REACTIONS_DIR.parents[1] / rel).read_text(encoding='utf-8'))


def phi_model(sid):
    """{'nu', 'kind': 'piecewise'|'quadratic'|'ideal', 'points' or 'coef', 'sources'} of solute sid (see the block comment)."""
    if sid in _PHI_CACHE:
        return _PHI_CACHE[sid]
    from .ledger import is_organic
    nu = NU.get(sid) or (1 if is_organic(sid) or S.table()[sid].get('phase') == 'liquid' else 2)
    pts, src = [], []
    hw = HW_IDS.get(sid)
    if hw:
        rows = (_json(OSMO_LIB_REL)['substances'].get(hw) or {}).get('rows') or []
        pts += [(float(r['molality_mol_kg']), float(r['osmotic_coefficient'])) for r in rows]
        if rows:
            src.append('Hamer & Wu 1972 (K-7400S library %s)' % hw)
    hw_max = max((m for m, _ in pts), default=0.0)
    aw = AW_IDS.get(sid)
    if aw:
        rec = _json(AW_LIB_REL)['substances'].get(aw) or {}
        n0 = len(pts)
        for r in rec.get('records') or []:
            comp = r.get('composition') or {}
            if abs(float(r.get('temperature_k') or 0) - 298.15) > 0.2 or not str(comp.get('kind', '')).startswith('Molality'):
                continue
            m, a = float(comp['value']), float(r['value'])
            if m > hw_max and 0 < a < 1:
                pts.append((m, -math.log(a) / (nu * m * M_W)))
        if len(pts) > n0:
            src.append('AQUALAB library ThermoML records (%s, 298.15 K)' % aw)
    if not pts:
        out = {'nu': nu, 'kind': 'ideal', 'sources': ['assumption: ideal (phi = 1)']}
    elif nu == 1:                                   # non-electrolyte: phi = 1 + a m + b m^2 (least squares, through (0, 1))
        s11 = sum(m ** 2 for m, _ in pts)
        s12 = sum(m ** 3 for m, _ in pts)
        s22 = sum(m ** 4 for m, _ in pts)
        y1 = sum(m * (p - 1) for m, p in pts)
        y2 = sum(m * m * (p - 1) for m, p in pts)
        det = s11 * s22 - s12 * s12
        a, b = ((y1 * s22 - y2 * s12) / det, (s11 * y2 - s12 * y1) / det) if abs(det) > 1e-30 else (0.0, 0.0)
        out = {'nu': 1, 'kind': 'quadratic', 'coef': (a, b), 'm_max': max(m for m, _ in pts), 'sources': src}
    else:                                           # electrolyte: piecewise linear through (0, 1) and the binned points
        bins = {}
        for m, p in pts:
            bins.setdefault(round(m / 0.05), []).append((m, p))
        merged = sorted((sum(m for m, _ in v) / len(v), sum(p for _, p in v) / len(v)) for v in bins.values())
        out = {'nu': nu, 'kind': 'piecewise', 'points': [(0.0, 1.0)] + merged, 'sources': src}
    _PHI_CACHE[sid] = out
    return out


def phi(sid, m):
    mod = phi_model(sid)
    if mod['kind'] == 'ideal' or m <= 0:
        return 1.0
    if mod['kind'] == 'quadratic':
        mm = min(m, mod['m_max'])
        a, b = mod['coef']
        return 1.0 + a * mm + b * mm * mm
    pts = mod['points']
    if m >= pts[-1][0]:
        return pts[-1][1]
    for (m0, p0), (m1, p1) in zip(pts, pts[1:]):
        if m <= m1:
            return p0 + (p1 - p0) * (m - m0) / (m1 - m0) if m1 > m0 else p1
    return pts[-1][1]


def colligative(liquid):
    """{'water_kg', 'molality': {sid: mol/kg}, 'osmolality_mol_kg', 'aw', 'terms': {sid: nu m phi}, 'sources'} of a liquid {sid: kg}
    whose solvent is water (None when there is no water)."""
    water = liquid.get('water', 0.0)
    if water <= 0:
        return None
    mol, terms, src = {}, {}, set()
    for sid, kg in liquid.items():
        if sid == 'water' or kg <= 0:
            continue
        m = kg / S.molar_mass(sid) / water
        mod = phi_model(sid)
        mol[sid] = m
        terms[sid] = mod['nu'] * m * phi(sid, m)
        src.update(mod['sources'])
    osm = sum(terms.values())
    return {'water_kg': water, 'molality': mol, 'osmolality_mol_kg': osm, 'aw': math.exp(-M_W * osm), 'terms': terms,
            'sources': sorted(src)}


# ======================================================================== Metrohm OMNIS potentiometric titrator
OMNIS = 'metrohm_omnis'
OMNIS_SLOT = 'stirrer'
OMNIS_TITRANT_ID = 'omnis_titrant_bottle'
OMNIS_MIN_LIQUID_M3 = 20e-6       # assumption from the OMNIS manual's titration vessel 20-90 mL (6.01406.220, printed p.54): below about
                                  # 20 mL the electrode diaphragm, the dosing tip and the buret tip do not dip into the liquid
OMNIS_BOTTLE_M3 = 1e-3            # the titrant bottle on the dosing unit: 1 L, as the lab's stock naoh_0_1n_1l (inventory)
OMNIS_ELECTRODE = 'omnis_electrode_1'
STRONG_ACIDS = {'hydrochloric_acid': 1, 'nitric_acid': 1, 'hydriodic_acid': 1}              # protons per formula unit
STRONG_BASES = {'sodium_hydroxide': 1, 'potassium_hydroxide': 1}                            # OH- per formula unit
OMNIS_SALTS = {   # salt -> [(acid-base system of the shared pKa library, protons as added, systems per formula unit)] (stoichiometry)
    'potassium_hydrogen_phthalate': [('phthalic_acid', 1, 1)], 'potassium_dihydrogen_phosphate': [('phosphoric_acid', 2, 1)],
    'sodium_dihydrogen_phosphate': [('phosphoric_acid', 2, 1)], 'disodium_hydrogen_phosphate': [('phosphoric_acid', 1, 1)],
    'sodium_bicarbonate': [('carbon_dioxide', 1, 1)], 'potassium_bicarbonate': [('carbon_dioxide', 1, 1)],
    'sodium_carbonate': [('carbon_dioxide', 0, 1)], 'potassium_carbonate': [('carbon_dioxide', 0, 1)],
    'sodium_acetate': [('acetic_acid', 0, 1)], 'sodium_benzoate': [('benzoic_acid', 0, 1)], 'ammonium_chloride': [('ammonia', 1, 1)],
    'sodium_tetraborate_decahydrate': [('boric_acid', 1, 2), ('boric_acid', 0, 2)],       # B4O7 2- + 7 H2O -> 2 B(OH)3 + 2 B(OH)4-
    'potassium_oxalate': [('oxalic_acid', 0, 1)],
}
OMNIS_INERT = ('water', 'sodium_chloride', 'potassium_chloride', 'sodium_sulfate', 'magnesium_sulfate', 'lithium_chloride',
               'potassium_bromide', 'potassium_iodide', 'sodium_nitrate', 'potassium_nitrate', 'calcium_nitrate', 'magnesium_nitrate')


class OmnisBridge(Bridge):
    slots = {OMNIS_SLOT: {'fits': None,
                          'about': 'the sample beaker on the contact surface of the magnetic stirrer under the titration head (OMNIS manual, '
                                   '"Placing beaker and stirring bar", printed p.44: a PTFE stirring bar in the beaker, the beaker on the '
                                   'stirrer): a 50-250 mL beaker with at least 20 mL of aqueous sample, so that the electrode diaphragm, the '
                                   'dosing tip and the buret tip dip into it (dilute with water if needed).  Before a titration register the '
                                   'electrode and the beaker: `chemlab run metrohm_omnis connect electrode=%s cell=BEAKER_ID`; each new beaker '
                                   'is a new sample.  The cylinder unit doses from the lab\'s titrant bottle (%s, NaOH labelled 0.1 mol/L): '
                                   'declare its concentration with `titrant`; the content calculation uses the declared value' % (
                                       OMNIS_ELECTRODE, OMNIS_TITRANT_ID)},
             'titrant': {'fits': ('instrument_sample_space',),
                         'about': 'the titrant bottle on the dosing unit (%s, part of the instrument; the cylinder unit fills from it)'
                                  % OMNIS_TITRANT_ID}}
    PASSIVE_SLOTS = (OMNIS_SLOT, 'titrant')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.instance_id = getattr(self.inst.host, 'instance_id', None) or iid
        self._booked_m3 = 0.0                  # dosed volume already moved from the bottle into the beaker (ledger)
        self._sample = None                    # {'container', 'analyte', 't'} of the current registration
        self._last_status = None
        self.bottle = _internal(world, OMNIS_TITRANT_ID, iid, 'titrant', 'titrant bottle on the OMNIS dosing unit', OMNIS_BOTTLE_M3 * 1.05,
                                'sodium hydroxide solution, labelled 0.1 mol/L (titrant of the OMNIS cylinder unit)')
        if not self.bottle.masses:              # the lab's 0.1000 mol/L NaOH (inventory naoh_0_1n_1l: 4.0 g NaOH in 1 L): water to 1 L of
            naoh = 0.1 * S.molar_mass('sodium_hydroxide')       # solution by the ledger's volume additivity
            self.bottle.add('sodium_hydroxide', naoh)
            self.bottle.add('water', (OMNIS_BOTTLE_M3 - naoh / S.density('sodium_hydroxide')) * S.density('water'))
            self.bottle.info['dissolved'] = {'sodium_hydroxide'}
        self.push_titrant()
        ev = self.ev('truth.volume_m3', 'truth.acid_moles')
        if _f(ev.get('truth.volume_m3')) and not self.holding(OMNIS_SLOT):
            self._default_beaker(_f(ev['truth.volume_m3']))

    # ---------------------------------------------------------------- the lab's default state
    def _default_beaker(self, vol_m3):
        """The default lab leaves the previous user's analyte loaded (all203.json: 1 mmol acetic acid in 25 mL): a beaker of it stands
        on the stirrer, in the ledger, so that nothing is titrated that is not there."""
        tid = self.world.find_type('labutopia.beaker_100ml')
        if tid is None:
            return
        rep = self.ev_invoke('titration.template_report', {})
        amounts = (((rep.get('result') or {}).get('truth') or {}).get('component_amounts_mol')) or {}
        masses = {'water': vol_m3 * 1000.0}
        for sid, mol in amounts.items():
            if S.known(sid) and _f(mol):
                masses[sid] = masses.get(sid, 0.0) + mol * S.molar_mass(sid)
        c = self.world.new_container('beaker_omnis_previous', tid, {'instrument': self.iid, 'slot': OMNIS_SLOT},
                                     label="the previous user's sample on the titrator stirrer (%g mL of a dilute aqueous solution)" % round(vol_m3 * 1e6),
                                     masses=masses)
        self.register(c, quiet=True)

    # ---------------------------------------------------------------- the titrant (truth from the ledger)
    def titrant_concentration(self):
        """mol/m3 of strong base (or acid) in the titrant bottle: the true titer (ledger)."""
        liq = self.bottle.phases()[0]
        vol = _liquid_volume_m3(liq)
        if vol <= 0:
            return None
        base = sum(liq.get(s, 0.0) / S.molar_mass(s) * n for s, n in STRONG_BASES.items())
        return base / vol if base > 0 else None

    def push_titrant(self):
        c = self.titrant_concentration()
        try:
            self.host_call('host_set_titrant', instance_id=self.instance_id, concentration_mol_m3=c,
                           evidence='world ledger: the titrant bottle %s' % OMNIS_TITRANT_ID)
            self._titrant = c
        except (ValueError, AttributeError) as exc:            # running, or a runtime without the method
            self.note(titrant_not_set=str(exc))

    # ---------------------------------------------------------------- the analyte (truth from the ledger)
    def analyte(self, c):
        """(analyte dict for host_load_template_sample, left-out substances) of the liquid in beaker c."""
        from ..hosts import import_runtime
        AB = import_runtime('scripts.basic40_templates._acidbase')
        liquid, solid, _ = c.phases()
        vol = _liquid_volume_m3(liquid)
        systems, sa, sb, left = {}, 0.0, 0.0, sorted(solid)
        for sid, kg in liquid.items():
            if sid in OMNIS_INERT or kg <= 0:
                continue
            mol = kg / S.molar_mass(sid)
            if sid in STRONG_ACIDS:
                sa += mol * STRONG_ACIDS[sid]
            elif sid in STRONG_BASES:
                sb += mol * STRONG_BASES[sid]
            elif sid in OMNIS_SALTS:
                for sys_id, h, n in OMNIS_SALTS[sid]:
                    rec = AB.record(sys_id)
                    named = int(rec['protons_in_named_form'])
                    systems[sys_id] = systems.get(sys_id, 0.0) + n * mol
                    d = (h - named) * n * mol              # protons as added minus the named form: > 0 a strong acid, < 0 a strong base
                    if d > 0:
                        sa += d
                    else:
                        sb -= d
            else:
                rec = AB.record(sid)
                if rec is not None and rec.get('record_type') == 'acid_base':
                    systems[sid] = systems.get(sid, 0.0) + mol
                else:
                    left.append(sid)
        comps = [{'substance_id': s, 'amount_mol': min(10.0, n)} for s, n in sorted(systems.items(), key=lambda kv: -kv[1])][:16]
        T = min(368.15, max(273.15, float(c.temperature_K)))
        return {'components': comps, 'strong_acid_mol': min(10.0, sa), 'strong_base_mol': min(10.0, sb),
                'volume_m3': max(1e-9, min(1e-2, vol)), 'temperature_k': T, 'titrant_id': 'titrant_sodium_hydroxide'}, sorted(set(left))

    def register(self, c, quiet=False):
        an, left = self.analyte(c)
        try:
            self.host_call('host_load_template_sample', instance_id=self.instance_id, analyte=an)
            ok, err = True, None
        except (ValueError, TypeError, KeyError) as exc:
            ok, err = False, str(exc)
        self._booked_m3 = 0.0
        self._sample = {'container': c.id, 'analyte': an, 't': self.world.backend.now()} if ok else None
        self.note(container=c.id, registered=c.id if ok else None, analyte=an, left_out=left, error=err, default=quiet)
        self.push_titrant()
        if not ok:
            return 'the titrator cannot take this sample (%s)' % NW.why(err)
        return ''

    # ---------------------------------------------------------------- questions
    def _running(self):
        return bool(self.ev('titration.running').get('titration.running'))

    def check_place(self, c, slot):
        if slot == 'titrant':
            raise WorldError('DOES_NOT_FIT', 'the titrant bottle is part of the dosing unit of %s.' % self.iid)
        if not _is_beaker(c):
            raise WorldError('DOES_NOT_FIT', '%s:%s takes a 50-250 mL sample beaker (the titration head dips into it from above), not %s.'
                             % (self.iid, slot, c.info.get('name')), 'pour or pipette the sample into a beaker (beaker_100ml_*, beaker_250ml_*).')
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s is closed.' % c.id)
        if self._running():
            raise WorldError('BUSY', '%s is titrating.' % self.iid, 'wait for the titration or stop it.')
        vol = _liquid_volume_m3(c.phases()[0])
        if vol < OMNIS_MIN_LIQUID_M3 - 1e-12:
            raise WorldError('TOO_LITTLE_LIQUID', '%s holds %.3g mL: the electrode diaphragm, the dosing tip and the buret tip would not dip '
                             'into it (at least about 20 mL; the smallest OMNIS titration vessel holds 20-90 mL, manual printed p.54).' % (c.id, vol * 1e6),
                             'dilute the sample with water in the beaker first.')

    def check_remove(self, c, slot):
        if slot == 'titrant':
            raise WorldError('NO_ACCESS', 'the titrant bottle stays on the dosing unit.')
        if self._running():
            raise WorldError('BUSY', 'the titration is running: the electrode and the tips dip into %s.' % c.id,
                             'wait for it to end (`chemlab run %s wait`) or stop it.' % self.iid)

    def check_fill(self, c, slot):
        if slot == 'titrant':
            raise WorldError('NO_ACCESS', 'the titrant bottle on the dosing unit is not filled by the robot.')
        if self._running():
            raise WorldError('BUSY', 'the titration is running.', 'wait for it to end or stop it.')

    def check_reach(self, c, slot, verb):
        if slot == 'titrant':
            raise WorldError('NO_ACCESS', 'the titrant bottle is closed on the dosing unit.')
        if self._running():
            raise WorldError('BUSY', 'the titration head is down in %s: the titration is running.' % c.id, 'wait for it to end.')

    def on_place(self, c, slot):
        return self.register(c) or 'the titration head dips into %s (register it: `chemlab run %s connect cell=%s`)' % (c.id, self.iid, c.id)

    def on_fill(self, c, slot):
        if slot == OMNIS_SLOT:
            self.register(c)

    def on_remove(self, c, slot):
        """The beaker leaves the stirrer: the titration cell registration ends with it (a new beaker is a new sample)."""
        if slot != OMNIS_SLOT:
            return
        r = self.ev_invoke('slot.set_connection', {'port_id': 'titration_cell', 'connection_id': None})
        self._sample = None
        self.note(container=c.id, removed=True, cell_cleared=r.get('status'))

    def environment(self, c, slot):
        ev = self.ev('stirring.angular_speed_rad_s', 'power.enabled')
        stirred = slot == OMNIS_SLOT and bool(ev.get('power.enabled')) and (_f(ev.get('stirring.angular_speed_rad_s')) or 0.0) > 0
        return {'target_K': self.world.ambient_K, 'stirred': stirred}

    def active(self):
        return self._running()

    # ---------------------------------------------------------------- the dosed titrant moves bottle -> beaker; the run record
    def post_step(self, dt):
        ev = self.ev('dosing.delivered_volume_m3', 'titration.status', 'titration.endpoint_volume_m3', 'titration.running')
        dosed = _f(ev.get('dosing.delivered_volume_m3')) or 0.0
        beaker = (self.holding(OMNIS_SLOT) or [None])[0]
        if dosed < self._booked_m3 - 1e-12:
            self._booked_m3 = 0.0
        delta = dosed - self._booked_m3
        if delta > 1e-12:
            moved = self.bottle.take_liquid(delta)
            if beaker is not None and self._sample and self._sample['container'] == beaker.id:
                beaker.put(moved)
            else:                                   # nothing under the tips: the titrant drops onto the stirrer plate (wiped up)
                self.note(spilled_m3=delta, spilled_kg=moved)
            self._booked_m3 = dosed
        st = ev.get('titration.status')
        if st != self._last_status:
            if st in ('completed', 'limit_reached', 'out_of_range', 'stopped'):
                self.note(titration_end=st, container=(self._sample or {}).get('container'), endpoint_m3=_f(ev.get('titration.endpoint_volume_m3')),
                          dosed_m3=dosed, titrant_true_mol_m3=getattr(self, '_titrant', None),
                          declared_mol_m3=_f(self.ev('titrant.concentration_mol_m3').get('titrant.concentration_mol_m3')),
                          analyte=(self._sample or {}).get('analyte'))
            self._last_status = st

    def after_invoke(self, cap, args, response):
        if response.get('status') not in ('succeeded', 'accepted'):
            return
        if cap == 'titration.start':
            self.note(titration_started=(self._sample or {}).get('container'), analyte=(self._sample or {}).get('analyte'),
                      declared_mol_m3=_f(self.ev('titrant.concentration_mol_m3').get('titrant.concentration_mol_m3')),
                      titrant_true_mol_m3=getattr(self, '_titrant', None))
        elif cap == 'titration.calculate_content':
            self.note(content=(response.get('result') or {}).get('content_mol_m3'), args=dict(args or {}),
                      container=(self._sample or {}).get('container'))

    def titrations(self):
        """Finished titrations (evaluator): [{'t', 'status', 'container', 'endpoint_m3', 'dosed_m3', 'titrant_true_mol_m3',
        'declared_mol_m3', 'analyte'}], oldest first."""
        return [dict(n) for n in self.notes if 'titration_end' in n]


# ======================================================================== KNAUER K-7400S freezing-point osmometer
OSMO = 'knauer_k7400s'
OSMO_TUBE_FAMILY = 'osmometer_tube'
OSMO_VOLUME_TOL = 0.05            # assumption: within 5 % of the head's volume counts as "the exact volume" (instructions 7.1 / 7.6.1:
                                  # 150 uL for head A0840-2, 50 uL for A0840-4; calibration and samples with exactly the same volume)
OSMO_MAN = 'K-7400S instructions V3700'


class OsmometerBridge(Bridge):
    """The plastic sample tube on the thermistor of the measuring head (instructions V3700 7.1, 7.6.1): its aqueous solution becomes
    the runtime's finite sample (evaluator ``sample.load``): a solution of the runtime's own 1:1 electrolytes (Hamer-Wu table) as
    kind 'solution', any other aqueous solution as kind 'reference' with the world's osmolality (``colligative``); the runtime freezes,
    thaws and returns it; the tube keeps its contents in the ledger.  A used tube is not taken again (7.9: sample tubes should not
    be reused)."""
    slots = {'head': {'fits': (OSMO_TUBE_FAMILY,),
                      'about': 'the sample tube on the thermistor of the measuring head (%s 7.1 / 7.6.1): pipette exactly the head\'s volume '
                               '(150 uL for the 150 uL head A0840-2) into a clean, dry KNAUER sample tube (osmo_tube_* in props_drawer), raise '
                               'the head (`head.position raised`), put the tube on, set the head into the cooling cavity (`head.position '
                               'measuring`); calibrate with water (0 mOsmol/kg) and a standard of the same volume; aqueous solutions only, '
                               'a tube is used once (7.9); take the tube off only when the sample has thawed ("next sample", 7.7.1)' % OSMO_MAN}}
    PASSIVE_SLOTS = ('head',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._loaded = None               # container id of the runtime's current sample
        self._used = set()
        self._phase = None
        stock_drawer(world, 'osmometer_tube', 'osmo_std400')
        ev = self.ev('sample.loaded', 'sample.identity')
        if ev.get('sample.loaded') and not self.holding('head'):
            self._default_tube()

    def _default_tube(self):
        """The default lab leaves a tube of water (the reference 0 mOsmol/kg, 150 uL) on the head: in the ledger too."""
        tid = 'labware.knauer_osmometer_tube_a0272'
        if tid not in self.world.catalog():
            return
        c = self.world.new_container('osmo_tube_previous', tid, {'instrument': self.iid, 'slot': 'head'},
                                     label="the previous user's sample tube on the measuring head (150 uL of water)",
                                     masses={'water': 1.5e-7 * S.density('water')})
        self._loaded = c.id
        self.note(container=c.id, registered='default', default=True)

    def _head(self):
        return self.ev('head.position').get('head.position')

    def _volume(self):
        """The installed head's sample volume (the method's 50 or 150 uL; the default head A0840-2 takes 150 uL)."""
        meth = getattr(self.host, 'method', None) or {}          # read only: the runtime has no slot for the configured head volume
        return float(meth.get('sample_volume_m3') or 1.5e-7)

    def check_place(self, c, slot):
        super().check_place(c, slot)
        if self._head() == 'measuring':
            raise WorldError('HEAD_DOWN', 'the measuring head of %s sits in the cooling cavity: the tube goes onto the thermistor with the '
                             'head lifted out (%s 7.6.1).' % (self.iid, OSMO_MAN), 'raise it first: `chemlab call %s head.position --position raised`.' % self.iid)
        if c.id in self._used:
            raise WorldError('TUBE_USED', '%s has already been measured: sample tubes should not be reused (%s 7.9).' % (c.id, OSMO_MAN),
                             'use a fresh tube from props_drawer (osmo_tube_*).')
        liquid = c.phases()[0]
        if not liquid:
            raise WorldError('EMPTY', '%s holds no liquid.' % c.id)
        tot = sum(liquid.values())
        if liquid.get('water', 0.0) < 0.5 * tot:
            raise WorldError('NOT_AQUEOUS', 'the osmometer is only suitable for aqueous solutions (%s 7.9).' % OSMO_MAN)
        want = self._volume()
        vol = _liquid_volume_m3(liquid)
        if abs(vol - want) > OSMO_VOLUME_TOL * want:
            raise WorldError('WRONG_VOLUME', '%s holds %.0f uL; the installed head takes exactly %.0f uL (the thermistor and the stirring wire '
                             'must dip in to the same depth as in the calibration, %s 7.1 / 7.6.1).' % (c.id, vol * 1e9, want * 1e9, OSMO_MAN),
                             'pipette exactly %.0f uL into a fresh tube.' % (want * 1e9))
        if self.ev('sample.loaded').get('sample.loaded'):
            raise WorldError('OCCUPIED', 'the runtime still holds the previous sample.', 'take the previous tube off first.')

    def check_remove(self, c, slot):
        ev = self.ev('head.position', 'sample.thawed', 'acquisition.phase')
        if ev.get('head.position') == 'measuring':
            raise WorldError('HEAD_DOWN', 'the tube is inside the cooling cavity under the measuring head.',
                             'raise the head first: `chemlab call %s head.position --position raised`.' % self.iid)
        if not ev.get('sample.thawed') and c.id == self._loaded:
            raise WorldError('FROZEN', 'the sample in %s is still frozen to the thermistor: taking the tube off now can damage the thermistor '
                             'or the stirring wire (%s 7.7.1).' % (c.id, OSMO_MAN), 'wait for "next sample" (the sample thaws), then take it off.')

    def check_fill(self, c, slot):
        raise WorldError('NO_ACCESS', 'the tube on the measuring head is not filled in place.', 'fill a fresh tube, then put it on.')

    def check_reach(self, c, slot, verb):
        raise WorldError('NO_ACCESS', 'the tube sits on the thermistor of the measuring head.', 'take it off first.')

    def sample_args(self, c):
        """(evaluator sample.load arguments, truth note) of the liquid in tube c."""
        liquid = c.phases()[0]
        col = colligative(liquid)
        water = liquid.get('water', 0.0)
        vol = self._volume()
        solutes = {s: m for s, m in col['molality'].items()}
        lib = _json(OSMO_LIB_REL)['substances']
        comps, ok = [], bool(solutes)
        for s, m in solutes.items():
            hw = HW_IDS.get(s)
            rows = (lib.get(hw) or {}).get('rows') or []
            if not hw or not rows or m < 1e-5 or m > 0.8 * rows[-1]['molality_mol_kg']:
                ok = False
                break
            comps.append({'substance_id': hw, 'molality_mol_kg': m})
        base = dict(sample_id=self.sample_id(c), volume_m3=vol, water_mass_kg=min(2e-4, max(1e-5, water)),
                    initial_temperature_k=min(308.15, max(283.15, float(c.temperature_K))), accept_temperature_transfer=True)
        if ok:
            args = dict(base, kind='solution', components=comps, reference_osmolality_mol_kg=0.0)
        else:
            args = dict(base, kind='reference', components=[], reference_osmolality_mol_kg=min(2.0, col['osmolality_mol_kg']))
        return args, col

    def on_place(self, c, slot):
        args, col = self.sample_args(c)
        r = self.ev_invoke('sample.load', args)
        ok = r.get('status') == 'succeeded'
        self._loaded = c.id if ok else None
        self.note(container=c.id, registered=args['sample_id'] if ok else None, args=args, osmolality_truth=col['osmolality_mol_kg'],
                  aw_truth=col['aw'], sources=col['sources'], error=None if ok else (r.get('error') or {}))
        self.registered(c, args['sample_id'] if ok else None)
        if not ok:
            return 'the osmometer did not take the tube: %s' % ((r.get('error') or {}).get('code'))
        return 'the tube sits on the thermistor of the measuring head (set the head into the cooling cavity to measure)'

    def on_remove(self, c, slot):
        if c.id != self._loaded:
            return
        r = self.ev_invoke('sample.unload', {})
        self.note(container=c.id, unloaded=r.get('status'), error=(r.get('error') or {}).get('code'))
        if self._ran:
            self._used.add(c.id)
        self._loaded = None
        self._ran = False

    _ran = False

    def after_invoke(self, cap, args, response):
        if cap == 'acquisition.start' and response.get('status') in ('succeeded', 'accepted'):
            self._pending = True
            self._ran = True

    def post_step(self, dt):
        if not getattr(self, '_pending', None):
            return
        ev = self.ev('acquisition.phase', 'acquisition.purpose', 'freezing.temperature_k', 'osmolality.mol_kg', 'sample.identity')
        ph = ev.get('acquisition.phase')
        if ph in ('succeeded', 'failed', 'cancelled'):
            self.note(measured=ev.get('acquisition.purpose'), phase=ph, container=self._loaded, sample=ev.get('sample.identity'),
                      freezing_k=_f(ev.get('freezing.temperature_k')), osmolality_mol_kg=_f(ev.get('osmolality.mol_kg')),
                      truth=next((n.get('osmolality_truth') for n in reversed(self.notes) if n.get('container') == self._loaded
                                  and 'osmolality_truth' in n), None))
            self._pending = None

    def active(self):
        return self.ev('acquisition.phase').get('acquisition.phase') == 'running'

    def measurements(self):
        return [dict(n) for n in self.notes if 'measured' in n]


# ======================================================================== Rigaku XtaLAB Synergy-R single-crystal diffractometer
XTAL = 'rigaku_xtalabsynergy'
XTAL_IDS = {'sodium_chloride': 'nacl', 'potassium_chloride': 'kcl', 'urea': 'urea', 'glycine': 'glycine', 'sucrose': 'sucrose', 'glucose': 'glucose',
            'benzoic_acid': 'benzoic_acid', 'naphthalene': 'naphthalene', 'succinic_acid': 'succinic_acid', 'salicylic_acid': 'salicylic_acid',
            'aspirin': 'aspirin', 'acetanilide': 'acetanilide', 'ferrocene': 'ferrocene', 'copper_sulfate_pentahydrate': 'cuso4_5h2o',
            'calcium_sulfate_dihydrate': 'gypsum', 'potassium_dihydrogen_phosphate': 'kdp', 'sodium_nitrate': 'nano3', 'magnesium_oxide': 'mgo',
            'zinc_oxide': 'zno', 'calcium_carbonate': 'calcite', 'silicon': 'si', 'iodine': 'iodine', 'citric_acid': 'citric_acid',
            'oxalic_acid': 'oxalic_acid_dihydrate'}
XTAL_EDGE_M = 50e-6               # = particles.CRYSTAL_M: lab crystals from a crystallization are tens to hundreds of um (assumption, stated there)
XTAL_MOSAIC_RAD = 0.3 * math.pi / 180   # assumption: 0.3 deg mosaic spread of a good crystal grown from solution
XTAL_PURE = 0.90                  # rule (assumption): the main solid species >= 90 % of the solid -> a single crystal can be picked;
XTAL_SPLIT = 0.70                 # 70-90 % -> the best crystal found is split (intergrown), below 70 % polycrystalline aggregates only


class XtalabBridge(Bridge):
    """A container of crystals under the stereo microscope next to the diffractometer: the operator picks one crystal with a loop
    (the runtime's evaluator ``sample.provide`` of the compound's COD structure; it then lies on the bench, and the agent mounts
    it with ``crystal.mount``).  Crystal size and quality are a stated rule (see XTAL_* constants): edge 50 um (particles.CRYSTAL_M)
    x (1, 0.8, 0.6), mosaic 0.3 deg; purity of the solid >= 90 % single, 70-90 % split, below polycrystalline.  The crystal's mass
    leaves the ledger.  The crystallised form of a world substance is the library's (oxalic acid from water = the dihydrate)."""
    slots = {'microscope': {'fits': None,
                            'about': 'stage of the stereo microscope beside the diffractometer: set an open container of crystalline solid here and '
                                     'a crystal is picked with a loop (it lies on the bench as a sample id; mount it with `chemlab call %s crystal.mount '
                                     '--sample_id ID` with the left door open and the goniometer at the mount position)' % 'rigaku_xtalabsynergy'}}
    PASSIVE_SLOTS = ('microscope',)

    def check_place(self, c, slot):
        _need_open(c, self.iid, 'a crystal')

    def on_place(self, c, slot):
        liquid, solid, _ = c.phases()
        if not solid:
            self.note(container=c.id, registered=None, why='no solid')
            return 'no crystals in %s: nothing to pick' % c.id
        main = max(solid, key=solid.get)
        purity = solid[main] / sum(solid.values())
        lib_id = XTAL_IDS.get(main)
        if lib_id is None:
            self.note(container=c.id, registered=None, main=main, why='no structure of this compound in the diffractometer library')
            return 'no crystal picked from %s that this diffractometer simulation can measure' % c.id
        defect = 'none' if purity >= XTAL_PURE else 'split' if purity >= XTAL_SPLIT else 'polycrystalline'
        n = self.versions.get(c.id, 0) + 1
        self.versions[c.id] = n
        sid = '%s_xtal_%d' % (c.id, n)
        R = self.world.rng
        e = XTAL_EDGE_M * R.uniform(0.8, 1.6)
        size = [e, 0.8 * e, 0.6 * e]
        args = {'sample_id': sid, 'substance_id': lib_id, 'size_m': size, 'mosaicity_rad': XTAL_MOSAIC_RAD, 'seed': R.randint(1, 2 ** 30),
                'defect': defect}
        r = self.ev_invoke('sample.provide', args)
        ok = r.get('status') == 'succeeded'
        if ok:
            rho = S.density(main) or 1300.0
            c.take_mass(main, min(solid[main], size[0] * size[1] * size[2] * rho))
        self.note(container=c.id, registered=sid if ok else None, main=main, library_id=lib_id, purity=purity, args=args,
                  error=None if ok else (r.get('error') or {}))
        self.registered(c, sid if ok else None)
        if not ok:
            return 'no crystal picked: %s' % ((r.get('error') or {}).get('code'))
        return 'picked a crystal from %s onto a loop: it lies on the bench as sample %s (`chemlab call %s crystal.mount --sample_id %s`)' % (
            c.id, sid, self.iid, sid)

    def crystals(self):
        return [dict(n) for n in self.notes if n.get('registered')]


# ======================================================================== IKA C 6000 isoperibol oxygen bomb calorimeter
C6000 = 'ika_c6000'
C6000_RFID = 'C6012-0001'         # the lab's C 6012 decomposition vessel (default lab: registered, on the bench)
C6000_MASS_KG = (1e-6, 5e-3)      # C 6000 operating instructions 11.5: 0.001 g to 5 g of sample
C6000_LIB_IDS = {'benzoic_acid', 'acetanilide', 'sucrose', 'naphthalene', 'salicylic_acid', 'urea', 'glycine', 'biphenyl', 'succinic_acid',
                 'anthracene', 'palmitic_acid', 'phenol', 'glycerol', 'methyl_benzoate', 'acetophenone', 'benzyl_alcohol'}   # world ids = library ids
C6000_VESSEL = 'c6000_vessel'     # the vessel as an item: union nut + cover (crucible holder) and the pressure vessel screwed in
C6000_VESSEL_TYPE = 'labware.ika_c6012_decomposition_vessel'
C6000_INERT_OK = True             # water, salts and other non-combustibles stay in the crucible / vessel (they do not burn)


class C6000Bridge(Bridge):
    """The crucible in the crucible holder of the lab's decomposition vessel C 6012 (on the bench while it is prepared): its contents
    become the vessel's sample (``host_prepare_world_sample``, ika_c6000 1.2.2): the combustion-library compounds burn with their
    library gross calorific values (NIST WebBook-derived; benzoic acid with its certified value), the rest of the mass (water, salts)
    does not.  Solids are pressed into a pellet by the lab operator while the vessel is prepared (C 21 pelleting press; manual 6.3:
    burn benzoic acid only pressed).  After the ignition the burnt part leaves the ledger (CO2 and water to the vessel gas and
    washings), the non-combustible residue stays in the crucible."""
    slots = {'crucible': {'fits': ('combustion_crucible',),
                          'about': 'crucible holder of the decomposition vessel C 6012 (%s) on the bench: weigh 0.5-1 g of sample (0.001-5 g, '
                                   'manual 11.5) into an IKA C 710.2 crucible (c6000_crucible_* in props_drawer) on the balance, set the crucible '
                                   'in (the pressure vessel unscrewed: `chemlab robot uncap c6000_vessel`); the lab operator fits the cotton thread and '
                                   'presses solids into a pellet; screw the pressure vessel back on (`recap`).  Then hang '
                                   'the vessel (`load`), create the measurement with the weighed mass (`method name=... mass=...`), start it.  '
                                   'Calibrate with the lab\'s benzoic acid (calorimetry_benzoic_acid, desiccator).  A burnt vessel must be '
                                   'cleaned (`chemlab call ika_c6000 vessel.clean --rfid %s`) before the next sample' % (C6000_RFID, C6000_RFID)}}
    slots = dict(slots, vessel={'fits': ('decomposition_vessel',),
                                'about': 'the C 6010 organizer beside the calorimeter, where the decomposition vessel C 6012 (%s) stands while '
                                         'it is prepared (C 6010 / C 6012 instructions p.14).  The vessel is the union nut with the cover '
                                         '(electrodes, ignition wire, crucible holder) and the pressure vessel screwed into it: unscrewed and '
                                         'lifted off to reach the crucible holder, screwed back on finger-tight before the vessel is hung '
                                         '(C 6000 manual 11.5).  `load` / `unload` hang it in the calorimeter cover and take it off again' % C6000_RFID})
    PASSIVE_SLOTS = ('crucible', 'vessel')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._state = None
        self._crucible = None
        stock_drawer(world, 'crucible')
        if C6000_VESSEL_TYPE in world.catalog() and C6000_VESSEL not in world.containers:
            world.new_container(C6000_VESSEL, C6000_VESSEL_TYPE, {'instrument': iid, 'slot': 'vessel'},
                                label='the decomposition vessel C 6012 (%s): union nut with the cover (electrodes, crucible holder) and the '
                                      'pressure vessel screwed into it' % C6000_RFID)
        v = self._vessel()
        if v and v.get('state') == 'prepared' and v.get('sample') and not self.holding('crucible'):
            self._default_crucible(v['sample'])
        self._state = (v or {}).get('state')

    def _vessel(self):
        return ((self.ev('truth.vessels').get('truth.vessels')) or {}).get(C6000_RFID)

    def _default_crucible(self, s):
        tid = 'labware.ika_c7102_va_crucible'
        if tid not in self.world.catalog() or not S.known(str(s.get('substance_id'))):
            return
        c = self.world.new_container('c6000_crucible_previous', tid, {'instrument': self.iid, 'slot': 'crucible'},
                                     label="the crucible the previous user prepared in the decomposition vessel (a pressed pellet)",
                                     masses={s['substance_id']: float(s['mass_kg'])})
        self._crucible = c.id
        self.note(container=c.id, registered='default', default=True, sample=dict(s))

    def _vessel_item(self):
        c = self.world.containers.get(C6000_VESSEL)
        return c if c is not None and c.location.get('instrument') == self.iid and c.location.get('slot') == 'vessel' else None

    def _need_open(self):
        vc = self._vessel_item()
        if vc is not None and vc.cap == 'on':
            raise WorldError('VESSEL_CLOSED', 'the pressure vessel of %s is screwed into its union nut: the crucible holder is inside the closed '
                             'vessel.' % C6000_VESSEL, 'unscrew the pressure vessel first (`chemlab robot uncap %s`).' % C6000_VESSEL)

    def _vessel_slot(self, c):
        v = self._vessel() or {}
        if c.id == C6000_VESSEL and v.get('location') != 'bench':
            raise WorldError('VESSEL_HUNG', 'the decomposition vessel %s hangs in the calorimeter.' % C6000_RFID,
                             'take it off first (`chemlab run %s unload`).' % self.iid)
        if c.id == C6000_VESSEL and v.get('state') in ('pressurized', 'burned'):
            raise WorldError('VESSEL_PRESSURIZED', 'the decomposition vessel is under pressure: it is opened only after degassing.',
                             'let the measurement end (it degasses the vessel).')

    def check_place(self, c, slot):
        super().check_place(c, slot)
        if slot == 'vessel':
            return
        v = self._vessel() or {}
        if v.get('location') != 'bench':
            raise WorldError('VESSEL_NOT_ON_BENCH', 'the decomposition vessel %s hangs in the calorimeter: the crucible is set into it on the '
                             'bench.' % C6000_RFID, 'take the vessel off first (`chemlab run %s unload`, cover open, degassed).' % self.iid)
        if v.get('state') != 'clean':
            raise WorldError('VESSEL_NOT_CLEAN', 'the decomposition vessel %s is not clean (%s): clean and dry it after each combustion test '
                             '(manual 12.1.1).' % (C6000_RFID, v.get('state')),
                             '`chemlab call %s vessel.clean --rfid %s` (after taking the old crucible out).' % (self.iid, C6000_RFID))
        self._need_open()
        mass = sum(c.masses.values())
        if not C6000_MASS_KG[0] <= mass <= C6000_MASS_KG[1]:
            raise WorldError('SAMPLE_MASS', '%s holds %s: the C 6000 burns 0.001-5 g of sample (manual 11.5).' % (
                c.id, NW.said('%.4g g' % (mass * 1e3), 'more or less than that')))

    def check_remove(self, c, slot):
        if slot == 'vessel':
            return self._vessel_slot(c)
        v = self._vessel() or {}
        if v.get('location') != 'bench':
            raise WorldError('VESSEL_HUNG', 'the crucible is inside the closed decomposition vessel, which hangs in the calorimeter.',
                             'take the vessel off first (`chemlab run %s unload`).' % self.iid)
        if v.get('state') in ('pressurized', 'burned'):
            raise WorldError('VESSEL_PRESSURIZED', 'the decomposition vessel is under pressure: it is opened only after degassing.',
                             'let the measurement end (it degasses the vessel).')
        self._need_open()

    def check_fill(self, c, slot):
        raise WorldError('NO_ACCESS', 'the crucible sits in the vessel\'s crucible holder.', 'take it out, fill it on the balance, set it back.')

    def check_reach(self, c, slot, verb):
        if slot == 'vessel':
            return self._vessel_slot(c)
        raise WorldError('NO_ACCESS', 'the crucible sits in the vessel\'s crucible holder.', 'take it out first.')

    def before_invoke(self, cap, args):
        vc = self._vessel_item()
        if cap == 'vessel.hang' and vc is not None and vc.cap == 'off':
            from ..generic import CmdError
            raise CmdError('refused', 'VESSEL_OPEN', 'the pressure vessel of %s is not screwed into its union nut: an open decomposition vessel '
                           'cannot be hung and filled with oxygen.' % C6000_VESSEL, side_effects='none (nothing was sent)')

    def composition(self, c):
        comps = [{'substance_id': sid, 'mass_kg': kg} for sid, kg in sorted(c.masses.items(), key=lambda kv: -kv[1])
                 if sid in C6000_LIB_IDS and kg > 0]
        other = sorted(sid for sid in c.masses if sid not in C6000_LIB_IDS)
        return comps, other

    def on_place(self, c, slot):
        comps, other = self.composition(c)
        mass = sum(c.masses.values())
        liquid, solid, _ = c.phases()
        form = 'liquid' if sum(liquid.values()) > sum(solid.values()) else 'pellet'
        try:
            out = self.host_call('host_prepare_world_sample', rfid=C6000_RFID, components=comps, mass_kg=mass, form=form,
                                 label=c.id, evidence='world ledger: crucible %s' % c.id)
            ok, err = True, None
        except Exception as exc:                                             # noqa: BLE001 - the runtime's refusal
            ok, err, out = False, str(exc), None
        from ..hosts import import_runtime
        lib = import_runtime('asset_runtime.ika_c6000')._lib()['by_id']
        truth_j = sum(lib[x['substance_id']]['gross_calorific_value_J_g'] * 1000.0 * x['mass_kg'] for x in comps)
        self._crucible = c.id if ok else None
        self.note(container=c.id, registered=c.id if ok else None, components=comps, not_combustible=other, mass_kg=mass, form=form,
                  energy_truth_j=truth_j, error=err)
        if not ok:
            return 'the vessel could not be prepared: %s' % NW.why(err)
        return 'crucible %s set into the decomposition vessel %s (cotton thread fitted by the operator; screw the pressure vessel back on, then hang it with `chemlab run ' \
               '%s load`)' % (c.id, C6000_RFID, self.iid)

    def on_remove(self, c, slot):
        v = self._vessel() or {}
        if v.get('state') == 'prepared' and c.id == self._crucible:          # taken out before a test: the vessel is un-prepared
            r = self.ev_invoke('vessel.clean', {'rfid': C6000_RFID})
            self.note(container=c.id, unprepared=r.get('status'), error=(r.get('error') or {}).get('code'))
        self._crucible = None

    def post_step(self, dt):
        v = self._vessel() or {}
        st = v.get('state')
        if st != self._state and st in ('burned', 'burned_degassed') and self._state not in ('burned', 'burned_degassed'):
            c = self.world.containers.get(self._crucible or '')
            frac = v.get('burned_fraction')
            frac = 0.0 if frac is None else float(frac)
            gone = {}
            if c is not None:
                comps, other = self.composition(c)
                for x in comps:
                    kg = c.masses.get(x['substance_id'], 0.0) * frac
                    c.add(x['substance_id'], -kg)
                    gone[x['substance_id']] = kg
                w = c.masses.get('water', 0.0)                            # the sample's water ends in the vessel (washings)
                if w > 0:
                    c.add('water', -w)
                    gone['water'] = w
            self.note(burned=self._crucible, burned_fraction=frac, consumed_kg=gone, residue=v.get('residue'))
        self._state = st

    def burns(self):
        return [dict(n) for n in self.notes if 'burned' in n]

    def after_invoke(self, cap, args, response):
        if cap == 'measurement.start' and response.get('status') in ('succeeded', 'accepted'):
            self.note(started=(args or {}).get('measurement_id'), container=self._crucible)

    def records(self):
        """[{'measurement_id', 'container' (the crucible in the vessel when it started), 't', 'record' (the runtime's measurement.result,
        evaluator)}] of the measurements started in this lab, oldest first."""
        out = []
        for n in self.notes:
            if 'started' not in n:
                continue
            r = self.ev_invoke('measurement.result', {'measurement_id': n['started']})
            out.append(dict(measurement_id=n['started'], container=n.get('container'), t=n['t'], record=r.get('result') or {}))
        return out


# ======================================================================== viscosity and surface tension of world liquids
# Viscosity (MCR 503):
#   * water and water + glycerol: Cheng, N.-S., "Formula for the viscosity of a glycerol-water mixture", Ind. Eng. Chem. Res. 47 (2008)
#     3285-3288 (doi 10.1021/ie071349z): mu_w = 1.790 exp[(-1230 - t) t / (36100 + 360 t)], mu_g = 12100 exp[(-1233 + t) t / (9900 + 70 t)]
#     (mPa s, t in C), mu = mu_w^alpha mu_g^(1 - alpha), alpha = 1 - C + a b C (1 - C) / (a C + b (1 - C)), a = 0.705 - 0.0017 t,
#     b = (4.9 + 0.036 t) a^2.5, C the glycerol mass fraction (0-100 C);
#   * a pure organic liquid: the MCR 503 library's literature point (PubChem / HSDB, at its reference temperature; the runtime uses it
#     within 1 K of that temperature);
#   * a mixture of organic liquids that all have library points at the same temperature: the ideal (Arrhenius / Kendall-Monroe,
#     Grunberg-Nissan with G12 = 0) rule ln eta = sum x_i ln eta_i (stated; real mixtures deviate by up to tens of per cent);
#   * anything else (dissolved solids, other aqueous solutions): no data - the rheometer simulation does not take it (noted).
# Surface tension (Sigma 700):
#   * water: IAPWS R1-76(2014) gamma = 235.8 (1 - T/647.096)^1.256 [1 - 0.625 (1 - T/647.096)] mN/m, as a chord over T +- 10 K;
#   * a pure organic liquid: the Sigma 700 library's Jasper (1972) line gamma = a - b (t / C), within its range;
#   * mixtures: the ideal mole-fraction average of the components' lines (stated; aqueous-organic mixtures lie well below it).
MCR_LIB_REL = 'assets/expansion_batch04/t1_thermal/antonpaar_mcr503/rheology_library.json'
SIGMA_LIB_REL = 'assets/expansion_batch03/t4_measure/biolin_sigma700/surface_library.json'


def cheng_viscosity(t_c, c_glycerol):
    """mPa s of water + glycerol at t_c (C), glycerol mass fraction c (Cheng 2008)."""
    mw = 1.790 * math.exp((-1230.0 - t_c) * t_c / (36100.0 + 360.0 * t_c))
    mg = 12100.0 * math.exp((-1233.0 + t_c) * t_c / (9900.0 + 70.0 * t_c))
    a = 0.705 - 0.0017 * t_c
    b = (4.9 + 0.036 * t_c) * a ** 2.5
    c = min(1.0, max(0.0, c_glycerol))
    alpha = 1.0 - c + (a * b * c * (1 - c)) / (a * c + b * (1 - c)) if 0 < c < 1 else (1.0 - c)
    return mw ** alpha * mg ** (1 - alpha)


def _mcr_lib():
    return {x['id']: x for x in _json(MCR_LIB_REL)['templates']}


def viscosity_points(liquid):
    """([(T_K, eta_Pa_s)], rule, sources) of a liquid {sid: kg}, or (None, why, [])."""
    tot = sum(liquid.values())
    if tot <= 0:
        return None, 'empty', []
    if set(liquid) <= {'water', 'glycerol'}:
        cg = liquid.get('glycerol', 0.0) / tot
        pts = [(T, cheng_viscosity(T - 273.15, cg) * 1e-3) for T in [278.15 + 5.0 * k for k in range(15)]]
        return pts, 'Cheng 2008 (water + glycerol, mass fraction %.4f)' % cg, ['doi 10.1021/ie071349z']
    lib = _mcr_lib()
    if not all(s in lib for s in liquid):
        return None, 'no viscosity data for %s' % ', '.join(NW.said(sorted(s for s in liquid if s not in lib), 'this liquid')), []
    temps = {lib[s]['reference_temperature_K'] for s in liquid}
    if len(temps) != 1:
        return None, 'library points at different temperatures', []
    T = temps.pop()
    n = {s: kg / S.molar_mass(s) for s, kg in liquid.items()}
    nt = sum(n.values())
    ln_eta = sum(n[s] / nt * math.log(lib[s]['viscosity_Pa_s']) for s in liquid)
    rule = 'library point' if len(liquid) == 1 else 'ideal ln-mole-fraction mixing (Grunberg-Nissan G12 = 0)'
    return [(T, math.exp(ln_eta))], rule, [lib[s]['source'].get('url') if isinstance(lib[s].get('source'), dict) else str(lib[s].get('source'))
                                           for s in liquid]


def iapws_water_tension(T):
    tau = 1.0 - T / 647.096
    return 235.8e-3 * tau ** 1.256 * (1.0 - 0.625 * tau)


def tension_model(liquid, T):
    """({'a_n_m', 'b_n_m_k', 'temperature_min_k', 'temperature_max_k'}, rule) of a liquid {sid: kg} around T, or (None, why)."""
    lib = _json(SIGMA_LIB_REL)['substances']
    lines = {}
    for s in liquid:
        if s == 'water':
            lo, hi = max(273.15, T - 10.0), min(373.15, T + 10.0)
            g_lo, g_hi = iapws_water_tension(lo), iapws_water_tension(hi)
            b = (g_lo - g_hi) / (hi - lo)
            lines[s] = (g_lo + b * (lo - 273.15), b, lo, hi)
            continue
        cas = (S.table().get(s) or {}).get('cas')
        rec = lib.get('cas_' + str(cas).replace('-', '_')) if cas else None
        if not rec or rec.get('kind') != 'pure':
            return None, 'no surface tension data for %s' % NW.said(s, 'this liquid')
        v = rec['values']
        lines[s] = (v['a_mn_m'] * 1e-3, v['b_mn_m_k'] * 1e-3, v['temperature_min_k'], v['temperature_max_k'])
    n = {s: kg / S.molar_mass(s) for s, kg in liquid.items()}
    nt = sum(n.values())
    a = sum(n[s] / nt * lines[s][0] for s in liquid)
    b = sum(n[s] / nt * lines[s][1] for s in liquid)
    lo = max(lines[s][2] for s in liquid)
    hi = min(lines[s][3] for s in liquid)
    if lo > hi:
        return None, 'no common temperature range'
    rule = 'IAPWS R1-76(2014) chord' if set(liquid) == {'water'} else 'Jasper 1972 line' if len(liquid) == 1 else 'ideal mole-fraction average'
    return {'a_n_m': a, 'b_n_m_k': b, 'temperature_min_k': lo, 'temperature_max_k': hi}, rule


# ======================================================================== Anton Paar MCR 503 rheometer (PP25)
MCR = 'antonpaar_mcr503'
MCR_PLATE_ID = 'mcr_plate'
MCR_R = 0.0125                    # the PP25 measuring system (geometry.configure contract example: radius 12.5 mm)
MCR_LOAD_GAP = 0.0799             # the runtime's loading position: the head at its top (80 mm), the sample.load rule
MCR_WIPE_SHARE = 0.10             # stated rule: when less than 10 % of the loaded sample is left on the plate the operator wipes the rest off
MCR_WIPE_S = 30.0                 # `robot wipe mcr_plate`, both plates wiped with a lint-free tissue (assumption: 30 s)


class Mcr503Bridge(Bridge):
    """The lower plate of the PP25 measuring system (``mcr_plate``, part of the instrument): with the head at the loading position the
    robot pipettes the liquid onto it; the plate's liquid becomes the runtime's world sample (``host_load_world_sample``, mcr503 1.3.1,
    viscosity from ``viscosity_points``); moving the head down to the measuring gap squeezes out the excess, which the lab operator
    trims off (``host_trim_world_sample``; the trimmed liquid leaves the ledger).  The sample is removed by pipetting it off with the
    head up (the operator wipes the plates once less than 10 % is left)."""
    slots = {'plate': {'fits': ('instrument_sample_space',),
                       'about': 'lower plate of the PP25 measuring system (sample space %s): with the measuring head at the loading position '
                                '(`move 80mm --wait`) pipette a little more liquid than the gap holds (PP25 at 1 mm: 0.49 mL) onto the clean '
                                'plate, then `move 1mm --wait` (the excess squeezed out is trimmed off by the lab operator), set the '
                                'temperature, wait for it, measure; remove the sample with the head up: wipe the plates (`chemlab robot wipe %s`) or pipette it off' % (MCR_PLATE_ID, MCR_PLATE_ID)}}
    PASSIVE_SLOTS = ('plate',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._phase = None
        self._loaded = None
        self.plate = _internal(world, MCR_PLATE_ID, iid, 'plate', 'lower plate of the MCR 503 PP25 measuring system', 3e-6,
                               'lower measuring plate of the rheometer (PP25)')
        ev = self.ev('sample.present', 'truth.mass_kg')
        if ev.get('sample.present') and not self.plate.masses and _f(ev.get('truth.mass_kg')):   # the default lab's water on the plate
            self.plate.add('water', _f(ev['truth.mass_kg']))
            self._loaded = {'volume_m3': _f(ev['truth.mass_kg']) / 997.0, 'default': True}

    def _gap(self):
        return _f(self.ev('geometry.gap_m').get('geometry.gap_m')) or 0.0

    def check_place(self, c, slot):
        raise WorldError('DOES_NOT_FIT', 'the plate of %s is part of the instrument: the sample is pipetted onto it.' % self.iid,
                         '`chemlab robot pipette --from CONTAINER --to %s --volume 0.6mL` (head at the loading position).' % MCR_PLATE_ID)

    def check_reach(self, c, slot, verb):
        ev = self.ev('geometry.gap_m', 'geometry.moving', 'acquisition.phase')
        if ev.get('acquisition.phase') == 'running':
            raise WorldError('BUSY', 'a measurement is running on %s.' % self.iid, 'wait for it to end.')
        if ev.get('geometry.moving') or (_f(ev.get('geometry.gap_m')) or 0.0) < MCR_LOAD_GAP:
            raise WorldError('HEAD_DOWN', 'the measuring head of %s is not at the loading position: the plate cannot be reached.' % self.iid,
                             'raise it first: `chemlab run %s move 80mm --wait`.' % self.iid)

    def check_fill(self, c, slot):
        self.check_reach(c, slot, 'pipette')

    def wipe(self, why):
        """Both plates wiped clean (a 0.5 mL film, 0.9 mm deep on the 25 mm plate, is wiped off, not
        pipetted); the runtime's sample goes with it."""
        gone = _empty_into_waste(self.plate)
        r = self.ev_invoke('sample.remove', {}) if self.ev('sample.present').get('sample.present') else {}
        self.note(wiped=gone, removed_runtime_sample=r.get('status'), why=why)
        self._loaded = None
        return gone

    def _load(self, why):
        liquid = self.plate.phases()[0]
        vol = _liquid_volume_m3(liquid)
        pts, rule, src = viscosity_points(liquid)
        if self.ev('sample.present').get('sample.present'):
            r = self.ev_invoke('sample.remove', {})
            self.note(removed_runtime_sample=r.get('status'), why=why)
        self._loaded = None
        if pts is None:
            self.note(container=MCR_PLATE_ID, registered=None, why=rule, composition=dict(liquid))
            return 'the rheometer simulation has no viscosity data for this liquid (nothing loaded)'
        mass = sum(liquid.values())
        from . import workup as WU
        cp = WU.heat_capacity(self.plate) / mass if mass > 0 else 4180.0
        try:
            self.host_call('host_load_world_sample', volume_m3=vol, density_kg_m3=mass / vol, heat_capacity_j_kg_k=cp, viscosity_points=pts,
                           label='plate', evidence='%s; %s' % (rule, '; '.join(map(str, src))))
            ok, err = True, None
        except Exception as exc:                                             # noqa: BLE001 - the runtime's refusal
            ok, err = False, str(exc)
        if ok:
            self._loaded = {'volume_m3': vol, 'points': pts, 'rule': rule}
        self.note(container=MCR_PLATE_ID, registered='plate' if ok else None, composition=dict(liquid), volume_m3=vol, points=pts, rule=rule,
                  error=err)
        return '' if ok else 'the rheometer did not take the sample (%s)' % NW.why(err)

    def on_fill(self, c, slot):
        return self._load('sample added')

    def before_invoke(self, cap, args):
        """The head comes down to the gap: the liquid beyond the gap's volume is squeezed out and trimmed off by the operator."""
        if cap not in ('geometry.set_gap', 'head.move') or not self._loaded or self._loaded.get('default'):
            return
        gap = _f((args or {}).get('gap_m'))
        if gap is None:
            return
        need = math.pi * MCR_R ** 2 * gap
        vol = _liquid_volume_m3(self.plate.phases()[0])
        if vol > need * (1 + 1e-9) and gap < MCR_LOAD_GAP:
            try:
                self.host_call('host_trim_world_sample', volume_m3=need)
            except Exception as exc:                                         # noqa: BLE001
                self.note(trim_refused=str(exc))
                return
            f = 1.0 - need / vol
            gone = {}
            for sid in list(self.plate.masses):
                kg = self.plate.masses[sid] * f
                self.plate.add(sid, -kg)
                gone[sid] = kg
            self._loaded['volume_m3'] = need
            self.note(trimmed_kg=gone, gap_m=gap, volume_m3=need)

    def environment(self, c, slot):
        T = _f(self.ev('truth.temperature_k').get('truth.temperature_k')) or self.world.ambient_K
        return {'temperature_K': T, 'evaporation': 'bridge'}        # between the plates; the runtime holds the volume (no evaporation model)

    def after_invoke(self, cap, args, response):
        if cap == 'acquisition.start' and response.get('status') in ('succeeded', 'accepted'):
            self._pending = True

    def post_step(self, dt):
        ev = self.ev('acquisition.phase', 'truth.viscosity_pa_s', 'sample.present', 'truth.temperature_k')
        ph = ev.get('acquisition.phase')
        if getattr(self, '_pending', None) and ph in ('succeeded', 'failed', 'cancelled'):
            res = self.ev_invoke('acquisition.result', {}).get('result') or {}
            self.note(measured=ph, mean_viscosity_pa_s=res.get('mean_apparent_viscosity_pa_s'), truth_viscosity_pa_s=_f(ev.get('truth.viscosity_pa_s')),
                      temperature_k=_f(ev.get('truth.temperature_k')), composition=dict(self.plate.masses), error=res.get('error_code'))
            self._pending = None
        # pipetted off: once less than MCR_WIPE_SHARE of the loaded sample is left, the operator wipes the plates
        if ev.get('sample.present') and self._loaded and ph != 'running':
            left = _liquid_volume_m3(self.plate.phases()[0])
            if left < MCR_WIPE_SHARE * self._loaded['volume_m3'] and self._gap() >= MCR_LOAD_GAP:
                gone = _empty_into_waste(self.plate)
                r = self.ev_invoke('sample.remove', {})
                self.note(wiped=gone, removed_runtime_sample=r.get('status'))
                self._loaded = None

    def active(self):
        return self.ev('acquisition.phase').get('acquisition.phase') == 'running'

    def measurements(self):
        return [dict(n) for n in self.notes if 'measured' in n]


def _empty_into_waste(c):
    out = dict(c.masses)
    for sid in list(c.masses):
        c.add(sid, -c.masses[sid])
    return out


def mcr_wipe(world, robot, verb, pos, opts):
    """chemlab robot wipe mcr_plate: wipe both measuring plates of the MCR 503 clean with a lint-free tissue (head at the loading
    position, no measurement running, the gripper free).  gold-1 11-07."""
    if len(pos) != 1:
        raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot wipe %s (the measuring head at the loading position).' % MCR_PLATE_ID)
    c = world.container(pos[0])
    b = world.bridges.get(c.location.get('instrument')) if c.location.get('instrument') else None
    if not isinstance(b, Mcr503Bridge):
        raise WorldError('NOT_WIPEABLE', '%s is not a measuring plate that is wiped clean (only the MCR 503 plate, %s).' % (c.id, MCR_PLATE_ID))
    if robot.holding is not None:
        raise WorldError('GRIPPER_FULL', 'the gripper holds %s; the tissue needs it.' % robot.holding, 'place it first.')
    robot._here(c, 'wipe')
    b.check_reach(c, 'plate', 'wipe')
    gone = b.wipe('wiped by the robot')
    robot._spend(MCR_WIPE_S, verb, {'from': c.id, 'wiped_kg': gone})
    return 'wiped both plates of %s clean (%s)' % (b.iid, '%.3f g of liquid on the tissue' % (sum(gone.values()) * 1e3) if gone else 'they were clean')


register_robot_verbs({'wipe': mcr_wipe},
                     help_lines=('  wipe mcr_plate   wipe both measuring plates of the MCR 503 clean with a lint-free tissue (head at the loading '
                                 'position)',))


# ======================================================================== Biolin Scientific Sigma 700 force tensiometer
SIGMA = 'biolin_sigma700'
SIGMA_ACCESS_RAD = 1.5            # the runtime's access rule: door open at least 1.5 rad, stage at home


class Sigma700Bridge(Bridge):
    """The glass sample vessel (Biolin T105, 50 mm) on the sample stage: its liquid becomes the runtime's world sample
    (``host_load_world_sample``, sigma700 1.0.3: surface tension from ``tension_model``, the liquid's density and heat capacity); the
    vessel keeps its contents in the ledger (a Wilhelmy plate measurement does not consume the liquid)."""
    slots = {'stage': {'fits': ('tensiometer_vessel',),
                       'about': 'sample stage under the balance hook: a Biolin glass sample vessel (sigma_vessel_* in props_drawer, 50 mm) with '
                                '1-50 mL of liquid (about 30 mL), door open and the stage at its home position to set it in or take it out; '
                                'close the door, tare the hanging probe in air, then measure (Wilhelmy plate: enter the liquid\'s density for '
                                'the buoyancy correction in the method)'}}
    PASSIVE_SLOTS = ('stage',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._phase = None
        self._loaded = None
        stock_drawer(world, 'sigma_vessel')
        ev = self.ev('sample.present', 'truth.liquid_volume_m3')
        if ev.get('sample.present') and not self.holding('stage'):
            self._default_vessel(_f(ev.get('truth.liquid_volume_m3')) or 3e-5)

    def _default_vessel(self, vol):
        """The default lab's sample in the vessel (all203.json: 30 mL of methanol, cas_67_56_1): in the ledger too."""
        tid = 'labware.biolin_t105_sample_vessel_50mm'
        if tid not in self.world.catalog():
            return
        c = self.world.new_container('sigma_vessel_previous', tid, {'instrument': self.iid, 'slot': 'stage'},
                                     label="the previous user's sample vessel on the stage (methanol, about 30 mL)",
                                     masses={'methanol': vol * S.density('methanol')})
        self._loaded = c.id

    def _access(self):
        ev = self.ev('door.angle_rad', 'stage.position_m', 'acquisition.phase')
        if ev.get('acquisition.phase') == 'running':
            raise WorldError('BUSY', '%s is measuring.' % self.iid, 'wait for the measurement to end.')
        if (_f(ev.get('door.angle_rad')) or 0.0) < SIGMA_ACCESS_RAD or (_f(ev.get('stage.position_m')) or 0.0) > 1e-6:
            raise WorldError('NO_ACCESS', 'the stage of %s is reached with the door open and the stage at home.' % self.iid,
                             'open the door (`chemlab call %s door.set --angle_rad 2.35`) and bring the stage home first.' % self.iid)

    def check_place(self, c, slot):
        super().check_place(c, slot)
        self._access()
        if self.ev('sample.present').get('sample.present'):
            raise WorldError('OCCUPIED', 'a sample is still on the stage of %s.' % self.iid, 'take it out first.')
        vol = _liquid_volume_m3(c.phases()[0])
        if not 1e-6 <= vol <= 5e-5:
            raise WorldError('VOLUME', '%s holds %.3g mL: the vessel takes 1-50 mL on the stage (about 30 mL for a plate measurement).' % (c.id, vol * 1e6))

    def check_remove(self, c, slot):
        self._access()

    def check_fill(self, c, slot):
        raise WorldError('NO_ACCESS', 'the vessel stands on the stage under the probe.', 'take it out to fill it.')

    def check_reach(self, c, slot, verb):
        raise WorldError('NO_ACCESS', 'the vessel stands on the stage under the probe.', 'take it out first.')

    def on_place(self, c, slot):
        liquid = c.phases()[0]
        vol = _liquid_volume_m3(liquid)
        T = min(473.15, max(253.15, float(c.temperature_K)))
        model, rule = tension_model(liquid, T)
        if model is None:
            self.note(container=c.id, registered=None, why=rule)
            return 'the tensiometer simulation has no surface tension data for this liquid (nothing loaded)'
        from . import workup as WU
        mass = sum(liquid.values())
        cp = WU.heat_capacity(c) / max(mass, 1e-12)
        try:
            self.host_call('host_load_world_sample', volume_m3=vol, temperature_k=T, density_kg_m3=mass / vol, heat_capacity_j_kg_k=cp,
                           tension_model=model, label=c.id, evidence=rule)
            ok, err = True, None
        except Exception as exc:                                             # noqa: BLE001
            ok, err = False, str(exc)
        self._loaded = c.id if ok else None
        self.note(container=c.id, registered=c.id if ok else None, model=model, rule=rule, density_kg_m3=mass / vol, error=err)
        return '' if ok else 'the tensiometer did not take the vessel (%s)' % NW.why(err)

    def on_remove(self, c, slot):
        if self.ev('sample.present').get('sample.present'):
            r = self.ev_invoke('sample.remove', {})
            self.note(container=c.id, removed=r.get('status'), error=(r.get('error') or {}).get('code'))
        self._loaded = None

    def environment(self, c, slot):
        T = _f(self.ev('truth.temperature_k').get('truth.temperature_k')) or self.world.ambient_K
        return {'temperature_K': T, 'evaporation': 'bridge'}        # the runtime keeps the volume (no evaporation model in the vessel)

    def after_invoke(self, cap, args, response):
        if cap == 'acquisition.start' and response.get('status') in ('succeeded', 'accepted'):
            self._pending = self._loaded or True

    def post_step(self, dt):
        if not getattr(self, '_pending', None):
            return
        ev = self.ev('acquisition.phase', 'truth.surface_tension_n_m', 'truth.temperature_k')
        ph = ev.get('acquisition.phase')
        if ph in ('succeeded', 'failed', 'cancelled'):
            res = self.ev_invoke('acquisition.result', {}).get('result') or {}
            self.note(measured=ph, tension_n_m=res.get('tension_n_m'), truth_tension_n_m=_f(ev.get('truth.surface_tension_n_m')),
                      temperature_k=_f(ev.get('truth.temperature_k')), container=self._loaded, error=res.get('error_code'))
            self._pending = None

    def active(self):
        return self.ev('acquisition.phase').get('acquisition.phase') == 'running'

    def measurements(self):
        return [dict(n) for n in self.notes if 'measured' in n]



# ======================================================================== AQUALAB 4TE water activity meter (chilled-mirror dew point)
AQ = 'aqualab_4te'
AQ_MAN = 'AQUALAB 4 manual 18280-6'
AQ_LID_OPEN = 1.4                 # the runtime's loading rule (sample.configure / host_load_world_sample: lid angle >= 1.4 rad)
AQ_HALF_FULL_M3 = 7e-6            # "Do not fill the sample cup more than half full" (manual p.3, 2b) of the 14 mL cup (p.20)
AQ_VOLATILE_SHARE = 0.01          # manual p.4 / 3.3.3: volatiles such as ethanol or propylene glycol interfere "typically >1 %"
AQ_VOLATILE_BP_K = 473.15         # assumption: an organic component boiling below 200 C counts as such a volatile (ethanol 78 C,
                                  # propylene glycol 188 C; glycerol 290 C does not)
AQ_T_SPAN = (288.15, 323.15)      # assumption: the aw of an aqueous solution is taken as independent of temperature over the 4TE's
                                  # 15-50 C (manual 2.2.2) - the colligative data are at 298.15 K (stated in the colligative block)


class AquaLabBridge(Bridge):
    """The disposable sample cup in the sample chamber (manual p.3-4, 2.2 / 2.3): the cup's contents become the runtime's world sample
    (``host_load_world_sample``, aqualab_4te 1.3.4) with the water activity of its aqueous phase from ``colligative`` (a saturated
    solution over excess salt reads the saturated solution's aw); the cup keeps its contents in the ledger (the headspace takes
    micrograms of water).  Volatile organics above 1 % set the runtime's volatile interference (its stated +0.005 aw)."""
    slots = {'chamber': {'fits': ('aw_sample_cup',),
                         'about': 'the sample chamber under the lid (%s p.3-4): an AQUALAB disposable sample cup (aw_cup_* in props_drawer, '
                                  '14 mL) with the sample covering the bottom and no more than half full, cup lid off; move the lever to OPEN '
                                  'and lift the chamber lid to put it in or take it out, then close the lid and set the lever to READ' % AQ_MAN}}
    PASSIVE_SLOTS = ('chamber',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._loaded = None
        stock_drawer(world, 'aw_cup')
        ev = self.ev('sample.loaded', 'sample.retained_kg')
        if ev.get('sample.loaded') and not self.holding('chamber'):
            self._default_cup(_f(ev.get('sample.retained_kg')) or 3e-3)

    def _default_cup(self, mass):
        """The default lab's cup (default_world: sodium chloride record 0 of the AQUALAB library, 3.2091 mol/kg, 3 g): in the ledger too."""
        tid = 'labware.aqualab_disposable_cup'
        if tid not in self.world.catalog():
            return
        m = 3.2091
        w = mass / (1.0 + m * S.molar_mass('sodium_chloride'))
        c = self.world.new_container('aw_cup_previous', tid, {'instrument': self.iid, 'slot': 'chamber'},
                                     label="the previous user's sample cup in the chamber (sodium chloride solution, about 3 g)",
                                     masses={'water': w, 'sodium_chloride': mass - w})
        c.info['dissolved'] = {'sodium_chloride'}
        self._loaded = c.id
        self.note(container=c.id, registered='default', default=True, aw_truth=self.sample_truth(c)[1].get('aw_truth'))

    def _state(self):
        return self.ev('lid.angle_rad', 'latch.angle_rad', 'cycle.phase', 'sample.loaded', 'thermal.sample_k')

    def _access(self):
        ev = self._state()
        if ev.get('cycle.phase') == 'running':
            raise WorldError('BUSY', '%s is reading the sample.' % self.iid, 'wait for the reading to end (or stop it).')
        if (_f(ev.get('lid.angle_rad')) or 0.0) < AQ_LID_OPEN:
            raise WorldError('LID_CLOSED', 'the sample chamber of %s is closed (%s p.7, 2.3 step 4: move the lever to OPEN and lift the '
                             'chamber lid).' % (self.iid, AQ_MAN), 'open it first: the lever to OPEN (`chemlab run %s open latch`), then `chemlab run %s open lid`.' % (self.iid, self.iid))

    def encloses(self, c, slot):
        return (_f(self.ev('lid.angle_rad').get('lid.angle_rad')) or 0.0) < 1e-4

    def check_place(self, c, slot):
        super().check_place(c, slot)
        self._access()
        if self.ev('sample.loaded').get('sample.loaded'):
            raise WorldError('OCCUPIED', 'a sample cup is still in the chamber of %s.' % self.iid, 'take it out first.')
        if c.closure and c.cap == 'on':
            raise WorldError('CUP_LID_ON', 'the sample cup lid must be removed for correct functionality (%s p.7, 2.3 step 5).' % AQ_MAN)
        vol = sum(m / (S.density(s) or 1000.0) for s, m in c.masses.items() if m > 0)
        if vol > AQ_HALF_FULL_M3 * 1.0001:
            raise WorldError('OVERFILLED', '%s holds about %.1f mL: do not fill the sample cup more than half full - overfilled cups can '
                             'contaminate the chamber sensors (%s p.3, 2.2 step 2b; p.7 step 5).' % (c.id, vol * 1e6, AQ_MAN),
                             'take some out (no more than 7 mL in the 14 mL cup).')
        if sum(c.masses.values()) < 1e-5:
            raise WorldError('EMPTY', '%s is (nearly) empty: place the sample in the cup, covering the bottom if possible (%s p.3).' % (c.id, AQ_MAN))

    def check_remove(self, c, slot):
        self._access()

    def check_fill(self, c, slot):
        raise WorldError('NO_ACCESS', 'the sample cup sits in the chamber of %s.' % self.iid,
                         'prepare the cup outside, then put it in (%s p.3, 2.2).' % AQ_MAN)

    def check_reach(self, c, slot, verb):
        raise WorldError('NO_ACCESS', 'the sample cup sits in the chamber of %s.' % self.iid, 'take it out first.')

    def sample_truth(self, c):
        """(host_load_world_sample arguments or None, truth note) of the contents of cup c."""
        from .ledger import is_organic
        liquid = c.phases()[0]
        total = sum(m for m in c.masses.values() if m > 0)
        col = colligative(liquid) if liquid else None
        if col is None:
            return None, {'why': 'no aqueous phase: the simulation has no water activity model for this sample'}
        vol_share = sum(m for s, m in liquid.items() if s != 'water' and is_organic(s) and S.table().get(s, {}).get('phase') == 'liquid'
                        and (S.table()[s].get('boiling_point_K') or 1e9) < AQ_VOLATILE_BP_K)
        volatile = vol_share > AQ_VOLATILE_SHARE * total
        aw = min(1.0, col['aw'])
        args = dict(mass_kg=min(0.02, max(1e-5, total)), water_mass_fraction=min(1.0, c.masses.get('water', 0.0) / total),
                    aw_points=[(AQ_T_SPAN[0], aw), (AQ_T_SPAN[1], aw)], matrix_id='world',
                    initial_temperature_k=min(323.15, max(288.15, float(c.temperature_K))), volatile_interference=volatile,
                    label=c.id, evidence='chemlab colligative model: ' + '; '.join(col['sources'] or ['ideal']))
        return args, {'aw_truth': aw, 'osmolality_truth': col['osmolality_mol_kg'], 'volatile': volatile, 'sources': col['sources']}

    def on_place(self, c, slot):
        args, truth = self.sample_truth(c)
        if args is None:
            self.note(container=c.id, registered=None, **truth)
            return 'the water activity simulation has no model for this sample (nothing loaded)'
        try:
            self.host_call('host_load_world_sample', **args)
            ok, err = True, None
        except Exception as exc:                                             # noqa: BLE001
            ok, err = False, str(exc)
        self._loaded = c.id if ok else None
        self.note(container=c.id, registered=c.id if ok else None, error=err, **truth)
        return '' if ok else 'the water activity meter did not take the cup (%s)' % NW.why(err)

    def on_remove(self, c, slot):
        if self.ev('sample.loaded').get('sample.loaded'):
            r = self.ev_invoke('sample.unload', {})
            self.note(container=c.id, unloaded=r.get('status'), error=(r.get('error') or {}).get('code'))
        self._loaded = None

    def environment(self, c, slot):
        T = _f(self.ev('thermal.sample_k').get('thermal.sample_k')) or self.world.ambient_K
        return {'temperature_K': T, 'evaporation': 'bridge'}        # sealed chamber; the runtime keeps the headspace water

    def after_invoke(self, cap, args, response):
        if cap == 'acquisition.start' and response.get('status') in ('succeeded', 'accepted'):
            self._pending = self._loaded or True

    def post_step(self, dt):
        ev = self.ev('cycle.phase', 'water_activity.indicated', 'thermal.sample_k', 'equilibrium.stable')
        ph = ev.get('cycle.phase')
        if ph == 'running' and not getattr(self, '_pending', None):
            self._pending = self._loaded or True          # a reading started from the panel (the lever to READ starts it, p.7 step 8)
        if not getattr(self, '_pending', None):
            return
        if ph in ('succeeded', 'failed', 'cancelled') or (ph == 'running' and ev.get('equilibrium.stable')):
            truth = next((n.get('aw_truth') for n in reversed(self.notes) if n.get('container') == self._loaded and 'aw_truth' in n), None)
            self.note(measured=ph, container=self._loaded, aw=_f(ev.get('water_activity.indicated')), aw_truth=truth,
                      temperature_k=_f(ev.get('thermal.sample_k')))
            self._pending = None

    def active(self):
        return self.ev('cycle.phase').get('cycle.phase') == 'running'

    def look_extra(self):
        ev = self._state()
        return ['chamber lid %s, lever %s' % ('open' if (_f(ev.get('lid.angle_rad')) or 0) >= AQ_LID_OPEN else 'closed',
                                             'READ' if (_f(ev.get('latch.angle_rad')) or 0) >= 1.4 else 'OPEN')]

    def measurements(self):
        return [dict(n) for n in self.notes if 'measured' in n]



# ======================================================================== Anton Paar Ultrapyc 5000 gas pycnometer
UPYC = 'antonpaar_ultrapyc5000'
UPYC_MAN = 'Ultrapyc 1200e operating manual i15ib010en-b'
UPYC_CELL = 'medium'              # the cell of the lab's sample cells (labware.antonpaar_ultrapyc_cell_medium, 04000-3314-1)
UPYC_BED_POROSITY = 0.40          # fallback (assumption) when the powder book has no packing for a solid: a loose bed of crystals


def skeletal(c):
    """(solid kg, skeletal density kg/m3, bed voids m3, sources) of the solid in container c: skeletal volumes add (each solid's true
    density, substances.density - PubChem / CRC as cited there); the bed's voids from powder.packing of the combined PSD (bulk
    porosity), else UPYC_BED_POROSITY.  None when a solid has no density."""
    from . import powder as W
    liquid = c.phases()[0]
    solids = {s: m for s, m in c.masses.items() if m > 1e-12 and s not in liquid}
    if not solids:
        return None
    vol, src = 0.0, []
    for s, m in solids.items():
        rho = S.density(s)
        if not rho:
            return None
        vol += m / rho
        src.append('%s %.0f kg/m3' % (s, rho))
    mass = sum(solids.values())
    rho = mass / vol
    por = None
    try:
        por = (W.packing(W.combined(c), rho_kg_m3=rho) or {}).get('bulk_porosity')
    except Exception:                                                        # noqa: BLE001 - the stated fallback below
        por = None
    if not isinstance(por, (int, float)) or not 0.05 <= por <= 0.95:
        por = UPYC_BED_POROSITY
    return mass, rho, vol * por / (1.0 - por), src


class UltrapycBridge(Bridge):
    """The sample cell in the cup of the Ultrapyc (the runtime's raised cup): its dry solid becomes the runtime's world sample
    (``host_load_world_sample``, ultrapyc5000 1.2.2: skeletal density of the mixture, bed voids as open pores); the instrument
    measures the volume, the density uses the mass the operator enters (``method mass=``).  The cell keeps its contents."""
    slots = {'cup': {'fits': ('pycnometer_cell',),
                     'about': 'the sample cup of the measuring cell (%s 7.2 / Appendix C): a medium sample cell (pyc_cell_* in props_drawer, '
                              '48.1 cm3) weighed empty, filled with the dry sample (optimally at least 3/4 of the cell) and weighed again; '
                              '`chemlab run %s unload` opens the cell and lifts the cup to put it in or take it out, `load` closes it; '
                              'enter the weighed mass with `method mass=...`' % (UPYC_MAN, UPYC)}}
    PASSIVE_SLOTS = ('cup',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._loaded = None
        self._phase = None
        stock_drawer(world, 'pyc_cell')
        ev = self.ev('sample.loaded', 'sample.true_mass_kg')
        if ev.get('sample.loaded') and not self.holding('cup'):
            self._default_cell(_f(ev.get('sample.true_mass_kg')) or 0.05)

    def _default_cell(self, mass):
        """The default lab's cup (particle_surface world: 50 g of aluminium powder, NIST nominal density): aluminium is not in the
        substance table, so the cell stands in the ledger empty with that label (stated limitation)."""
        tid = 'labware.antonpaar_ultrapyc_cell_medium'
        if tid not in self.world.catalog():
            return
        c = self.world.new_container('pyc_cell_previous', tid, {'instrument': self.iid, 'slot': 'cup'},
                                     label="the previous user's sample cell in the cup (aluminium powder, %.0f g - not in the ledger)" % (mass * 1e3))
        self._loaded = c.id
        self.note(container=c.id, registered='default', default=True)

    def _access(self):
        ev = self.ev('lid.lift_m', 'cup.lift_m', 'acquisition.phase')
        if ev.get('acquisition.phase') == 'running':
            raise WorldError('BUSY', '%s is running.' % self.iid, 'wait for the run to end.')
        if (_f(ev.get('lid.lift_m')) or 0.0) < 0.11 or (_f(ev.get('cup.lift_m')) or 0.0) < 0.10:
            raise WorldError('NO_ACCESS', 'the cell of %s is closed: the cup is reached with the lid lifted and the cup raised.' % self.iid,
                             '`chemlab run %s unload` (seal and lock rings open, lid up, cup out).' % self.iid)

    def check_place(self, c, slot):
        super().check_place(c, slot)
        self._access()
        if self.ev('sample.loaded').get('sample.loaded'):
            raise WorldError('OCCUPIED', 'a sample cell is still in the cup of %s.' % self.iid, 'take it out first.')
        cell = ((getattr(self.host, 'method', None) or {}).get('cell'))
        if cell != UPYC_CELL:
            raise WorldError('WRONG_CELL', 'the method of %s is set for the %s cell; this is a medium sample cell (%s Appendix C: the cell '
                             'size must match the cell in use).' % (self.iid, cell, UPYC_MAN), '`chemlab run %s method cell=medium`.' % self.iid)
        liquid = c.phases()[0]
        if sum(liquid.values()) > 1e-9:
            raise WorldError('WET', '%s holds liquid: gas pycnometry needs a clean, dry sample (%s Table A-1 note).' % (c.id, UPYC_MAN),
                             'dry the sample first.')
        sk = skeletal(c)
        if sk is None:
            raise WorldError('EMPTY', '%s holds no solid the simulation has a density for.' % c.id)
        mass, rho, voids, _ = sk
        bed = mass / rho + voids
        if bed >= 0.98 * 4.81e-5:
            raise WorldError('OVERFILLED', '%s holds a powder bed of about %.1f cm3: more than the 48.1 cm3 cell.' % (c.id, bed * 1e6))

    def check_remove(self, c, slot):
        self._access()

    def check_fill(self, c, slot):
        raise WorldError('NO_ACCESS', 'the sample cell sits in the cup of %s.' % self.iid, 'take it out to fill it (and weigh it again).')

    def check_reach(self, c, slot, verb):
        raise WorldError('NO_ACCESS', 'the sample cell sits in the cup of %s.' % self.iid, 'take it out first.')

    def on_place(self, c, slot):
        mass, rho, voids, src = skeletal(c)
        try:
            self.host_call('host_load_world_sample', sample_id=c.id, true_mass_kg=mass, density_kg_m3=rho, open_pore_m3=voids,
                           reference_temperature_k=298.15, evidence='chemlab world: skeletal volumes add (%s)' % '; '.join(src))
            ok, err = True, None
        except Exception as exc:                                             # noqa: BLE001
            ok, err = False, str(exc)
        self._loaded = c.id if ok else None
        self.note(container=c.id, registered=c.id if ok else None, mass_truth_kg=mass, density_truth_kg_m3=rho, bed_voids_m3=voids,
                  composition={s: m for s, m in c.masses.items() if m > 0}, error=err)
        return '' if ok else 'the pycnometer did not take the cell (%s)' % NW.why(err)

    def on_remove(self, c, slot):
        if self.ev('sample.loaded').get('sample.loaded'):
            r = self.ev_invoke('sample.unload', {})
            self.note(container=c.id, unloaded=r.get('status'), error=(r.get('error') or {}).get('code'))
        self._loaded = None

    def environment(self, c, slot):
        T = _f(self.ev('thermal.truth_k').get('thermal.truth_k')) or self.world.ambient_K
        return {'temperature_K': T, 'evaporation': 'bridge'}

    def post_step(self, dt):
        ph = self.ev('acquisition.phase').get('acquisition.phase')
        mode = (getattr(self.host, 'method', None) or {}).get('mode')
        if ph == 'running' and self._phase != 'running':
            self._run_mode = mode
        if self._phase == 'running' and ph in ('succeeded', 'failed', 'cancelled') and getattr(self, '_run_mode', None) == 'measure':
            res = self.ev_invoke('process.measure', {}).get('result') or {}
            truth = next((n.get('density_truth_kg_m3') for n in reversed(self.notes) if n.get('container') == self._loaded
                          and 'density_truth_kg_m3' in n), None)
            self.note(measured=ph, container=self._loaded, density_kg_m3=_f(res.get('mean_density_kg_m3')),
                      volume_m3=_f(res.get('mean_volume_m3')), entered_mass_kg=_f(self.ev('sample.entered_mass_kg').get('sample.entered_mass_kg')),
                      density_truth_kg_m3=truth)
        self._phase = ph

    def active(self):
        return self.ev('acquisition.phase').get('acquisition.phase') == 'running'

    def measurements(self):
        return [dict(n) for n in self.notes if 'measured' in n]



# ======================================================================== Hach TL2300 turbidimeter (USEPA 180.1 design)
TL = 'hach_tl2300epa'
TL_MAN = 'TL2300 user manual DOC342.53.80533'
TL_CELL_TYPE = 'labware.hach_tl2300_sample_cell_25mm'
TL_MIN_M3 = 19e-6                 # "25 mm sample cell: 20 mL minimum" (manual, Specifications) less a 5 % filling allowance (stated)
FORMAZIN_STOCK_NTU = 4000.0       # the substance 'formazin' is the 4000 NTU formazin stock suspension (substances.json use_note); formazin
                                  # turbidity is proportional to its concentration on dilution (the primary-standard basis of ISO 7027 /
                                  # EPA 180.1: standards are made by volumetric dilution of the 4000 NTU stock), so NTU = 4000 x volume share


def turbidity(liquid, solids_kg):
    """(NTU or None, why) of a sample: formazin stock share x 4000 NTU; a clear liquid without formazin and without undissolved
    solids is dilution water (0 NTU); other suspended solids have no turbidity model here (None)."""
    if solids_kg > 1e-9:
        return None, 'undissolved solids: the simulation has no turbidity model for suspended particles other than formazin'
    vol = _liquid_volume_m3(liquid)
    if vol <= 0:
        return None, 'no liquid'
    fz = liquid.get('formazin', 0.0) / (S.density('formazin') or 1000.0)
    return min(FORMAZIN_STOCK_NTU, FORMAZIN_STOCK_NTU * fz / vol), 'formazin share of the 4000 NTU stock'


class TL2300Bridge(Bridge):
    """The capped 25 mm sample cell in the cell holder (manual 6: fill to at least 20 mL, cap, wipe and oil the cell, index it):
    a formazin dilution (or clear water) becomes the runtime's world sample (``host_load_world_sample``, tl2300epa 1.3.1: the world's
    NTU, ``turbidity``); the lab's StablCal 20 NTU cell (tl_cell_previous) goes back as the
    runtime's StablCal record (evaluator ``sample.configure`` stablcal_20) so the rapid calibration still works.  The cell keeps its
    contents."""
    slots = {'holder': {'fits': ('vial',),
                        'about': 'the sample cell holder under the lid (%s 6): a Hach 25 mm round sample cell (95 x 25 mm) with at least 20 mL '
                                 'of sample, capped (always cap the sample cell, p.20), outside clean; open the lid to put it in or take it '
                                 'out, close it to measure' % TL_MAN}}
    PASSIVE_SLOTS = ('holder',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._loaded = None
        self._phase = None
        ev = self.ev('sample.loaded', 'standard.loaded')
        if (ev.get('sample.loaded') or ev.get('standard.loaded')) and not self.holding('holder'):
            self._default_cell()

    def _default_cell(self):
        """The default lab's cell: the StablCal 20 NTU sealed standard (runtime record stablcal_20, 20 mL): in the ledger as 20 mL of
        formazin at 20 NTU (stabilized formazin, Hach StablCal)."""
        if TL_CELL_TYPE not in self.world.catalog():
            return
        v = 20e-6
        fz = v * 20.0 / FORMAZIN_STOCK_NTU
        c = self.world.new_container('tl_cell_previous', TL_CELL_TYPE, {'instrument': self.iid, 'slot': 'holder'},
                                     label='StablCal 20 NTU standard in a sample cell (the lab\'s calibration standard)',
                                     masses={'water': (v - fz) * S.density('water'), 'formazin': fz * (S.density('formazin') or 1000.0)}, cap='on')
        c.info['tl_template'] = 'stablcal_20'
        self._loaded = c.id
        self.note(container=c.id, registered='default', default=True, ntu_truth=20.0)

    def _access(self):
        ev = self.ev('lid.angle_rad', 'cycle.phase')
        if ev.get('cycle.phase') == 'running':
            raise WorldError('BUSY', '%s is measuring.' % self.iid, 'wait for the reading (or stop it).')
        if (_f(ev.get('lid.angle_rad')) or 0.0) < 1.4:
            raise WorldError('LID_CLOSED', 'the sample compartment lid of %s is closed.' % self.iid, '`chemlab run %s open lid` first.' % self.iid)

    def encloses(self, c, slot):
        return (_f(self.ev('lid.angle_rad').get('lid.angle_rad')) or 0.0) < 1e-4

    def check_place(self, c, slot):
        super().check_place(c, slot)
        self._access()
        if c.type_id != TL_CELL_TYPE:
            raise WorldError('WRONG_CELL', '%s is not a 25 mm TL23 sample cell (%s: round cells 95 x 25 mm only).' % (c.id, TL_MAN),
                             'pour the sample into a Hach 25 mm sample cell.')
        ev = self.ev('sample.loaded', 'standard.loaded')
        if ev.get('sample.loaded') or ev.get('standard.loaded'):
            raise WorldError('OCCUPIED', 'a cell is still in the holder of %s.' % self.iid, 'take it out first.')
        if c.cap != 'on':
            raise WorldError('UNCAPPED', 'always cap the sample cell to prevent spillage of the sample into the instrument (%s p.20).' % TL_MAN,
                             'cap it first (it must stand: put it down, `chemlab robot recap %s`, pick it up again).' % c.id)
        vol = _liquid_volume_m3(c.phases()[0])
        if vol < TL_MIN_M3:
            raise WorldError('TOO_LITTLE', '%s holds %.1f mL: the 25 mm sample cell needs at least 20 mL (%s, Specifications).' % (c.id, vol * 1e6, TL_MAN),
                             'fill it to at least 20 mL.')

    def check_remove(self, c, slot):
        self._access()

    def check_fill(self, c, slot):
        raise WorldError('NO_ACCESS', 'the cell sits capped in the holder of %s.' % self.iid, 'take it out first.')

    def check_reach(self, c, slot, verb):
        raise WorldError('NO_ACCESS', 'the cell sits capped in the holder of %s.' % self.iid, 'take it out first.')

    def on_place(self, c, slot):
        liquid, solid = c.phases()[0], c.phases()[1]
        ntu, why = turbidity(liquid, sum(solid.values()) if solid else 0.0)
        if c.info.get('tl_template'):
            vol = _liquid_volume_m3(liquid)
            args = dict(substance_id=c.info['tl_template'], volume_m3=min(30e-6, max(20e-6, vol)), mass_kg=sum(c.masses.values()),
                        temperature_k=min(323.15, max(273.15, float(c.temperature_K))), clean_indexed_cell=True, particle_response_gain=1.0,
                        color_absorbance=0.0, bubble_excess_ntu=0.0, bubble_tau_s=30.0)
            r = self.ev_invoke('sample.configure', args)
        elif ntu is None:
            self.note(container=c.id, registered=None, why=why)
            return 'the turbidity simulation has no model for this sample (nothing loaded)'
        else:
            vol = _liquid_volume_m3(liquid)
            args = dict(volume_m3=min(30e-6, max(20e-6, vol)), mass_kg=sum(c.masses.values()),
                        temperature_k=min(343.15, max(273.15, float(c.temperature_K))), ntu=float(ntu), label=c.id,
                        evidence='chemlab world: %s (NTU = 4000 x formazin stock volume share)' % why)
            try:
                self.host_call('host_load_world_sample', **args)
                r = {'status': 'succeeded'}
            except Exception as exc:                                         # noqa: BLE001
                r = {'status': 'rejected', 'error': {'code': str(exc)}}
        ok = r.get('status') == 'succeeded'
        self._loaded = c.id if ok else None
        self.note(container=c.id, registered=c.id if ok else None, args=args, ntu_truth=ntu, why=why,
                  error=None if ok else (r.get('error') or {}).get('code'))
        return '' if ok else 'the turbidimeter did not take the cell (%s)' % ((r.get('error') or {}).get('code'))

    def on_remove(self, c, slot):
        ev = self.ev('sample.loaded', 'standard.loaded')
        cap = 'standard.unload' if ev.get('standard.loaded') else 'sample.unload' if ev.get('sample.loaded') else None
        if cap:
            r = self.ev_invoke(cap, {})
            self.note(container=c.id, unloaded=r.get('status'), error=(r.get('error') or {}).get('code'))
        self._loaded = None

    def post_step(self, dt):
        ev = self.ev('cycle.phase', 'turbidity.indicated_ntu')
        ph = ev.get('cycle.phase')
        if self._phase == 'running' and ph in ('succeeded', 'failed', 'cancelled'):
            truth = next((n.get('ntu_truth') for n in reversed(self.notes) if n.get('container') == self._loaded and 'ntu_truth' in n), None)
            self.note(measured=ph, container=self._loaded, ntu=_f(ev.get('turbidity.indicated_ntu')), ntu_truth=truth)
        self._phase = ph

    def active(self):
        return self.ev('cycle.phase').get('cycle.phase') == 'running'

    def measurements(self):
        return [dict(n) for n in self.notes if 'measured' in n]



# ======================================================================== VELP UDK 159 Kjeldahl distillation and titration unit
UDK = 'velp_udk159'
UDK_MAN = 'VELP UDK 159 instruction manual'
UDK_DISTILLABLE = ('ammonium_chloride', 'ammonia')   # N released by alkaline steam distillation without digestion (ammonium / ammonia);
                                                     # urea, nitrate and organic N need an upstream (Kjeldahl / Devarda) treatment (stated)
UDK_ACIDS = {'sulfuric_acid': ('sodium_sulfate', 2), 'hydrochloric_acid': ('sodium_chloride', 1), 'nitric_acid': ('sodium_nitrate', 1)}
UDK_MAX_M3 = 100e-6               # the runtime's sample-volume limit (digest_volume_m3 <= 100 mL)


def kjeldahl(c):
    """{'n_total_kg', 'n_available_kg', 'acid_eq_mol', 'volume_m3', 'mass_kg'} of the contents of tube c (elements.py for total N)."""
    from . import elements as E
    tot = 0.0
    for sid, kg in c.masses.items():
        if kg > 0:
            try:
                tot += E.element_kg({sid: kg}).get('N', 0.0)
            except Exception:                                                # noqa: BLE001 - a species without a formula: no N counted
                pass
    avail = 0.0
    for sid in UDK_DISTILLABLE:
        kg = c.masses.get(sid, 0.0)
        if kg > 0:
            avail += kg / S.molar_mass(sid) * 0.0140067
    acid = sum(c.masses.get(a, 0.0) / S.molar_mass(a) * k for a, (_, k) in UDK_ACIDS.items())
    acid -= c.masses.get('sodium_hydroxide', 0.0) / S.molar_mass('sodium_hydroxide')
    liquid = c.phases()[0]
    vol = _liquid_volume_m3(liquid)
    return {'n_total_kg': max(tot, avail), 'n_available_kg': avail, 'acid_eq_mol': max(0.0, acid), 'volume_m3': vol,
            'mass_kg': sum(m for m in c.masses.values() if m > 0)}


class UDK159Bridge(Bridge):
    """The Kjeldahl tube (VELP 42 x 300 mm) on the tube holder of the UDK 159: its contents become the runtime's world sample
    (``host_load_world_sample``, udk159 1.2.2: total N by elements, distillable N = ammonium / ammonia, the acids the NaOH must
    neutralise); after a finished analysis the tube holds what the unit added (water, NaOH solution) and the distilled ammonia is
    gone (NH4Cl + NaOH -> NaCl + NH3 + H2O; strong acids neutralised); ``residue.drain`` empties the tube; taking the tube out
    (``host_remove_sample``) readies the unit for the next tube."""
    slots = {'tube': {'fits': ('kjeldahl_tube',),
                      'about': 'the tube holder under the splash head (%s): a VELP Kjeldahl tube 42 x 300 mm (kjeldahl_tube_* in props_drawer) '
                               'with the (digested) sample, at most 100 mL; open the safety door fully and release the lever to put it in or '
                               'take it out, then clamp it (lever) and close the door; after an analysis wait for the cool-down' % UDK_MAN}}
    PASSIVE_SLOTS = ('tube',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._loaded = None
        self._phase = None
        stock_drawer(world, 'kjeldahl_tube')
        if self.ev('sample.configured').get('sample.configured') and not self.holding('tube'):
            self._default_tube()

    def _default_tube(self):
        """The default lab's tube: a digested durum wheat sample of the runtime's library (about 10 mL, 0.1 mol acid equivalents).
        The wheat digest (ammonium sulfate in sulfuric acid) is not representable in the substance table: the tube stands in the
        ledger empty with that label (stated limitation, like the Ultrapyc's aluminium cup)."""
        tid = 'labware.velp_kjeldahl_tube_42x300'
        if tid not in self.world.catalog():
            return
        c = self.world.new_container('kjeldahl_tube_previous', tid, {'instrument': self.iid, 'slot': 'tube'},
                                     label="the previous user's digested durum wheat sample (about 10 mL of digest - not in the ledger)")
        self._loaded = c.id
        self.note(container=c.id, registered='default', default=True)

    def _state(self):
        return self.ev('door.angle_rad', 'tube.clamped_target', 'lever.angle_rad', 'cycle.phase', 'cycle.cooldown_s', 'sample.configured')

    def _access(self, removing=False):
        ev = self._state()
        if ev.get('cycle.phase') == 'running':
            raise WorldError('BUSY', '%s is distilling.' % self.iid, 'wait for the analysis to end.')
        if removing and (_f(ev.get('cycle.cooldown_s')) or 0.0) > 1e-9:
            raise WorldError('HOT', 'the tube of %s is still hot after the analysis (cool-down %.0f s left).' % (self.iid, _f(ev.get('cycle.cooldown_s'))),
                             'wait for the cool-down.')
        if (_f(ev.get('door.angle_rad')) or 0.0) < 1.8 - 1e-6:
            raise WorldError('DOOR_CLOSED', 'the safety door of %s is not fully open.' % self.iid, '`chemlab run %s open door` (and wait a moment).' % self.iid)
        if ev.get('tube.clamped_target') or (_f(ev.get('lever.angle_rad')) or 0.0) > 1e-6:
            raise WorldError('CLAMPED', 'the tube holder of %s is clamped.' % self.iid,
                             'release the lever: `chemlab call %s tube.set_clamped --clamped false`.' % self.iid)

    def encloses(self, c, slot):
        return (_f(self.ev('door.angle_rad').get('door.angle_rad')) or 0.0) < 1e-3      # the closed safety door (a closed distillation system)

    def check_place(self, c, slot):
        super().check_place(c, slot)
        self._access()
        if self.ev('sample.configured').get('sample.configured'):
            raise WorldError('OCCUPIED', 'a tube is still on the holder of %s.' % self.iid, 'take it out first.')
        k = kjeldahl(c)
        if k['volume_m3'] > UDK_MAX_M3:
            raise WorldError('TOO_MUCH', '%s holds %.0f mL: the sample with the water and NaOH the unit adds must fit the tube (at most 100 mL '
                             'of sample here).' % (c.id, k['volume_m3'] * 1e6))
        if k['n_total_kg'] > 0 and not 4e-8 <= k['n_available_kg'] <= 2.2e-4:
            raise WorldError('RANGE', 'the distillable nitrogen in %s is outside the unit\'s 0.04-220 mg N.' % c.id, 'take a smaller or larger sample.')

    def check_remove(self, c, slot):
        self._access(removing=True)

    def check_fill(self, c, slot):
        raise WorldError('NO_ACCESS', 'the tube stands on the holder of %s.' % self.iid, 'take it out to fill it.')

    def check_reach(self, c, slot, verb):
        raise WorldError('NO_ACCESS', 'the tube stands on the holder of %s.' % self.iid, 'take it out first.')

    def on_place(self, c, slot):
        k = kjeldahl(c)
        try:
            self.host_call('host_load_world_sample', nitrogen_total_kg=k['n_total_kg'], nitrogen_available_kg=k['n_available_kg'],
                           sample_mass_kg=min(1.0, k['mass_kg']), digest_volume_m3=min(UDK_MAX_M3, max(1e-6, k['volume_m3'])),
                           digest_acid_equivalents_mol=min(2.0, k['acid_eq_mol']), label=c.id,
                           evidence='chemlab world: N by elements; distillable = ammonium chloride / ammonia')
            ok, err = True, None
        except Exception as exc:                                             # noqa: BLE001
            ok, err = False, str(exc)
        self._loaded = c.id if ok else None
        self.note(container=c.id, registered=c.id if ok else None, n_total_kg=k['n_total_kg'], n_available_kg=k['n_available_kg'],
                  acid_eq_mol=k['acid_eq_mol'], error=err)
        return '' if ok else 'the unit did not take the tube (%s)' % NW.why(err)

    def on_remove(self, c, slot):
        if self.ev('sample.configured').get('sample.configured'):
            try:
                out = self.host_call('host_remove_sample')
                self.note(container=c.id, unloaded='succeeded', n_left_kg=(out or {}).get('nitrogen_left_kg'))
            except Exception as exc:                                         # noqa: BLE001
                self.note(container=c.id, unloaded='rejected', error=str(exc))
        self._loaded = None

    def _distilled(self, c):
        """The tube after an analysis: the unit's water and NaOH solution in, the ammonia out, the strong acids neutralised."""
        m = (getattr(self.host, 'method', None) or {})
        dosed = getattr(self.host, 'dosed', {}) or {}
        water = dosed.get('water', 0.0) * 1000.0
        base_v = dosed.get('base', 0.0)
        naoh = base_v * float(m.get('base_concentration_mol_m3') or 0.0)          # mol
        c.add('water', water + base_v * 1000.0)
        for sid in UDK_DISTILLABLE:
            kg = c.masses.get(sid, 0.0)
            if kg <= 0:
                continue
            n = kg / S.molar_mass(sid)
            c.add(sid, -kg)
            if sid == 'ammonium_chloride':
                c.add('sodium_chloride', n * S.molar_mass('sodium_chloride'))
                c.add('water', n * 0.018015)
                naoh -= n
        for a, (salt, k) in UDK_ACIDS.items():
            kg = c.masses.get(a, 0.0)
            if kg <= 0 or naoh <= 0:
                continue
            n = min(kg / S.molar_mass(a), naoh / k)
            c.add(a, -n * S.molar_mass(a))
            c.add(salt, n * S.molar_mass(salt))
            c.add('water', n * k * 0.018015)
            naoh -= n * k
        if naoh > 0:
            c.add('sodium_hydroxide', naoh * S.molar_mass('sodium_hydroxide'))
        c.info.setdefault('dissolved', set()).update({'sodium_chloride', 'sodium_sulfate', 'sodium_nitrate', 'sodium_hydroxide'})

    def after_invoke(self, cap, args, response):
        if cap == 'residue.drain' and response.get('status') in ('succeeded', 'accepted') and self._loaded:
            c = self.world.containers.get(self._loaded)
            if c is not None:
                self.note(container=c.id, drained=_empty_into_waste(c))

    def post_step(self, dt):
        ev = self.ev('cycle.phase', 'analysis.nitrogen_kg')
        ph = ev.get('cycle.phase')
        if self._phase == 'running' and ph in ('succeeded', 'failed', 'cancelled'):
            truth = next((n.get('n_available_kg') for n in reversed(self.notes) if n.get('container') == self._loaded and 'n_available_kg' in n), None)
            c = self.world.containers.get(self._loaded) if self._loaded else None
            if c is not None and ph == 'succeeded':
                self._distilled(c)
            self.note(measured=ph, container=self._loaded, nitrogen_kg=_f(ev.get('analysis.nitrogen_kg')), n_available_truth_kg=truth)
        self._phase = ph

    def active(self):
        return self.ev('cycle.phase').get('cycle.phase') == 'running'

    def measurements(self):
        return [dict(n) for n in self.notes if 'measured' in n]


BRIDGES.update({
    MCR: Mcr503Bridge,
    SIGMA: Sigma700Bridge,
    C6000: C6000Bridge,
    OMNIS: OmnisBridge,
    OSMO: OsmometerBridge,
    XTAL: XtalabBridge,
    AQ: AquaLabBridge,
    UPYC: UltrapycBridge,
    TL: TL2300Bridge,
    UDK: UDK159Bridge,
})
