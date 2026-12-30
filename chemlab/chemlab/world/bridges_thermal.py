"""Solid and thermal analysis in the material world: the TA Instruments DSC 2500, the METTLER TOLEDO
HX204 halogen moisture analyzer and the Elementar vario EL cube CHNS analyzer take samples from the ledger.

DSC 2500 (``ta_dsc2500``).  The robot sets a TA Tzero aluminium pan (labware.ta_tzero_pan_lid, lid pressed on: the Tzero press,
UCSB DSC 2500 quick start p.1 - "approximately 5 mg", Tzero pans for solids) on a position of the autosampler tray (``tray_1``
... ``tray_54``: 54 positions, Discovery DSC brochure p.14; LOAD / UNLOAD between tray and cell, DSC Q series Getting Started
Guide rev N p.19 and p.26).  The pan becomes the runtime's tray pan (its evaluator ``tray.place``): the agent loads it into the
cell with ``autosampler.load``, runs its method and unloads it with ``autosampler.unload``; the world follows the pan (the
runtime's cell origin and transfers) so it is out of the robot's reach while it is in the cell.
What the runtime melts is the pan's main crystalline species (its fusion reference: the DSC library's NIST record of that
substance, melting temperature T0 and enthalpy of fusion dHf).  The rest of the pan's contents changes the melt as follows
(stated model, the basis of DSC purity determination, ASTM E928 / van 't Hoff):
* species that dissolve in the melt (organic species and liquids) depress and broaden it: ideal eutectic, impurity insoluble in
  the crystal, mole fraction x2 -> the melt ends at T_end = T0 - R T0^2 x2 / dHf (all melted, F = 1) and is half done at
  T0 - 2 (T0 - T_end) (van 't Hoff: 1/F linear in T).  The runtime's linear melting range (its ``transition_width_k``) is
  fitted through these two points: width 2 dT, centre T0 - 2 dT (at least PURE_WIDTH_K for a pure crystal);
* species that do not dissolve in an organic melt (inorganic salts, silica, filter aid) only dilute it: the latent heat per kg
  of sample is w_main x dHf.
The runtime takes one fusion reference per sample: when the pan reaches the cell, before any heating (the sample is solid then,
so its stored enthalpy does not change), the bridge gives the loaded sample its own melt with the runtime's trusted-host method
``set_sample_melt`` (ta_dsc2500 1.1.3 wbD; it replaced wbB's patch of ``host.reference``).  Nothing
leaves the closed pan (the lid is on); the sample's temperature is the runtime's.

HX204 (``mt_hx204``).  One METTLER TOLEDO aluminium sample pan (13865, Ø 90 mm, one-time use: reference manual PDF p.133,
scripts/labware/moisture_pans.py) in the sample pan handler (slot ``pan``).  What the pan holds is the runtime's ``sample.configure``
ledger: the species of the HX204 moisture library (boiling points of 83 volatile
liquids, water among them) evaporate in the runtime's drying model, everything else is the dry residue.  The empty pan counts
as tared (the HX204 tares the empty pan before the sample goes on, reference manual PDF p.30 and p.62: the runtime's direct
drying run weighs the sample at its start itself), so the runtime's reading is the sample's.  While and after it dries, the ledger follows the runtime's remaining masses (the world's own evaporation is off for the pan: ``evaporation:
bridge``).  The chamber must be open (lid position >= 0.1 m, the runtime's rule) to put a pan in, take it out or add sample to
it, and nothing goes in or out while a drying runs.  The default lab leaves the previous user's dried sample in the chamber:
the operator throws it away when the robot brings a new pan (as the MP70 bridge's used capillaries).

vario EL cube (``elementar_varioel``).  An Elementar tin capsule (labware.elementar_tin_capsule_11x8) is filled (scrape onto a
pad or a balance), folded shut (``robot recap``: the capsule's catalog closure is 'folded', tare, add the sample,
fold, re-weigh is the tin-capsule practice, ASU CHN protocol 2023) and set into a free position of the 80-position carousel
(``slot_0`` ... ``slot_79``, the runtime's slot index; the default lab keeps its blank, three sulfanilic acid standards and a
wheat-flour sample in slots 0-4); it becomes the runtime's sample (evaluator ``sample.load``).  Its element mass fractions C, H,
N, S are those of the capsule's contents from the shared table's formulas (mass-weighted), booked with the runtime's
trusted-host method ``register_template_sample`` under an opaque id (elementar_varioel 1.0.2; the agent cannot read it back with
template.read).  Lab time: the bridge sets the runtime's analysis time to 210 s per element (``set_analysis_time``; product page:
"Analysis time ~ 3-4 min per element", midpoint), so a CHNS sample takes about 14 min.  The runtime's own limits hold (organic
samples <= 20 mg, element masses).  A capsule
the sequence has dropped into the combustion tube burns: its contents leave the ledger (vented as combustion gases) and the
empty record stays in the instrument (``ash``), out of reach.

Consumables: the bridges stock the analysis station's consumables tray ``thermal_tray`` (layout.EXTRA_PLACES; not the glassware
cabinet, which task worlds need) from the lab's packs: dsc_pan_1-4 (TA Tzero pans, inventory cons_dsc_pans), tin_capsule_1-4
(Elementar tin capsules, cons_tin_capsules), hx_pan_1-2 (METTLER TOLEDO 13865: 80 come with the HX204).

TGA 5500, Nabertherm L9 and the MiniFlex 600 are bridged in world/bridges_solid.py.
"""
import math
import re

from . import substances as S
from . import written as NW
from .bridges import BRIDGES, Bridge, _num
from .ledger import is_organic
from .world import WorldError

R = S.R_J_MOL_K

TRAY = 'thermal_tray'           # layout.EXTRA_PLACES: the consumables tray at the thermal analysis bench (analysis station)
TRAY_STOCK = {   # what the tray holds at the start of the day, by the instrument that needs it (not the glassware cabinet)
    'dsc_pan': ('dsc_pan', 'labware.ta_tzero_pan_lid', ['T1', 'T2', 'T3', 'T4']),                 # from the pack cons_dsc_pans
    'tin_capsule': ('tin_capsule', 'labware.elementar_tin_capsule_11x8', ['T5', 'T6', 'T7', 'T8']),  # from the pack cons_tin_capsules
    'hx_pan': ('hx_pan', 'labware.mt_hx_sample_pan_al_13865', ['T9', 'T10']),                     # 80 pans come with the HX204
}


def stock_tray(world, *what):
    """Put the tray's clean, empty consumables of kinds ``what`` (TRAY_STOCK) into the ledger: <prefix>_1 ... one per position;
    nothing for a type the catalog lacks or when the lab has no tray."""
    if TRAY not in world.places:
        return
    for kind in what:
        prefix, tid, positions = TRAY_STOCK[kind]
        if tid not in world.catalog():
            continue
        for k, pos in enumerate(positions, 1):
            cid = '%s_%d' % (prefix, k)
            if cid in world.containers or pos not in world.places[TRAY]['positions'] or \
                    world.occupant({'place': TRAY, 'position': pos}) is not None:
                continue
            starts_open = ((world.catalog()[tid].get('closure') or {}).get('starts') == 'open')   # a tin capsule is folded only after filling
            world.new_container(cid, tid, {'place': TRAY, 'position': pos},
                                label='clean, empty %s' % (world.catalog()[tid].get('name_en') or tid), cap='off' if starts_open else None)

# ======================================================================== DSC 2500
DSC_IID = 'ta_dsc2500'
DSC_TRAY_N = 54                 # autosampler positions (Discovery DSC brochure p.14; runtime TRAY_N)
DSC_PAN_FAMILY = 'dsc_pan'
DSC_MAX_SAMPLE_KG = 1e-4        # the runtime's sample.load limit (mass_kg <= 0.1 g)
DSC_ORGANIC_CP_J_KG_K = 1200.0  # heat capacity of an organic crystal for the runtime's sensible heat (assumption, anchored on benzoic
                                # acid: Cp(solid, 298 K) ~ 147 J/(mol K) / 0.1221 kg/mol = 1.2 kJ/(kg K), NIST WebBook condensed-phase
                                # heat capacity); inorganic solids add their mass at the same value (stated, they only dilute)
PURE_WIDTH_K = 0.5              # melting range of a pure organic crystal in the runtime's linear model (assumption: the runtime's own
                                # indium example uses 0.2 K for a metal; organic crystals in a 5 mg pan melt over a few tenths of a K)
MAX_IMPURITY_X = 0.2            # beyond 20 mol % the van 't Hoff relation is no purity measurement; the depression is capped there
DSC_LIB_ALIAS = {'acetylsalicylic_acid': 'aspirin', 'dioxane': 'dioxane_1_4', '1_4_dioxane': 'dioxane_1_4'}


def _dsc_library():
    if not hasattr(_dsc_library, 'v'):
        import json
        p = S.CHEMSIM_ROOT / 'assets' / 'expansion_batch03' / 't1_thermal' / 'ta_dsc2500' / 'thermal_library.json'
        _dsc_library.v = json.loads(p.read_text(encoding='utf-8'))['substances']
    return _dsc_library.v


def dsc_reference_id(sid):
    """The DSC library id of a shared-table substance (``<id>_nist``), or None."""
    key = '%s_nist' % DSC_LIB_ALIAS.get(sid, sid)
    rec = _dsc_library().get(key)
    return key if rec and rec.get('runtime_usable') else None


def dsc_melt_model(masses, T_K=None):
    """The melt the runtime is given for pan contents {sid: kg}: {'main', 'reference_id', 'T0_K', 'dHf_J_mol', 'dHf_J_kg' (of the
    pure main species), 'w_main', 'x_impurity' (melt-soluble, mole fraction), 'T_end_K', 'tm_K' (centre of the runtime's linear
    range), 'width_K', 'h_eff_J_kg' (latent heat per kg of sample), 'mass_kg'} or None when nothing in it has a fusion reference
    (module doc: van 't Hoff for melt-soluble impurities, dilution for the rest)."""
    tot = sum(masses.values())
    if tot <= 0:
        return None
    T = T_K or 298.15
    solids = {sid: m for sid, m in masses.items() if S.ledger_phase(sid, T) == 'solid' and dsc_reference_id(sid)}
    if not solids:
        return None
    main = max(solids, key=solids.get)
    rid = dsc_reference_id(main)
    v = _dsc_library()[rid]['values']
    T0 = float(v['melting_temperature_k'])
    h_kg = float(v['fusion_enthalpy_j_kg'])
    h_mol = float(v.get('fusion_enthalpy_j_mol') or h_kg * S.molar_mass(main))
    n_main = masses[main] / S.molar_mass(main)
    n_imp = sum(m / S.molar_mass(sid) for sid, m in masses.items()
                if sid != main and (is_organic(sid) or S.ledger_phase(sid, T) == 'liquid'))
    x2 = min(MAX_IMPURITY_X, n_imp / (n_main + n_imp)) if n_main + n_imp > 0 else 0.0
    dT = R * T0 * T0 * x2 / h_mol
    width = max(PURE_WIDTH_K, 2.0 * dT)
    T_end = T0 - dT
    tm = T_end - width / 2.0
    w_main = masses[main] / tot
    return {'main': main, 'reference_id': rid, 'T0_K': T0, 'dHf_J_mol': h_mol, 'dHf_J_kg': h_kg, 'w_main': w_main, 'x_impurity': x2,
            'T_end_K': T_end, 'tm_K': tm, 'width_K': width, 'h_eff_J_kg': w_main * h_kg, 'mass_kg': tot}


class DSC2500Bridge(Bridge):
    """TA DSC 2500 with its autosampler (module doc)."""
    slots = dict({'tray_%d' % n: {'fits': (DSC_PAN_FAMILY,), 'about': (
        'autosampler tray position %d: a TA Tzero pan with its lid pressed on (about 5 mg of solid); `call %s autosampler.load '
        '--position %d` takes it into the cell (lid open, cell cold), `autosampler.unload --position N` back to a free position' % (
            n, DSC_IID, n)) if n == 1 else 'autosampler tray position %d (Tzero pan)' % n} for n in range(1, DSC_TRAY_N + 1)},
        cell={'fits': (), 'about': 'the measuring cell: only the autosampler puts a pan in or takes it out (LOAD / UNLOAD)'})
    PASSIVE_SLOTS = tuple('tray_%d' % n for n in range(1, DSC_TRAY_N + 1))

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_tray(world, 'dsc_pan')
        self.models = {}            # container id -> the melt model it was registered with
        self.in_cell = None         # container id of the pan in the cell (bridge-placed)
        self._load_from = None      # (container id, position) of an autosampler load under way
        self._unload_to = None      # tray position of an autosampler unload under way

    # ---------------------------------------------------------------- runtime state
    @staticmethod
    def _pos(slot):
        return int(slot.split('_')[1]) if slot and slot.startswith('tray_') else None

    def _tray(self):
        return list(getattr(self.host, 'tray', None) or [None] * DSC_TRAY_N)

    def check_place(self, c, slot):
        if slot == 'cell':
            raise WorldError('AUTOSAMPLER_ONLY', 'pans go into the %s cell only with its autosampler (LOAD).' % self.iid,
                             'place the pan on a tray position (%s:tray_N), then `chemlab call %s autosampler.load --position N`.' % (
                                 self.iid, self.iid))
        if c.family != DSC_PAN_FAMILY:
            raise WorldError('DOES_NOT_FIT', 'the %s autosampler tray takes TA Tzero pans, not %s.' % (self.iid, c.info.get('name')),
                             'scrape about 5 mg of the solid into a Tzero pan (dsc_pan_*), close its lid, then place the pan.')
        if c.closure and c.cap != 'on':
            raise WorldError('PAN_OPEN', 'the lid of %s is not on: the autosampler and the cell take closed pans only.' % c.id,
                             '`chemlab robot recap %s` (the Tzero lid pressed on) first.' % c.id)
        if not c.masses:
            raise WorldError('EMPTY_PAN', '%s is empty: the cell has its own reference pan; a sample pan needs a sample.' % c.id,
                             'scrape about 5 mg of the solid into it first.')
        if c.contents_kg() > DSC_MAX_SAMPLE_KG:
            raise WorldError('SAMPLE_TOO_LARGE', '%s holds %.1f mg: the DSC takes at most %g mg (about 5 mg is usual).' % (
                c.id, c.contents_kg() * 1e6, DSC_MAX_SAMPLE_KG * 1e6), 'use a fresh pan with less sample.')
        brim = c.info.get('brim_capacity_m3') or c.capacity_m3
        if brim and c.fill_m3() > brim * (1 + 1e-9):
            raise WorldError('PAN_OVERFILLED', '%s is filled above its rim: the lid would not close.' % c.id, 'use less sample.')
        n = self._pos(slot)
        if self._tray()[n - 1] is not None:
            raise WorldError('TRAY_POSITION_OCCUPIED', 'tray position %d of %s holds a pan already.' % (n, self.iid),
                             '`chemlab robot look %s` lists the free positions.' % self.iid)

    def check_remove(self, c, slot):
        if slot in ('cell', 'ash') or c.id == self.in_cell:
            raise WorldError('IN_CELL', '%s is in the %s cell: only the autosampler takes it out.' % (c.id, self.iid),
                             '`chemlab call %s autosampler.unload --position N` (a free tray position; the cell must be cold).' % self.iid)
        n = self._pos(slot)
        if n is not None and getattr(self.host, 'transfer', None) and self.host.transfer.get('position') == n:
            raise WorldError('SAMPLER_MOVING', 'the autosampler arm is working at tray position %d.' % n, 'wait until it has parked.')

    def check_reach(self, c, slot, verb):
        raise WorldError('NO_ACCESS', '%s stands in the %s autosampler (%s): pick it up first to %s it.' % (c.id, self.iid, slot, verb))

    def _pan_temperature(self, c):
        """The pan's temperature for the runtime, inside what its cooling accessory reaches (FACS: not below the plant's ambient) and
        below its safe access temperature (the room-temperature pan of the world is within a few K of both)."""
        p = getattr(self.host, 'plant', None) or {}
        lo = float(p.get('ambient_k') or 298.15)
        hi = float(p.get('safe_access_temperature_k') or 313.15)
        return min(max(c.temperature_K, lo), hi)

    def register(self, c, n):
        m = dsc_melt_model(dict(c.masses), c.temperature_K)
        if m is None:
            self.note(container=c.id, position=n, registered=None, contents=dict(c.masses))
            return 'nothing in %s has a fusion reference in the DSC library: the runtime does not know this pan' % c.id
        sample = {'reference_id': m['reference_id'], 'mass_kg': m['mass_kg'], 'heat_capacity_j_kg_k': DSC_ORGANIC_CP_J_KG_K,
                  'transition_width_k': min(20.0, m['width_K']), 'initial_temperature_k': self._pan_temperature(c),
                  'accept_engineering': True, 'accept_reversible_phase_change': True, 'accept_condition_transfer': True}
        r = self.ev_invoke('tray.place', {'position': n, 'sample': sample})
        if r.get('status') != 'succeeded':
            self.note(container=c.id, position=n, refused=r.get('error'))
            return 'the DSC refused the pan: %s' % NW.why((r.get('error') or {}).get('message') or (r.get('error') or {}).get('code'))
        self.models[c.id] = m
        sid = self.sample_id(c)
        self.note(container=c.id, position=n, registered=sid, model=m, sample=sample)
        return 'the pan is on autosampler tray position %d (`chemlab call %s autosampler.load --position %d` takes it into the cell)' % (
            n, self.iid, n)

    def on_place(self, c, slot):
        n = self._pos(slot)
        return self.register(c, n) if n else ''

    def on_remove(self, c, slot):
        n = self._pos(slot)
        if n is not None and self._tray()[n - 1] is not None:
            r = self.ev_invoke('tray.remove', {'position': n})
            self.note(container=c.id, position=n, removed=r.get('status'))

    # ---------------------------------------------------------------- the pan follows the autosampler
    def after_invoke(self, cap, args, response):
        if response.get('status') not in ('succeeded', 'accepted'):
            return
        if cap == 'autosampler.load':
            n = (args or {}).get('position')
            occ = self.world.occupant({'instrument': self.iid, 'slot': 'tray_%s' % n})
            self._load_from = (occ.id if occ is not None else None, n)
        if cap == 'autosampler.unload':
            self._unload_to = (args or {}).get('position')
        self.sync()
        if cap == 'acquisition.start':                  # the run record (evaluator: labtasks measurement records)
            self.note(run=(response.get('result') or {}).get('operation_id') or getattr(self.host, 'operation_id', None),
                      pan=self.in_cell, origin=getattr(self.host, 'cell_origin', None),
                      reference_id=(getattr(self.host, 'sample', None) or {}).get('reference_id'))

    def runs(self):
        """[{'run': operation id, 'pan': container id or None (a pan the world does not know), 't', 'result': the runtime's frozen
        result (phase, rows ...) or None while running}] of the agent's DSC runs, oldest first (evaluator)."""
        rec = getattr(self.host, 'records', None) or {}
        return [dict(n, result=rec.get(n['run'])) for n in self.notes if 'run' in n]

    def sync(self):
        """Follow the runtime's pan transfers: a load that has finished puts the pan in the cell (and gives the loaded reference the
        pan's melt), an unload that has finished puts it on the tray position the runtime put it on."""
        h = self.host
        if getattr(h, 'transfer', None):
            return
        origin = getattr(h, 'cell_origin', None)
        if self._load_from is not None and h.sample is not None and origin == self._load_from[1]:
            cid = self._load_from[0]
            self._load_from = None
            if cid is not None:
                c = self.world.containers[cid]
                c.location = {'instrument': self.iid, 'slot': 'cell'}
                self.in_cell = cid
                self._patch_reference(c)
        elif self._load_from is not None and h.sample is None and getattr(h, 'transfer', None) is None and \
                self._tray()[self._load_from[1] - 1] is not None:
            self._load_from = None                                          # the load did not happen (conditions changed)
        if self.in_cell is not None and h.sample is None:
            n = self._unload_to
            if n is None or self._tray()[n - 1] is None:            # the runtime put the pan back where the agent's UNLOAD said
                return
            c = self.world.containers[self.in_cell]
            c.location = {'instrument': self.iid, 'slot': 'tray_%d' % n}
            self.note(container=c.id, unloaded_to=n)
            self.in_cell = None
            self._unload_to = None

    def _patch_reference(self, c):
        """The pan has reached the cell: give the runtime the pan's own melt with its trusted-host method (ta_dsc2500 1.1.3
        ``set_sample_melt``; the sample is solid then, so its stored enthalpy does not change)."""
        m = self.models.get(c.id)
        if m is None or getattr(self.host, 'sample', None) is None:
            return
        try:
            r = self.host_call('set_sample_melt', melting_temperature_k=m['tm_K'], fusion_enthalpy_j_kg=m['h_eff_J_kg'],
                               transition_width_k=min(20.0, m['width_K']),
                               evidence='world ledger of %s: %s melt, van \'t Hoff x_impurity %.4f, w_main %.4f (world/bridges_thermal.'
                                        'dsc_melt_model)' % (c.id, m['main'], m['x_impurity'], m['w_main']))
        except Exception as exc:                       # e.g. SAMPLE_NOT_SOLID: the pan keeps the library melt (noted)
            self.note(container=c.id, in_cell=True, melt_refused=str(exc))
            return
        self.note(container=c.id, in_cell=True, melt={k: m[k] for k in ('tm_K', 'width_K', 'h_eff_J_kg', 'T_end_K')}, host=r)

    def post_step(self, dt):
        if self._load_from is not None or self._unload_to is not None:
            self.sync()

    def active(self):
        return bool(getattr(self.host, 'transfer', None)) or self._load_from is not None or self._unload_to is not None

    def environment(self, c, slot):
        if slot == 'cell':
            return {'temperature_K': float(getattr(self.host, 'sample_temperature', self.world.ambient_K)), 'evaporation': 'bridge'}
        return {'target_K': self.world.ambient_K}


# ======================================================================== HX204 halogen moisture analyzer
HX_IID = 'mt_hx204'
HX_PAN_FAMILY = 'hx_sample_pan'
HX_HANDLER = 'hx_pan_handler'      # the sample pan handler as an item: id and family
HX_HANDLER_TYPE = 'labware.mt_hx_pan_handler_30020852'
HX_LID_OPEN_M = 0.1             # the runtime's rule for sample.configure (lid position >= 0.1 m)
HX_MIN_KG, HX_MAX_KG = 1e-4, 0.201   # sample.configure: 0.1 g ... 201 g (HX204 capacity 200 g, reference manual PDF p.127)


def _hx_library():
    if not hasattr(_hx_library, 'v'):
        import json
        p = S.REACTIONS_DIR / 'mt_hx204_moisture_library' / 'templates.json'
        _hx_library.v = set(json.loads(p.read_text(encoding='utf-8'))['substances'])
    return _hx_library.v


class HX204Bridge(Bridge):
    """METTLER TOLEDO HX204 (module doc)."""
    slots = {'pan': {'fits': (HX_PAN_FAMILY,), 'about': (
        'the pan\'s place in the drying chamber: one aluminium sample pan 13865 (Ø 90 mm) lying in the sample pan handler '
        '(%s) that is seated in the chamber (slot handler); open the chamber first (`call %s '
        'lid.set_position --position_m 0.1085`), tare the empty pan, spread 2-5 g of sample in a thin even layer (reference manual '
        'PDF p.44, p.65), close the chamber and dry' % (HX_HANDLER, HX_IID))},
             # the sample pan handler 30020852 is an item.  The pan lies in it and goes into and out of the
             # chamber with it (reference manual PDF p.32 'Place the empty accessories in the sample pan handler.  Place the sample pan
             # handler in the sample chamber'; PDF p.33 'Carefully remove the sample pan handler from the sample chamber').
             'handler': {'fits': (HX_HANDLER,), 'about': (
                 'seat of the sample pan handler %s on the draft shield element in the drying chamber (the chamber must be open); a '
                 'pan lying in the handler goes in and comes out with it (reference manual PDF p.32, p.33)' % HX_HANDLER)},
             'rest': {'fits': (HX_HANDLER,), 'about': (
                 'the bench beside the drying unit, where the sample pan handler %s lies while it is out of the chamber (a pan is laid '
                 'in it or taken off it there: `robot place %s`)' % (HX_HANDLER, HX_HANDLER))}}

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_tray(world, 'hx_pan')
        self.species = {}           # container id -> {sid: kg} registered as volatile (runtime species)
        if HX_HANDLER_TYPE in world.catalog() and HX_HANDLER not in world.containers:      # the handler lies beside the drying unit
            h = world.new_container(HX_HANDLER, HX_HANDLER_TYPE, {'instrument': iid, 'slot': 'rest'},
                                    label='sample pan handler of %s (METTLER TOLEDO 30020852)' % iid)
            h = h if h is not None else world.containers[HX_HANDLER]
            h.info['holds'] = [HX_PAN_FAMILY]          # a pan is laid in it: `robot place %s` (world.parse_location, robot._support_rules)
            h.info['carried_with_load'] = True         # it is picked up with the pan lying in it (robot.pick)

    def _handler(self, seated=None):
        """The handler item (None: this lab has none); with seated=True / False only when it is / is not seated in the chamber."""
        h = self.world.containers.get(HX_HANDLER)
        if h is None or seated is None:
            return h
        in_ = h.location.get('instrument') == self.iid and h.location.get('slot') == 'handler'
        return h if in_ == seated else None

    def seat_on_item(self, c, under, loc):
        """robot.place: c is set on an item that stands in this instrument.  A pan laid in the handler that is seated in the chamber lies
        at the pan's place of the chamber (slot pan)."""
        if under.id == HX_HANDLER and under.location.get('slot') == 'handler':
            return {'instrument': self.iid, 'slot': 'pan'}
        return loc

    def _lid_open(self):
        return (_num(self.ev('lid.position_m').get('lid.position_m')) or 0.0) >= HX_LID_OPEN_M - 1e-9

    def _running(self):
        return getattr(self.host, 'phase', None) == 'running'

    def _need_open(self, what):
        if self._running():
            raise WorldError('DRYING_RUNNING', 'a drying is running in %s: nothing goes in or out until it ends.' % self.iid,
                             'wait for the result (or stop it).')
        if not self._lid_open():
            raise WorldError('CHAMBER_CLOSED', 'the drying chamber of %s is closed: %s.' % (self.iid, what),
                             'open it: `chemlab call %s lid.set_position --position_m 0.1085`.' % self.iid)

    def check_place(self, c, slot):
        if slot in ('handler', 'rest') or c.family == HX_HANDLER:          # the handler's two places
            if c.family != HX_HANDLER or slot not in ('handler', 'rest'):
                raise WorldError('DOES_NOT_FIT', '%s:%s takes %s, not %s.' % (
                    self.iid, slot, 'the sample pan handler' if slot in ('handler', 'rest') else 'an aluminium sample pan', c.info.get('name')))
            if slot == 'handler':
                self._need_open('the seat of the pan handler cannot be reached')
                pan = self.world.occupant({'on': c.id})
                if pan is not None and self.holding('pan'):
                    raise WorldError('OCCUPIED', '%s:pan is taken by %s.' % (self.iid, self.holding('pan')[0].id))
                if pan is not None and pan.contents_kg() > HX_MAX_KG:
                    raise WorldError('OVERLOAD', '%s holds %.1f g: the HX204 weighs at most 200 g.' % (pan.id, pan.contents_kg() * 1e3))
            return
        if self._handler() is not None and self._handler(seated=True) is None and c.family == HX_PAN_FAMILY:
            raise WorldError('NO_HANDLER', 'the sample pan handler %s is not in the chamber of %s (it is at %s): the pan lies in the '
                             'handler there.' % (HX_HANDLER, self.iid, self._handler().where()),
                             'lay the pan in the handler (`chemlab robot place %s`) and put the handler into the open chamber '
                             '(`%s:handler`; reference manual PDF p.32).' % (HX_HANDLER, self.iid))
        if c.family != HX_PAN_FAMILY:
            raise WorldError('DOES_NOT_FIT', 'the %s pan handler takes an aluminium sample pan (Ø 90 mm), not %s.' % (
                self.iid, c.info.get('name')), 'use an HX sample pan (hx_pan_*): put it in empty, tare, then add the sample.')
        self._need_open('the pan handler cannot be reached')
        if c.contents_kg() > HX_MAX_KG:
            raise WorldError('OVERLOAD', '%s holds %.1f g: the HX204 weighs at most 200 g.' % (c.id, c.contents_kg() * 1e3))

    def check_remove(self, c, slot):
        if slot == 'rest':
            return
        self._need_open('the pan handler cannot be taken out' if slot == 'handler' else 'the pan cannot be taken out')

    def check_reach(self, c, slot, verb):
        self._need_open('the pan cannot be reached to %s' % verb)

    def _clear_previous(self):
        """The previous user's sample (no pan of this world): the operator throws it away."""
        ev = self.ev('sample.initial_kg', 'sample.remaining_kg')
        if (_num(ev.get('sample.initial_kg')) or 0.0) > 0 or (_num(ev.get('sample.remaining_kg')) or 0.0) > 0:
            r = self.ev_invoke('sample.remove', {})
            self.note(cleared_previous_sample=r.get('status'), error=(r.get('error') or {}).get('code'))
            return r.get('status') == 'succeeded'
        return False

    def register(self, c):
        """The pan's ledger -> the runtime: pan.load (the empty pan) and sample.configure (volatile species + dry residue)."""
        pan_kg = c.empty_mass_kg                 # tared: the runtime's reading is the sample's (module doc)
        lib = _hx_library()
        liquid, solid, _ = c.phases()
        species = {sid: kg for sid, kg in c.masses.items() if sid in lib and S.ledger_phase(sid, c.temperature_K) == 'liquid' and kg > 0}
        residue = max(0.0, c.contents_kg() - sum(species.values()))
        tot = residue + sum(species.values())
        if tot < HX_MIN_KG:
            if (_num(self.ev('sample.initial_kg').get('sample.initial_kg')) or 0.0) > 0:
                self.ev_invoke('sample.remove', {})
            self.species[c.id] = {}
            self.note(container=c.id, pan_kg=pan_kg, sample=None)
            return 'the empty pan is on the pan handler (tare it, then add the sample)' if not c.masses else \
                'less than 0.1 g on the pan: the HX204 does not take it as a sample yet'
        r2 = self.ev_invoke('sample.configure', {'species_kg': species, 'residue_kg': residue})
        if r2.get('status') != 'succeeded':
            self.note(container=c.id, refused=r2.get('error'))
            return 'the HX204 did not take the sample: %s' % ((r2.get('error') or {}).get('code'))
        self.species[c.id] = dict(species)
        self.note(container=c.id, registered=self.sample_id(c), pan_kg=pan_kg, species_kg=species, residue_kg=residue)
        return 'the sample is on the pan (%.3f g)' % (tot * 1e3)

    def on_place(self, c, slot):
        if slot == 'rest':
            return ''
        if slot == 'handler':                           # the pan lying in the handler is now at the pan's place of the chamber
            pan = self.world.occupant({'on': c.id})
            if pan is None:
                return 'the empty pan handler is in the chamber'
            pan.location = {'instrument': self.iid, 'slot': 'pan'}
            return '%s lies in it: %s' % (pan.id, self.on_place(pan, 'pan'))
        cleared = self._clear_previous()
        msg = self.register(c)
        return ('the lab operator first threw away the previous user\'s dried sample; ' if cleared else '') + msg

    def on_fill(self, c, slot):
        self.register(c)

    def on_remove(self, c, slot):
        if slot == 'rest':
            return
        if slot == 'handler':                           # the pan in the chamber lies in the handler and comes out with it
            for pan in self.holding('pan'):
                self.on_remove(pan, 'pan')
                pan.location = {'on': c.id}
            return
        self.sync(c)
        if (_num(self.ev('sample.initial_kg').get('sample.initial_kg')) or 0.0) > 0:
            self.ev_invoke('sample.remove', {})
        self.species.pop(c.id, None)

    def sync(self, c):
        """The ledger follows the runtime's remaining masses of the species it dries."""
        rem = getattr(self.host, 'remaining', None) or {}
        for sid in (self.species.get(c.id) or {}):
            if sid not in rem:
                continue
            gone = c.mass(sid) - float(rem[sid])
            if gone > 0:
                c.add(sid, -min(gone, c.mass(sid)))
                c.vented_kg[sid] = c.vented_kg.get(sid, 0.0) + gone

    def post_step(self, dt):
        for c in self.holding('pan'):
            self.sync(c)
        run = self._running()
        if run and not getattr(self, '_was_running', False):
            pans = self.holding('pan')
            self._run_pan = pans[0].id if pans else None
            self._run_t0 = self.world.backend.now()
        elif getattr(self, '_was_running', False) and not run:
            self._note_run_end()
        self._was_running = run

    def _note_run_end(self):
        """The drying that just ended, for the evaluator (labtasks measurement records): its pan, result and conditions."""
        r = self.ev_invoke('moisture.measure', {})
        res = r.get('result') or {}
        h = self.host
        self.note(run_end=getattr(self, '_run_pan', None), pan=getattr(self, '_run_pan', None), phase=getattr(h, 'phase', None),
                  loss_fraction=_num(res.get('loss_fraction')), mass_kg=_num(res.get('mass_kg')), basis=res.get('basis'),
                  setpoint_K=_num(getattr(h, 'target_k', None)), elapsed_s=_num(getattr(h, 'elapsed_s', None)),
                  started_t=getattr(self, '_run_t0', None))

    def environment(self, c, slot):
        return {'temperature_K': float(getattr(self.host, 'temperature_k', self.world.ambient_K) or self.world.ambient_K),
                'evaporation': 'bridge'}

    def active(self):
        return self._running()


# ======================================================================== vario EL cube
EL_IID = 'elementar_varioel'
EL_SLOTS = 80
EL_ELEMENTS = ('C', 'H', 'N', 'S')
ATOMIC_KG_MOL = {'C': 0.012011, 'H': 0.001008, 'N': 0.014007, 'S': 0.03206}     # the runtime's own atomic masses (ATOMIC)
EL_ANALYSIS_PER_ELEMENT_S = 210.0   # lab time per element: Elementar vario EL cube product page (local copy references/manuals/elementar_varioel/
                                   # datasheet__vario_el_cube_product_page.html): "Analysis time ~ 3-4 min per element" -> 3.5 min
EL_BASIS = 'as_reported_unspecified_dry_basis'    # the library's basis (its standards' too: a calibration only applies to the same basis);
                                                  # the capsule's ledger is weighed as it is (a wet sample reads its water as H)


def formula_atoms(sid):
    """{element: count} of a substance's formula in the shared table (simple formulas; parentheses and hydrate dots expanded)."""
    f = (S.table().get(sid) or {}).get('formula') or ''
    out = {}

    def add(part, mult):
        for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', part):
            out[el] = out.get(el, 0) + (int(n) if n else 1) * mult
    for chunk in re.split(r'[.·*]', f):
        m = re.match(r'^(\d+)(.*)$', chunk)
        mult, chunk = (int(m.group(1)), m.group(2)) if m else (1, chunk)
        while '(' in chunk:
            g = re.search(r'\(([^()]*)\)(\d*)', chunk)
            if not g:
                break
            inner = ''.join('%s%d' % (el, (int(n) if n else 1) * (int(g.group(2)) if g.group(2) else 1))
                            for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', g.group(1)))
            chunk = chunk[:g.start()] + inner + chunk[g.end():]
        add(chunk, mult)
    return out


def element_fractions(masses):
    """Mass fractions C, H, N, S of contents {sid: kg} from the formulas (molar masses of the shared table)."""
    tot = sum(masses.values())
    out = {e: 0.0 for e in EL_ELEMENTS}
    if tot <= 0:
        return out
    for sid, kg in masses.items():
        atoms = formula_atoms(sid)
        M = S.molar_mass(sid)
        for e in EL_ELEMENTS:
            out[e] += kg * atoms.get(e, 0) * ATOMIC_KG_MOL[e] / M
    return {e: v / tot for e, v in out.items()}


class VarioELBridge(Bridge):
    """Elementar vario EL cube (module doc).  The carousel takes filled, folded tin capsules: fill the open capsule on a pad,
    fold it with ``robot recap`` (a folded capsule is closed: nothing evaporates from it), then set it into a free position."""
    slots = dict({'slot_%d' % i: {'fits': ('capsule', 'tin_capsule', 'varioel_carousel'), 'about': (
        'carousel position %d (the runtime\'s slot index): a filled tin capsule, folded shut (fill the open capsule on a pad with '
        '`robot scrape --from X --to CAPSULE --mass ..`, then `robot recap CAPSULE` folds it); `run %s measure --slots ..` '
        'burns the positions you list; the default lab keeps its blank and three sulfanilic acid standards in 0-3 and a wheat-flour '
        'sample in 4' % (i, EL_IID)) if i == 0 else 'carousel position %d (tin capsule)' % i}
        for i in range(EL_SLOTS)})
    PASSIVE_SLOTS = tuple('slot_%d' % i for i in range(EL_SLOTS)) + ('ash',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_tray(world, 'tin_capsule')
        self.loaded = {}            # slot index -> container id
        try:                        # lab time per element (module doc); the default lab's blank has run already (set-up)
            r = self.host_call('set_analysis_time', per_element_s=EL_ANALYSIS_PER_ELEMENT_S,
                               evidence='Elementar vario EL cube product page: "Analysis time ~ 3-4 min per element" (midpoint 3.5 min)')
            self.note(analysis_time=r)
        except Exception as exc:    # an older runtime or a sequence still running at set-up: the engineering-fast default stays
            self.note(analysis_time_failed=str(exc)[:160])

    @staticmethod
    def _idx(slot):
        return int(slot.split('_')[1]) if slot and slot.startswith('slot_') else None

    def _occupied(self, i):
        h = self.host
        cur = getattr(h, '_current', None)
        return i in (getattr(h, 'samples', None) or {}) or bool(cur and cur['input']['slot_index'] == i)

    def check_place(self, c, slot):
        if slot == 'ash':
            raise WorldError('NO_ACCESS', 'the ash finger of %s is not a sample position.' % self.iid)
        if c.family != 'capsule':
            raise WorldError('DOES_NOT_FIT', 'the %s carousel takes tin capsules, not %s.' % (self.iid, c.info.get('name')),
                             'scrape a few mg of the sample into a tin capsule (tin_capsule_*), fold it (`robot recap`), then place it.')
        if not c.masses:
            raise WorldError('EMPTY_CAPSULE', '%s is empty: the lab\'s blank is the capsule in position 0.' % c.id,
                             'scrape the sample into the open capsule on a pad, fold it with `chemlab robot recap %s`, then place it.' % c.id)
        if c.closure and c.cap != 'on':
            raise WorldError('CAPSULE_OPEN', '%s is not folded: the carousel and the combustion take folded tin capsules only (an open '
                             'capsule spills and takes up air).' % c.id, '`chemlab robot recap %s` folds it shut (it stands on a pad).' % c.id)
        i = self._idx(slot)
        if self._occupied(i):
            raise WorldError('SLOT_OCCUPIED', 'carousel position %d of %s holds a capsule already.' % (i, self.iid),
                             '`chemlab robot look %s` lists the free positions (5-79 in the default lab).' % self.iid)
        if getattr(self.host, 'phase', None) == 'running':
            raise WorldError('SEQUENCE_RUNNING', 'a sequence is running in %s: the carousel turns.' % self.iid, 'wait until it ends.')

    def check_remove(self, c, slot):
        if slot == 'ash':
            raise WorldError('BURNT', '%s burnt in the combustion tube: nothing is left to take out.' % c.id)
        if getattr(self.host, 'phase', None) == 'running':
            raise WorldError('SEQUENCE_RUNNING', 'a sequence is running in %s: the carousel turns.' % self.iid, 'wait until it ends.')

    def check_reach(self, c, slot, verb):
        raise WorldError('NO_ACCESS', '%s is in the %s carousel (folded shut): take it out to %s it.' % (c.id, self.iid, verb))

    def environment(self, c, slot):
        return {'target_K': self.world.ambient_K}          # folded = closed: the world evaporates nothing from it

    def on_place(self, c, slot):
        return self.register(c, slot)

    def on_fill(self, c, slot):
        self.register(c, slot)

    def register(self, c, slot):
        i = self._idx(slot)
        if i in (getattr(self.host, 'samples', None) or {}):
            self.ev_invoke('sample.unload', {'slot_index': i, 'recipient_id': 'robot'})
        frac = element_fractions(dict(c.masses))
        tid = 'world_%08x' % self.world.rng.getrandbits(32)
        try:
            self.host_call('register_template_sample', template_id=tid, element_mass_fractions=dict(frac), basis=EL_BASIS,
                           evidence='world ledger of %s: formula mass fractions (bridges_thermal.element_fractions)' % c.id, name='sample')
        except Exception as exc:
            self.note(container=c.id, slot=i, refused=str(exc)[:160])
            return 'the vario EL did not take the capsule: %s' % NW.why(exc)
        organic = any(is_organic(sid) for sid in c.masses)
        sid = self.sample_id(c)
        args = {'slot_index': i, 'sample_id': sid, 'kind': 'sample', 'sample_class': 'organic' if organic else 'inorganic',
                'template_id': tid, 'mass_kg': c.contents_kg(), 'mass_basis': EL_BASIS,
                'assumed_unreported_fractions': {e: None for e in EL_ELEMENTS}, 'accept_assumed_missing_elements': False,
                'accept_unknown_conditions': True}
        r = self.ev_invoke('sample.load', args)
        if r.get('status') != 'succeeded':
            self.note(container=c.id, slot=i, refused=r.get('error'))
            code = (r.get('error') or {}).get('code')
            why = {'SAMPLE_MASS_LIMIT': 'an organic sample may weigh at most 20 mg', 'ELEMENT_MASS_LIMIT': 'too much of an element for '
                   'the detector (use less sample)'}.get(code, code)
            return 'the vario EL did not take the capsule: %s' % why
        self.loaded[i] = c.id
        self.note(container=c.id, slot=i, registered=sid, template=tid, fractions=frac, mass_kg=args['mass_kg'])
        return 'the capsule is in carousel position %d' % i

    def on_remove(self, c, slot):
        i = self._idx(slot)
        if i is not None and i in (getattr(self.host, 'samples', None) or {}):
            r = self.ev_invoke('sample.unload', {'slot_index': i, 'recipient_id': 'robot'})
            self.note(container=c.id, slot=i, unloaded=r.get('status'))
        self.loaded.pop(i, None)

    def post_step(self, dt):
        """A capsule the sequence has dropped into the furnace burns: its contents leave the ledger as combustion gases."""
        for i, cid in list(self.loaded.items()):
            if self._occupied(i):
                continue
            c = self.world.containers.get(cid)
            self.loaded.pop(i, None)
            if c is None:
                continue
            gone = dict(c.masses)
            for sid, kg in gone.items():
                c.add(sid, -kg)
                c.vented_kg[sid] = c.vented_kg.get(sid, 0.0) + kg
            c.location = {'instrument': self.iid, 'slot': 'ash'}
            c.info['burnt'] = True
            self.note(container=cid, slot=i, burnt=gone)

    def active(self):
        return getattr(self.host, 'phase', None) == 'running' and bool(self.loaded)


BRIDGES[DSC_IID] = DSC2500Bridge
BRIDGES[HX_IID] = HX204Bridge
BRIDGES[EL_IID] = VarioELBridge
