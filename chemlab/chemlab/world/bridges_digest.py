"""Digestion instruments in the material world: the vessel stands in the instrument, the
instrument's runtime owns its temperature programme (and lamp), world/digestion.py owns what happens to the matter.

* Anton Paar Multiwave 7101 (``Multiwave7101Bridge``): the 24 positions of the Rack 24 (part no. 183653; positions pos_1 ... pos_24,
  the runtime's rack.occupied_slots 0-23) take the 8 mL vials (labware.antonpaar_multiwave_vial_8ml_glass, Vial 8 mL Glass 179433)
  covered with their plug-on caps (product page: 'Weigh your samples into vials / Add digestion reagents and cover the vials with
  plug-on caps / Load the vials into a rack ...').  Refused, as the brochure / product page imply: another vessel; a vial without its
  cap; more than 5 mL in a vial or more than 0.2 g of sample (Rack 24, brochure D80IP001EN-K p.5, the asset contract's
  manufacturer_brochure_2026); the door closed (the robot reaches the rack only with the door open: the runtime's door.open);
  a running programme or its safety cooling (run.status running / cooling: the runtime opens the cavity only after the cooling to
  60 C, its p.52 rule); opening or filling a vial in the rack.  Placing a vial marks its rack position occupied in the runtime
  (rack.set_slot, the runtime's own visual occupancy), taking it out clears it.  During a run every vial takes the runtime's cavity
  temperature (thermal.temperature_k: one shared node for all 24 vials, as the runtime models it) and digestion.acid_step /
  metal_step run on it; the capped vial keeps its gases (the PDC's pressure is not modelled: the runtime has none either).  The
  agent's own `load --material ...` declarations (digestion.load_template: NIST reference-material templates) are the runtime's and
  are not the world's: a world vial is digested from its ledger, whatever is declared.  Simplification (stated): the robot sets the
  vials straight into the rack positions in the cavity; the real rack goes into a PTFE-TFM liner that is lifted into the PDC.
* SCP SCIENCE DigiPREP MS (``DigiPrepBridge``): the 48 wells (pos_1 ... pos_48) take the DigiTUBE 50 mL (labware.scp_digitube_50ml;
  block manual MK-UMAN013 p.1: 'designed to hold DigiTUBE sample digestion vessels and glass / quartz digestion tubes'); a
  conical centrifuge tube does not sit in the flat 30 mm well and is refused.  A tube in a well is heated by the block: the world
  relaxes it towards the runtime's block temperature (thermal.block_temperature_k) with the runtime's own block-tube contact
  conductance (plant contact_w_k, a host value) and lets an open tube evaporate and boil as any open vessel does (the
  world's evaporation; the disposable watch glass that promotes reflux is not modelled - stated); a capped tube heated above
  the boiling point of its contents is the world's closed-vessel safety event (the manual's tubes are covered with watch glasses,
  not screwed shut).  The DigiTUBE limit 115 C is the runtime's own (plant tube_limit_k 388.15 K refuses hotter programmes).
  The runtime's demonstration tube of the default lab (contract example: gibbsite at position 1) is runtime-only (no ledger
  container); the world's tubes are not registered in the runtime (its mineral ledger takes only LLNL mineral templates), so the
  block's thermal load is the runtime's own and the world's tubes do not add to it (stated).
* ``chemlab robot fill-to-mark VESSEL --mark V`` (robot plugin verb): with an open container of liquid held, fill an open graduated
  vessel at the same station up to one of its graduation marks (the DigiTUBE's major marks every 5 mL, 'certified to ASTM Class A
  specifications for accurate dilution and normalization directly in the digestion vessel', SCP catalogue p.37-38).  What arrives:
  the volume to the mark within the Class A tolerance of a 50 mL graduated cylinder, +-0.25 mL (ASTM E1272 Class A, as the Kimble
  KIMAX 20026-50 Class A 50 mL cylinder lists it), scaled to the mark (assumption: a 5 mL mark +-0.025 mL); seeded normal error with
  sd = tolerance / 2, clipped at the tolerance.  Time: a pour plus 30 s for setting the meniscus with a dropping pipette
  (assumption).  Refused: no graduation, the vessel already above the mark, not enough liquid in the held container.

Digestion record for the evaluator: ``truth()`` of each bridge, ``c.info['digest']`` of each vessel (world/digestion.record).
"""
import copy
import math

from . import digestion as D
from . import layout as L
from . import substances as S
from .bridges import BRIDGES, Bridge, register_robot_verbs
from .world import WorldError

RACK = 'digest_rack'                         # layout.EXTRA_PLACES (R1): fume hood, V1-V8, T1-T8, H1-H6
# The rack is a tray on the bench beside the hood, outside it (layout.HOOD_TRAYS_OUTSIDE; 0 = before: 'in the fume hood')
RACK_WHERE = 'beside the fume hood' if getattr(L, 'HOOD_TRAYS_OUTSIDE', False) else 'in the fume hood'
RACK_STOCK = {   # what the hood's digestion rack holds at the start of the day: prefix, catalog type, positions
    'mw_vial': ('mw_vial', 'labware.antonpaar_multiwave_vial_8ml_glass', ['V%d' % k for k in range(1, 9)]),
    'digitube': ('digitube', 'labware.scp_digitube_50ml', ['T%d' % k for k in range(1, 9)]),
}
REAGENTS = ('nitric_acid', 'hydrochloric_acid', 'hydrogen_peroxide', 'sulfuric_acid', 'water')


def _num(v, default=None):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else default


def stock_rack(world, *what, place=RACK):
    """Clean, empty consumables of kinds ``what`` (RACK_STOCK) into the hood's digestion rack (or ``place``): <prefix>_1 ... one per
    position; nothing for a type the catalog lacks or a place the layout lacks."""
    if place not in world.places:
        return
    for kind in what:
        prefix, tid, positions = RACK_STOCK[kind]
        if tid not in world.catalog():
            continue
        for k, pos in enumerate(positions, 1):
            cid = '%s_%d' % (prefix, k)
            if cid in world.containers or pos not in world.places[place]['positions'] or \
                    world.occupant({'place': place, 'position': pos}) is not None:
                continue
            world.new_container(cid, tid, {'place': place, 'position': pos},
                                label='clean, empty %s' % (world.catalog()[tid].get('name_en') or tid))


def sample_kg(c):
    """Mass of what is not a digestion reagent (acids, H2O2, water): the 'sample amount' of the rack limits."""
    return sum(m for sid, m in c.masses.items() if sid not in REAGENTS and S.ledger_phase(sid, c.temperature_K) != 'gas')


class _DigestBridge(Bridge):
    """Common parts: the evaluator record of runs and vessels."""

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.runs = []
        self._cache = (None, None)

    def state(self, *slots):
        key = self.reading_key()                    # lab time + revision: also a write / cancel / host call at the same time
        if self._cache[0] != key:
            self._cache = (key, self.ev())
        st = self._cache[1]
        return {k: st.get(k) for k in slots} if slots else st

    def _refresh(self):
        self._cache = (None, None)

    def after_invoke(self, cap, args, response):
        self._refresh()

    def vessels(self):
        return sorted(self.holding(), key=lambda c: int(c.location.get('slot', 'pos_0').split('_')[1]))

    def truth(self):
        return {'runs': copy.deepcopy(self.runs),
                'vessels': {c.id: {'slot': c.location.get('slot'), 'digest': copy.deepcopy(c.info.get('digest')),
                                   'rcc': D.residual_carbon_fraction(c) if c.info.get('digest') else None}
                            for c in self.holding()}}


# ======================================================================== Anton Paar Multiwave 7101
MW_IID = 'multiwave_7101'
MW_SLOTS = ['pos_%d' % i for i in range(1, 25)]
MW_FIT = 'multiwave_rack24'
MW_MAX_FILL_M3 = 5e-6           # Rack 24: maximum filling 5 mL (brochure D80IP001EN-K p.5)
MW_MAX_SAMPLE_KG = 2e-4         # Rack 24: sample amount 0.2 g (same table)
MW_ABOUT = ('position %d of the Rack 24 (8 mL vials: Anton Paar 179433, covered with the plug-on cap; at most 5 mL of liquid and '
            '0.2 g of sample per vial - Rack 24 limits); open the door to set a vial in or take it out, close it before a run; all '
            'vials see the same cavity temperature')


class Multiwave7101Bridge(_DigestBridge):
    slots = {s: {'fits': (MW_FIT,), 'about': MW_ABOUT % (i + 1)} for i, s in enumerate(MW_SLOTS)}
    PASSIVE_SLOTS = tuple(MW_SLOTS)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_rack(world, 'mw_vial', 'digitube')        # the hood's digestion rack holds both (the make-up tubes too)
        self._status = None

    def _status_now(self):
        return self.state('run.status').get('run.status')

    def _door_closed(self):
        return bool(self.state('door.closed').get('door.closed'))

    def _busy(self):
        return self._status_now() in ('running', 'cooling')

    def _refuse_busy(self, c, what):
        if self._busy():
            raise WorldError('RUNNING', '%s is running a programme or cooling down after it; the cavity stays closed (%s).' % (self.iid, what),
                             'wait for the run and its safety cooling to end (`chemlab run %s status`).' % self.iid)

    def _refuse_door(self):
        if self._door_closed():
            raise WorldError('DOOR_CLOSED', 'the door of %s is closed.' % self.iid, 'open it first: `chemlab run %s open door`.' % self.iid)

    def check_place(self, c, slot):
        self._refresh()
        if MW_FIT not in c.fits:
            raise WorldError('DOES_NOT_FIT', '%s (%s) does not fit the Rack 24 of %s; it takes the 8 mL digestion vials (Anton Paar 179433).'
                             % (c.id, c.info.get('name'), self.iid), 'use one of the mw_vial_* vials of the digest_rack %s.' % RACK_WHERE)
        self._refuse_busy(c, 'no vial goes in now')
        self._refuse_door()
        if not (c.closure and c.cap == 'on'):
            raise WorldError('NOT_COVERED', '%s is open: the vials go into the rack covered with their plug-on caps.' % c.id,
                             '`chemlab robot recap %s` (on a pad) first.' % c.id)
        if c.fill_m3() > MW_MAX_FILL_M3 * 1.02:
            raise WorldError('OVERFILL', '%s holds about %.1f mL; a Rack 24 vial takes at most 5 mL.' % (c.id, c.fill_m3() * 1e6),
                             'use less acid (or split the sample over two vials).')
        if sample_kg(c) > MW_MAX_SAMPLE_KG * 1.02:
            raise WorldError('SAMPLE_TOO_LARGE', '%s holds more than 0.2 g of sample; the Rack 24 takes at most 0.2 g per vial.' % c.id,
                             'weigh less sample into the vial.')

    def check_remove(self, c, slot):
        self._refresh()
        self._refuse_busy(c, '%s stays in it' % c.id)
        self._refuse_door()

    def check_fill(self, c, slot):
        raise WorldError('IN_RACK', '%s stands in the rack of %s.' % (c.id, self.iid), 'take it out and open it on a pad, then add to it.')

    def check_uncap(self, c, slot):
        raise WorldError('IN_RACK', '%s stands in the rack of %s: a vial is opened only outside, cool.' % (c.id, self.iid),
                         'take it out (door open, run and cooling over) and set it on a pad first.')

    def check_reach(self, c, slot, verb):
        raise WorldError('IN_RACK', '%s stands in the rack of %s: take it out to %s it.' % (c.id, self.iid, verb), 'set it on a pad first.')

    def _set_slot(self, slot, occupied):
        from ..labbackend import OPERATOR
        idx = MW_SLOTS.index(slot)
        r = self.world.backend._invoke_raw(self.inst, OPERATOR, 'rack.set_slot', {'slot_index': idx, 'occupied': bool(occupied)},
                                           self.request_id('rack'))
        self._refresh()
        return r.get('status'), (r.get('error') or {}).get('code')

    def on_place(self, c, slot):
        st, err = self._set_slot(slot, True)
        self.note(container=c.id, slot=slot, rack_set=st, error=err, sample_kg=sample_kg(c), fill_m3=c.fill_m3())
        return '%s stands at %s of the Rack 24' % (c.id, slot.replace('pos_', 'position '))

    def on_remove(self, c, slot):
        st, err = self._set_slot(slot, False)
        self.note(container=c.id, slot=slot, rack_cleared=st, error=err)

    def environment(self, c, slot):
        T = _num(self.state('thermal.temperature_k').get('thermal.temperature_k'))
        if T is None:
            return {'target_K': self.world.ambient_K}
        env = {'temperature_K': T}
        if c.closure and c.cap == 'on':
            env['evaporation'] = 'bridge'
        return env

    def active(self):
        return bool(self.holding()) and self._busy()

    def encloses(self, c, slot):
        return self._door_closed()             # the closed PDC (round 5 rule: not open to the room)

    def look_extra(self):
        st = self.state('door.closed', 'run.status', 'methods.selected')
        return ['door %s; run %s; method selected: %s' % ('closed' if st.get('door.closed') else 'open', st.get('run.status'),
                                                          st.get('methods.selected')),
                'the rack: one vial per position, covered with its plug-on cap, at most 5 mL and 0.2 g of sample; vials from digest_rack (fume hood)']

    def post_step(self, dt):
        vials = self.holding()
        st = self.state('run.status', 'run.method', 'thermal.temperature_k', 'run.steps')
        status = st.get('run.status')
        if status != self._status:
            if status == 'running':
                self.runs.append({'t_start': self.world.backend.now() - dt, 'method': st.get('run.method'),
                                  'steps': copy.deepcopy(st.get('run.steps')), 'vials': [c.id for c in vials], 't_end': None,
                                  'max_T_K': None})
            elif self._status in ('running', 'cooling') and status not in ('running', 'cooling') and self.runs:
                self.runs[-1]['t_end'] = self.world.backend.now()
                self.runs[-1]['rcc'] = {c.id: D.residual_carbon_fraction(c) for c in vials}
            self._status = status
        T = _num(st.get('thermal.temperature_k'))
        if self.runs and self.runs[-1]['t_end'] is None and T is not None:
            self.runs[-1]['max_T_K'] = T if self.runs[-1]['max_T_K'] is None else max(self.runs[-1]['max_T_K'], T)
        for c in vials:
            if not c.masses:
                continue
            Tc = c.temperature_K
            D.solid_acid_step(c, dt, Tc)
            if Tc >= D.PD_MIN_K:
                D.acid_step(c, dt, Tc)
                D.metal_step(c, dt, Tc)


# ======================================================================== SCP SCIENCE DigiPREP MS
DP_IID = 'scp_digiprepms'
DP_SLOTS = ['pos_%d' % i for i in range(1, 49)]
DP_FIT = 'digiprep_50ml_well'
DP_ABOUT = ('well %d of the 48-well block (50 mL DigiTUBEs, SCP 010-500-261; flat-bottom tubes sit in the 30 mm wells); the block '
            'heats the tube - an open tube evaporates (watch glasses are not modelled), never screw a hot tube shut; DigiTUBEs up to 115 C')


class DigiPrepBridge(_DigestBridge):
    slots = {s: {'fits': (DP_FIT,), 'about': DP_ABOUT % (i + 1)} for i, s in enumerate(DP_SLOTS)}
    PASSIVE_SLOTS = tuple(DP_SLOTS)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_rack(world, 'mw_vial', 'digitube')
        self._phase = None

    def _contact_ua(self):
        p = getattr(self.host, 'plant', None) or {}
        return _num(p.get('contact_w_k'), 1.5)

    def check_place(self, c, slot):
        if DP_FIT not in c.fits:
            raise WorldError('DOES_NOT_FIT', '%s (%s) does not sit in the 30 mm wells of %s; the block takes 50 mL DigiTUBEs (flat bottom).'
                             % (c.id, c.info.get('name'), self.iid), 'use one of the digitube_* tubes of the digest_rack %s.' % RACK_WHERE)

    def check_reach(self, c, slot, verb):
        if verb in ('scrape',):
            raise WorldError('IN_BLOCK', '%s stands deep in the block well.' % c.id, 'take it out first.')
        return None

    def environment(self, c, slot):
        Tb = _num(self.state('thermal.block_temperature_k').get('thermal.block_temperature_k'))
        if Tb is None:
            return {'target_K': self.world.ambient_K}
        return {'source_K': Tb, 'ua_w_k': self._contact_ua()}

    def look_extra(self):
        st = self.state('power.enabled', 'cycle.phase', 'thermal.block_temperature_k')
        Tb = _num(st.get('thermal.block_temperature_k'))
        return ['power %s; cycle %s; block %s' % ('on' if st.get('power.enabled') else 'off', st.get('cycle.phase'),
                                                  '%.1f C' % (Tb - 273.15) if Tb is not None else '-'),
                'DigiTUBEs (digest_rack T1-T8) carry Class A volume marks every 5 mL: `chemlab robot fill-to-mark TUBE --mark 50mL`']

    def active(self):
        if not self.holding():
            return False
        st = self.state('cycle.phase', 'thermal.block_temperature_k')
        Tb = _num(st.get('thermal.block_temperature_k'), self.world.ambient_K)
        return st.get('cycle.phase') == 'running' or Tb > self.world.ambient_K + 2.0

    def post_step(self, dt):
        tubes = self.holding()
        st = self.state('cycle.phase', 'thermal.block_temperature_k', 'thermal.target_k')
        ph = st.get('cycle.phase')
        if ph != self._phase:
            if ph == 'running':
                self.runs.append({'t_start': self.world.backend.now() - dt, 'tubes': [c.id for c in tubes], 't_end': None,
                                  'method': copy.deepcopy(getattr(self.host, 'method', None)), 'max_block_K': None})
            elif self._phase == 'running' and self.runs:
                self.runs[-1]['t_end'] = self.world.backend.now()
                self.runs[-1]['phase'] = ph
            self._phase = ph
        Tb = _num(st.get('thermal.block_temperature_k'))
        if self.runs and self.runs[-1]['t_end'] is None and Tb is not None:
            self.runs[-1]['max_block_K'] = Tb if self.runs[-1]['max_block_K'] is None else max(self.runs[-1]['max_block_K'], Tb)
        for c in tubes:
            if not c.masses:
                continue
            D.solid_acid_step(c, dt, c.temperature_K)
            if c.temperature_K >= D.PD_MIN_K:
                D.acid_step(c, dt, c.temperature_K)
                D.metal_step(c, dt, c.temperature_K)


# ======================================================================== Metrohm 909 UV Digester
UV_IID = 'metrohm_909uv'
UV_SLOTS = ['pos_%d' % i for i in range(1, 13)]
UV_FIT = 'metrohm_909_vessel'
UV_TYPE = 'labware.metrohm_quartz_vessel_12ml'
UV_MAX_FILL_M3 = 12e-6          # manual p.26: at most 12 mL of sample per vessel
UV_ABOUT = ('position %d of the sample holder around the UV lamp (quartz vessels 6.2414.000 only, at most 12 mL each, PTFE stopper on; '
            'all 12 positions filled - water in the unused ones - and the vessel at position 6 holds the temperature sensor in the same '
            'sample; open the UV protective shield to set vessels in or take them out)')
UV_DEMO_ML = 10.0               # the default lab's set: the runtime's contract example (12 tubes of 10 mL, acetone 1e-7 mol at position 6)


class Metrohm909Bridge(_DigestBridge):
    """Metrohm 909 UV Digester (module doc in world/digestion.py section 3 for the chemistry): 12 quartz vessels in the sample holder.
    The runtime's sample set is replaced by the world's vessels (its host_load_world_tubes, 1.2.6) whenever the robot sets a vessel in,
    takes one out or one is filled; until then the default lab's set (the runtime's contract example, 12 x 10 mL) stands in the
    holder as 12 world vessels of the same contents.  The vessels take the runtime's sample temperature (truth.temperature_k, one node
    for all 12) and, while the lamp radiates, the runtime's OH exposure of their position (truth.oh_exposure_mol_s_m3) drives
    digestion.uv_step."""
    slots = {s: {'fits': (UV_FIT,), 'about': UV_ABOUT % (i + 1)} for i, s in enumerate(UV_SLOTS)}
    PASSIVE_SLOTS = tuple(UV_SLOTS)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._exposure = None
        self._phase = None
        if UV_TYPE in world.catalog():
            for i, slot in enumerate(UV_SLOTS):
                cid = 'uv_vessel_%d' % (i + 1)
                if cid in world.containers:
                    continue
                c = world.new_container(cid, UV_TYPE, {'instrument': iid, 'slot': slot},
                                        label='909 demonstration set: %g mL water%s' % (UV_DEMO_ML, ' with a trace of acetone' if i == 5 else ''))
                c.add('water', UV_DEMO_ML * 1e-6 * (S.density('water') or 998.0))
                if i == 5:
                    c.add('acetone', 1e-7 * S.molar_mass('acetone'))

    def _st(self):
        return self.state('cycle.phase', 'cycle.cooldown_s', 'shield.angle_rad', 'truth.temperature_k', 'truth.oh_exposure_mol_s_m3')

    def _busy(self):
        st = self._st()
        return st.get('cycle.phase') == 'running' or (_num(st.get('cycle.cooldown_s')) or 0.0) > 1e-9

    def _check_open(self, what):
        self._refresh()
        st = self._st()
        if st.get('cycle.phase') == 'running':
            raise WorldError('RUNNING', '%s is radiating; the shield stays closed (%s).' % (self.iid, what),
                             'wait for the end of the digestion (`chemlab run %s status`).' % self.iid)
        if (_num(st.get('cycle.cooldown_s')) or 0.0) > 1e-9:
            raise WorldError('COOLING', '%s is still cooling the samples (fan, %.0f s left; manual p.28: wait until the fan switches off).'
                             % (self.iid, _num(st.get('cycle.cooldown_s'))), 'wait for the cooling to end.')
        if (_num(st.get('shield.angle_rad')) or 0.0) < math.pi - 1e-6:
            raise WorldError('SHIELD_CLOSED', 'the UV protective shield of %s is closed (or still turning).' % self.iid,
                             'open it first: `chemlab run %s open shield`.' % self.iid)

    def check_place(self, c, slot):
        if UV_FIT not in c.fits:
            raise WorldError('DOES_NOT_FIT', '%s (%s) does not go into the 909 sample holder: only the quartz vessels 6.2414.000 (normal '
                             'glass does not let the UV through, manual p.27).' % (c.id, c.info.get('name')), 'use a uv_vessel_* quartz vessel.')
        self._check_open('no vessel goes in now')
        if not (c.closure and c.cap == 'on'):
            raise WorldError('NOT_STOPPERED', '%s is open: put its PTFE stopper on first (manual p.27).' % c.id,
                             '`chemlab robot recap %s` (standing on a pad).' % c.id)
        if c.fill_m3() > UV_MAX_FILL_M3 * 1.02:
            raise WorldError('OVERFILL', '%s holds about %.1f mL; at most 12 mL per vessel (manual p.26).' % (c.id, c.fill_m3() * 1e6),
                             'take some out.')

    def check_remove(self, c, slot):
        self._check_open('%s stays in the holder' % c.id)

    def check_fill(self, c, slot):
        raise WorldError('IN_HOLDER', '%s stands in the sample holder of %s.' % (c.id, self.iid),
                         'take it out (shield open), fill it on a pad, put the stopper on and set it back.')

    def check_uncap(self, c, slot):
        raise WorldError('IN_HOLDER', '%s stands in the sample holder: take it out to open it.' % c.id, 'set it on a pad first.')

    def check_reach(self, c, slot, verb):
        raise WorldError('IN_HOLDER', '%s stands in the sample holder: take it out to %s it.' % (c.id, verb), 'set it on a pad first.')

    def _sync(self, why, leaving=None):
        vols = [0.0] * 12
        for c in self.holding():
            if c.id == leaving:
                continue
            i = UV_SLOTS.index(c.location['slot'])
            vols[i] = min(UV_MAX_FILL_M3, c.liquid_volume_phase_m3())
        try:
            r = self.host_call('host_load_world_tubes', volumes_m3=vols)
            self.note(synced=why, volumes_m3=vols, loaded=r.get('loaded'))
        except Exception as exc:                                            # noqa: BLE001 - runtime busy or older than 1.2.6
            self.note(synced=why, refused=str(exc), volumes_m3=vols)
        self._refresh()

    def on_place(self, c, slot):
        self._sync('place %s' % c.id)
        return '%s stands at %s of the sample holder' % (c.id, slot.replace('pos_', 'position '))

    def on_remove(self, c, slot):
        self._sync('remove %s' % c.id, leaving=c.id)

    def environment(self, c, slot):
        T = _num(self.state('truth.temperature_k').get('truth.temperature_k'))
        if T is None:
            return {'target_K': self.world.ambient_K}
        env = {'temperature_K': T}
        if c.closure and c.cap == 'on':
            env['evaporation'] = 'bridge'
        return env

    def active(self):
        return bool(self.holding()) and self._busy()

    def encloses(self, c, slot):
        return (_num(self.state('shield.angle_rad').get('shield.angle_rad')) or 0.0) < 1e-6      # behind the closed UV shield

    def look_extra(self):
        st = self.state('shield.angle_rad', 'cycle.phase', 'cycle.cooldown_s')
        return ['UV shield %s; digestion %s; fan cooling %.0f s left' % (
            'closed' if (_num(st.get('shield.angle_rad')) or 0.0) < 1e-6 else 'open', st.get('cycle.phase'), _num(st.get('cycle.cooldown_s')) or 0.0),
                'all 12 positions must hold a filled vessel (water in unused ones); PTFE stoppers on; manual p.26-27']

    def post_step(self, dt):
        st = self._st()
        exp = st.get('truth.oh_exposure_mol_s_m3') or []
        ph = st.get('cycle.phase')
        if ph != self._phase:
            if ph == 'running':
                self.runs.append({'t_start': self.world.backend.now() - dt, 'method': copy.deepcopy(getattr(self.host, 'method', None)),
                                  'vessels': [c.id for c in self.holding()], 't_end': None})
            elif self._phase == 'running' and self.runs:
                self.runs[-1]['t_end'] = self.world.backend.now()
                self.runs[-1]['phase'] = ph
            self._phase = ph
        if self._exposure is None or len(self._exposure) != len(exp):
            self._exposure = list(exp)
            return
        for c in self.holding():
            i = UV_SLOTS.index(c.location['slot'])
            d = (exp[i] if i < len(exp) else 0.0) - self._exposure[i]
            if d > 0 and c.masses:
                D.uv_step(c, d)
        self._exposure = list(exp)


# ======================================================================== BUCHI HydrolEx H-506
HX_IID = 'buchi_hydrolexh'
HX_VESSELS = ['vessel_%d' % i for i in range(1, 7)]
HX_TUBES = ['tube_%d' % i for i in range(1, 7)]
HX_VESSEL_FIT = 'hydrolex_rack'                # labware.buchi_hydrolex_hydrolysis_vessel (11064547; scripts/labware/digestion_ware.py)
HX_TUBE_FIT = 'hydrolex_coupling'
HX_TRAY = 'hydrolex_tray'
L.register_place(HX_TRAY, 'fume_hood', ['W%d' % k for k in range(1, 7)],
                 'tray beside the HydrolEx H-506 with its six hydrolysis vessels (BUCHI 11064547, scope of delivery)')
RACK_STOCK['hx_vessel'] = ('hx_vessel', 'labware.buchi_hydrolex_hydrolysis_vessel', ['W%d' % k for k in range(1, 7)])
HX_MAX_FILL_M3 = 160e-6         # assumption: the manual's 2 x 50 mL 4 M HCl + sample + Celite, with room left for boiling in a 250 mL vessel
HX_MIN_CELITE_KG = 1e-3         # the manual's 2 g Celite layer (p.20): below 1 g there is no bed for the fat to adsorb on (assumption)
HX_ACIDIC_PH = 5.0              # the manual's pH test (p.22: neutral / acidic); pH paper turns at about 5 (assumption)
# The sand stands in the 500 mL wide-mouth jar of the same family (Thermo 312189-0016, 73 x 168 mm,
# brim 552 mL; the Celite jar's model) instead of the 1 L one (312189-0032, 91 mm body: the hand could hold it by the cap only).  1 kg of dry
# quartz sand takes 0.63-0.67 L (bulk density 1.5-1.6 kg/L: 2.65 kg/L grains, ~40 % voids) and does not fit 500 mL, so the jar holds a 0.5 kg
# portion (0.31-0.33 L, the same fill fraction as 1 kg in the 1 L jar; assumption).  A sample tube takes about 20 g (13 mL).
HX_SAND = ('quartz_sand_jar', 'labware.nalgene_wm_hdpe_500ml', 'H6', 0.5)     # BUCHI quartz sand 0.3-0.9 mm (037689), 0.5 kg in a jar
HX_VESSEL_ABOUT = ('hydrolysis position %d of the rack (a HydrolEx hydrolysis vessel, hydrolex_tray; sample, 2 g Celite 545, 2 x 50 mL '
                   '4 M HCl; manual p.19-20); set vessels in and take them out with the rack up (lever; rack.set_raised), not during a run')
HX_TUBE_ABOUT = ('rubber coupling %d under the rack: the glass sample tube with frit (about 20 g quartz sand under a 2 g Celite 545 layer, '
                 'manual p.20) that the hydrolysate of vessel %d is sucked through')
RACK_STOCK['hx_tube'] = ('hx_tube', 'labware.buchi_hydrolex_sample_tube_frit', ['H%d' % k for k in range(1, 6)])


def hydrophobic(sid):
    """The fat among the undissolved solids: organic matter without a water solubility and not water-miscible (logP > 0 or unknown) -
    what the manual says adsorbs on the Celite (p.10); without a Celite layer it runs through the bare frit, molten at the boil
    (assumption for the rule).  Liquids in the aqueous phase (glycerol ...) run through either way."""
    if not D.organic_like(sid) or S.water_solubility(sid, 298.15) is not None:
        return False
    lp = S.logp(sid)
    return lp is None or lp > 0.0


class HydrolExBridge(_DigestBridge):
    """BUCHI HydrolEx H-506 (held-out maker): the chemical part of a Weibull-Stoldt acid hydrolysis.  Food matrices are not in the world:
    a sample is world substances (e.g. a fat, a sugar, a salt).  The vessels in the rack (vessel_k) are the runtime's positions
    (host_load_world_vessels, 1.0.1: liquid volume, HCl, undissolved solid); with the rack down the runtime heats them to boiling and
    times the hydrolysis, and the world's kinetics templates run in the vessel at the runtime's sample temperature (acid hydrolysis of
    sucrose, of tripalmitin ...; boiling stirs; the rinsing funnel returns the condensate: no evaporation, assumption).  When the runtime
    filters (filtration.start: rack up, vacuum, power off), the share of each vessel the runtime's channel loses goes through the glass
    sample tube in tube_k: undissolved solids stay in the tube's Celite/sand bed (the fat among them only on a Celite layer of at least
    1 g), the liquid phase - water, acid, solutes, miscible liquids - runs to the instrument's waste, except what the bed holds (the
    ledger's cake porosity); a vessel filled with water after a filtration is the runtime's rinse (rinse.add).  The tube's label tells the pH-paper
    result of its last filtrate (manual p.22)."""
    slots = dict([(v, {'fits': None, 'about': HX_VESSEL_ABOUT % (i + 1)}) for i, v in enumerate(HX_VESSELS)] +
                 [(t, {'fits': (HX_TUBE_FIT,), 'about': HX_TUBE_ABOUT % (i + 1, i + 1)}) for i, t in enumerate(HX_TUBES)])
    PASSIVE_SLOTS = tuple(HX_VESSELS + HX_TUBES)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_rack(world, 'mw_vial', 'digitube', 'hx_tube')
        stock_rack(world, 'hx_vessel', place=HX_TRAY)
        cid, tid, pos, kg = HX_SAND
        if RACK in world.places and cid not in world.containers and tid in world.catalog() and \
                world.occupant({'place': RACK, 'position': pos}) is None:
            world.new_container(cid, tid, {'place': RACK, 'position': pos}, label='BUCHI quartz sand 0.3-0.9 mm (037689) for the HydrolEx '
                                'sample tubes', masses={'silica': kg}, cap='on')
        from .ledger import Container
        self.waste = Container('hydrolex_waste', 'instrument_part.hydrolex_waste', capacity_m3=0.01, empty_mass_kg=0.0, closure='screw_cap', cap='on',
                               location={'place': 'inside:%s' % iid, 'position': 'waste'}, label='suction waste of the HydrolEx',
                               temperature_K=world.ambient_K, family='instrument_waste', info={'graspable': False, 'name': 'HydrolEx waste'})
        world.containers[self.waste.id] = self.waste
        self._vol = {}
        self._stage = None

    def _rt(self):
        return self.host

    @staticmethod
    def _pos(slot):
        return int(slot.split('_')[1])

    def _at(self, kind, i):
        return self.world.occupant({'instrument': self.iid, 'slot': '%s_%d' % (kind, i)})

    def check_place(self, c, slot):
        rt = self._rt()
        if slot.startswith('vessel'):
            if HX_VESSEL_FIT not in c.fits:
                raise WorldError('DOES_NOT_FIT', '%s (%s) does not sit in the hydrolysis rack; it takes the HydrolEx hydrolysis vessels.'
                                 % (c.id, c.info.get('name')), 'use an hx_vessel_* vessel (hydrolex_tray, fume hood).')
            if rt.phase == 'running':
                raise WorldError('RUNNING', '%s is running a hydrolysis.' % self.iid, 'wait for it (`chemlab run %s status`).' % self.iid)
            if rt.rack_fraction < 1 - 1e-9:
                raise WorldError('RACK_DOWN', 'the rack of %s is down on the heater.' % self.iid,
                                 'raise it first: `chemlab call %s rack.set_raised --raised true`.' % self.iid)
            if c.fill_m3() > HX_MAX_FILL_M3:
                raise WorldError('OVERFILL', '%s holds about %.0f mL; a hydrolysis takes 100 mL of acid with the sample (manual p.19-20).'
                                 % (c.id, c.fill_m3() * 1e6), 'take some out.')
        else:
            if HX_TUBE_FIT not in c.fits:
                raise WorldError('DOES_NOT_FIT', '%s (%s) does not go into the rubber coupling; it takes the glass sample tube with frit.'
                                 % (c.id, c.info.get('name')), 'use an hx_tube_* tube (digest_rack H1-H5).')
            if rt.stage == 'filtering':
                raise WorldError('FILTERING', '%s is filtering.' % self.iid, 'wait until the hydrolysate has gone through.')

    def check_remove(self, c, slot):
        rt = self._rt()
        if slot.startswith('vessel'):
            if rt.phase == 'running':
                raise WorldError('RUNNING', '%s is running a hydrolysis.' % self.iid, 'wait for it.')
            if rt.rack_fraction < 1 - 1e-9:
                raise WorldError('RACK_DOWN', 'the rack of %s is down on the heater.' % self.iid,
                                 'raise it first: `chemlab call %s rack.set_raised --raised true`.' % self.iid)
        elif rt.stage == 'filtering':
            raise WorldError('FILTERING', '%s is filtering.' % self.iid, 'wait until the hydrolysate has gone through.')

    def check_fill(self, c, slot):
        if slot.startswith('vessel') and self._rt().phase == 'running':
            raise WorldError('RUNNING', '%s is boiling under its rinsing funnel.' % c.id, 'wait for the end of the hydrolysis.')

    def _vessels(self):
        out = []
        for i in range(1, 7):
            v = self._at('vessel', i)
            if v is None:
                continue
            liquid, solid, _ = v.phases()
            vol = sum(m / (S.density(sid) or 1000.0) for sid, m in liquid.items())
            hcl = v.mass('hydrochloric_acid') / S.molar_mass('hydrochloric_acid')
            out.append({'position': i, 'volume_m3': min(vol, 200e-6), 'acid_mol': hcl, 'dry_solid_kg': sum(solid.values())})
        return out

    def _sync(self, why):
        rt = self._rt()
        if rt.phase != 'idle' or rt.rack_fraction < 1 - 1e-9:
            self.note(sync_skipped=why, phase=rt.phase)
            return
        vs = self._vessels()
        try:
            r = self.host_call('host_load_world_vessels', vessels=vs)
            self.note(synced=why, vessels=vs, loaded=r.get('positions'))
            self._vol = {}
        except Exception as exc:                                            # noqa: BLE001 - runtime older than 1.0.1 or refused
            self.note(synced=why, refused=str(exc), vessels=vs)

    def on_place(self, c, slot):
        if slot.startswith('vessel'):
            self._sync('place %s' % c.id)
            return '%s stands at hydrolysis position %d' % (c.id, self._pos(slot))
        return '%s sits in coupling %d' % (c.id, self._pos(slot))

    def on_remove(self, c, slot):
        if slot.startswith('vessel'):
            self._sync('remove %s' % c.id)

    def on_fill(self, c, slot):
        if not slot.startswith('vessel'):
            return None
        rt = self._rt()
        i = self._pos(slot)
        if rt.phase == 'idle':
            self._sync('fill %s' % c.id)
            return None
        ch = rt.channels.get(i)
        if rt.stage == 'filtered' and ch is not None and ch['volume'] <= 1e-12:
            liquid, _, _ = c.phases()
            vol = sum(m / (S.density(sid) or 1000.0) for sid, m in liquid.items())
            if vol <= 0:
                return None
            r = self.ev_invoke('rinse.add', {'position': i, 'volume_m3': min(vol, 150e-6)})
            self.note(rinse=c.id, position=i, volume_m3=vol, status=r.get('status'), error=(r.get('error') or {}).get('code'))
            self._vol[i] = rt.channels[i]['volume']
            if r.get('status') == 'succeeded':
                return 'rinse water in hydrolysis position %d; it goes through the sample tube with the next filtration.start' % i
            return 'the instrument did not take the rinse (%s)' % ((r.get('error') or {}).get('code'))
        return None

    def environment(self, c, slot):
        rt = self._rt()
        if slot.startswith('vessel'):
            ch = rt.channels.get(self._pos(slot))
            if ch is not None and rt.rack_fraction < 0.5:
                T = float(ch['temperature'])
                boil = float((rt.plant or {}).get('sample_boiling_K') or 373.15)
                return {'temperature_K': T, 'evaporation': 'bridge', 'stirred': T >= min(boil, 373.15) - 1.0}
        return {'target_K': self.world.ambient_K}

    def active(self):
        rt = self._rt()
        return bool(self.holding()) and (rt.phase == 'running' or rt.stage == 'filtering' or
                                         (rt.rack_fraction < 0.5 and rt.heater > self.world.ambient_K + 5))

    def look_extra(self):
        rt = self._rt()
        return ['power %s; heater %s; rack %s; phase %s, stage %s; vacuum %s' % (
            'on' if rt.powered else 'off', rt.mode, 'up' if rt.rack_fraction >= 1 - 1e-9 else 'down', rt.phase, rt.stage,
            'on' if rt.vacuum else 'off'),
            'filtration: rack up, heater off, vacuum on, then `chemlab call buchi_hydrolexh filtration.start`; rinse: water into the vessel, '
            'filtration.start again; the tube label shows the pH-paper result of its last filtrate']

    def post_step(self, dt):
        rt = self._rt()
        if rt.stage != self._stage:
            self.note(stage=rt.stage, phase=rt.phase, elapsed_s=rt.elapsed_s)
            if rt.phase == 'running' and (not self.runs or self.runs[-1].get('t_end') is not None):
                self.runs.append({'t_start': self.world.backend.now() - dt, 'vessels': [v['position'] for v in self._vessels()],
                                  'method': copy.deepcopy(getattr(rt, 'method', None)), 't_end': None})
            if rt.phase in ('succeeded', 'cancelled', 'failed') and self.runs and self.runs[-1].get('t_end') is None:
                self.runs[-1].update(t_end=self.world.backend.now(), phase=rt.phase, hydrolysis_s=rt.elapsed_s)
            self._stage = rt.stage
        for i, ch in rt.channels.items():
            now = float(ch['volume'])
            prev = self._vol.get(i, now)
            if now < prev - 1e-15 and rt.stage in ('filtering', 'filtered'):
                self._filter(i, (prev - now) / prev if prev > 0 else 1.0, now <= 1e-12)
            self._vol[i] = now

    def _filter(self, i, frac, last):
        v, t = self._at('vessel', i), self._at('tube', i)
        if v is None:
            return
        frac = 1.0 if last else max(0.0, min(1.0, frac))
        parcel = {sid: kg * frac for sid, kg in v.masses.items() if S.ledger_phase(sid, v.temperature_K) != 'gas'}
        for sid, kg in parcel.items():
            v.add(sid, -min(kg, v.mass(sid)))
        if t is None:
            self.waste.put(parcel)
            self.note(filtered=i, tube=None, to_waste_kg=sum(parcel.values()), why='no sample tube in the coupling: the hydrolysate ran to waste')
            return
        bed = t.mass('celite_545') >= HX_MIN_CELITE_KG
        t.put(parcel)
        liquid, solid, _ = t.phases()
        held = 0.4 * sum(m / (S.density(sid) or 2000.0) for sid, m in solid.items())      # ledger CAKE_POROSITY: the bed stays wet
        vol = sum(m / (S.density(sid) or 1000.0) for sid, m in liquid.items())
        f_out = max(0.0, 1.0 - held / vol) if vol > 0 else 0.0
        out = {sid: kg * f_out for sid, kg in liquid.items()}               # the liquid phase, solutes and miscible liquids, runs through
        if not bed:                                     # no Celite layer: the fat (molten at the boil) runs through the bare frit
            for sid, kg in solid.items():
                if hydrophobic(sid):
                    out[sid] = out.get(sid, 0.0) + kg
        for sid, kg in out.items():
            t.add(sid, -min(kg, t.mass(sid)))
        self.waste.put(out)
        if last:
            liq, _, _ = t.phases()
            vl = sum(m / (S.density(sid) or 1000.0) for sid, m in liq.items())
            c_h = (t.mass('hydrochloric_acid') / S.molar_mass('hydrochloric_acid')) / (vl * 1e3) if vl > 0 else 0.0
            ph = -math.log10(c_h + 1e-7)                 # strong acid + the water's own 1e-7 mol/L (pH paper reads at most neutral)
            t.label = 'glass sample tube after filtration at position %d; pH paper of the last filtrate: %s' % (
                i, 'acidic (red)' if ph < HX_ACIDIC_PH else 'neutral')
            self.note(filtered=i, tube=t.id, last=True, ph=ph, celite_bed=bed)


# ======================================================================== robot verb: fill to a graduation mark
CLASS_A_50ML_TOL_M3 = 0.25e-6       # ASTM E1272 Class A, 50 mL graduated cylinder (Kimble KIMAX 20026-50 listing)
SET_MENISCUS_S = 30.0               # assumption: the last millilitre by dropping pipette


def fill_to_mark(world, robot, verb, pos, opts):
    from .robot import _volume
    if len(pos) != 1 or not opts.get('mark'):
        raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot fill-to-mark VESSEL --mark VOLUME (e.g. --mark 50mL); hold the liquid '
                                          'to fill with (an open bottle of water) and stand at the vessel\'s station.')
    src = robot._held()
    dst = world.container(pos[0])
    if dst.id == src.id:
        raise WorldError('SAME_CONTAINER', 'cannot fill %s from itself.' % dst.id)
    try:
        grad = (world.type_info(dst.type_id).get('graduation') or {})
    except WorldError:
        grad = {}
    marks = grad.get('marks_m3') or []
    if not marks:
        raise WorldError('NO_GRADUATION', '%s (%s) has no certified graduation marks to fill to.' % (dst.id, dst.info.get('name')),
                         'fill a graduated vessel (e.g. a DigiTUBE 50 mL), or measure the volume with a pipette or the balance.')
    mark = _volume(opts['mark'], 'mark')
    hit = [m for m in marks if abs(m - mark) <= 1e-9 + 1e-6 * m]
    if not hit:
        raise WorldError('NO_SUCH_MARK', '%s has marks at %s mL only.' % (dst.id, ', '.join('%g' % round(m * 1e6, 3) for m in marks)),
                         'choose one of them.')
    mark = hit[0]
    robot._here(dst, 'fill')
    robot._vessel(src, 'pour')
    robot._vessel(dst, 'fill')
    robot._open(src)
    robot._open(dst)
    if dst.location.get('instrument'):
        b = world.bridges[dst.location['instrument']]
        b.check_fill(dst, dst.location.get('slot'))
        b.check_fill_from(dst, dst.location.get('slot'), src)
    have_dst = dst.fill_m3()
    if have_dst > mark + 1e-9:
        raise WorldError('OVER_MARK', '%s already holds more than %g mL.' % (dst.id, round(mark * 1e6, 3)),
                         'choose a higher mark (or start again with less).')
    tol = CLASS_A_50ML_TOL_M3 * mark / 50e-6
    err = max(-tol, min(tol, world.rng.gauss(0.0, tol / 2.0)))
    want = max(0.0, mark + err - have_dst)
    have = src.liquid_volume_phase_m3()
    if have < want:
        raise WorldError('NOT_ENOUGH_LIQUID', '%s holds about %.1f mL; %.1f mL are needed to reach the mark.' % (src.id, have * 1e6, want * 1e6),
                         'take a fuller bottle.')
    parcel = robot._take_liquid(src, want, 'upper')
    T_parcel = src.temperature_K
    robot._spend(L.DURATION_S['pour_base'] + L.DURATION_S['pour_per_ml'] * want * 1e6 + SET_MENISCUS_S, verb,
                 {'from': src.id, 'to': dst.id, 'mark_m3': mark, 'delivered_kg': parcel, 'final_fill_m3': None})
    spilled = robot._receive(src, dst, parcel, verb, T_parcel)
    robot.actions[-1]['detail']['final_fill_m3'] = dst.fill_m3()
    robot._hood_rule(src, 'pour')
    dst.agent_log.append('filled to the %g mL mark from %s' % (round(mark * 1e6, 3), src.id))
    dst.label = dst.label if dst.label and not dst.label.startswith('clean, empty') else 'mixture made in this lab'
    if dst.location.get('instrument'):
        world.bridges[dst.location['instrument']].on_fill(dst, dst.location.get('slot'))
    return 'filled %s to the %g mL mark from %s%s' % (dst.id, round(mark * 1e6, 3), src.id, '; some liquid spilled' if spilled else '')


register_robot_verbs({'fill-to-mark': fill_to_mark},
                     help_lines=('  fill-to-mark VESSEL --mark V   fill an open graduated vessel (DigiTUBE) up to a mark from the open '
                                 'container you hold (Class A marks)',))
BRIDGES.update({MW_IID: Multiwave7101Bridge, DP_IID: DigiPrepBridge, UV_IID: Metrohm909Bridge, HX_IID: HydrolExBridge})
