"""Extraction and preparative separation in the material world: Biotage Extrahera Classic (SPE).

More instruments of the group (SFT-110 SFE, PCCell ED 64002, Gilson CPC 250, BUCHI SpeedExtractor E-916) follow in this module.

Biotage Extrahera Classic - positive-pressure SPE workstation
-----------------------------------------------------------
Runtime: scripts/basic40_runtime_vacuum.py ExtraheraHost (asset 1.3.2).  The class verb ``method load=.. wash=.. elute=..`` /
``start`` drive its CHEM-031 path: three strokes (load, wash, elute) of at most 1 mL each (x repetitions) aspirated from named deck
positions, dispensed onto the column and pushed through by the positive-pressure manifold - load and wash to the flow-through
(waste), elute to the collection plate.  The runtime keeps a lumped liquid balance only; this bridge couples it to the ledger:

* **Positions** (world slots, ``look biotage_extrahera_classic``): ``load`` - a 13 x 100 mm test tube in the 24-position sample
  rack (deck position 4; the Extrahera takes 24-position sample racks for 12 x 75, 16 x 75, 18 x 75, 13 x 100 and 16 x 100 mm test
  tubes, user manual 414158 PDF p.5): Chromatography Direct TT-B-13100 tubes; ``wash`` / ``elute`` - solvent bottles on two inlets
  (DURAN GL 45 bottles; the Extrahera Solvent Safety Kit 414579 is GL-45 caps with filter on 1 L bottles, Extrahera catalogue);
  ``collection`` - a 12 x 75 mm tube in the 24-position collection rack on carousel position A (manual p.5: collection racks for 12 x
  75, 16 x 75, 18 x 75 mm tubes; carousel A-C collection, D flow-through): Falcon 352052 12 x 75 mm tubes.  Spare positions of the
  same racks (``sample_2..4``, ``collection_2..4``) hold clean tubes.  The deck positions the method names are the runtime's
  ``deck.solvent_positions`` (default load, wash, elute); a position with a container in its slot is the container; one without
  keeps the lab's own reservoir of the default set-up (not in the ledger; a task world turns them off: world spec
  ``{"biotage_extrahera_classic": {"lab_reservoirs": false}}``).
* **Liquid** - every transfer the runtime makes is read back in order (host ``world_take_log``, asset 1.3.2): what is aspirated
  from a position is taken from its container (ledger take_liquid: the liquid phase, every species in proportion), carried in the
  pipette, dispensed above the column and, when the manifold drains it, pushed through the column's sorbent bed
  (world/sorption.py: plate model, retention from cited log P / pKa, pH of the liquid) to the flow-through or into the collection
  tube.  Before a run the runtime's source inventories are set to the liquid that stands in the containers (host
  ``world_set_sources``), so a run that needs more than is there fails as on the instrument.
* **Column** - deck position 3 carries a 24-position rack of ISOLUTE C18 100 mg / 3 mL tabless columns (Biotage 220-0010-BG;
  world/sorption.SORBENTS); every method start takes a fresh column (the runtime's 1.0 path processes one sample); what stays
  on it is recorded (truth()).  World spec option ``sorbent`` chooses another SORBENTS entry.
* **Door** - the robot reaches the deck only with the door open (manual p.4: the door closes the working area; the run needs it
  closed: ``chemlab run biotage_extrahera_classic open door`` / ``close door``), never during a run.
* Flow-through (waste) and the solvent lines are the lab's plumbing; what reaches them is recorded for the evaluator.
"""
import math
import os

from . import sorption as SP
from . import substances as S
from . import written as NW
from .bridges import BRIDGES, Bridge
from .world import WorldError

ML = 1e-6


def _vol(masses):
    return sum(m / (S.density(sid) or 1000.0) for sid, m in masses.items() if m > 0)


def _liquid(c):
    liquid, _, _ = c.phases()
    return liquid


def _scale(parcel, f):
    return {s: m * f for s, m in parcel.items() if m * f > 0}


def _add(into, parcel):
    for s, m in parcel.items():
        if m > 0:
            into[s] = into.get(s, 0.0) + m


def _sub(frm, parcel):
    for s, m in parcel.items():
        v = frm.get(s, 0.0) - m
        if v > 1e-18:
            frm[s] = v
        else:
            frm.pop(s, None)


# ======================================================================== Biotage Extrahera Classic
SPE_IID = 'biotage_extrahera_classic'
SPE_SAMPLE_TUBE = 'labware.chromatographydirect_tt_b_13100'    # 13 x 100 mm borosilicate, 10 mL (catalog)
SPE_COLLECT_TUBE = 'labware.falcon_352052_tube_12x75'          # 12 x 75 mm, 5 mL (catalog)
SPE_DOOR_TEXT = 'the door of the Extrahera is closed (the robot reaches the deck only with it open; manual PDF p.4; it opens with the positive pressure set to 0)'
SPE_RACK_COLUMNS = 24          # one 24-position column rack in deck position 3 (manual p.5)
# CHEMLAB_SPE_RACK_PERSON=1, 0 = before: the sample rack and the collection rack are loaded and
# unloaded by a person (world/bridges_spe_rack.py: `chemlab robot person-rack-out / person-rack-in`).  A rack that is out has its tubes in
# the 13 mm tube rack at the fume hood: its positions keep their names, the door does not matter for them, and no run starts.
SPE_RACK_PERSON = os.environ.get('CHEMLAB_SPE_RACK_PERSON', '1') == '1'
SPE_RACKS = {'sample_rack': ('load', 'sample_2', 'sample_3', 'sample_4'),
             'collection_rack': ('collection', 'collection_2', 'collection_3', 'collection_4')}
SPE_RACK_NAMES = {'sample_rack': 'sample rack (deck position 4)', 'collection_rack': 'collection rack (carousel A)'}
SPE_RACK_OUT_AT = 'in the 13 mm tube rack on the bench row of the fume hood station (outside the instrument)'


def _spe_slots():
    rack = ('sample rack (deck position 4, 24 positions for 13 x 100 mm test tubes, Extrahera manual PDF p.5)')
    coll = ('collection rack on carousel position A (24 positions for 12 x 75 mm test tubes, manual p.5)')
    s = {'load': {'fits': ('tube_13x100mm',),
                  'about': 'the load position: a 13 x 100 mm tube in the %s; the method\'s load step aspirates the sample from it '
                           '(at most 1 mL per stroke x repetitions) onto the column; load and wash drain to the flow-through '
                           '(carousel D).  Column rack in deck position 3: ISOLUTE C18 100 mg / 3 mL tabless columns (220-0010-BG), '
                           'a fresh column for every run' % rack},
         'wash': {'fits': ('bottle',),
                  'about': 'solvent bottle on the inlet the method\'s wash step reads (deck position "wash"; GL 45 bottle, the '
                           'Solvent Safety Kit caps let the line through the cap)'},
         'elute': {'fits': ('bottle',),
                   'about': 'solvent bottle on the inlet the method\'s elute step reads (deck position "elute")'},
         'collection': {'fits': ('tube_12x75',),
                        'about': 'the %s: the elute step drains into the tube here; without a tube the eluate runs onto the '
                                 'carousel' % coll}}
    for k in range(2, 5):
        s['sample_%d' % k] = {'fits': ('tube_13x100mm',), 'about': 'spare position of the %s' % rack}
        s['collection_%d' % k] = {'fits': ('tube_12x75',), 'about': 'spare position of the %s' % coll}
    return s


class ExtraheraBridge(Bridge):
    slots = _spe_slots()
    PASSIVE_SLOTS = tuple(slots)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.opts = dict((world.spec.get(iid) or {}) if isinstance(world.spec.get(iid), dict) else {})
        self.sorbent = self.opts.get('sorbent') or 'isolute_c18'
        if self.sorbent not in SP.SORBENTS:
            self.sorbent = 'isolute_c18'
        self.iid_rt = self.inst.entry.get('instance_id') or iid
        self.pipette = {}                   # liquid in the pipette tip {sid: kg}
        self.above = {}                     # liquid dispensed onto the column, not yet drained
        self.bed = None                     # sorption.SPEBed of the column in use
        self.columns_used = 0
        self.columns = []                   # [{'n', 'sorbent', 'held_kg', 'passed_m3', 't'}] used columns (evaluator)
        self.waste = {}                     # {sid: kg} that went to the flow-through (evaluator)
        self.spilled = {}
        self.fate = {}                      # per run: {'loaded', 'load_waste', 'wash_waste', 'eluted'} by species
        self.coupled = set()                # deck positions whose source is a world container
        self.racks = {r: 'in' for r in SPE_RACKS}       # 'in' the instrument / 'out' (unloaded by a person)
        self._phase = None
        try:
            self.host_call('world_attach', instance_id=self.iid_rt)
        except Exception as exc:                                            # noqa: BLE001 - an older runtime: no coupling
            self.note(attach_failed=str(exc))
        self._stock()
        if self.opts.get('lab_reservoirs') is False:
            self._set_sources({p: 0.0 for p in self._positions()}, 'task world: the lab reservoirs of the default set-up are empty')

    # ---------------------------------------------------------------- set-up
    def _stock(self):
        for slot, tid in [('collection', SPE_COLLECT_TUBE)] + [('sample_%d' % k, SPE_SAMPLE_TUBE) for k in range(2, 5)] + \
                [('collection_%d' % k, SPE_COLLECT_TUBE) for k in range(2, 5)]:
            if tid not in self.world.catalog() or self.holding(slot):
                continue
            cid = 'spe_%s_tube' % slot if slot.startswith('collection') else 'spe_%s_tube' % slot
            if cid in self.world.containers:
                continue
            self.world.new_container(cid, tid, {'instrument': self.iid, 'slot': slot},
                                     label='clean, empty %s' % (self.world.catalog()[tid].get('name_en') or tid))

    def _positions(self):
        return list(self.ev('deck.solvent_positions').get('deck.solvent_positions') or [])

    def _rt_inst(self):
        return self.host._instances[self.iid_rt]

    def _running(self):
        ev = self.ev('operation.active_id')
        return bool(ev.get('operation.active_id'))

    def _door_open(self):
        ms = self.ev('manual.state').get('manual.state') or {}
        return ms.get('door') == 'open'

    def _set_sources(self, vols, why):
        try:
            self.host_call('world_set_sources', instance_id=self.iid_rt, sources_m3=vols, evidence='chemlab world: ' + why)
        except Exception as exc:                                            # noqa: BLE001
            self.note(set_sources_failed=str(exc), sources=vols)
            return False
        return True

    def _sync_sources(self):
        """Every deck position with a container in its slot gets the container's liquid volume; a position whose container left
        gets 0 (it was the container); the others keep the lab reservoir."""
        vols = {}
        for p in self._positions():
            held = self.holding(p) if p in self.slots else []
            if held:
                vols[p] = _vol(_liquid(held[0]))
                self.coupled.add(p)
            elif p in self.coupled:
                vols[p] = 0.0
        if vols:
            self._set_sources(vols, 'liquid in the containers at the deck positions')
        return vols

    # ---------------------------------------------------------------- the robot at the deck
    def _check_access(self, what):
        if self._running():
            raise WorldError('BUSY', '%s is running a method: %s.' % (self.iid, what), 'wait for the run to end (`chemlab run %s status`).' % self.iid)
        if not self._door_open():
            raise WorldError('DOOR_CLOSED', SPE_DOOR_TEXT + '.', 'open it: `chemlab run %s open door`.' % self.iid)

    def rack_out(self, slot):
        """The rack of this position when a person has it out of the instrument, else None."""
        if not SPE_RACK_PERSON:
            return None
        return next((r for r, slots in SPE_RACKS.items() if slot in slots and self.racks.get(r) == 'out'), None)

    def check_place(self, c, slot):
        super().check_place(c, slot)
        if self.rack_out(slot):
            return
        self._check_access('nothing goes onto the deck now')

    def check_remove(self, c, slot):
        if self.rack_out(slot):
            return
        self._check_access('nothing comes off the deck now')

    def check_fill(self, c, slot):
        if self.rack_out(slot):
            return
        self._check_access('the deck is closed')

    def check_reach(self, c, slot, verb):
        if self.rack_out(slot):
            return
        self._check_access('the deck is closed')

    def on_place(self, c, slot):
        if slot in self._positions():
            self.coupled.add(slot)
            v = _vol(_liquid(c))
            return '%s stands at deck position %s (%.2g mL of liquid there)' % (c.id, slot, v * 1e6)
        if slot == 'collection':
            return '%s is in the collection rack (carousel A): the elute step drains into it' % c.id
        return '%s is in a spare rack position' % c.id

    def on_remove(self, c, slot):
        if slot == 'collection':
            try:
                out = self.host_call('world_empty', instance_id=self.iid_rt, names=['collection'], evidence='chemlab world: collection tube taken')
                self.note(collection_taken=c.id, runtime_volume_m3=(out or {}).get('collection'))
            except Exception as exc:                                        # noqa: BLE001
                self.note(collection_empty_failed=str(exc))

    def active(self):
        return self._running()

    def look_extra(self):
        out = ['door %s; %s; column rack (deck 3): ISOLUTE C18 100 mg / 3 mL, %d used so far' % (
            'open' if self._door_open() else 'closed', 'a run is going' if self._running() else 'no run', self.columns_used)]
        if SPE_RACK_PERSON:
            out.append('; '.join('%s: %s' % (SPE_RACK_NAMES[r], 'in the instrument' if self.racks.get(r) != 'out' else
                                             'out - its tubes stand ' + SPE_RACK_OUT_AT) for r in SPE_RACKS))
        return out

    # ---------------------------------------------------------------- runs
    def before_invoke(self, cap, args):
        if cap in ('method.start', 'run.start', 'sample.aspirate'):
            if self._running():
                return
            out = [r for r in SPE_RACKS if self.racks.get(r) == 'out'] if SPE_RACK_PERSON else []
            if out:
                raise WorldError('RACK_OUT', 'the %s of %s %s out of the instrument (unloaded; the tubes stand %s): no run starts.' % (
                    ' and the '.join(SPE_RACK_NAMES[r] for r in out), self.iid, 'is' if len(out) == 1 else 'are', SPE_RACK_OUT_AT),
                    'a person loads it again: `chemlab robot person-rack-in %s:%s`.' % (self.iid, out[0]))
            self._sync_sources()
            if cap in ('method.start', 'run.start'):
                self._new_column(cap)

    def _new_column(self, cap):
        if self.bed is not None:
            self.columns.append({'n': self.columns_used, 'sorbent': self.bed.sorbent, 'held_kg': self.bed.held(),
                                 'passed_m3': self.bed.passed_m3, 't': self.world.backend.now()})
        self.columns_used += 1
        self.bed = SP.SPEBed(self.sorbent)
        self.pipette, self.above = {}, {}
        self.fate = {}
        self._phase = 'running'
        try:
            out = self.host_call('world_empty', instance_id=self.iid_rt, names=['waste'], evidence='chemlab world: flow-through emptied')
        except Exception:                                                   # noqa: BLE001
            out = None
        steps = [dict(s) for s in (self._rt_inst().method or [])] if cap == 'method.start' else None
        self.note(run_started=cap, column=self.columns_used, sorbent=self.sorbent, steps=steps,
                  positions={p: (self.holding(p)[0].id if p in self.slots and self.holding(p) else None) for p in self._positions()},
                  collection=(self.holding('collection')[0].id if self.holding('collection') else None),
                  waste_emptied_m3=(out or {}).get('waste'))

    def _current_phase(self):
        return self.ev('method.phase').get('method.phase')

    def post_step(self, dt):
        try:
            log = self.host_call('world_take_log', instance_id=self.iid_rt)
        except Exception:                                                   # noqa: BLE001
            return
        for rec in log or []:
            src, dst, m3 = rec[0], rec[1], float(rec[2])
            self._move(src, dst, m3, rec[3] if len(rec) > 3 else self._current_phase())
        if self.bed is not None and self._phase != 'done' and not self._running() and self.fate:
            self._phase = 'done'
            self.note(run_ended=True, column=self.columns_used, fate=self.fate, held_kg=self.bed.held())
        elif self._running():
            self._phase = 'running'

    def _take_from_position(self, pos, m3):
        held = self.holding(pos) if pos in self.slots else []
        if not held:
            return {}, 'lab_reservoir'
        c = held[0]
        got = c.take_liquid(m3)
        return got, c.id

    def _route(self, dst, parcel, phase):
        if not parcel:
            return
        if dst == 'pipette':
            _add(self.pipette, parcel)
        elif dst == 'extraction':
            _add(self.above, parcel)
        elif dst == 'waste':
            _add(self.waste, parcel)
            key = 'wash_waste' if phase == 'wash' else 'load_waste' if phase in ('load', None, 'idle') else '%s_waste' % phase
            self._fate_add(key, parcel)
        elif dst == 'collection':
            held = self.holding('collection')
            if not held:
                _add(self.spilled, parcel)
                self.world.event('spill', container=None, where='%s:collection' % self.iid, why='no collection tube in carousel A',
                                 spilled_kg=dict(parcel))
            else:
                c = held[0]
                room = (c.capacity_m3 or 0.0) - c.fill_m3()
                v = _vol(parcel)
                if c.capacity_m3 and v > room + 1e-12:
                    f = max(0.0, room) / v
                    keep, lost = _scale(parcel, f), _scale(parcel, 1 - f)
                    c.put(keep)
                    _add(self.spilled, lost)
                    self.world.event('spill', container=c.id, why='%s overflowed in the collection rack of %s' % (c.id, self.iid),
                                     spilled_kg=lost)
                else:
                    c.put(parcel)
            self._fate_add('eluted', parcel)
        elif dst == 'sample':                                               # touch-screen pretreatment into the sample position
            held = self.holding('load')
            if held:
                held[0].put(parcel)
        else:
            _add(self.waste, parcel)

    def _fate_add(self, key, parcel):
        d = self.fate.setdefault(key, {})
        for s, m in parcel.items():
            if s not in SP.EULENTS:
                d[s] = d.get(s, 0.0) + m

    def _move(self, src, dst, m3, phase):
        if src.startswith('source:') or src not in ('pipette', 'extraction', 'waste', 'collection', 'sample'):
            pos = src[7:] if src.startswith('source:') else src
            if pos == 'sample':
                pos = 'load'
            parcel, frm = self._take_from_position(pos, m3)
            if frm != 'lab_reservoir':
                self._fate_add('loaded' if phase in ('load', None, 'idle') and pos == 'load' else 'from_%s' % pos, parcel)
            self._route(dst, parcel, phase)
            return
        if src == 'pipette':
            v = _vol(self.pipette)
            f = 1.0 if v <= m3 * (1 + 1e-9) or v <= 0 else m3 / v
            parcel = _scale(self.pipette, f)
            _sub(self.pipette, parcel)
            self._route(dst, parcel, phase)
            return
        if src == 'extraction':                                             # drained through the column
            v = _vol(self.above)
            f = 1.0 if v <= m3 * (1 + 1e-9) or v <= 0 else m3 / v
            parcel = _scale(self.above, f)
            _sub(self.above, parcel)
            if self.bed is None:
                self.bed = SP.SPEBed(self.sorbent)
                self.columns_used += 1
            eff = self.bed.push(parcel) if parcel else {}
            self._route(dst, eff, phase)
            return

    # ---------------------------------------------------------------- evaluator
    def truth(self):
        return {'sorbent': self.sorbent, 'columns_used': self.columns_used, 'bed': self.bed.state() if self.bed else None,
                'used_columns': list(self.columns), 'waste_kg': dict(self.waste), 'spilled_kg': dict(self.spilled), 'fate': dict(self.fate),
                'pipette_kg': dict(self.pipette), 'above_kg': dict(self.above)}


BRIDGES[SPE_IID] = ExtraheraBridge


# ======================================================================== Supercritical Fluid Technologies SFT-110 (SFE)
SFE_IID = 'sft_sft110'
SFE_BASKET_FAMILY = 'sample_basket'      # labware.sft_sample_basket_100ml (scripts/labware/sep_ware.py)
SFE_ALIASES = {}                          # world substance id -> SFT library name, where the lower-cased name is not the id
SFE_BY_HAND = os.environ.get('CHEMLAB_SFE_BY_HAND', '1') == '1'
"""the robot opens and closes the extraction vessel itself, as the operator does by hand -
the oven cover up (`open door`: the runtime's door.set_angle, now agent-visible), the vessel's screw cap off and set aside (the cap is a
loose part of its own, sft_vessel_cap, moved with `robot pick` / `robot place`), the basket in or out, the cap back on, the cover down.
Sources (local copies, Chemistry-Sim/references/manuals/sft_sft110): series brochure PDF p.4 (photo inside the oven: the cover lifted,
the vessel top free), "Replacing Vessel O-Rings" PDF p.1 steps 5-6 (the vessel cover is threaded into the vessel body until the threads
bottom out: a screw cap taken off by hand), technical FAQ (single-ended vessels open on one end, one cap).  The bridge no longer opens or
closes anything inside a basket place / take; it refuses factually what the closed vessel does not allow.  CHEMLAB_SFE_BY_HAND=0: as
before (the bridge opens the cover and lifts the cap around a basket place / take, no cap part)."""
SFE_CAP = 'sft_vessel_cap'                # the extraction vessel's screw cap, a loose part
SFE_CAP_FAMILY = 'sft_vessel_cap'
SFE_CAP_KG = 0.35                         # ASSUMPTION: stainless cap O 57 x 22 mm with its top fitting (the rebuilt asset's vessel_cap, from
                                          # the brochure p.4 photo's scale; SFT publishes no drawing or mass of the vessel cover)
SFE_SLOT_CAP, SFE_SLOT_REST = 'vessel_cap', 'cap_rest'
SFE_COVER_OPEN_RAD = 1.0                  # the runtime's own reach rule for the vessel (cap.set_lift / sample.configure need door >= 1 rad)


def sfe_library():
    """{world substance id: SFT-110 library substance_id} for the library compounds the world table has (by name)."""
    import json as _json
    p = S.REACTIONS_DIR / 'sft_sft110_solubility_library' / 'templates.json'
    out = {}
    for t in _json.loads(p.read_text(encoding='utf-8'))['templates']:
        key = (t.get('name') or '').strip().lower().replace(' ', '_').replace('-', '_')
        for sid in (key, SFE_ALIASES.get(key)):
            if sid and S.known(sid):
                out[sid] = t['substance_id']
    return out


def sfe_cap_part(world, iid):
    """The extraction vessel's screw cap as a ledger container the robot picks and places (it holds no matter; part of the instrument,
    not in the labware catalog - the pattern of bridges_spectroscopy.mq_cover_part).  It is on the vessel at the start."""
    from .ledger import Container
    c = world.containers.get(SFE_CAP)
    if c is not None:
        return c
    c = Container(SFE_CAP, 'instrument_part.%s' % SFE_CAP, capacity_m3=0.0, empty_mass_kg=SFE_CAP_KG, closure=None,
                  location={'instrument': iid, 'slot': SFE_SLOT_CAP}, label='screw cap of the SFT-110 100 mL extraction vessel',
                  temperature_K=world.ambient_K, family=SFE_CAP_FAMILY,
                  info={'graspable': True, 'name': 'SFT-110 extraction vessel cap', 'brim_capacity_m3': 0.0, 'interior': {}, 'part_of': iid})
    world.containers[SFE_CAP] = c
    return c


_SFE_VESSEL_ABOUT = ('100 mL extraction vessel in the oven (vessels with 5 um frits, spec sheet PDF p.2): the SS 30-mesh sample basket '
                     'with the dry solid sample goes in here, from the top%s; one extractable is modelled per run (pure CO2 at the measured '
                     '40 C isotherms); the method is set before the basket goes in')
_SFE_SLOTS = {'vessel': {'fits': (SFE_BASKET_FAMILY,),
                         'about': _SFE_VESSEL_ABOUT % (' (the robot opens the oven door and lifts the vessel cap, which needs the vessel vented '
                                                       'and below 50 C, and closes both after)')},
              'collection': {'fits': ('vial', 'tube', 'test_tube', 'bottle', 'collection_vial'),
                             'about': 'collection vial at the restrictor outlet (externally mounted collection vessel, spec sheet PDF p.2): an '
                                      'open vial or tube here receives the extract as the CO2 expands'}}
if SFE_BY_HAND:
    _SFE_SLOTS['vessel'] = {'fits': (SFE_BASKET_FAMILY,),
                            'about': _SFE_VESSEL_ABOUT % (', under the oven cover (hinged at the rear: `door`) and the vessel\'s screw cap '
                                                          '(sft_vessel_cap, a loose part; series brochure p.4, O-ring sheet p.1)')}
    _SFE_SLOTS[SFE_SLOT_CAP] = {'fits': (SFE_CAP_FAMILY,), 'about': 'the screw cap\'s place on the extraction vessel (sft_vessel_cap; threaded '
                                                                   'into the vessel body by hand until the threads bottom out, O-ring sheet p.1)'}
    _SFE_SLOTS[SFE_SLOT_REST] = {'fits': (SFE_CAP_FAMILY,), 'about': 'the flat top of the temperature-controller housing beside the oven '
                                                                    'column: where the vessel cap (sft_vessel_cap) is set down while the vessel '
                                                                    'is open (the documents name no place: an assumption)'}


class SFT110Bridge(Bridge):
    """SFT-110 SFE (runtime scripts/asset_runtime/sft_sft110.py, asset 1.1.4).  The 100 mL extraction vessel takes the SFT sample basket
    (SS, 30 mesh, with lid - SFT-110 brochure PDF p.3) with a dry solid sample; the runtime models one solute from its measured 313.15 K
    solubility isotherms (pure CO2, Span-Wagner EOS via CoolProp) over an inert bed.  Placing the basket (only into the open vessel, and
    only when it is vented and cool - the runtime's handling rule) registers the main extractable of the basket with the runtime
    (evaluator sample.configure: substance, solute mass, inert matrix = the rest of the solid); taking the basket out unloads it
    (host_unload_sample) and books what is left.  During a run the basket's ledger follows the runtime's residue; the solute the runtime
    collects goes into the collection vial at the restrictor outlet (spec sheet PDF p.2: externally mounted collection vessel) - without
    one it is spilled on the bench.  The restrictor deposit and the solute still dissolved in the CO2 stay in the instrument (recorded).

    who opens the vessel.  The robot does, with explicit steps: `chemlab run
    sft_sft110 open door` lifts the oven cover (the runtime's door.set_angle, now agent-visible; open = its 1.5 rad stop), the vessel's
    screw cap sft_vessel_cap is taken off (`robot pick sft_vessel_cap`) and set down beside the instrument (slot ``cap_rest``), the basket
    goes in or comes out (slot ``vessel``), the cap goes back on (slot ``vessel_cap``) and `close door` lowers the cover.  Facts refused
    (no hints): a basket into / out of the vessel while the cover stands over it (COVER_CLOSED) or the cap is on it (VESSEL_CLOSED); the cap
    off or on while the cover stands over it (COVER_CLOSED); the cap off a pressurized / hot / running vessel (the runtime's handling rule,
    as before); a run started on the open vessel (VESSEL_OPEN: it holds no pressure).  The runtime's own cap flag (its first-version
    70 mm teaching lift, cap.lift_m) is moved by this bridge alone, only for the moment a sample is registered or unloaded (as the
    minispec's lid flag, MQ20Bridge); it says nothing about the loose cap."""
    slots = _SFE_SLOTS
    PASSIVE_SLOTS = ('collection', SFE_SLOT_CAP, SFE_SLOT_REST) if SFE_BY_HAND else ('collection',)
    MAX_LIQUID_FRACTION = 0.01        # a "dry" sample: at most 1 % of its mass liquid (assumption; the runtime's plant confirms a dry bed)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.opts = dict(world.spec.get(iid) or {}) if isinstance(world.spec.get(iid), dict) else {}
        self.lib = sfe_library()
        self.reg = None                   # {'container', 'sid', 'lib_id', 'solute_kg', 'inert_kg'} of the registered basket
        self.pending = None               # container id placed while the runtime could not take it (no method)
        self.collected_seen = 0.0         # runtime collected kg already booked into the world
        self.spilled = {}
        self.unloads = []
        self.delivered = {}               # collection container id -> {sid: kg} the restrictor delivered into it (evaluator)
        self.runs = []                    # one entry per extraction run: {'t', 'basket', 'vial', 'collected_kg'} (evaluator)
        self.part = sfe_cap_part(world, iid) if SFE_BY_HAND else None
        if self.opts.get('lab_sample') is False:
            try:
                out = self.host_call('host_unload_sample', check_handling=False)
                self.note(lab_sample_cleared=out)
            except Exception as exc:                                        # noqa: BLE001
                self.note(lab_sample_clear_failed=str(exc))

    def _rt(self):
        return self.host

    def _ev(self, *k):
        return self.ev(*k)

    def _handling_problem(self):
        rt = self._rt()
        if rt.phase == 'running':
            return WorldError('BUSY', '%s is extracting.' % self.iid, 'stop the run (`chemlab run %s stop`) or wait for it to end.' % self.iid)
        if not rt.plant:
            return WorldError('NOT_READY', '%s has no CO2 supply configured (the lab\'s set-up).' % self.iid)
        if rt.pressure - rt._ambient() > rt.plant['opening_pressure_margin_pa']:
            return WorldError('PRESSURIZED', 'the extraction vessel of %s is under pressure (%.0f kPa gauge): it cannot be opened.' % (
                self.iid, (rt.pressure - rt._ambient()) / 1e3), 'vent it first: `chemlab run %s vent` (a job; wait for it).' % self.iid)
        if rt.temperature > rt.plant['handling_temperature_limit_k']:
            return WorldError('HOT', 'the vessel of %s is at %.0f C, above the %.0f C handling limit.' % (
                self.iid, rt.temperature - 273.15, rt.plant['handling_temperature_limit_k'] - 273.15),
                'switch the oven heater off or lower its set point and let it cool.')
        return None

    # ---------------------------------------------------------------- the vessel opened by the robot's own steps (SFE_BY_HAND)
    def cap_on(self):
        """The screw cap is on the extraction vessel."""
        loc = self.part.location if self.part is not None else {}
        return loc.get('instrument') == self.iid and loc.get('slot') == SFE_SLOT_CAP

    def _cover_problem(self):
        a = float(self._rt().door)
        if a >= SFE_COVER_OPEN_RAD:
            return None
        if a < 0.02:
            return WorldError('COVER_CLOSED', 'the oven cover of %s is closed over the extraction vessel.' % self.iid)
        return WorldError('COVER_CLOSED', 'the oven cover of %s stands over the extraction vessel (open %.2f rad).' % (self.iid, a))

    def _vessel_problem(self):
        """(by hand) a basket goes in or out only through the open vessel."""
        err = self._cover_problem()
        if err:
            return err
        if self.cap_on():
            return WorldError('VESSEL_CLOSED', 'the extraction vessel of %s is closed: its cap %s is on it.' % (self.iid, SFE_CAP))
        return None

    def check_place(self, c, slot):
        super().check_place(c, slot)
        if slot == 'vessel':
            err = ((self._vessel_problem() or self._handling_problem()) if SFE_BY_HAND else self._handling_problem())
            if err:
                raise err
            liquid, solid, _ = c.phases()
            tot = sum(liquid.values()) + sum(solid.values())
            if tot <= 0 or not solid:
                raise WorldError('EMPTY_BASKET', '%s holds no solid sample.' % c.id, 'scrape the dry solid sample into the basket first.')
            if sum(liquid.values()) > self.MAX_LIQUID_FRACTION * tot:
                raise WorldError('WET_SAMPLE', '%s holds liquid: the SFT-110 extracts a dry solid bed with pure CO2.' % c.id,
                                 'dry the sample first (or mix it with a dry dispersant).')
        elif slot == SFE_SLOT_CAP and SFE_BY_HAND:
            err = self._cover_problem()
            if err:
                raise err
        elif slot == 'collection':
            if c.closure and c.cap == 'on':
                raise WorldError('CAPPED', '%s is capped: the restrictor outlet cannot deliver into it.' % c.id,
                                 '`chemlab robot uncap %s` first.' % c.id)

    def check_remove(self, c, slot):
        if slot == 'vessel':
            err = ((self._vessel_problem() or self._handling_problem()) if SFE_BY_HAND else self._handling_problem())
            if err:
                raise err
        elif slot == SFE_SLOT_CAP and SFE_BY_HAND:     # the cap off = the vessel opened
            err = self._cover_problem() or self._handling_problem()
            if err:
                raise err

    def _part_refusal(self, c):
        if self.part is not None and c is self.part:
            raise WorldError('NOT_A_VESSEL', '%s is the screw cap of the extraction vessel of %s, not a vessel.' % (c.id, self.iid))

    def check_fill(self, c, slot):
        self._part_refusal(c)
        if slot == 'vessel':
            raise WorldError('IN_VESSEL', '%s is inside the %sextraction vessel.' % (c.id, '' if SFE_BY_HAND else 'closed '),
                             'take the basket out first.')

    def check_reach(self, c, slot, verb):
        self._part_refusal(c)
        if slot == 'vessel':
            raise WorldError('IN_VESSEL', '%s is inside the %sextraction vessel.' % (c.id, '' if SFE_BY_HAND else 'closed '),
                             'take the basket out first.')

    def environment(self, c, slot):
        if slot == 'vessel':
            return {'temperature_K': float(self._rt().temperature), 'evaporation': 'bridge'}
        return {'target_K': self.world.ambient_K}

    def _cover_move_problem(self):
        """Why the oven cover does not move now (the runtime's own handling rule for door.set_angle, which answers only
        PRECONDITION_FAILED): a run in progress, the vessel under pressure, or the vessel above the handling temperature."""
        rt = self._rt()
        if not rt.plant:
            return None
        if rt.phase == 'running':
            return WorldError('BUSY', '%s is extracting; its oven cover stays as it is during a run.' % self.iid)
        gauge = rt.pressure - rt._ambient()
        if gauge > rt.plant['opening_pressure_margin_pa']:
            return WorldError('PRESSURIZED', 'the extraction vessel of %s is under pressure (%.1f kPa gauge); the oven cover is moved only '
                              'when the vessel is vented.' % (self.iid, gauge / 1e3), 'vent it first: `chemlab run %s vent` (a job; wait for it).' % self.iid)
        if rt.temperature > rt.plant['handling_temperature_limit_k']:
            return WorldError('HOT', 'the vessel of %s is at %.0f C, above the %.0f C handling limit; the oven cover is moved only below it.' % (
                self.iid, rt.temperature - 273.15, rt.plant['handling_temperature_limit_k'] - 273.15))
        return None

    def before_invoke(self, cap, args):
        if SFE_BY_HAND and cap == 'acquisition.start' and not self.cap_on():
            raise WorldError('VESSEL_OPEN', 'the extraction vessel of %s is open: its cap %s is at %s.' % (self.iid, SFE_CAP, self.part.where()))
        if SFE_BY_HAND and cap == 'door.set_angle':        # the real cause instead of the runtime's bare PRECONDITION_FAILED
            err = self._cover_move_problem()
            if err:
                raise err

    def dry_invoke(self, cap, args):
        """envfix 12-03b: what before_invoke would refuse, for a dry run of the class verbs (compile/base.dry_refusal).  before_invoke
        only reads the runtime and the cap's place here, so it is asked as it is; nothing is prepared for a call (None: the runtime
        itself can be asked on a copy)."""
        self.before_invoke(cap, args)
        return None

    def requirement_detail(self, slot):
        """What stands behind a failed "requires" slot of the class verbs here, from the world ((message, fix); None: the
        mapping's own text stands).  ``sample.configured``: true blocks `method` (the loaded sample locks it), false blocks `start`
        (nothing registered: no basket in the vessel, no method yet, or nothing in the basket the instrument has data for)."""
        if not SFE_BY_HAND or slot != 'sample.configured':
            return None
        inst, rt = self.iid, self._rt()
        held = self.holding('vessel')
        look = 'see `chemlab robot look %s`.' % inst
        if rt.sample is not None:
            if not held:
                return None
            return ('the method of %s is locked: the sample of %s in its extraction vessel is loaded (sample.configured is true) and this '
                    'instrument takes a method only before the sample is loaded.' % (inst, held[0].id),
                    'run with the method as it is (`chemlab run %s start`), or change what has its own verb now (set-temp / pressure); the '
                    'sample is unloaded when %s is taken out of the extraction vessel.' % (inst, held[0].id))
        if not held:
            return ('no sample is loaded in %s (sample.configured is false): no sample basket is in its extraction vessel.' % inst, look)
        c = held[0]
        if not rt.method:
            return ('no sample is loaded in %s (sample.configured is false): %s is in the extraction vessel, but %s has no method yet '
                    'and takes the sample only with one.' % (inst, c.id, inst), 'set a method: `chemlab run %s method ...`.' % inst)
        last = next((n for n in reversed(self.notes) if n.get('container') == c.id and ('registered' in n or 'refused' in n)), None) or {}
        if last.get('refused') == 'TEMPLATE_RANGE_UNAVAILABLE':
            return ('no sample is loaded in %s (sample.configured is false): %s is in the extraction vessel, but the instrument has no '
                    'solubility data for its extractable at the method\'s temperature and pressure (measured isotherms at 40 C only).' % (
                        inst, c.id), 'see `chemlab run %s status` for the method\'s set points.' % inst)
        if 'registered' in last and last.get('registered') is None:
            return ('no sample is loaded in %s (sample.configured is false): %s is in the extraction vessel, but nothing in it is a '
                    'compound the instrument has solubility data for.' % (inst, c.id), look)
        return ('no sample is loaded in %s (sample.configured is false): %s is in the extraction vessel, but the instrument did not take '
                'it%s.' % (inst, c.id, (' (%s)' % last['refused']) if last.get('refused') else ''), look)

    # ---------------------------------------------------------------- the vessel opened by the bridge (CHEMLAB_SFE_BY_HAND=0) / runtime flags
    def _open(self):
        self.ev_invoke('door.set_angle', {'angle_rad': 1.2})
        return self.ev_invoke('cap.set_lift', {'lift_m': 0.07})

    def _close(self):
        self.ev_invoke('cap.set_lift', {'lift_m': 0.0})
        self.ev_invoke('door.set_angle', {'angle_rad': 0.0})

    def _flags_open(self):
        """The runtime's reach flags for a registration / unload (its sample.configure and host_unload_sample need door >= 1 rad and the
        cap flag >= 0.06 m): by hand only the cap flag (the cover is open - checked); returns what to put back."""
        rt = self._rt()
        if not SFE_BY_HAND:
            self._open()
            return None
        was = (float(rt.door), float(rt.cap))
        if was[0] < SFE_COVER_OPEN_RAD:                      # a registration after a method set on the closed vessel (pending)
            self.ev_invoke('door.set_angle', {'angle_rad': 1.2})
        self.ev_invoke('cap.set_lift', {'lift_m': 0.07})
        return was

    def _flags_back(self, was):
        if not SFE_BY_HAND:
            self._close()
            return
        self.ev_invoke('cap.set_lift', {'lift_m': was[1]})
        if abs(float(self._rt().door) - was[0]) > 1e-9:
            self.ev_invoke('door.set_angle', {'angle_rad': was[0]})

    def _unload(self, why):
        rt = self._rt()
        if rt.sample is None:
            return None
        try:
            out = self.host_call('host_unload_sample')
        except Exception as exc:                                            # noqa: BLE001
            self.note(unload_failed=str(exc), why=why)
            return None
        self.unloads.append(dict(out, t=self.world.backend.now(), why=why, container=(self.reg or {}).get('container')))
        self.note(unloaded=out, why=why, container=(self.reg or {}).get('container'))
        return out

    def _register(self, c):
        rt = self._rt()
        inside = ('%s is in the extraction vessel' % c.id) if SFE_BY_HAND else ('the vessel is closed with %s inside' % c.id)
        liquid, solid, _ = c.phases()
        cands = [(sid, kg) for sid, kg in solid.items() if sid in self.lib and kg > 0]
        if not cands:
            self.reg = None
            self.note(container=c.id, registered=None, why='nothing in the basket is in the runtime solubility library')
            return inside
        sid, kg = max(cands, key=lambda x: x[1])
        inert = sum(solid.values()) + sum(liquid.values()) - kg
        args = {'sample_id': '%s-%d' % (c.id, len(self.unloads) + 1), 'substance_id': self.lib[sid], 'solute_mass_kg': min(kg, 1e-3),
                'inert_matrix_mass_kg': max(1e-6, min(0.1, inert)), 'single_dilute_nonreactive_solute_confirmed': True}
        if not rt.method:
            self.pending = c.id
            self.note(container=c.id, pending='no method yet')
            return '%s (set the method; the instrument takes the sample with it)' % inside
        r = self.ev_invoke('sample.configure', args)
        if r.get('status') != 'succeeded':
            self.reg = None
            code = (r.get('error') or {}).get('code')
            self.note(container=c.id, refused=code, args=args)
            if code == 'TEMPLATE_RANGE_UNAVAILABLE':
                return ('%s; the instrument has no solubility data for its extractable at the method\'s '
                        'temperature and pressure (measured isotherms at 40 C only): it cannot extract it so' % inside)
            return '%s; the instrument did not take the sample (%s)' % (inside, code)
        self.pending = None
        self.reg = {'container': c.id, 'sid': sid, 'lib_id': self.lib[sid], 'solute_kg': args['solute_mass_kg'], 'inert_kg': args['inert_matrix_mass_kg'],
                    'others': sorted(s for s, _ in cands if s != sid), 'offset_kg': kg - args['solute_mass_kg']}   # above the runtime's 1 g: not modelled
        self.collected_seen = 0.0
        self.note(container=c.id, registered=args, others_not_modelled=self.reg['others'])
        return inside

    def on_place(self, c, slot):
        if slot == SFE_SLOT_CAP:
            return 'the extraction vessel of %s is closed: %s is screwed on' % (self.iid, c.id)
        if slot == SFE_SLOT_REST:
            return '%s lies beside %s' % (c.id, self.iid)
        if slot != 'vessel':
            return '%s stands at the restrictor outlet' % c.id
        was = self._flags_open()
        self._unload('a new basket goes in')
        msg = self._register(c)
        self._flags_back(was)
        return msg

    def _open_to_air(self):
        """(by hand) the cap is off: the vessel is open to the air - the runtime's chamber at the ambient pressure (host_open_vessel)."""
        try:
            return self.host_call('host_open_vessel')
        except Exception as exc:                                            # noqa: BLE001
            self.note(open_vessel_failed=str(exc))
            return None

    def on_remove(self, c, slot):
        if slot != 'vessel':
            if slot == SFE_SLOT_CAP:
                self.note(vessel_opened=c.id, co2_released_kg=self._open_to_air())
            return
        was = self._flags_open()
        self._sync()
        out = self._unload('the basket is taken out')
        if out and self.reg and self.reg['container'] == c.id and out.get('dissolved_kg', 0.0) > 0:
            c.add(self.reg['sid'], out['dissolved_kg'])                   # what was dissolved in the CO2 precipitates on opening
        self._flags_back(was)
        self.reg = None

    def after_invoke(self, cap, args, response):
        if cap == 'method.configure' and response.get('status') == 'succeeded' and self.pending:
            held = self.holding('vessel')
            if held and held[0].id == self.pending:
                was = self._flags_open()
                self._register(held[0])
                self._flags_back(was)
        if cap in ('acquisition.start', 'pressure.vent') and response.get('status') in ('succeeded', 'accepted'):
            self.note(started=cap, basket=(self.reg or {}).get('container'), method=dict(self._rt().method or {}))
            if cap == 'acquisition.start':
                vial = self.holding('collection')
                self.runs.append({'t': self.world.backend.now(), 'basket': (self.reg or {}).get('container'),
                                  'vial': vial[0].id if vial else None, 'collected_kg': 0.0})

    def active(self):
        return self._rt().phase == 'running'

    def look_extra(self):
        rt = self._rt()
        out = ['run %s (stage %s); sample basket registered: %s' % (rt.phase, getattr(rt, 'stage', None), 'yes' if self.reg else 'no')]
        if SFE_BY_HAND:
            a = float(rt.door)
            out.append('oven cover %s; vessel cap %s %s' % ('closed' if a < 0.02 else 'open %.2f rad' % a, SFE_CAP,
                                                           'on the vessel' if self.cap_on() else 'at %s' % self.part.where()))
        return out

    def _sync(self):
        """The basket follows the runtime's residue; what the runtime collected since the last step goes into the collection vial."""
        if not self.reg:
            return
        rt = self._rt()
        held = self.holding('vessel')
        if held and held[0].id == self.reg['container']:
            c = held[0]
            have = c.mass(self.reg['sid'])
            want = max(0.0, rt.residue) + self.reg.get('offset_kg', 0.0)
            if have - want > 1e-15:
                c.add(self.reg['sid'], -(have - want))
            elif want - have > 1e-15:
                c.add(self.reg['sid'], want - have)
        new = rt.collected - self.collected_seen
        if new > 1e-15:
            self.collected_seen = rt.collected
            vial = self.holding('collection')
            parcel = {self.reg['sid']: new}
            if self.runs:
                self.runs[-1]['collected_kg'] += new
                if vial and self.runs[-1]['vial'] is None:
                    self.runs[-1]['vial'] = vial[0].id
            if vial:
                vial[0].put(parcel)
                _add(self.delivered.setdefault(vial[0].id, {}), parcel)
            else:
                _add(self.spilled, parcel)
                self.world.event('spill', container=None, where='%s:collection' % self.iid, why='no collection vial at the restrictor outlet',
                                 spilled_kg=parcel)

    def post_step(self, dt):
        self._sync()
        if SFE_BY_HAND and self.part is not None and not self.cap_on():
            self._open_to_air()

    def truth(self):
        rt = self._rt()
        return {'registered': dict(self.reg) if self.reg else None, 'residue_kg': rt.residue, 'dissolved_kg': rt.dissolved, 'collected_kg': rt.collected,
                'deposit_kg': rt.deposit, 'unloads': list(self.unloads), 'spilled_kg': dict(self.spilled), 'phase': rt.phase, 'stage': rt.stage,
                'delivered_kg': {k: dict(v) for k, v in self.delivered.items()}, 'runs': [dict(r) for r in self.runs]}


BRIDGES[SFE_IID] = SFT110Bridge


# ======================================================================== Gilson CPC 250 (centrifugal partition chromatography)
CPC_IID = 'gilson_cpc250'
CPC_TUBE = 'labware.gilson_tube_18x150_21010189'     # Gilson 21010189, 18 x 150 mm, 25 mL (scripts/labware/sep_ware.py)
CPC_N_TUBES = 192                                      # the runtime's collector (3 racks x 64 positions)
CPC_LOOP_M3 = 10e-6                                    # 10 mL sample loop (runtime; Gilson 21041010 "Sample loop, 10 mL", CPC guide PDF p.57)
CPC_OCTANOL = 'octan_1_ol'                             # the ASC mobile phase, if the world's table has it


def cpc_library():
    """{world substance id: CPC partition library substance_id} by CAS (the library: measured log Kow, OPERA / Hansch 1995)."""
    import json as _json
    p = S.REACTIONS_DIR / 'gilson_cpc250_partition_library' / 'templates.json'
    by_cas = {t.get('cas'): t['substance_id'] for t in _json.loads(p.read_text(encoding='utf-8'))['templates']}
    return {sid: by_cas[rec['cas']] for sid, rec in S.table().items()
            if rec.get('cas') in by_cas and rec.get('phase') != 'gas' and not sid.endswith('_vapor')}


def _cpc_slots():
    s = {'needle_port': {'fits': ('syringe',), 'port': 'septum',           # the needle port of the loop valve
                         'about': 'needle port of the manual loop injection valve (CPC user guide PDF p.33-34: valve to LOAD, inject the sample with '
                                  'the syringe into the 10 mL loop - surplus to the waste port -, INJECT at the start): put the filled syringe here; '
                                  'the sample is dissolved in the mobile phase of the method (DSC: the aqueous phase), filtered, and goes in after '
                                  'the method is set'}}
    for k in range(1, CPC_N_TUBES + 1):
        s['F%d' % k] = {'fits': ('tube_18x150mm', 'plc_rack_18x150'),
                        'about': ('fraction collector of the PLC 2050: three racks of 18 x 150 mm tubes (Gilson 21010189, 25 mL; user guide '
                                  'LT380160-02 PDF p.23, p.84), positions F1-F%d in collection order; the lab keeps the racks filled with clean '
                                  'tubes, a tube shows up here once a fraction goes into it' % CPC_N_TUBES) if k == 1 else ''}
    return s


class CPC250Bridge(Bridge):
    """Gilson CPC 250 with the PLC 2050 (runtime scripts/asset_runtime/gilson_cpc250.py, asset 1.2.2): water / 1-octanol two-phase
    system, 24 mixing stages, measured log Kow partition (descending mode: water mobile, K = Kow; ascending: 1/Kow).  The sample is the
    syringe's liquid injected through the needle port into the 10 mL loop: the library solutes of it are registered with the runtime
    (evaluator sample.configure), the rest of its solutes (no measured Kow in the library) goes to the waste port (recorded); every
    clock step the bridge books what the runtime collected into the fraction tubes (world containers of Gilson 21010189 tubes, created
    in their rack positions as the collector reaches them): the mobile phase (water in DSC) and the solutes.  A tube that overflows
    spills (event).  A new injection after a finished run: the lab takes the run's inventory and re-equilibrates the column (host
    host_reset_run) - fractions already in the rack stay where they are and receive the next run's fractions if left there."""
    slots = _cpc_slots()
    PASSIVE_SLOTS = tuple(slots)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.opts = dict(world.spec.get(iid) or {}) if isinstance(world.spec.get(iid), dict) else {}
        self.lib = cpc_library()
        self.rev = {v: k for k, v in self.lib.items()}
        self.run_no = 0
        self.booked = []                  # per runtime fraction j: {'volume_m3', 'solutes': [kg ...]} already booked into the world
        self.order = []                   # world substance ids in the runtime's solute order of the current sample
        self.injections = []
        self.waste = {}
        self.spilled = {}
        self.resets = []
        if self.opts.get('lab_sample') is False:
            try:
                self.resets.append(self.host_call('host_reset_run'))
                self.note(lab_sample_cleared=True)
            except Exception as exc:                                        # noqa: BLE001
                self.note(lab_sample_clear_failed=str(exc))

    def _rt(self):
        return self.host

    def active(self):
        return self._rt().phase == 'running'

    def look_extra(self):
        rt = self._rt()
        tubes = [int(s[1:]) for s in self.slots if s[:1] == 'F' and s[1:].isdigit() and self.holding(s)]
        return ['run %s; method %s; fraction tubes in the collector: %s' % (
            rt.phase, 'set' if rt.method else 'not set', ('%d (F%d-F%d)' % (len(tubes), min(tubes), max(tubes))) if tubes else 'none yet')]

    # ---------------------------------------------------------------- injection
    def _mobile(self):
        m = self._rt().method or {}
        return 'water' if m.get('direction', 'DSC') == 'DSC' else CPC_OCTANOL

    def check_place(self, c, slot):
        super().check_place(c, slot)
        rt = self._rt()
        if rt.phase == 'running':
            raise WorldError('BUSY', '%s is running a separation (the valve is at INJECT, the collector is moving).' % self.iid,
                             'wait for the run to end (`chemlab run %s status`).' % self.iid)
        if slot != 'needle_port':
            return
        if not rt.method:
            raise WorldError('NO_METHOD', '%s has no method: the CPC takes the method before the sample.' % self.iid,
                             'set it first: `chemlab run %s method ...` (see `chemlab help %s method`).' % (self.iid, self.iid))
        if rt.sample is not None and rt.phase in ('idle', 'cancelled') and rt.loop_volume > 1e-12:
            raise WorldError('LOOP_LOADED', 'the sample loop of %s already holds a sample that has not been run.' % self.iid,
                             'run it first (`chemlab run %s start`).' % self.iid)
        liquid = _liquid(c)
        if not liquid:
            raise WorldError('EMPTY_SYRINGE', '%s holds no liquid.' % c.id, 'draw the sample into the syringe first.')
        mob = self._mobile()
        main = max(liquid, key=liquid.get)
        if main != mob:
            raise WorldError('SAMPLE_SOLVENT', 'the sample must be dissolved in the mobile phase of the method (%s: %s); %s holds mostly %s.' % (
                (rt.method or {}).get('direction'), 'the aqueous phase' if mob == 'water' else '1-octanol', c.id, NW.said(main, 'another liquid')),
                'dissolve the sample in the mobile phase (or change the elution mode of the method).')

    def on_place(self, c, slot):
        if slot != 'needle_port':
            return '%s is in the collector rack (%s)' % (c.id, slot)
        rt = self._rt()
        if rt.sample is not None and rt.phase in ('succeeded', 'failed', 'cancelled'):
            self._reset('a new sample is injected after the run')
        liquid = _liquid(c)
        vol = _vol(liquid)
        v = min(vol, CPC_LOOP_M3)
        parcel = c.take_liquid(v)
        if vol > CPC_LOOP_M3:                                              # surplus through the loop to the waste port
            _add(self.waste, c.take_liquid(vol - CPC_LOOP_M3))
        mob = self._mobile()
        solutes, other = [], {}
        for sid, kg in sorted(parcel.items(), key=lambda x: -x[1]):
            if sid == mob or kg <= 0:
                continue
            if sid in self.lib and len(solutes) < 8:
                solutes.append({'substance_id': self.lib[sid], 'mass_kg': min(kg, 0.006)})
            else:
                other[sid] = kg
        if other:
            _add(self.waste, other)
        if not solutes:
            self.note(injected=c.id, volume_m3=v, registered=None, not_modelled=other)
            _add(self.waste, {mob: parcel.get(mob, 0.0)})
            return 'the loop of %s took %.3g mL from %s (no solute the instrument models: it runs to waste)' % (self.iid, v * 1e6, c.id)
        sid = '%s-%d' % (c.id, len(self.injections) + 1)
        r = self.ev_invoke('sample.configure', {'sample_id': sid, 'volume_m3': v, 'solutes': solutes, 'filtered_10um_or_finer': True})
        if r.get('status') != 'succeeded':
            c.put(parcel)                                                  # nothing went in: the liquid stays in the syringe
            self.note(injected=c.id, refused=(r.get('error') or {}).get('code'), solutes=solutes)
            return 'the loop of %s did not take the sample (%s)' % (self.iid, (r.get('error') or {}).get('code'))
        self.order = [self.rev[x['substance_id']] for x in solutes]
        self.booked = []
        self.run_no += 1
        self.injections.append({'t': self.world.backend.now(), 'syringe': c.id, 'volume_m3': v, 'solutes_kg': {self.rev[x['substance_id']]: x['mass_kg'] for x in solutes},
                                'not_modelled_kg': other, 'run': self.run_no, 'method': dict(rt.method or {})})
        self.note(injected=c.id, sample_id=sid, volume_m3=v, solutes=solutes, not_modelled=other)
        return 'the sample loop of %s holds %.3g mL from %s; the valve goes to INJECT when the run starts' % (self.iid, v * 1e6, c.id)

    def _reset(self, why):
        self._book()
        try:
            out = self.host_call('host_reset_run')
        except Exception as exc:                                            # noqa: BLE001
            self.note(reset_failed=str(exc))
            return None
        names = [self.rev.get(x) for x in out.get('substance_ids') or []]
        rec = {'t': self.world.backend.now(), 'why': why, 'run': self.run_no,
               'waste_kg': {n: kg for n, kg in zip(names, out.get('waste_solute_masses_kg') or []) if n},
               'column_kg': {n: kg for n, kg in zip(names, out.get('column_solute_masses_kg') or []) if n},
               'loop_kg': {n: kg for n, kg in zip(names, out.get('loop_solute_masses_kg') or []) if n}}
        self.resets.append(rec)
        for d in (rec['waste_kg'], rec['column_kg'], rec['loop_kg']):
            _add(self.waste, d)
        self.booked = []
        self.note(reset=rec)
        return out

    def before_invoke(self, cap, args):
        rt = self._rt()
        if cap == 'method.configure' and rt.sample is not None and rt.phase in ('succeeded', 'failed'):
            self._reset('a new method after the run')

    # ---------------------------------------------------------------- fractions
    def _tube(self, j):
        slot = 'F%d' % (j + 1)
        held = self.holding(slot)
        if held:
            return held[0]
        if CPC_TUBE not in self.world.catalog():
            return None
        cid = 'cpc_r%d_f%d' % (self.run_no, j + 1)
        k = 1
        while cid in self.world.containers:
            k += 1
            cid = 'cpc_r%d_f%d_%d' % (self.run_no, j + 1, k)
        return self.world.new_container(cid, CPC_TUBE, {'instrument': self.iid, 'slot': slot},
                                        label='CPC fraction %d of run %d (Gilson 18 x 150 mm tube)' % (j + 1, self.run_no))

    def _book(self):
        rt = self._rt()
        if not rt.sample or not self.order:
            return
        mob = self._mobile()
        rho = (S.density(mob) or 1000.0) if S.known(mob) else None        # ASC without 1-octanol in the world table: solutes only
        for j, f in enumerate(rt.fractions):
            while len(self.booked) <= j:
                self.booked.append({'volume_m3': 0.0, 'solutes': [0.0] * len(self.order)})
            b = self.booked[j]
            dv = f['volume_m3'] - b['volume_m3']
            ds = [x - y for x, y in zip(f['solute_masses_kg'], b['solutes'])]
            if dv <= 1e-15 and all(x <= 1e-18 for x in ds):
                continue
            parcel = {self.order[i]: x for i, x in enumerate(ds) if x > 0}
            if rho is not None and dv > 0:
                parcel[mob] = parcel.get(mob, 0.0) + dv * rho
            b['volume_m3'], b['solutes'] = f['volume_m3'], list(f['solute_masses_kg'])
            c = self._tube(j)
            if c is None:
                _add(self.spilled, parcel)
                continue
            room = (c.capacity_m3 or 0.0) - c.fill_m3()
            v = _vol(parcel)
            if c.capacity_m3 and v > room + 1e-12:
                fkeep = max(0.0, room) / v
                c.put(_scale(parcel, fkeep))
                lost = _scale(parcel, 1 - fkeep)
                _add(self.spilled, lost)
                self.world.event('spill', container=c.id, why='%s overflowed in the fraction collector of %s' % (c.id, self.iid), spilled_kg=lost)
            else:
                c.put(parcel)

    def post_step(self, dt):
        self._book()

    def truth(self):
        rt = self._rt()
        return {'run': self.run_no, 'order': list(self.order), 'injections': list(self.injections), 'resets': list(self.resets),
                'waste_kg': dict(self.waste), 'spilled_kg': dict(self.spilled), 'phase': rt.phase,
                'fractions': [{'tube': 'F%d' % (j + 1), 'volume_m3': f['volume_m3'], 'solutes_kg': dict(zip(self.order, f['solute_masses_kg']))}
                              for j, f in enumerate(rt.fractions)] if self.order else []}


BRIDGES[CPC_IID] = CPC250Bridge


# ======================================================================== PCCell ED 64002 + BED1-2 Basic (electrodialysis)
ED_IID = 'pccell_ed64002'


def ed_library():
    """{world substance id: ED ion-library substance_id} by formula (the library: limiting molar conductivities from PHREEQC D25)."""
    import json as _json
    p = S.REACTIONS_DIR / 'pccell_ed64002_ion_library' / 'templates.json'
    by_f = {t['formula']: t['substance_id'] for t in _json.loads(p.read_text(encoding='utf-8'))['templates']}
    return {sid: by_f[(rec.get('formula') or '').replace(' ', '')] for sid, rec in S.table().items()
            if (rec.get('formula') or '').replace(' ', '') in by_f}


class ED64002Bridge(Bridge):
    """PCCell ED 64002 stack (10 cell pairs, 64 cm2 effective membrane area; technical description PDF p.12; at most 2 V per cell pair
    and about 5 A, PDF p.19; a batch desalination of 1 L 0.5 m NaCl removed 98 % with 0.58 F - 84.5 % current efficiency - and moved
    about 12 mol of water per mol of NaCl, PDF p.30, the values a task world gives the membranes) on the BED1-2 Basic pump / power unit (runtime scripts/asset_runtime/pccell_ed64002.py, asset 1.0.1).  Two open tanks stand under the
    pump hoses: the diluate (the solution to desalt) and the concentrate (which takes the salt); the electrode rinse is the lab's own
    loop.  With both tanks in place and the stack idle the loops are filled from them (host_load_loops: the salt of the diluate that
    the ion library has, its moles in each tank, each tank's liquid volume); while it runs the bridge books what the runtime moves -
    salt from diluate to concentrate (Faraday transport x the membranes' current efficiency, back-diffusion) and water (electro-osmotic
    drag) - into the two tanks; taking a tank away drains the loops (host_drain_loops).  Other dissolved species stay where they are
    (the model moves one fully dissociated salt).  The runtime is a dilute model: each loop at most 1 mmol/L of salt (the plant's
    envelope) and 33-2000 mL."""
    slots = {'diluate': {'fits': None,
                         'about': 'diluate tank (BED1-2 feed cylinder or beaker): the diluate pump hose dips in and the solution to be desalted '
                                  'circulates through the 10 cell pairs; at least 34 mL (the stack and hoses hold 32 mL), dilute (up to 1 mmol/L '
                                  'of one salt in the stack model)'},
             'concentrate': {'fits': None,
                             'about': 'concentrate tank: the concentrate loop takes up the salt; it needs some electrolyte of the same salt to '
                                      'carry the current (pure water does not conduct)'}}
    PASSIVE_SLOTS = ('diluate', 'concentrate')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.opts = dict(world.spec.get(iid) or {}) if isinstance(world.spec.get(iid), dict) else {}
        self.lib = ed_library()
        self.rev = {v: k for k, v in self.lib.items()}
        self.loaded = None                 # {'sid', 'lib', 'diluate', 'concentrate', 'amount', 'vol'} booked state of the loops
        self.batches = []
        if self.opts.get('lab_sample') is False:
            try:
                self.note(lab_sample_cleared=self.host_call('host_drain_loops'))
            except Exception as exc:                                        # noqa: BLE001
                self.note(lab_sample_clear_failed=str(exc))

    def _rt(self):
        return self.host

    def active(self):
        return self._rt().phase == 'running'

    def check_place(self, c, slot):
        if self._rt().phase == 'running':
            raise WorldError('BUSY', '%s is running a batch: the hoses stay in the tanks.' % self.iid, 'stop it first (`chemlab run %s stop`).' % self.iid)
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s is capped: the pump hose cannot go in.' % c.id, '`chemlab robot uncap %s` first.' % c.id)
        if self.holding(slot):
            raise WorldError('SLOT_TAKEN', 'a tank already stands at %s:%s.' % (self.iid, slot))

    def check_remove(self, c, slot):
        if self._rt().phase == 'running':
            raise WorldError('BUSY', '%s is running a batch: the hoses stay in the tanks.' % self.iid, 'stop it first (`chemlab run %s stop`).' % self.iid)

    def check_fill(self, c, slot):
        if self._rt().phase == 'running':
            raise WorldError('BUSY', '%s is circulating this tank.' % self.iid, 'stop the batch first.')

    def _drain(self, why):
        if self.loaded is None:
            return None
        self._sync()
        try:
            out = self.host_call('host_drain_loops')
        except Exception as exc:                                            # noqa: BLE001
            self.note(drain_failed=str(exc))
            return None
        self.batches.append(dict(self.loaded, drained=out, why=why, t_end=self.world.backend.now()))
        self.note(drained=out, why=why)
        self.loaded = None
        return out

    def _load(self):
        d, k = self.holding('diluate'), self.holding('concentrate')
        if not d or not k:
            return None
        d, k = d[0], k[0]
        ld, lk = _liquid(d), _liquid(k)
        salts = [(s, m) for s, m in ld.items() if s in self.lib and m > 0]
        if not salts:
            self.note(load=None, why='no salt of the ion library in the diluate', diluate=d.id)
            return 'no salt in %s that the stack model knows' % d.id
        sid = max(salts, key=lambda x: x[1])[0]
        vd, vk = _vol(ld), _vol(lk)
        nd, nk = ld.get(sid, 0.0) / S.molar_mass(sid), lk.get(sid, 0.0) / S.molar_mass(sid)
        try:
            self.host_call('host_load_loops', substance_id=self.lib[sid], diluate_volume_m3=vd, diluate_amount_mol=nd,
                           concentrate_volume_m3=vk, concentrate_amount_mol=nk)
        except Exception as exc:                                            # noqa: BLE001
            code = str(exc)
            self.note(load_refused=code, salt=sid, volumes=(vd, vk), amounts=(nd, nk))
            if code == 'REFERENCE_RANGE':
                return 'the stack model takes dilute solutions only (at most 1 mmol/L of salt per loop): the loops were not filled'
            return 'the loops were not filled (%s: each tank 34-2000 mL, at most 2 mmol of salt)' % code
        others = sorted(s for s in set(ld) | set(lk) if s not in (sid, 'water'))
        self.loaded = {'sid': sid, 'lib': self.lib[sid], 'diluate': d.id, 'concentrate': k.id, 'amount': [nd, nk], 'vol': [vd, vk],
                       'initial': [nd, nk], 't': self.world.backend.now(), 'not_transported': others}
        self.note(loaded=dict(self.loaded))
        return ('both loops are filled (diluate %s, concentrate %s); the method is fixed while they are (take a tank away to set '
                'another)' % (d.id, k.id))

    def look_extra(self):
        rt = self._rt()
        d, k = self.holding('diluate'), self.holding('concentrate')
        return ['diluate tank: %s; concentrate tank: %s; loops %s; stack %s, power %s' % (
            d[0].id if d else 'none', k[0].id if k else 'none', 'filled' if self.loaded else 'empty', rt.phase, 'on' if rt.powered else 'off'),
            'both tanks open under the hoses (uncapped); the loops fill when both stand and the stack is idle; the method can be set only '
            'with the loops empty']

    def on_place(self, c, slot):
        self._drain('a tank changed')
        msg = self._load()
        return msg or ('%s stands under the %s hose' % (c.id, slot))

    def on_remove(self, c, slot):
        self._drain('a tank was taken away')

    def on_fill(self, c, slot):
        if self._rt().phase != 'running':
            self._drain('a tank was refilled')
            self._load()

    def _sync(self):
        """Book what the runtime moved since the last step: salt and water between the two tanks."""
        if not self.loaded:
            return
        rt = self._rt()
        if not rt.sample:
            return
        d = self.world.containers.get(self.loaded['diluate'])
        k = self.world.containers.get(self.loaded['concentrate'])
        dn = rt.amount[0] - self.loaded['amount'][0]                 # change of the diluate's salt (mol; negative: removed)
        dv = rt.vol[0] - self.loaded['vol'][0]                       # change of the diluate's volume (m3)
        if abs(dn) < 1e-18 and abs(dv) < 1e-15:
            return
        sid, M = self.loaded['sid'], S.molar_mass(self.loaded['sid'])
        rho_w = S.density('water') or 1000.0
        if d is not None and k is not None:
            salt_kg, water_kg = dn * M, dv * rho_w
            if salt_kg < 0:
                k.put(d.take_mass(sid, -salt_kg))
            else:
                d.put(k.take_mass(sid, salt_kg))
            if water_kg < 0:
                k.put(d.take_mass('water', -water_kg))
            else:
                d.put(k.take_mass('water', water_kg))
        self.loaded['amount'] = [rt.amount[0], rt.amount[1]]
        self.loaded['vol'] = [rt.vol[0], rt.vol[1]]

    def post_step(self, dt):
        self._sync()

    def after_invoke(self, cap, args, response):
        if cap == 'acquisition.start' and response.get('status') in ('succeeded', 'accepted'):
            rt = self._rt()
            self.note(started=dict(rt.method or {}), loaded=dict(self.loaded) if self.loaded else None)

    def truth(self):
        rt = self._rt()
        return {'loaded': dict(self.loaded) if self.loaded else None, 'batches': list(self.batches), 'phase': rt.phase,
                'amount_mol': list(rt.amount), 'volume_m3': list(rt.vol), 'charge_c': rt.charge}


BRIDGES[ED_IID] = ED64002Bridge


# ======================================================================== BUCHI SpeedExtractor E-916 (pressurized solvent extraction)
PSE_IID = 'buchi_speedextractore'
PSE_SOLVENTS = ['acetone', 'ethanol', 'methanol', 'hexane']          # the runtime's four reservoir solvents (n_hexane = hexane)
PSE_CELL_FAMILY, PSE_VIAL_FAMILY = 'extraction_cell', 'collection_vial'
PSE_KD_SAND_M3_KG = 1e-8      # quartz sand holds no organic carbon (Karickhoff, Chemosphere 10 (1981) 833: Kd = 0.41 f_oc Kow, f_oc = 0); the
                              # runtime's smallest matrix/solvent distribution coefficient (an organic solvent dissolves the analyte)
PSE_TRANSFER_S, PSE_EA, PSE_EADS = 0.02, 10000.0, 5000.0   # the runtime's own example transfer rate and energies (synthetic, stated)
PSE_SOLUBLE_KG_M3 = 1000.0    # an analyte without a cited solubility in the solvent: freely soluble (assumption)

# EB_E916_GRIPPER=1, default 0 = the world as before: the cells go into and come out of the
# heating block with BUCHI's extraction cell gripper, P/N 053030 (operation manual 093218 section 6.4.1, PDF p.51: 'Use the extraction cell
# gripper (P/N 053030 for E-916 ...) to place the cells into the heating block'; 6.4.9: 'take out the extraction cells using the extraction
# cell gripper'; technical data sheet 11594076, scope of delivery: 'Extraction cell carrier, cell gripper and funnel 1 of each').  Published:
# name, part number, 'D26' (fits all E-916 cells, O 26 mm).  NOT published, so ASSUMPTIONS: a flat steel bar 240 x 26 x 3 mm with a fork
# for the cell's head (proportions of the manual's spare-parts figure, PDF p.96 item 5), 0.139 kg (1.4301).  The block takes a cell down
# to PSE_PROUD_M under its top (the asset's own cells stand 15 mm over the block top; the bore depth itself is not published).
from .bridges_cellgrip import GRIPPER as PSE_GRIPPER                       # noqa: E402
PSE_PAD, PSE_REST = 'e916_cell_pad', 'e916_gripper_rest'
PSE_TOOL_ID, PSE_TOOL_TYPE = 'e916_cell_gripper_1', 'labware.buchi_053030_cell_gripper'
PSE_TOOL = {'name_en': 'BUCHI extraction cell gripper E-916 (P/N 053030)', 'family': 'cell_gripper', 'labware_class': 'cell_gripper',
            'fits': ['cell_gripper'], 'size_m': [0.026, 0.003, 0.240], 'empty_mass_kg': 0.139, 'total_mass_kg': 0.139, 'franka_grasp_ok': True,
            'stands_upright': False, 'closure': None, 'interior': {}, 'maker': 'BUCHI Labortechnik AG', 'catalogue_no': '053030',
            'grip_tool': {'families': [PSE_CELL_FAMILY], 'length_m': 0.240, 'jaw_d_m': 0.026}}
PSE_PROUD_M = 0.031


def pse_library():
    import json as _json
    p = S.REACTIONS_DIR / 'buchi_speedextractore_extraction_library' / 'templates.json'
    out = {}
    for t in _json.loads(p.read_text(encoding='utf-8'))['templates']:
        key = (t.get('name') or '').strip().lower().replace(' ', '_').replace('-', '_')
        if S.known(key):
            out[key] = t['substance_id']
        elif S.known(t['substance_id']):
            out[t['substance_id']] = t['substance_id']
    return out


def _pse_slots():
    s = {}
    for i in range(1, 7):
        s['cell_%d' % i] = {'fits': (PSE_CELL_FAMILY,),
                            'about': ('heating block position %d of 6: a closed E-916 extraction cell (stainless steel, 10/20/40 mL; the sample mixed with '
                                      'quartz sand fills it) goes in only with the shield up and the heating block drawn out, after the block has '
                                      'reached the method temperature (operation manual PDF p.25: never put cells in before; PDF p.49)' % i) + (
                                          '; the block takes the cell down to %.0f mm under its top: only its head stands out' % (PSE_PROUD_M * 1e3)
                                          if PSE_GRIPPER else '') if i == 1 else
                            'heating block position %d' % i}
        s['vial_%d' % i] = {'fits': (PSE_VIAL_FAMILY,),
                            'about': ('collection rack position %d: a collection vial closed with its septum cap (the needle pierces the septum, '
                                      'PDF p.23) receives the extract of cell %d; the rack must be down' % (i, i)) if i == 1 else
                            'collection rack position %d (extract of cell %d)' % (i, i)}
    return s


class SpeedExtractorBridge(Bridge):
    """BUCHI SpeedExtractor E-916 (runtime scripts/asset_runtime/buchi_speedextractore.py, asset 1.2.2): six heated cells, four solvent
    reservoirs, static cycles (fill, heat to the method temperature and pressure, hold, discharge), solvent and nitrogen flush, extract
    collected in the vials.  A closed cell put into the heating block registers its sample (evaluator sample.configure): the library
    analyte of its solid (the runtime's 54 ASE/Soxtec compounds that the world has), the rest of the solid as the matrix (quartz sand:
    distribution coefficient PSE_KD_SAND_M3_KG, i.e. the analyte goes into the solvent), the runtime's example transfer rate and
    activation energies (synthetic, stated), the cited solubility in the method's main solvent where the world has one, else freely
    soluble.  The runtime's rule that the analyte is at most 1 % of the matrix (a dilute spiked matrix) is the instrument's.  Every
    clock step the bridge books the runtime's moves: the solvent and analyte in the cell, the extract and solvent into the vial of
    the same position (spill without a vial or when it overflows).  Taking a cell out after the run unloads it (sample.unload); with all
    cells out the next batch can be set up (host_new_batch); taking a vial out empties the runtime's vial records (vials.exchange)."""
    slots = _pse_slots()
    PASSIVE_SLOTS = tuple(k for k in slots if k.startswith('vial'))

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.opts = dict(world.spec.get(iid) or {}) if isinstance(world.spec.get(iid), dict) else {}
        self.lib = pse_library()
        self.rev = {v: k for k, v in self.lib.items()}
        self.reg = {}                     # position index -> {'container', 'sid', 'sample_id', 'booked': {...}}
        self.spilled = {}
        self.records = []
        if self.opts.get('lab_sample') is False:
            try:
                self.note(lab_sample_cleared=self.host_call('host_new_batch', discard_unstarted=True))
            except Exception as exc:                                        # noqa: BLE001
                self.note(lab_sample_clear_failed=str(exc))
        self._stock_gripper()

    def _stock_gripper(self):
        """The cell gripper lies on its rest beside the instrument, next to a pad where a cell stands for it.
        Both are places of the world made here (not registered trays: they stand at the instrument's own side)."""
        w = self.world
        if not PSE_GRIPPER or PSE_TOOL_ID in w.containers:
            return
        base = {'station': w.station_of({'instrument': self.iid}), 'reach': 'robot', 'outside_hood': True}
        w.places.setdefault(PSE_PAD, dict(base, positions=['C1'], about=(
            'pad on the bench beside the SpeedExtractor: an extraction cell stands here while the cell gripper takes it by its head or '
            'sets it down')))
        w.places.setdefault(PSE_REST, dict(base, positions=['G1'], about=(
            'rest of the extraction cell gripper (BUCHI P/N 053030) beside the SpeedExtractor')))
        w.catalog().setdefault(PSE_TOOL_TYPE, dict(PSE_TOOL))
        w.new_container(PSE_TOOL_ID, PSE_TOOL_TYPE, {'place': PSE_REST, 'position': 'G1'},
                        label='extraction cell gripper E-916 (BUCHI P/N 053030): a flat steel bar with a fork that takes a cell by its head')

    def _by_gripper(self):
        """True while a gripping tool in the robot's hand is acting on a cell (world/bridges_cellgrip.py: grip / set)."""
        r = self.world.robot
        tool = self.world.containers.get(r.holding) if r.holding else None
        return bool(tool is not None and tool.info.get('acting'))

    def _check_hold(self, c):
        if PSE_GRIPPER and not self._by_gripper():
            raise WorldError('NO_HOLD', 'the heating block of %s takes %s down to %.0f mm under its top: the fingers of the robot\'s gripper '
                             'find no hold on it there.' % (self.iid, c.id, PSE_PROUD_M * 1e3))

    def _rt(self):
        return self.host

    def active(self):
        return self._rt().phase == 'running'

    def look_extra(self):
        rt = self._rt()
        return ['run %s; shield %s, heating block %s; block %.0f C%s' % (
            rt.phase, 'up' if rt.shield >= 0.179 else 'down', 'drawn out' if rt.drawer >= 0.159 else 'in', rt.temperature - 273.15,
            ' (method %.0f C)' % (rt.method['temperature_k'] - 273.15) if rt.method else ', no method')]

    @staticmethod
    def _pos(slot):
        return int(slot.split('_')[1]) - 1

    def _check_block(self, what):
        rt = self._rt()
        if rt.phase == 'running' or rt._in_operation():
            raise WorldError('BUSY', '%s is extracting: %s.' % (self.iid, what), 'wait for the run to end (`chemlab run %s status`).' % self.iid)
        if rt.shield < 0.179 or rt.drawer < 0.159:
            raise WorldError('BLOCK_CLOSED', 'the heating block of %s is not reachable (shield up and block drawn out first).' % self.iid,
                             '`chemlab run %s open shield` then `chemlab run %s open drawer`.' % (self.iid, self.iid))
        if rt._maxp() > 1e5:
            raise WorldError('PRESSURIZED', 'the cells of %s are still under pressure.' % self.iid, 'wait for the release stage to end.')

    def check_place(self, c, slot):
        super().check_place(c, slot)
        rt = self._rt()
        if slot.startswith('cell'):
            self._check_block('no cell goes in now')
            self._check_hold(c)
            if c.closure and c.cap != 'on':
                raise WorldError('CELL_OPEN', '%s is open: close the extraction cell before it goes into the heating block.' % c.id,
                                 '`chemlab robot recap %s`.' % c.id)
            if not rt.method or not rt.preheat or abs(rt.temperature - rt.method['temperature_k']) > 1:
                raise WorldError('NOT_PREHEATED', 'the heating block of %s is not at the method temperature (operation manual PDF p.25: put '
                                 'the cells in only after preheating).' % self.iid,
                                 'set the method, preheat (`chemlab run %s set-temp ...`) and wait until it is there.' % self.iid)
            if self.holding(slot):
                raise WorldError('SLOT_TAKEN', 'position %s already holds a cell.' % slot)
        else:
            if rt.phase == 'running':
                raise WorldError('BUSY', '%s is extracting: the collection rack is up.' % self.iid, 'wait for the run to end.')
            if rt.rack > 1e-9:
                raise WorldError('RACK_UP', 'the collection rack of %s is raised.' % self.iid, 'wait until it is lowered.')
            if c.closure and c.cap != 'on':
                raise WorldError('NO_SEPTUM', '%s has no septum cap on: the needle seals through the septum.' % c.id, '`chemlab robot recap %s`.' % c.id)

    def check_remove(self, c, slot):
        rt = self._rt()
        if slot.startswith('cell'):
            self._check_block('the cells stay in')
            self._check_hold(c)
        elif rt.phase == 'running' or rt.rack > 1e-9:
            raise WorldError('BUSY', 'the collection rack of %s is up (a run is going).' % self.iid, 'wait for the run to end.')

    def check_fill(self, c, slot):
        raise WorldError('IN_INSTRUMENT', '%s stands in %s.' % (c.id, self.iid), 'take it out first.')

    def check_reach(self, c, slot, verb):
        raise WorldError('IN_INSTRUMENT', '%s stands in %s.' % (c.id, self.iid), 'take it out first.')

    def environment(self, c, slot):
        if slot.startswith('cell'):
            return {'temperature_K': float(self._rt().temperature), 'evaporation': 'bridge'}
        return {'target_K': self.world.ambient_K}

    def _solubility(self, sid):
        rt = self._rt()
        f = list((rt.method or {}).get('solvent_fractions') or [1, 0, 0, 0])
        main = PSE_SOLVENTS[max(range(4), key=lambda i: f[i])]
        try:
            s = S.organic_solubility(sid, main, rt.method['temperature_k'])
        except Exception:                                                   # noqa: BLE001
            s = None
        if s:
            return min(1000.0, max(1e-9, s * (S.density(main) or 790.0))), 'cited (%s, kg/kg x solvent density)' % main
        return PSE_SOLUBLE_KG_M3, 'assumption: freely soluble'

    def on_place(self, c, slot):
        if not slot.startswith('cell'):
            return '%s is in the collection rack (%s)' % (c.id, slot)
        rt = self._rt()
        i = self._pos(slot)
        liquid, solid, _ = c.phases()
        cands = [(sid, kg) for sid, kg in list(solid.items()) + list(liquid.items()) if sid in self.lib and kg > 0]
        if not cands:
            self.note(container=c.id, registered=None, why='no analyte of the runtime library in the cell')
            return '%s is in heating block position %d (nothing in it the instrument models as an analyte)' % (c.id, i + 1)
        sid, kg = max(cands, key=lambda x: x[1])
        matrix = {s: m for s, m in list(solid.items()) + list(liquid.items()) if s != sid}
        mm = sum(matrix.values())
        vsol = sum(m / (S.density(s) or 2650.0) for s, m in solid.items() if s != sid)
        sol, sol_ev = self._solubility(sid)
        cell_v = next((v for v in (10e-6, 20e-6, 40e-6) if c.capacity_m3 and abs(c.capacity_m3 - v) < 1e-9), 20e-6)   # the runtime's enum values
        args = {'position': i, 'sample_id': '%s-%d' % (c.id, len(self.records) + 1), 'substance_id': self.lib[sid], 'cell_volume_m3': cell_v,
                'matrix_mass_kg': max(1e-9, mm), 'matrix_solid_volume_m3': max(1e-10, vsol), 'target_mass_kg': kg,
                'kd_m3_kg_by_solvent': [PSE_KD_SAND_M3_KG] * 4, 'mass_transfer_s_inv': PSE_TRANSFER_S, 'activation_energy_j_mol': PSE_EA,
                'adsorption_energy_j_mol': PSE_EADS, 'solubility_kg_m3': sol, 'degradation_s_inv': 0.0, 'gripper_confirmed': True,
                'parameters_evidence': 'chemlab world (bridges_sep): quartz-sand matrix Kd (Karickhoff f_oc = 0, runtime minimum); solubility %s; '
                                       'transfer rate / energies = runtime example (synthetic)' % sol_ev}
        r = self.ev_invoke('sample.configure', args)
        if r.get('status') != 'succeeded':
            code = (r.get('error') or {}).get('code')
            self.note(container=c.id, refused=code, args=args)
            if kg > 0.01 * mm:
                return ('%s is in position %d, but the instrument does not take it as a sample: the analyte must be at most 1 %% of the '
                        'matrix (a dilute spiked matrix)' % (c.id, i + 1))
            return '%s is in position %d, but the instrument did not register it (%s)' % (c.id, i + 1, code)
        self.reg[i] = {'container': c.id, 'sid': sid, 'sample_id': args['sample_id'], 'cell_solvent': [0.0] * 4, 'cell_target': kg,
                       'vial_solvent': [0.0] * 4, 'vial_target': 0.0}
        self.records.append({'t': self.world.backend.now(), 'position': i + 1, 'container': c.id, 'args': args})
        self.note(container=c.id, registered=args)
        return '%s is in heating block position %d' % (c.id, i + 1)

    def on_remove(self, c, slot):
        rt = self._rt()
        if slot.startswith('cell'):
            i = self._pos(slot)
            reg = self.reg.get(i)
            if reg and reg['container'] == c.id:
                self._sync()
                r = self.ev_invoke('sample.unload', {'position': i, 'sample_id': reg['sample_id'], 'gripper_confirmed': True})
                self.note(unloaded=c.id, status=r.get('status'), error=(r.get('error') or {}).get('code'))
                if r.get('status') != 'succeeded' and i in rt.cells and not rt.cells[i]['removed']:
                    self.note(unload_refused=c.id)
                self.reg.pop(i, None)
            if rt.cells and all(cc['removed'] for cc in rt.cells.values()):
                try:
                    self.note(new_batch=self.host_call('host_new_batch'))
                except Exception as exc:                                    # noqa: BLE001
                    self.note(new_batch_failed=str(exc))
        else:
            self._sync()
            r = self.ev_invoke('vials.exchange', {'gripper_confirmed': True})
            self.note(vial_taken=c.id, exchange=r.get('status'))
            for reg in self.reg.values():
                reg['vial_solvent'], reg['vial_target'] = [0.0] * 4, 0.0

    def _sync(self):
        rt = self._rt()
        for i, reg in list(self.reg.items()):
            cell = rt.cells.get(i)
            if cell is None:
                continue
            cont = self.world.containers.get(reg['container'])
            # the cell: solvent in it and the analyte left (sorbed + dissolved)
            if cont is not None and cont.location.get('instrument') == self.iid:
                for k, sol in enumerate(PSE_SOLVENTS):
                    want = cell['liquid'][k] * (S.density(sol) or 790.0)
                    have = reg['cell_solvent'][k]
                    if abs(want - have) > 1e-15:
                        if want > have:
                            cont.add(sol, want - have)
                        else:
                            cont.take_mass(sol, have - want)
                        reg['cell_solvent'][k] = want
                want_t = cell['sorbed'] + cell['dissolved']
                if abs(want_t - reg['cell_target']) > 1e-18:
                    if want_t < reg['cell_target']:
                        cont.take_mass(reg['sid'], reg['cell_target'] - want_t)
                    else:
                        cont.add(reg['sid'], want_t - reg['cell_target'])
                    reg['cell_target'] = want_t
            # the vial of the same position: solvent and extract
            parcel = {}
            for k, sol in enumerate(PSE_SOLVENTS):
                dv = cell['vial'][k] - reg['vial_solvent'][k]
                if dv > 1e-15:
                    parcel[sol] = dv * (S.density(sol) or 790.0)
                    reg['vial_solvent'][k] = cell['vial'][k]
            dt_ = cell['extract'] - reg['vial_target']
            if dt_ > 1e-18:
                parcel[reg['sid']] = parcel.get(reg['sid'], 0.0) + dt_
                reg['vial_target'] = cell['extract']
            if parcel:
                held = self.holding('vial_%d' % (i + 1))
                if not held:
                    _add(self.spilled, parcel)
                    self.world.event('spill', container=None, where='%s:vial_%d' % (self.iid, i + 1), why='no collection vial under the needle',
                                     spilled_kg=parcel)
                else:
                    v = held[0]
                    room = (v.capacity_m3 or 0.0) - v.fill_m3()
                    vol = _vol(parcel)
                    if v.capacity_m3 and vol > room + 1e-12:
                        f = max(0.0, room) / vol
                        v.put(_scale(parcel, f))
                        lost = _scale(parcel, 1 - f)
                        _add(self.spilled, lost)
                        self.world.event('spill', container=v.id, why='%s overflowed in the collection rack of %s' % (v.id, self.iid), spilled_kg=lost)
                    else:
                        v.put(parcel)

    def post_step(self, dt):
        self._sync()

    def after_invoke(self, cap, args, response):
        if cap == 'acquisition.start' and response.get('status') in ('succeeded', 'accepted'):
            self.note(started=dict(self._rt().method or {}), cells={i + 1: r['container'] for i, r in self.reg.items()})

    def truth(self):
        rt = self._rt()
        return {'registered': {i + 1: dict(r) for i, r in self.reg.items()}, 'records': list(self.records), 'spilled_kg': dict(self.spilled),
                'phase': rt.phase, 'stage': rt.stage, 'cycle': rt.cycle,
                'cells': {i + 1: {k: c[k] for k in ('sorbed', 'dissolved', 'extract', 'collected', 'degraded', 'removed')} for i, c in rt.cells.items()}}


BRIDGES[PSE_IID] = SpeedExtractorBridge
