"""Molecular spectroscopy beyond UV/IR/NMR in the material world: a cuvette, tube or slide from the ledger goes
into the instrument, the instrument's runtime measures what is really in it (the shared spectral library's cited records of the lab's
substances: assets/reactions/spectral_library/{fluorescence,cd_small_molecules,raman_solids,esr_radicals}.json), and the sample comes back
out unchanged (these instruments do not consume their sample).

* ``jasco_fp8350`` spectrofluorometer (FP8350Bridge): a four-window fluorescence cell (Hellma 101-QS, labware
  hellma_101_10_40_fluorescence_cell) in the 12.5 mm cell holder.  Every fluorophore of the liquid with a PhotochemCAD record goes to the
  runtime's trusted-host register_world_solution (1.0.3) at its molar concentration (fluorophores per formula unit: quinine sulfate
  dihydrate counts 2 quinine), when the liquid is the record's solvent (fluorescence.json solvent_rule); the runtime adds the inner filter
  of every absorber (centre-of-cell approximation, Lakowicz ch. 2).  A liquid without such a fluorophore is a solvent blank of its own
  solvent id - the blank must match the samples' solvent (the runtime's blank fingerprint).

The other bridges (class docstrings below): ``jasco_j1500`` CD (J1500Bridge), ``jasco_nrs5500`` Raman microscope (NRS5500Bridge),
``bruker_magnettechesr5000`` EPR (ESR5000Bridge), ``edinburgh_fls1000tcspc`` TCSPC lifetimes (FLS1000Bridge), ``jasco_cpl300`` and
``ultrafast_helios`` (minimal: library species only; CPL300Bridge, HeliosBridge), ``bruker_minispecmq20`` time-domain NMR (MQ20Bridge;
its dust cover is a loose part, mq20_dust_cover, taken off the sample orifice for use:
proton pools of water and olive oil, oil / water by T2).

``jasco_fvs6000`` (VCD) has no bridge, for three reasons: its liquid cell is a demountable BaF2 / CaF2 cell of 25-100 um path (the
runtime's path.configure; its example sample is 50 uL) that the labware catalog does not model and the robot's pipette (0.1-10 mL) cannot fill; every
measured VCD reference of its library is in a deuterated solvent (CDCl3 37, DMSO-d6 4, D2O 3 records) at 0.2-0.8 mol/L, none of which is
a world substance; and the references were accumulated for 4-16 h (library conditions 14400-57600 s), beyond any task's time budget.

Every refusal says why; the agent sees the notes in its place replies and ``chemlab robot look INST``; the evaluator reads the notes
(registrations with the truth: substances, concentrations, absorbance at the excitation band; measurement records).

The sample consumables are stocked in the analytical room's spectroscopy drawer (layout.EXTRA_PLACES 'spec_drawer', ``stock_drawer``).
"""
import json
import math
import os

from . import substances as S
from . import written as NW
from .bridges import BRIDGES, Bridge, _num
from .ledger import Container
from .world import WorldError

SPEC_DIR = S.REACTIONS_DIR / 'spectral_library'
DRAWER = 'spec_drawer'
DRAWER_STOCK = {   # kind -> (id prefix, catalog type, drawer positions): what the drawer holds at the start of the day
    'fluorescence_cell': ('fl_cell', 'labware.hellma_101_10_40_fluorescence_cell', ['F1', 'F2', 'F3', 'F4', 'F5', 'F6']),
    'cd_cell': ('cd_cell', 'labware.hellma_100_10_40_quartz_cuvette', ['F7', 'F8', 'F9', 'F10']),
    'epr_tube': ('epr_tube', 'labware.wilmad_707_sq_250m_epr_tube', ['F11', 'F12', 'F13', 'F14']),
    'nmr_tube_10mm': ('mq_tube', 'labware.wilmad_513_7pp_7_nmr_tube_10mm', ['F15', 'F16', 'F17', 'F18']),
    'slide': ('slide', 'labware.marienfeld_superior_slide_plain', ['F19', 'F20', 'F21', 'F22']),
}


def stock_drawer(world, *what):
    """Put the drawer's clean, empty consumables of kinds ``what`` into the ledger (<prefix>_1 ...), once per position; nothing for a
    type the catalog lacks or a drawer the layout lacks."""
    if DRAWER not in world.places:
        return
    for kind in what:
        prefix, tid, positions = DRAWER_STOCK[kind]
        if tid not in world.catalog():
            continue
        for k, pos in enumerate(positions, 1):
            cid = '%s_%d' % (prefix, k)
            if cid in world.containers or pos not in world.places[DRAWER]['positions'] or \
                    world.occupant({'place': DRAWER, 'position': pos}) is not None:
                continue
            world.new_container(cid, tid, {'place': DRAWER, 'position': pos},
                                label='clean, empty %s' % (world.catalog()[tid].get('name_en') or tid))


_LIB = {}


def library(name):
    """A modality file of the shared spectral library (cached)."""
    if name not in _LIB:
        _LIB[name] = json.loads((SPEC_DIR / name).read_text(encoding='utf-8'))
    return _LIB[name]


def _liquid(c):
    return c.phases()[0]


def _volume_m3(parts):
    return sum(m / (S.density(sid) or 1000.0) for sid, m in parts.items())


def solvent_match(rule, liquid):
    """Does the liquid {sid: kg} satisfy a fluorescence.json solvent_rule?  'solvent': that solvent is at least 90 % of the liquid's
    mass (assumption: a few % of another liquid still counts as the record's solvent); 'aqueous_acid': water is the main liquid and the
    acid's molar concentration lies in the rule's range."""
    if not rule or not liquid:
        return False
    tot = sum(liquid.values())
    if rule['kind'] == 'solvent':
        return liquid.get(rule['solvent'], 0.0) >= 0.90 * tot
    if rule['kind'] == 'aqueous_acid':
        if liquid.get('water', 0.0) < 0.5 * tot:
            return False
        acid = liquid.get(rule['acid'], 0.0) / S.molar_mass(rule['acid']) / (_volume_m3(liquid) * 1e3)     # mol/L
        lo, hi = rule['acid_mol_per_L']
        return lo <= acid <= hi
    return False


def solvent_id_of(liquid, records):
    """The runtime solvent id of a liquid: the source solvent of the first fluorescence record whose solvent rule it satisfies, else
    the world id of its main liquid component (a solvent no record was measured in)."""
    for rec in records.values():
        if solvent_match(rec.get('solvent_rule'), liquid):
            return rec['source_solvent']
    return max(liquid, key=liquid.get) if liquid else ''


# ======================================================================== shared: a 10 mm cell in a cell holder under a lid
CELL_MIN_FILL_M3 = 2.0e-6   # assumption: the beam centre lies 15 mm above the bottom of a 12.5 mm cell (the standard 15 mm centre height;
                            # the Hellma assets' optical_axis frame) - below about 20 mm of liquid (about 1.8 mL in the 10 x 9.5 mm bore,
                            # rounded up to 2 mL) the beam runs partly above the liquid
CELL_WINDOW_M = {           # usable wavelength range of the catalog's 10 mm cells (catalog sources: maker data)
    'labware.brand_ps_macro_cuvette_759005': (340e-9, 900e-9),          # BRAND 759005 '340-900 nm'
    'labware.hellma_100_10_40_quartz_cuvette': (200e-9, 2500e-9),       # Hellma 100-QS '200-2500 nm'
    'labware.hellma_101_10_40_fluorescence_cell': (200e-9, 2500e-9),    # Hellma 101-QS high-performance quartz '200-2500 nm'
}


class CellBridge(Bridge):
    """A filled 10 mm cell set into the runtime's cell holder (lid open), registered as a world solution and loaded; it comes out
    unchanged.  Subclasses give ``composition`` and ``host_register``."""
    PASSIVE_SLOTS = ('cell',)
    WHAT = 'cell'

    def _rt(self):
        return self.host

    def _lid(self):
        if not self._rt().opened:
            raise WorldError('LID_CLOSED', 'the sample compartment lid of %s is closed.' % self.iid,
                             'open it first: `chemlab run %s open lid`.' % self.iid)

    def _busy(self):
        if self._rt().phase == 'running':
            raise WorldError('BUSY', '%s is measuring.' % self.iid, 'wait for the scan to end (or stop it).')

    def check_place(self, c, slot):
        super().check_place(c, slot)
        self._lid()
        self._busy()
        vol = _volume_m3(_liquid(c))
        if vol < CELL_MIN_FILL_M3 - 1e-12:
            raise WorldError('UNDERFILLED', '%s holds %.2g mL: below about 2 mL the light beam (centre 15 mm above the cell bottom) '
                             'passes over the liquid.' % (c.id, vol * 1e6), 'fill the cell with at least 2 mL (it holds 3.5 mL).')

    def check_remove(self, c, slot):
        self._lid()
        self._busy()

    def check_reach(self, c, slot, verb):
        self._lid()
        self._busy()

    def check_fill(self, c, slot):
        self._lid()
        self._busy()

    def _unload(self, why):
        rt = self._rt()
        if rt.active:
            was = rt.active
            r = self.ev_invoke('sample.unload', {'recipient_id': 'lab_rack'})
            self.note(unloaded=was if r.get('status') == 'succeeded' else None, why=why, status=r.get('status'),
                      error=(r.get('error') or {}).get('code'))

    def _registry(self):
        return [self._rt().samples], self._rt().active

    def register(self, c):
        comps, solvent, truth, left, vol, extra = self.composition(c)
        sid = self.sample_id(c)
        try:
            out = self.host_register(sid, c, comps, solvent, vol, truth)
            r = self.ev_invoke('sample.load', {'sample_id': sid})
            ok, err = r.get('status') == 'succeeded', (r.get('error') or {}).get('code')
            kind = out.get('kind')
        except Exception as exc:                                            # the runtime's refusal (ActionRejected)
            ok, err, kind = False, str(exc), None
        self.note(container=c.id, registered=sid if ok else None, kind=kind, components=self.note_components(comps), solvent=solvent,
                  substances=truth, left_out=left, liquid_m3=vol, cell=c.type_id, error=err, **extra)
        self.registered(c, sid if ok else None)
        if not ok:
            return '%s did not take %s: %s' % (self.iid, c.id, NW.why(err))
        return 'the cell holder holds %s (%s%.2g mL); close the lid to measure' % (c.id, '' if NW.on() else '%s solution, ' % solvent, vol * 1e6)

    @staticmethod
    def note_components(comps):
        return comps

    def on_place(self, c, slot):
        self._unload('a cell set into the holder (the previous cell comes out)')
        return self.register(c)

    def on_fill(self, c, slot):
        if self._rt().active in (self.registrations.get(c.id) or []):
            self._unload('the cell in the holder was filled again')
        self.register(c)

    def on_remove(self, c, slot):
        if self._rt().active in (self.registrations.get(c.id) or []):
            self._unload('the cell taken out')

    def environment(self, c, slot):
        return {'temperature_K': self.world.ambient_K, 'evaporation': 'bridge'}     # a lidded cell in the closed compartment: no loss

    # ---------------------------------------------------------------- measurement record (evaluator)
    def measure_detail(self, reg):
        return {}

    def post_step(self, dt):
        rt = self._rt()
        if rt.phase in ('succeeded', 'cancelled', 'failed') and rt.operation_id and rt.operation_id != getattr(self, '_last_op', None):
            self._last_op = rt.operation_id
            reg = next((n for n in reversed(self.notes) if n.get('registered') == rt.active), None) if rt.active else None
            self.note(measured=rt.kind, phase=rt.phase, warning=getattr(rt, 'warning', ''), operation=rt.operation_id, sample=rt.active,
                      container=(reg or {}).get('container'), method=dict(rt.method or {}), points=[dict(p) for p in rt.points],
                      solvent=(reg or {}).get('solvent'), substances=(reg or {}).get('substances'), cell=(reg or {}).get('cell'),
                      **self.measure_detail(reg))


# ======================================================================== JASCO FP-8350 spectrofluorometer
FP_MAX_CONC_MOL_M3 = 1.0    # the runtime's largest concentration per component (solution.register schema)


class FP8350Bridge(CellBridge):
    slots = {'cell': {'fits': ('fluorescence_cell_12p5',),
                      'about': 'cell holder (12.5 mm square, 10 mm path, right-angle detection): a four-window fluorescence cell (Hellma 101-QS '
                               'fl_cell_* in the spec_drawer) - an absorption cell with frosted sides does not let the emission out; open the lid '
                               'to set a cell in or take it out, close it to measure; fill at least 2 mL so the beam passes through the liquid; '
                               'record the blank on a cell of the samples\' own solvent with the same method, then the samples'}}
    RECORDS = 'fluorescence.json'

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_drawer(world, 'fluorescence_cell')
        self._empty_holder()

    def _empty_holder(self):
        """envfix 12-03c: with a material world the cell holder starts as the world shows it - empty.  The default
        lab's set-up left a solvent cell loaded in the runtime ('blank_01', default_world 'standard') that no world cell stood for:
        `chemlab robot look` showed the holder free while `status` said 'sample in', and `blank` recorded that cell with no cell ever
        set in.  The runtime's own step is used (sample.unload, lid open - as the set-up leaves it; closed again if it was closed)."""
        rt = self._rt()
        if self.holding('cell') or rt.phase == 'running' or not rt.active:
            return
        was, closed = rt.active, not rt.opened
        if closed:
            self.ev_invoke('lid.set', {'opened': True})
        r = self.ev_invoke('sample.unload', {'recipient_id': 'lab_rack'})
        if closed:
            self.ev_invoke('lid.set', {'opened': False})
        # (no journal mark: nothing a checker reads a vessel at)
        self.notes.append({'fixture_removed': was if r.get('status') == 'succeeded' else None, 'error': (r.get('error') or {}).get('code'),
                           't': self.world.backend.now()})
        if r.get('status') == 'succeeded':
            # none of the set-up's cells (the loaded blank and the two solutions registered with it) is in the holder: the lab's
            # inventory does not list them as in the instrument (generic.inventory_items)
            self.fixtures_out = True

    def _no_cell(self):
        """(message, fix) while the runtime has no world cell to scan, from what stands in the holder; None: it has one."""
        look = 'see `chemlab robot look %s`.' % self.iid
        held = self.holding('cell')
        if not held:
            return 'the cell holder of %s is empty: no cell is in it.' % self.iid, look
        if self._rt().active:
            return None
        c = held[0]
        last = next((n for n in reversed(self.notes) if n.get('container') == c.id and 'registered' in n), None) or {}
        return ('%s is in the cell holder of %s, but %s did not take it as a sample (sample.loaded is false)%s.' % (
            c.id, self.iid, self.iid, ': %s' % NW.why(last['error']) if last.get('error') else ''), look)

    def requirement_detail(self, slot):
        """envfix 12-03c: `blank` / `measure` with sample.loaded false - what the world lacks ((message, fix); None: the mapping's own
        text stands)."""
        return self._no_cell() if slot == 'sample.loaded' else None

    def before_invoke(self, cap, args):
        """envfix 12-03c: a scan reads the cell in the holder.  With no world cell in it nothing is scanned: not a set-up sample still
        in the runtime (the removal above refused, or a state saved before it), and the instrument's own call says what is missing."""
        if cap == 'acquisition.start':
            said = self._no_cell()
            if said:
                raise WorldError('NO_SAMPLE', said[0], said[1])

    def check_place(self, c, slot):
        if c.family == 'cuvette' and 'fluorescence_cell_12p5' not in (c.fits or ()):
            raise WorldError('DOES_NOT_FIT', '%s is an absorption cell (%s): two of its sides are frosted, so the fluorescence emitted at right '
                             'angles cannot reach the detector.' % (c.id, c.info.get('name')),
                             'use a four-window fluorescence cell (fl_cell_* in the spec_drawer, Hellma 101-QS).')
        super().check_place(c, slot)

    def composition(self, c):
        """(components for the runtime, solvent id, truth, left_out, liquid volume, extra note fields) of container c's liquid."""
        liquid = _liquid(c)
        vol = _volume_m3(liquid)
        recs = library(self.RECORDS)['substances']
        rt = self._rt()
        comps, truth, left = [], {}, []
        for sid, kg in sorted(liquid.items()):
            rec = recs.get(sid)
            if rec is None:
                continue
            if not solvent_match(rec.get('solvent_rule'), liquid):
                left.append({'substance': sid, 'why': 'not in the solvent of its fluorescence record (%s)' % rec['source_solvent']})
                continue
            conc = kg / S.molar_mass(sid) * rec['fluorophores_per_formula_unit'] / vol         # mol of fluorophore per m3
            if rec['pcad_id'] not in rt.templates:
                left.append({'substance': sid, 'why': 'no runtime template %s' % rec['pcad_id']})
                continue
            if conc > FP_MAX_CONC_MOL_M3:
                left.append({'substance': sid, 'why': 'above the runtime range (%.3g mol/m3 > 1)' % conc})
                continue
            comps.append({'template_id': rec['pcad_id'], 'concentration_mol_m3': conc})
            truth[sid] = {'template_id': rec['pcad_id'], 'concentration_mol_m3': conc, 'kg_per_kg_liquid': kg / sum(liquid.values())}
        solvent = comps and recs[next(iter(truth))]['source_solvent'] or solvent_id_of(liquid, recs)
        return comps, solvent, truth, left, vol, {}

    def host_register(self, sid, c, comps, solvent, vol, truth):
        return self.host_call('register_world_solution', sample_id=sid, components=comps, solvent_id=solvent, volume_m3=min(vol, 3.5e-6),
                              truth={'container': c.id, 'substances': truth})

    def absorbance(self, comps, wavelength_m):
        """Total absorbance (10 mm) of the registered components at one wavelength (evaluator detail)."""
        import numpy as np
        rt = self._rt()
        a = 0.0
        for cpt in comps or []:
            r = rt.templates[cpt['template_id']]
            w, e = r['abs_wavelength_m'], r['epsilon_m2_mol']
            if w[0] <= wavelength_m <= w[-1]:
                a += max(0.0, float(np.interp(wavelength_m, w, e))) * cpt['concentration_mol_m3'] * 0.01
        return a

    def measure_detail(self, reg):
        m = self._rt().method or {}
        ex = m.get('excitation_m') if m.get('mode') != 'excitation' else None
        return {'absorbance_ex_10mm': self.absorbance((reg or {}).get('components'), ex) if ex else None}


# ======================================================================== JASCO J-1500 CD spectrometer
CD_RECORDS = 'cd_small_molecules.json'


class J1500Bridge(CellBridge):
    slots = {'cell': {'fits': ('cuvette_12p5',),
                      'about': 'cell holder in the nitrogen-purged sample chamber: a 10 mm square cell (quartz cd_cell_* Hellma 100-QS in the '
                               'spec_drawer; a PS cuvette is opaque below 340 nm); open the lid to set the cell in or take it out - opening lets '
                               'air in, purge again before measuring (Spectra Manager manual p.7: 2 L/min down to 185 nm); fill at least 2 mL; '
                               'record the blank on a cell of the solvent with the same method, then the samples (CD scale check: hardware '
                               'manual 4.3)'}}

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_drawer(world, 'cd_cell')

    def composition(self, c):
        liquid = _liquid(c)
        vol = _volume_m3(liquid)
        recs = library(CD_RECORDS)['records']
        by_sub = {s: (rid, r) for rid, r in recs.items() for s in r['world_substances']}
        tot = sum(liquid.values())
        aqueous = tot > 0 and liquid.get('water', 0.0) >= 0.5 * tot
        comps, truth, left = [], {}, []
        for sid, kg in sorted(liquid.items()):
            if sid not in by_sub:
                continue
            rid, r = by_sub[sid]
            if not aqueous or r['solvent'] != 'water':
                left.append({'substance': sid, 'why': 'its CD record is for an aqueous solution'})
                continue
            conc = kg / S.molar_mass(sid) / vol
            comps.append({'record': rid, 'wavelength_m': r['wavelength_m'], 'delta_epsilon_m2_mol': r['delta_epsilon_m2_mol'],
                          'mean_epsilon_m2_mol': r['mean_epsilon_m2_mol'], 'concentration_mol_m3': conc})
            truth[sid] = {'record': rid, 'concentration_mol_m3': conc, 'sign': r['sign'], 'kg_per_kg_liquid': kg / tot}
        solvent = 'water' if aqueous else (max(liquid, key=liquid.get) if liquid else '')
        return comps, solvent, truth, left, vol, {'window_m': CELL_WINDOW_M.get(c.type_id)}

    @staticmethod
    def note_components(comps):
        return [{'record': x['record'], 'concentration_mol_m3': x['concentration_mol_m3']} for x in comps]

    def host_register(self, sid, c, comps, solvent, vol, truth):
        win = CELL_WINDOW_M.get(c.type_id)
        quartz = win is not None and win[0] <= 200e-9
        return self.host_call('register_world_solution', sample_id=sid, components=comps, solvent_id=solvent, path_length_m=0.01,
                              volume_m3=min(vol, 3.5e-6), cell_shape='rectangular', cell_window_m=None if quartz else (win or (340e-9, 900e-9)),
                              truth={'container': c.id, 'substances': truth})


BRIDGES.update({
    'jasco_fp8350': FP8350Bridge,
    'jasco_j1500': J1500Bridge,
})


# ======================================================================== JASCO NRS-5500 Raman microscope
RAMAN_RECORDS = 'raman_solids.json'
SLIDE_HALF_M = 0.005        # assumption: the powder is spread over about 10 x 10 mm in the middle of the slide (the runtime's example sample)
SLIDE_LAYER_M = 1e-3        # assumption: about 1 mm of powder (focus at its surface, the runtime's focus_z 0)


NRS_STAGE_BY_HAND = os.environ.get('CHEMLAB_NRS_STAGE', '1') == '1'
"""row 585: the NRS-5500's standard sample stage is a manual XYZ stage (NRS-5500/5600 specification page,
references/manuals/jasco_nrs5500/datasheet__nrs_series_specifications.html: 'Standard Sample Stage: Manual XYZ stage (operable distance X: 75,
Y: 50, Z: 30 mm)').  As in practice, the stage is lowered by hand before a slide goes in and raised back to measure: `chemlab run jasco_nrs5500
lower stage` / `raise stage` (runtime stage.lower / stage.raise, agent, door open and laser off).  While the stage stands at the measuring
height (the asset: objective tip 24.5 mm over the sample at Z = 0) a slide is neither set onto the holder nor taken off it (STAGE_UP).
0 = as before (no stage check)."""
NRS_STAGE_LOWERED_M = -0.015       # the runtime's STAGE_Z_LOWERED_M: the bottom of the 30 mm Z travel


class NRS5500Bridge(Bridge):
    """JASCO NRS-5500 Raman microscope: a microscope slide with a little powder on the XY stage (door open to set it in).  Every solid
    on the slide with a 532 nm reference record of the shared library (raman_solids.json: RRUFF D-series, added to the runtime's library
    with its trusted-host add_world_templates, 1.0.3) becomes a region of the runtime's sample (sample.register): one region for a pure
    solid, side-by-side stripes along X of widths proportional to the mass fractions for a mixture (assumption: a microscope spot sees one
    grain at a time); solids without a record are left out (noted), liquid on the slide is not measured."""
    slots = {'stage': {'fits': ('microscope_slide_76x26',),
                       'about': 'XY sample stage under the objective (532 nm laser): a microscope slide (slide_* in the spec_drawer, Marienfeld 76 x '
                                '26 mm) with a few mg of the powder in the middle; open the door to set it in or take it out, close it before the '
                                'laser goes on (class 1 interlock); the stage starts at the centre of the slide' +
                                ('; the standard stage is a manual XYZ stage: lower it (`chemlab run jasco_nrs5500 lower stage`) before a slide '
                                 'goes in or comes out, raise it back to the measuring height (`... raise stage`) to measure' if NRS_STAGE_BY_HAND else '')}}
    PASSIVE_SLOTS = ('stage',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_drawer(world, 'slide')
        try:
            out = self.host_call('add_world_templates', records=list(library(RAMAN_RECORDS)['records'].values()))
            self.note(templates_added=out.get('added'))
        except Exception as exc:                                            # an older runtime without the entry: say so
            self.note(templates_added=None, error=str(exc))

    def _rt(self):
        return self.host

    def _door(self):
        if not self._rt().opened:
            raise WorldError('DOOR_CLOSED', 'the sample door of %s is closed.' % self.iid,
                             'open it first: `chemlab run %s open door`.' % self.iid)

    def _busy(self):
        if self._rt().phase == 'running':
            raise WorldError('BUSY', '%s is measuring.' % self.iid, 'wait for the acquisition to end (or stop it).')

    def _stage_down(self, what):
        """a slide goes onto / comes off the holder only with the manual Z stage lowered."""
        if not NRS_STAGE_BY_HAND or 'stage.lower' not in (self.inst.contract.get('capabilities') or {}):
            return
        z = float(self._rt().position[2])
        if z > NRS_STAGE_LOWERED_M + 1e-6:
            raise WorldError('STAGE_UP', 'the sample stage of %s is up (Z %.1f mm, the holder close under the objective): %s.'
                             % (self.iid, z * 1e3, what), 'lower it first: `chemlab run %s lower stage`.' % self.iid)

    def check_place(self, c, slot):
        super().check_place(c, slot)
        self._door()
        self._busy()
        self._stage_down('no slide can be set onto the holder')

    def check_remove(self, c, slot):
        self._door()
        self._busy()
        self._stage_down('%s cannot be taken off the holder' % c.id)

    def check_reach(self, c, slot, verb):
        raise WorldError('NO_ACCESS', '%s lies on the stage of %s under the objective.' % (c.id, self.iid),
                         'take the slide out first (door open), then add or take powder.')

    def check_fill(self, c, slot):
        raise WorldError('NO_ACCESS', '%s lies on the stage of %s.' % (c.id, self.iid), 'take the slide out first.')

    def _unload(self, why):
        rt = self._rt()
        if rt.active:
            was = rt.active
            r = self.ev_invoke('sample.unload', {'recipient_id': 'lab_rack'})
            self.note(unloaded=was if r.get('status') == 'succeeded' else None, why=why, status=r.get('status'),
                      error=(r.get('error') or {}).get('code'))

    def _registry(self):
        return [self._rt().samples], self._rt().active

    def register(self, c):
        _, solid, _ = c.phases()
        recs = library(RAMAN_RECORDS)['records']
        by_sub = {r['world_substance']: r for r in recs.values() if r.get('world_substance')}
        rt = self._rt()
        known = {s: kg for s, kg in solid.items() if s in by_sub and by_sub[s]['substance_id'] in rt.templates and kg > 0}
        left = sorted(s for s in solid if s not in known)
        if not known:
            self.note(container=c.id, registered=None, left_out=left, why='no 532 nm reference record for the solid on the slide' if solid
                      else 'no solid on the slide')
            self.registered(c, None)
            return ('nothing on %s gives a spectrum here: %s' % (c.id, 'the Raman reference library has no record of this solid' if solid
                                                                 else 'no powder on the slide'))
        tot = sum(known.values())
        regions, x = [], -SLIDE_HALF_M
        for s, kg in sorted(known.items(), key=lambda kv: -kv[1]):
            w = 2 * SLIDE_HALF_M * kg / tot
            regions.append({'template_id': by_sub[s]['substance_id'], 'x_min_m': x, 'x_max_m': min(SLIDE_HALF_M, x + w),
                            'y_min_m': -SLIDE_HALF_M, 'y_max_m': SLIDE_HALF_M, 'response_scale': 1.0})
            x += w
        sid = self.sample_id(c)
        args = {'sample_id': sid, 'mass_kg': max(1e-9, min(1.0, sum(solid.values()))), 'thickness_m': SLIDE_LAYER_M, 'focus_z_m': 0.0,
                'regions': regions, 'accept_synthetic_spatial_phantom': True}
        r = self.ev_invoke('sample.register', args)
        ok = r.get('status') == 'succeeded'
        if ok:
            r = self.ev_invoke('sample.load', {'sample_id': sid})
            ok = r.get('status') == 'succeeded'
        self.note(container=c.id, registered=sid if ok else None, args=args, substances={s: known[s] / tot for s in known},
                  left_out=left, error=None if ok else (r.get('error') or {}))
        self.registered(c, sid if ok else None)
        if not ok:
            return 'the Raman microscope did not take %s: %s' % (c.id, ((r.get('error') or {}).get('code')))
        return 'the slide lies on the stage (powder under the objective); close the door to measure'

    def on_place(self, c, slot):
        self._unload('a slide set onto the stage (the previous sample comes off)')
        return self.register(c)

    def on_remove(self, c, slot):
        if self._rt().active in (self.registrations.get(c.id) or []):
            self._unload('the slide taken off')

    def environment(self, c, slot):
        return {'temperature_K': self.world.ambient_K, 'evaporation': 'bridge'}

    def post_step(self, dt):
        rt = self._rt()
        if rt.phase in ('succeeded', 'cancelled', 'failed') and rt.operation_id and rt.operation_id != getattr(self, '_last_op', None):
            self._last_op = rt.operation_id
            reg = next((n for n in reversed(self.notes) if n.get('registered') == rt.active), None) if rt.active else None
            sp = rt.points[-1] if rt.points else None
            self.note(measured=rt.kind, phase=rt.phase, operation=rt.operation_id, sample=rt.active, container=(reg or {}).get('container'),
                      substances=(reg or {}).get('substances'), position_m=list(sp['position_m']) if sp else None,
                      method=dict(rt.method or {}), spectra=len(rt.points))


BRIDGES.update({
    'jasco_nrs5500': NRS5500Bridge,
})


# ======================================================================== Bruker Magnettech ESR5000 benchtop EPR
ESR_RECORDS = 'esr_radicals.json'
ESR_MIN_FILL_M3 = 2.0e-8    # assumption: at least 20 uL (about 3 mm of the 3 mm bore) so that liquid sits in the resonator
ESR_TUBE_OD_M = 0.004       # Wilmad 707-SQ-250M (scripts/labware/spectroscopy_cells.py)


def esr_world_records():
    """Runtime templates (add_world_radicals) from the shared library: one per radical and solvent with a cited coupling."""
    out = []
    for rid, r in library(ESR_RECORDS)['records'].items():
        for solvent, v in r['hyperfine_by_solvent'].items():
            out.append({'substance_id': 'world_%s_%s' % (rid, solvent), 'name': '%s in %s' % (r['name'], solvent), 'hyperfine_t': [v['a_iso_t']],
                        'nuclei': r['nuclei'], 'nuclear_spins': r['nuclear_spins'], 'equivalent_counts': r['equivalent_counts'],
                        'g_iso': r['g_iso'], 'source_linewidth_pp_t': r['linewidth_pp_t'],
                        'conditions': {'solvent_code': solvent, 'temperature_k': None, 'microwave_frequency_hz': None},
                        'source': {'citation': v['source'], 'url': v['url'], 'locator': v['locator'], 'g': r['g_source'],
                                   'linewidth': r['linewidth_source']},
                        'evidence': r['evidence']})
    return out


class ESR5000Bridge(Bridge):
    """Bruker Magnettech ESR5000: a quartz EPR tube with a solution put into the sample holder from the top (lid open).  A stable radical
    of the shared library (esr_radicals.json: TEMPO) in a solvent with a cited 14N coupling becomes the runtime's liquid sample (the
    template added with its trusted-host add_world_radicals, 1.0.3) at its molar concentration and the tube's liquid volume (every spin in
    the tube counts: no resonator active-length limit, assumption); a tube without a radical is a solvent blank of that solvent.  Aqueous
    solutions are refused: the brochure prescribes flat cells for lossy solvents such as water (T177515 p.7), which the lab lacks."""
    slots = {'tube': {'fits': ('epr_tube_4mm',),
                      'about': 'sample holder of the resonator, from the top: a quartz EPR tube (epr_tube_* in the spec_drawer, Wilmad 707-SQ-250M, 4 mm '
                               'OD) with the solution (at least 20 uL); open the lid to insert or take out the tube; water and other lossy solvents '
                               'need a flat cell (brochure p.7); record the blank on a tube of the solvent with the same method and temperature'}}
    PASSIVE_SLOTS = ('tube',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_drawer(world, 'epr_tube')
        try:
            out = self.host_call('add_world_radicals', records=esr_world_records())
            self.note(templates_added=out.get('added'))
        except Exception as exc:                                            # an older runtime without the entry: say so
            self.note(templates_added=None, error=str(exc))

    def _rt(self):
        return self.host

    def _lid(self):
        if not self._rt().opened:
            raise WorldError('LID_CLOSED', 'the sample lid of %s is closed.' % self.iid, 'open it first: `chemlab run %s open lid`.' % self.iid)

    def _busy(self):
        if self._rt().phase == 'running':
            raise WorldError('BUSY', '%s is measuring.' % self.iid, 'wait for the sweep to end (or stop it).')

    def check_place(self, c, slot):
        super().check_place(c, slot)
        self._lid()
        self._busy()
        liquid = _liquid(c)
        vol = _volume_m3(liquid)
        if vol < ESR_MIN_FILL_M3 - 1e-15:
            raise WorldError('UNDERFILLED', '%s holds %.2g uL: too little to reach the resonator.' % (c.id, vol * 1e9),
                             'fill the tube with at least 20 uL (0.1-0.2 mL is usual).')
        tot = sum(liquid.values())
        if liquid.get('water', 0.0) >= 0.5 * tot:
            raise WorldError('LOSSY_SOLVENT', 'an aqueous solution in a round tube absorbs the microwaves (high dielectric loss): the ESR5000 '
                             'brochure prescribes flat cells for water (T177515 p.7), which this lab does not have.',
                             'measure the radical in a non-polar or weakly polar solvent.')

    def check_remove(self, c, slot):
        self._lid()
        self._busy()

    def check_reach(self, c, slot, verb):
        raise WorldError('NO_ACCESS', '%s stands in the resonator of %s.' % (c.id, self.iid), 'take the tube out first (lid open).')

    def check_fill(self, c, slot):
        raise WorldError('NO_ACCESS', '%s stands in the resonator of %s.' % (c.id, self.iid), 'take the tube out first.')

    def _unload(self, why):
        rt = self._rt()
        if rt.active:
            was = rt.active
            r = self.ev_invoke('sample.unload', {'recipient_id': 'lab_rack'})
            self.note(unloaded=was if r.get('status') == 'succeeded' else None, why=why, status=r.get('status'),
                      error=(r.get('error') or {}).get('code'))

    def _registry(self):
        return [self._rt().samples], self._rt().active

    def register(self, c):
        liquid = _liquid(c)
        vol = _volume_m3(liquid)
        solvent = max(liquid, key=liquid.get)
        recs = library(ESR_RECORDS)['records']
        rt = self._rt()
        radical, left, truth = None, [], {}
        for sid, kg in sorted(liquid.items()):
            rid = next((k for k, r in recs.items() if sid in r['world_substances']), None)
            if rid is None:
                continue
            tid = 'world_%s_%s' % (rid, solvent)
            if tid not in rt.templates or radical is not None:
                left.append({'substance': sid, 'why': 'no cited coupling of %s in %s' % (rid, solvent) if tid not in rt.templates
                             else 'one radical per sample'})
                continue
            conc = kg / S.molar_mass(sid) / vol
            radical = (tid, conc, recs[rid])
            truth[sid] = {'template_id': tid, 'concentration_mol_m3': conc, 'spins': conc * vol * 6.02214076e23,
                          'kg_per_kg_liquid': kg / sum(liquid.values())}
        rec = radical[2] if radical else next(iter(recs.values()))
        sid = self.sample_id(c)
        args = {'sample_id': sid, 'kind': 'sample' if radical else 'blank', 'material_phase': 'liquid', 'template_id': radical[0] if radical else '',
                'solvent_code': solvent, 'volume_m3': min(vol, 1e-5), 'mass_kg': 0.0,
                'concentration_mol_m3': min(radical[1], 1000.0) if radical else 0.0, 'solid_spin_count': 0.0, 'g_assumed': None,
                'linewidth_pp_t': rec['linewidth_pp_t'], 'saturation_power_w': rec['saturation_power_w'],
                'reference_temperature_k': float(rt.temperature_k), 'tube_od_m': ESR_TUBE_OD_M,
                'accept_missing_source_conditions': True, 'accept_synthetic_solid': False}
        r = self.ev_invoke('sample.register', args)
        ok = r.get('status') == 'succeeded'
        if ok:
            r = self.ev_invoke('sample.load', {'sample_id': sid})
            ok = r.get('status') == 'succeeded'
        self.note(container=c.id, registered=sid if ok else None, args=args, substances=truth, left_out=left, liquid_m3=vol,
                  error=None if ok else (r.get('error') or {}))
        self.registered(c, sid if ok else None)
        if not ok:
            return 'the EPR spectrometer did not take %s: %s' % (c.id, (r.get('error') or {}).get('code'))
        return 'the tube stands in the resonator (%s%.2g mL); close the lid to measure' % ('' if NW.on() else '%s solution, ' % solvent, vol * 1e6)

    def on_place(self, c, slot):
        self._unload('a tube put into the resonator (the previous tube comes out)')
        return self.register(c)

    def on_remove(self, c, slot):
        if self._rt().active in (self.registrations.get(c.id) or []):
            self._unload('the tube taken out')

    def environment(self, c, slot):
        return {'temperature_K': float(self._rt().temperature_k), 'evaporation': 'bridge'}     # in the closed resonator: no loss modelled

    def post_step(self, dt):
        rt = self._rt()
        if rt.phase in ('succeeded', 'cancelled', 'failed') and rt.operation_id and rt.operation_id != getattr(self, '_last_op', None):
            self._last_op = rt.operation_id
            reg = next((n for n in reversed(self.notes) if n.get('registered') == rt.active), None) if rt.active else None
            self.note(measured=rt.kind, phase=rt.phase, operation=rt.operation_id, sample=rt.active, container=(reg or {}).get('container'),
                      substances=(reg or {}).get('substances'), liquid_m3=(reg or {}).get('liquid_m3'), method=dict(rt.method or {}),
                      points=[{'field_t': p['field_t'], 'intensity': p['intensity']} for p in rt.points])


BRIDGES.update({
    'bruker_magnettechesr5000': ESR5000Bridge,
})


# ======================================================================== Edinburgh FLS1000 TCSPC lifetime spectrometer
FLS_PHOTONS_PER_ABSORBED = 0.1   # assumption: the operator sets the source intensity so that a cell absorbing 1 - 10^-0.1 of the pulse with
                                 # quantum yield 1 gives about 2 % detection per pulse (the usual < 5 % TCSPC pile-up rule); capped at the
                                 # runtime's 4 %
_FP_TEMPLATES = {}


def fp_template(pid):
    """A PhotochemCAD record of the FP-8350 library (absorption and emission curves), read once."""
    if not _FP_TEMPLATES:
        path = S.REACTIONS_DIR.parent.parent / library('fluorescence.json')['spectra_library']
        _FP_TEMPLATES.update({r['substance_id']: r for r in json.loads(path.read_text(encoding='utf-8'))['templates']})
    return _FP_TEMPLATES[pid]


def fls_world_records():
    """Runtime templates (add_world_lifetimes) from the shared library: one per fluorophore and solvent with a cited lifetime."""
    out = []
    for sid, r in library('fluorescence.json')['substances'].items():
        for L in r['lifetimes']:
            out.append({'substance_id': 'world_%s_%s' % (sid, L['solvent']), 'name': '%s in %s' % (r['name'], L['solvent']),
                        'lifetime_s': L['lifetime_s'], 'emission_peak_m': r['emission_peak_m'],
                        'source': '%s; %s; emission peak: PhotochemCAD %s' % (L['source'], L['locator'], r['pcad_id']),
                        'conditions': {'solvent': L['solvent'], 'temperature_k': L['temperature_k'], 'deoxygenated': L['deoxygenated']},
                        'evidence': L['evidence']})
    return out


class FLS1000Bridge(Bridge):
    """Edinburgh FLS1000 with TCSPC: a four-window fluorescence cell in the cuvette holder.  The runtime leaves the sample-chamber lid and
    the arming of the pulsed source to the operator (evaluator capabilities); the lab operator (this bridge) lifts the lid for the robot,
    loads the cell (sample.load), closes the lid and arms the source when the spectrometer is on (user guide 2.3 p.24: the lids are
    interlocked).  Every fluorophore of the liquid with a cited lifetime in that solvent (fluorescence.json, Boens et al. 2007, added
    with the runtime's add_world_lifetimes, 1.0.2) is a component; photon weights follow its share of the light absorbed at the source
    wavelength (PhotochemCAD absorption) times its quantum yield; a cell without such a fluorophore is a scatterer (the solvent's
    scattered excitation light: the IRF reference, assumption).  A removed cell leaves the lid open (nothing is measured until the next)."""
    slots = {'cell': {'fits': ('fluorescence_cell_12p5',),
                      'about': 'cuvette holder in the sample chamber (right-angle detection): a four-window fluorescence cell (fl_cell_* in the '
                               'spec_drawer); the lab operator lifts the lid for the cell, closes it and arms the pulsed source when the '
                               'spectrometer is on; record the instrument response (IRF) on a cell of the pure solvent, then the samples'}}
    PASSIVE_SLOTS = ('cell',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_drawer(world, 'fluorescence_cell')
        try:
            out = self.host_call('add_world_lifetimes', records=fls_world_records())
            self.note(templates_added=out.get('added'))
        except Exception as exc:                                            # an older runtime without the entry: say so
            self.note(templates_added=None, error=str(exc))
        if not self.holding('cell'):
            # envfix 12-03c: with a material world the cuvette holder starts as the world shows it - empty.  The default
            # lab's set-up left a library dye loaded in the runtime ('reference_488', default_world 'standard') that no world cell stood
            # for: `chemlab robot look` showed the holder free while `status` said 'sample in', and `measure` counted its decay with
            # no cell ever set in.  The chamber stays as the set-up left it (lid closed, source armed)
            was = self._sample_out()
            if was:                                                         # (no journal mark: nothing a checker reads a vessel at)
                self.notes.append({'fixture_removed': was, 't': self.world.backend.now()})
                self.fixtures_out = {was}                                   # not listed as in the instrument (generic.inventory_items)

    def _rt(self):
        return self.host

    def _sample_out(self):
        """The cell is out of the holder: the runtime's sample record goes with it.  The runtime has no capability for that (its
        sample.load only puts one sample in the place of another), so the record is cleared here with the runtime's own volume
        book-keeping (what sample.load does for the sample it replaces).  Returns the sample id that left (None: none, or counting)."""
        rt = self._rt()
        if rt.sample is None or rt.phase == 'running':
            return None
        was = rt.sample.get('sample_id')
        rt._removed_v = getattr(rt, '_removed_v', 0.0) + (rt.sample.get('volume_m3') or 0.0)
        rt.sample = None
        rt.revision = getattr(rt, 'revision', 0) + 1
        touch = getattr(self.world.backend, '_touch', None)
        if callable(touch):
            touch(self.iid)                                                 # a reading kept from before is stale (Bridge.reading_key)
        return was

    def _no_cell(self, slot='sample.loaded'):
        """(message, fix) while no world cell is in the cuvette holder, else None."""
        rt = self._rt()
        held = self.holding('cell')
        if held:
            if rt.sample is not None or slot != 'sample.loaded':
                return None
            return ('%s is in the cuvette holder of %s, but %s has no sample loaded from it (sample.loaded is false).' % (
                held[0].id, self.iid, self.iid), 'see `chemlab robot look %s`.' % self.iid)
        if slot == 'cover.opened' and rt.opened:
            msg = 'the sample chamber of %s is open and its cuvette holder is empty: no cell is in it.'
        elif slot == 'source.armed' and not rt.armed:
            msg = 'the pulsed source of %s is not armed and its cuvette holder is empty: no cell is in the sample chamber.'
        else:
            msg = 'the cuvette holder of %s is empty: no cell is in its sample chamber.'
        return msg % self.iid, 'see `chemlab robot look %s`.' % self.iid

    def requirement_detail(self, slot):
        """envfix 12-03c: `blank` / `measure` refused for the lid, the source or the sample while the cuvette holder is empty - what the
        world lacks ((message, fix); None: the mapping's own text stands)."""
        return self._no_cell(slot) if slot in ('cover.opened', 'source.armed', 'sample.loaded') else None

    def before_invoke(self, cap, args):
        """envfix 12-03c: an acquisition counts the light from the cell in the holder.  With no world cell in it nothing is counted:
        not a set-up sample still in the runtime (a state saved before the removal above), and the instrument's own call says what
        is missing."""
        if cap in ('acquisition.start', 'irf.start', 'scan.start'):
            said = self._no_cell()
            if said:
                raise WorldError('NO_SAMPLE', said[0], said[1])

    def _busy(self):
        if self._rt().phase == 'running':
            raise WorldError('BUSY', '%s is counting.' % self.iid, 'wait for the acquisition to end (or stop it).')

    def _op(self, cap, args):
        r = self.ev_invoke(cap, args)
        if r.get('status') != 'succeeded':
            self.note(operator=cap, args=args, error=(r.get('error') or {}).get('code'))
        return r.get('status') == 'succeeded'

    def check_place(self, c, slot):
        if c.family == 'cuvette' and 'fluorescence_cell_12p5' not in (c.fits or ()):
            raise WorldError('DOES_NOT_FIT', '%s is an absorption cell (%s): its frosted sides do not let the emission out at right angles.'
                             % (c.id, c.info.get('name')), 'use a four-window fluorescence cell (fl_cell_* in the spec_drawer).')
        super().check_place(c, slot)
        self._busy()
        vol = _volume_m3(_liquid(c))
        if vol < CELL_MIN_FILL_M3 - 1e-12:
            raise WorldError('UNDERFILLED', '%s holds %.2g mL: below about 2 mL the beam passes over the liquid.' % (c.id, vol * 1e6),
                             'fill the cell with at least 2 mL.')

    def check_remove(self, c, slot):
        self._busy()

    def check_reach(self, c, slot, verb):
        raise WorldError('NO_ACCESS', '%s stands in the closed sample chamber of %s.' % (c.id, self.iid), 'take the cell out first.')

    def check_fill(self, c, slot):
        raise WorldError('NO_ACCESS', '%s stands in the sample chamber of %s.' % (c.id, self.iid), 'take the cell out first.')

    def composition(self, c):
        import numpy as np
        liquid = _liquid(c)
        vol = _volume_m3(liquid)
        recs = library('fluorescence.json')['substances']
        rt = self._rt()
        import sys
        sources = getattr(sys.modules.get(type(rt).__module__), 'SOURCES', {})          # the runtime's own source table
        wl = (sources.get(rt.plant['source_model']) or (None,))[0] if rt.plant else None
        parts, left, truth = [], [], {}
        for sid, kg in sorted(liquid.items()):
            rec = recs.get(sid)
            if rec is None:
                continue
            L = next((x for x in rec['lifetimes'] if liquid.get(x['solvent'], 0.0) >= 0.90 * sum(liquid.values())), None)
            tid = 'world_%s_%s' % (sid, L['solvent']) if L else None
            if L is None or tid not in rt.templates:
                left.append({'substance': sid, 'why': 'no cited lifetime in this solvent'})
                continue
            conc = kg / S.molar_mass(sid) * rec['fluorophores_per_formula_unit'] / vol
            r = fp_template(rec['pcad_id'])
            w, e = r['abs_wavelength_m'], r['epsilon_m2_mol']
            eps = max(0.0, float(np.interp(wl, w, e))) if wl and w[0] <= wl <= w[-1] else 0.0
            parts.append((tid, conc * eps * 0.01, rec['quantum_yield'], r))
            truth[sid] = {'template_id': tid, 'lifetime_s': L['lifetime_s'], 'concentration_mol_m3': conc}
        a_tot = sum(p[1] for p in parts)
        absorbed = 1.0 - 10 ** (-a_tot) if a_tot > 0 else 0.0
        bright = [absorbed * (p[1] / a_tot) * p[2] if a_tot > 0 else 0.0 for p in parts]
        return parts, bright, left, truth, vol, a_tot

    def register(self, c):
        import numpy as np
        parts, bright, left, truth, vol, a_tot = self.composition(c)
        sid = self.sample_id(c)
        tot = sum(bright)
        if parts and tot > 0:
            comps = [{'template_id': p[0], 'photon_weight': b / tot} for p, b in zip(parts, bright) if b > 0]
            s = sum(x['photon_weight'] for x in comps)
            comps[-1]['photon_weight'] += 1.0 - s                          # exactly 1 (the runtime's check)
            main = parts[int(np.argmax(bright))][3]
            y = np.maximum(np.asarray(main['emission_relative'], float), 0.0)
            x = np.asarray(main['em_wavelength_m'], float)
            above = x[y >= 0.5 * y.max()]
            sigma = float(max(1e-9, min(100e-9, (above.max() - above.min()) / 2.3548)))
            args = {'sample_id': sid, 'kind': 'fluorescent', 'components': comps, 'volume_m3': min(vol, 4e-6),
                    'mean_photons_per_pulse_at_peak': max(1e-8, min(0.04, FLS_PHOTONS_PER_ABSORBED * tot)),
                    'emission_sigma_m': sigma, 'accept_assumed_response': True}
        else:
            args = {'sample_id': sid, 'kind': 'scatterer', 'components': [], 'volume_m3': min(vol, 4e-6),
                    'mean_photons_per_pulse_at_peak': 0.01, 'emission_sigma_m': 20e-9, 'accept_assumed_response': True}
        ok = self._op('sample.cover', {'opened': True}) and self._op('sample.load', args)
        self._op('sample.cover', {'opened': False})
        if self._rt().powered:
            self._op('source.arm', {'enabled': True})
        self.note(container=c.id, registered=sid if ok else None, args=args, substances=truth, left_out=left, absorbance_source_10mm=a_tot,
                  liquid_m3=vol)
        self.registered(c, sid if ok else None)
        if not ok:
            return 'the operator could not load %s' % c.id
        return 'the operator set %s into the cuvette holder and closed the lid%s' % (
            c.id, ' (pulsed source armed)' if self._rt().armed else ' (the source is armed once the spectrometer is on)')

    def on_place(self, c, slot):
        return self.register(c)

    def on_remove(self, c, slot):
        self._op('sample.cover', {'opened': True})                       # the operator lifts the lid for the robot; it stays open
        self.post_step(0.0)                                              # an acquisition that ended on this cell is recorded with it
        self._sample_out()                                               # envfix 12-03c: the holder is empty, and `status` says so

    def after_invoke(self, cap, args, response):
        rt = self._rt()
        if cap == 'power.set' and response.get('status') in ('succeeded', 'accepted') and rt.powered and not rt.opened and rt.sample \
                and self.holding('cell'):
            self._op('source.arm', {'enabled': True})                    # the operator arms the source of a closed chamber with a cell

    def environment(self, c, slot):
        return {'temperature_K': self.world.ambient_K, 'evaporation': 'bridge'}

    def post_step(self, dt):
        rt = self._rt()
        if rt.phase in ('succeeded', 'cancelled', 'failed') and rt.operation_id and rt.operation_id != getattr(self, '_last_op', None):
            self._last_op = rt.operation_id
            sid = (rt.sample or {}).get('sample_id')
            reg = next((n for n in reversed(self.notes) if n.get('registered') == sid), None) if sid else None
            h = rt.histograms[-1] if rt.histograms else None
            self.note(measured=(h or {}).get('response_kind'), phase=rt.phase, operation=rt.operation_id, sample=sid,
                      container=(reg or {}).get('container'), substances=(reg or {}).get('substances'), method=dict(rt._run_method or {}),
                      counts=sum((h or {}).get('counts') or []), emission_wavelength_m=(h or {}).get('emission_wavelength_m'))

    def _registry(self):
        return None


BRIDGES.update({
    'edinburgh_fls1000tcspc': FLS1000Bridge,
})


# ======================================================================== shared: a cell the lab operator loads (cover / arming are not the agent's)
class OperatorCellBridge(Bridge):
    """A runtime whose sample cover (and source arming) the contract leaves to the lab operator: the bridge plays the operator - lifts the
    cover for the robot, unloads the previous cell, loads the new one (``host_args``) and closes the cover; a removed cell leaves the
    cover open (nothing to measure until the next).  Subclasses: COVER_CAP, ``host_args`` (None: nothing the runtime can take - noted)."""
    slots = {}
    PASSIVE_SLOTS = ('cell',)
    COVER_CAP = 'cover.set'
    COVER_ARG = 'opened'
    UNLOAD = True
    ARM = None                     # (capability, argument) the operator sets True once the cover is closed and the instrument is on

    def _rt(self):
        return self.host

    def _busy(self):
        if self._rt().phase == 'running':
            raise WorldError('BUSY', '%s is measuring.' % self.iid, 'wait for the acquisition to end (or stop it).')

    def _op(self, cap, args):
        r = self.ev_invoke(cap, args)
        if r.get('status') != 'succeeded':
            self.note(operator=cap, args=args, error=(r.get('error') or {}).get('code'))
        return r.get('status') == 'succeeded'

    def check_place(self, c, slot):
        if c.family == 'cuvette' and 'fluorescence_cell_12p5' not in (c.fits or ()) and self.NEEDS_FLUORESCENCE_CELL:
            raise WorldError('DOES_NOT_FIT', '%s is an absorption cell (%s): its frosted sides do not let the emission out at right angles.'
                             % (c.id, c.info.get('name')), 'use a four-window fluorescence cell (fl_cell_* in the spec_drawer).')
        super().check_place(c, slot)
        self._busy()
        vol = _volume_m3(_liquid(c))
        if vol < CELL_MIN_FILL_M3 - 1e-12:
            raise WorldError('UNDERFILLED', '%s holds %.2g mL: below about 2 mL the beam passes over the liquid.' % (c.id, vol * 1e6),
                             'fill the cell with at least 2 mL.')

    NEEDS_FLUORESCENCE_CELL = False

    def check_remove(self, c, slot):
        self._busy()

    def check_reach(self, c, slot, verb):
        raise WorldError('NO_ACCESS', '%s stands in the closed sample compartment of %s.' % (c.id, self.iid), 'take the cell out first.')

    def check_fill(self, c, slot):
        raise WorldError('NO_ACCESS', '%s stands in the sample compartment of %s.' % (c.id, self.iid), 'take the cell out first.')

    def _loaded(self):
        return getattr(self._rt(), 'sample', None)

    def register(self, c):
        args, truth, left, why = self.host_args(c, self.sample_id(c))
        ok = self._op(self.COVER_CAP, {self.COVER_ARG: True})
        if self.UNLOAD and self._loaded():
            self._op('sample.unload', {'recipient_id': 'lab_rack'})
        if args is not None and ok:
            ok = self._op('sample.load', args)
        self._op(self.COVER_CAP, {self.COVER_ARG: False})
        if self.ARM and getattr(self._rt(), 'powered', False):
            self._op(self.ARM[0], {self.ARM[1]: True})
        reg = args['sample_id'] if (args is not None and ok) else None
        self.note(container=c.id, registered=reg, args=args, substances=truth, left_out=left, why=why)
        self.registered(c, reg)
        if reg is None:
            return 'the operator set %s into the holder, but the %s cannot measure it: %s' % (c.id, self.iid, why or 'refused')
        return 'the operator set %s into the holder and closed the cover' % c.id

    def on_place(self, c, slot):
        return self.register(c)

    def on_remove(self, c, slot):
        self._op(self.COVER_CAP, {self.COVER_ARG: True})
        if self.UNLOAD and self._loaded():
            self._op('sample.unload', {'recipient_id': 'lab_rack'})

    def after_invoke(self, cap, args, response):
        rt = self._rt()
        if self.ARM and cap == 'power.set' and response.get('status') in ('succeeded', 'accepted') and getattr(rt, 'powered', False) \
                and not rt.opened and self._loaded() and self.holding('cell'):
            self._op(self.ARM[0], {self.ARM[1]: True})

    def environment(self, c, slot):
        return {'temperature_K': self.world.ambient_K, 'evaporation': 'bridge'}

    def _registry(self):
        return None

    def post_step(self, dt):
        rt = self._rt()
        if rt.phase in ('succeeded', 'cancelled', 'failed') and rt.operation_id and rt.operation_id != getattr(self, '_last_op', None):
            self._last_op = rt.operation_id
            sid = (self._loaded() or {}).get('sample_id')
            reg = next((n for n in reversed(self.notes) if n.get('registered') == sid), None) if sid else None
            self.note(measured=getattr(rt, 'kind', None) or 'acquisition', phase=rt.phase, operation=rt.operation_id, sample=sid,
                      container=(reg or {}).get('container'), substances=(reg or {}).get('substances'))


# ======================================================================== JASCO CPL-300 circularly polarised luminescence (minimal)
CPL_PL_RELATIVE = 1.0          # assumption: the runtime's PL amplitude is a host-defined relative scale (its contract); one unit for a world cell


class CPL300Bridge(OperatorCellBridge):
    """JASCO CPL-300 (minimal bridge, stated): a four-window fluorescence cell.  Enantiopure camphorquinone (>= 98 % one enantiomer of
    the camphorquinone; the runtime's measured literature PL / g_lum curves cpl_lit_001:S|R, Nat. Commun. 2023, 14, 1065 - JASCO's
    reference molecule) is loaded as measured_cpl; an achiral PhotochemCAD fluorophore of the runtime's library in its record's solvent as
    synthetic_cpl with g_lum exactly 0 (an achiral molecule in isotropic solution emits no CPL); a liquid without either is a blank.
    Scalemic camphorquinone is not representable (the runtime takes one enantiomer per sample): noted, nothing loaded."""
    slots = {'cell': {'fits': ('fluorescence_cell_12p5',),
                      'about': 'cell holder (12.5 mm square): a four-window fluorescence cell (fl_cell_* in the spec_drawer); the lab operator '
                               'opens the sample cover for the cell and closes it; blank on a cell of the solvent with the same method'}}
    NEEDS_FLUORESCENCE_CELL = True

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_drawer(world, 'fluorescence_cell')

    def host_args(self, c, sid):
        liquid = _liquid(c)
        vol = _volume_m3(liquid)
        solvent = max(liquid, key=liquid.get) if liquid else ''
        rt = self._rt()
        base = {'sample_id': sid, 'solvent': solvent, 'volume_m3': max(1e-9, min(vol, 3.5e-6)), 'peak_pl_relative': 0.0, 'synthetic_glum': 0.0,
                'accept_unknown_conditions': True, 'accept_synthetic_cpl': False, 'concentration_mol_m3': 0.0, 'template_id': '', 'kind': 'blank'}
        s_, r_ = liquid.get('camphorquinone_1s', 0.0), liquid.get('camphorquinone_1r', 0.0)
        if s_ + r_ > 0:
            if max(s_, r_) < 0.98 * (s_ + r_):
                return None, {'camphorquinone_ee': (s_ - r_) / (s_ + r_)}, [], ('only enantiopure camphorquinone has measured CPL here '
                                                                               '(the runtime takes one enantiomer per sample)')
            lab = 'S' if s_ > r_ else 'R'
            conc = (s_ + r_) / S.molar_mass('camphorquinone_1s') / vol
            return dict(base, kind='measured_cpl', template_id='cpl_lit_001:%s' % lab, concentration_mol_m3=min(conc, 1000.0),
                        peak_pl_relative=CPL_PL_RELATIVE), {'camphorquinone': {'enantiomer': lab, 'concentration_mol_m3': conc}}, [], None
        recs = library('fluorescence.json')['substances']
        for sid_, kg in sorted(liquid.items(), key=lambda kv: -kv[1]):
            rec = recs.get(sid_)
            if rec is None or rec['pcad_id'] not in rt.templates:
                continue
            if rt.templates[rec['pcad_id']].get('conditions', {}).get('solvent') != solvent:
                continue
            conc = kg / S.molar_mass(sid_) * rec['fluorophores_per_formula_unit'] / vol
            return dict(base, kind='synthetic_cpl', template_id=rec['pcad_id'], concentration_mol_m3=min(conc, 1000.0),
                        peak_pl_relative=CPL_PL_RELATIVE, accept_synthetic_cpl=True), {sid_: {'achiral': True, 'glum': 0.0,
                                                                                               'concentration_mol_m3': conc}}, [], None
        return base, {}, [], None


# ======================================================================== Ultrafast Systems HELIOS transient absorption (minimal)
TA_ESA = {'esa_center_m': 600e-9, 'esa_fwhm_m': 60e-9, 'esa_relative_strength': 0.5}   # assumption: the runtime's example excited-state
                                                                                        # absorption band - no cited ESA spectrum of the lab's dyes


class HeliosBridge(OperatorCellBridge):
    """Ultrafast Systems HELIOS (minimal bridge, stated): a 10 mm cell with a dye of the shared fluorescence records in its PhotochemCAD
    solvent is loaded with its measured ground-state spectrum (the runtime's template = the PhotochemCAD record), its cited S1 lifetime
    (Boens et al. 2007, the only kinetics with a source) and the runtime's example ESA band (assumption); a dye without a cited lifetime in
    that solvent is not loaded (noted).  The pump wavelength is the plant's (default 530 nm), where the lab's scintillator dyes do not
    absorb: the bleach then is zero, which is what the instrument would show."""
    slots = {'cell': {'fits': ('cuvette_12p5',),
                      'about': 'sample holder (12.5 mm square cell, 10 mm path in this lab): the lab operator opens the cover for the cell, '
                               'closes it and arms the external pump laser when the HELIOS is on'}}
    COVER_CAP = 'sample.cover'
    UNLOAD = False
    ARM = ('laser.arm', 'enabled')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_drawer(world, 'fluorescence_cell')

    def host_args(self, c, sid):
        liquid = _liquid(c)
        vol = _volume_m3(liquid)
        solvent = max(liquid, key=liquid.get) if liquid else ''
        rt = self._rt()
        recs = library('fluorescence.json')['substances']
        for sid_, kg in sorted(liquid.items(), key=lambda kv: -kv[1]):
            rec = recs.get(sid_)
            if rec is None:
                continue
            t = rt.templates.get(rec['pcad_id'])
            L = next((x for x in rec['lifetimes'] if x['solvent'] == solvent), None)
            if t is None or t.get('conditions', {}).get('solvent') != solvent or L is None:
                return None, {}, [sid_], 'no ground-state record or cited excited-state lifetime of %s in %s' % (
                    NW.said(sid_, 'what is in it'), NW.said(solvent, 'this solvent'))
            conc = kg / S.molar_mass(sid_) * rec['fluorophores_per_formula_unit'] / vol
            if not 1e-6 <= conc <= 1.0:
                return None, {}, [sid_], 'concentration %.3g mol/m3 outside the runtime range 1e-6..1' % conc
            return (dict({'sample_id': sid, 'template_id': rec['pcad_id'], 'solvent': solvent, 'concentration_mol_m3': conc,
                          'path_length_m': 0.01, 'volume_m3': max(1e-9, min(vol, 4e-6)), 'lifetimes_s': [L['lifetime_s']],
                          'kinetic_weights': [1.0], 'accept_assumed_kinetics': True}, **TA_ESA),
                    {sid_: {'template_id': rec['pcad_id'], 'lifetime_s': L['lifetime_s'], 'concentration_mol_m3': conc}}, [], None)
        return None, {}, [], 'no dye with a ground-state record in the cell'


BRIDGES.update({
    'jasco_cpl300': CPL300Bridge,
    'ultrafast_helios': HeliosBridge,
})


# ======================================================================== Bruker minispec mq20 time-domain NMR (oil / water by T2)
TD_RECORDS = 'td_nmr_relaxation.json'
MQ_TUBE_OD_M = 0.010        # Wilmad 513-7PP-7 (scripts/labware/spectroscopy_cells.py): 10 mm OD, 1 mL nominal (all of it inside the RF coil)
H_KG_MOL = 1.008e-3         # IUPAC conventional atomic weight of hydrogen (as in td_nmr_relaxation.json's hydrogen mass fractions)
MQ_COVER = 'mq20_dust_cover'        # the dust cover of the probe canal, a loose part the robot takes off and puts back
MQ_COVER_FAMILY = 'minispec_dust_cover'
MQ_COVER_KG = 0.011                 # ASSUMPTION (Bruker gives no drawing, material or mass of the cover): a clear plastic cap, a 30 mm disc
                                    # 4 mm thick with a 16 mm knob 31 mm high (9.1 cm3) in polycarbonate, 1.2 g/cm3
MQ_SLOT_TUBE, MQ_SLOT_COVER, MQ_SLOT_REST = 'tube', 'dust_cover', 'cover_rest'


def mq_cover_part(world, iid):
    """The dust cover of minispec iid as a ledger container the robot picks and places (it holds no matter; part of the instrument, not
    in the labware catalog - the pattern of bridges_poly.sampler_part).  It lies on the sample orifice at the start ("Leave the dust
    cover on the probe canal when the instrument is not in use", mq-series user manual E1400011 p.24)."""
    c = world.containers.get(MQ_COVER)
    if c is not None:
        return c
    c = Container(MQ_COVER, 'instrument_part.%s' % MQ_COVER, capacity_m3=0.0, empty_mass_kg=MQ_COVER_KG, closure=None,
                  location={'instrument': iid, 'slot': MQ_SLOT_COVER}, label='dust cover of the minispec mq20 probe canal',
                  temperature_K=world.ambient_K, family=MQ_COVER_FAMILY,
                  info={'graspable': True, 'name': 'Bruker minispec dust cover', 'brim_capacity_m3': 0.0, 'interior': {}, 'part_of': iid})
    world.containers[MQ_COVER] = c
    return c


class MQ20Bridge(Bridge):
    """Bruker minispec mq20: a 10 mm NMR tube put into the sample orifice of the 0.47 T magnet from the top.  Every liquid of
    the tube with a record in the shared library (td_nmr_relaxation.json: water, olive oil) becomes a proton pool of the runtime's
    trusted-host register_world_sample (1.0.2): its protons (mass x hydrogen mass fraction) and its R1/R2 against temperature; the
    receiver sees the sum, so a CPMG decay of an oil-water sample is the sum of two exponentials (oil T2 about 0.1 s, water about 3-4 s).
    The tube enters unpolarised: its magnetisation builds up with T1 (user manual E1400011 ch. 10, Fig. 10.1), so a scan started
    before about five water T1 under-reads the water.  Solids give no echo signal (T2 of tens of microseconds) and species without a
    record are left out (noted for the evaluator).

    the dust cover is a loose part of its own (mq20_dust_cover), as on the real instrument
    ("Leave the dust cover on the probe canal when the instrument is not in use", user manual E1400011 p.24; the top hatch and the blue
    inner lid of 5.6, p.31, are for exchanging the probe, not for samples).  Slots: ``tube`` (the sample orifice), ``dust_cover`` (the
    cover's place on the orifice, where it is at the start), ``cover_rest`` (on top of the magnet unit beside the orifice: where the
    cover is put down - the manual names no place, an assumption).  Facts refused: a tube into the orifice while the cover lies on it
    (COVER_ON); the cover onto the orifice while a tube stands in it (TUBE_IN_ORIFICE: the cover is modelled as a solid cap, an
    assumption - Bruker gives no drawing of it); `open lid` / `close lid` (NO_LID_DRIVE: nothing on the instrument moves the cover).
    The manual describes no lid interlock for a measurement (p.55 lists only the 'sample orifice status (sample inserted or not)'), so
    a measurement needs the tube, not the cover.  The runtime's own lid flag (the asset's first-version 45 mm lift, "a teaching
    assumption": it loads and unloads only with the flag open and starts a scan only with it shut) is moved by this bridge alone:
    opened only for the moment a tube is loaded or unloaded, shut otherwise; it says nothing about the cover."""
    slots = {'tube': {'fits': ('minispec_sample_tube', 'nmr_tube_10mm'),
                      'about': 'sample orifice of the 0.47 T magnet, from the top: a 10 mm NMR tube (mq_tube_* in the spec_drawer, Wilmad '
                               '513-7PP-7; at most 1 mL, all of it inside the RF coil).  The dust cover (mq20_dust_cover) lies on the '
                               'orifice while the instrument is not in use (user manual p.24).  A tube brought into the magnet is not '
                               'polarised yet - the magnetisation builds up with T1 (user manual ch. 10)'},
             'dust_cover': {'fits': (MQ_COVER_FAMILY,), 'about': 'the dust cover\'s place on the sample orifice (mq20_dust_cover; a loose '
                                                                 'cover, put on and taken off by hand)'},
             'cover_rest': {'fits': (MQ_COVER_FAMILY,), 'about': 'top of the magnet unit beside the sample orifice: where the dust cover '
                                                                 '(mq20_dust_cover) lies while tubes are measured'}}
    PASSIVE_SLOTS = ('tube', 'dust_cover', 'cover_rest')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_drawer(world, 'nmr_tube_10mm')
        self.part = mq_cover_part(world, iid)
        self._own_lid = False         # this bridge is moving the runtime's lid flag itself (not an agent's command)

    def _rt(self):
        return self.host

    def cover_on(self):
        """The dust cover lies on the sample orifice."""
        loc = self.part.location
        return loc.get('instrument') == self.iid and loc.get('slot') == MQ_SLOT_COVER

    def _flag(self, opened):
        """The runtime's lid flag (its own first-version lift), kept by the bridge: see the class doc."""
        if bool(self._rt().opened) == bool(opened):
            return
        self._own_lid = True
        try:
            r = self.ev_invoke('lid.set', {'opened': bool(opened)})
        finally:
            self._own_lid = False
        if r.get('status') != 'succeeded':
            self.note(lid_flag=bool(opened), status=r.get('status'), error=(r.get('error') or {}).get('code'))

    def _cover_off(self, c):
        if self.cover_on():
            raise WorldError('COVER_ON', 'the dust cover %s lies on the sample orifice of %s.' % (MQ_COVER, self.iid))

    def _busy(self):
        if self._rt().phase == 'running':
            raise WorldError('BUSY', '%s is acquiring.' % self.iid, 'wait for the scan to end (or stop it).')

    def check_place(self, c, slot):
        super().check_place(c, slot)
        if slot == MQ_SLOT_TUBE:
            self._cover_off(c)
            self._busy()
        elif slot == MQ_SLOT_COVER:
            tube = next(iter(self.holding(MQ_SLOT_TUBE)), None)
            if tube is not None:
                raise WorldError('TUBE_IN_ORIFICE', '%s stands in the sample orifice of %s: the dust cover does not go on over it.' % (
                    tube.id, self.iid))

    def check_remove(self, c, slot):
        if slot == MQ_SLOT_TUBE:
            self._busy()

    def check_reach(self, c, slot, verb):
        if c is self.part:
            raise WorldError('NOT_A_VESSEL', '%s is the dust cover of %s, not a vessel.' % (c.id, self.iid))
        raise WorldError('NO_ACCESS', '%s sits in the magnet of %s.' % (c.id, self.iid), 'take the tube out first.')

    def check_fill(self, c, slot):
        if c is self.part:
            raise WorldError('NOT_A_VESSEL', '%s is the dust cover of %s, not a vessel.' % (c.id, self.iid))
        raise WorldError('NO_ACCESS', '%s sits in the magnet of %s.' % (c.id, self.iid), 'take the tube out first.')

    def before_invoke(self, cap, args):
        if cap == 'lid.set' and not self._own_lid:
            raise WorldError('NO_LID_DRIVE', 'the dust cover of %s (%s, now %s) is a loose cover: nothing on the instrument moves it.' % (
                self.iid, MQ_COVER, self.part.where()))
        if cap != 'lid.set':
            self._flag(False)             # no lid interlock on the real instrument (class doc): the runtime's own flag stays shut

    def pre_step(self, dt):
        self._flag(False)

    def _unload(self, why):
        rt = self._rt()
        if rt.active:
            was = rt.active
            self._flag(True)
            r = self.ev_invoke('sample.unload', {'recipient_id': 'lab_rack'})
            self._flag(False)
            self.note(unloaded=was if r.get('status') == 'succeeded' else None, why=why, status=r.get('status'),
                      error=(r.get('error') or {}).get('code'))

    def _registry(self):
        return [self._rt().samples], self._rt().active

    @staticmethod
    def pools(liquid):
        """(runtime pools, truth {sid: {kg, protons_mol}}, left-out species) of a liquid {sid: kg}."""
        recs = library(TD_RECORDS)['records']
        pools, truth, left = [], {}, []
        for sid, kg in sorted(liquid.items()):
            rid = next((k for k, r in recs.items() if sid in r['world_substances']), None)
            if rid is None:
                left.append(sid)
                continue
            r = recs[rid]
            n = kg * r['h_mass_fraction'] / H_KG_MOL
            pools.append({'label': sid, 'protons_mol': n, 'r1_s_inv': r['r1_s_inv'], 'r2_s_inv': r['r2_s_inv']})
            truth[sid] = {'kg': kg, 'protons_mol': n, 'record': rid}
        return pools, truth, left

    def register(self, c):
        liquid = _liquid(c)
        vol = _volume_m3(liquid)
        pools, truth, left = self.pools(liquid)
        if not pools:                              # an empty tube (or nothing with protons on record): noise only
            r = library(TD_RECORDS)['records']['water']
            pools = [{'label': 'none', 'protons_mol': 0.0, 'r1_s_inv': r['r1_s_inv'], 'r2_s_inv': r['r2_s_inv']}]
        sid = self.sample_id(c)
        err = None
        self._flag(True)
        try:
            self.host_call('register_world_sample', sample_id=sid, pools=pools, volume_m3=max(vol, 1e-9), tube_od_m=MQ_TUBE_OD_M,
                           source='chemlab material world: td_nmr_relaxation.json (water: Simpson & Carr 1958; olive oil: Okay 2023)',
                           truth=truth)
            r = self.ev_invoke('sample.load', {'sample_id': sid})
            ok = r.get('status') == 'succeeded'
            err = None if ok else (r.get('error') or {})
        except Exception as exc:                   # the runtime refused the pools (say why to the evaluator)
            ok, err = False, {'code': str(exc)}
        self._flag(False)
        self.note(container=c.id, registered=sid if ok else None, substances=truth, left_out=left, liquid_m3=vol, solids=sorted(c.phases()[1]),
                  error=err)
        self.registered(c, sid if ok else None)
        if not ok:
            return 'the minispec did not take %s: %s' % (c.id, (err or {}).get('code'))
        return 'the tube sits in the magnet (%.2g mL)' % (vol * 1e6)

    def on_place(self, c, slot):
        if slot == MQ_SLOT_COVER:
            self.note(cover_on=True)
            return 'the dust cover lies on the sample orifice'
        if slot == MQ_SLOT_REST:
            return 'the dust cover lies on top of the magnet unit, beside the sample orifice'
        self._unload('a tube put into the magnet (the previous tube comes out)')
        return self.register(c)

    def on_remove(self, c, slot):
        if slot == MQ_SLOT_COVER:
            self.note(cover_on=False)
            return
        if slot != MQ_SLOT_TUBE:
            return
        if self._rt().active in (self.registrations.get(c.id) or []):
            self._unload('the tube taken out')

    def environment(self, c, slot):
        return {'temperature_K': float(self._rt().temperature), 'evaporation': 'bridge'}     # in the closed probe: no loss modelled

    def post_step(self, dt):
        rt = self._rt()
        if rt.phase in ('succeeded', 'cancelled', 'failed') and rt.operation_id and rt.operation_id != getattr(self, '_last_op', None):
            self._last_op = rt.operation_id
            reg = next((n for n in reversed(self.notes) if n.get('registered') == rt.active), None) if rt.active else None
            self.note(measured=(rt.method or {}).get('sequence'), phase=rt.phase, operation=rt.operation_id, sample=rt.active,
                      container=(reg or {}).get('container'), substances=(reg or {}).get('substances'), method=dict(rt.method or {}),
                      temperature_K=float(rt.temperature), n_points=len(rt.points),
                      points=[{'delay_s': p['delay_s'], 'signal': p['signal']} for p in rt.points[:4000]])


BRIDGES.update({
    'bruker_minispecmq20': MQ20Bridge,
})
