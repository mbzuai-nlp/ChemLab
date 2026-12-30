"""Chromatography, electrophoresis and sample-introduction front ends in the material world: a sample
from the ledger goes in, the instrument's runtime separates / measures what is really in it, the instrument's share of the
sample leaves the ledger.

* ``agilent_hplc1260`` Agilent 1260 Infinity III LC (HPLC1260Bridge): a 2 mL screw vial (Agilent 5182-0715, catalog) in the
  injector's sample position, injector door open to put it in or take it out (the runtime's own loading convention, door at
  least pi/3).  The vial becomes a runtime template sample (``register_template_sample``: spectral-library ids -> mol/m3; XLogP
  retention estimate + NIST UV curves, scripts/basic40_templates/agilent_hplc1260.py): every dissolved species with an HPLC
  template at up to 1000 mol/m3 (the runtime's range); a neat solvent above that is the sample's solvent and is left out (noted;
  the template's solvents water / methanol / acetonitrile have no UV curve anyway).  Each injection draws the method's
  injection volume from the vial; the needle stops 2 mm above the vial bottom (1260 Infinity III Multisampler specification:
  'Default needle height = 0 equates to 2 mm above the vial bottom'), so a vial with less than the liquid below that height
  plus the injection volume gives an air injection (recorded for the evaluator).
* ``thermo_dionexintegrion`` Dionex Integrion HPIC (IntegrionBridge): manual injection (operator's manual 22153-97003 p.55, the
  push method): a Luer syringe on the manual injection port inside the column compartment (door open) pushes its whole content
  through the sample loop (= the method's injection volume) to the valve waste; the loop holds the sample when several loop
  volumes went through (washout of a well-mixed loop, fill fraction 1 - exp(-V/V_loop), assumption).  The loop's anions go to the
  runtime (evaluator ``sample.load``: the ion library's species, the host-given retention volume and band width): retention
  on the installed IonPac AS18 4 x 250 mm (the runtime's consumables list) from the Thermo certificate of analysis of a
  060549 column (serial 230905176, 2023-09-05: 23 mM KOH, 1.0 mL/min, 30 C) and the AS18 data sheet (Fig. 6, 39 mM KOH), with
  the stoichiometric ion-exchange displacement model log k = log k_ref - z log([OH-]/[OH-]_ref) (z = analyte charge, the eluent
  charge 1) and a void time of 1.95 min at 1 mL/min fitted to both (see IC_* below).  Cations are not retained by the anion
  column set (left out, noted).
* the other instruments of the group follow below their own headers.

Every refusal says what the manual says; the agent reads the notes in the place replies and ``chemlab robot look INST``.
The runtimes are only driven through their own trusted-host methods and evaluator capabilities.
"""
import math
import os

from . import layout as L
from . import substances as S
from . import written as NW
from .bridges import BRIDGES, Bridge, GC8890BBridge, _num, register_robot_verbs
from .world import WorldError

P_ATM = S.P_ATM_PA

# the chromatography consumables the glassware cabinet does not hold (round 5 self-service places, ANNOUNCE 02:15): SCIEX
# universal vials A62251 with caps A62250 for the PA 800 Plus sample tray (catalog labware.sciex_universal_vial_2ml) in C1-C6
CHROM_TRAY = 'chrom_tray'
L.register_place(CHROM_TRAY, 'analysis', ['C%d' % k for k in range(1, 13)],
                 'chromatography consumables tray: SCIEX universal vials A62251 with caps (C1-C6, PA 800 Plus sample tray)')
CHROM_TRAY_STOCK = {'ce_vial': ('ce_vial', 'labware.sciex_universal_vial_2ml', ['C1', 'C2', 'C3', 'C4', 'C5', 'C6'])}


def stock_tray(world, *what):
    """Put the tray's clean, empty consumables of kinds ``what`` into the ledger (<prefix>_1 ...), nothing for a type the catalog lacks."""
    if CHROM_TRAY not in world.places:
        return
    for kind in what:
        prefix, tid, positions = CHROM_TRAY_STOCK[kind]
        if tid not in world.catalog():
            continue
        for k, pos in enumerate(positions, 1):
            cid = '%s_%d' % (prefix, k)
            if cid in world.containers or world.occupant({'place': CHROM_TRAY, 'position': pos}) is not None:
                continue
            world.new_container(cid, tid, {'place': CHROM_TRAY, 'position': pos},
                                label='clean, empty %s' % (world.catalog()[tid].get('name_en') or tid))


# ======================================================================== shared helpers
def _liquid(c):
    return c.phases()[0]


def _volume_m3(parts):
    return sum(m / (S.density(sid) or 1000.0) for sid, m in parts.items())


def liquid_mol_m3(c):
    """({sid: mol per m3 of liquid}, liquid volume m3) of container c's liquid phase (dissolved solids included)."""
    liq = _liquid(c)
    vol = _volume_m3(liq)
    if vol <= 0:
        return {}, 0.0
    return {sid: kg / S.molar_mass(sid) / vol for sid, kg in liq.items() if kg > 0}, vol


def _empty_liquid(c):
    """Take container c's whole liquid phase out (it went to an instrument's waste); returns {sid: kg}."""
    return c.take_liquid(c.liquid_volume_phase_m3() + 1e-12)


def _interp(x, xs, ys):
    if x <= xs[0]:
        return ys[0]
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 > x0 else y0
    return ys[-1]


def volume_below_height_m3(world, c, height_m):
    """Liquid volume a container holds below ``height_m`` above its inside bottom (catalog interior volume table), or None."""
    t = world.catalog().get(c.type_id) or {}
    it = t.get('interior') or {}
    table = it.get('volume_table_m_ml')
    if not table:
        return None
    floor = float(it.get('floor_m') or table[0][0])
    return _interp(floor + height_m, [r[0] for r in table], [r[1] * 1e-6 for r in table])


# ======================================================================== the default lab's set-up sample of the LC and the GC 8890B
class SampleTableFixtures:
    """envfix 12-03d, for the LC and the GC 8890B: with a material world the injector knows a sample only from a
    vial standing in its sample position (or from what another instrument of the world hands over to it).  The default lab's
    set-up sample ('mix1', host ``register_sample``: a previous user's arbitrary peaks) had no vial in the world: `chemlab robot
    look` showed the position free while `load mix1` and `run` returned its peaks with no vial ever put in.  It leaves the
    runtime's sample table when the world is built (kept in ``retired``, the evaluator's record).  Nothing else changes: a
    sample the world registered loads and runs as before."""
    VIAL_POSITION = 'sample vial position'      # the slot 'vial' in the refusal texts
    RUN_CAPS = ()                               # the capabilities that measure the loaded sample

    @staticmethod
    def _is_fixture(entry):
        """True for a sample-table entry the world did not register (the LC: what the world registers carries 'template')."""
        return 'template' not in entry

    def _clear_fixtures(self):
        """Take the set-up samples out of the runtime's sample table (one that is loaded stays until it is unloaded); the ids."""
        rt = self.inst.host.host
        ev = self.ev('sample.loaded', 'sample.id')
        loaded = ev.get('sample.id') if ev.get('sample.loaded') else None
        gone = []
        with rt._lock:
            for sid in list(rt._samples):
                if self._is_fixture(rt._samples[sid]) and sid != loaded:
                    self.retired[sid] = rt._samples.pop(sid)
                    gone.append(sid)
        if gone:
            # (no journal mark: nothing a checker reads a vessel at)
            self.notes.append({'fixture_removed': gone, 't': self.world.backend.now()})
            self.fixtures_out = set(getattr(self, 'fixtures_out', None) or ()) | set(gone)    # generic.inventory_items
        return gone

    def _fixture_loaded(self):
        """True when the runtime has a set-up sample loaded (a state saved before the removal above)."""
        ev = self.ev('sample.loaded', 'sample.id')
        e = self.inst.host.host._samples.get(ev.get('sample.id')) if ev.get('sample.loaded') else None
        return e is not None and self._is_fixture(e)

    def _empty_position(self):
        return 'the %s of %s is empty: no vial is in it' % (self.VIAL_POSITION, self.iid), 'see `chemlab robot look %s`.' % self.iid

    def load_detail(self, sample):
        """`load SAMPLE` with a sample id the injector does not know while no vial stands in its sample position: (message, fix)
        from the world; None: the runtime answers the load itself (compile/classes/chromatography.world_detail)."""
        self._clear_fixtures()
        if self.holding('vial') or sample in self.inst.host.host._samples:
            return None
        msg, fix = self._empty_position()
        return '%s, and %s knows no sample %r.' % (msg, self.iid, sample), fix

    def requirement_detail(self, slot):
        """`run` with sample.loaded false while no vial stands in the sample position and the injector knows no sample at all:
        (message, fix) from the world; None: the mapping's own text stands."""
        if slot != 'sample.loaded' or self.holding('vial'):
            return None
        self._clear_fixtures()
        if self.inst.host.host._samples:        # a sample it knows (handed over by another instrument) can still be loaded
            return None
        msg, fix = self._empty_position()
        return msg + ' (sample.loaded is false).', fix

    def run_detail(self, args):
        """`run` on a set-up sample still loaded in the runtime (a state saved before the removal) with no vial in the position."""
        if self.holding('vial') or not self._fixture_loaded():
            return None
        msg, fix = self._empty_position()
        return msg + '.', fix

    def fixture_before_invoke(self, cap, args):
        """The instrument's own calls answer the same way (`chemlab call`): no set-up sample is loaded or measured."""
        if cap == 'sample.load':
            said = self.load_detail((args or {}).get('sample_id'))
        elif cap in self.RUN_CAPS:
            said = self.run_detail(args)
        else:
            return
        if said:
            raise WorldError('NO_SAMPLE', said[0], said[1])


class GC8890BVialBridge(SampleTableFixtures, GC8890BBridge):
    """The GC 8890B bridge of world/bridges.py without the default lab's set-up sample (SampleTableFixtures)."""
    RUN_CAPS = ('run.start',)

    @staticmethod
    def _is_fixture(entry):
        """The 8890 runtime keeps its set-up sample as a template vial too (register_sample without peaks: the FID checkout
        standard, truth 'standard'); what the world registers names its vessel (truth 'container': a vial of this bridge, a
        sorbent tube of the thermal desorber) or its front end (truth 'source': an inlet injection)."""
        truth = entry.get('truth') or {}
        return 'container' not in truth and 'source' not in truth

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._clear_fixtures()

    def before_invoke(self, cap, args):
        self.fixture_before_invoke(cap, args)
        return GC8890BBridge.before_invoke(self, cap, args)


BRIDGES['agilent_gc8890b'] = GC8890BVialBridge


# ======================================================================== Agilent 1260 Infinity III LC (HPLC)
HPLC = 'agilent_hplc1260'
HPLC_DOOR_LOAD_RAD = math.pi / 3     # the runtime's loading clearance: sample.load / unload need the door at least pi/3 open
HPLC_NEEDLE_HEIGHT_M = 0.002         # 1260 Infinity III Multisampler specification (operating manual online help, technical
                                     # data): 'Default needle height = 0 equates to 2 mm above the vial bottom'
HPLC_VIAL_TYPES = ('labware.agilent_vial_2ml_screw',)   # 'Sample capacity 132 x 2 mL vial' (same specification table)


class HPLC1260Bridge(SampleTableFixtures, Bridge):
    """Agilent 1260 Infinity III LC: the vial in the injector's sample position becomes a template sample of the runtime."""
    VIAL_POSITION = 'injector sample position'
    RUN_CAPS = ('chromatography.measure',)
    slots = {'vial': {'fits': ('vial_12x32',),
                      'about': 'injector sample position: one 2 mL screw-top vial (Agilent 5182-0715; capped is fine, the needle goes '
                               'through the septum); open the injector door to put it in or take it out; the needle draws the method\'s '
                               'injection volume from 2 mm above the vial bottom (keep at least ~0.3 mL in the vial); the injector then '
                               'knows the vial by a sample id (in the place reply) for `load`'}}

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._phantoms_retired = False
        self._retire_phantoms()                     # envfix 12-03d: when the world is built (SampleTableFixtures)

    def _templates(self):
        from ..hosts import import_runtime
        return import_runtime('scripts.basic40_templates.agilent_hplc1260')

    def _door_open(self):
        return (_num(self.ev('door.angle_rad').get('door.angle_rad')) or 0.0) >= HPLC_DOOR_LOAD_RAD - 1e-9

    def _door_refusal(self, what):
        return WorldError('DOOR_CLOSED', 'the injector door of %s is closed: %s.' % (self.iid, what),
                          'open it first: `chemlab run %s open door` (or `chemlab call %s door.set_angle --angle_rad 1.5`).' % (self.iid, self.iid))

    def check_place(self, c, slot):
        if c.type_id not in HPLC_VIAL_TYPES:
            raise WorldError('DOES_NOT_FIT', '%s:%s takes a 2 mL screw-top autosampler vial (Agilent 5182-0715), not %s.' % (
                self.iid, slot, c.info.get('name')), 'pipette about 1 mL of the sample into a clean vial_2ml_* first.')
        if not self._door_open():
            raise self._door_refusal('a vial cannot go in')

    def check_remove(self, c, slot):
        if not self._door_open():
            raise self._door_refusal('the vial cannot be taken out')
        if (self.ev('run.status').get('run.status')) == 'running' and self.ev('sample.loaded').get('sample.loaded'):
            raise WorldError('RUN_ACTIVE', 'a run of %s is in progress: the vial stays in the injector until it ends.' % self.iid,
                             'wait for the run (`chemlab run %s wait`) or stop it.' % self.iid)

    def check_reach(self, c, slot, verb):
        if not self._door_open():
            raise self._door_refusal('the vial is behind it')

    def check_fill(self, c, slot):
        if not self._door_open():
            raise self._door_refusal('nothing can be pipetted into the vial behind it')

    # ---------------------------------------------------------------- registration
    def _retire_phantoms(self):
        """The default lab's fixture sample ('mix1', a previous user's arbitrary peaks, no world container) leaves the injector's
        sample table (evaluator record kept in ``retired``); a loaded one stays until it is unloaded.  envfix 12-03d: when the
        world is built, not at the first world vial (SampleTableFixtures); asked again at a vial (a state saved before that)."""
        self._phantoms_retired = True
        self._clear_fixtures()

    def register(self, c):
        T = self._templates()
        conc, vol = liquid_mol_m3(c)
        comp, left_out, solvent = {}, [], []
        table = T._table()
        for sid, x in sorted(conc.items(), key=lambda kv: -kv[1]):
            cid = T.common.resolve_compound_id(sid)
            if cid is None or cid not in table:
                left_out.append(sid)
            elif x > T.MAX_CONCENTRATION_MOL_M3:
                solvent.append(sid)
            elif len(comp) >= T.MAX_SPECIES:
                left_out.append(sid)
            else:
                comp[cid] = x
        if not comp:
            self.note(container=c.id, registered=None, left_out=left_out, solvent=solvent, liquid_m3=vol)
            self.registered(c, None)
            return None, ('%s holds nothing the injector could take' % c.id) if vol <= 0 else \
                'nothing in %s gives a peak this LC knows (no sample id; the injector would inject the solvent only)' % c.id
        sid = self.sample_id(c)
        self.host_call('register_template_sample', sample_id=sid, composition_mol_m3=comp, truth={'container': c.id})
        self.note(container=c.id, registered=sid, composition_mol_m3=comp, left_out=left_out, solvent=solvent, liquid_m3=vol)
        self.registered(c, sid)
        return sid, 'the LC knows this vial as sample %s (`chemlab run %s load %s`)' % (sid, self.iid, sid)

    def _registry(self):
        ev = self.ev('sample.loaded', 'sample.id')
        return [self.inst.host.host._samples], (ev.get('sample.id') if ev.get('sample.loaded') else None)

    def on_place(self, c, slot):
        self._retire_phantoms()
        return self.register(c)[1]

    def on_fill(self, c, slot):
        self.register(c)

    def on_remove(self, c, slot):
        ev = self.ev('sample.loaded', 'sample.id')
        if ev.get('sample.loaded') and ev.get('sample.id') in self.registrations.get(c.id, []):
            from ..labbackend import OPERATOR
            r = self.world.backend._invoke_raw(self.inst, OPERATOR, 'sample.unload', {}, self.request_id('unload'))
            self.note(container=c.id, unloaded=r.get('status'), error=(r.get('error') or {}).get('code'))

    # ---------------------------------------------------------------- injections (the needle draws from the vial)
    def _vial(self):
        held = self.holding('vial')
        return held[0] if held else None

    def before_invoke(self, cap, args):
        self.fixture_before_invoke(cap, args)       # envfix 12-03d: no set-up sample is loaded or measured
        if cap == 'sample.load':
            self.retire_stale()
        if cap == 'chromatography.measure' and not self.ev('sample.loaded').get('sample.loaded'):
            # envfix 12-03d: the runtime refuses this with a bare PRECONDITION_FAILED; with no vial in the position and no
            # sample known, the call says what is missing
            said = self.requirement_detail('sample.loaded')
            if said:
                raise WorldError('NO_SAMPLE', said[0], said[1])

    def after_invoke(self, cap, args, response):
        if cap != 'chromatography.measure' or response.get('status') not in ('accepted', 'succeeded'):
            return
        ev = self.ev('sample.id', 'method.injection_volume_m3', 'method.flow_m3_s', 'method.wavelength_m', 'method.run_duration_s',
                     'method.column_temperature_k', 'method.gradient', 'run.operation_id')
        c = self._vial()
        inj = _num(ev.get('method.injection_volume_m3')) or 0.0
        drawn, air = {}, False
        if c is not None and ev.get('sample.id') in self.registrations.get(c.id, []):
            dead = volume_below_height_m3(self.world, c, HPLC_NEEDLE_HEIGHT_M) or 0.0
            have = c.liquid_volume_phase_m3()
            air = have < dead + inj
            if not air:
                drawn = c.take_liquid(inj)
        self.note(run_started=ev.get('sample.id'), operation_id=ev.get('run.operation_id') or response.get('operation_id'),
                  container=c.id if c is not None else None, drawn_kg=drawn, air_injection=air,
                  method={'flow_m3_s': _num(ev.get('method.flow_m3_s')), 'injection_volume_m3': inj,
                          'wavelength_m': _num(ev.get('method.wavelength_m')), 'run_duration_s': _num(ev.get('method.run_duration_s')),
                          'column_temperature_K': _num(ev.get('method.column_temperature_k')), 'gradient': ev.get('method.gradient')})

    def runs(self):
        """Evaluator: every run started on the LC by the agent, oldest first: the run note plus the runtime's own operation record
        (status, elapsed, the chromatogram with its peak table) - what was measured, independent of what is loaded now."""
        ops = getattr(self.inst.host.host, '_operations', {}) or {}
        out = []
        for n in self.notes:
            if 'run_started' not in n:
                continue
            op = ops.get(n.get('operation_id')) or {}
            reg = next((m for m in self.notes if m.get('registered') == n['run_started']), None)
            out.append(dict(n, status=op.get('status'), chromatogram=op.get('chromatogram'), registration=reg))
        return out


# ======================================================================== Dionex Integrion HPIC (ion chromatography)
IC = 'thermo_dionexintegrion'
IC_MIN_FLUSH_VOLUMES = 3.0         # the manual's 'overfill the sample loop with several sample loop volumes' (p.55): fewer than 3
                                   # leaves a diluted loop (fill fraction below 95 % with the washout assumption below)
# Retention on the installed IonPac AS18 4 x 250 mm (P/N 060549; the runtime's CONSUMABLES 'separator' 060549, guard AG18 064149):
# (retention time in min at 23 mM KOH, 1.0 mL/min, 30 C; plate number EP) from the Thermo Fisher certificate of analysis of column
# serial 230905176, lot 02306061, 2023-09-05 (documents.thermofisher.com/TFS-Assets/certificate/SUNY/COA/COA_060549_230905176_1.pdf,
# peak table), and z = the analyte's charge in the hydroxide eluent (stoichiometric displacement model of ion-exchange retention,
# log k = const - (x/y) log[E], x analyte charge, y eluent charge: P. R. Haddad, P. E. Jackson, Ion Chromatography - Principles and
# Applications, Elsevier 1990, ch. 5).  The void time IC_T0_MIN is fitted to the COA times and the apex times of the AS18 data sheet
# (Dionex 2011 'IonPac AS18 Anion-Exchange Column', Fig. 6: 39 mM KOH, 1.0 mL/min, 30 C; digitized: F 2.61, Cl 3.73, NO2 4.51,
# SO4 4.91, Br 6.36, NO3 7.54, PO4 8.42 min); with t0 = 1.95 min the 39 mM times are reproduced within 0.1 min.
IC_REF_ELUENT_MOL_M3 = 23.0
IC_T0_MIN = 1.95                   # void time at 1.0 mL/min -> void volume 1.95 mL (fit, see above; 62 % of the 3.14 mL column)
IC_RETENTION = {   # ion library id: (t_R min at 23 mM, z for the retention law, plate number)
    'f_anion1': (3.14, 1.0, 8451.0),
    'cl_anion1': (5.03, 1.0, 11040.0),
    'no2_anion1': (6.38, 1.0, 8067.0),
    'br_anion1': (9.31, 1.0, 9831.0),
    'so4_2_anion2': (10.27, 2.0, 7753.0),
    'no3_anion1': (11.38, 1.0, 9162.0),
}
# phosphate is not in the certificate: its retention comes from the data sheet's 39 mM apex (8.42 min) with an effective charge 2.6
# (PO4(3-)/HPO4(2-) at the eluent pH 12.4-12.6, pKa3 12.32 - CRC Handbook of Chemistry and Physics, dissociation constants of
# inorganic acids; assumption: one effective charge over 20-40 mM) and the sulfate plate number (assumption).  It is detected as
# its suppressed acid's first dissociation (H2PO4- + H+ in the ion library; assumption: H3PO4 pKa1 2.15, mostly dissociated at
# the micro- to millimolar levels of an IC band).
IC_PHOSPHATE = ('h2po4_anion1', 8.42, 39.0, 2.6, 7753.0)
IC_ANIONS = {      # world substance -> {ion library id: ions per formula unit} (formulas checked in tests_world/test_bridge_chrom.py)
    'sodium_chloride': {'cl_anion1': 1}, 'potassium_chloride': {'cl_anion1': 1}, 'ammonium_chloride': {'cl_anion1': 1},
    'lithium_chloride': {'cl_anion1': 1}, 'zinc_chloride': {'cl_anion1': 2}, 'cadmium_chloride': {'cl_anion1': 2},
    'hydrochloric_acid': {'cl_anion1': 1}, 'hydrogen_chloride': {'cl_anion1': 1},
    'sodium_nitrate': {'no3_anion1': 1}, 'potassium_nitrate': {'no3_anion1': 1}, 'silver_nitrate': {'no3_anion1': 1},
    'nitric_acid': {'no3_anion1': 1}, 'calcium_nitrate': {'no3_anion1': 2}, 'magnesium_nitrate': {'no3_anion1': 2},
    'copper_nitrate': {'no3_anion1': 2}, 'iron_nitrate': {'no3_anion1': 3},
    'sodium_nitrite': {'no2_anion1': 1},
    'potassium_bromide': {'br_anion1': 1},
    'sodium_sulfate': {'so4_2_anion2': 1}, 'copper_sulfate': {'so4_2_anion2': 1}, 'copper_sulfate_monohydrate': {'so4_2_anion2': 1},
    'copper_sulfate_trihydrate': {'so4_2_anion2': 1}, 'copper_sulfate_pentahydrate': {'so4_2_anion2': 1},
    'sulfuric_acid': {'so4_2_anion2': 1}, 'calcium_sulfate_dihydrate': {'so4_2_anion2': 1}, 'calcium_sulfate_hemihydrate': {'so4_2_anion2': 1},
    'potassium_dihydrogen_phosphate': {'h2po4_anion1': 1}, 'sodium_dihydrogen_phosphate': {'h2po4_anion1': 1},
    'disodium_hydrogen_phosphate': {'h2po4_anion1': 1},
}
IC_DOOR_OPEN_RAD = 0.5             # the column compartment door counts as open for a hand at the injection port (assumption)
IC_COLUMN_CLEAR_MOL = 1e-14        # the runtime's own threshold (acquisition.start / method.configure): more than this of the injected
                                   # ions still on the column = not clear (scripts/asset_runtime/thermo_dionexintegrion.py)


def ic_retention(ion, eluent_mol_m3):
    """(retention volume m3, width fraction) of an anion on the AS18 at a KOH eluent concentration (mol/m3), or None."""
    t0 = IC_T0_MIN
    if ion == IC_PHOSPHATE[0]:
        _, t_ref, c_ref, z, n = IC_PHOSPHATE
    elif ion in IC_RETENTION:
        t_ref, z, n = IC_RETENTION[ion]
        c_ref = IC_REF_ELUENT_MOL_M3
    else:
        return None
    k_ref = (t_ref - t0) / t0
    k = k_ref * (c_ref / max(eluent_mol_m3, 0.1)) ** z
    v_r = t0 * 1e-6 * (1.0 + k)                      # t0 [min] at 1 mL/min -> void volume [m3]
    return v_r, max(0.01, 1.0 / math.sqrt(n))       # the runtime's band: lognormal width fraction (>= 0.01, its schema)


def ic_anions(c):
    """{ion library id: mol/m3} of the anions dissolved in container c's liquid ({} for none), and what was left out."""
    conc, vol = liquid_mol_m3(c)
    out, left = {}, []
    for sid, x in conc.items():
        ions = IC_ANIONS.get(sid)
        if not ions:
            if sid != 'water':
                left.append(sid)
            continue
        for ion, n in ions.items():
            out[ion] = out.get(ion, 0.0) + n * x
    return out, left


class IntegrionBridge(Bridge):
    """Dionex Integrion HPIC: manual injection through the column compartment's injection port (push method, manual p.55)."""
    slots = {'injection_port': {'fits': ('syringe',), 'port': 'luer',      # a female Luer fitting (no needle on the syringe)
                                'about': 'manual injection port inside the column compartment (operator\'s manual p.55, push method): open the '
                                         'compartment door, set a Luer syringe filled with the sample on the port - its whole content is '
                                         'pushed through the sample loop (the method\'s injection volume) to the valve waste; push several loop '
                                         'volumes (at least 3) or the loop holds a diluted sample; leave the syringe there until the run is '
                                         'started.  The column set is anion exchange (IonPac AS18 4 x 250 mm with AG18 guard, KOH eluent from '
                                         'the EGC): anions are separated, cations pass unretained and are not seen'}}

    def __init__(self, world, iid):
        super().__init__(world, iid)
        from .bridges_liquid import stock_drawer
        stock_drawer(world, 'syringe')              # the analytical room's 2 mL Luer syringes (analysis_drawer D1-D6)
        self.loop = None            # what the sample loop holds now: {'container', 'anions' mol/m3, 'fraction', 'pushed_m3', 't', ...}
        self.loaded = None          # (sample id, eluent mol/m3) of the bridge's current runtime sample
        self._n = 0
        self._phantom_done = False
        self._retire_phantom()      # envfix 12-03d: when the world is built

    def _rt(self):
        return self.inst.host.host

    def _door_open(self):
        return (_num(self.ev('door.angle_rad').get('door.angle_rad')) or 0.0) >= IC_DOOR_OPEN_RAD

    def _door_refusal(self, what):
        return WorldError('DOOR_CLOSED', 'the column compartment door of %s is closed: the manual injection port is inside it (manual '
                          'p.55, Figure 27) - %s.' % (self.iid, what),
                          'open it: `chemlab call %s door.set --angle_rad 1.5` (close it again before switching the pump on).' % self.iid)

    def check_place(self, c, slot):
        super().check_place(c, slot)
        if not self._door_open():
            raise self._door_refusal('the syringe cannot be set on the port')
        if self.ev('acquisition.phase').get('acquisition.phase') == 'running':
            raise WorldError('RUN_ACTIVE', '%s is acquiring: the injection valve is in Inject; loading the loop now would not reach this '
                             'run.' % self.iid, 'wait for the run to end (`chemlab run %s wait`).' % self.iid)
        if c.liquid_volume_phase_m3() <= 0:
            raise WorldError('EMPTY', '%s holds no liquid to push through the loop.' % c.id, 'fill the syringe with the sample first.')

    def check_remove(self, c, slot):
        if not self._door_open():
            raise self._door_refusal('the syringe cannot be taken off the port')

    def check_reach(self, c, slot, verb):
        if not self._door_open():
            raise self._door_refusal('the syringe is behind it')

    def check_fill(self, c, slot):
        raise WorldError('NOT_HERE', 'fill the syringe before setting it on the injection port.', 'take it off, fill it, set it on again.')

    def _method(self):
        ev = self.ev('method.configured', 'eluent.target_mol_m3', 'pump.target_m3_s', 'acquisition.phase', 'sample.loaded')
        rt = self._rt()
        m = getattr(rt, 'method', None) or {}
        return ev, m

    def _unload_runtime(self):
        if self.ev('sample.loaded').get('sample.loaded'):
            r = self.ev_invoke('sample.unload', {})
            self.note(unloaded=r.get('status'), error=(r.get('error') or {}).get('code'))
        self.loaded = None

    def _load_runtime(self, why):
        """Give the runtime what the loop holds (evaluator sample.load) at the current eluent; None when it cannot take it now."""
        if self.loop is None:
            return None
        ev, m = self._method()
        if not ev.get('method.configured') or ev.get('acquisition.phase') == 'running':
            return None
        eluent = _num(ev.get('eluent.target_mol_m3')) or _num(m.get('eluent_mol_m3')) or IC_REF_ELUENT_MOL_M3
        mode = m.get('mode') or 'anion'
        solutes, left = [], []
        if mode == 'anion':
            for ion, x in sorted(self.loop['anions'].items()):
                rv = ic_retention(ion, eluent)
                if rv is None or x <= 0:
                    left.append(ion)
                    continue
                solutes.append({'substance_id': ion, 'concentration_mol_m3': min(1000.0, x * self.loop['fraction']),
                                'retention_volume_m3': rv[0], 'width_fraction': rv[1]})
        if not solutes:                  # water / no anion (or a cation-mode method on the anion column): a blank injection
            solutes = [{'substance_id': 'h2o_neutral', 'concentration_mol_m3': 0.0, 'retention_volume_m3': IC_T0_MIN * 1e-6,
                        'width_fraction': 0.05}]
        self._unload_runtime()
        self._n += 1
        sid = '%s-%d' % (self.loop['container'], self._n)
        v_loop = _num(m.get('injection_m3')) or 1e-8
        r = self.ev_invoke('sample.load', {'sample_id': sid, 'volume_m3': v_loop, 'solutes': solutes, 'accept_unresolved_speciation': True})
        ok = r.get('status') == 'succeeded'
        self.loaded = (sid, eluent) if ok else None
        self.note(container=self.loop['container'], loop_loaded=sid if ok else None, why=why, solutes=solutes, eluent_mol_m3=eluent,
                  mode=mode, left_out=left, fraction=self.loop['fraction'], error=(r.get('error') or {}).get('code'))
        return ok

    def _fixture(self):
        """True when the runtime holds a sample the bridge did not load from a syringe: the default lab's set-up sample
        (default_world 'standard': sample.load with the contract example, 'aqueous_01')."""
        return self.loaded is None and bool(self.ev('sample.loaded').get('sample.loaded'))

    def _retire_phantom(self):
        """envfix 12-03d: with a material world the sample loop starts as the world shows it - nothing pushed
        through the manual injection port, no sample in it.  The default lab's previous-user sample in the loop ('aqueous_01')
        had no syringe in the world: `chemlab robot look` showed the port free while `status` said 'sample loaded', and `run`
        injected it and returned its peaks with nothing ever pushed in.  The runtime's own step is used (sample.unload), when the
        world is built; asked again at the first syringe (a state saved before that)."""
        self._phantom_done = True
        if not self._fixture() or self.ev('acquisition.phase').get('acquisition.phase') == 'running':
            return
        r = self.ev_invoke('sample.unload', {})
        # (no journal mark: nothing a checker reads a vessel at)
        self.notes.append({'fixture_removed': r.get('status') == 'succeeded', 'error': (r.get('error') or {}).get('code'),
                           't': self.world.backend.now()})

    def _no_sample(self):
        """(message, fix) while nothing has been pushed through the injection port and the runtime has no sample of the bridge's;
        None: the loop holds (or held) a sample of the world."""
        if self.loop is not None:
            return None
        said = '' if self.ev('sample.loaded').get('sample.loaded') else ' (sample.loaded is false)'
        return ('the sample loop of %s holds no sample%s: nothing has been pushed through its manual injection port.' % (self.iid, said),
                'see `chemlab robot look %s`.' % self.iid)

    def on_place(self, c, slot):
        self._retire_phantom()
        anions, left = ic_anions(c)
        pushed = _empty_liquid(c)
        v = _volume_m3(pushed)
        ev, m = self._method()
        v_loop = _num(m.get('injection_m3'))
        frac = 1.0 - math.exp(-v / v_loop) if v_loop else 1.0
        self.loop = {'container': c.id, 'anions': anions, 'fraction': frac, 'pushed_m3': v, 'pushed_kg': pushed, 't': self.world.backend.now(),
                     'loop_m3': v_loop, 'left_out': left}
        self.note(container=c.id, pushed_kg=pushed, pushed_m3=v, loop_m3=v_loop, fill_fraction=frac, anions_mol_m3=anions, left_out=left)
        self._unload_runtime()                      # whatever the loop held before is pushed out to the valve waste
        msg = 'pushed %.2f mL from %s through the sample loop to the valve waste' % (v * 1e6, c.id)
        if v_loop and v < IC_MIN_FLUSH_VOLUMES * v_loop:
            msg += ' (only %.1f loop volumes: the loop is not fully flushed)' % (v / v_loop)
        if self._load_runtime('syringe pushed'):
            return msg + '; the loop holds the sample (start the run to inject it)'
        return msg + '; the loop holds the sample - set the method (`chemlab run %s method ...`) before starting' % self.iid

    def on_remove(self, c, slot):
        self.note(container=c.id, syringe_removed=True, loop_still_loaded=self.loaded is not None)

    # ---------------------------------------------------------------- the real cause of a refusal, in plain words
    # The runtime answers these cases with a bare code (pump.set NOT_READY, acquisition.start SAMPLE_OR_CARRYOVER, method.configure
    # BUSY).  The bridge reads the same state the runtime tests (its doors, pump, electrolytic devices and its own ledger) and refuses
    # the call before it is sent, naming the condition that is not met.  Nothing is reset or cleared here: ions left on the column
    # leave it only the way the runtime models it - eluent flowing through the column (pump on; RFIC method: the EGC on).
    def _ledger(self):
        if getattr(self, '_dry', False):            # envfix 12-03b: a dry run reads the runtime's ledger without an evaluator call
            return dict(self._rt()._ledger())
        return (self.ev_invoke('ledger.read', {}) or {}).get('result') or {}

    def _column_not_clear(self, consequence):
        """A WorldError when ions of an earlier injection are still on the column (the runtime's own test: ledger column_mol), else None."""
        if (_num(self._ledger().get('column_mol')) or 0.0) <= IC_COLUMN_CLEAR_MOL:
            return None
        ev = self.ev('pump.enabled', 'electrolytics.egc_on')
        pump = 'on' if ev.get('pump.enabled') else 'off'
        if (getattr(self._rt(), 'method', None) or {}).get('rfic'):
            flow = ('with this RFIC method the pump delivers deionized water and the eluent generator (EGC) makes the KOH eluent from it; '
                    'now the pump is %s and the EGC is %s (the EGC switches off whenever the pump stops)' % (
                        pump, 'on' if ev.get('electrolytics.egc_on') else 'off'))
        else:
            flow = 'now the pump is %s' % pump
        return WorldError('COLUMN_NOT_CLEAR', 'ions of an earlier injection are still on the column of %s (they had not eluted when its run '
                          'ended); %s. They leave the column only while eluent flows through it: %s.' % (self.iid, consequence, flow))

    def _refusal_cause(self, cap, args):
        phase = self.ev('acquisition.phase').get('acquisition.phase')
        if cap == 'pump.set' and args.get('enabled'):
            ev = self.ev('door.angle_rad', 'display_door.angle_rad')
            for slot, name in (('door.angle_rad', 'column compartment door'), ('display_door.angle_rad', 'display door')):
                a = _num(ev.get(slot)) or 0.0
                if a > 1e-6:
                    return WorldError('DOOR_OPEN', 'the %s of %s is open (%s = %.2f rad); the pump starts only with both doors closed.' % (
                        name, self.iid, slot, a))
        elif cap == 'method.configure' and phase != 'running':
            err = self._column_not_clear('%s takes a new method (column temperature, injection volume, run time, mode) only when they '
                                         'have left it, and then with the pump off' % self.iid)
            if err:
                return err
            if self.ev('pump.enabled').get('pump.enabled'):
                return WorldError('PUMP_ON', 'the pump of %s is running; it takes a new method (column temperature, injection volume, run '
                                  'time, mode) only with the pump off. Flow, eluent concentration and suppressor current can be changed '
                                  'while it runs.' % self.iid)
        elif cap == 'acquisition.start' and phase != 'running':
            err = self._column_not_clear('the next injection starts only when they have left it')
            if err:
                return err
            vol = _num((getattr(self._rt(), 'method', None) or {}).get('injection_m3'))
            if vol and self.ev('sample.loaded').get('sample.loaded') and (_num(self._ledger().get('sample_remaining_m3')) or 0.0) < vol:
                return WorldError('LOOP_EMPTY', 'the sample loop of %s holds no sample any more: what was pushed into it has been injected '
                                  '(the loop is swept by the eluent).' % self.iid)
            # envfix 12-03d: a run injects what was pushed into the loop.  With nothing pushed in nothing is injected: not a set-up
            # sample still in the runtime (the removal at the start refused, or a state saved before it), and the instrument's own
            # call says what is missing (the runtime answers an empty loop with a bare NOT_READY)
            said = self._no_sample()
            if said:
                return WorldError('NO_SAMPLE', said[0], said[1])
        return None

    def requirement_detail(self, slot):
        """`run` with sample.loaded false - what the world lacks ((message, fix); None: the mapping's own text)."""
        return self._no_sample() if slot == 'sample.loaded' else None

    def run_detail(self, args):
        """envfix 12-03d: `run` on a set-up sample still in the runtime (sample.loaded true with nothing pushed in: a state saved
        before the removal) - (message, fix) as above, for the real run and the dry run (compile/classes/chromatography)."""
        return self._no_sample() if self._fixture() else None

    def _prepares(self, cap):
        """True when before_invoke changes the runtime's sample for this call before it is sent: a new method with a sample in the
        loop (unloaded for the call, given back after it), a run start whose loop sample the runtime does not hold yet or holds
        for another eluent (loaded for the call)."""
        if cap == 'method.configure':
            return bool(self.ev('sample.loaded').get('sample.loaded')) and \
                self.ev('acquisition.phase').get('acquisition.phase') != 'running'
        if cap == 'acquisition.start' and self.loop is not None and not self.loop.get('injected'):
            ev, m = self._method()
            eluent = _num(ev.get('eluent.target_mol_m3')) or _num(m.get('eluent_mol_m3'))
            return self.loaded is None or (eluent is not None and abs(eluent - self.loaded[1]) > 1e-9)
        return False

    def dry_invoke(self, cap, args):
        """envfix 12-03b: what before_invoke would refuse, for a dry run of the class verbs (compile/base.dry_refusal): the same
        causes, read without changing anything.  False: the bridge would first change the runtime's sample for this call
        (_prepares), so the runtime as it stands cannot be asked; None: it can."""
        if cap in ('pump.set', 'method.configure', 'acquisition.start'):
            self._dry = True
            try:
                err = self._refusal_cause(cap, args)
            finally:
                self._dry = False
            if err:
                raise err
        return False if self._prepares(cap) else None

    def before_invoke(self, cap, args):
        if cap in ('pump.set', 'method.configure'):
            err = self._refusal_cause(cap, args)
            if err:
                raise err
        if cap == 'method.configure' and self._prepares(cap):
            # the runtime takes a new method only with no sample fluid connected; the loop keeps its sample physically - the bridge
            # gives it back to the runtime after the method (after_invoke), with the new method's loop volume and eluent
            self._unload_runtime()
        if cap == 'acquisition.start' and self._prepares(cap):
            self._load_runtime('eluent at the start of the run')
        if cap == 'acquisition.start':
            err = self._refusal_cause(cap, args)
            if err:
                raise err

    def after_invoke(self, cap, args, response):
        ok = response.get('status') in ('succeeded', 'accepted')
        if cap == 'method.configure' and self.loop is not None and not self.loop.get('injected') and self.loaded is None:
            self._load_runtime('method set' if ok else 'method refused: the loop keeps its sample')
        if cap == 'acquisition.start' and ok:
            m = getattr(self._rt(), 'method', None) or {}
            self.note(run_started=self.loaded[0] if self.loaded else None, operation_id=(response.get('result') or {}).get('operation_id'),
                      container=(self.loop or {}).get('container'), method=dict(m))
            if self.loop is not None:
                self.loop['injected'] = True

    def runs(self):
        """Evaluator: the runs the agent started, oldest first, with the runtime's saved record (points) of each."""
        recs = getattr(self._rt(), 'records', {}) or {}
        out = []
        for n in self.notes:
            if 'run_started' in n:
                rec = recs.get(n.get('operation_id')) or {}
                load = next((m for m in reversed(self.notes) if m.get('loop_loaded') == n['run_started'] and m['t'] <= n['t']), None)
                out.append(dict(n, phase=rec.get('phase'), points=rec.get('points'), elapsed_s=rec.get('elapsed_s'), load=load))
        return out


# ======================================================================== Agilent 8697 headspace sampler (48-vial tray) -> GC 8890B
HS = 'agilent_hs8697'
# L6 gas lines: the He line regulator of the GC row (shared with the GC 8890B carrier) at 80 psi g (assumption: within the 8890 manual's
# "maximum source pressure must not exceed 100 psi"; no supply pressure is given in the 8697 manual we hold)
HS_GAS_INLET_PA = 80 * 6894.757
GC = 'agilent_gc8890b'
HS_LID_LOAD_RAD = math.pi / 3      # the runtime's loading clearance (sample.load / unload need the lid at least pi/3 open)
HS_VIAL_M3 = {'labware.agilent_hs_vial_20ml': 2e-5}   # 8697 operation manual G4511-90004 p.26: 10, 20 or 22 mL vials, crimp or screw cap
HS_LOOP_M3 = 1e-6                  # installed sample loop for the template transfer: 1 mL (manual p.41 Figure 14; the runtime's settings default)
HS_SLOTS = 12                      # tray positions offered to the robot (of 48; the rest are not used in this lab)
HS_DEFAULT_GC = dict(gc_column='nonpolar', gc_oven_temperature_K=353.15, gc_inlet_temperature_K=523.15, gc_fid_temperature_K=573.15,
                     split_ratio=20.0)   # the transfer method without a GC 8890B in the lab (the runtime's own defaults, an assumption)


def _aqueous(liquid):
    tot = sum(liquid.values())
    return tot > 0 and liquid.get('water', 0.0) > 0.5 * tot


class HS8697Bridge(Bridge):
    """Agilent 8697: sealed 20 mL headspace vials in the tray; the vial's aqueous solution becomes a template sample (Henry-law
    partition, Sander 2023) and the robot's placement is the tray load.  The headspace goes through the transfer line into the
    GC 8890B of the lab: its oven, inlet and FID set points and its inlet split ratio are the transfer method of the template
    chromatogram (runtime ``configure_template_transfer``; an isothermal run at the GC oven set point).  The extraction depletion
    the runtime computes (headspace taken through the loop and vented) leaves the vial's ledger."""
    slots = {'tray_%02d' % i: {'fits': ('headspace_vial_20ml',),
                               'about': 'tray position %d: a sealed 20 mL headspace vial (crimp or screw cap with septum; manual p.26, p.31) '
                                        'holding an aqueous sample; lid open to put it in or take it out (placing it is the tray load); '
                                        'the HS view keeps the last injection\'s chromatogram - read the result after each run' % i}
             for i in range(1, HS_SLOTS + 1)}
    PASSIVE_SLOTS = tuple(slots)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.booked = {}            # sample id -> {Henry id: fraction left as booked into the ledger}
        self.initial = {}           # sample id -> {'container', 'mol': {Henry id: mol}, 'sid_of': {Henry id: world sid}}
        self._count = None
        self._sync_t = None
        self._phantoms = False
        self.sync_transfer('set-up')
        if GC in getattr(world.backend, 'instruments', {}):
            try:
                self.host_call('register_gc', gc_instance_id=GC)
            except Exception as exc:                                            # noqa: BLE001
                self.note(register_gc_error=str(exc))
        self.feeds = []
        from . import gas as G
        if getattr(G.network(world), 'live', None):
            # L6 (live lab inventory): the vial pressurization gas comes from the lab's helium line (back-panel inlet, manual p.15).
            # Gas used, from the runtime's own method and settings (NTP volumes, as its EPC): the standby vial flow while it flows
            # (default 20 mL/min, manual p.60), each extraction's vial fill (fill time x fill flow, default 50 mL/min, p.43, p.83; Constant
            # Volume: the fill volume) and each vial's purge after the injection (Default 100 mL/min for 1 min, Custom flow x time, p.86).
            self._hs_gas_mol = 0.0
            self._hs_seen_transfer = (getattr(self._rt(), '_state', None) or {}).get('measurement.count') or 0
            self._hs_seen_jobs = set()
            f = G.InletFeed(self, 'he', 'carrier_gas_in', HS_GAS_INLET_PA, counter=lambda: self._hs_gas_mol,
                            on_dry=lambda: self._hs_supply(False), on_back=lambda: self._hs_supply(True))
            if f.line is not None:
                f.open_for_setup()
                f.step(0.0)
                self.feeds = [f]

    def _hs_supply(self, on):
        try:
            self.host_call('set_vial_gas_supply', available=bool(on))
        except Exception as exc:                                                # noqa: BLE001
            self.note(vial_gas_supply_error=str(exc))

    def _hs_gas_step(self, dt):
        """Book the vial gas the runtime used over dt (see __init__), NTP m3 -> mol."""
        from . import gas as G
        rt = self._rt()
        dev = getattr(rt, '_device', None) or {}
        st = getattr(rt, '_state', None) or {}
        s, m = dev.get('settings') or {}, dev.get('method') or {}
        v = 0.0
        if s.get('standby_flow_on') and st.get('power.enabled') and dev.get('gas_supply'):
            v += float(s.get('standby_flow_m3_s') or 0.0) * float(dt or 0.0)
        tr = dev.get('transfer')
        count = st.get('measurement.count') or 0          # one vial fill per injection (the runtime copies its device state every
        if tr is not None and count != self._hs_seen_transfer:   # step, so the count, not the dict, marks a new extraction;
            self._hs_seen_transfer = count                       # Concentrated mode's extra fills per injection are not counted)
            if m.get('fill_mode') == 'Constant Volume':
                v += float(m.get('fill_volume_m3') or 0.0)
            else:
                v += float(tr.get('fill_s') or 0.0) * float(m.get('fill_flow_m3_s') or 0.0)
        seq = dev.get('sequence') or {}
        for job in (seq.get('jobs') or []):
            key = (seq.get('id'), job.get('tray_slot'), job.get('sample_id'))
            if job.get('state') == 'returning' and key not in self._hs_seen_jobs:
                self._hs_seen_jobs.add(key)
                mode = m.get('purge_mode')
                v += 0.0 if mode == 'Off' else (100e-6 / 60.0 * 60.0 if mode == 'Default' else
                                                float(m.get('purge_flow_m3_s') or 0.0) * float(m.get('purge_time_s') or 0.0))
        self._hs_gas_mol += v * G.NTP_MOL_M3

    def _rt(self):
        return self.inst.host.host

    def _templates(self):
        from ..hosts import import_runtime
        return import_runtime('scripts.basic40_templates.agilent_hs8697')

    # ---------------------------------------------------------------- the transfer method follows the GC 8890B
    def gc_method(self):
        if GC not in getattr(self.world.backend, 'instruments', {}):
            return dict(HS_DEFAULT_GC), 'no GC 8890B in this lab: the runtime default transfer method (assumption)'
        ev = {k: (o.get('value') if isinstance(o, dict) else o) for k, o in
              (self.world.backend.evaluator_read(GC, ['thermal.oven.setpoint_k', 'thermal.inlet.setpoint_k', 'thermal.fid.setpoint_k'])
               .get('observations') or {}).items()}
        out = dict(HS_DEFAULT_GC)
        for key, slot in (('gc_oven_temperature_K', 'thermal.oven.setpoint_k'), ('gc_inlet_temperature_K', 'thermal.inlet.setpoint_k'),
                          ('gc_fid_temperature_K', 'thermal.fid.setpoint_k')):
            if _num(ev.get(slot)) is not None:
                out[key] = _num(ev.get(slot))
        try:
            inlet = self.world.backend.instruments[GC].host.host._template_inlet() or {}
        except Exception:                                                       # noqa: BLE001
            inlet = {}
        if inlet.get('mode') == 'splitless':
            out['split_ratio'] = 1.0
        elif _num(inlet.get('split_ratio')):
            out['split_ratio'] = max(1.0, min(1000.0, _num(inlet['split_ratio'])))
        return out, 'GC 8890B set points (oven %.1f C isothermal, inlet %.1f C, FID %.1f C, split %g)' % (
            out['gc_oven_temperature_K'] - 273.15, out['gc_inlet_temperature_K'] - 273.15, out['gc_fid_temperature_K'] - 273.15, out['split_ratio'])

    def sync_transfer(self, why):
        m, text = self.gc_method()
        key = tuple(sorted(m.items()))
        if key == getattr(self, '_transfer_key', None):
            return
        try:
            self.host_call('configure_template_transfer', loop_volume_m3=HS_LOOP_M3, evidence='assumption', **m)
            self._transfer_key = key
            self.note(transfer=m, why=why, text=text)
        except Exception as exc:                                                # noqa: BLE001 - e.g. FID below its ignition minimum
            self.note(transfer_refused=str(exc), wanted=m, why=why)

    # ---------------------------------------------------------------- the tray
    def _lid_open(self):
        return (_num(self.ev('lid.angle_rad').get('lid.angle_rad')) or 0.0) >= HS_LID_LOAD_RAD - 1e-9

    def _lid_refusal(self, what):
        return WorldError('LID_CLOSED', 'the tray lid of %s is closed: %s.' % (self.iid, what),
                          'open it first: `chemlab run %s open lid`.' % self.iid)

    def _in_oven(self, c):
        sid = self.current.get(c.id)
        return bool(sid) and sid in (self.ev('oven.occupancy').get('oven.occupancy') or [])

    def check_place(self, c, slot):
        if c.type_id not in HS_VIAL_M3:
            raise WorldError('DOES_NOT_FIT', '%s:%s takes a 20 mL headspace vial (manual p.26: 10, 20 or 22 mL headspace vials), not %s.' % (
                self.iid, slot, c.info.get('name')), 'use a clean hs_vial_20ml_* from the glassware cabinet.')
        if not self._lid_open():
            raise self._lid_refusal('a vial cannot go in')
        if not (c.closure and c.cap == 'on'):
            raise WorldError('NOT_SEALED', '%s is open: a headspace vial must be sealed before it goes on the tray (manual p.31: the vial '
                             'must be sealed properly so that the headspace gases do not escape).' % c.id, '`chemlab robot recap %s` first.' % c.id)
        liquid = _liquid(c)
        if liquid and not _aqueous(liquid):
            raise WorldError('NOT_MODELLED', 'the sample in %s is not an aqueous solution: the headspace model of this lab covers aqueous '
                             'samples only (Henry\'s-law constants in water, Sander 2023).' % c.id,
                             'dissolve or dilute the sample in water.')

    def check_remove(self, c, slot):
        if not self._lid_open():
            raise self._lid_refusal('the vial cannot be taken out')
        if self._in_oven(c):
            raise WorldError('IN_OVEN', '%s is in the headspace oven (a sequence is processing it).' % c.id,
                             'wait until the sequence returns it to the tray (`chemlab run %s wait`).' % self.iid)

    def check_reach(self, c, slot, verb):
        if not self._lid_open():
            raise self._lid_refusal('the vial is under it')
        if verb in ('uncap',):
            raise WorldError('ON_TRAY', 'a vial on the headspace tray stays sealed.', 'take it off the tray first.')

    def check_uncap(self, c, slot):
        raise WorldError('ON_TRAY', 'a vial on the headspace tray stays sealed.', 'take it off the tray first.')

    def check_fill(self, c, slot):
        raise WorldError('SEALED', 'the vial on the tray is sealed.', 'fill the vial before sealing it and putting it on the tray.')

    def _retire_phantoms(self):
        """The default lab's fixture vials (v1-v4, registered without contents, not loaded) leave the sample table at the first world vial."""
        if self._phantoms:
            return
        self._phantoms = True
        rt = self._rt()
        loaded = set(x for x in (self.ev('tray.occupancy').get('tray.occupancy') or []) + (self.ev('oven.occupancy').get('oven.occupancy') or []) if x)
        gone = []
        with rt._lock:
            for sid in list(rt._samples):
                if 'template' not in rt._samples[sid] and sid not in loaded:
                    self.retired[sid] = rt._samples.pop(sid)
                    gone.append(sid)
        if gone:
            self.note(retired_fixtures=gone)

    def register(self, c, slot):
        T = self._templates()
        conc, vol = liquid_mol_m3(c)
        comp, sid_of, left, high = {}, {}, [], []
        for s, x in sorted(conc.items(), key=lambda kv: -kv[1]):
            if s == 'water':
                continue
            hid = T._resolve(s)
            if hid is None:
                left.append(s)
            elif x > T.MAX_INITIAL_CONCENTRATION_MOL_M3:
                high.append(s)
            elif len(comp) < T.MAX_SPECIES:
                comp[hid] = x
                sid_of[hid] = s
            else:
                left.append(s)
        v_vial = HS_VIAL_M3[c.type_id]
        if not comp or vol <= 0 or vol >= v_vial:
            self.note(container=c.id, registered=None, slot=slot, left_out=left, too_concentrated=high, liquid_m3=vol)
            self.registered(c, None)
            why = 'it holds no liquid' if vol <= 0 else 'it is full: no headspace' if vol >= v_vial else \
                'nothing in it is a volatile the headspace model knows within its range (at most 0.1 mol/L)'
            return '%s is on the tray but the sampler cannot analyse it: %s' % (c.id, why)
        sid = self.sample_id(c)
        self.host_call('register_template_sample', sample_id=sid, volume_m3=v_vial, composition_mol_m3=comp, liquid_volume_m3=vol,
                       sealed=True, truth={'container': c.id})
        from ..labbackend import OPERATOR
        r = self.world.backend._invoke_raw(self.inst, OPERATOR, 'sample.load', {'sample_id': sid, 'slot_id': slot}, self.request_id('load'))
        ok = r.get('status') == 'succeeded'
        self.initial[sid] = {'container': c.id, 'mol': {h: x * vol for h, x in comp.items()}, 'sid_of': sid_of}
        self.booked[sid] = {h: 1.0 for h in comp}
        self.note(container=c.id, registered=sid, slot=slot, composition_mol_m3=comp, liquid_m3=vol, left_out=left, too_concentrated=high,
                  loaded=ok, error=(r.get('error') or {}).get('code'))
        self.registered(c, sid)
        msg = 'the sampler knows this vial as sample %s in tray position %d' % (sid, int(slot.split('_')[1]))
        if high:
            msg += ' (a volatile component is above the model\'s infinite-dilution range of 0.1 mol/L and is left out: dilute the sample)'
        return msg if ok else msg + ' - but the tray load was refused (%s)' % ((r.get('error') or {}).get('code'))

    def _registry(self):
        loaded = set(x for x in (self.ev('tray.occupancy').get('tray.occupancy') or []) + (self.ev('oven.occupancy').get('oven.occupancy') or []) if x)
        return [self._rt()._samples], (next(iter(loaded)) if len(loaded) == 1 else None)

    def retire_stale(self):
        return []                    # tray vials are loaded by placement; a vial taken off is unloaded (on_remove)

    def on_place(self, c, slot):
        self._retire_phantoms()
        return self.register(c, slot)

    def on_remove(self, c, slot):
        sid = self.current.get(c.id)
        tray = self.ev('tray.occupancy').get('tray.occupancy') or []
        if sid and sid in tray:
            from ..labbackend import OPERATOR
            r = self.world.backend._invoke_raw(self.inst, OPERATOR, 'sample.unload', {'slot_id': slot}, self.request_id('unload'))
            self.note(container=c.id, unloaded=sid, status=r.get('status'), error=(r.get('error') or {}).get('code'))

    # ---------------------------------------------------------------- runs: transfer method, injections, depletion
    def before_invoke(self, cap, args):
        if cap in ('sequence.start', 'measure', 'gc.run_control'):
            self.sync_transfer('before %s' % cap)

    def pre_step(self, dt):
        if self.feeds:
            self._hs_gas_step(dt)
            for f in self.feeds:
                f.step(dt)
        dev = getattr(self._rt(), '_device', None) or {}
        if dev.get('sequence') is None:
            return
        now = self.world.backend.now()
        if self._sync_t is None or now - self._sync_t >= 30.0:
            self._sync_t = now
            self.sync_transfer('sequence running')

    def post_step(self, dt):
        rt = self._rt()
        count = rt._state.get('measurement.count')
        if count != self._count:
            if self._count is not None and count:
                log = (rt._state.get('injection.log') or [])[-1:] or [{}]
                ch = rt._state.get('measurement.chromatogram')
                self.note(injection=count, sample_id=log[0].get('sample_id'), oven_slot=log[0].get('oven_slot'), chromatogram=ch,
                          transfer=(rt._device.get('transfer') if hasattr(rt, '_device') else None),
                          gc_method=dict(getattr(rt, '_template_transfer', None) or {}))
            self._count = count
        vials = (getattr(rt, '_device', None) or {}).get('vials') or {}
        for sid, v in vials.items():
            init = self.initial.get(sid)
            if init is None:
                continue
            c = self.world.containers.get(init['container'])
            for h, frac in (v.get('remaining') or {}).items():
                prev = self.booked[sid].get(h, 1.0)
                if c is None or frac >= prev - 1e-15:
                    continue
                kg = (prev - frac) * init['mol'].get(h, 0.0) * S.molar_mass(init['sid_of'][h])
                taken = c.take_mass(init['sid_of'][h], kg)
                for s, m in taken.items():
                    c.vented_kg[s] = c.vented_kg.get(s, 0.0) + m
                self.booked[sid][h] = frac

    def injections(self):
        """Evaluator: every injection the sampler made (sample id, the chromatogram it produced, the transfer method)."""
        return [n for n in self.notes if 'injection' in n]


# ======================================================================== SCIEX PA 800 Plus capillary electrophoresis
CE = 'sciex_pa800'
CE_VIAL_TYPES = ('labware.sciex_universal_vial_2ml',)    # SCIEX universal vial A62251 with cap A62250 (catalog)
CE_VIAL_MAX_M3 = 1.5e-6           # PA 800 Plus maintenance guide RUO-IDV-05-5519-D: never more than 1.5 mL in a universal vial (runtime limit)
CE_COVER_OPEN_RAD = math.pi / 2 * 0.9     # the runtime: vials go in and out with the sample cover (outer door) open
CE_ROWS, CE_COLS = 'ABCDEF', range(1, 9)  # sample inlet tray SI: 6 x 8 universal vials (brochure p.11, runtime TRAYS)
# CHEMLAB_PA800_TRAY=1, default on; 0 = before: the inlet sample tray is the removable part it is
# (SCIEX A94461, 'Sample tray, 6 x 8', maintenance guide spare parts; overview guide RUO-IDV-05-5521-E PDF p.21: columns A-F from left to
# right, rows 1-8 from the front; p.41 step 7 'install the vials in the trays, and then put the trays in the system'; p.42 step 8
# 'Install the cartridge and the trays, and then close the sample cover.  The instrument automatically detects the trays and moves to
# the home position'; p.25: with the sample cover open no tray moves).  The tray is an item (catalog
# labware.sciex_pa800_sample_tray_a94461) at slot sample_tray (in the instrument) or tray_bench (the bench beside the instrument).  Six
# vials abreast are wider than the robot's hand opens and the tray has no handle: a person takes it out and puts it in
# (world/bridges_pa800_tray.py); the robot sets the vials into the tray's positions from above while it stands on the bench.
CE_TRAY_ON = os.environ.get('CHEMLAB_PA800_TRAY', '1') == '1'
CE_TRAY, CE_TRAY_TYPE, CE_TRAY_FAMILY = 'pa800_sample_tray', 'labware.sciex_pa800_sample_tray_a94461', 'ce_sample_tray'
CE_TRAY_SLOTS = ('sample_tray', 'tray_bench')
CE_TRAY_POSITIONS = tuple('%s%d' % (r, k) for r in 'AB' for k in CE_COLS)      # the positions the world offers (columns A and B, rows 1-8)
CE_TRAY_ABOUT = {
    'sample_tray': 'seat of the inlet sample tray %s (SCIEX A94461, 6 x 8) in the sample compartment; the tray goes in and comes out '
                   'as a whole with the sample cover open and no run going, and the vials standing in it go with it; with the sample '
                   'cover closed again the instrument detects the tray (overview guide p.42)' % CE_TRAY,
    'tray_bench': 'the bench beside the instrument, where the sample tray %s stands while it is out of the instrument; its positions '
                  'are %s:A1 ... (column letter from the left, row number from the front)' % (CE_TRAY, CE_TRAY)}
# world substance -> CE constituents {mobility-library id: per formula unit}: a salt goes in as its cation and the acid / base
# constituent of its anion (the runtime solves the charge balance itself, like its borate buffer = boric acid + sodium ion);
# substances the library holds under the same id go in as themselves (formulas checked in tests_world/test_bridge_chrom.py)
CE_SALTS = {
    'sodium_chloride': {'sodium_ion': 1, 'chloride': 1}, 'potassium_chloride': {'potassium_ion': 1, 'chloride': 1},
    'lithium_chloride': {'lithium_ion': 1, 'chloride': 1}, 'hydrochloric_acid': {'chloride': 1}, 'hydrogen_chloride': {'chloride': 1},
    'sodium_nitrate': {'sodium_ion': 1, 'nitrate': 1}, 'potassium_nitrate': {'potassium_ion': 1, 'nitrate': 1}, 'nitric_acid': {'nitrate': 1},
    'calcium_nitrate': {'calcium_ion': 1, 'nitrate': 2}, 'magnesium_nitrate': {'magnesium_ion': 1, 'nitrate': 2},
    'sodium_nitrite': {'sodium_ion': 1, 'nitrite': 1}, 'potassium_bromide': {'potassium_ion': 1, 'bromide': 1},
    'sodium_sulfate': {'sodium_ion': 2, 'sulfate': 1},
    'sodium_hydroxide': {'sodium_ion': 1}, 'potassium_hydroxide': {'potassium_ion': 1},
    'sodium_acetate': {'sodium_ion': 1, 'acetic_acid': 1}, 'sodium_benzoate': {'sodium_ion': 1, 'benzoic_acid': 1},
    'potassium_dihydrogen_phosphate': {'potassium_ion': 1, 'phosphoric_acid': 1},
    'sodium_dihydrogen_phosphate': {'sodium_ion': 1, 'phosphoric_acid': 1},
    'disodium_hydrogen_phosphate': {'sodium_ion': 2, 'phosphoric_acid': 1},
    'sodium_carbonate': {'sodium_ion': 2, 'carbonic_acid': 1}, 'sodium_bicarbonate': {'sodium_ion': 1, 'carbonic_acid': 1},
    'potassium_carbonate': {'potassium_ion': 2, 'carbonic_acid': 1}, 'potassium_bicarbonate': {'potassium_ion': 1, 'carbonic_acid': 1},
    'potassium_hydrogen_phthalate': {'potassium_ion': 1, 'phthalic_acid': 1},
    'sodium_tetraborate_decahydrate': {'sodium_ion': 2, 'boric_acid': 4},
    'ammonium_chloride': {'chloride': 1},          # ammonium: the library keeps NH4+ as reference only (no ammonia constituent): left out
}
CE_MAX_SPECIES = 40


def ce_constituents(c, known):
    """({CE library id: mol/m3}, left out) of container c's liquid; ``known`` = the runtime's known_species()."""
    conc, vol = liquid_mol_m3(c)
    out, left = {}, []
    for sid, x in conc.items():
        if sid == 'water':
            continue
        if sid in CE_SALTS:
            parts = CE_SALTS[sid]
        elif known(sid):
            parts = {sid: 1}
        else:
            left.append(sid)
            continue
        for k, n in parts.items():
            out[k] = out.get(k, 0.0) + n * x
    return out, left


class PA800Bridge(Bridge):
    """SCIEX PA 800 Plus: SCIEX universal vials in the sample inlet tray (SI); each becomes a trusted-host vial (evaluator
    ``vial.place``) with its liquid's constituents; the buffer trays hold the lab's borate run buffer vials (default set-up)."""
    slots = {'SI:%s%d' % (r, k): {'fits': ('ce_universal_vial',),
                                  'about': 'sample inlet tray position %s%d: a SCIEX universal vial (A62251 with cap; at most 1.5 mL, '
                                           'maintenance guide); open the sample cover to set it in or take it out; the method\'s inject step '
                                           'names it (e.g. SI:%s%d); the buffer trays hold the lab\'s borate run buffer (BI:A1 rinse, BI:B1 / '
                                           'BO:B1 run buffer, BO:A1 waste)' % (r, k, r, k)}
             for r in 'AB' for k in CE_COLS}
    if CE_TRAY_ON:
        slots.update({s: {'fits': (CE_TRAY_FAMILY,), 'about': CE_TRAY_ABOUT[s]} for s in CE_TRAY_SLOTS})
    PASSIVE_SLOTS = tuple(slots)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_tray(world, 'ce_vial')
        self.placed = {}            # tray position -> {'container', 'volume_m3', 'composition'}
        self._phantoms = False
        self._clear_fixtures()      # envfix 12-03d: when the world is built
        if CE_TRAY_ON and CE_TRAY_TYPE in world.catalog() and CE_TRAY not in world.containers:      # the tray starts in the instrument
            t = world.new_container(CE_TRAY, CE_TRAY_TYPE, {'instrument': iid, 'slot': 'sample_tray'},
                                    label='inlet sample tray of %s (SCIEX A94461, 6 x 8)' % iid)
            t = t if t is not None else world.containers[CE_TRAY]
            t.info['holds'] = ['vial']                         # robot._support_rules: what its positions take
            t.info['holds_types'] = list(CE_VIAL_TYPES)
            t.info['holds_text'] = 'a SCIEX universal vial (A62251)'
            t.info['hold_positions'] = list(CE_TRAY_POSITIONS)   # world.parse_location: pa800_sample_tray:A1 ...
            t.info['carried_with_load'] = True                 # the vials standing in it go with it
            t.info['check_hold'] = self._check_tray_position

    # ---------------------------------------------------------------- the removable sample tray
    def tray(self):
        return self.world.containers.get(CE_TRAY) if CE_TRAY_ON else None

    def tray_in(self):
        """True when the sample tray is seated in the instrument (or this lab has no tray item: the tray is the instrument's own)."""
        t = self.tray()
        return t is None or (t.location.get('instrument') == self.iid and t.location.get('slot') == 'sample_tray')

    def tray_vials(self):
        """[(position, container)] of the vials standing in the tray, wherever the tray is."""
        t = self.tray()
        out = []
        for c in self.world.containers.values():
            l = c.location
            if t is not None and l.get('on') == t.id and l.get('position'):
                out.append((l['position'], c))
            elif l.get('instrument') == self.iid and str(l.get('slot') or '').startswith('SI:'):
                out.append((l['slot'][3:], c))
        return sorted(out, key=lambda pc: pc[0])

    def _check_tray_position(self, c, loc):
        """robot.place of a vial at a position of the tray standing on the bench (robot._support_rules)."""
        if c.liquid_volume_phase_m3() > CE_VIAL_MAX_M3 + 1e-9:
            raise WorldError('OVERFILLED', '%s holds more than 1.5 mL: a universal vial is filled to at most 1.5 mL (PA 800 Plus '
                             'maintenance guide).' % c.id, 'pipette some out first.')

    def seat_on_item(self, c, under, loc):
        """robot.place: a vial set at a position of the tray that is seated in the instrument stands at the instrument's position."""
        if under.id == CE_TRAY and self.tray_in() and loc.get('position'):
            return {'instrument': self.iid, 'slot': 'SI:' + loc['position']}
        return loc

    def check_tray_move(self, what):
        """The tray goes in or comes out only with the sample cover open and no run going."""
        if self.ev('cycle.phase').get('cycle.phase') == 'running':
            raise WorldError('RUN_ACTIVE', '%s is running a method: the trays move under the capillary ends.' % self.iid,
                             'wait for the run to end.')
        if not self._cover_open():
            raise self._cover_refusal(what)

    def tray_out(self, to_slot='tray_bench'):
        """The tray leaves the instrument with its vials: they leave the runtime's tray and stand at the tray's positions."""
        t = self.tray()
        moved = []
        for pos, c in self.tray_vials():
            self.on_remove(c, 'SI:' + pos)
            c.location = {'on': t.id, 'position': pos}
            moved.append('%s (%s)' % (c.id, pos))
        self._retire_phantoms()                 # the previous user's vial leaves with the tray (no world container)
        t.location = {'instrument': self.iid, 'slot': to_slot}
        self.note(tray='out', vials=moved)
        return moved

    def tray_install(self):
        """The tray goes into the instrument with its vials: each stands at SI:<position> and is known to the runtime."""
        t = self.tray()
        vials = self.tray_vials()
        t.location = {'instrument': self.iid, 'slot': 'sample_tray'}
        self._retire_phantoms()
        moved = []
        for pos, c in vials:
            c.location = {'instrument': self.iid, 'slot': 'SI:' + pos}
            self.register(c, 'SI:' + pos)
            moved.append('%s (SI:%s)' % (c.id, pos))
        self.note(tray='in', vials=moved)
        return moved

    def look_extra(self):
        t = self.tray()
        if t is None:
            return []
        vials = ', '.join('%s %s' % (p, c.id) for p, c in self.tray_vials()) or 'no vial'
        return ['sample cover %s; inlet sample tray %s: %s; in it: %s' % (
            'open' if self._cover_open() else 'closed', t.id,
            'in the instrument' if self.tray_in() else 'out, on the bench beside the instrument (%s:tray_bench)' % self.iid, vials)]

    def _rt_module(self):
        from ..hosts import import_runtime
        return import_runtime('asset_runtime.sciex_pa800')

    def _cover_open(self):
        return (_num(self.ev('sample_cover.angle_rad').get('sample_cover.angle_rad')) or 0.0) >= CE_COVER_OPEN_RAD - 1e-9

    def _cover_refusal(self, what):
        return WorldError('COVER_CLOSED', 'the sample cover of %s is closed: %s.' % (self.iid, what),
                          'open it: `chemlab call %s sample_cover.set_position --angle_rad 1.57`.' % self.iid)

    def check_place(self, c, slot):
        if CE_TRAY_ON and (slot in CE_TRAY_SLOTS or c.type_id == CE_TRAY_TYPE):       # the tray's two places
            if c.type_id != CE_TRAY_TYPE or slot not in CE_TRAY_SLOTS:
                raise WorldError('DOES_NOT_FIT', '%s:%s takes %s, not %s.' % (
                    self.iid, slot, 'the sample tray' if slot in CE_TRAY_SLOTS else 'a SCIEX universal vial (A62251)', c.info.get('name')))
            if slot == 'sample_tray':
                self.check_tray_move('the sample tray cannot go in')
            return
        if not self.tray_in():
            raise WorldError('NO_TRAY', 'the sample tray of %s is out of the instrument (%s stands at %s:tray_bench): %s:%s is a position '
                             'of that tray.' % (self.iid, CE_TRAY, self.iid, self.iid, slot))
        if c.type_id not in CE_VIAL_TYPES:
            raise WorldError('DOES_NOT_FIT', '%s:%s takes a SCIEX universal vial (A62251), not %s.' % (self.iid, slot, c.info.get('name')),
                             'pipette the sample into a clean universal vial (ce_vial_* in chrom_tray) first.')
        if not self._cover_open():
            raise self._cover_refusal('a vial cannot go into the tray')
        if self.ev('cycle.phase').get('cycle.phase') == 'running':
            raise WorldError('RUN_ACTIVE', '%s is running a method: the trays move under the capillary ends.' % self.iid,
                             'wait for the run to end.')
        if c.liquid_volume_phase_m3() > CE_VIAL_MAX_M3 + 1e-9:
            raise WorldError('OVERFILLED', '%s holds more than 1.5 mL: a universal vial is filled to at most 1.5 mL (PA 800 Plus '
                             'maintenance guide), or the electrode and the capillary end dip into an overflowing vial.' % c.id,
                             'pipette some out first.')

    def check_remove(self, c, slot):
        if CE_TRAY_ON and slot in CE_TRAY_SLOTS:
            if slot == 'sample_tray':
                self.check_tray_move('the sample tray cannot come out')
            return
        if not self._cover_open():
            raise self._cover_refusal('the vial cannot be taken out')
        if self.ev('cycle.phase').get('cycle.phase') == 'running':
            raise WorldError('RUN_ACTIVE', '%s is running a method.' % self.iid, 'wait for the run to end.')

    def check_reach(self, c, slot, verb):
        if CE_TRAY_ON and slot == 'tray_bench':
            return
        if not self._cover_open():
            raise self._cover_refusal('the vial is under it')

    def check_fill(self, c, slot):
        if c.liquid_volume_phase_m3() > CE_VIAL_MAX_M3:
            raise WorldError('OVERFILLED', '%s would hold more than 1.5 mL (maintenance guide).' % c.id)

    def _retire_phantoms(self):
        """The default lab's previous-user sample vial (SI:A1, benzoic acid, no world container) leaves the tray at the first world
        vial (the lab's buffer vials stay).  envfix 12-03d: it has left when the world is built (_clear_fixtures); this stays for
        a state saved before that."""
        if self._phantoms or not self._cover_open():
            return
        self._phantoms = True
        vials = getattr(self.inst.host.host, 'vials', {}) or {}
        for pos in [p for p in vials if p.startswith('SI:') or p.startswith('SO:')]:
            r = self.ev_invoke('vial.remove', {'position': pos})
            self.note(removed_fixture=pos, status=r.get('status'))

    def _fixtures(self):
        """The sample-tray positions where the runtime has a vial no world vial stands for: the default lab's set-up vial
        (default_world: vial.place SI:A1 'sample 1'); a world vial's position is in ``placed``."""
        vials = getattr(self.inst.host.host, 'vials', {}) or {}
        return [p for p in vials if p.startswith(('SI:', 'SO:')) and not self.placed.get(p)]

    def _clear_fixtures(self):
        """envfix 12-03d: with a material world the sample tray starts as the world shows it - every position
        free.  The default lab's previous-user vial at SI:A1 had no vial in the world: `chemlab robot look` showed SI:A1 free
        while `trays.vials` listed 'sample 1' there, and a method injecting from SI:A1 ran on it and returned its peak with no
        vial ever set in.  The set-up's own steps are used: sample cover open, vial out, cover as it was."""
        rt = self.inst.host.host
        pos = self._fixtures()
        if not pos or self.ev('cycle.phase').get('cycle.phase') == 'running':
            return
        from ..labbackend import OPERATOR
        was, gone, err = rt.sample_cover, [], None
        if not self._cover_open():
            self.world.backend._invoke_raw(self.inst, OPERATOR, 'sample_cover.set_position', {'angle_rad': math.pi / 2}, self.request_id('cover'))
        for p in pos:
            label = (rt.vials.get(p) or {}).get('label')
            r = self.ev_invoke('vial.remove', {'position': p})
            if r.get('status') == 'succeeded':
                gone.append(label or p)
            else:
                err = err or '%s: %s' % (p, (r.get('error') or {}).get('code'))
        if abs(rt.sample_cover - was) > 1e-9:
            self.world.backend._invoke_raw(self.inst, OPERATOR, 'sample_cover.set_position', {'angle_rad': was}, self.request_id('cover'))
        self._phantoms = not self._fixtures()
        # (no journal mark: nothing a checker reads a vessel at)
        self.notes.append({'fixture_removed': gone, 'positions': pos, 'error': err, 't': self.world.backend.now()})
        if gone:
            self.fixtures_out = set(getattr(self, 'fixtures_out', None) or ()) | set(gone)    # generic.inventory_items

    def _no_vial(self):
        """(message, fix) while the method names a sample-tray position where no world vial stands for the instrument to draw
        from; None: every sample-tray position it names has one (or there is no method)."""
        rt = self.inst.host.host
        vials = getattr(rt, 'vials', {}) or {}
        fixtures = self._fixtures()
        look = 'see `chemlab robot look %s`.' % self.iid
        for s in (rt.method if isinstance(getattr(rt, 'method', None), (list, tuple)) else []):
            for k in ('inlet', 'outlet'):
                p = s.get(k) if isinstance(s, dict) else None
                if not isinstance(p, str) or not p.startswith(('SI:', 'SO:')) or (p in vials and p not in fixtures):
                    continue
                held = self.holding(p)
                if not held:
                    return 'the method of %s names %s (%s step), and no vial stands at %s of its sample tray.' % (
                        self.iid, p, s.get('type'), p), look
                last = next((n for n in reversed(self.notes) if n.get('container') == held[0].id and 'registered' in n), None) or {}
                why = 'it holds no liquid' if last.get('why') == 'empty' else \
                    'the instrument did not take it (%s)' % NW.why(last['error']) if last.get('error') else 'the instrument has no vial there'
                return 'the method of %s names %s (%s step); %s stands there, but %s.' % (self.iid, p, s.get('type'), held[0].id, why), look
        return None

    def run_detail(self, args):
        """envfix 12-03d: `run` while the method names a sample-tray position without a vial - what the world lacks, for the real
        run and the dry run (compile/classes/chromatography); the runtime answers it with a bare PRECONDITION_FAILED."""
        return self._no_vial() if self.tray_in() else None

    def register(self, c, slot):
        M = self._rt_module()
        comp, left = ce_constituents(c, M.known_species)
        vol = min(c.liquid_volume_phase_m3(), CE_VIAL_MAX_M3)
        if slot in (getattr(self.inst.host.host, 'vials', {}) or {}):
            r = self.ev_invoke('vial.remove', {'position': slot})
            self.note(container=c.id, replaced=slot, status=r.get('status'))
        if vol < 1e-9:
            self.placed.pop(slot, None)
            self.note(container=c.id, registered=None, slot=slot, why='empty')
            return '%s is empty' % c.id
        keep = dict(sorted(comp.items(), key=lambda kv: -kv[1])[:CE_MAX_SPECIES])
        keep = {k: min(v, 2000.0) for k, v in keep.items()}
        r = self.ev_invoke('vial.place', {'position': slot, 'volume_m3': vol, 'composition_mol_m3': keep, 'label': c.id})
        ok = r.get('status') == 'succeeded'
        self.placed[slot] = {'container': c.id, 'volume_m3': vol, 'composition': keep} if ok else None
        self.note(container=c.id, registered=slot if ok else None, slot=slot, composition_mol_m3=keep, volume_m3=vol, left_out=left,
                  error=(r.get('error') or {}).get('code'))
        return ('%s stands in tray position %s (inject from %s in the method)' % (c.id, slot, slot)) if ok else \
            '%s stands in %s but the instrument refused it (%s)' % (c.id, slot, (r.get('error') or {}).get('code'))

    def on_place(self, c, slot):
        if CE_TRAY_ON and slot in CE_TRAY_SLOTS:
            if slot == 'sample_tray':
                moved = self.tray_install()
                return 'the sample tray is in the instrument%s' % ((' with ' + ', '.join(moved)) if moved else ' (no vial in it)')
            return ''
        self._retire_phantoms()
        return self.register(c, slot)

    def on_fill(self, c, slot):
        self.register(c, slot)

    def on_remove(self, c, slot):
        if CE_TRAY_ON and slot in CE_TRAY_SLOTS:
            if slot == 'sample_tray':
                self.tray_out()
            return
        if slot not in (getattr(self.inst.host.host, 'vials', {}) or {}):
            return
        r = self.ev_invoke('vial.remove', {'position': slot})
        res = r.get('result') or {}
        before = (self.placed.get(slot) or {}).get('volume_m3') or 0.0
        after = _num(res.get('volume_m3')) or 0.0
        taken = c.take_liquid(max(0.0, before - after)) if before > after else {}      # what the injections / rinses drew from it
        self.note(container=c.id, removed=slot, status=r.get('status'), drawn_kg=taken)
        self.placed.pop(slot, None)

    def before_invoke(self, cap, args):
        if cap == 'run.start' and not self.tray_in():
            raise WorldError('NO_TRAY', 'the sample tray of %s is out of the instrument (%s stands at %s:tray_bench): no run starts.' % (
                self.iid, CE_TRAY, self.iid))
        if cap == 'run.start':
            said = self._no_vial()                  # envfix 12-03d: the instrument's own call says which vial is missing
            if said:
                raise WorldError('NO_SAMPLE', said[0], said[1])
            self._snapshot = {'method': dict(getattr(self.inst.host.host, 'method', None) or {}) if isinstance(
                getattr(self.inst.host.host, 'method', None), dict) else getattr(self.inst.host.host, 'method', None)}

    def after_invoke(self, cap, args, response):
        if cap == 'run.start' and response.get('status') in ('succeeded', 'accepted'):
            rt = self.inst.host.host
            steps = getattr(rt, 'steps', None) or getattr(rt, 'method', None)
            self.note(run_started=(response.get('result') or {}).get('operation_id'), method=steps,
                      vials={p: (v or {}).get('container') for p, v in self.placed.items()})

    def runs(self):
        return [n for n in self.notes if 'run_started' in n]


# ======================================================================== Agilent 1260 Infinity III SFC
SFC = 'agilent_1260infinity'
SFC_VIAL_TYPES = ('labware.agilent_vial_2ml_screw',)     # G4767A SFC Multisampler: 2 mL vials in 4 drawers (runtime constants)
SFC_DRAWER_OPEN_M = 0.15            # the runtime's vial access: a drawer pulled out at least 0.15 m
SFC_POSITIONS = range(1, 13)        # positions offered to the robot in drawers 1 and 2 (of 108 per drawer)


class SFC1260Bridge(Bridge):
    """Agilent 1260 Infinity III SFC: 2 mL vials in the multisampler drawers; each becomes a trusted-host vial (evaluator
    ``sample.register_vial``: the retention library's species, mol/m3, the vial's liquid volume)."""
    slots = {'%d:%d' % (d, p): {'fits': ('vial_12x32',),
                                'about': 'multisampler drawer %d, position %d: a 2 mL screw-top vial (capped is fine); pull the drawer out '
                                         '(`chemlab call agilent_1260infinity drawer_%d.set --position_m 0.3`) to set it in or take it out and '
                                         'push it back before a run; start a run on it with `run --pos %d:%d`' % (d, p, d, d, p)}
             for d in (1, 2) for p in SFC_POSITIONS}
    PASSIVE_SLOTS = tuple(slots)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.placed = {}
        self._phantoms = set()
        self._clear_fixtures()      # envfix 12-03d: when the world is built

    def _rt(self):
        return self.inst.host.host

    def _fixtures(self):
        """The (drawer, position) keys where the runtime has a vial no world vial stands for: the default lab's set-up vial
        (default_world: sample.register_vial with the contract example, drawer 1 position 1); a world vial's slot is in ``placed``."""
        return [k for k in self._rt().vials if not self.placed.get('%d:%d' % k)]

    def _clear_fixtures(self):
        """envfix 12-03d: with a material world the sampler drawers start as the world shows them - every
        position free.  The default lab's example vial in drawer 1, position 1 had no vial in the world: `chemlab robot look`
        showed 1:1 free while `run --pos 1:1` injected from it and returned its peaks with no vial ever set in.  The set-up's own
        steps are used: drawer out, vial out, drawer as it was."""
        rt = self._rt()
        keys = self._fixtures()
        if not keys or rt.phase in ('injecting', 'running'):
            return
        gone, err = [], None
        for d in sorted({k[0] for k in keys}):
            was = rt.mech.get('drawer_%d' % d) or 0.0
            if was < SFC_DRAWER_OPEN_M:
                self.ev_invoke('drawer_%d.set' % d, {'position_m': 0.3})
            for k in [k for k in keys if k[0] == d]:
                r = self.ev_invoke('sample.remove_vial', {'drawer': k[0], 'position': k[1]})
                if r.get('status') == 'succeeded':
                    gone.append('%d:%d' % k)
                else:
                    err = err or '%d:%d: %s' % (k[0], k[1], (r.get('error') or {}).get('code'))
            if abs((rt.mech.get('drawer_%d' % d) or 0.0) - was) > 1e-9:
                self.ev_invoke('drawer_%d.set' % d, {'position_m': was})
        # (no journal mark: nothing a checker reads a vessel at)
        self.notes.append({'fixture_removed': gone, 'error': err, 't': self.world.backend.now()})
        if gone:
            self.fixtures_out = True                # the set-up's sample record is not in the instrument (generic.inventory_items)

    def _no_vial(self, d, p):
        """(message, fix) while no world vial stands at drawer d, position p for the sampler to inject from; None: one does."""
        if (d, p) in self._rt().vials and (d, p) not in self._fixtures():
            return None
        look = 'see `chemlab robot look %s`.' % self.iid
        held = self.holding('%d:%d' % (d, p))
        if not held:
            return 'no vial stands in drawer %d, position %d of %s.' % (d, p, self.iid), look
        last = next((n for n in reversed(self.notes) if n.get('container') == held[0].id and 'registered' in n), None) or {}
        why = 'it holds no liquid' if (last.get('volume_m3') or 0.0) < 1e-8 else 'nothing in it gives a peak this SFC knows'
        return '%s stands in drawer %d, position %d of %s, but the sampler has no sample to inject from it: %s.' % (
            held[0].id, d, p, self.iid, why), look

    def run_detail(self, args):
        """envfix 12-03d: `run --pos D:P` on a position without a vial - what the world lacks, for the real run and the dry run
        (compile/classes/chromatography); the runtime answers it with a bare PRECONDITION_FAILED."""
        d, p = (args or {}).get('drawer'), (args or {}).get('position')
        return self._no_vial(d, p) if isinstance(d, int) and isinstance(p, int) else None

    def before_invoke(self, cap, args):
        if cap == 'run.start':                      # envfix 12-03d: the instrument's own call says which vial is missing
            said = self.run_detail(args)
            if said:
                raise WorldError('NO_SAMPLE', said[0], said[1])

    def _drawer_open(self, slot):
        d = slot.split(':')[0]
        return (self._rt().mech.get('drawer_%s' % d) or 0.0) >= SFC_DRAWER_OPEN_M - 1e-9

    def _drawer_refusal(self, slot, what):
        d = slot.split(':')[0]
        return WorldError('DRAWER_CLOSED', 'drawer %s of %s is pushed in: %s.' % (d, self.iid, what),
                          'pull it out: `chemlab call %s drawer_%s.set --position_m 0.3`.' % (self.iid, d))

    def check_place(self, c, slot):
        if c.type_id not in SFC_VIAL_TYPES:
            raise WorldError('DOES_NOT_FIT', '%s:%s takes a 2 mL screw-top vial (Agilent 5182-0715), not %s.' % (self.iid, slot, c.info.get('name')),
                             'pipette about 1 mL of the sample into a clean vial_2ml_* first.')
        if not self._drawer_open(slot):
            raise self._drawer_refusal(slot, 'a vial cannot go in')

    def check_remove(self, c, slot):
        if not self._drawer_open(slot):
            raise self._drawer_refusal(slot, 'the vial cannot be taken out')

    def check_reach(self, c, slot, verb):
        if not self._drawer_open(slot):
            raise self._drawer_refusal(slot, 'the vial is inside')

    def _key(self, slot):
        d, p = slot.split(':')
        return int(d), int(p)

    def register(self, c, slot):
        M = self._rt_module()
        lib = M.templates()
        conc, vol = liquid_mol_m3(c)
        d, p = self._key(slot)
        if (d, p) in self._rt().vials:
            r = self.ev_invoke('sample.remove_vial', {'drawer': d, 'position': p})
            self.note(container=c.id, replaced=slot, status=r.get('status'))
        comp, left, solvent = {}, [], []
        for sid, x in sorted(conc.items(), key=lambda kv: -kv[1]):
            if sid not in lib:
                left.append(sid)
            elif x > 1000.0:
                solvent.append(sid)
            elif len(comp) < 16:
                comp[sid] = x
            else:
                left.append(sid)
        vol = min(vol, M.VIAL_CAPACITY_M3)
        if not comp or vol < 1e-8:
            self.placed.pop(slot, None)
            self.note(container=c.id, registered=None, slot=slot, left_out=left, solvent=solvent, volume_m3=vol)
            return '%s is in drawer %d position %d; nothing in it gives a peak this SFC knows' % (c.id, d, p)
        r = self.ev_invoke('sample.register_vial', {'drawer': d, 'position': p, 'volume_m3': vol, 'composition_mol_m3': comp})
        ok = r.get('status') == 'succeeded'
        self.placed[slot] = {'container': c.id, 'volume_m3': vol, 'composition': comp} if ok else None
        self.note(container=c.id, registered=slot if ok else None, slot=slot, composition_mol_m3=comp, volume_m3=vol, left_out=left,
                  solvent=solvent, error=(r.get('error') or {}).get('code'))
        return '%s is in drawer %d position %d (`chemlab run %s run --pos %d:%d`)' % (c.id, d, p, self.iid, d, p)

    def _rt_module(self):
        from ..hosts import import_runtime
        return import_runtime('asset_runtime.agilent_1260infinity')

    def _retire_phantoms(self, slot):
        """The default lab's example vial (drawer 1 position 1, no world container) leaves when its drawer is opened for a world vial."""
        d = int(slot.split(':')[0])
        if d in self._phantoms:
            return
        self._phantoms.add(d)
        for (dd, pp) in list(self._rt().vials):
            if dd == d and '%d:%d' % (dd, pp) not in self.placed:
                r = self.ev_invoke('sample.remove_vial', {'drawer': dd, 'position': pp})
                self.note(removed_fixture='%d:%d' % (dd, pp), status=r.get('status'))

    def on_place(self, c, slot):
        self._retire_phantoms(slot)
        return self.register(c, slot)

    def on_fill(self, c, slot):
        self.register(c, slot)

    def on_remove(self, c, slot):
        d, p = self._key(slot)
        if (d, p) not in self._rt().vials:
            return
        before = (self.placed.get(slot) or {}).get('volume_m3') or 0.0
        left = self._rt().vials[(d, p)]['volume_m3']
        r = self.ev_invoke('sample.remove_vial', {'drawer': d, 'position': p})
        taken = c.take_liquid(max(0.0, before - left)) if before > left else {}     # the injections' draw (the runtime's vial ledger)
        self.note(container=c.id, removed=slot, status=r.get('status'), drawn_kg=taken)
        self.placed.pop(slot, None)

    def after_invoke(self, cap, args, response):
        if cap == 'run.start' and response.get('status') in ('succeeded', 'accepted'):
            slot = '%s:%s' % ((args or {}).get('drawer'), (args or {}).get('position'))
            self.note(run_started=(response.get('result') or {}).get('operation_id'), slot=slot,
                      container=(self.placed.get(slot) or {}).get('container'), method=dict(self._rt().method or {}),
                      columns=dict(getattr(self._rt(), 'columns', {}) or {}))

    def runs(self):
        return [n for n in self.notes if 'run_started' in n]


# ======================================================================== G.A.S. FlavourSpec25 GC-IMS (static headspace, PAL autosampler)
IMS = 'gas_flavourspec25gc'
IMS_VIAL_M3 = {'labware.agilent_hs_vial_20ml': 2e-5}   # the PAL takes 10 / 20 mL headspace vials (runtime schema vial_m3 '10mL' | '20mL')
R_GAS = 8.314462618


def headspace_partial_pressures(c, T, vial_m3):
    """{world sid: partial pressure Pa} over container c's liquid sealed in a vial of vial_m3 at temperature T, and the method used.
    Aqueous liquid (water > 50 %): the closed-vial Henry-law partition of the 8697 template library (Sander 2023 Hscp(T); c_gas =
    c0 / (K + beta), K = Hscp R T, beta = V_gas / V_liquid; infinite dilution); water at its vapour pressure.  Any other liquid:
    Raoult's law with activity coefficients 1 (assumption) and the world's vapour pressures (Antoine / Clausius-Clapeyron,
    substances.vapor_pressure), the liquid's own depletion by the headspace neglected (bulk liquid)."""
    liq = _liquid(c)
    vol = _volume_m3(liq)
    if vol <= 0 or vol >= vial_m3:
        return {}, 'empty' if vol <= 0 else 'full'
    if _aqueous(liq):
        from ..hosts import import_runtime
        T8697 = import_runtime('scripts.basic40_templates.agilent_hs8697')
        from scripts.template_library import get_template
        beta = (vial_m3 - vol) / vol
        out = {}
        for sid, kg in liq.items():
            if sid == 'water':
                p = S.vapor_pressure('water', T)
                if p:
                    out['water'] = p
                continue
            hid = T8697._resolve(sid)
            rec = get_template(T8697.LIB_REL, hid) if hid else None
            h = T8697.henry_at(rec, T) if rec else None
            if h is None:
                continue
            c0 = kg / S.molar_mass(sid) / vol
            k = h * R_GAS * T
            out[sid] = c0 / (k + beta) * R_GAS * T
        return out, 'henry_water'
    mol = {sid: kg / S.molar_mass(sid) for sid, kg in liq.items()}
    tot = sum(mol.values())
    out = {}
    for sid, n in mol.items():
        p = S.vapor_pressure(sid, T) if S.boiling_point(sid) else None
        if p:
            out[sid] = n / tot * p
    return out, 'raoult'


class FlavourSpecBridge(Bridge):
    """G.A.S. FlavourSpec25 GC-IMS with its PAL headspace autosampler: a sealed 20 mL headspace vial in the PAL tray becomes the
    runtime's sample (evaluator ``sample.load``: the equilibrated headspace's mole fractions of the IMS library's compounds at the
    method's incubator temperature, total pressure = air sealed at room temperature heated to the incubator plus the vapours)."""
    slots = {'vial': {'fits': ('headspace_vial_20ml',),
                      'about': 'PAL tray position 1: one sealed 20 mL headspace vial (screw cap with septum) with the sample; the PAL '
                               'incubates it at the method\'s incubator temperature and draws the injection volume of headspace with its '
                               'heated syringe; one vial at a time in this lab - take the measured vial out before the next'}}
    PASSIVE_SLOTS = ('vial',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.loaded = None          # (container id, sample id, temperature K)
        self._n = 0
        self._species = {}          # sample id -> {library id: (world sid, mol at load)}

    def _rt(self):
        return self.inst.host.host

    def _incubator_K(self):
        m = getattr(self._rt(), 'method', None) or {}
        return _num(m.get('incubator_k')) or self.world.ambient_K

    def check_place(self, c, slot):
        if c.type_id not in IMS_VIAL_M3:
            raise WorldError('DOES_NOT_FIT', '%s takes a 20 mL headspace vial, not %s.' % (self.iid, c.info.get('name')),
                             'use a clean hs_vial_20ml_* from the glassware cabinet.')
        if not (c.closure and c.cap == 'on'):
            raise WorldError('NOT_SEALED', '%s is open: the headspace vial must be sealed before incubation.' % c.id,
                             '`chemlab robot recap %s` first.' % c.id)
        if self._rt().phase == 'running':
            raise WorldError('RUN_ACTIVE', '%s is measuring: the PAL is busy.' % self.iid, 'wait for the run to end.')

    def check_remove(self, c, slot):
        if self._rt().phase == 'running':
            raise WorldError('RUN_ACTIVE', '%s is measuring: the PAL holds the vial.' % self.iid, 'wait for the run to end.')

    def check_uncap(self, c, slot):
        raise WorldError('ON_TRAY', 'a vial in the PAL tray stays sealed.', 'take it out first.')

    def check_fill(self, c, slot):
        raise WorldError('SEALED', 'the vial in the PAL tray is sealed.', 'fill the vial before sealing it.')

    def _library_by_cas(self):
        return {t['cas']: k for k, t in self._rt().templates.items()}

    def _unload(self):
        if getattr(self._rt(), 'sample', None):
            r = self.ev_invoke('sample.unload', {})
            self.note(unloaded=r.get('status'))
        self.loaded = None

    def load(self, c, why):
        T = self._incubator_K()
        vial = IMS_VIAL_M3[c.type_id]
        pp, how = headspace_partial_pressures(c, T, vial)
        vol = c.liquid_volume_phase_m3()
        hs = max(1e-9, vial - vol)
        p_air = P_ATM * T / self.world.ambient_K
        total = p_air + sum(pp.values())
        bycas = self._library_by_cas()
        solutes, which, left = [], {}, []
        for sid, p in sorted(pp.items(), key=lambda kv: -kv[1]):
            lid = bycas.get((S.table().get(sid) or {}).get('cas'))
            if lid is None or sid == 'water':
                if sid != 'water':
                    left.append(sid)
                continue
            x = p / total
            solutes.append({'substance_id': lid, 'mole_fraction': x})
            which[lid] = (sid, x * total * hs / (R_GAS * T))
        self._unload()
        if not solutes:
            self.note(container=c.id, registered=None, why=why, method=how, left_out=left)
            return '%s is in the PAL tray; nothing in its headspace is a compound this GC-IMS library holds' % c.id
        self._n += 1
        sid = '%s-%d' % (c.id, self._n)
        r = self.ev_invoke('sample.load', {'sample_id': sid, 'vial_index': 0, 'vial_m3': '20mL', 'headspace_m3': min(hs, 20e-6),
                                           'pressure_pa': min(3e5, total), 'temperature_k': min(473.15, T), 'solutes': solutes[:77]})
        ok = r.get('status') == 'succeeded'
        if ok:
            self.loaded = (c.id, sid, T)
            self._species[sid] = which
        self.note(container=c.id, registered=sid if ok else None, why=why, method=how, temperature_K=T, pressure_pa=total,
                  solutes=solutes, left_out=left, error=(r.get('error') or {}).get('code'))
        return ('%s is in the PAL tray (headspace equilibrated at %.0f C)' % (c.id, T - 273.15)) if ok else \
            '%s is in the PAL tray but the instrument refused the sample (%s)' % (c.id, (r.get('error') or {}).get('code'))

    def on_place(self, c, slot):
        return self.load(c, 'placed')

    def on_remove(self, c, slot):
        self._book(c)
        self._unload()

    def _book(self, c):
        """The headspace the PAL syringe drew (the runtime's species left in the sample) leaves the vial's ledger."""
        if self.loaded is None or self.loaded[0] != c.id:
            return
        smp = getattr(self._rt(), 'sample', None) or {}
        left = smp.get('species') or {}
        for lid, (sid, n0) in (self._species.get(self.loaded[1]) or {}).items():
            gone = max(0.0, n0 - (left.get(lid, n0)))
            if gone > 0:
                taken = c.take_mass(sid, gone * S.molar_mass(sid))
                for s, m in taken.items():
                    c.vented_kg[s] = c.vented_kg.get(s, 0.0) + m
                self._species[self.loaded[1]][lid] = (sid, n0 - gone)

    def before_invoke(self, cap, args):
        if cap == 'acquisition.start' and self.loaded is not None and abs(self._incubator_K() - self.loaded[2]) > 0.05:
            c = self.world.containers.get(self.loaded[0])
            if c is not None:
                self._book(c)
                self.load(c, 'incubator temperature of the method at the start')

    def after_invoke(self, cap, args, response):
        if cap == 'acquisition.start' and response.get('status') in ('succeeded', 'accepted'):
            self.note(run_started=self.loaded[1] if self.loaded else None, container=self.loaded[0] if self.loaded else None,
                      operation_id=(response.get('result') or {}).get('operation_id'), method=dict(getattr(self._rt(), 'method', None) or {}))

    def post_step(self, dt):
        if self.loaded is not None:
            c = self.world.containers.get(self.loaded[0])
            if c is not None:
                self._book(c)

    def runs(self):
        recs = getattr(self._rt(), 'records', {}) or {}
        return [dict(n, record=recs.get(n.get('operation_id'))) for n in self.notes if 'run_started' in n]


# ======================================================================== Agilent 7890B (S/SL + FID, manual syringe injection)
GC7890 = 'agilent_7890b_ssl_fid'
GC7890_BASIS_M3 = 1e-7          # the vial is handed to the runtime per 0.1 mL of its liquid: the class `run` draws fraction 0.01 = 1 uL (a
                                # 10 uL syringe filled to 1 uL, the usual manual split injection volume; 7890B operation manual, manual injection)


class GC7890BBridge(Bridge):
    """Agilent 7890B with manual syringe injection: the 2 mL vial at the inlet is what the syringe draws from - its liquid goes to
    the runtime's trusted-host ``host_load_vial`` (asset 1.1.3: GC 8890B template fingerprints of the model column); each draw takes
    its share of the vial's liquid out of the ledger."""
    slots = {'vial': {'fits': ('vial_12x32',),
                      'about': 'sample vial holder at the inlet: one 2 mL screw-top vial (capped is fine, the needle goes through the septum) '
                               'that the manual syringe draws from; change it only with the syringe empty and out of the inlet; the 7890B '
                               'has no data system here - follow the FID signal (detector.output_a) during the run'}}
    PASSIVE_SLOTS = ('vial',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.left = {}              # container id -> runtime vial basis volume still in the runtime vial (m3)

    def _rt(self):
        return self.inst.host.host

    def _templates(self):
        from ..hosts import import_runtime
        return import_runtime('scripts.basic40_templates.agilent_gc8890b')

    def _syringe_busy(self):
        gc = self._rt().gc
        return gc.syringe_inserted or any(v > 0 for v in gc.syringe.values())

    def check_place(self, c, slot):
        if c.type_id not in HPLC_VIAL_TYPES:
            raise WorldError('DOES_NOT_FIT', '%s:%s takes a 2 mL screw-top vial (Agilent 5182-0715), not %s.' % (self.iid, slot, c.info.get('name')),
                             'pipette about 1 mL of the sample into a clean vial_2ml_* first.')
        if self._syringe_busy():
            raise WorldError('SYRINGE_NOT_EMPTY', 'the syringe of %s holds sample or is in the inlet: change the vial only with an empty '
                             'syringe at the vial.' % self.iid, 'inject (start the run, insert, depress, withdraw) first.')

    def check_remove(self, c, slot):
        if self._syringe_busy():
            raise WorldError('SYRINGE_NOT_EMPTY', 'the syringe of %s holds sample or is in the inlet.' % self.iid,
                             'finish the injection first.')

    def register(self, c):
        T = self._templates()
        liq = _liquid(c)
        vol = _volume_m3(liq)
        comp, left = {}, []
        scale = GC7890_BASIS_M3 / vol if vol > 0 else 0.0
        for sid, kg in sorted(liq.items(), key=lambda kv: -kv[1]):
            cid = T.common.resolve_compound_id(sid)
            if cid is None or T.fingerprint(cid, 'nonpolar') is None or len(comp) >= T.MAX_SPECIES:
                left.append(sid)
                continue
            comp[cid] = min(kg * scale, T.MAX_VIAL_MASS_KG)
        r = self.host_call('host_load_vial', composition_kg=comp, truth={'container': c.id})
        self.left[c.id] = GC7890_BASIS_M3 if comp else 0.0
        self.note(container=c.id, registered=c.id if comp else None, composition_kg=comp, left_out=left, basis_m3=GC7890_BASIS_M3,
                  returned_kg=r.get('returned_kg'))
        return ('the syringe draws from %s' % c.id) if comp else 'nothing in %s gives an FID peak' % c.id

    def on_place(self, c, slot):
        return self.register(c)

    def on_fill(self, c, slot):
        if not self._syringe_busy():
            self.register(c)

    def on_remove(self, c, slot):
        r = self.host_call('host_load_vial', composition_kg={})
        self.left.pop(c.id, None)
        self.note(container=c.id, removed=True, returned_kg=r.get('returned_kg'))

    def after_invoke(self, cap, args, response):
        ok = response.get('status') in ('succeeded', 'accepted')
        if cap == 'sample.aspirate' and ok:
            held = self.holding('vial')
            if held and held[0].id in self.left:
                c = held[0]
                f = float((args or {}).get('fraction', 1.0))
                vol = f * self.left[c.id]
                self.left[c.id] -= vol
                taken = c.take_liquid(vol)
                self.note(container=c.id, drawn_m3=vol, drawn_kg=taken)
        if cap == 'run.start' and ok:
            held = self.holding('vial')
            self.note(run_started=held[0].id if held else None, method=copy_method(self._rt()))


def copy_method(rt):
    import copy as _copy
    return _copy.deepcopy(getattr(rt, 'm', None))


# ======================================================================== Teledyne Tekmar Atomx XYZ purge and trap -> GC 8890B
ATOMX = 'teledyne_atomxxyz'
VOA_TYPES = ('labware.chemglass_cg4907_02_voa_vial_40ml',)   # Chemglass CG-4907-02 40 mL VOA vial (catalog, scripts/labware/chrom_ware.py)
ATOMX_SLOTS = 12               # tray positions offered to the robot (of 84, manual Table 1-2 p.1-5); slot pos_NN = tray position NN
ATOMX_MAX_LIQUID_M3 = 40e-6    # the runtime's sample.load range (nominal 40 mL VOA vial)
ATOMX_MAX_MOL = 1e-3           # the runtime's per-species range in one vial
ATOMX_MAX_PPM = 1.0            # manual Table 1-2: 'Maximum Sample Concentration 1 ppm' (high-level samples pre-screened / diluted)
ATOMX_AFTER_DESORB = ('bake', 'rinse', 'return', 'cooldown', 'ready')
ATOMX_GC_COLUMN = 'nonpolar'   # the GC 8890B template column (the same model column as the headspace transfer)
# the consumables the default lab has for it: six clean, empty VOA vials with their septum caps on a rack at the analysis station
VOA_RACK = 'voa_rack'
L.register_place(VOA_RACK, 'analysis', ['V%d' % k for k in range(1, 7)],
                 'VOA vial rack: clean 40 mL VOA vials (Chemglass CG-4907-02, septum screw caps) for the Atomx XYZ purge and trap')


class AtomxBridge(Bridge):
    """Teledyne Tekmar Atomx XYZ purge-and-trap concentrator: sealed 40 mL VOA vials (Chemglass CG-4907-02; manual Table 1-2 and
    sec. 1.5.2: nominal 40 mL, single-hole cap with PTFE-faced silicone septum) with an aqueous sample go into the tray; the
    placement is the tray load (evaluator ``sample.load``: the vial's volatiles of the runtime's Henry library, Sander 2023, as
    moles, its liquid volume).  The run takes the method's sample volume through the septum (the vial's ledger loses it when the
    runtime draws it), purges, traps and desorbs; the desorbed packet (evaluator ``gas.collect``) goes as one slug into the
    split/splitless inlet of the lab's GC 8890B (its trusted-host front-end entry ``host_inlet_injection``, asset 1.6.6), whose
    run starts then with its Active Method - the manual's default GC START at the beginning of desorb with the band introduced
    'in as little time as possible, resembling a direct injection' (manual sec. 4.3.4, p.4-10); assumption: the slug and the GC
    start are booked when the desorb step ends, so the GC run's times count from the slug.  The Atomx's GC READY input follows the
    GC 8890B (host_ready_for_injection) during a world vial's run (runtime 1.0.1 host_set_gc_ready): after purge / dry purge the
    concentrator holds in Desorb Ready - static, trap loaded - until the GC is ready (manual Table 4-1 p.4-1, sec. 4.3.3 p.4-10).
    If the GC is no longer ready when the desorb step ends (a run started meanwhile), the packet goes to the split vent and is
    lost (noted)."""
    slots = {'pos_%02d' % i: {'fits': ('voa_vial_40ml',),
                              'about': 'tray position %d (start --vial %d)' % (i, i)}
             for i in range(1, ATOMX_SLOTS + 1)}
    PASSIVE_SLOTS = tuple(slots)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.at = {}                # vial index -> {'container', 'sample_id', 'v_m3' (runtime volume booked), 'mol', 'conc_mol_m3'}
        self.done_ops = set()       # operation ids whose desorbed packet has been handed on
        if VOA_RACK in world.places and VOA_TYPES[0] in world.catalog():
            for k in range(1, 7):
                cid, loc = 'voa_vial_40ml_%d' % k, {'place': VOA_RACK, 'position': 'V%d' % k}
                if cid not in world.containers and world.occupant(loc) is None:
                    world.new_container(cid, VOA_TYPES[0], loc, label='clean, empty 40 mL VOA vial (Chemglass CG-4907-02)', cap='on')
        self._setup_gas_line()

    def _rt(self):
        return self.host                 # flushed: the queued clock steps first

    # Atomx XYZ user manual: purge gas "Incoming Gas Pressure 65 - 100 psi (4.48 bar - 6.89 bar)"; the runtime's plant inlet is 80 psi
    ATOMX_INLET_MIN_PA = 65 * 6894.757

    def _setup_gas_line(self):
        """L6 (live lab inventory): the purge gas comes from the lab's nitrogen line.  Gas used is the runtime's own (its common gas
        inventory: purge, dry purge, desorb and bake flows x time at its reference T, p; counters gas_vent + gas_gc); its finite
        inventory becomes the gas in the instrument's line, topped up by what the line gives."""
        self.feeds = []
        from . import gas as G
        h = self.host
        p = getattr(h, 'plant', None)
        if not getattr(G.network(self.world), 'live', None) or not p:
            return
        medium = G.SPECIES_MEDIUM.get(p.get('gas'), 'n2')
        gauge = float(p.get('gas_inlet_gauge_pa') or 80 * 6894.757)
        f = G.InletFeed(self, medium, 'gas', gauge, self.ATOMX_INLET_MIN_PA,
                        counter=lambda: float(self.host.gas_vent) + float(self.host.gas_gc),
                        give=lambda n: G.give_runtime(self.host, 'gas', 'gas_supply_mol', n))
        if f.line is None:
            return
        f.open_for_setup()
        n = G.set_runtime_buffer(h, 'gas', 'gas_supply_mol', gauge, p.get('gas_reference_k') or self.world.ambient_K)
        self.note(setup_gas_line_content_mol=n)
        f.step(0.0)
        self.feeds = [f]

    def pre_step(self, dt):
        for f in getattr(self, 'feeds', ()):
            f.step(dt)

    @staticmethod
    def _index(slot):
        return int(slot.split('_')[1]) - 1

    def _running(self):
        return self._rt().phase == 'running'

    def _gc_here(self):
        return GC in getattr(self.world.backend, 'instruments', {})

    # ---------------------------------------------------------------- the tray
    def check_place(self, c, slot):
        if c.type_id not in VOA_TYPES:
            raise WorldError('DOES_NOT_FIT', '%s:%s takes a 40 mL VOA vial with a septum cap (manual Table 1-2: nominal 40 mL, 2.7 cm OD, '
                             '9.5 cm high), not %s.' % (self.iid, slot, c.info.get('name')),
                             'fill a clean voa_vial_40ml_* (voa_rack) with the sample.')
        if self._running():
            raise WorldError('RUNNING', 'the XYZ arm of %s moves over the tray during a run.' % self.iid,
                             'wait for the run to end (`chemlab run %s wait`).' % self.iid)
        if not (c.closure and c.cap == 'on'):
            raise WorldError('NOT_SEALED', '%s is open: the sample needle goes through the septum of a capped VOA vial (manual sec. 1.5.2: '
                             'single hole cap with PTFE-faced silicone septum).' % c.id, '`chemlab robot recap %s` first.' % c.id)
        liquid = _liquid(c)
        if liquid and not _aqueous(liquid):
            raise WorldError('NOT_MODELLED', 'the sample in %s is not an aqueous sample: this lab runs the Atomx water method only '
                             '(Henry\'s-law purge from water; soils and methanol extracts are not modelled).' % c.id,
                             'dilute the sample in water.')

    def check_remove(self, c, slot):
        if self._running():
            raise WorldError('RUNNING', 'the XYZ arm of %s moves over the tray during a run.' % self.iid,
                             'wait for the run to end (`chemlab run %s wait`).' % self.iid)

    def check_reach(self, c, slot, verb):
        if verb in ('uncap',):
            raise WorldError('ON_TRAY', 'a vial on the purge-and-trap tray stays sealed.', 'take it off the tray first.')

    def check_uncap(self, c, slot):
        raise WorldError('ON_TRAY', 'a vial on the purge-and-trap tray stays sealed.', 'take it off the tray first.')

    def check_fill(self, c, slot):
        raise WorldError('SEALED', 'the vial on the tray is sealed.', 'fill the vial before sealing it and putting it on the tray.')

    def _free_index(self, i):
        """The default lab's own vial in tray position i+1 (vial_index i, put in by the set-up) goes back before a world vial."""
        rt = self._rt()
        if i in rt.vials and i not in self.at:
            r = self.ev_invoke('sample.unload', {'vial_index': i})
            self.note(set_up_vial_unloaded=i, sample_id=rt.vials.get(i, {}).get('sample_id'), status=r.get('status'),
                      error=(r.get('error') or {}).get('code'))

    def on_place(self, c, slot):
        i = self._index(slot)
        self._free_index(i)
        rt = self._rt()
        conc, vol = liquid_mol_m3(c)
        v_rt = min(vol, ATOMX_MAX_LIQUID_M3)
        comps, left, high, ppm_high = [], [], [], []
        liq = _liquid(c)
        tot = sum(liq.values()) or 1.0
        for s, x in sorted(conc.items(), key=lambda kv: -kv[1]):
            if s == 'water':
                continue
            if s not in rt.templates:
                left.append(s)
                continue
            n = x * v_rt
            if n > ATOMX_MAX_MOL:
                high.append(s)
                continue
            if liq.get(s, 0.0) / tot > ATOMX_MAX_PPM * 1e-6:
                ppm_high.append(s)
            if len(comps) < 20:
                comps.append({'substance_id': s, 'moles': n, 'soil_kd_m3_kg': 0.0})
            else:
                left.append(s)
        if not comps or v_rt <= 0:
            self.registered(c, None)
            self.note(container=c.id, registered=None, slot=slot, left_out=left, too_concentrated=high, liquid_m3=vol)
            why = 'it holds no liquid' if v_rt <= 0 else 'nothing in it is a volatile the purge model knows within its range'
            return '%s is on the tray but the concentrator cannot analyse it: %s' % (c.id, why)
        sid = self.sample_id(c)
        r = self.ev_invoke('sample.load', {'sample_id': sid, 'vial_index': i, 'matrix': 'water', 'liquid_volume_m3': v_rt,
                                           'soil_mass_kg': 0.0, 'components': comps})
        ok = r.get('status') == 'succeeded'
        if ok:
            self.at[i] = {'container': c.id, 'sample_id': sid, 'v_m3': v_rt, 'mol': {x['substance_id']: x['moles'] for x in comps},
                          'conc_mol_m3': {x['substance_id']: conc[x['substance_id']] for x in comps}}
        self.registered(c, sid if ok else None)
        self.note(container=c.id, registered=sid if ok else None, slot=slot, vial_index=i, liquid_m3=vol, runtime_liquid_m3=v_rt,
                  composition_mol=self.at.get(i, {}).get('mol'), left_out=left, too_concentrated=high, above_1ppm=ppm_high,
                  error=(r.get('error') or {}).get('code'))
        msg = '%s is in tray position %d of the purge and trap' % (c.id, i + 1)
        if vol > ATOMX_MAX_LIQUID_M3:
            msg += ' (the model takes 40 mL of it: the nominal vial volume)'
        if high:
            msg += ' (a volatile is far above the trace range and is left out: dilute the sample)'
        if ppm_high:
            msg += ' (a volatile is above the 1 ppm maximum sample concentration of the Atomx, manual Table 1-2: dilute the sample)'
        return msg if ok else msg + ' - but the tray load was refused (%s)' % ((r.get('error') or {}).get('code'))

    def on_remove(self, c, slot):
        i = self._index(slot)
        if i in self.at and i in self._rt().vials:
            r = self.ev_invoke('sample.unload', {'vial_index': i})
            self.note(container=c.id, unloaded=self.at[i]['sample_id'], status=r.get('status'), error=(r.get('error') or {}).get('code'))
        self.at.pop(i, None)

    def active(self):
        return self._running() and self._rt().index in self.at

    def look_extra(self):
        rt = self._rt()
        lines = ['tray positions pos_01..pos_%02d = Atomx tray positions 1-%d (start --vial N); 40 mL VOA vials sealed with the septum '
                 'cap, aqueous samples (water method; at most 1 ppm per compound, manual Table 1-2)' % (ATOMX_SLOTS, ATOMX_SLOTS),
                 'a run takes the method\'s sample volume through the septum, purges it, then desorbs the trap into the split/splitless '
                 'inlet of the GC 8890B (agilent_gc8890b) and starts its run with the GC\'s current method; with the trap loaded the '
                 'concentrator waits in Desorb Ready (stage desorb_ready: no flow, no heating) until the GC is ready (no run going, zones '
                 'at their set points, not waiting for Prep Run) - manual Table 4-1, sec. 4.3.3']
        if not self._gc_here():
            lines.append('there is no GC 8890B in this lab: the desorbed sample goes nowhere')
        lines.append('now: %s (%s)' % (rt.phase, rt.stage))
        return lines

    # ---------------------------------------------------------------- the GC READY line (runtime 1.0.1)
    def _gc_ready_line(self, world_run):
        """Drive the Atomx's GC READY input: during a world vial's run it is the GC 8890B's readiness (host_ready_for_injection),
        so the concentrator holds in Desorb Ready while the GC is not ready (manual Table 4-1 p.4-1, sec. 4.3.3 p.4-10); otherwise
        it stays true (the set-up's own vials send their packet nowhere; runs without a GC keep the 1.0.0 timing)."""
        ready = True
        if world_run and self._gc_here():
            try:
                ready = bool(self.world.backend.host_call(GC, 'host_ready_for_injection'))
            except Exception:                                                   # noqa: BLE001
                ready = False
        rt = self._rt()
        if getattr(rt, 'gc_ready', True) != ready and hasattr(rt, 'host_set_gc_ready'):
            self.host_call('host_set_gc_ready', ready=ready)
            self.note(gc_ready_line=ready, stage=rt.stage, operation_id=rt.operation_id)

    def before_invoke(self, cap, args):
        if cap == 'acquisition.start':
            i = (args or {}).get('vial_index')
            self._gc_ready_line(isinstance(i, int) and i in self.at)

    # ---------------------------------------------------------------- runs: the draw from the vial, the packet to the GC
    def post_step(self, dt):
        rt = self._rt()
        if rt.phase == 'running':
            self._gc_ready_line(rt.index in self.at)
        for i, a in list(self.at.items()):
            v = rt.vials.get(i)
            if v is None:
                continue
            drawn = a['v_m3'] - v['v']
            if drawn > 1e-15:
                c = self.world.containers.get(a['container'])
                taken = c.take_liquid(drawn) if c is not None else {}
                a['v_m3'] = v['v']
                self.note(container=a['container'], sample_id=a['sample_id'], drawn_m3=drawn, drawn_kg=taken,
                          operation_id=rt.operation_id)
        op = rt.operation_id
        if op is None or op in self.done_ops:
            return
        if rt.stage in ATOMX_AFTER_DESORB or rt.phase in ('cancelled', 'failed'):
            self.done_ops.add(op)
            self.hand_on(op, rt.index)

    def hand_on(self, op, i):
        r = self.ev_invoke('gas.collect', {})
        packet = {x['substance_id']: x['moles'] for x in ((r.get('result') or {}).get('species') or []) if x.get('moles', 0) > 0}
        a = self.at.get(i) or {}
        rec = dict(atomx_run=op, vial_index=i, container=a.get('container'), sample_id=a.get('sample_id'), packet_mol=packet)
        if not packet:
            self.note(gc_injection=None, why='nothing was desorbed', **rec)
            return
        if not self._gc_here():
            self.note(gc_injection=None, why='no GC 8890B in the lab: lost', **rec)
            return
        from ..hosts import import_runtime
        T = import_runtime('scripts.basic40_templates.agilent_gc8890b')
        comp, left = {}, []
        for hid, n in packet.items():
            cid = T.common.resolve_compound_id(hid)
            if cid is None or T.fingerprint(cid, ATOMX_GC_COLUMN) is None:
                left.append(hid)
                continue
            comp[cid] = comp.get(cid, 0.0) + n * S.molar_mass(hid)
        try:
            ready = bool(self.world.backend.host_call(GC, 'host_ready_for_injection'))
        except Exception as exc:                                                # noqa: BLE001
            ready, left = False, left + ['(ready check failed: %s)' % exc]
        if not ready or not comp:
            self.note(gc_injection=None, why='GC 8890B not ready: the desorbed sample went to the split vent' if not ready else
                      'no GC response for these compounds', composition_kg=comp, left_out=left, **rec)
            return
        try:
            out = self.world.backend.host_call(GC, 'host_inlet_injection', composition_kg=comp, column=ATOMX_GC_COLUMN, start_run=True,
                                               source='Teledyne Tekmar Atomx XYZ purge and trap (%s)' % op)
        except Exception as exc:                                                # noqa: BLE001
            self.note(gc_injection=None, why='GC refused the injection: %s' % exc, composition_kg=comp, left_out=left, **rec)
            return
        self.note(gc_injection=out.get('sample_id'), gc_run_length_s=out.get('run_length_s'), composition_kg=comp, left_out=left, **rec)

    def injections(self):
        """Evaluator: every desorbed packet handed to the GC 8890B (container, packet, GC front-end sample id or None)."""
        return [n for n in self.notes if 'gc_injection' in n]



# ======================================================================== CAMAG TLC Scanner 4 + manual HPTLC (spotting, twin trough chamber)
TLC = 'camag_tlcscanner'
TLC_PLATE_TYPES = ('labware.merck_105629_hptlc_silica60_f254_10x10',)     # Merck 1.05629.0001 (catalog, scripts/labware/chrom_ware.py)
TLC_CHAMBER_TYPES = ('labware.camag_0225155_twin_trough_chamber_10x10',)  # CAMAG 022.5155 (catalog)
TLC_PLATE_M = 0.100                 # 10 x 10 cm plate (Merck 1.05629)
TLC_APPLICATION_Y_M = 0.008         # application line 8 mm from the lower edge, bands 8 mm long, first track 15 mm from the left edge,
TLC_BAND_M = 0.008                  # tracks 10 mm apart: the HPTLC layout of the scanner runtime's own example plate (assumption:
TLC_FIRST_X_M, TLC_STEP_X_M = 0.015, 0.010    # the usual HPTLC 10 x 10 layout; the lab's manual applicator follows it)
TLC_TRACKS = 8
TLC_SPOT_RANGE_M3 = (0.5e-9, 5e-9)  # manual application with glass micro-capillaries 0.5-5 uL (assumption, disposable micropipettes)
TLC_SPOT_REL_SD = 0.01              # their delivery SD (assumption)
TLC_SPOT_S = 60.0                   # one band applied and its solvent dried (assumption)
TLC_STAYS_BP_K = 473.15             # what stays on the layer when the band dries: solids and liquids boiling above 200 C (assumption)
TLC_FRONT_RANGE_M = (0.030, 0.090)  # migration front 30-90 mm from the lower edge (10 cm plate, 1 cm head room)
TLC_DEV_70MM_S = 1200.0             # 70 mm front in 20 min; the front rises as z^2 = kappa t (capillary flow, Geiss 1987) - kappa assumed
TLC_LAYER_UPTAKE_M3 = 1.5e-6        # mobile phase the layer takes up and loses when it dries (10 x 10 cm x 200 um x ~0.7 porosity; assumption)
TLC_MIN_PHASE_M3 = 2e-6             # less than this in the trough cannot carry the front to the top (assumption; ~5 mL usual)
TLC_DRY_S = 300.0                   # drying the developed plate in air before scanning (assumption)
TLC_SOLVENTS = ('hexane', 'ethyl_acetate', 'dichloromethane', 'methanol', 'diethyl_ether')   # the scanner runtime's Rf library axes
TLC_FAMILIES = (('hexane', 'ethyl_acetate'), ('dichloromethane', 'methanol'), ('hexane', 'diethyl_ether'))
TLC_SHELF = 'tlc_shelf'
L.register_place(TLC_SHELF, 'analysis', ['P1', 'P2', 'P3', 'P4', 'K1'],
                 'HPTLC shelf: Merck 1.05629 HPTLC silica gel 60 F254 plates 10 x 10 cm (P1-P4) and a CAMAG twin trough chamber '
                 '10 x 10 cm with lid (K1)')


def tlc_track_x(n):
    return TLC_FIRST_X_M + (n - 1) * TLC_STEP_X_M


def tlc_plate_handling(c):
    """A 10 cm plate is wider than the Franka hand opens (catalog franka_grasp_ok false): the lab handles plates by their edges with
    a plate-handling tool (assumption, as the lab's cardboard pack override in world.py) - the robot may pick it."""
    c.info['graspable'] = True
    c.info['grasp_note'] = 'handled by its edges with a plate tool (assumption: wider than the Franka hand)'


def _tlc_info(plate):
    return plate.info.setdefault('tlc', {'tracks': {}, 'developed': None, 'log': []})


def _tlc_ids(world):
    """{world substance id: TLC library id} by CAS number (the scanner runtime's library, Xu et al. Rf + NIST UV)."""
    cache = getattr(world, '_tlc_ids', None)
    if cache is not None:
        return cache
    out = {}
    inst = world.backend.instruments.get(TLC)
    if inst is not None:
        by_cas = {}
        for k, r in inst.host.host.templates.items():
            for c in [r.get('cas')] + list(r.get('other_cas') or []):
                if c:
                    by_cas.setdefault(c, k)
        for sid in S.table():
            try:
                c = (S.props(sid) or {}).get('cas')
            except KeyError:
                c = None
            if c and c in by_cas:
                out[sid] = by_cas[c]
    world._tlc_ids = out
    return out


def _stays_on_layer(sid, T):
    if S.ledger_phase(sid, T) == 'solid':
        return True
    try:
        bp = S.boiling_point(sid)
    except KeyError:
        return True
    return bp is None or bp > TLC_STAYS_BP_K


def tlc_spot(world, robot, verb, pos, opts):
    """chemlab robot spot SOURCE PLATE --track N --volume V: a band of V from the open SOURCE on track N of the plate."""
    from .robot import _volume
    if len(pos) != 2 or not opts.get('track') or not opts.get('volume'):
        raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot spot SOURCE PLATE --track N --volume V (e.g. --track 1 --volume 2uL); the '
                                          'source open, both at the robot\'s station, the plate not developed yet.')
    src, plate = world.container(pos[0]), world.container(pos[1])
    if plate.type_id not in TLC_PLATE_TYPES:
        raise WorldError('NOT_A_PLATE', '%s is not an HPTLC plate.' % plate.id, 'spot onto a plate from the tlc_shelf (hptlc_plate_*).')
    if plate.location.get('instrument'):
        raise WorldError('NO_ACCESS', '%s is in %s.' % (plate.id, plate.location['instrument']), 'take the plate out first.')
    info = _tlc_info(plate)
    tlc_plate_handling(plate)
    if info['developed']:
        raise WorldError('DEVELOPED', '%s has been developed already: bands go on before development.' % plate.id, 'use a new plate.')
    try:
        n = int(opts['track'])
    except ValueError:
        n = 0
    if not 1 <= n <= TLC_TRACKS:
        raise WorldError('BAD_TRACK', 'tracks 1-%d (x = 15, 25, ... 85 mm from the left edge).' % TLC_TRACKS)
    want = _volume(opts['volume'])
    if not TLC_SPOT_RANGE_M3[0] - 1e-15 <= want <= TLC_SPOT_RANGE_M3[1] + 1e-15:
        raise WorldError('SPOT_RANGE', 'the micro-capillaries take 0.5-5 uL; asked %g uL.' % round(want * 1e9, 4),
                         'apply several bands of at most 5 uL on different tracks, or dilute / concentrate the solution.')
    robot._here(src, 'spot')
    robot._here(plate, 'spot')
    robot._vessel(src, 'spot')
    robot._open(src)
    robot._reach(src, 'pipette')
    delivered = want * (1.0 + world.rng.gauss(0.0, TLC_SPOT_REL_SD))
    if src.liquid_volume_phase_m3() < delivered:
        raise WorldError('NOT_ENOUGH_LIQUID', '%s holds no liquid to draw %g uL from.' % (src.id, round(want * 1e9, 3)))
    parcel = robot._take_liquid(src, delivered)
    band = info['tracks'].setdefault(str(n), {})
    gone = {}
    for sid, kg in parcel.items():
        if _stays_on_layer(sid, plate.temperature_K):
            plate.add(sid, kg)
            band[sid] = band.get(sid, 0.0) + kg
        else:
            gone[sid] = kg
            plate.vented_kg[sid] = plate.vented_kg.get(sid, 0.0) + kg
    info['log'].append({'t': world.backend.now(), 'track': n, 'source': src.id, 'volume_m3': delivered, 'kg': dict(parcel)})
    robot._spend(TLC_SPOT_S, verb, {'from': src.id, 'to': plate.id, 'track': n, 'volume_m3': want, 'delivered_kg': parcel, 'evaporated_kg': gone})
    plate.label = 'HPTLC plate with sample bands (tracks %s)' % ', '.join(sorted(info['tracks'], key=int))
    return 'applied %g uL of %s as an 8 mm band on track %d of %s (x = %d mm, 8 mm above the lower edge); the solvent evaporated' % (
        round(want * 1e9, 3), src.id, n, plate.id, round(tlc_track_x(n) * 1000))


def tlc_develop(world, robot, verb, pos, opts):
    """chemlab robot develop PLATE --in CHAMBER [--front 70mm]: ascending development in the closed twin trough chamber."""
    from .robot import _volume
    if len(pos) != 1 or not opts.get('in'):
        raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot develop PLATE --in CHAMBER [--front 70mm] (front from the lower edge, '
                                          'default 70 mm); the chamber holds the mobile phase and has its lid on.')
    plate, ch = world.container(pos[0]), world.container(opts['in'])
    if plate.type_id not in TLC_PLATE_TYPES:
        raise WorldError('NOT_A_PLATE', '%s is not an HPTLC plate.' % plate.id)
    if ch.type_id not in TLC_CHAMBER_TYPES:
        raise WorldError('NOT_A_CHAMBER', '%s is not a TLC developing chamber.' % ch.id, 'use the twin trough chamber (tlc_chamber_1).')
    info = _tlc_info(plate)
    if info['developed']:
        raise WorldError('DEVELOPED', '%s has been developed already.' % plate.id)
    if plate.location.get('instrument') or ch.location.get('instrument'):
        raise WorldError('NO_ACCESS', 'develop on the bench, not inside an instrument.')
    robot._here(plate, 'develop')
    robot._here(ch, 'develop')
    if not (ch.closure and ch.cap == 'on'):
        raise WorldError('CHAMBER_OPEN', '%s is open: develop in the closed chamber (lid on, vapour saturated; CAMAG twin trough '
                         'chamber).' % ch.id, '`chemlab robot recap %s` after pouring the mobile phase.' % ch.id)
    front = _volume_len(opts.get('front') or '70mm')
    if not TLC_FRONT_RANGE_M[0] - 1e-12 <= front <= TLC_FRONT_RANGE_M[1] + 1e-12:
        raise WorldError('FRONT_RANGE', 'the front can be 30-90 mm from the lower edge of the 10 cm plate.')
    liq = _liquid(ch)
    vol = _volume_m3(liq)
    if vol < TLC_MIN_PHASE_M3:
        raise WorldError('TOO_LITTLE_MOBILE_PHASE', '%s holds %.1f mL: too little to develop a 10 x 10 cm plate (about 5 mL in one '
                         'trough).' % (ch.id, vol * 1e6), 'pour about 5 mL of the mobile phase into the chamber.')
    lw = (world.type_info(ch.type_id).get('interior') or {}).get('size_m') or [0.109, 0.0225]
    depth = vol / (lw[0] * lw[1])
    if depth >= TLC_APPLICATION_Y_M - 0.002:
        raise WorldError('BANDS_SUBMERGED', 'the mobile phase in %s stands %.0f mm deep: it would dissolve the bands on the application '
                         'line (8 mm).' % (ch.id, depth * 1000), 'pour off mobile phase until it is a few millimetres deep (about 5 mL).')
    vols = {sid: kg / (S.density(sid) or 1000.0) for sid, kg in liq.items()}
    fr = {sid: v / vol for sid, v in vols.items()}
    other = sorted(s for s, f in fr.items() if f > 0.005 and s not in TLC_SOLVENTS)
    used = {s for s, f in fr.items() if f > 0.005}
    if other or not any(used <= set(fam) for fam in TLC_FAMILIES):
        raise WorldError('NOT_MODELLED', 'this lab models development in hexane / ethyl acetate, dichloromethane / methanol or hexane / '
                         'diethyl ether only (the Rf library of the scanner); the chamber holds %s.' % ', '.join(NW.said(sorted(used))),
                         'make the mobile phase from one of these pairs.')
    phase = {s: (fr.get(s, 0.0) if s in used else 0.0) for s in TLC_SOLVENTS}
    tot = sum(phase.values())
    phase = {s: v / tot for s, v in phase.items()}
    t_dev = TLC_DEV_70MM_S * (front / 0.070) ** 2
    taken = robot._take_liquid(ch, TLC_LAYER_UPTAKE_M3)
    for sid, kg in taken.items():
        ch.vented_kg[sid] = ch.vented_kg.get(sid, 0.0) + kg
    info['developed'] = {'mobile_phase': phase, 'front_y_m': front, 'application_y_m': TLC_APPLICATION_Y_M, 'chamber': ch.id,
                         't': world.backend.now(), 'layer_uptake_kg': taken}
    robot._spend(t_dev + TLC_DRY_S, verb, {'plate': plate.id, 'chamber': ch.id, 'front_m': front, 'mobile_phase': phase, 'took_s': t_dev})
    robot._hood_rule(ch, 'develop')
    plate.label = 'developed HPTLC plate (front %d mm), dried' % round(front * 1000)
    return 'developed %s in %s to a front of %d mm from the lower edge (%s) in %d min, then dried in air' % (
        plate.id, ch.id, round(front * 1000), NW.said(
            ' / '.join('%s %.0f %%' % (s.replace('_', ' '), 100 * v) for s, v in phase.items() if v > 0) + ', v/v', 'the liquid in the chamber'),
        round(t_dev / 60))


def _volume_len(text):
    from ..compile.units import parse
    try:
        return float(parse(str(text), 'length'))
    except Exception as exc:                                                    # noqa: BLE001
        raise WorldError('BAD_LENGTH', 'front %r: %s' % (text, getattr(exc, 'message', exc)), 'e.g. --front 70mm.')


class CamagTLCBridge(Bridge):
    """CAMAG TLC Scanner 4: the developed HPTLC plate of the lab (bands applied with ``robot spot``, developed with ``robot develop``)
    goes onto the stage; the placement registers it with the runtime (evaluator ``plate.register``: the plate's tracks and the
    amount of every library compound on each band, the mobile phase and the front the development reached; the runtime places the
    bands by the measured Rf of its library, Xu et al., and measures their absorbance with NIST UV curves) and puts it on the stage
    (operator ``plate.place``: door fully open, stage at the load position).  Compounds without an Rf record are left out (noted).
    The default lab's own plate leaves the stage when the first world plate comes."""
    slots = {'stage': {'fits': ('hptlc_plate_10x10',),
                       'about': 'scanner stage: one developed 10 x 10 cm HPTLC plate; door fully open and the stage at the load position to put '
                                'it on or take it off'}}
    PASSIVE_SLOTS = ('stage',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.plates = {}            # plate id (runtime) -> {'container', 'tracks', 'left_out'}
        if TLC_SHELF in world.places:
            for k, (pos, tid, pre) in enumerate([('P%d' % i, TLC_PLATE_TYPES[0], 'hptlc_plate_%d' % i) for i in range(1, 5)] +
                                                [('K1', TLC_CHAMBER_TYPES[0], 'tlc_chamber_1')]):
                loc = {'place': TLC_SHELF, 'position': pos}
                if tid in world.catalog() and pre not in world.containers and world.occupant(loc) is None:
                    c = world.new_container(pre, tid, loc, label='clean %s' % (world.catalog()[tid].get('name_en') or tid),
                                            cap='on' if tid in TLC_CHAMBER_TYPES else None)
                    if tid in TLC_PLATE_TYPES:
                        tlc_plate_handling(c)
        self._clear_fixture()       # envfix 12-03d: when the world is built

    def _rt(self):
        return self.host                 # flushed: the queued clock steps first

    def _fixture(self):
        """True when the runtime has a plate on its stage that no world plate stands for: the default lab's set-up plate
        (default_world 'standard': plate.register with the contract example, then plate.place); a world plate's id is in
        ``plates``."""
        rt = self._rt()
        return rt.plate_location == 'stage' and (rt.plate or {}).get('plate_id') not in self.plates

    def _clear_fixture(self):
        """envfix 12-03d: with a material world the stage starts as the world shows it - empty.  The default
        lab's set-up plate had no plate in the world: `chemlab robot look` showed the stage free while `status` said 'sample
        loaded', and `run` scanned it and returned its bands with no plate ever put on.  The runtime's plate.remove needs the
        door fully open and the stage at the load position, which take lab time to reach (the set-up waits 2 s + 15 s for them
        and 15 s + 5 s to close up again), and the world is built with the clock standing: so the plate leaves the stage here
        with the runtime's own book-keeping (what plate.remove does: location 'removed', its mass to the removed ledger); door
        and stage stay as the set-up left them (closed, home)."""
        rt = self._rt()
        if not self._fixture() or self.holding('stage') or rt.phase == 'running':
            return
        was = (rt.plate or {}).get('plate_id')
        rt._removed_kg += rt._plate_mass()
        rt.plate_location = 'removed'
        rt.revision += 1
        touch = getattr(self.world.backend, '_touch', None)
        if callable(touch):
            touch(self.iid)                         # a reading kept from before is stale (Bridge.reading_key)
        # (no journal mark: nothing a checker reads a vessel at)
        self.notes.append({'fixture_removed': was, 't': self.world.backend.now()})
        self.fixtures_out = True                    # the set-up's plate records are not in the instrument (generic.inventory_items)

    def _no_plate(self):
        """(message, fix) while no world plate is on the stage for the scanner to read; None: one is."""
        if self._rt().plate_location == 'stage' and not self._fixture():
            return None
        look = 'see `chemlab robot look %s`.' % self.iid
        held = self.holding('stage')
        if not held:
            return 'the stage of %s is empty: no plate is on it.' % self.iid, look
        last = next((n for n in reversed(self.notes) if n.get('container') == held[0].id and 'registered' in n), None) or {}
        return '%s lies on the stage of %s, but the scanner did not take it as its plate%s.' % (
            held[0].id, self.iid, ' (%s)' % NW.why(last['error']) if last.get('error') else ''), look

    def requirement_detail(self, slot):
        """envfix 12-03d: `run` with plate.loaded false - what the world lacks ((message, fix); None: the mapping's own text)."""
        return self._no_plate() if slot == 'plate.loaded' else None

    def run_detail(self, args):
        """envfix 12-03d: `run` on a set-up plate still in the runtime (a state saved before the removal above)."""
        return self._no_plate() if self._fixture() else None

    def before_invoke(self, cap, args):
        """envfix 12-03d: a scan reads the plate lying on the stage.  With no world plate on it nothing is scanned: not a set-up
        plate still in the runtime (a state saved before the removal), and the instrument's own call says what is missing."""
        if cap in ('scan.start', 'spectrum.start'):
            said = self._no_plate()
            if said:
                raise WorldError('NO_PLATE', said[0], said[1])

    def _load_ready(self, what):
        rt = self._rt()
        import sys as _sys
        mod = _sys.modules[type(rt).__module__]
        if rt.door_pos < mod.DOOR_OPEN_M - 1e-9 or not rt.door_target:
            raise WorldError('DOOR_CLOSED', 'the door of %s is not fully open: %s.' % (self.iid, what),
                             '`chemlab run %s open door` and wait until it is open.' % self.iid)
        if not (abs(rt.stage[1] - mod.LOAD_Y) < 1e-6 and abs(rt.stage[0]) < 1e-6) or rt._moving():
            raise WorldError('STAGE_NOT_AT_LOAD', 'the stage of %s is not at the load position: %s.' % (self.iid, what),
                             'bring it out: `chemlab call %s stage.load` (door open, power on).' % self.iid)
        if rt.phase == 'running':
            raise WorldError('RUNNING', '%s is scanning.' % self.iid, 'wait for the scan (`chemlab run %s wait`).' % self.iid)

    def check_place(self, c, slot):
        if c.type_id not in TLC_PLATE_TYPES:
            raise WorldError('DOES_NOT_FIT', '%s:%s takes a 10 x 10 cm HPTLC plate, not %s.' % (self.iid, slot, c.info.get('name')))
        if not _tlc_info(c)['developed']:
            raise WorldError('NOT_DEVELOPED', '%s has not been developed: this lab scans developed plates (the bands sit where their Rf in '
                             'the development puts them).' % c.id, 'apply the bands (`chemlab robot spot`) and develop the plate '
                             '(`chemlab robot develop`) first.')
        self._load_ready('the plate cannot go on')

    def check_remove(self, c, slot):
        self._load_ready('the plate cannot be taken off')

    def on_place(self, c, slot):
        rt = self._rt()
        if rt.plate_location == 'stage':
            old = (rt.plate or {}).get('plate_id')
            r = self.ev_invoke('plate.remove', {'recipient_id': 'lab'})
            self.note(set_up_plate_removed=old, status=r.get('status'), error=(r.get('error') or {}).get('code'))
        info = _tlc_info(c)
        dev = info['developed']
        ids = _tlc_ids(self.world)
        tracks, left, heavy = [], set(), set()
        for n in sorted(info['tracks'], key=int):
            spots = []
            for sid, kg in sorted(info['tracks'][n].items()):
                tid = ids.get(sid)
                if tid is None:
                    left.add(sid)
                elif kg > 1e-6:
                    heavy.add(sid)
                elif kg >= 1e-12:
                    spots.append({'substance_id': tid, 'amount_kg': kg})
            tracks.append({'track_x_m': tlc_track_x(int(n)), 'band_length_m': TLC_BAND_M, 'spots': spots[:12]})
        if not tracks:
            tracks = [{'track_x_m': tlc_track_x(1), 'band_length_m': TLC_BAND_M, 'spots': []}]
        sid = self.sample_id(c)
        plate = {'plate_id': sid, 'width_m': TLC_PLATE_M, 'height_m': TLC_PLATE_M, 'layer': 'silica_gel_60_f254',
                 'mobile_phase': dev['mobile_phase'], 'application_y_m': dev['application_y_m'], 'front_y_m': dev['front_y_m'],
                 'tracks': tracks, 'derivatized': False}
        r = self.ev_invoke('plate.register', plate)
        ok = r.get('status') == 'succeeded'
        r2 = self.ev_invoke('plate.place', {}) if ok else {}
        ok = ok and r2.get('status') == 'succeeded'
        self.registered(c, sid if ok else None)
        self.plates[sid] = {'container': c.id, 'tracks': tracks, 'left_out': sorted(left), 'overloaded': sorted(heavy)}
        self.note(container=c.id, registered=sid if ok else None, plate=plate, left_out=sorted(left), overloaded=sorted(heavy),
                  error=(r.get('error') or r2.get('error') or {}).get('code'))
        msg = '%s is on the stage of the TLC scanner: tracks %s at x = %s mm, application line 8 mm, front %d mm' % (
            c.id, ', '.join(sorted(info['tracks'], key=int)) or '(none)',
            ', '.join(str(round(tlc_track_x(int(n)) * 1000)) for n in sorted(info['tracks'], key=int)), round(dev['front_y_m'] * 1000))
        if left:
            msg += ' (a compound on the plate has no record in the scanner\'s Rf library and is not seen)'
        if heavy:
            msg += ' (a band holds more than 1 mg of one compound: overloaded, left out - apply less)'
        return msg if ok else msg + ' - but the scanner refused the plate (%s)' % ((r.get('error') or r2.get('error') or {}).get('code'))

    def on_remove(self, c, slot):
        if self._rt().plate_location == 'stage':
            r = self.ev_invoke('plate.remove', {'recipient_id': 'robot'})
            self.note(container=c.id, removed=self.current.get(c.id), status=r.get('status'), error=(r.get('error') or {}).get('code'))

    def look_extra(self):
        rt = self._rt()
        return ['plates: bands on tracks 1-8 at x = 15, 25, ... 85 mm, application line 8 mm (robot spot); developed in the twin trough '
                'chamber (robot develop) - the scan method takes the same track positions and the front',
                'to put a plate on or take it off: door fully open (`chemlab run %s open door`), stage at load (`chemlab call %s '
                'stage.load`); now door %s, stage %s' % (self.iid, self.iid, 'open' if rt.door_target else 'closed',
                                                         'at load' if abs(rt.stage[1] + 0.185) < 1e-6 else 'inside')]


register_robot_verbs({'spot': tlc_spot, 'develop': tlc_develop},
                     help_lines=('  spot SOURCE PLATE --track N --volume V   apply V (0.5-5 uL) of the open SOURCE as an 8 mm band on track N '
                                 '(1-8) of an HPTLC plate',
                                 '  develop PLATE --in CHAMBER [--front 70mm]   develop the spotted plate in the closed twin trough chamber '
                                 '(mobile phase in it) and dry it'))

BRIDGES.update({HPLC: HPLC1260Bridge, IC: IntegrionBridge, HS: HS8697Bridge, CE: PA800Bridge, SFC: SFC1260Bridge,
                IMS: FlavourSpecBridge, GC7890: GC7890BBridge, ATOMX: AtomxBridge, TLC: CamagTLCBridge})
