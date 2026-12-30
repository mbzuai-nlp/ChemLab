"""Polymer instruments in the material world: the Agilent 1290 Infinity II GPC/SEC, the
Wyatt Eclipse AF4, the Sartorius Vivaflow 200 tangential-flow ultrafiltration cassette, the ZwickRoell Mflow melt flow indexer and
the Frontier EGA/PY-3030D pyrolyzer.  The polymer data and models are in world/polymer.py (every value cited there).

* GPC1290Bridge (agilent_1290infinity): a 2 mL vial in the multisampler drawer (slot ``vial``; the drawer must be open, the
  runtime's own rule for sample.load / sample.unload: drawer.position_m >= 0.15 m) becomes the runtime's sample: the polymer grades
  dissolved in it are registered with the runtime as world solutes (trusted host method register_world_solute, 1.0.1: the
  log-normal mass distribution with Mp = sqrt(Mn Mw), D = Mw / Mn) and loaded with their concentrations and the vial's solvent
  (the runtime refuses a solvent that is not the selected column's, SAMPLE_COMPATIBILITY, and a polymer family the column is not
  calibrated for).  The sample the default set-up loaded (the previous user's PS mix, no world container) is unloaded by the lab
  operator when a vial is set in.  Every injection (acquisition.start) takes the method's injection volume out of the vial's liquid
  (it goes through the column to waste).  The bridge notes every run start, calibration and molar-mass analysis the agent makes
  (the measurement record of the checkers).
* VivaflowBridge (sartorius_vivaflow200): the sample reservoir (slot ``reservoir``: an open bottle / beaker of 0.5-2.5 L feed - the
  runtime's feed range, Vivaflow 200 recommended throughput up to 2,500 mL, manual SLU6097 p.29), the permeate vessel (``permeate``)
  and, for diafiltration, the exchange buffer vessel (``buffer``, water: the plant's buffer line is set up for water).  Connecting a
  reservoir replaces the previous user's feed (the trusted host's unload_sample, 1.0.1).  The feed is primed (the runtime's
  sample.configure) once a reservoir and a permeate vessel are connected and the agent has set a method in this lab: its dissolved
  polymer grades become world solutes (register_world_solute: osmotic molar mass = Mn, sieving molar mass = the globular-protein
  equivalent of the grade's hydrodynamic radius, polymer.sieving_mass), its small solutes the freely permeating osmolarity.  While the
  pump runs every step moves what the runtime says left through the membrane: the permeate volume of the reservoir's small-molecule
  liquid (water, salts: sieving 1) plus each polymer's permeate mass into the permeate vessel, the buffer used from the buffer vessel
  into the reservoir, and the polymer the membrane adsorbs out of the ledger (noted).  When the run ends the lab operator pumps the
  residual retentate back into the reservoir (manual 5.3 p.22); the non-recoverable hold-up of a Vivaflow 200 (< 1 mL, manual p.26)
  stays in the cassette: HOLDUP_LOSS_M3 = 1 mL of retentate is booked as lost (upper bound).  Refused (manual): a capped reservoir
  (the feed and retentate tubes go into it), a feed outside 0.5-2.5 L, a liquid that is not mainly water or holds a solvent the
  chemical-compatibility table rules out for the PES/acrylic cassette (8.5.2, p.32-33: acetone, ethyl acetate, toluene, aromatic and
  chlorinated hydrocarbons, isopropanol 70 %, pyridine, NaOH 0.1-1 M: "not recommended"), and moving the vessels while the pump runs.
* MflowBridge (zwick_mflow): a weighing boat / small beaker with polymer pellets set at the filling funnel (slot ``funnel``) is the
  next charge.  The lab operator first clears the barrel (withdraws the piston, removes the previous charge and the cut extrudate:
  the runtime's evaluator piston.withdraw / sample.remove / collection.clear), pours the pellets in (sample.load with the grade's
  own ISO 1133 reference record - polymer.GRADES mflow_reference - and the host priors the default lab uses for the Ultradur grades),
  puts on the test weight of the method (weight.configure) and inserts the piston (piston.insert); the piston moves at the runtime's
  manual speed, so charging takes about a minute of lab time.  The pellets leave the ledger into the barrel (noted; what is
  extruded and cut stays in the instrument's own ledger).  Refused: the barrel not at its set point (ISO 1133-1: the charge goes into
  the barrel at test temperature) or below the grade's melting point, a test running, a boat with no melt-flow grade or several
  grades, a capped container.
* AF4Bridge (wyatt_eclipseaf4): a 2 mL vial in the autosampler position (slot ``vial``; the Eclipse is fed by an HPLC autosampler, a
  host module of the runtime) becomes a sample the lab provides (trusted host provide_world_sample, 1.0.1, blind like the evaluator's
  samples): each dissolved polymer grade is a world template (register_world_template: R_h of the grade at its Mw from polymer.rh -
  PEO/PEG: the Armstrong 2004 fit; PS / PMMA: Mark-Houwink + Einstein - the spread of ln R_h = nu sqrt(ln D) with nu the size exponent,
  the detector response class of the library: 'peo' for PEG, 'polystyrene_organic' for PS).  The agent loads it by the id the reply
  names (`chemlab run wyatt_eclipseaf4 load ID --volume 20uL`); the loop volume is drawn from the vial when it loads.
* PyrolyzerBridge (frontier_egapy): a Frontier Eco-Cup SF (labware.frontier_ecocup_sf_50ul; eight clean cups on polymer_tray Y1-Y8)
  with a little polymer (manual v1.29 p.5-8: "usually 0.1 mg or less") hung on the sampler (slot ``sampler``: standby position
  above the furnace, the sampler up, no cup dropped; the cup cold - the runtime's own sample.load rule) becomes the runtime's sample:
  one channel per polymer of world/polymer.pyrolysis_table (kinetics, product mass fractions and residue, each cited there; PMMA is
  registered with the runtime first - register_world_polymer, 1.0.1); the previous user's cup is taken off first.  The bridge drives
  the runtime's gc.ready from the GC that hosts the pyrolyzer (the remote cable, manual sec. 3.5.3) and hands the pyrolyzate over to
  it when the pyrolysis stage ends: the runtime's generated products (ledger.read) mapped to the GC library (polymer.gc_id; products
  without a fingerprint give no peak) are injected through the GC's host entry and its run starts as on the remote START (manual
  4.3.1 step 7).  Taking the cup off (cold, sampler up) gives the cup back with the unreacted polymer and the residue (booked as
  graphite, the world's carbonaceous solid).
  the Double-Shot sampler is a part of its own (egapy_sampler), as in the manual: the cup on
  its stick is fixed to the sampler while the sampler is OFF the pyrolyzer, then the sampler is attached (pdf p.37 [4-8] step 5, p.51
  [5-2] STEP3, p.54 [5-5] Fig. 5.7); its place off the pyrolyzer is the Double-Shot sampler stand (standard accessory, pdf p.16 [2-2]).
  Slots: ``sampler_base`` (the sampler's seat on the pyrolyzer, where it is at the start), ``stand`` (the sampler on its stand),
  ``sampler`` (the cup on the sampler's stick end, wherever the sampler is).  A cup goes on / comes off only while the sampler is off
  the pyrolyzer (on the pyrolyzer the stick end is inside the sampler base); the sampler set onto the pyrolyzer with a cup loads the
  runtime's sample (what the cup's place did before); the sampler comes off only with no run going, the sampler up and the cup cold
  (the rule the cup had), and the cup's unreacted polymer and residue are booked then; a start with the sampler off is refused.
"""
import math

from . import layout as L
from . import polymer as P
from . import substances as S
from . import written as NW
from .bridges import BRIDGES, Bridge, _need_open, _num
from .ledger import Container
from .world import WorldError

GPC = 'agilent_1290infinity'
DRAWER_OPEN_M = 0.15            # the 1290 runtime's sample.load / sample.unload rule (drawer.position_m >= 0.15 m)
SOLVENT_NAMES = {'tetrahydrofuran': 'THF', 'water': 'water', 'toluene': 'toluene', 'chloroform': 'chloroform', 'dmf': 'DMF'}
GPC_FAMILIES = ('ps', 'pmma', 'peg_peo')


def _liquid_volume_m3(liquid):
    return sum(m / (S.density(sid) or 1000.0) for sid, m in liquid.items())


class GPC1290Bridge(Bridge):
    slots = {'vial': {'fits': ('vial',), 'about': 'sample position in the multisampler drawer: a 2 mL screw vial (Agilent 5182-0715) '
                                                  'with the polymer dissolved in the column eluent; open the drawer first (`chemlab run '
                                                  'agilent_1290infinity open drawer`), close it before a run; every injection draws the '
                                                  "method's injection volume from the vial"}}
    PASSIVE_SLOTS = ('vial',)       # a vial standing in the drawer needs no fine clock (the injections are booked at acquisition.start)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._clear_fixture()       # envfix 12-03d: when the world is built

    def _state(self):
        return self.ev('drawer.position_m', 'acquisition.phase', 'sample.loaded', 'sample.identity')

    def _fixture(self):
        """True when the runtime holds a sample no world vial stands for: the default lab's set-up sample (default_world
        'standard': sample.load with the contract example, 'PS_mix'); a world vial's sample is the one registered for a vial
        standing in the drawer (``current``)."""
        return bool(self._state().get('sample.loaded')) and not any(self.current.get(c.id) for c in self.holding('vial'))

    def _clear_fixture(self):
        """envfix 12-03d: with a material world the sample position in the drawer starts as the world shows it -
        empty.  The default lab's set-up sample had no vial in the world: `chemlab robot look` showed the position free while
        `status` said 'sample loaded', and `run` injected it and returned its peaks with no vial ever set in.  The set-up's own
        steps are used: drawer out, sample out, drawer as it was."""
        st = self._state()
        if not self._fixture() or st.get('acquisition.phase') == 'running':
            return
        from ..labbackend import OPERATOR
        was = _num(st.get('drawer.position_m')) or 0.0
        if was < DRAWER_OPEN_M:
            self.world.backend._invoke_raw(self.inst, OPERATOR, 'drawer.set', {'position_m': 0.2}, self.request_id('drawer'))
        r = self.ev_invoke('sample.unload', {})
        if was < DRAWER_OPEN_M:
            self.world.backend._invoke_raw(self.inst, OPERATOR, 'drawer.set', {'position_m': was}, self.request_id('drawer'))
        # (no journal mark: nothing a checker reads a vessel at)
        self.notes.append({'fixture_removed': r.get('status') == 'succeeded', 'error': (r.get('error') or {}).get('code'),
                           't': self.world.backend.now()})
        if r.get('status') == 'succeeded':
            self.fixtures_out = True                # the set-up's sample record is not in the instrument (generic.inventory_items)

    def _no_sample(self):
        """(message, fix) while the autosampler has no sample of a world vial to inject; None: it has one."""
        if self._state().get('sample.loaded') and not self._fixture():
            return None
        look = 'see `chemlab robot look %s`.' % self.iid
        held = self.holding('vial')
        if not held:
            return 'the sample position in the drawer of %s is empty: no vial is in it.' % self.iid, look
        c = held[0]
        last = next((n for n in reversed(self.notes) if n.get('container') == c.id and 'registered' in n), None) or {}
        why = 'there is no solution in it' if last.get('why') == 'no liquid' else \
            'the autosampler did not take it (%s)' % last['refused'] if last.get('refused') else 'nothing in it gives a polymer peak on this GPC'
        return '%s stands in the drawer of %s, but the autosampler has no sample to inject from it: %s.' % (c.id, self.iid, why), look

    def requirement_detail(self, slot):
        """envfix 12-03d: `run` with sample.loaded false - what the world lacks ((message, fix); None: the mapping's own text)."""
        return self._no_sample() if slot == 'sample.loaded' else None

    def run_detail(self, args):
        """envfix 12-03d: `run` on a set-up sample still in the runtime (a state saved before the removal above)."""
        return self._no_sample() if self._fixture() else None

    def _drawer_open(self):
        return (_num(self._state().get('drawer.position_m')) or 0.0) >= DRAWER_OPEN_M - 1e-12

    def _need_drawer(self, what):
        st = self._state()
        if st.get('acquisition.phase') == 'running':
            raise WorldError('RUNNING', '%s is injecting / running a separation: %s now is not possible.' % (self.iid, what),
                             'wait for the run (`chemlab run %s wait`) or stop it.' % self.iid)
        if (_num(st.get('drawer.position_m')) or 0.0) < DRAWER_OPEN_M - 1e-12:
            raise WorldError('DRAWER_CLOSED', 'the sample drawer of %s is closed.' % self.iid,
                             'open it first: `chemlab run %s open drawer`.' % self.iid)

    def check_place(self, c, slot):
        if c.family != 'vial' or (c.capacity_m3 or 0.0) > 2.5e-6:
            raise WorldError('DOES_NOT_FIT', '%s:%s takes a 2 mL screw vial, not %s.' % (self.iid, slot, c.info.get('name')),
                             'pipette about 1-1.5 mL of the polymer solution into a clean vial_2ml_* first.')
        self._need_drawer('setting a vial in')

    def check_remove(self, c, slot):
        self._need_drawer('taking the vial out')

    def check_reach(self, c, slot, verb):
        self._need_drawer('%s at the vial' % verb)

    def check_uncap(self, c, slot):
        self._need_drawer('uncapping the vial')

    def _unload(self, why):
        if self._state().get('sample.loaded'):
            r = self.ev_invoke('sample.unload', {})
            self.note(unloaded=r.get('status'), why=why, returned_m3=(r.get('result') or {}).get('returned_m3'),
                      error=(r.get('error') or {}).get('code'))
            return r.get('status') == 'succeeded'
        return True

    def register(self, c):
        """The vial's dissolved polymer grades as the runtime's sample (reply text for the agent)."""
        liquid, solid, _ = c.phases()
        polys = {sid: kg for sid, kg in liquid.items() if P.is_polymer(sid)}
        undissolved = sorted(sid for sid in solid if P.is_polymer(sid))
        solvent_kg = {sid: kg for sid, kg in liquid.items() if not P.is_polymer(sid)}
        vol = _liquid_volume_m3(liquid)
        self._unload('a new vial is set in (the lab operator takes the previous sample out)')
        if not solvent_kg or vol <= 0:
            self.note(container=c.id, registered=None, why='no liquid')
            self.registered(c, None)
            return 'there is no solution in %s to inject' % c.id
        main = max(solvent_kg, key=solvent_kg.get)
        solvent = SOLVENT_NAMES.get(main, main)
        solutes, left_out = [], []
        for sid, kg in sorted(polys.items(), key=lambda kv: -kv[1]):
            g = P.grade(sid)
            if g['family'] not in GPC_FAMILIES or not g.get('mn') or not g.get('mw'):
                left_out.append(sid)
                continue
            mp, d = P.lognormal(g['mn'], g['mw'])
            self.host_call('register_world_solute', substance_id=sid, polymer_family=g['family'], mp_kg_mol=mp, dispersity=d,
                           evidence='chemlab world grade %s (Mn %.4g, Mw %.4g kg/mol): %s' % (sid, g['mn'], g['mw'], g['source'][:200]))
            solutes.append({'substance_id': sid, 'concentration_kg_m3': min(100.0, kg / vol)})
        if not solutes:
            self.note(container=c.id, registered=None, left_out=left_out, undissolved=undissolved)
            self.registered(c, None)
            extra = ' (%s is not dissolved)' % ', '.join(NW.said(undissolved, 'a solid in it')) if undissolved else ''
            return 'nothing in %s gives a polymer peak on this GPC%s; the vial stands in the drawer' % (c.id, extra)
        sample_id = self.sample_id(c)
        args = {'sample_id': sample_id, 'volume_m3': min(vol, 0.01), 'solvent': solvent, 'solutes': solutes}
        r = self.ev_invoke('sample.load', args)
        if r.get('status') != 'succeeded':
            code = (r.get('error') or {}).get('code')
            self.note(container=c.id, registered=None, refused=code, args=args)
            self.registered(c, None)
            if code == 'SAMPLE_COMPATIBILITY':
                return ('the vial stands in the drawer but cannot be injected: the selected column runs a different eluent or polymer '
                        'type than this sample (the vial holds a %s solution)' % NW.said(solvent, 'different'))
            return 'the vial stands in the drawer; the autosampler refused it (%s)' % code
        self.note(container=c.id, registered=sample_id, composition_kg={s['substance_id']: s['concentration_kg_m3'] * args['volume_m3']
                                                                       for s in solutes},
                  concentrations_kg_m3={s['substance_id']: s['concentration_kg_m3'] for s in solutes}, solvent=solvent,
                  volume_m3=args['volume_m3'], left_out=left_out, undissolved=undissolved,
                  truth={fam: {k: v for k, v in b.items() if k != 'grades'} for fam, b in P.blend(polys).items()})
        self.registered(c, sample_id)
        return 'the autosampler knows the vial as sample %s%s' % (sample_id, '' if NW.on() else ' (%s solution)' % solvent)

    def on_place(self, c, slot):
        return self.register(c)

    def on_fill(self, c, slot):
        return self.register(c)          # the vial gets a new sample id: the robot's reply tells the agent

    def on_remove(self, c, slot):
        if self.current.get(c.id):
            self._unload('the vial was taken out')
            self.current[c.id] = None

    # ---------------------------------------------------------------- the measurement record (evaluator)
    def _method(self):
        rt = self.host
        return dict(rt.method) if getattr(rt, 'method', None) else None

    def before_invoke(self, cap, args):
        if cap == 'acquisition.start':
            # envfix 12-03d: a run injects from the vial in the drawer.  With no world vial's sample nothing is injected: not a
            # set-up sample still in the runtime, and the instrument's own call says what is missing
            said = self._no_sample()
            if said:
                raise WorldError('NO_SAMPLE', said[0], said[1])
        if cap == 'molecular_weight.analyze':
            rt = self.host
            self._pending = {'op': rt.operation_id, 'phase': rt.phase, 'sample': (rt.sample or {}).get('sample_id'),
                             'calibration': dict(rt.calibration) if rt.calibration else None}

    def after_invoke(self, cap, args, response):
        ok = response.get('status') in ('succeeded', 'accepted')
        if cap == 'acquisition.start' and ok:
            m = self._method() or {}
            inj = float(m.get('injection_m3') or 0.0)
            vial = next(iter(self.holding('vial')), None)
            taken = {}
            if vial is not None and inj > 0:
                taken = vial.take_liquid(inj)
            rt = self.host
            self.note(run_started=(response.get('result') or {}).get('operation_id'), sample=(rt.sample or {}).get('sample_id'),
                      container=vial.id if vial is not None else None, method=m, injected_kg=taken)
        elif cap == 'calibration.fit' and ok:
            self.note(calibration=args.get('points'), basis=args.get('basis'), result=response.get('result'))
        elif cap == 'molecular_weight.analyze' and ok:
            pend = getattr(self, '_pending', {}) or {}
            run = next((n for n in reversed(self.notes) if n.get('run_started') == pend.get('op')), None)
            self.note(analyzed=pend.get('op'), sample=(run or {}).get('sample') or pend.get('sample'), container=(run or {}).get('container'),
                      run_phase=pend.get('phase'), calibration=pend.get('calibration'), result=response.get('result'))

    def runs(self):
        return [n for n in self.notes if 'run_started' in n]

    def analyses(self):
        return [n for n in self.notes if 'analyzed' in n]

    def calibrations(self):
        return [n for n in self.notes if 'calibration' in n and 'result' in n and 'analyzed' not in n]


BRIDGES.update({GPC: GPC1290Bridge})


# ======================================================================== Vivaflow 200 tangential-flow ultrafiltration
TFF = 'sartorius_vivaflow200'
FEED_RANGE_M3 = (0.0005, 0.0025)        # the runtime's sample.configure volume range (Vivaflow 200: 500-2,500 mL)
HOLDUP_LOSS_M3 = 1e-6                    # non-recoverable hold-up of a Vivaflow 200, "< 1 mL" (manual SLU6097 p.26): upper bound
TFF_NOT_COMPATIBLE = ('acetone', 'ethyl_acetate', 'toluene', 'benzene', 'xylene', 'dichloromethane', 'chloroform', 'propan_2_ol', 'pyridine',
                      'sodium_hydroxide', 'tetrahydrofuran', 'hexane')   # manual 8.5.2 p.32-33 ("NO"), THF / hexane as solvents of the same kind
SALT_IONS = {'sodium_chloride': 2, 'potassium_chloride': 2, 'sodium_sulfate': 3, 'potassium_bromide': 2, 'sodium_acetate': 2,
             'disodium_hydrogen_phosphate': 3, 'potassium_dihydrogen_phosphate': 2, 'sodium_dihydrogen_phosphate': 2}


class VivaflowBridge(Bridge):
    slots = {'reservoir': {'fits': None, 'about': 'sample reservoir: an open bottle or beaker with 0.5-2.5 L aqueous feed; the feed tube '
                                                   '(through the peristaltic pump) and the retentate tube go into it.  Set the method '
                                                   'after connecting it (`chemlab run sartorius_vivaflow200 method mode=concentrate '
                                                   'retentate=V ...`); the retentate stays in it'},
             'permeate': {'fits': None, 'about': 'permeate vessel: an open bottle or beaker that takes the filtrate (connect it before the '
                                                  'method / start)'},
             'buffer': {'fits': None, 'about': 'exchange buffer vessel for diafiltration (water; manual: 5x the sample volume)'}}
    PASSIVE_SLOTS = ('reservoir', 'permeate', 'buffer')      # vessels standing on the bench by the cassette: fine steps only while it runs

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.primed = None            # {'reservoir', 'permeate', 'buffer', 'sample_id', 'ids', 'last': {...}} of the world feed in the runtime
        self.method_set = False       # the agent set a method in this lab (the feed is primed only after that)
        self.lost = {}                # kg adsorbed on the membrane / left in the cassette hold-up (left the ledger)
        self._drain_fixture()

    def _fixture(self):
        """True when the runtime holds a feed no world vessel stands for: the default lab's set-up sample (default_world 'standard':
        sample.configure with the contract example, 1 L) with no reservoir connected; a world feed is the one this bridge primed."""
        return self.primed is None and self._slot('reservoir') is None and bool(self.ev('sample.configured').get('sample.configured'))

    def _drain_fixture(self):
        """envfix 12-03c: with a material world the circuit starts as the world shows it - no reservoir connected, no
        feed in it.  The default lab's set-up feed had no vessel in the world: `chemlab robot look` showed the three tube positions
        free while `status` said 'retentate: 1 L'; `start` filtered it and returned volumes with nothing ever connected, and the
        agent's own `method` was refused (METHOD_LOCKED) because of it.  The runtime's own entry is used (unload_sample: the operator
        drains the circuit), as on_place does when a reservoir is connected."""
        if not self._fixture() or self._running():
            return
        try:
            out = self.host_call('unload_sample')
            was, err = out.get('sample_id'), None
        except Exception as exc:                                               # noqa: BLE001 - the runtime's refusal: nothing changes
            was, err = None, str(exc)
        # (no journal mark: nothing a checker reads a vessel at)
        self.notes.append({'fixture_removed': was, 'error': err, 't': self.world.backend.now()})
        if was:
            self.fixtures_out = {was}                                       # not listed as in the instrument (generic.inventory_items)

    def _phase(self):
        return self.ev('cycle.phase').get('cycle.phase')

    def _running(self):
        return self._phase() == 'running'

    def check_place(self, c, slot):
        if self._running():
            raise WorldError('RUNNING', 'the pump of %s is running: stop it before changing the tubing.' % self.iid,
                             '`chemlab run %s stop`.' % self.iid)
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s is capped: the tubes of %s go into an open vessel.' % (c.id, self.iid),
                             '`chemlab robot uncap %s` first (put it down, uncap, pick it up again).' % c.id)
        if c.family not in ('reagent_bottle', 'open_vessel', 'solvent_bottle', 'erlenmeyer', 'beaker') and not c.type_id.startswith('labutopia.'):
            raise WorldError('DOES_NOT_FIT', '%s (%s) is not a vessel the tubing of %s can stand in.' % (c.id, c.info.get('name'), self.iid),
                             'use a laboratory bottle or a beaker.')
        if slot == 'reservoir':
            liquid, _, _ = c.phases()
            vol = _liquid_volume_m3(liquid)
            if not FEED_RANGE_M3[0] - 1e-9 <= vol <= FEED_RANGE_M3[1] + 1e-9:
                raise WorldError('FEED_VOLUME', '%s holds about %.0f mL: the Vivaflow 200 takes a feed of 500-2,500 mL.' % (c.id, vol * 1e6),
                                 'make up at least 500 mL (dilute with water) or use a smaller device.')
            self._compatible(c)

    def _compatible(self, c):
        liquid, _, _ = c.phases()
        tot = sum(liquid.values())
        bad = [sid for sid in TFF_NOT_COMPATIBLE if liquid.get(sid, 0.0) > 1e-3 * tot]
        if tot <= 0 or liquid.get('water', 0.0) < 0.5 * tot or bad:
            raise WorldError('NOT_COMPATIBLE', '%s is not an aqueous feed the PES cassette and acrylic housing of %s may take%s.' % (
                c.id, self.iid, (' (%s)' % ', '.join(bad)) if bad and not NW.on() else ''),
                'the manual\'s chemical-compatibility table (8.5.2) allows aqueous solutions only: no organic solvents, no NaOH.')

    def check_remove(self, c, slot):
        if self._running():
            raise WorldError('RUNNING', 'the pump of %s is running: stop it before taking the tubing out.' % self.iid,
                             '`chemlab run %s stop`.' % self.iid)

    def check_fill_from(self, c, slot, src):
        if self._running():
            raise WorldError('RUNNING', 'the pump of %s is running.' % self.iid, 'stop it before adding liquid.')
        if slot == 'buffer':
            liquid, _, _ = src.phases()
            if any(sid != 'water' for sid in liquid):
                raise WorldError('BUFFER_WATER_ONLY', 'the exchange buffer line of this set-up takes water only.',
                                 'fill the buffer vessel with water (deionised).')

    def _slot(self, name):
        return next(iter(self.holding(name)), None)

    def _unprime(self, why):
        """The operator drains the circuit (trusted host unload_sample) - the previous user's feed or ours."""
        try:
            out = self.host_call('unload_sample')
        except Exception as exc:                                               # noqa: BLE001 - running: nothing changes
            self.note(unload_refused=str(exc), why=why)
            return False
        self.note(unloaded=out.get('sample_id'), why=why, final=out)
        self.primed = None
        return True

    def on_place(self, c, slot):
        if slot == 'reservoir' and self.primed is None and self.ev('sample.configured').get('sample.configured'):
            self._unprime('a new reservoir is connected (the previous user\'s feed is drained)')
        msg = self._prime()
        return msg

    def on_remove(self, c, slot):
        if self.primed is not None and c.id in (self.primed.get('reservoir'), self.primed.get('permeate'), self.primed.get('buffer')):
            self._sync()
            self._recover()
            self._unprime('%s was disconnected' % c.id)

    def _prime(self):
        """Configure the runtime's sample from the reservoir when reservoir, permeate vessel and an agent method are there."""
        res, perm = self._slot('reservoir'), self._slot('permeate')
        if res is None:
            return 'connect the sample reservoir next'
        if perm is None:
            return 'connect a permeate vessel next'
        if not self.method_set:
            return 'now set the method (`chemlab run %s method ...`); the feed is primed when it is set' % self.iid
        if self.primed is not None:
            return 'the feed is primed'
        if self.ev('sample.configured').get('sample.configured'):
            if not self._unprime('re-priming the feed'):
                return 'the circuit cannot be drained now'
        liquid, solid, _ = res.phases()
        vol = _liquid_volume_m3(liquid)
        polys = {sid: kg for sid, kg in liquid.items() if P.is_polymer(sid) and P.grade(sid).get('mn')}
        solutes, ids = [], []
        for sid, kg in sorted(polys.items(), key=lambda kv: -kv[1])[:8]:
            g = P.grade(sid)
            sm = P.sieving_mass(sid)
            if sm is None:
                continue
            self.host_call('register_world_solute', substance_id=sid, osmotic_molar_mass_kg_mol=g['mn'], sieving_molar_mass_kg_mol=sm,
                           evidence='chemlab world grade %s: Mn %.4g kg/mol; sieved like a globular protein of %.4g kg/mol (polymer.sieving_mass)'
                                    % (sid, g['mn'], sm))
            solutes.append({'substance_id': sid, 'mass_kg': kg})
            ids.append(sid)
        if not solutes:
            self.note(prime=None, why='no polymer the cassette retains in %s' % res.id)
            return 'nothing in %s for the cassette to retain (no dissolved polymer): the feed is not primed' % res.id
        osm = sum(liquid.get(sid, 0.0) / S.molar_mass(sid) * n for sid, n in SALT_IONS.items() if sid in liquid) / vol
        sid_rt = self.sample_id(res)
        args = {'sample_id': sid_rt, 'volume_m3': min(max(vol, FEED_RANGE_M3[0]), FEED_RANGE_M3[1]), 'solutes': solutes,
                'freely_permeating_osmolarity_mol_m3': min(osm, 5000.0), 'unmodified_chain_monomer_model_confirmed': True}
        r = self.ev_invoke('sample.configure', args)
        if r.get('status') != 'succeeded':
            code = (r.get('error') or {}).get('code')
            self.note(prime=None, refused=code, args=args)
            return ('the feed could not be primed (%s): the method\'s target retentate must be below the feed volume and the polymer '
                    'concentration within the cassette\'s range' % code)
        buf = self._slot('buffer')
        self.primed = {'reservoir': res.id, 'permeate': perm.id, 'buffer': buf.id if buf is not None else None, 'sample_id': sid_rt,
                       'volume_m3': args['volume_m3'],
                       'ids': ids, 'last': {'permeate_m3': 0.0, 'buffer_m3': 0.0, 'perm': [0.0] * len(ids), 'ads': [0.0] * len(ids)},
                       'recovered': False}
        self.note(primed=sid_rt, reservoir=res.id, permeate=perm.id, composition_kg={s['substance_id']: s['mass_kg'] for s in solutes},
                  volume_m3=args['volume_m3'], osmolarity_mol_m3=args['freely_permeating_osmolarity_mol_m3'],
                  sieving_mass_kg_mol={sid: P.sieving_mass(sid) for sid in ids})
        return 'the feed in %s is primed (%.0f mL); start the pump with `chemlab run %s start`' % (res.id, vol * 1e6, self.iid)

    def after_invoke(self, cap, args, response):
        ok = response.get('status') in ('succeeded', 'accepted')
        if cap == 'method.configure' and ok:
            self.method_set = True
            self.note(method=args)
            self._prime()
        elif cap == 'acquisition.start' and ok:
            self.note(run_started=(response.get('result') or {}).get('operation_id'), primed=(self.primed or {}).get('sample_id'))
        elif cap == 'acquisition.stop' and ok:
            self._sync()

    def before_invoke(self, cap, args):
        if cap == 'method.configure' and self.primed is not None and not self._running():
            self._sync()
            self._unprime('the method is changed before the run (the lab drains and re-primes the feed)')
        if cap == 'acquisition.start' and self.primed is None and self._slot('reservoir') is None:
            # envfix 12-03c: a run filters the feed in the connected reservoir.  With no reservoir connected nothing is filtered: not a
            # set-up feed still in the runtime (the draining at the start refused, or a state saved before it), and the instrument's
            # own call says what is missing
            raise WorldError('NO_SAMPLE', 'no sample reservoir is connected to %s: there is no feed for it to filter.' % self.iid,
                             'see `chemlab robot look %s`.' % self.iid)

    # ---------------------------------------------------------------- moving matter while the pump runs
    def post_step(self, dt):
        if self.primed is not None:
            self._sync()

    def _sync(self):
        pr = self.primed
        if pr is None:
            return
        ev = self.ev('volume.permeate_m3', 'process.diavolumes', 'cycle.phase')
        vperm = _num(ev.get('volume.permeate_m3')) or 0.0
        res = self.world.containers.get(pr['reservoir'])
        perm = self.world.containers.get(pr['permeate'])
        if res is None or perm is None:
            return
        last = pr['last']
        dv = vperm - last['permeate_m3']
        if dv > 1e-12 or ev.get('cycle.phase') in ('succeeded', 'failed', 'cancelled'):
            prod = self.ev_invoke('product.read', {}).get('result') or {}
            ids = prod.get('substance_ids') or []
            pm = prod.get('permeate_masses_kg') or [0.0] * len(ids)
            am = prod.get('adsorbed_masses_kg') or [0.0] * len(ids)
            buffer_used = (_num(ev.get('process.diavolumes')) or 0.0) * pr['volume_m3']     # diavolumes = buffer used / feed volume
            # buffer into the reservoir first (constant-volume diafiltration)
            db = buffer_used - last['buffer_m3']
            if db > 1e-12:
                buf = self.world.containers.get(pr.get('buffer') or '') or self._slot('buffer')
                got = buf.take_liquid(db) if buf is not None else {}
                res.put(got)
                if buf is None or sum(got.values()) / 1000.0 < db * 0.99:
                    self.note(buffer_short=db, got_kg=got)
                last['buffer_m3'] = buffer_used
            if dv > 1e-12:
                liquid, _, _ = res.phases()
                small = {sid: kg for sid, kg in liquid.items() if not P.is_polymer(sid)}
                vsmall = _liquid_volume_m3(small)
                f = min(1.0, dv / vsmall) if vsmall > 0 else 0.0
                parcel = {sid: kg * f for sid, kg in small.items()}
                for i, sid in enumerate(ids):
                    k = pr['ids'].index(sid) if sid in pr['ids'] else None
                    if k is None:
                        continue
                    d_perm = max(0.0, pm[i] - last['perm'][k])
                    d_ads = max(0.0, am[i] - last['ads'][k])
                    last['perm'][k], last['ads'][k] = pm[i], am[i]
                    if d_perm > 0:
                        parcel[sid] = parcel.get(sid, 0.0) + min(d_perm, res.mass(sid))
                    if d_ads > 0:
                        got = res.take_mass(sid, d_ads)
                        for x, kg in got.items():
                            self.lost[x] = self.lost.get(x, 0.0) + kg
                for sid, kg in parcel.items():
                    res.add(sid, -min(kg, res.mass(sid)))
                room = (perm.info.get('brim_capacity_m3') or (perm.capacity_m3 or 0.0) * 1.15) - perm.fill_m3()
                vol = _liquid_volume_m3(parcel)
                if vol > room > -1:
                    keep = max(0.0, room) / vol if vol > 0 else 0.0
                    spilled = {sid: kg * (1 - keep) for sid, kg in parcel.items()}
                    parcel = {sid: kg * keep for sid, kg in parcel.items()}
                    self.world.event('spill', container=perm.id, verb='permeate', from_container=res.id, spilled_kg=spilled)
                    self.ev_invoke('acquisition.stop', {})
                    self.note(permeate_full=perm.id, spilled_kg=spilled)
                perm.put(parcel)
                last['permeate_m3'] = vperm
        if ev.get('cycle.phase') in ('succeeded', 'failed') and not pr.get('recovered'):
            self._recover()

    def _recover(self):
        """End of the run: the residual retentate is pumped back into the reservoir (manual 5.3); the non-recoverable hold-up stays."""
        pr = self.primed
        if pr is None or pr.get('recovered'):
            return
        pr['recovered'] = True
        res = self.world.containers.get(pr['reservoir'])
        if res is None:
            return
        got = res.take_liquid(HOLDUP_LOSS_M3)
        for sid, kg in got.items():
            self.lost[sid] = self.lost.get(sid, 0.0) + kg
        self.note(recovered=res.id, holdup_lost_kg=got, phase=self._phase())

    def environment(self, c, slot):
        return {'target_K': self.world.ambient_K, 'evaporation': 'bridge'} if slot == 'reservoir' and self._running() else \
            {'target_K': self.world.ambient_K}

    def active(self):
        return self._running()


BRIDGES.update({TFF: VivaflowBridge})


# ======================================================================== ZwickRoell Mflow melt flow indexer (ISO 1133)
MFLOW = 'zwick_mflow'
# host priors for the Ultradur PBT grades: those of the default lab's set-up charge (configs/all203.json zwick_mflow sample.load, the
# Mflow runtime's example for basf_ultradur_b6550; melt density, heat capacity, latent heat, power-law index, flow activation energy and
# history rate are explicit host assumptions of the runtime's model, not BASF data)
PBT_PRIORS = dict(bulk_density_kg_m3=800.0, melt_density_kg_m3=1110.0, specific_heat_j_kg_k=1900.0, melting_low_k=488.15, melting_high_k=498.15,
                  latent_heat_j_kg=48000.0, power_law_index=0.75, activation_energy_j_mol=50000.0, history_rate_per_s=5e-05)
BARREL_TEMP_TOL_K = 2.0         # assumption: the operator charges when the barrel display is within 2 K of the set point


class MflowBridge(Bridge):
    slots = {'funnel': {'fits': None, 'about': 'filling funnel on the barrel: set an open weighing boat or small beaker with the pellets '
                                              'here and the lab operator charges the barrel with all of them (clears the previous charge, '
                                              'pours, puts on the method\'s test weight, inserts the piston; about 1 min).  The barrel '
                                              'must be at its test temperature; the method\'s preheat time counts from the charging'}}
    PASSIVE_SLOTS = ('funnel',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.charging = None        # {'stage', 'container', 'grade', 'kg', 't'}
        self.charges = []           # what went into the barrel (evaluator)

    def _ev(self, *ids):
        return self.ev(*ids)

    def check_place(self, c, slot):
        _need_open(c, self.iid, 'pellets')
        st = self._ev('acquisition.phase', 'thermal.indicated_k', 'thermal.target_k', 'power.enabled')
        if st.get('acquisition.phase') == 'running' or self.charging is not None:
            raise WorldError('BUSY', '%s is testing or being charged.' % self.iid, 'wait until the test / charging has ended.')
        _, solid, _ = c.phases()
        grades = [sid for sid in solid if (P.grade(sid) or {}).get('mflow_reference')]
        if len(grades) != 1:
            raise WorldError('NO_CHARGE' if not grades else 'MIXED_CHARGE',
                             '%s holds %s: the charge must be pellets of one melt-flow grade.' % (c.id, 'no polymer pellets' if not grades else
                                                                                                   'several grades'),
                             'weigh the pellets of one lot into a clean boat.')
        g = P.grade(grades[0])
        T, Tset = _num(st.get('thermal.indicated_k')), _num(st.get('thermal.target_k')) or 0.0
        if not st.get('power.enabled') or T is None or abs(T - Tset) > BARREL_TEMP_TOL_K or Tset < g['melting_K']:
            raise WorldError('BARREL_NOT_READY', 'the barrel of %s is not at a test temperature for %s (display %s, set point %.1f C).' % (
                self.iid, NW.said(g['name'], 'these pellets'), 'off' if T is None else '%.1f C' % (T - 273.15), Tset - 273.15),
                'switch it on and set the test temperature (`chemlab run %s set-temp 250C`), wait until the display reaches it.' % self.iid)

    def check_remove(self, c, slot):
        if self.charging is not None and self.charging.get('container') == c.id and self.charging['stage'] in ('purge',):
            raise WorldError('BUSY', 'the lab operator is still emptying the barrel before charging from %s.' % c.id, 'wait a minute.')

    def on_place(self, c, slot):
        _, solid, _ = c.phases()
        sid = next(s for s in solid if (P.grade(s) or {}).get('mflow_reference'))
        self.charging = {'stage': 'purge', 'container': c.id, 'grade': sid, 't': self.world.backend.now()}
        self._advance()
        return 'the lab operator is charging the barrel with the pellets from %s (about 1 min; `chemlab run %s status`)' % (c.id, self.iid)

    def active(self):
        return self.charging is not None

    def post_step(self, dt):
        if self.charging is not None:
            self._advance()

    def _call(self, cap, args=None):
        r = self.ev_invoke(cap, args or {})
        if r.get('status') != 'succeeded':
            self.note(operator_call=cap, refused=(r.get('error') or {}).get('code'))
        return r

    def _advance(self):
        ch = self.charging
        st = self._ev('sample.present', 'piston.moving', 'piston.contact', 'piston.position_m', 'method.test_load_kg', 'weight.total_load_kg')
        if st.get('piston.moving'):
            return
        if ch['stage'] == 'purge':
            if (_num(st.get('piston.position_m')) or 0.0) < 0.180 - 1e-9:
                self._call('piston.withdraw')
                return
            if st.get('sample.present'):
                r = self._call('sample.remove')
                self.note(removed_previous_charge_kg=(r.get('result') or {}).get('removed_mass_kg'))
            self._call('collection.clear')
            ch['stage'] = 'load'
        if ch['stage'] == 'load':
            c = self.world.containers.get(ch['container'])
            kg = c.mass(ch['grade']) if c is not None else 0.0
            g = P.grade(ch['grade'])
            args = dict(reference_id=g['mflow_reference'], reference_temperature_k=g['mvr_T_K'], reference_load_kg=g['mvr_load_kg'],
                        mass_kg=min(max(kg, 1e-4), 0.02), initial_temperature_k=min(max(c.temperature_K if c else 296.15, 273.15), 373.15),
                        accept_rheology_thermal_density_and_packing_assumptions=True, **PBT_PRIORS)
            r = self._call('sample.load', args)
            if r.get('status') != 'succeeded':
                code = (r.get('error') or {}).get('code')
                self.note(charge_refused=code, container=ch['container'], kg=kg)
                self.charging = None
                return
            if c is not None:
                taken = c.take_mass(ch['grade'], kg)
                self.charges.append({'t': self.world.backend.now(), 'container': c.id, 'grade': ch['grade'], 'kg': kg, 'taken': taken})
            self.note(charged=ch['grade'], container=ch['container'], kg=kg, reference=g['mflow_reference'],
                      mvr_reference_m3_s=g['mvr_m3_s'])
            load = _num(st.get('method.test_load_kg'))
            if load is not None:
                self._call('weight.configure', {'total_load_kg': load})
            ch['stage'] = 'insert'
            self._call('piston.insert')
            return
        if ch['stage'] == 'insert':
            if st.get('piston.contact'):
                self.note(charge_ready=ch['container'])
                self.charging = None
            else:
                self._call('piston.insert')

    def after_invoke(self, cap, args, response):
        ok = response.get('status') in ('succeeded', 'accepted')
        if cap == 'acquisition.start' and ok:
            self.note(run_started=(response.get('result') or {}).get('operation_id'),
                      charge=(self.charges[-1] if self.charges else None))
        elif cap in ('acquisition.result', 'analysis.flow') and ok:
            res = response.get('result') or {}
            self.note(result_read=cap, operation=res.get('operation_id'), validity=res.get('validity'),
                      flow=res.get('flow') if cap == 'acquisition.result' else {k: res.get(k) for k in ('mvr_m3_s', 'mfr_kg_s')})

    def runs(self):
        return [n for n in self.notes if 'run_started' in n]


BRIDGES.update({MFLOW: MflowBridge})


# ======================================================================== Wyatt Eclipse AF4
AF4 = 'wyatt_eclipseaf4'
AF4_RESPONSE = {'peg_peo': ('peo', 'aqueous'), 'ps': ('polystyrene_organic', 'organic')}


class AF4Bridge(Bridge):
    slots = {'vial': {'fits': ('vial',), 'about': 'autosampler position of the AF4 system: a 2 mL screw vial with the sample dissolved in '
                                                  'the carrier (aqueous version: water / buffer); the reply names the id to load with '
                                                  '`chemlab run wyatt_eclipseaf4 load ID --volume 20uL` (1-100 ug injected, brochure '
                                                  'W8100E p.8); loading fills the loop from the vial'}}
    PASSIVE_SLOTS = ('vial',)

    def check_place(self, c, slot):
        if c.family != 'vial' or (c.capacity_m3 or 0.0) > 2.5e-6:
            raise WorldError('DOES_NOT_FIT', '%s:%s takes a 2 mL screw vial, not %s.' % (self.iid, slot, c.info.get('name')),
                             'pipette about 1 mL of the sample into a clean vial_2ml_* first.')
        if self.ev('run.state').get('run.state') == 'running':
            raise WorldError('RUNNING', '%s is running a fractionation.' % self.iid, 'wait for the run to end.')

    def register(self, c):
        liquid, solid, _ = c.phases()
        vol = _liquid_volume_m3(liquid)
        comps, left_out, recs = {}, [], {}
        for sid, kg in sorted(liquid.items(), key=lambda kv: -kv[1]):
            g = P.grade(sid)
            if g is None or g['family'] not in AF4_RESPONSE or not g.get('mw') or vol <= 0:
                continue
            if g.get('af4_record'):                 # a size standard the runtime's library holds: provided under its library id
                recs[g['af4_record']] = {'library': True, 'grade': sid}
                comps[g['af4_record']] = comps.get(g['af4_record'], 0.0) + min(50.0, kg / vol)
                continue
            rh = P.rh(sid)
            if rh is None:
                left_out.append(sid)
                continue
            nu = P.peo_rh_fit()[1] if g['family'] == 'peg_peo' else (1.0 + P.MARK_HOUWINK_THF['ps'][1]) / 3.0
            spread = nu * math.sqrt(math.log(g['mw'] / g['mn']))
            cls, med = AF4_RESPONSE[g['family']]
            rec = self.host_call('register_world_template', template_id=sid, hydrodynamic_radius_m=rh, molar_mass_kg_mol=g['mw'],
                                 size_dispersion_ln=min(2.0, spread), response_class=cls, medium=med,
                                 evidence='chemlab world grade %s (Mw %.4g kg/mol): R_h from world/polymer.py' % (sid, g['mw']))
            recs[sid] = {'rh_m': rh, 'spread_ln': spread, 'class': cls}
            comps[sid] = min(50.0, kg / vol)
            if len(comps) >= 8:
                break
        if not comps:
            self.note(container=c.id, registered=None, left_out=left_out)
            self.registered(c, None)
            return 'nothing in %s the AF4 detectors would show as a polymer' % c.id
        pid = self.sample_id(c)
        try:
            self.host_call('provide_world_sample', provided_id=pid, components=comps)
        except Exception as exc:                                            # noqa: BLE001 - the runtime's refusal
            self.note(container=c.id, registered=None, refused=str(exc))
            self.registered(c, None)
            return 'the autosampler could not take %s (%s)' % (c.id, NW.why(exc))
        self.note(container=c.id, registered=pid, concentrations_kg_m3=comps, templates=recs)
        self.registered(c, pid)
        return 'the AF4 system knows this vial as sample %s (`chemlab run %s load %s --volume 20uL`)' % (pid, self.iid, pid)

    def on_place(self, c, slot):
        return self.register(c)

    def on_fill(self, c, slot):
        return self.register(c)          # the vial gets a new sample id: the robot's reply tells the agent

    def after_invoke(self, cap, args, response):
        ok = response.get('status') in ('succeeded', 'accepted')
        if cap == 'sample.load' and ok and (args or {}).get('provided_id'):
            vial = next(iter(self.holding('vial')), None)
            if vial is not None and self.current.get(vial.id) == args['provided_id']:
                taken = vial.take_liquid(float(args.get('volume_m3') or 0.0))
                self.note(loaded=args['provided_id'], container=vial.id, drawn_kg=taken)
        elif cap == 'run.start' and ok:
            self.note(run_started=(response.get('result') or {}).get('run_id'))
        elif cap == 'peaks.analyze' and ok:
            self.note(analyzed=(response.get('result') or {}).get('run_id'), result=response.get('result'))


BRIDGES.update({AF4: AF4Bridge})


# ======================================================================== Frontier EGA/PY-3030D multi-shot pyrolyzer (GC inlet)
PYRO = 'frontier_egapy'
CUP_TYPE = 'labware.frontier_ecocup_sf_50ul'
TRAY = 'polymer_tray'
CUP_POSITIONS = ['Y%d' % k for k in range(1, 9)]
PY_GC_HOSTS = ('agilent_gc8890b', 'agilent_7890b_ssl_fid')    # the GC whose split/splitless inlet carries the pyrolyzer (first present
                                                                # that offers the host injection entry, see the progress file COORDINATION)
CUP_LOAD_DENSITY_KG_M3 = 1000.0     # assumption for the runtime's cup-capacity check only (a 0.1 mg sample is ~0.1 uL in a 50 uL cup)
RESIDUE_AS = 'graphite'             # the pyrolysis residue (char) in the ledger: the world's carbonaceous solid (stated simplification)
SAMPLER = 'egapy_sampler'           # the Double-Shot sampler, an instrument part the robot takes off and puts back
SAMPLER_FAMILY = 'pyrolyzer_sampler'
SAMPLER_KG = 0.075                  # ASSUMPTION (the maker gives no mass or dimension): the asset's own sampler shapes (rod r 2.4 x 80 mm,
                                    # grip r 12 x 16 mm, button r 6 x 7 mm = 9.5 cm3) as solid stainless steel, 7.9 g/cm3
SLOT_CUP, SLOT_BASE, SLOT_STAND = 'sampler', 'sampler_base', 'stand'


def sampler_part(world, iid):
    """The Double-Shot sampler of pyrolyzer iid as a ledger container the robot picks and places (it holds no matter; not in the labware
    catalog: it is part of the instrument - the pattern of bridges_size._part, graspable).  It sits on the pyrolyzer at the start."""
    c = world.containers.get(SAMPLER)
    if c is not None:
        return c
    c = Container(SAMPLER, 'instrument_part.%s' % SAMPLER, capacity_m3=0.0, empty_mass_kg=SAMPLER_KG, closure=None,
                  location={'instrument': iid, 'slot': SLOT_BASE}, label='Double-Shot sampler of the EGA/PY-3030D',
                  temperature_K=world.ambient_K, family=SAMPLER_FAMILY,
                  info={'graspable': True, 'name': 'Frontier Double-Shot sampler', 'brim_capacity_m3': 0.0, 'interior': {}, 'part_of': iid})
    world.containers[SAMPLER] = c
    return c


def stock_cups(world):
    """Clean Eco-Cups on the polymer tray (ecocup_1 ... ecocup_8), not in the glassware cabinet."""
    if TRAY not in world.places or CUP_TYPE not in world.catalog():
        return
    for k, pos in enumerate(CUP_POSITIONS, 1):
        cid = 'ecocup_%d' % k
        if cid in world.containers or world.occupant({'place': TRAY, 'position': pos}) is not None:
            continue
        world.new_container(cid, CUP_TYPE, {'place': TRAY, 'position': pos}, label='clean, empty Frontier Eco-Cup SF 50 uL')


class PyrolyzerBridge(Bridge):
    slots = {'sampler': {'fits': ('pyrolysis_cup',), 'about': 'stick end of the Double-Shot sampler (egapy_sampler; single-shot use): an '
                                                              'Eco-Cup with about 0.1 mg of sample hangs on it.  The cup is hung on and '
                                                              'taken off while the sampler is off the pyrolyzer (operation manual 5.1 STEP3); '
                                                              'with the sampler on the pyrolyzer the cup is at the standby position above '
                                                              'the furnace.  Start the method, then drop the cup (`chemlab run frontier_egapy '
                                                              'inject`) when the furnace and the GC are ready; the GC run starts with the drop'},
             'sampler_base': {'fits': (SAMPLER_FAMILY,), 'about': 'sampler base on top of the furnace: the seat of the Double-Shot sampler '
                                                                  '(egapy_sampler).  The sampler comes off when no run is going and the '
                                                                  'furnace has cooled; a run needs it on'},
             'stand': {'fits': (SAMPLER_FAMILY,), 'about': 'Double-Shot sampler stand beside the pyrolyzer (standard accessory): holds the '
                                                           'sampler (egapy_sampler) upright with its stick end free'}}
    PASSIVE_SLOTS = ('sampler', 'sampler_base', 'stand')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_cups(world)
        self.part = sampler_part(world, iid)
        self.injections = []          # [{'t', 'gc', 'run', 'composition_kg', 'left_out', 'trigger'}]
        self._triggers_seen = 0
        self._generated_base = {}     # the runtime's cumulative generated products when the current cup was hung on (per-run deltas)
        self._pending_gc = None       # (GC id, front-end sample id) of a GC run started by a drop, until its result is recorded

    def _ev(self, *ids):
        return self.ev(*ids)

    def _gc(self):
        """(GC id, its runtime) of the GC whose inlet carries the pyrolyzer: the first in PY_GC_HOSTS in this lab whose runtime offers
        the trusted-host inlet entry (host_inlet_injection); (None, None) when no GC is coupled."""
        for gid in PY_GC_HOSTS:
            inst = getattr(self.world.backend, 'instruments', {}).get(gid)
            if inst is None:
                continue
            rt = inst.host.host
            if hasattr(rt, 'host_inlet_injection'):
                return gid, rt
        return None, None

    def _gc_ready(self):
        gid, rt = self._gc()
        if rt is None:
            return True                       # no GC coupled: the operator confirms the GC ready by hand (as the default set-up does)
        try:
            return bool(self.world.backend.host_call(gid, 'host_ready_for_injection')) if hasattr(rt, 'host_ready_for_injection') else True
        except Exception:                                                    # noqa: BLE001 - a GC that cannot say is not ready
            return False

    def sampler_on(self):
        """The sampler sits on the pyrolyzer (its seat on the sampler base)."""
        loc = self.part.location
        return loc.get('instrument') == self.iid and loc.get('slot') == SLOT_BASE

    def _stick_end_inside(self, c):
        raise WorldError('SAMPLER_ON_PYROLYZER', 'the sampler %s sits on %s: its stick end, where %s hangs, is inside the sampler base.' % (
            SAMPLER, self.iid, c.id))

    def check_place(self, c, slot):
        if slot != SLOT_CUP:                      # sampler_base / stand: the sampler itself (the base class says what fits)
            return super().check_place(c, slot)
        if c.family != 'pyrolysis_cup':
            raise WorldError('DOES_NOT_FIT', '%s:%s takes a Frontier Eco-Cup (pyrolysis sample cup), not %s.' % (self.iid, slot, c.info.get('name')),
                             'put about 0.1 mg of the sample into a clean ecocup_* first (`chemlab robot scrape --from JAR --to ecocup_1 --mass 0.1mg`).')
        if self.sampler_on():
            self._stick_end_inside(c)

    def check_remove(self, c, slot):
        if slot == SLOT_CUP:
            if self.sampler_on():
                self._stick_end_inside(c)
            return
        if slot != SLOT_BASE:                     # the sampler on its stand
            return
        st = self._ev('acquisition.phase', 'sampler.down_m')
        T = _num((self.ev('cup.temperature_k') or {}).get('cup.temperature_k'))
        if st.get('acquisition.phase') == 'running':
            raise WorldError('RUNNING', '%s is running: the sampler stays on until the run has ended and the cup is cold.' % self.iid,
                             'wait (`chemlab run %s wait`).' % self.iid)
        if (_num(st.get('sampler.down_m')) or 0.0) > 0 or (T is not None and T > 313.15):
            raise WorldError('HOT', 'the cup of %s is still hot or the sampler is down.' % self.iid, 'wait until the furnace has cooled.')

    def check_fill(self, c, slot):
        if c is self.part:
            raise WorldError('NOT_A_VESSEL', '%s is the sampler of %s, not a vessel.' % (c.id, self.iid))

    def check_reach(self, c, slot, verb):
        if c is self.part:
            raise WorldError('NOT_A_VESSEL', '%s is the sampler of %s, not a vessel.' % (c.id, self.iid))
        if slot == SLOT_CUP and self.sampler_on():
            self._stick_end_inside(c)

    def before_invoke(self, cap, args):
        if cap == 'acquisition.start' and not self.sampler_on():
            raise WorldError('NO_SAMPLER', 'the sampler %s is not on %s (it is %s): the sampler base on the furnace is open.' % (
                SAMPLER, self.iid, self.part.where()))

    def _unload(self, why):
        if self.ev('sample.loaded').get('sample.loaded'):
            r = self.ev_invoke('sample.unload', {})
            self.note(unloaded=r.get('status'), why=why, returned_kg=(r.get('result') or {}).get('returned_kg'), error=(r.get('error') or {}).get('code'))
            return r.get('status') == 'succeeded'
        return True

    def register(self, c):
        _, solid, _ = c.phases()
        table = P.pyrolysis_table()
        polys = {sid: kg for sid, kg in solid.items() if sid in table and kg > 0}
        self._unload('a cup is hung on the sampler (the previous user\'s cup is taken off)')
        if not polys:
            self.note(container=c.id, registered=None, why='no polymer the pyrolyzer model knows')
            self.registered(c, None)
            return 'nothing in %s this set-up can pyrolyse (no polymer it has data for)' % c.id
        channels, pid = [], None
        for sid, kg in sorted(polys.items(), key=lambda kv: -kv[1])[:10]:
            rec = table[sid]
            if rec['host_registered']:
                prods = sorted({x['substance_id'] for ch in rec['channels'] for x in ch['products']})
                self.host_call('register_world_polymer', polymer_id=rec['polymer_id'], product_ids=prods, evidence=rec['source'][:300])
            pid = pid or rec['polymer_id']
            for ch in rec['channels']:
                channels.append(dict(ch, channel_id='%s:%s' % (sid, ch['channel_id']), mass_kg=min(1e-4, kg)))
        if len({table[s]['polymer_id'] for s in polys}) > 1:
            self.note(container=c.id, registered=None, why='several polymers (one parent polymer per cup in the runtime)', polymers=sorted(polys))
            self.registered(c, None)
            return 'the pyrolyzer model takes one kind of polymer per cup; %s holds %s' % (c.id, ', '.join(NW.said(sorted(polys), 'more than one')))
        sample_id = self.sample_id(c)
        args = {'sample_id': sample_id, 'polymer_id': pid, 'cup_ul': '50', 'density_kg_m3': CUP_LOAD_DENSITY_KG_M3, 'channels': channels,
                'accept_assumed_kinetics': True}
        r = self.ev_invoke('sample.load', args)
        if r.get('status') != 'succeeded':
            code = (r.get('error') or {}).get('code')
            self.note(container=c.id, registered=None, refused=code)
            self.registered(c, None)
            return 'the cup is on the sampler but the pyrolyzer refused it (%s)' % code
        self._generated_base = self._generated()
        self.note(container=c.id, registered=sample_id, polymer=pid, composition_kg=polys, channels=channels)
        self.registered(c, sample_id)
        gid, _ = self._gc()
        return 'the cup hangs on the sampler (sample %s)%s' % (sample_id, '' if gid else '; note: no GC inlet is coupled to the pyrolyzer in this lab')

    def on_place(self, c, slot):
        if slot == SLOT_CUP:
            self.note(cup_on_sampler=c.id)
            return 'the cup hangs on the stick end of the sampler (the sampler is off the pyrolyzer)'
        if slot == SLOT_BASE:
            cup = next(iter(self.holding(SLOT_CUP)), None)
            self.note(sampler_on=True, cup=cup.id if cup is not None else None)
            if cup is None:
                return 'the sampler is on the pyrolyzer; no cup hangs on it'
            return self.register(cup)
        return ''

    def on_remove(self, c, slot):
        if slot == SLOT_BASE:
            cup = next(iter(self.holding(SLOT_CUP)), None)
            self.note(sampler_off=True, cup=cup.id if cup is not None else None)
            if cup is not None:
                self._cup_off(cup)
        return None

    def _cup_off(self, c):
        """The sampler leaves the pyrolyzer with cup c on its stick: the runtime's sample is unloaded and what pyrolysed is booked."""
        if self.current.get(c.id):
            led = self.ev_invoke('ledger.read', {}).get('result') or {}
            remaining = _num(led.get('remaining_kg')) or 0.0
            char = _num(led.get('char_kg')) or 0.0
            self._unload('the cup was taken off')
            _, solid, _ = c.phases()
            polys = {sid: kg for sid, kg in solid.items() if sid in P.pyrolysis_table()}
            tot = sum(polys.values())
            for sid, kg in polys.items():                         # what pyrolysed left the cup: unreacted polymer stays, residue added
                keep = remaining * kg / tot if tot > 0 else 0.0
                c.add(sid, -max(0.0, kg - keep))
            if char > 0 and S.known(RESIDUE_AS):
                c.add(RESIDUE_AS, char)
            self.note(cup_off=c.id, remaining_kg=remaining, residue_kg=char)
            self.current[c.id] = None

    # ---------------------------------------------------------------- GC coupling
    def pre_step(self, dt):
        st = self._ev('gc.ready', 'acquisition.phase', 'acquisition.stage')
        want = self._gc_ready()
        if bool(st.get('gc.ready')) != want and st.get('acquisition.stage') in ('idle', 'heat_py', 'wait_drop', 'heat_td', 'wait_insert', 'cool', None) \
                and (st.get('acquisition.phase') != 'running' or st.get('acquisition.stage') in ('heat_py', 'wait_drop', 'heat_td', 'wait_insert')):
            self.ev_invoke('gc.ready', {'ready': want})

    def post_step(self, dt):
        st = self._ev('acquisition.stage', 'acquisition.phase', 'gc.trigger_count')
        n = int(st.get('gc.trigger_count') or 0)
        if n > self._triggers_seen and st.get('acquisition.stage') == 'cool':
            self._triggers_seen = n
            self._hand_over(n)
        if self._pending_gc:
            self._collect_gc()

    def _collect_gc(self):
        """The GC run of a front-end injection has ended: its gc.last_run (peaks, without the trace) goes into the record (the GC keeps
        only its last run; evaluator)."""
        gid, sid = self._pending_gc
        lr = (self.world.backend.evaluator_read(gid, ['gc.last_run']).get('observations') or {}).get('gc.last_run')
        lr = lr.get('value') if isinstance(lr, dict) and 'value' in lr else lr
        if isinstance(lr, dict) and lr.get('sample_id') == sid and lr.get('elapsed_s') is not None:
            self._pending_gc = None
            self.note(gc_result=sid, gc=gid, last_run={k: v for k, v in lr.items() if k != 'trace'})

    def active(self):
        return bool(self._pending_gc) or self._ev('acquisition.phase').get('acquisition.phase') == 'running'

    def _generated(self):
        led = self.ev_invoke('ledger.read', {}).get('result') or {}
        return {row.get('substance_id'): _num(row.get('generated_kg')) or 0.0 for row in led.get('species') or []}

    def _hand_over(self, trigger):
        """What this cup's pyrolysis generated (the runtime's cumulative generated products minus their value when the cup was hung
        on) goes to the GC: the PY-3030D sweeps the pyrolysate through its interface needle into the inlet (manual 5.1); the runtime's
        own chamber / wall / delivery split is its engineering model of the transfer, the GC takes what was generated (ASSUMPTION: no
        loss in the interface, the GC's initial oven hold focuses what arrives during the first seconds)."""
        gen = self._generated()
        base, self._generated_base = self._generated_base, gen
        comp, left = {}, []
        for sid0, tot in gen.items():
            kg = tot - base.get(sid0, 0.0)
            if kg <= 1e-15:
                continue
            wid = P.gc_id(sid0 or '')
            if wid is None:
                left.append(sid0)
                continue
            comp[wid] = comp.get(wid, 0.0) + kg
        self.ev_invoke('products.collect', {})
        gid, rt = self._gc()
        run = None
        if rt is not None and comp:
            try:
                run = self.world.backend.host_call(gid, 'host_inlet_injection', composition_kg=comp, start_run=True, source=self.iid)
            except Exception as exc:                                            # noqa: BLE001 - the GC refused: recorded
                run = {'refused': '%s: %s' % (type(exc).__name__, exc)}
        cup = next(iter(self.holding('sampler')), None)
        self.injections.append({'t': self.world.backend.now(), 'gc': gid, 'run': run, 'composition_kg': comp, 'left_out': left,
                                'trigger': trigger, 'cup': cup.id if cup is not None else None})
        self.note(pyrolysate=comp, gc=gid, gc_run=run, left_out=left, trigger=trigger, cup=cup.id if cup is not None else None,
                  sample=self.current.get(cup.id) if cup is not None else None)
        if isinstance(run, dict) and run.get('sample_id'):
            self._pending_gc = (gid, run['sample_id'])

    def after_invoke(self, cap, args, response):
        ok = response.get('status') in ('succeeded', 'accepted')
        if cap == 'acquisition.start' and ok:
            self.note(run_started=(response.get('result') or {}).get('operation_id'), method=dict(getattr(self.host, 'method', None) or {}))


BRIDGES.update({PYRO: PyrolyzerBridge})
