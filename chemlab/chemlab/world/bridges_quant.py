"""Elemental and quantitative analyzers in the material world.  Element amounts come from
world/elements.py (formula -> elements, CIAAW 2021 atomic weights; API round5/api/elements.md).

Shared rules (stated):
* What a solution analyzer takes up is the liquid phase of the container (ledger.Container.phases): undissolved solid stays at the
  bottom of the tube (the probe draws liquid; an incompletely digested sample reads low), and is recorded for the evaluator.
* Element mass concentrations (kg/m3) = element mass in the liquid phase / volume of the liquid phase.  The matrix elements H, C, N, O
  of water, acids and solvents are not registered (the plasma instruments do not quantify them; MATRIX_ELEMENTS).
* Calibration references: a container of the world whose ``info['reference']`` holds a certificate ({'id', 'name',
  'certified_mg_per_kg' {element: mg/kg}, 'evidence'}) is registered with the instrument as a certified reference under its id
  (the runtime's trusted-host ``register_reference``) before the agent fits a curve; the certificate's mass fractions are entered
  as mass concentrations at 1 kg/L (mg/kg -> mg/L; the convention of a calibration made from gravimetric dilutions of a
  mass-fraction certificate in dilute aqueous solution - NIST SRM 3138 certificate, "Instructions for use": working standards are
  prepared by mass, volumetric dilution is not recommended).  The agent's dilution factors (`calibrate --levels`) and the world's
  true concentrations of the standards it made are independent: a wrong dilution gives a wrong curve, as on the real instrument.
* Measurement kind: the operator's sample table of the instrument software says whether a solution is measured as the calibration
  blank, a standard or an unknown.  In this lab the kind is the slot the robot puts the tube in (``blank`` / ``standard`` /
  ``sample``); one tube stands at the sample probe at a time.

Shimadzu ICPMS-2030 (``shimadzu_icpms2030``).  One open sample tube at the probe (manual sample introduction: the AS-10 autosampler
is not installed - the runtime refuses autosampler.sequence).  The tube's solution becomes the runtime's host-registered solution
(``register_template_sample``, shimadzu_icpms2030 1.1.1) and is loaded with the slot's kind; the agent runs ``measure`` and reads
``result``.  The runtime takes aqueous solutions only (UNSUPPORTED_MATRIX for organic solvents): the bridge refuses an organic
liquid.  Uptake: the runtime's nebulizer uptake consumes the tube's liquid; the bridge books what was drawn when the tube leaves the
probe.  Isobaric overlaps are the runtime's (its isotope catalog); polyatomic interferences (ArO+, ArCl+ ...) and matrix
suppression are not modelled (stated; the runtime's interferences / matrix_transmission inputs stay neutral).
Lab time: the runtime's method times (stabilization, dwell x masses x sweeps, flush).
"""
import os

from . import elements as E
from . import layout as L
from . import substances as S
from . import written as NW
from .bridges import BRIDGES, Bridge, _num
from .world import WorldError

RACK = 'quant_rack'
L.register_place(RACK, 'analysis', ['Q%d' % k for k in range(1, 41)],
                 'elemental-analysis bench: tube racks for 15 / 50 mL sample tubes (Thermo Scientific Nalgene Unwire 5970-0020 for the 15 mL, '
                 'SP Bel-Art No-Wire 18746-0004 for the 50 mL) and the consumables of the quant analyzers')

MATRIX_ELEMENTS = frozenset(('H', 'C', 'N', 'O'))
SOLUTION_FAMILIES = ('tube', 'vial', 'digestion_tube', 'sample_tube', 'autosampler_tube')
PROBE_MIN_LIQUID_M3 = 2e-6       # assumption: the sample probe must dip ~1 cm into the liquid of a 15 mL conical tube (about 2 mL)
KINDS = ('blank', 'standard', 'sample')


# what the rack holds at the start of a day (taken from the lab's packs: inventory cons_tubes_15ml / cons_tubes_50ml), by kind
RACK_STOCK = {
    'tube15': ('qtube15', 'labware.falcon_tube_15ml', ['Q%d' % k for k in range(1, 13)]),
    'tube50': ('qtube50', 'labware.falcon_tube_50ml', ['Q%d' % k for k in range(13, 17)]),
    'dma_boat': ('dma_boat', 'labware.milestone_dma8347_quartz_boat', ['Q%d' % k for k in range(17, 23)]),     # 6 of a set of 10
    'vial2': ('qvial', 'labware.agilent_vial_2ml_screw', ['Q%d' % k for k in range(23, 27)]),    # infusion vials (Orbitrap)
    'ni_capsule': ('ni_capsule', 'labware.leco_502_822_nickel_capsule', ['Q%d' % k for k in range(27, 31)]),
    'xrf_cell': ('xrf_cell', 'labware.shimadzu_219_85000_55_xcell', ['Q%d' % k for k in range(31, 35)]),
    'tin_capsule': ('qtin_capsule', 'labware.elementar_tin_capsule_11x8', ['Q%d' % k for k in range(35, 41)]),   # from cons_tin_capsules
}


def stock_rack(world, *what):
    """Put the rack's clean, empty consumables of kinds ``what`` (RACK_STOCK) into the ledger, one per position (as
    bridges_liquid.stock_drawer); nothing for a type the catalog lacks."""
    if RACK not in world.places:
        return
    for kind in what:
        prefix, tid, positions = RACK_STOCK[kind]
        if tid not in world.catalog():
            continue
        for k, pos in enumerate(positions, 1):
            cid = '%s_%d' % (prefix, k)
            if cid in world.containers or pos not in world.places[RACK]['positions'] or \
                    world.occupant({'place': RACK, 'position': pos}) is not None:
                continue
            starts_open = ((world.catalog()[tid].get('closure') or {}).get('starts') == 'open')   # a capsule is folded only after filling
            world.new_container(cid, tid, {'place': RACK, 'position': pos},
                                label='clean, empty %s' % (world.catalog()[tid].get('name_en') or tid), cap='off' if starts_open else None)


def _liquid_and_volume(c):
    liquid, solid, _ = c.phases()
    v = sum(m / (S.density(sid) or 1000.0) for sid, m in liquid.items())
    return liquid, solid, v


def solution_concentrations(c, allowed=None):
    """({element: kg/m3} of the liquid phase of c without MATRIX_ELEMENTS (only ``allowed`` elements when given), liquid volume m3,
    {sid: kg} undissolved solid left behind)."""
    liquid, solid, v = _liquid_and_volume(c)
    if v <= 0:
        return {}, 0.0, dict(solid)
    out = {}
    for el, kg in E.element_kg(liquid).items():
        if el in MATRIX_ELEMENTS or (allowed is not None and el not in allowed) or kg <= 0:
            continue
        out[el] = kg / v
    return out, v, dict(solid)


def world_references(world):
    """[(container, reference record)] of the world's certified reference solutions (module doc)."""
    out = []
    for c in world.containers.values():
        ref = c.info.get('reference')
        if isinstance(ref, dict) and ref.get('id') and (ref.get('certified_mg_per_kg') or ref.get('certified_carbon_mg_per_l')):
            out.append((c, ref))
    return out


class GasFeed:
    """The piped gas supply of an instrument (inventory cylinder whose ``connected_to`` names it; world/gas.py Cylinder): what the
    runtime's own gas inventory used since the last step is taken from the cylinder and given back to the runtime (trusted host
    ``supply_gas``) while the cylinder valve is open and its regulator delivers at least the instrument's inlet pressure; otherwise
    nothing comes and the runtime's line runs dry (its own ARGON_EXHAUSTED)."""

    def __init__(self, bridge, species, min_gauge_pa, attr, kwarg):
        """species: the cylinder's gas (None = every species of the cylinder, e.g. compressed air); attr: the runtime attribute holding
        the inventory {'initial', 'remaining', 'consumed'} (a name, or 'name.key' for a dict of inventories); kwarg: supply_gas argument."""
        self.b, self.species, self.min_gauge_pa, self.attr, self.kwarg = bridge, species, min_gauge_pa, attr, kwarg
        self.last = None
        self.cyl = None
        self.line = None
        try:
            from . import gas as G
            self.net = G.network(bridge.world)
            if getattr(self.net, 'live', None):     # L6 (live lab inventory): the lab's supply line - every cylinder of the manifold,
                self.line = G.supply_line(self.net, bridge.iid, G.SPECIES_MEDIUM.get(species, 'air'))   # in changeover order
                if self.line is not None:
                    self.cyl = next((s for s in self.line.sources if isinstance(s, G.Cylinder)), None)
            if self.line is None:
                live = getattr(self.net, 'live', None)        # (L6 round 'spares': a live lab, only cylinders really connected)
                for c in self.net.cylinders.values():
                    if bridge.iid in ((getattr(c, 'connected', None) or []) if live else (c.feeds or [])) and (species is None or c.n0.get(species)):
                        self.cyl = c
                        break
        except Exception:                                                     # noqa: BLE001 - no gas network: runtime inventory only
            self.net = None

    def consumed(self):
        name, _, key = self.attr.partition('.')
        g = getattr(self.b.host, name, None)
        if key and isinstance(g, dict):
            g = g.get(key)
        return float(g['consumed']) if isinstance(g, dict) else None

    def open_for_setup(self, gauge_pa):
        """The lab's set-up state of an instrument that is running (the plasma is lit): its supply is on."""
        if self.line is not None:
            self.line.open(gauge_pa)
            self.b.note(setup_gas=self.line.ids(), species=self.species, gauge_pa=gauge_pa, origin=self.line.origin)
            return
        if self.cyl is None or self.net is None:
            return
        if not self.cyl.valve_open or self.cyl.set_gauge_pa < self.min_gauge_pa:
            self.net.set_valve(self.cyl.id, True)
            self.net.set_regulator(self.cyl.id, gauge_pa)
            self.b.note(setup_gas=self.cyl.id, species=self.species, gauge_pa=gauge_pa)

    def connect_line_store(self, port, inlet_gauge_pa, typical=None):
        """L6, 2026-11-24 (live lab inventory, the instrument on the lab's line): the runtime's own stand-in inventory (10 mol of
        argon ...) becomes the gas its own line holds, on the supply line in every clock step of the runtime (gas.LineStore); step()
        then books nothing more.  None when the lab has no line for this gas (the inventory as before)."""
        if self.line is None:
            return None
        from . import gas as G
        self.store = G.connect_store(G.LineStore(self.b, self.line, G.SPECIES_MEDIUM.get(self.species, 'air'), port, inlet_gauge_pa,
                                                 self.min_gauge_pa, attr=self.attr, species=self.species, typical=typical))
        return self.store

    def step(self, dt=None):
        if getattr(self, 'store', None) is not None:     # L6 line store: the runtime's clock books it (gas.LineClock); the runtime
            self.b.inst.host.flush()                     # keeps step with the lab clock, as the draw below did
            return
        now = self.consumed()
        if now is None:
            return
        used = 0.0 if self.last is None else max(0.0, now - self.last)
        self.last = now
        if used > 0 and self.line is not None:      # L6: from the line's active cylinder, the next one when it cannot hold the inlet
            out = self.line.draw(used, self.min_gauge_pa, max(float(dt or 0.0), 1.0))
            got = sum(out.values()) if self.species is None else out.get(self.species, 0.0)
            if got > 0:
                self.b.host_call('supply_gas', evidence='world: piped from %s' % self.line.active, **{self.kwarg: got})
            return
        if used <= 0 or self.cyl is None or self.net is None:
            return
        p = self.cyl.pressure(self.net)
        if p is None or p - 101325.0 < self.min_gauge_pa:
            return
        out = self.cyl.supply(self.net, used)
        got = sum(out.values()) if self.species is None else out.get(self.species, 0.0)
        if got > 0:
            self.b.host_call('supply_gas', evidence='world: piped from %s' % self.cyl.id, **{self.kwarg: got})


class SolutionProbeBridge(Bridge):
    """A plasma / flame solution analyzer with one sample probe (module doc): slots blank / standard / sample."""
    INSTRUMENT = ''
    MEASURE_CAP = 'measurement.start'
    slots = {k: {'fits': None, 'about': ''} for k in KINDS}

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.at_probe = None            # container id at the probe
        self.loaded_volume = {}         # container id -> volume registered with the runtime
        self.refs_done = set()
        self.run_open = None            # the note of the measurement started last (until its result is noted)

    # ---------------------------------------------------------------- runtime views (read only)
    def _phase(self):
        return getattr(self.host, 'phase', None)

    def _busy(self):
        return self._phase() == 'running'

    def _catalog_elements(self):
        return None

    def check_place(self, c, slot):
        if slot not in KINDS:
            raise WorldError('NO_SLOT', '%s has no slot %r.' % (self.iid, slot))
        fam = {c.family} | set(c.fits)
        if not fam & set(SOLUTION_FAMILIES):
            raise WorldError('DOES_NOT_FIT', 'the sample probe of %s takes a sample tube or vial, not %s.' % (self.iid, c.info.get('name') or c.type_id),
                             'pipette or pour the solution into a clean 15 mL or 50 mL tube first.')
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s is capped: the probe cannot reach the solution.' % c.id, '`chemlab robot uncap %s` first.' % c.id)
        others = [x for x in self.holding() if x.id != c.id]
        if others:
            raise WorldError('PROBE_OCCUPIED', '%s stands at the probe of %s (one tube at a time).' % (others[0].id, self.iid),
                             'take it away first (`chemlab robot pick %s`).' % others[0].id)
        if self._busy():
            raise WorldError('MEASURING', '%s is measuring: the probe is in the running sample.' % self.iid, 'wait until the measurement ends.')
        liquid, solid, v = _liquid_and_volume(c)
        if v < PROBE_MIN_LIQUID_M3:
            raise WorldError('TOO_LITTLE_LIQUID', 'about %.1f mL of liquid in %s: the probe must dip into the solution (at least about %g mL).' % (
                v * 1e6, c.id, PROBE_MIN_LIQUID_M3 * 1e6), 'make up at least %g mL of solution.' % (PROBE_MIN_LIQUID_M3 * 1e6))
        if not E.is_aqueous(liquid):
            raise WorldError('NOT_AQUEOUS', '%s runs aqueous solutions: the liquid in %s is mainly organic solvent.' % (self.iid, c.id),
                             'digest or dissolve the sample into dilute aqueous acid first.')

    def check_remove(self, c, slot):
        if self._busy():
            raise WorldError('MEASURING', '%s is measuring %s.' % (self.iid, c.id), 'wait until the measurement ends (`chemlab run %s wait`).' % self.iid)

    def check_reach(self, c, slot, verb):
        raise WorldError('AT_PROBE', '%s stands at the sample probe of %s.' % (c.id, self.iid), 'take it away from the probe first.')

    def on_place(self, c, slot):
        self.at_probe = c.id
        return self.register(c, slot)

    def on_remove(self, c, slot):
        self.book_uptake(c)
        self.unload(c.id)
        self.at_probe = None

    def on_fill(self, c, slot):
        self.register(c, slot)

    # ---------------------------------------------------------------- per instrument
    NAME = ''

    def load_args(self, sid, tid, kind, v):
        raise NotImplementedError

    def register(self, c, kind):
        allowed = set(self._catalog_elements() or ())
        conc, v, solid = solution_concentrations(c, allowed or None)
        self.unload(None)                               # the operator takes the previous solution off the probe
        sid = self.sample_id(c)
        tid = 'world_%08x' % self.world.rng.getrandbits(32)
        try:
            self.host_call('register_template_sample', template_id=tid, element_concentrations_kg_m3=conc,
                           evidence='world ledger of %s: liquid-phase element mass / liquid volume (bridges_quant)' % c.id, name='solution')
        except Exception as exc:                                                # noqa: BLE001
            self.note(container=c.id, refused=str(exc)[:160])
            self.registered(c, None)
            return 'the %s did not take the solution: %s' % (self.NAME, NW.why(exc))
        args = self.load_args(sid, tid, kind, min(v, 0.1))
        r = self.ev_invoke('sample.load', args)
        if r.get('status') != 'succeeded':
            code = (r.get('error') or {}).get('code')
            self.note(container=c.id, kind=kind, refused=code)
            self.registered(c, None)
            return 'the %s did not take the solution (%s)' % (self.NAME, code)
        self.loaded_volume[c.id] = args['volume_m3']
        self.note(container=c.id, registered=sid, kind=kind, template=tid, kg_m3=conc, liquid_m3=v, solid_left_kg=solid)
        self.registered(c, sid)
        return 'the solution in %s is at the probe of the %s as a %s (sample id %s)' % (c.id, self.NAME, kind, sid)

    def unload(self, cid=None):
        if getattr(self.host, 'sample', None) is None:
            return
        r = self.ev_invoke('sample.unload', {'recipient_id': 'host'})
        self.note(container=cid, unloaded=r.get('status'), error=(r.get('error') or {}).get('code'))

    def remaining_volume(self):
        smp = getattr(self.host, 'sample', None)
        return float(smp['volume']) if smp else None

    def pre_step(self, dt):
        for f in getattr(self, 'feeds', ()):
            f.step(dt)

    def book_uptake(self, c):
        """Take from the tube what the runtime's nebulizer drew while it stood at the probe."""
        reg = self.loaded_volume.get(c.id)
        rem = self.remaining_volume()
        if reg is None or rem is None:
            return 0.0
        drawn = max(0.0, reg - rem)
        if drawn > 0:
            took = c.take_liquid(drawn)
            self.note(container=c.id, uptake_m3=drawn, took_kg=sum(took.values()))
        self.loaded_volume[c.id] = rem
        return drawn

    def sync_references(self):
        for c, ref in world_references(self.world):
            if ref['id'] in self.refs_done or not ref.get('certified_mg_per_kg'):
                continue
            conc = {el: v * 1e-3 for el, v in ref['certified_mg_per_kg'].items()}     # mg/kg at 1 kg/L -> kg/m3 (module doc)
            try:
                self.host_call('register_reference', template_id=ref['id'], element_concentrations_kg_m3=conc,
                               evidence=ref.get('evidence') or 'certificate of %s' % c.id, name=ref.get('name') or ref['id'])
                self.refs_done.add(ref['id'])
                self.note(reference=ref['id'], container=c.id, kg_m3=conc)
            except Exception as exc:                                             # noqa: BLE001 - an element this runtime lacks
                self.refs_done.add(ref['id'])
                self.note(reference=ref['id'], refused=str(exc)[:160])

    def before_invoke(self, cap, args):
        if cap in ('calibration.fit', 'template.read'):
            self.sync_references()

    def run_note(self):
        return {}

    def after_invoke(self, cap, args, response):
        if cap == self.MEASURE_CAP and response.get('status') in ('succeeded', 'accepted'):
            reg = next((n for n in reversed(self.notes) if n.get('registered') and n.get('container') == self.at_probe), None)
            self.run_open = dict(run_started=(reg or {}).get('registered'), container=self.at_probe, kind=(reg or {}).get('kind'),
                                 **self.run_note())
            self.note(**self.run_open)

    def result_note(self):
        return {}

    def post_step(self, dt):
        if self.run_open is not None and self._phase() in ('succeeded', 'failed', 'cancelled'):
            n = dict(measured=self.iid, container=self.run_open.get('container'), sample=self.run_open.get('run_started'),
                     kind=self.run_open.get('kind'), phase=self._phase(), **self.result_note())
            self.run_open = None
            self.note(**n)
            c = self.world.containers.get(n['container'] or '')
            if c is not None:
                self.book_uptake(c)

    def active(self):
        return self._busy()

    def records(self, completed=True):
        """The measurement notes (evaluator): one per finished run, oldest first."""
        return [n for n in self.notes if n.get('measured') == self.iid and (not completed or n.get('phase') == 'succeeded')]


# ======================================================================== Shimadzu ICPMS-2030
ICPMS_IID = 'shimadzu_icpms2030'


ICPMS_ABOUT = ('sample probe of the ICPMS-2030 (manual introduction; no autosampler fitted): one open 15 or 50 mL tube of an aqueous solution '
              '(at least about 2 mL); the slot is the row type of the sample table - `%s` = calibration blank, `standard` = a calibration '
              'standard, `sample` = an unknown; `chemlab run %s measure --wait`, then `result`; the nebulizer draws the solution while it '
              'measures; solid left in the tube stays at the bottom')


class ICPMS2030Bridge(SolutionProbeBridge):
    INSTRUMENT = ICPMS_IID
    NAME = 'ICPMS-2030'
    slots = {k: {'fits': SOLUTION_FAMILIES, 'about': (ICPMS_ABOUT % ('blank', ICPMS_IID)) if k == 'blank' else
                 'sample probe, measured as a %s (see slot blank)' % k} for k in KINDS}
    PASSIVE_SLOTS = KINDS

    ARGON_INLET_PA = 450e3      # ICPMS-2030 brochure C113-E018, installation requirements "4. Gas Supply": argon 450 +- 10 kPa
    HELIUM_INLET_PA = 150e3     # same: helium (collision cell) 150 +- 20 kPa

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_rack(world, 'tube15', 'tube50')
        self.feeds = [GasFeed(self, 'argon', self.ARGON_INLET_PA - 10e3, 'gas', 'argon_mol'),
                      GasFeed(self, 'helium', self.HELIUM_INLET_PA - 20e3, 'helium', 'helium_mol')]
        if getattr(self.host, 'lit', False):                # the default lab runs with the plasma on: its argon is on
            self.feeds[0].open_for_setup(self.ARGON_INLET_PA)
        for f in self.feeds:
            f.step()
        # L6 (live lab inventory): argon and helium stores = the gas in the instrument's own lines (gas.LineStore); a
        # running instrument's collision-gas line is open too (its helium mass-flow controller shuts it off)
        self.feeds[0].connect_line_store('argon', self.ARGON_INLET_PA)
        if self.feeds[1].connect_line_store('helium', self.HELIUM_INLET_PA) is not None and getattr(self.host, 'lit', False):
            self.feeds[1].open_for_setup(self.HELIUM_INLET_PA)

    def _catalog_elements(self):
        return sorted({v.get('element') for v in (getattr(self.host, 'isotopes', None) or {}).values()
                       if v.get('element') and (v.get('isotope_mass_fraction_of_element') or 0) > 0})

    def load_args(self, sid, tid, kind, v):
        return {'sample_id': sid, 'template_id': tid, 'kind': kind, 'volume_m3': v, 'dilution_factor': 1.0,
                'internal_standard_reference_id': '', 'internal_standard_dilution_factor': 1.0, 'matrix_transmission': 1.0,
                'interferences': [], 'is_aqueous': True, 'accept_natural_isotope_assumption': True, 'accept_unknown_conditions': True}

    def run_note(self):
        m = getattr(self.host, 'method', None) or {}
        return {'method': {k: m.get(k) for k in ('mass_numbers', 'quantifications', 'internal_standard_isotope_id', 'helium_flow_m3_s',
                                                  'rf_power_w')}, 'curve': getattr(self.host, '_selected', None)}

    def result_note(self):
        rows = list(getattr(self.host, '_concentrations', None) or [])
        recs = getattr(self.host, '_records', None) or {}
        return {'result': [{k: r.get(k) for k in ('isotope_id', 'element', 'concentration_kg_m3', 'net_count_rate_s_inv', 'quality')}
                           for r in rows], 'record_id': (list(recs)[-1] if recs else None)}


# ======================================================================== Shimadzu ICPE-9800
ICPE_IID = 'shimadzu_icpe9800'
ICPE_ABOUT = ('sample probe of the ICPE-9800 (manual introduction; the ASC autosampler is not installed): one open 15 or 50 mL tube of an '
              'aqueous solution (at least about 2 mL); the slot is the row type of the sample table - `blank` = calibration blank, '
              '`standard` = a calibration standard, `sample` = an unknown; `chemlab run %s measure --wait`, then `result`; the '
              'nebulizer draws the solution while it measures; solid left in the tube stays at the bottom' % ICPE_IID)


class ICPE9800Bridge(SolutionProbeBridge):
    """Shimadzu ICPE-9800 (module doc of the ICPMS-2030: the same probe, kinds and references).  Emission lines are the runtime's
    (its NIST line library); the spectral background of the world's solutions is not modelled (background_relative 0, stated);
    lab time is the runtime's method (stabilization, integration, flush per repeat)."""
    INSTRUMENT = ICPE_IID
    NAME = 'ICPE-9800'
    slots = {k: {'fits': SOLUTION_FAMILIES, 'about': ICPE_ABOUT if k == 'blank' else 'sample probe, measured as a %s (see slot blank)' % k}
             for k in KINDS}
    PASSIVE_SLOTS = KINDS
    ARGON_INLET_PA = 450e3      # Shimadzu ICP quick guide "Preparing for shutdown and start-up" step 5: "argon at 450 kPa +-10 kPa"

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_rack(world, 'tube15', 'tube50')
        self.feeds = [GasFeed(self, 'argon', self.ARGON_INLET_PA - 10e3, 'gas', 'argon_mol')]
        if getattr(self.host, 'lit', False):
            self.feeds[0].open_for_setup(self.ARGON_INLET_PA)
        for f in self.feeds:
            f.step()
        self.feeds[0].connect_line_store('argon', self.ARGON_INLET_PA)     # L6 (live lab inventory): the argon line's holdup

    def _catalog_elements(self):
        return sorted({v.get('element') for v in (getattr(self.host, 'lines', None) or {}).values() if v.get('element')})

    def load_args(self, sid, tid, kind, v):
        return {'sample_id': sid, 'template_id': tid, 'kind': kind, 'volume_m3': v, 'dilution_factor': 1.0, 'background_relative': 0.0,
                'background_slope': 0.0, 'assumed_elements': [], 'accept_assumed_elements': False, 'accept_unknown_conditions': True,
                'is_aqueous': True}

    def run_note(self):
        m = getattr(self.host, 'method', None) or {}
        return {'method': {k: m.get(k) for k in ('line_ids', 'view', 'rf_power_w', 'integration_s')}, 'curve': getattr(self.host, '_selected', None)}

    def result_note(self):
        rows = list(getattr(self.host, '_concentrations', None) or [])
        recs = getattr(self.host, '_records', None) or {}
        return {'result': [{k: r.get(k) for k in ('line_id', 'element', 'concentration_kg_m3', 'mean_integrated_intensity_s', 'quality')}
                           for r in rows], 'record_id': (list(recs)[-1] if recs else None)}


# ======================================================================== Analytik Jena contrAA 800
AAS_IID = 'jena_contraa800'
AAS_ABOUT = ('sample position of the contrAA 800 (flame: the aspiration capillary; the AS-FD autosampler is not used here): one open 15 or '
             '50 mL tube of an aqueous solution (at least about 2 mL); the slot is the row type of the sample table - `blank` = calibration '
             'blank, `standard` = a calibration standard, `sample` = an unknown; the instrument measures the element of its method; '
             '`chemlab run %s measure --wait`, then `result`; the flame draws the solution while it measures' % AAS_IID)


class ContrAA800Bridge(SolutionProbeBridge):
    """Analytik Jena contrAA 800 high-resolution continuum-source AAS (module doc of the ICPMS-2030: probe, kinds, references).  The
    runtime measures the element of its method: the tube's solution is registered with all its elements and the runtime takes the
    method element's concentration (contraa800 1.1.2); after the agent changes the method's element the bridge loads the tube again.
    Flame gases come from the piped cylinders (acetylene cyl_c2h2_1 at 80-160 kPa, compressed air cyl_air_1 at 400-600 kPa: operating
    manual, technical data p.126; p.23 table of gas supply); spectral background of the world's solutions is not modelled
    (background_absorbance 0, stated).  Graphite-furnace mode needs argon, which no lab cylinder feeds to this instrument (stated)."""
    INSTRUMENT = AAS_IID
    NAME = 'contrAA 800'
    slots = {k: {'fits': SOLUTION_FAMILIES, 'about': AAS_ABOUT if k == 'blank' else 'sample position, measured as a %s (see slot blank)' % k}
             for k in KINDS}
    PASSIVE_SLOTS = KINDS
    FUEL_INLET_PA = (80e3, 160e3)       # operating manual p.126: acetylene inlet pressure 80 to 160 kPa
    AIR_INLET_PA = (400e3, 600e3)       # same: compressed air inlet pressure 400 to 600 kPa

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_rack(world, 'tube15', 'tube50')
        self.feeds = [GasFeed(self, 'acetylene', self.FUEL_INLET_PA[0], '_gases.fuel', 'fuel_mol'),
                      GasFeed(self, None, self.AIR_INLET_PA[0], '_gases.oxidant', 'oxidant_mol')]
        if getattr(self.host, 'flame', False):
            self.feeds[0].open_for_setup(120e3)
            self.feeds[1].open_for_setup(500e3)
        for f in self.feeds:
            f.step()
        if getattr(self.feeds[0].net, 'live', None):
            self._l6_lines()
        self._element = (getattr(self.host, 'method', None) or {}).get('element')

    FURNACE_ARGON_INLET_PA = (600e3, 700e3)     # operating manual s3.3.1 and technical data: argon inlet pressure 600 to 700 kPa
    FURNACE_ARGON_HOSE = (5.0, 'contrAA 800 operating manual s3.3.1 "Gases in the graphite tube technique": the argon pressure '
                               'tubing is supplied, "the standard hose length is 5 m"')

    def _l6_lines(self):
        """L6 (live lab inventory): the flame gases' stores become the gas in the instrument's own lines, at the set-up
        pressures above (gas.LineStore).  Where the lab also pipes argon to the graphite furnace (lab 2), it gets an argon feed on that
        line too, opened at set-up when the method is the furnace (the default lab runs the flame)."""
        self.feeds[0].connect_line_store('acetylene', 120e3)
        self.feeds[1].connect_line_store('air', 500e3)
        ar = GasFeed(self, 'argon', self.FURNACE_ARGON_INLET_PA[0], '_gases.argon', 'argon_mol')
        if ar.line is None:
            return
        self.feeds.append(ar)
        ar.step()
        p = sum(self.FURNACE_ARGON_INLET_PA) / 2.0
        ar.connect_line_store('argon', p, typical=self.FURNACE_ARGON_HOSE)
        if (getattr(self.host, 'method', None) or {}).get('mode') == 'furnace':
            ar.open_for_setup(p)

    def _catalog_elements(self):
        return sorted({v.get('element') for v in (getattr(self.host, 'lines', None) or {}).values() if v.get('element')})

    def load_args(self, sid, tid, kind, v):
        return {'sample_id': sid, 'kind': kind, 'template_id': tid, 'volume_m3': v, 'vial_index': 0, 'dilution_factor': 1.0,
                'background_absorbance': 0.0, 'background_slope': 0.0, 'accept_unknown_conditions': True, 'accept_assumed_matrix': True}

    def before_invoke(self, cap, args):
        super().before_invoke(cap, args)
        if cap == 'method.configure' and self.at_probe and (args or {}).get('element') not in (None, self._element):
            c = self.world.containers.get(self.at_probe)
            if c is not None:
                self.book_uptake(c)
            self.unload(self.at_probe)              # the element changes: the solution is taken up again for the new one

    def after_invoke(self, cap, args, response):
        super().after_invoke(cap, args, response)
        if cap == 'method.configure':
            el = (getattr(self.host, 'method', None) or {}).get('element')
            if el != self._element:
                self._element = el
                c = self.world.containers.get(self.at_probe or '')
                if c is not None and getattr(self.host, 'sample', None) is None:
                    self.register(c, c.location.get('slot'))

    def run_note(self):
        m = getattr(self.host, 'method', None) or {}
        return {'method': {k: m.get(k) for k in ('mode', 'element', 'line_id', 'injection_volume_m3', 'repeats')},
                'curve': getattr(self.host, '_selected', None)}

    def result_note(self):
        recs = getattr(self.host, '_records', None) or {}
        return {'result': [{'element': getattr(self.host, '_result_element', None), 'line_id': getattr(self.host, '_result_line', None),
                            'concentration_kg_m3': getattr(self.host, '_concentration', None)}],
                'record_id': getattr(self.host, '_record_id', None) or (list(recs)[-1] if recs else None)}


# ======================================================================== Shimadzu TOC-L CPH
TOC_IID = 'shimadzu_tocl'
TOC_ABOUT = ('sample inlet of the TOC-L CPH (its sample tube dips into the vial; the ASI-L autosampler is not installed): one open tube or '
             'vial of an aqueous sample (at least about 2 mL); the slot is the row type of the sample table - `blank` = calibration blank '
             '(carbon-free water), `standard` = a calibration standard, `sample` = an unknown; the method chooses TC, IC, TOC (TC - IC) or '
             'NPOC (acidified and sparged, then burnt); `chemlab run %s measure --wait`, then `result`' % TOC_IID)
H_CC_PURGEABLE = 0.01       # assumption: an organic solute with a dimensionless Henry constant (gas/water) of at least 0.01 leaves the
                            # acidified sample in the NPOC sparge (minutes of gas through a few mL: Q t / V of order 10-100 strips
                            # 1 - exp(-H Q t / V) > 10-60 %); below it the carbon stays (non-purgeable).  H from the world's own data:
                            # H_cc = p_vap / (c_sat R T) (vapour pressure substances.vapor_pressure, solubility water_solubility)


def henry_cc(sid, T):
    """Dimensionless Henry constant gas/water of sid at T from the world's vapour pressure and water solubility, or None."""
    s = S.water_solubility(sid, T)
    if not s:
        return None
    try:
        p = S.vapor_pressure(sid, T)
    except Exception:                                                         # noqa: BLE001 - no vapour pressure in the data
        return None
    if not p:
        return None
    c_sat = s * 1000.0 / S.molar_mass(sid)                                    # mol/m3 (kg per kg of water, water 1000 kg/m3)
    return p / (c_sat * S.R_J_MOL_K * T)


def carbon_parts(c):
    """({'IC', 'NPOC', 'POC'} kg C/m3 of the liquid phase of c, liquid volume m3, {sid: kg} undissolved solid, {sid: part} assignment).
    IC = carbon of carbonate, bicarbonate and dissolved CO2; organic carbon of a purgeable solute (H_CC_PURGEABLE) is POC, the rest
    NPOC; the solid left in the vial is not drawn (stated)."""
    liquid, solid, v = _liquid_and_volume(c)
    out = {'IC': 0.0, 'NPOC': 0.0, 'POC': 0.0}
    how = {}
    if v <= 0:
        return out, 0.0, dict(solid), how
    T = c.temperature_K
    for sid, kg in liquid.items():
        f = E.mass_fractions(sid) or {}
        kc = kg * f.get('C', 0.0)
        if kc <= 0:
            continue
        formula = (S.table().get(sid) or {}).get('formula') or ''
        if 'CO3' in formula or sid in ('carbon_dioxide',):
            part = 'IC'
        else:
            h = henry_cc(sid, T)
            part = 'POC' if (h is not None and h >= H_CC_PURGEABLE) else 'NPOC'
        out[part] += kc / v
        how[sid] = part
    return out, v, dict(solid), how


class TOCLBridge(SolutionProbeBridge):
    """Shimadzu TOC-L CPH (module doc of the ICPMS-2030 for kinds and references; references here are certified carbon standards:
    ``info['reference']`` = {'id', 'name', 'certified_carbon_mg_per_l' {'NPOC'|'IC'|'POC': mg C/L}, 'evidence'}).  The sample's carbon
    partition comes from the ledger (carbon_parts); the runtime does the acidification, sparging, combustion and NDIR detection
    (shimadzu_tocl 1.3.2 host ``register_template_sample``)."""
    INSTRUMENT = TOC_IID
    NAME = 'TOC-L'
    slots = {k: {'fits': SOLUTION_FAMILIES, 'about': TOC_ABOUT if k == 'blank' else 'sample inlet, measured as a %s (see slot blank)' % k}
             for k in KINDS}
    PASSIVE_SLOTS = KINDS

    # TOC-L series brochure C391-E079, specifications: carrier gas high-purity air, supply pressure 200 +- 10 kPa, gas consumption
    # 150 mL/min (230 to 250 mL/min during sparging)
    CARRIER_INLET_PA = 200e3
    CARRIER_MIN_PA = 190e3

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_rack(world, 'tube15', 'tube50')
        from . import gas as G
        if getattr(G.network(world), 'live', None):     # L6 (live lab inventory): the carrier air comes from the lab's air line
            f = G.InletFeed(self, 'air', 'carrier', self.CARRIER_INLET_PA, self.CARRIER_MIN_PA, rate=self._carrier_mol_s,
                            on_dry=lambda: self._carrier_ready(False), on_back=lambda: self._carrier_ready(True))
            if f.line is not None:
                f.open_for_setup()
                self.feeds = [f]

    def _carrier_mol_s(self):
        """The carrier the runtime flows now (its Background Monitor: 150 mL/min while ready, else 0; mL/min taken at 25 C, 1 atm -
        the brochure gives no reference conditions, assumption).  The sparge gas (230-250 mL/min during NPOC sparging) is not added:
        the runtime's sparging time is a seconds-long fixture."""
        v = _num(self.ev('monitor.carrier_flow_m3_s').get('monitor.carrier_flow_m3_s')) or 0.0
        from . import gas as G
        return v * G.NTP_MOL_M3

    def _carrier_ready(self, on):
        """What the TOC-L sees at its carrier inlet: the pressure there or none (the runtime's plant carrier_ready, its
        GAS_POWER_INTERLOCK; the instrument's error "Carrier Gas Pressure is out of range")."""
        h = self.host
        lock = getattr(h, '_lock', None)
        if isinstance(getattr(h, 'plant', None), dict):
            if lock is not None:
                with lock:
                    h.plant['carrier_ready'] = bool(on)
            else:
                h.plant['carrier_ready'] = bool(on)

    def check_place(self, c, slot):
        super().check_place(c, slot)

    def register(self, c, kind):
        parts, v, solid, how = carbon_parts(c)
        self.unload(None)
        sid = self.sample_id(c)
        tid = 'world_%08x' % self.world.rng.getrandbits(32)
        try:
            self.host_call('register_template_sample', template_id=tid, carbon_concentrations_kg_m3=parts,
                           evidence='world ledger of %s: liquid-phase carbon by species (bridges_quant.carbon_parts)' % c.id, name='water')
        except Exception as exc:                                                # noqa: BLE001
            self.note(container=c.id, refused=str(exc)[:160])
            self.registered(c, None)
            return 'the TOC-L did not take the sample: %s' % NW.why(exc)
        args = {'sample_id': sid, 'kind': kind, 'template_id': tid, 'template_channel': 'TC', 'volume_m3': min(v, 0.1),
                'assumed_ic_kg_m3': None, 'assumed_poc_kg_m3': None, 'assumed_npoc_kg_m3': None, 'accept_partition_assumptions': True,
                'accept_unknown_conditions': True}
        r = self.ev_invoke('sample.load', args)
        if r.get('status') != 'succeeded':
            code = (r.get('error') or {}).get('code')
            self.note(container=c.id, kind=kind, refused=code)
            self.registered(c, None)
            return 'the TOC-L did not take the sample (%s)' % code
        self.loaded_volume[c.id] = args['volume_m3']
        self.note(container=c.id, registered=sid, kind=kind, template=tid, carbon_kg_m3=parts, assigned=how, liquid_m3=v, solid_left_kg=solid)
        self.registered(c, sid)
        return 'the sample in %s is at the TOC-L sample inlet as a %s (sample id %s)' % (c.id, kind, sid)

    def sync_references(self):
        for c, ref in world_references(self.world):
            mg = ref.get('certified_carbon_mg_per_l')
            if ref['id'] in self.refs_done or not mg:
                continue
            try:
                self.host_call('register_reference', template_id=ref['id'],
                               carbon_concentrations_kg_m3={k: v * 1e-3 for k, v in mg.items()},
                               evidence=ref.get('evidence') or 'certificate of %s' % c.id, name=ref.get('name') or ref['id'])
                self.note(reference=ref['id'], container=c.id, carbon_mg_per_l=mg)
            except Exception as exc:                                             # noqa: BLE001
                self.note(reference=ref['id'], refused=str(exc)[:160])
            self.refs_done.add(ref['id'])

    def run_note(self):
        m = getattr(self.host, 'method', None) or {}
        return {'method': {k: m.get(k) for k in ('mode', 'injection_volume_m3', 'dilution_factor', 'repeats', 'sparging_s')},
                'curves': dict(getattr(self.host, '_selected', None) or {}) if isinstance(getattr(self.host, '_selected', None), dict) else None}

    def result_note(self):
        recs = getattr(self.host, '_records', None) or {}
        last = recs[list(recs)[-1]] if recs else {}
        return {'result': {'mode': last.get('mode'), 'concentrations_kg_m3': last.get('concentrations_kg_m3')},
                'record_id': last.get('record_id') or (list(recs)[-1] if recs else None)}


# ======================================================================== Thermo Orbitrap Exploris (direct infusion)
OT_IID = 'thermo_orbitrapexploris'
OT_ABOUT = ('direct-infusion position of the Orbitrap Exploris (H-ESI source, syringe infusion; no LC here): one 2 mL vial of the solution '
            '(the operator draws about 0.25 mL into the infusion syringe); switch the ion source off before changing the solution '
            '(`chemlab run %s source off`), then on again; the slot is the row type - `blank` = solvent, `standard` = a single '
            'mass-reference compound for the mass calibration, `sample` = an unknown; ions are [M+H]+ (positive) and, for acids, '
            '[M-H]- (negative); `chemlab run %s measure --wait`, then `result`' % (OT_IID, OT_IID))
INFUSION_SYRINGE_M3 = 2.5e-7    # assumption: a 250 uL infusion syringe (Hamilton 1725 class) is filled from the vial
OT_MAX_COMPONENTS = 12          # the runtime's sample.load components limit


def esi_ions(sid):
    """The ESI ion forms the world gives an organic analyte (stated heteroatom rule, no ionization efficiency): [M+H]+ when its formula
    has N or O; also [M-H]- when it is an acid (supplement acid_base 'acid', or a carboxylic acid group in the table formula).  []
    for hydrocarbons, inorganic species and salts of alkali metals (ESI of salts is not modelled)."""
    from .ledger import is_organic, is_ionic
    comp = E.composition_of(sid)
    if not comp or not is_organic(sid) or is_ionic(sid) or not (comp.get('N') or comp.get('O')):
        return []
    kind, _ = S.acid_base(sid)
    f = (S.table().get(sid) or {}).get('formula') or ''
    out = ['[M+H]+']
    if kind == 'acid' or 'COOH' in f:
        out.append('[M-H]-')
    return out


class OrbitrapBridge(SolutionProbeBridge):
    """Thermo Orbitrap Exploris with a syringe-infused solution (module doc of the ICPMS-2030 for the kinds).  Each analyte of the vial
    (an organic solute that is not one of the liquid's solvents: elements.solvents) becomes the runtime's host compound per ion form
    (thermo_orbitrapexploris 1.0.1 ``register_compound``: formula, molar mass, [M+H]+ / [M-H]- m/z and natural isotope pattern from
    world/elements.py - AME2020 masses, IUPAC compositions, CODATA electron mass), loaded with its amount in the syringe volume.
    Response per mole is the runtime's (no ionization efficiency, no Na adducts, no in-source fragments, no fragmentation reference:
    MS2 of a world compound shows no product ions - stated).  The source nitrogen comes from the lab's nitrogen generator, which is not a
    world object: the bridge refills what the runtime used (noted).
    L6 (live lab inventory with a nitrogen line to the instrument, lab 2: cyl_n2_1 / cyl_n2_2 to the source gas and HCD gas ports,
    2026-11-24): no generator.  Both inlets are on the lab's nitrogen supply line (gas.LineStore): the runtime's source and collision
    gas stores become the gas in the two instrument lines, at the manual's 0.6 +- 0.05 MPa."""
    INSTRUMENT = OT_IID
    NAME = 'Orbitrap Exploris'
    MEASURE_CAP = 'scan.start'
    slots = {k: {'fits': ('vial', 'autosampler_vial'), 'about': OT_ABOUT if k == 'blank' else 'infusion position, measured as a %s (see slot blank)' % k}
             for k in KINDS}
    PASSIVE_SLOTS = KINDS

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_rack(world, 'vial2')
        self.compounds = {}             # (sid, ion) -> template id
        self.n2_last = None
        self.n2_supplied = 0.0
        from .. import lab_inventory as LI
        if LI.applies(world.backend.config) and getattr(self.host, 'plant', None) is not None:     # switch off: nothing of this runs
            self._l6_n2_lines()

    # Orbitrap Exploris Series operating manual, technical data "Gas Requirements": source gas and HCD gas nitrogen, pressure
    # 0.6 +- 0.05 MPa (source gas max. 45 LN/min, HCD gas max. 0.03 LN/min).  "Connect the gas supply": the installation kit's 6 mm OD
    # hose is 10 m long (the length used where the lab's gas data lack one).
    N2_INLET_PA = 600e3
    N2_MIN_PA = 550e3
    N2_HOSE = (10.0, 'Orbitrap Exploris Series operating manual, "Connect the gas supply": the Installation Kit contains 10 m of a '
                     'suitable hose (OD 6 mm)')

    def _l6_n2_lines(self):
        from . import gas as G
        line = G.supply_line(G.network(self.world), self.iid, 'n2', self.N2_INLET_PA)
        if line is None:
            return
        if getattr(self.host, 'powered', False):            # a running instrument has its nitrogen on (vent and C-trap gas)
            line.open(self.N2_INLET_PA)
            self.note(setup_gas_line=line.ids(), medium='n2', gauge_pa=self.N2_INLET_PA, origin=line.origin)
        self.n2_stores = [
            G.connect_store(G.LineStore(self, line, 'n2', port, self.N2_INLET_PA, self.N2_MIN_PA, kind='counter', attr=attr,
                                        used=attr + '_used', supplied=('_n2_supplied', i), plant_key=key, species='nitrogen',
                                        typical=self.N2_HOSE))
            for i, (port, attr, key) in enumerate((('source_nitrogen', 'source_gas', 'source_nitrogen_mol'),
                                                   ('hcd_nitrogen', 'collision_gas', 'collision_nitrogen_mol')))]

    def _phase(self):
        return getattr(self.host, 'phase', None)

    def check_place(self, c, slot):
        if slot not in KINDS:
            raise WorldError('NO_SLOT', '%s has no slot %r.' % (self.iid, slot))
        if not ({c.family} | set(c.fits)) & {'vial', 'autosampler_vial'}:
            raise WorldError('DOES_NOT_FIT', 'the infusion position of %s takes a 2 mL vial, not %s.' % (self.iid, c.info.get('name') or c.type_id),
                             'pipette the solution into a clean 2 mL vial (vial_2ml_*) first.')
        others = [x for x in self.holding() if x.id != c.id]
        if others:
            raise WorldError('POSITION_OCCUPIED', '%s stands at the infusion position of %s.' % (others[0].id, self.iid),
                             'take it away first (`chemlab robot pick %s`).' % others[0].id)
        if getattr(self.host, 'enabled', False):
            raise WorldError('SOURCE_ON', 'the ion source of %s is on: the infusion syringe is changed with the source off.' % self.iid,
                             '`chemlab run %s source off`, place the vial, then `source on --wait`.' % self.iid)
        if self._busy():
            raise WorldError('MEASURING', '%s is acquiring.' % self.iid, 'wait until the scan ends.')
        liquid, _, v = _liquid_and_volume(c)
        if v < 1e-7:
            raise WorldError('TOO_LITTLE_LIQUID', 'less than 0.1 mL of liquid in %s: the syringe cannot be filled.' % c.id,
                             'put at least about 0.3 mL of the solution into the vial.')

    def check_reach(self, c, slot, verb):
        raise WorldError('AT_SOURCE', '%s stands at the infusion position of %s.' % (c.id, self.iid), 'take it away first.')

    def _template(self, sid, ion):
        key = (sid, ion)
        if key in self.compounds:
            return self.compounds[key]
        comp = E.composition_of(sid)
        pos = ion == '[M+H]+'
        ion_comp = dict(comp)
        ion_comp['H'] = ion_comp.get('H', 0) + (1 if pos else -1)
        z = 1 if pos else -1
        pat = [(m - z * E.ELECTRON_MASS_U, p) for m, p in E.isotope_pattern(ion_comp, merge_u=1e-4, min_abundance=1e-6)]
        mz = E.ion_mz(comp, z, add='H' if pos else None, remove=None if pos else 'H')
        mono = min(pat, key=lambda x: abs(x[0] - mz))
        pat = [(mono[0] if (m, p) == mono else m, p) for m, p in pat]
        tid = 'world_%08x' % self.world.rng.getrandbits(32)
        self.host_call('register_compound', template_id=tid, formula=E.formula_string(comp), element_counts=dict(comp),
                       molar_mass_kg_mol=S.molar_mass(sid), polarity='positive' if pos else 'negative', precursor_type=ion,
                       precursor_mz=mono[0], pattern_mz=[m for m, _ in pat], pattern_probability=[p for _, p in pat],
                       evidence='world/elements.py ion of %s' % sid, name=sid)
        self.compounds[key] = tid
        return tid

    def register(self, c, kind):
        liquid, solid, v = _liquid_and_volume(c)
        solv = E.solvents(liquid, c.temperature_K)
        take = min(v, INFUSION_SYRINGE_M3)
        f = take / v if v > 0 else 0.0
        comps, left = [], []
        for sid, kg in sorted(liquid.items(), key=lambda kv: -kv[1] / S.molar_mass(kv[0])):
            if sid in solv or kg <= 0:
                continue
            ions = esi_ions(sid)
            if not ions:
                left.append(sid)
                continue
            n = kg * f / S.molar_mass(sid)
            for ion in ions:
                if len(comps) >= OT_MAX_COMPONENTS or not (1e-15 <= n <= 1e-3):
                    left.append(sid)
                    break
                comps.append({'template_id': self._template(sid, ion), 'amount_mol': n, '_sid': sid, '_ion': ion})
        if kind == 'blank':
            comps = []
        if kind == 'standard' and len({x['_sid'] for x in comps}) != 1:
            self.note(container=c.id, kind=kind, refused='STANDARD_NOT_SINGLE_COMPOUND', analytes=[x['_sid'] for x in comps])
            self.registered(c, None)
            return ('the operator did not infuse %s as a mass standard: a mass-calibration standard holds one ionizable reference compound '
                    '(found %d)' % (c.id, len({x['_sid'] for x in comps})))
        if kind == 'standard':
            pol = (getattr(self.host, 'method', None) or {}).get('polarity', 'positive')
            comps = [x for x in comps if (x['_ion'] == '[M+H]+') == (pol == 'positive')][:1]
        self.unload(None)
        sid = self.sample_id(c)
        args = {'label': sid, 'kind': kind, 'volume_m3': max(take, 1e-9),
                'components': [{'template_id': x['template_id'], 'amount_mol': x['amount_mol']} for x in comps],
                'accept_transferred_reference': True}
        r = self.ev_invoke('sample.load', args)
        if r.get('status') != 'succeeded':
            code = (r.get('error') or {}).get('code')
            self.note(container=c.id, kind=kind, refused=code)
            self.registered(c, None)
            return 'the Orbitrap did not take the solution (%s)' % code
        took = c.take_liquid(take)
        self.note(container=c.id, registered=sid, kind=kind, components=[{k: x[k] for k in ('template_id', 'amount_mol', '_sid', '_ion')} for x in comps],
                  left_out=left, syringe_m3=take, took_kg=sum(took.values()), solid_left_kg=dict(solid))
        self.registered(c, sid)
        return 'the operator filled the infusion syringe from %s (about %.2f mL) as a %s (sample id %s)' % (c.id, take * 1e6, kind, sid)

    def unload(self, cid=None):
        if not getattr(self.host, 'reservoir', None) and not getattr(self.host, 'volume', 0.0):
            return
        r = self.ev_invoke('sample.unload', {'recipient_id': 'host'})
        self.note(container=cid, unloaded=r.get('status'), error=(r.get('error') or {}).get('code'))

    def on_remove(self, c, slot):
        self.at_probe = None                    # the syringe keeps its filling; the vial goes

    def book_uptake(self, c):
        return 0.0

    def pre_step(self, dt):
        if getattr(self, 'n2_stores', None):                # L6: the lab's nitrogen line, booked by the runtime's clock (gas.LineClock)
            self.inst.host.flush()
            return
        h = self.host
        if getattr(h, 'plant', None) is None:
            return
        used = getattr(h, 'source_gas_used', 0.0) + getattr(h, 'collision_gas_used', 0.0)
        if self.n2_last is not None and used > self.n2_last:
            src = max(0.0, h.plant['source_nitrogen_mol'] - h.source_gas)
            col = max(0.0, h.plant['collision_nitrogen_mol'] - h.collision_gas)
            if src + col > 0:
                self.host_call('supply_gas', source_nitrogen_mol=src, collision_nitrogen_mol=col,
                               evidence='world: the lab nitrogen generator (not a world object)')
                self.n2_supplied += src + col
        self.n2_last = used

    def run_note(self):
        m = getattr(self.host, 'method', None) or {}
        return {'method': {k: m.get(k) for k in ('mode', 'polarity', 'mass_min', 'mass_max', 'resolution', 'precursor_mz')},
                'curve': getattr(self.host, '_selected', None)}

    def result_note(self):
        recs = getattr(self.host, '_records', None) or {}
        last = recs[list(recs)[-1]] if recs else {}
        peaks = []
        for s in (last.get('scans') or [])[:1]:
            for p in sorted(s.get('centroids') or [], key=lambda q: -q['intensity_relative'])[:20]:
                peaks.append({k: p.get(k) for k in ('mass_to_charge_relative', 'raw_mass_to_charge_relative', 'intensity_relative', 'mass_calibrated')})
        return {'result': {'peaks': peaks, 'calibration': last.get('mass_calibration_id')}, 'record_id': last.get('record_id')}


# ======================================================================== Milestone DMA-80 evo (direct mercury)
DMA_IID = 'milestone_dma80'
DMA_SLOTS = 40
DMA_MAX_SOLID_KG = 1.5e-3        # the runtime's mass limit per boat (1.5 g); practice 400-500 mg (application book p.6)
DMA_MAX_LIQUID_M3 = 5e-7         # UBA guideline for direct mercury analysis of solids p.3: 500 uL per boat should not be exceeded
VOLATILE_ON_DECOMPOSITION = ('water', 'nitric_acid', 'hydrochloric_acid', 'hydrogen_peroxide', 'sulfuric_acid', 'acetic_acid')


def reference_template(world, c, iid, tol=0.01):
    """(template id, reference container) when the contents of c are a certified reference solution of the world that iid knows by a
    library template (container info['reference']['runtime_templates'][iid]) - the same mass fractions within ``tol`` - else None."""
    tot = sum(c.masses.values())
    if tot <= 0:
        return None
    for r, ref in world_references(world):
        tid = (ref.get('runtime_templates') or {}).get(iid)
        rt = sum(r.masses.values())
        if not tid or rt <= 0:
            continue
        keys = set(c.masses) | set(r.masses)
        if all(abs(c.masses.get(k, 0.0) / tot - r.masses.get(k, 0.0) / rt) <= tol * max(r.masses.get(k, 0.0) / rt, 1e-12) + 1e-12
               for k in keys):
            return tid, r
    return None


DMA_COVER_BY_HAND = os.environ.get('CHEMLAB_DMA_COVER', '1') == '1'
"""dma-1 row 564 (a proposal; it goes with the gold change row 565): the DMA-80's autosampler dust cover is
opened and closed by the operator (UBA ESB guideline for the DMA-80, s7.4 p.4: "After placing the samples in the crucible, close the
transparent cover of the instrument"; Milestone OEM video, asset sources visual_dust_cover_sheet.jpg 7.2 s: lifted by hand).  On: the
world no longer lifts and closes it itself around a place / pick at the carousel; the agent does (`chemlab run milestone_dma80 open
dust_cover` / `close dust_cover`, the runtime's dust_cover.set made agent-visible, row 564b), and a place / pick at the carousel with the
cover closed is refused (COVER_CLOSED).  CHEMLAB_DMA_COVER=0: as before (the world's operator lifts and closes it)."""


class DMA80Bridge(Bridge):
    """Milestone DMA-80 evo (module doc of world/bridges_quant.py).  Quartz boats (labware.milestone_dma8347_quartz_boat) go into the
    40-position carousel (``pos_0`` ... ``pos_39``, the runtime's slot index; the default lab keeps its blank and NIST 2448 standard
    boats in the first positions).  The operator lifts the autosampler dust cover to put a boat in or take it out and closes it again
    (the runtime's evaluator dust_cover.set; the instrument measures only with it closed).  What a boat is measured as follows from
    what is in it: an empty boat is a blank; a boat holding a certified mercury standard solution of the lab as it is (a container whose
    info['reference'] names the DMA-80's library template, e.g. NIST SRM 1641f) is a standard of that template (vary the volume for the
    calibration levels, as DMA-80 calibrations do); anything else is a sample whose total Hg (every species with Hg, solid and liquid,
    world/elements.py) is the runtime's host_mercury_mass_kg.  The mass fraction result uses the weight the agent enters in the sample
    table (`chemlab run milestone_dma80 load ...`), as the terminal does.  After its run the boat holds only ash: water, acids, organic
    matter and the mercury leave (decomposition at 650-850 C in oxygen; the inorganic rest stays, stated)."""
    slots = dict({'pos_%d' % i: {'fits': ('dma_boat',), 'about': (
        'carousel position %d (the runtime\'s slot index): a Milestone quartz boat (dma_boat_*, quant_rack) holding the weighed solid '
        '(<= about 500 mg) or the pipetted liquid (<= 500 uL); empty boat = blank, a boat of the lab\'s certified Hg standard solution as '
        'it is = standard, anything else = sample; enter the weighed mass in the sample table (`chemlab run %s load NAME --slot N '
        '--mass M`) for a mass fraction; `chemlab run %s measure --slots ...`; the default lab\'s blank and NIST 2448 standard boats '
        'stand in the first positions' % (i, DMA_IID, DMA_IID)) if i == 0 else 'carousel position %d (quartz boat)' % i}
        for i in range(DMA_SLOTS)})
    PASSIVE_SLOTS = tuple('pos_%d' % i for i in range(DMA_SLOTS))

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_rack(world, 'dma_boat', 'tube15', 'tube50')
        self.loaded = {}                # slot index -> container id
        self.seen_records = set(getattr(self.host, '_records', {}) or {})
        if getattr(self.host, 'dust_cover', 0) and getattr(self.host, 'phase', None) != 'running':
            r = self.ev_invoke('dust_cover.set', {'opened': False})      # the lab's set-up: the dust cover closed over the carousel
            self.note(setup_dust_cover_closed=r.get('status'))
        self.feeds = []
        from . import gas as G
        if getattr(G.network(world), 'live', None) and getattr(self.host, 'plant', None):
            # L6 (live lab inventory): the oxygen comes from the lab's oxygen line.  UBA ESB guideline for the DMA-80 s7.1: "the oxygen
            # supply has to be turned on (input pressure 500 kPa)".  What flows is the runtime's own oxygen (its counters: delivered =
            # exhaust + reacted); its finite oxygen inventory becomes the gas in the instrument's line, topped up by what the line gives.
            h = self.host
            f = G.InletFeed(self, 'o2', 'carrier_gas_inlet', self.O2_INLET_PA,
                            counter=lambda: float(self.host.oxygen_exhaust) + float(self.host.oxygen_reacted),
                            give=lambda n: G.give_runtime(self.host, 'oxygen_remaining', 'oxygen_supply_mol', n))
            if f.line is not None:
                f.open_for_setup()
                n = G.set_runtime_buffer(h, 'oxygen_remaining', 'oxygen_supply_mol', self.O2_INLET_PA, self.world.ambient_K)
                self.note(setup_oxygen_line_content_mol=n)
                f.step(0.0)
                self.feeds = [f]

    O2_INLET_PA = 500e3

    def pre_step(self, dt):
        for f in self.feeds:
            f.step(dt)

    @staticmethod
    def _idx(slot):
        return int(slot.split('_')[1]) if slot and slot.startswith('pos_') else None

    def _running(self):
        return getattr(self.host, 'phase', None) == 'running'

    def check_place(self, c, slot):
        super().check_place(c, slot)
        i = self._idx(slot)
        if i is None:
            raise WorldError('NO_SLOT', '%s has no slot %r.' % (self.iid, slot))
        if self._running():
            raise WorldError('SEQUENCE_RUNNING', 'a measurement is running in %s: the carousel turns.' % self.iid, 'wait until it ends.')
        self._need_cover_open('put into')
        if i in (getattr(self.host, 'samples', None) or {}):
            raise WorldError('SLOT_OCCUPIED', 'carousel position %d of %s holds a boat already.' % (i, self.iid),
                             '`chemlab robot look %s` lists the positions; choose a free one.' % self.iid)
        liquid, solid, v = _liquid_and_volume(c)
        if v > DMA_MAX_LIQUID_M3 + 1e-12:
            raise WorldError('TOO_MUCH_LIQUID', 'about %.0f uL of liquid in %s: at most 500 uL go into a DMA-80 boat (it would boil over).' % (
                v * 1e9, c.id), 'pipette 100-500 uL into a clean boat.')
        if c.contents_kg() > DMA_MAX_SOLID_KG:
            raise WorldError('TOO_MUCH_SAMPLE', 'about %.0f mg in %s: a DMA-80 boat takes at most about 500 mg.' % (c.contents_kg() * 1e6, c.id),
                             'weigh 50-500 mg into a clean boat.')

    def check_remove(self, c, slot):
        if self._running():
            raise WorldError('SEQUENCE_RUNNING', 'a measurement is running in %s: the carousel turns.' % self.iid, 'wait until it ends.')
        self._need_cover_open('taken out of')

    def _need_cover_open(self, what):
        """the boats pass the autosampler's dust cover only while it is lifted."""
        if DMA_COVER_BY_HAND and not getattr(self.host, 'dust_cover', 0):
            raise WorldError('COVER_CLOSED', 'the autosampler dust cover of %s is closed: nothing can be %s the carousel.' % (self.iid, what),
                             '`chemlab run %s open dust_cover` first.' % self.iid)

    def check_reach(self, c, slot, verb):
        raise WorldError('NO_ACCESS', '%s is in the %s carousel under the dust cover: take it out to %s it.' % (c.id, self.iid, verb))

    def _cover(self, opened):
        r = self.ev_invoke('dust_cover.set', {'opened': opened})
        return r.get('status') == 'succeeded'

    def on_place(self, c, slot):
        i = self._idx(slot)
        liquid, solid, v = _liquid_and_volume(c)
        mass = c.contents_kg()
        ref = reference_template(self.world, c, self.iid)
        base = {'slot_index': i, 'boat_material': 'quartz', 'reference_fraction': 1.0, 'dry_mass_fraction': None,
                'accept_source_condition_mismatch': True}
        if mass <= 0:
            kind, args = 'blank', dict(base, template_id='', kind='blank', input_form='solid', mass_kg=1e-9, volume_m3=0.0,
                                       host_mercury_mass_kg=None)
        elif ref is not None:
            kind, args = 'standard', dict(base, template_id=ref[0], kind='standard', input_form='liquid' if v > 0 else 'solid',
                                          mass_kg=min(mass, DMA_MAX_SOLID_KG), volume_m3=min(v, 1.5e-6), host_mercury_mass_kg=None)
        else:
            hg = E.element_kg(dict(c.masses)).get('Hg', 0.0)
            kind, args = 'sample', dict(base, template_id='', kind='sample', input_form='liquid' if v > 0 else 'solid',
                                        mass_kg=max(min(mass, DMA_MAX_SOLID_KG), 1e-9), volume_m3=min(v, 1.5e-6), host_mercury_mass_kg=hg)
        if not DMA_COVER_BY_HAND:
            self._cover(True)
        r = self.ev_invoke('sample.load', args)
        if not DMA_COVER_BY_HAND:
            self._cover(False)
        if r.get('status') != 'succeeded':
            code = (r.get('error') or {}).get('code')
            self.note(container=c.id, slot=i, kind=kind, refused=code)
            return 'the operator could not load the boat (%s)' % code
        sid = self.sample_id(c)
        self.loaded[i] = c.id
        self.note(container=c.id, slot=i, registered=sid, kind=kind, args={k: args[k] for k in ('template_id', 'input_form', 'mass_kg',
                                                                                                 'volume_m3', 'host_mercury_mass_kg')},
                  reference=(ref[1].id if ref else None))
        return 'the boat %s is in carousel position %d%s' % (c.id, i, '' if DMA_COVER_BY_HAND else ' (dust cover closed again)')

    def on_remove(self, c, slot):
        i = self._idx(slot)
        if i in (getattr(self.host, 'samples', None) or {}):
            if not DMA_COVER_BY_HAND:
                self._cover(True)
            r = self.ev_invoke('sample.unload', {'slot_index': i, 'recipient_id': 'robot'})
            if not DMA_COVER_BY_HAND:
                self._cover(False)
            self.note(container=c.id, slot=i, unloaded=r.get('status'), error=(r.get('error') or {}).get('code'))
        self.loaded.pop(i, None)

    def post_step(self, dt):
        recs = getattr(self.host, '_records', None) or {}
        for rid in [k for k in recs if k not in self.seen_records]:
            self.seen_records.add(rid)
            r = recs[rid]
            slot = r.get('slot_index', getattr(self.host, 'current_slot', None))
            cid = self.loaded.get(slot)
            reg = next((n for n in reversed(self.notes) if n.get('registered') and n.get('slot') == slot), None)
            kind = r.get('kind') or ((reg or {}).get('kind') if cid else None)
            self.note(measured=self.iid, record_id=rid, slot=slot, container=cid, kind=kind, phase=r.get('status'),
                      result={k: r.get(k) for k in ('mercury_mass_kg', 'mercury_mass_fraction_kg_kg', 'entered_amount_kg',
                                                    'mercury_concentration_kg_m3', 'quality')})
        for i, cid in list(self.loaded.items()):
            s = (getattr(self.host, 'samples', None) or {}).get(i)
            c = self.world.containers.get(cid)
            if s is None or c is None or not s.get('processed') or c.info.get('burnt'):
                continue
            gone = {}
            for sid, kg in list(c.masses.items()):
                if sid in VOLATILE_ON_DECOMPOSITION or E.mass_fractions(sid) is None or 'Hg' in (E.composition_of(sid) or {}) \
                        or (E.composition_of(sid) or {}).get('C'):
                    if 'CO3' in ((S.table().get(sid) or {}).get('formula') or ''):
                        continue                                          # carbonates stay (as the oxide, not modelled: stated)
                    c.add(sid, -kg)
                    c.vented_kg[sid] = c.vented_kg.get(sid, 0.0) + kg
                    gone[sid] = kg
            c.info['burnt'] = True
            self.note(container=cid, slot=i, burnt=gone)

    def records(self, completed=True):
        return [n for n in self.notes if n.get('measured') == self.iid and (not completed or n.get('phase') == 'succeeded')]

    def active(self):
        return self._running()


# ======================================================================== Analytik Jena multi X 2500 (AOX, vertical)
MX_IID = 'jena_multix'
AOX_WATER_M3 = 1e-4               # DIN EN ISO 9562 column method: 100 mL of the acidified water over two activated-carbon columns
AOX_MIN_WATER_M3 = 5e-5           # assumption: at least 50 mL for a column run (a smaller volume is taken whole)
AOX_MIN_HNO3_MOL_M3 = 10.0        # ISO 9562: the water is acidified with nitric acid to pH < 2 (0.01 mol/L HNO3 gives pH 2)
CARBON_LOAD_KG = 1e-4             # two 50 mg columns (the library records: 'two serial 50 mg activated-carbon columns')
HALOGENS = ('Cl', 'Br', 'I')
MX_ABOUT = ('APU column adsorption of the multi X 2500 (vertical AOX set-up, DIN EN ISO 9562 column method; the operator runs the APU and '
            'puts the loaded carbon into the quartz container): one bottle of the water, acidified with HNO3 to pH < 2 (at least 50 mL; '
            '100 mL are passed through two 50 mg activated-carbon columns and washed with nitrate solution, which removes the '
            'inorganic halide); the slot is the row type - `blank` = halogen-free acidified water, `standard` = one of the lab\'s '
            '4-chlorophenol AOX standards as it is, `sample` = an unknown; then `chemlab run %s measure --wait` and `result`' % MX_IID)


class MultiXBridge(Bridge):
    """Analytik Jena multi X 2500 in its default vertical AOX set-up (the automatic boat drive is not installed in this lab: TX / EOX
    of boats are not available - the runtime refuses the horizontal direction without it).  The chemical part of the AOX sample
    preparation is bridged: the operator's APU column adsorption takes up to 100 mL of the acidified water; the adsorbable organic
    halogen (Cl, Br, I of the dissolved organic species, world/elements.py) goes onto the carbon - adsorption taken as complete and the
    nitrate wash as removing all inorganic halide (DIN EN ISO 9562 principle; no breakthrough or recovery losses modelled, stated) -
    and the loaded carbon becomes the runtime's sample (host halogen_moles).  A standard is one of the lab's 4-chlorophenol AOX
    standard solutions (container info['reference']['runtime_templates']['jena_multix'] = the library's column record of that level).
    The water passed through the columns goes to waste (taken from the bottle)."""
    slots = {k: {'fits': None, 'about': MX_ABOUT if k == 'blank' else 'APU column adsorption, measured as a %s (see slot blank)' % k}
             for k in KINDS}
    PASSIVE_SLOTS = KINDS

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.at = None

    def _running(self):
        return getattr(self.host, 'phase', None) == 'running'

    def check_place(self, c, slot):
        if slot not in KINDS:
            raise WorldError('NO_SLOT', '%s has no slot %r.' % (self.iid, slot))
        if self._running():
            raise WorldError('MEASURING', '%s is measuring.' % self.iid, 'wait until the measurement ends.')
        others = [x for x in self.holding() if x.id != c.id]
        if others:
            raise WorldError('APU_OCCUPIED', '%s stands at the APU of %s.' % (others[0].id, self.iid), 'take it away first.')
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s is capped.' % c.id, '`chemlab robot uncap %s` first.' % c.id)
        liquid, solid, v = _liquid_and_volume(c)
        if v < AOX_MIN_WATER_M3:
            raise WorldError('TOO_LITTLE_WATER', 'about %.0f mL in %s: the AOX column method needs about 100 mL (at least 50 mL).' % (v * 1e6, c.id),
                             'bring at least 50 mL (100 mL is the method volume) of the water in a bottle.')
        if not E.is_aqueous(liquid):
            raise WorldError('NOT_AQUEOUS', 'AOX is determined in water: %s holds mainly organic solvent.' % c.id)
        hno3 = liquid.get('nitric_acid', 0.0) / S.molar_mass('nitric_acid') / v
        if hno3 < AOX_MIN_HNO3_MOL_M3:
            raise WorldError('NOT_ACIDIFIED', 'the water in %s is not acidified with nitric acid to pH < 2 (DIN EN ISO 9562: acidify with HNO3 '
                             'before the adsorption).' % c.id, 'add nitric acid (about 0.1 mL of 65 % HNO3 per 100 mL) first.')
        if slot == 'standard' and reference_template(self.world, c, self.iid) is None:
            raise WorldError('NOT_A_STANDARD', '%s is not one of the lab\'s AOX standard solutions as it is.' % c.id,
                             'use a 4-chlorophenol AOX standard bottle of the lab (or measure this water as a sample).')

    def check_remove(self, c, slot):
        if self._running():
            raise WorldError('MEASURING', '%s is measuring.' % self.iid, 'wait until the measurement ends.')

    def check_reach(self, c, slot, verb):
        raise WorldError('AT_APU', '%s stands at the APU of %s.' % (c.id, self.iid), 'take it away first.')

    def on_place(self, c, slot):
        liquid, solid, v = _liquid_and_volume(c)
        take = min(v, AOX_WATER_M3)
        f = take / v
        org = {sid: kg * f for sid, kg in liquid.items() if kg > 0 and (E.composition_of(sid) or {}).get('C')
               and any((E.composition_of(sid) or {}).get(h) for h in HALOGENS) and sid not in E.solvents(liquid, c.temperature_K)}
        moles = {}
        for h, kg in E.element_kg(org).items():
            if h in HALOGENS and kg > 0:
                moles[h] = kg * 1000.0 / E.atomic_weight(h)
        if getattr(self.host, 'sample', None) is not None:
            r = self.ev_invoke('sample.unload', {'recipient_id': 'host'})
            self.note(unloaded=r.get('status'))
        base = {'input_form': 'loaded_carbon', 'mass_kg': CARBON_LOAD_KG, 'volume_m3': 0.0, 'reference_fraction': 1.0,
                'accept_prepared_input': True, 'accept_source_condition_mismatch': True}
        if slot == 'standard':
            tid = reference_template(self.world, c, self.iid)[0]
            args = dict(base, template_id=tid, kind='standard', halogen_moles=[])
        elif slot == 'blank' or not moles:
            args = dict(base, template_id='', kind=slot if slot == 'blank' else 'sample', halogen_moles=[])
            if slot == 'sample':                        # a sample without organic halogen: zero on the carbon
                args['halogen_moles'] = [{'element': 'Cl', 'amount_mol': 0.0}]
        else:
            args = dict(base, template_id='', kind='sample', halogen_moles=[{'element': h, 'amount_mol': n} for h, n in sorted(moles.items())])
        r = self.ev_invoke('sample.load', args)
        if r.get('status') != 'succeeded':
            code = (r.get('error') or {}).get('code')
            self.note(container=c.id, kind=slot, refused=code)
            return 'the operator could not load the AOX columns (%s)' % code
        took = c.take_liquid(take)
        sid = self.sample_id(c)
        self.at = c.id
        self.note(container=c.id, registered=sid, kind=slot, halogen_mol=moles, template=args['template_id'], water_m3=take,
                  took_kg=sum(took.values()))
        return ('the operator passed %.0f mL of %s through the AOX columns (APU, nitrate wash) and put the carbon into the multi X as a %s'
                % (take * 1e6, c.id, slot))

    def on_remove(self, c, slot):
        self.at = None

    def after_invoke(self, cap, args, response):
        if cap == 'measurement.start' and response.get('status') in ('succeeded', 'accepted'):
            reg = next((n for n in reversed(self.notes) if n.get('registered')), None)
            self.run_open = dict(run_started=(reg or {}).get('registered'), container=(reg or {}).get('container'), kind=(reg or {}).get('kind'))
            self.note(**self.run_open)

    def post_step(self, dt):
        ro = getattr(self, 'run_open', None)
        if ro is not None and getattr(self.host, 'phase', None) in ('succeeded', 'failed', 'cancelled'):
            recs = getattr(self.host, '_records', None) or {}
            last = recs[list(recs)[-1]] if recs else {}
            self.note(measured=self.iid, container=ro.get('container'), sample=ro.get('run_started'), kind=ro.get('kind'),
                      phase=self.host.phase, record_id=last.get('record_id') or (list(recs)[-1] if recs else None),
                      result={k: last.get(k) for k in ('chlorine_equivalent_mass_kg', 'blank_corrected_charge_c', 'quality')})
            self.run_open = None

    def records(self, completed=True):
        return [n for n in self.notes if n.get('measured') == self.iid and (not completed or n.get('phase') == 'succeeded')]

    def active(self):
        return self._running()


# ======================================================================== Shimadzu EDX-7200 (energy-dispersive XRF)
EDX_IID = 'shimadzu_edx7200'
EDX_ABOUT = ('sample chamber of the EDX-7200 (the operator opens the lid, puts the sample over the irradiation window and closes it): '
             'a liquid or a powder in a sample cell with its film down (Shimadzu 219-85000-55 X-Cell, xrf_cell_* in quant_rack; '
             'liquids are measured in air or helium, not in vacuum), or a fused bead / pressed pellet in its mould or holder; the slot is '
             'the row type - `blank` = an empty cell or the bare film, `standard` = a calibration standard (its level is the share of '
             'the certified reference in it: `calibrate --levels`), `sample` = an unknown; `chemlab run %s measure --wait`, then '
             '`result`' % EDX_IID)


class EDX7200Bridge(Bridge):
    """Shimadzu EDX-7200 (module doc of world/bridges_quant.py for kinds and references).  What is in the cell / specimen becomes the
    runtime's host-registered sample (shimadzu_edx7200 1.1.1 ``register_template_sample``): element mass fractions of all of it
    (world/elements.py; elements the runtime's line library does not hold, e.g. H, Li, B, C, N, O, are not seen - EDX measures from Na
    on, and light elements through the film poorly: brochure p.7).  Certified references: ``info['reference']`` certificates
    (mg/kg -> mass fractions).  Matrix absorption / enhancement is not modelled (the runtime's matrix_factor stays 1: a calibration
    with matrix-matched standards is what the method needs; stated).  The specimen's phase decides the runtime's input: a liquid in a
    cell is 'liquid' (sealed cup), a dry solid 'powder', a bead / pellet 'solid'."""
    slots = {k: {'fits': None, 'about': EDX_ABOUT if k == 'blank' else 'sample chamber, measured as a %s (see slot blank)' % k} for k in KINDS}
    PASSIVE_SLOTS = KINDS

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_rack(world, 'xrf_cell')
        self.refs_done = set()
        self.run_open = None
        self.at = None

    def _running(self):
        return getattr(self.host, 'phase', None) == 'running'

    def _specimen(self, c):
        try:
            from . import powder as W
            return W.specimen(c)
        except Exception:                                                       # noqa: BLE001 - no powder module: no specimens
            return None

    def check_place(self, c, slot):
        if slot not in KINDS:
            raise WorldError('NO_SLOT', '%s has no slot %r.' % (self.iid, slot))
        if self._running():
            raise WorldError('MEASURING', '%s is measuring.' % self.iid, 'wait until the measurement ends.')
        others = [x for x in self.holding() if x.id != c.id]
        if others:
            raise WorldError('CHAMBER_OCCUPIED', '%s is in the sample chamber of %s.' % (others[0].id, self.iid), 'take it out first.')
        spec = self._specimen(c)
        if c.family != 'xrf_cell' and not spec:
            raise WorldError('DOES_NOT_FIT', 'the EDX-7200 measures a sample cell (xrf_cell_*) or a fused bead / pressed pellet, not %s.'
                             % (c.info.get('name') or c.type_id), 'put the liquid or powder into a clean sample cell (film down) first.')
        if getattr(self.host, 'atmosphere', 'air') == 'vacuum':
            liquid, _, v = _liquid_and_volume(c)
            if v > 0:
                raise WorldError('LIQUID_IN_VACUUM', 'the sample chamber of %s is under vacuum: liquids are measured in air or helium.' % self.iid,
                                 'change the atmosphere (`chemlab call %s atmosphere.set ...`) first.' % self.iid)

    def check_remove(self, c, slot):
        if self._running():
            raise WorldError('MEASURING', '%s is measuring.' % self.iid, 'wait until the measurement ends.')

    def check_reach(self, c, slot, verb):
        raise WorldError('IN_CHAMBER', '%s is in the closed sample chamber of %s.' % (c.id, self.iid), 'take it out first.')

    def _lid(self, opened):
        r = self.ev_invoke('cover.set', {'opened': opened})
        return r.get('status') == 'succeeded'

    def sync_references(self):
        for c, ref in world_references(self.world):
            if ref['id'] in self.refs_done or not ref.get('certified_mg_per_kg'):
                continue
            try:
                self.host_call('register_reference', template_id=ref['id'],
                               element_mass_fractions={el: v * 1e-6 for el, v in ref['certified_mg_per_kg'].items()},
                               evidence=ref.get('evidence') or 'certificate of %s' % c.id, name=ref.get('name') or ref['id'])
                self.note(reference=ref['id'], container=c.id)
            except Exception as exc:                                             # noqa: BLE001
                self.note(reference=ref['id'], refused=str(exc)[:160])
            self.refs_done.add(ref['id'])

    def before_invoke(self, cap, args):
        if cap in ('calibration.fit', 'template.read'):
            self.sync_references()

    def on_place(self, c, slot):
        known = {q.get('element') for q in (getattr(self.host, 'lines', None) or {}).values()}
        mass = c.contents_kg()
        els = E.element_kg(dict(c.masses))
        fr = {el: kg / mass for el, kg in els.items() if el in known and mass > 0 and kg > 0}
        liquid, solid, v = _liquid_and_volume(c)
        spec = self._specimen(c)
        phase = 'solid' if spec else 'liquid' if v > 0 else 'powder'
        d = (spec or {}).get('diameter_m') or (2 * ((c.info.get('interior') or {}).get('radius_m') or 0.0146))
        h = (spec or {}).get('thickness_m') or max(1e-4, min(0.1, (v + sum(m / (S.density(s) or 2000.0) for s, m in solid.items())) /
                                                              (3.14159 * (d / 2) ** 2)))
        if self.host.sample is not None:
            self._lid(True)
            r = self.ev_invoke('sample.unload', {'recipient_id': 'host'})
            self.note(unloaded=r.get('status'))
        tid = ''
        if slot != 'blank':
            tid = 'world_%08x' % self.world.rng.getrandbits(32)
            self.host_call('register_template_sample', template_id=tid, element_mass_fractions=fr,
                           evidence='world ledger of %s: element mass fractions (bridges_quant)' % c.id, name='sample')
        args = {'template_id': tid, 'kind': slot, 'mass_kg': max(1e-6, min(5.0, mass)), 'dimensions_m': [max(d, 1e-5), max(d, 1e-5), h],
                'phase': phase, 'sealed_cup': phase == 'liquid', 'reference_fraction': 1.0, 'matrix_factor': 1.0,
                'accept_conditional_response': True, 'accept_geometric_clearance_assumption': True}
        self._lid(True)
        r = self.ev_invoke('sample.load', args)
        self._lid(False)
        if r.get('status') != 'succeeded':
            code = (r.get('error') or {}).get('code')
            self.note(container=c.id, kind=slot, refused=code)
            return 'the operator could not load %s (%s)' % (c.id, code)
        sid = self.sample_id(c)
        self.at = c.id
        self.note(container=c.id, registered=sid, kind=slot, template=tid, mass_fractions=fr, phase=phase,
                  specimen=(spec or {}).get('kind'))
        return 'the operator put %s into the sample chamber of the EDX-7200 as a %s (lid closed)' % (c.id, slot)

    def on_remove(self, c, slot):
        if self.host.sample is not None:
            self._lid(True)
            r = self.ev_invoke('sample.unload', {'recipient_id': 'host'})
            self._lid(False)
            self.note(container=c.id, unloaded=r.get('status'))
        self.at = None

    def after_invoke(self, cap, args, response):
        if cap == 'measurement.start' and response.get('status') in ('succeeded', 'accepted'):
            reg = next((n for n in reversed(self.notes) if n.get('registered') and n.get('container') == self.at), None)
            self.run_open = dict(run_started=(reg or {}).get('registered'), container=self.at, kind=(reg or {}).get('kind'))
            self.note(**self.run_open)

    def post_step(self, dt):
        ro = self.run_open
        if ro is not None and getattr(self.host, 'phase', None) in ('succeeded', 'failed', 'cancelled'):
            recs = getattr(self.host, '_records', None) or {}
            rid = list(recs)[-1] if recs else None
            last = recs.get(rid) or {}
            self.note(measured=self.iid, container=ro.get('container'), sample=ro.get('run_started'), kind=ro.get('kind'),
                      phase=self.host.phase, record_id=rid, result=[{k: x.get(k) for k in ('element', 'line_id', 'mass_fraction', 'quality')}
                                                                   for x in (last.get('mass_fractions') or [])])
            self.run_open = None

    def records(self, completed=True):
        return [n for n in self.notes if n.get('measured') == self.iid and (not completed or n.get('phase') == 'succeeded')]

    def active(self):
        return self._running()


# ======================================================================== LECO ONH836 (inert-gas fusion O / N / H)
ONH_IID = 'leco_onh836'
ONH_CRUCIBLE = {'graphite_mass_kg': 0.002, 'blank_element_masses_kg': {'O': 1e-9, 'N': 2e-10, 'H': 1e-10}}   # the runtime's example
ONH_ABOUT = ('sample loading head of the ONH836 (raise it first: `chemlab call %s loading.set --loading true`; lower it to drop the '
             'sample into the crucible): `sample` = a folded nickel capsule (ni_capsule_*, quant_rack; LECO 502-822) with the weighed '
             'powder (about 0.1 g), `blank` = an empty folded capsule, `standard` = one pin from the lab\'s LECO titanium pin standard '
             'vial (the operator takes a pin and weighs it); the operator puts a fresh graphite crucible (LECO 782-720) on the electrode '
             'each time the furnace opens; `chemlab run %s measure --wait`, then `result`' % (ONH_IID, ONH_IID))


class ONH836Bridge(Bridge):
    """LECO ONH836 (module doc of world/bridges_quant.py).  A folded capsule with a weighed solid becomes the runtime's host sample
    (leco_onh836 1.0.1 ``register_template_sample``: O, N, H mass fractions of the capsule's contents from world/elements.py, as received)
    when the robot puts it on the raised loading head; lowering the head drops it into the crucible, the fusion releases O as CO, N2
    and H2 - the capsule and its contents leave the world's ledger (the metal stays in the used crucible, an instrument consumable that
    is not a world container).  Standards are the lab's LECO titanium pins: a vial of N pins whose ``info['reference']`` names the
    runtime's library record (LECO 503-xxx); pins are counted items (titanium is not a world substance; their certified O/N/H are the
    library's) of the masses listed in info['pin_masses_kg'].  The operator changes the graphite crucible whenever the furnace opens
    and its crucible was used (the runtime's evaluator crucible.remove / crucible.install; LECO app note 203-821-427: one crucible
    per analysis)."""
    slots = {k: {'fits': None, 'about': ONH_ABOUT if k == 'sample' else 'loading head, as a %s (see slot sample)' % k} for k in KINDS}
    PASSIVE_SLOTS = KINDS

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_rack(world, 'ni_capsule')
        self.at = None
        self.run_open = None
        self.seen = set(getattr(self.host, '_records', {}) or {})

    def _running(self):
        return getattr(self.host, 'phase', None) == 'running'

    def check_place(self, c, slot):
        if slot not in KINDS:
            raise WorldError('NO_SLOT', '%s has no slot %r.' % (self.iid, slot))
        h = self.host
        if self._running():
            raise WorldError('MEASURING', '%s is analysing.' % self.iid, 'wait until the analysis ends.')
        if [x for x in self.holding() if not x.info.get('fused') and x.id != c.id]:
            raise WorldError('HEAD_OCCUPIED', 'something is on the loading head of %s.' % self.iid, 'take it away first.')
        if (h.q.get('loading.position_m') != 0.045 or h.q.get('furnace.opening_m') != 0) if hasattr(h, 'q') else True:
            raise WorldError('HEAD_NOT_RAISED', 'the loading head of %s is not raised (or the furnace is open).' % self.iid,
                             'close the furnace and raise the head: `chemlab call %s loading.set --loading true`.' % self.iid)
        if getattr(h, 'sample', None) is not None and not getattr(h, 'dropped', False):
            raise WorldError('SAMPLE_ON_HEAD', 'a sample is still loaded in %s (not yet analysed).' % self.iid,
                             'analyse it first (`chemlab run %s measure --wait`): it drops into the crucible.' % self.iid)
        if getattr(h, 'sample', None) is not None or getattr(h, '_current_crucible_used', False) or not getattr(h, 'crucible', None):
            raise WorldError('CRUCIBLE_USED', 'the crucible of %s holds the last analysis.' % self.iid,
                             'open the furnace (`chemlab run %s open furnace` or `chemlab call %s furnace.open --opened true`): the operator '
                             'puts a fresh crucible in; close it again.' % (self.iid, self.iid))
        if slot == 'standard':
            ref = (c.info.get('reference') or {})
            if not (ref.get('runtime_templates') or {}).get(self.iid) or not (c.info.get('count') or 0):
                raise WorldError('NOT_A_STANDARD', '%s is not a vial of the lab\'s LECO pin standards (or it is empty).' % c.id)
            return
        if c.family != 'capsule':
            raise WorldError('DOES_NOT_FIT', 'the loading head takes a folded capsule (ni_capsule_*), not %s.' % (c.info.get('name') or c.type_id),
                             'weigh the powder into a nickel capsule and fold it (`chemlab robot recap CAPSULE`).')
        if c.closure and c.cap != 'on':
            raise WorldError('CAPSULE_OPEN', '%s is not folded.' % c.id, '`chemlab robot recap %s` folds it.' % c.id)
        if slot == 'blank' and c.contents_kg() > 0:
            raise WorldError('NOT_EMPTY', 'a blank is an empty capsule; %s holds a sample.' % c.id, 'use an empty folded capsule for the blank.')
        if slot == 'sample' and c.contents_kg() <= 0:
            raise WorldError('EMPTY_CAPSULE', '%s is empty.' % c.id, 'weigh about 0.1 g of the powder into it first.')

    def check_remove(self, c, slot):
        if c.info.get('fused'):
            raise WorldError('FUSED', '%s dropped into the crucible and was fused: nothing is left to take out.' % c.id)
        if self._running():
            raise WorldError('MEASURING', '%s is analysing.' % self.iid, 'wait until the analysis ends.')

    def check_reach(self, c, slot, verb):
        raise WorldError('ON_HEAD', '%s is on the loading head of %s.' % (c.id, self.iid), 'take it away first.')

    def after_invoke(self, cap, args, response):
        ok = response.get('status') in ('succeeded', 'accepted')
        if cap == 'measurement.start' and ok:
            reg = next((n for n in reversed(self.notes) if n.get('registered')), None)
            self.run_open = dict(run_started=(reg or {}).get('registered'), container=(reg or {}).get('container'), kind=(reg or {}).get('kind'))
            self.note(**self.run_open)

    def on_place(self, c, slot):
        if slot == 'standard':
            ref = c.info['reference']
            tid = ref['runtime_templates'][self.iid]
            masses = list(c.info.get('pin_masses_kg') or [1.2e-4])
            k = int(c.info.get('pins_used', 0))
            m = float(masses[k % len(masses)])
            vals = ((getattr(self.host, 'templates', {}) or {}).get(tid) or {}).get('element_mass_fractions') or {}
            args = {'template_id': tid, 'kind': 'standard', 'mass_kg': m, 'declared_elements': [e for e in ('O', 'N', 'H') if vals.get(e) is not None],
                    'mass_basis': 'source_conditioned', 'dry_mass_fraction': None, 'accept_source_condition_mismatch': True}
        elif slot == 'blank':
            args = {'template_id': '', 'kind': 'blank', 'mass_kg': 0.0, 'declared_elements': [], 'mass_basis': 'source_conditioned',
                    'dry_mass_fraction': None, 'accept_source_condition_mismatch': True}
        else:
            mass = c.contents_kg()
            fr = {e: v / mass for e, v in E.element_kg(dict(c.masses)).items() if e in ('O', 'N', 'H')}
            tid = 'world_%08x' % self.world.rng.getrandbits(32)
            self.host_call('register_template_sample', template_id=tid, element_mass_fractions=fr,
                           evidence='world ledger of %s: O/N/H mass fractions (bridges_quant)' % c.id, name='solid')
            args = {'template_id': tid, 'kind': 'sample', 'mass_kg': min(mass, 1e-3), 'declared_elements': ['O', 'N', 'H'],
                    'mass_basis': 'source_conditioned', 'dry_mass_fraction': None, 'accept_source_condition_mismatch': True}
        r = self.ev_invoke('sample.load', args)
        if r.get('status') != 'succeeded':
            code = (r.get('error') or {}).get('code')
            self.note(container=c.id, kind=slot, refused=code)
            return 'the operator could not load it (%s)' % code
        sid = self.sample_id(c)
        if slot == 'standard':
            c.info['pins_used'] = int(c.info.get('pins_used', 0)) + 1
            c.info['count'] = int(c.info.get('count') or 0) - 1
            self.note(container=c.id, registered=sid, kind=slot, template=args['template_id'], pin_mass_kg=args['mass_kg'])
            return ('the operator took a pin (%.1f mg) from %s and put it on the loading head as a standard; the vial stays on the head '
                    'until you take it back' % (args['mass_kg'] * 1e6, c.id))
        self.at = c.id
        self.note(container=c.id, registered=sid, kind=slot, template=args['template_id'], mass_kg=args['mass_kg'],
                  fractions={e: v for e, v in E.element_kg(dict(c.masses)).items() if e in ('O', 'N', 'H')})
        return 'the capsule %s is on the loading head as a %s; lower the head to drop it into the crucible' % (c.id, slot)

    def on_remove(self, c, slot):
        if self.at == c.id:
            self.at = None

    def _swap_crucible(self):
        """The operator: with the furnace fully open and cold, a used crucible goes out and a fresh one goes on the electrode."""
        h = self.host
        if getattr(h, 'phase', None) == 'running' or not hasattr(h, 'q') or h.q.get('furnace.opening_m') != 0.1 or not h._settled() or not h._cold():
            return
        if h.sample is not None and not getattr(h, 'dropped', False):
            return
        if getattr(h, 'crucible', None) and getattr(h, '_current_crucible_used', False):
            r1 = self.ev_invoke('crucible.remove', {'recipient_id': 'crucible_waste'})
            self.note(crucible_removed=r1.get('status'), error=(r1.get('error') or {}).get('code'))
        if not getattr(h, 'crucible', None):
            r2 = self.ev_invoke('crucible.install', dict(ONH_CRUCIBLE))
            self.note(crucible_installed=r2.get('status'), error=(r2.get('error') or {}).get('code'))

    def post_step(self, dt):
        h = self.host
        self._swap_crucible()
        if self.at and getattr(h, 'dropped', False):
            c = self.world.containers.get(self.at)
            if c is not None and not c.info.get('fused'):
                gone = dict(c.masses)
                for sid, kg in gone.items():
                    c.add(sid, -kg)
                    c.vented_kg[sid] = c.vented_kg.get(sid, 0.0) + kg
                c.info['fused'] = True
                c.location = {'instrument': self.iid, 'slot': 'crucible'}
                self.note(container=c.id, fused=gone)
        if self.run_open is not None and getattr(h, 'phase', None) in ('succeeded', 'failed', 'cancelled'):
            recs = getattr(h, '_records', None) or {}
            rid = list(recs)[-1] if recs else None
            last = recs.get(rid) or {}
            self.note(measured=self.iid, container=self.run_open.get('container'), sample=self.run_open.get('run_started'),
                      kind=self.run_open.get('kind'), phase=h.phase, record_id=rid,
                      result={k: last.get(k) for k in ('element_mass_kg', 'element_mass_fractions', 'element_quality', 'sample_mass_kg')})
            self.run_open = None

    def records(self, completed=True):
        return [n for n in self.notes if n.get('measured') == self.iid and (not completed or n.get('phase') == 'succeeded')]

    def active(self):
        return self._running()


# ======================================================================== SEAL AA500 (segmented-flow nutrients)
SFA_IID = 'seal_aa500'
SFA_PORTION_M3 = 1.5e-5            # the operator decants up to 15 mL into the AA500 sample tube (the runtime's sampler cup limit)
SFA_ABOUT = ('sample bench of the AA500 (the operator decants up to 15 mL of an aqueous sample into the instrument\'s sample tube and '
             'books it as a sampler item): put the open sample container here; the reply names the item id - then pour cups with '
             '`chemlab call %s sampler.load --rack A --position N --item_id ID --volume_m3 V` and run the sequence; standards are made '
             'from the instrument\'s own stock solutions (standard.prepare)' % SFA_IID)
NUTRIENT_IONS = {'nitrate_n': ('NO3^-', 'N'), 'nitrite_n': ('NO2^-', 'N'), 'ammonium_n': ('NH4^+', 'N')}
PHOSPHATE_IONS = ('H2PO4^-', 'HPO4^2-', 'PO4^3-')


def nutrient_composition(c):
    """{AA500 species: kg/m3} of the liquid phase of c (SEAL AA500 runtime units): nitrate-N, nitrite-N, ammonium-N (NH4+ and dissolved
    NH3 - the Berthelot channel measures both), orthophosphate-P, silicate-Si (dissolved silica / silicate: none in the world's
    substances so far), iron (total dissolved Fe), free chlorine as Cl2 (hypochlorite), salinity as g of dissolved salts per kg
    (practical-salinity scale taken as g/kg, stated); colour and turbidity are not modelled (0)."""
    liquid, _, v = _liquid_and_volume(c)
    out = {}
    if v <= 0:
        return out, 0.0
    d = E.dissolved_species(c)
    ions = d['ions']
    for key, (ion, el) in NUTRIENT_IONS.items():
        n = ions.get(ion, 0.0)
        if key == 'ammonium_n':
            n += d['molecular'].get('ammonia', 0.0)
        if n > 0:
            out[key] = min(0.5, n * E.atomic_weight(el) * 1e-3 / v)
    p = sum(ions.get(i, 0.0) for i in PHOSPHATE_IONS) + d['molecular'].get('phosphoric_acid', 0.0)
    if p > 0:
        out['phosphate_p'] = min(0.5, p * E.atomic_weight('P') * 1e-3 / v)
    fe = E.element_kg({sid: kg for sid, kg in liquid.items() if sid not in E.solvents(liquid, c.temperature_K)}).get('Fe', 0.0)
    if fe > 0:
        out['iron'] = min(0.5, fe / v)
    if ions.get('ClO^-'):
        out['chlorine'] = min(0.5, ions['ClO^-'] * 70.906e-3 / v)          # free available chlorine as Cl2 (70.906 g/mol)
    salts = sum(kg for sid, kg in liquid.items() if E.ions(sid) and sid not in ('hydrochloric_acid', 'nitric_acid', 'sulfuric_acid'))
    tot = sum(liquid.values())
    if salts > 0 and tot > 0:
        out['salinity'] = min(1000.0, salts / tot * 1000.0)
    return out, v


class AA500Bridge(Bridge):
    """SEAL AA500 (module doc of world/bridges_quant.py).  The AA500 runtime keeps its own sampler items, stock solutions and reagents
    (the default lab provides the EPA-recipe stocks and reagent kits: the runtime's evaluator kit.provide).  The world couples the
    samples: an open container on the sample bench becomes a sampler item (evaluator ``sample.provide``) with the nutrient composition
    of its liquid phase (nutrient_composition); the decanted portion (up to 15 mL) leaves the world container at once.  Cups, runs,
    calibration and peaks are the runtime's."""
    slots = {'bench': {'fits': None, 'about': SFA_ABOUT}}
    PASSIVE_SLOTS = ('bench',)

    def check_place(self, c, slot):
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s is capped.' % c.id, '`chemlab robot uncap %s` first.' % c.id)
        liquid, _, v = _liquid_and_volume(c)
        if v < 2e-6:
            raise WorldError('TOO_LITTLE_LIQUID', 'about %.1f mL in %s: the AA500 sample tube needs a few mL.' % (v * 1e6, c.id))
        if not E.is_aqueous(liquid):
            raise WorldError('NOT_AQUEOUS', 'the AA500 analyses aqueous samples: %s holds mainly organic solvent.' % c.id)

    def on_place(self, c, slot):
        comp, v = nutrient_composition(c)
        take = min(v, SFA_PORTION_M3)
        sid = self.sample_id(c)
        item = 'w_%s' % sid.replace('-', '_')
        r = self.ev_invoke('sample.provide', {'sample_id': item, 'volume_m3': take, 'composition': comp})
        if r.get('status') != 'succeeded':
            code = (r.get('error') or {}).get('code')
            self.note(container=c.id, refused=code)
            return 'the operator could not book the sample (%s)' % code
        took = c.take_liquid(take)
        self.note(container=c.id, registered=sid, item=item, composition=comp, volume_m3=take, took_kg=sum(took.values()))
        self.registered(c, sid)
        return 'the operator decanted %.1f mL of %s into the AA500 sample tube: sampler item %s' % (take * 1e6, c.id, item)

    def records(self, completed=True):
        return [n for n in self.notes if n.get('registered')]


# ======================================================================== Elementar isoprime precisION (EA-IRMS)
IRMS_IID = 'elementar_isoprimeprecision'
IRMS_ABOUT = ('autosampler of the elemental analyzer in front of the isoprime precisION (centrION inlet "ea"; the EA itself - combustion '
              'and gas separation - is not a separate instrument in this lab): a folded tin capsule (qtin_capsule_* in quant_rack) with the weighed '
              'sample; it becomes sample id = the capsule id; inject its gases with `chemlab call %s sample.inject --inlet 1 --species '
              'CO2|N2 --sample_id CAPSULE --amount_mol ...` - the EA burns the whole capsule, so the gas amount is what the capsule '
              'holds, whatever amount you give' % IRMS_IID)
EA_GAS = {'CO2': ('C', 1.0), 'N2': ('N', 0.5), 'SO2': ('S', 1.0), 'H2': ('H', 0.5), 'CO': ('O', 1.0)}   # gas per element atom (EA / TC-EA)


def world_deltas(anchor):
    """The delta values (fractions) of every matter of the world on the international scales: the world carries the IUPAC
    representative isotopic composition (world/elements.py) everywhere - no isotopic variation between substances (stated) - so these
    are the same for every sample: R(sample) / R(scale anchor of the IRMS runtime's library) - 1."""
    pairs = {'13C': ('C', 13, 12, '13C_VPDB'), '15N': ('N', 15, 14, '15N_air'), '18O': ('O', 18, 16, '18O_VSMOW'),
             '2H': ('H', 2, 1, '2H_VSMOW'), '34S': ('S', 34, 32, '34S_VCDT')}
    return {k: E.isotope_ratio(el, a, b) / anchor[key] - 1.0 for k, (el, a, b, key) in pairs.items() if key in anchor}


class IRMSBridge(Bridge):
    """Elementar isoprime precisION with an elemental-analyzer front end (centrION inlet 1 'ea' of the default plant).  A folded tin
    capsule in the EA autosampler is declared to the runtime as a sample (evaluator ``sample.declare``) under its own id with the
    world's delta values (world_deltas: the representative composition - every world sample has the same deltas, e.g. delta13C(VPDB)
    = -32.6 permil and delta15N(Air) = -6.3 permil; a task can ask for the procedure - reference gas, normalisation with the USGS / IAEA
    reference materials, peak sizes, C and N amounts - but not for isotopic differences between samples).  The EA burns the whole
    capsule: an injection of a world capsule's CO2 / N2 carries the capsule's C / N amount (the amount the agent gives is replaced and
    both recorded for the evaluator; EA_GAS), and the capsule's contents leave the ledger at its first injection (combustion gases)."""
    slots = dict({'ea_%d' % i: {'fits': ('capsule', 'tin_capsule'), 'about': IRMS_ABOUT if i == 1 else 'EA autosampler position %d' % i}
                  for i in range(1, 33)})
    PASSIVE_SLOTS = tuple('ea_%d' % i for i in range(1, 33))

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_rack(world, 'tin_capsule')
        self.declared = {}                # capsule id -> {'gas': {species: mol}, 'burnt': bool}

    def _anchor(self):
        import sys
        return getattr(sys.modules.get(type(self.host).__module__), 'ANCHOR', {}) or {}

    def check_place(self, c, slot):
        super().check_place(c, slot)
        if c.closure and c.cap != 'on':
            raise WorldError('CAPSULE_OPEN', '%s is not folded.' % c.id, '`chemlab robot recap %s` folds it.' % c.id)
        if c.contents_kg() <= 0:
            raise WorldError('EMPTY_CAPSULE', '%s is empty.' % c.id, 'weigh the sample into it first.')
        if self.holding(slot):
            raise WorldError('SLOT_OCCUPIED', 'EA autosampler position %s holds a capsule.' % slot)

    def check_reach(self, c, slot, verb):
        raise WorldError('NO_ACCESS', '%s is in the EA autosampler: take it out to %s it.' % (c.id, verb))

    def check_remove(self, c, slot):
        if (self.declared.get(c.id) or {}).get('burnt'):
            raise WorldError('BURNT', '%s burnt in the elemental analyzer: nothing is left to take out.' % c.id)

    def on_place(self, c, slot):
        if c.id in self.declared:
            return 'the EA knows this capsule as sample %s already' % c.id
        mol = E.element_mol(dict(c.masses))
        gas = {sp: mol.get(el, 0.0) * k for sp, (el, k) in EA_GAS.items() if mol.get(el, 0.0) > 0}
        d = world_deltas(self._anchor())
        r = self.ev_invoke('sample.declare', {'sample_id': c.id, 'deltas': d, 'note': 'world capsule (bridges_quant)'})
        if r.get('status') != 'succeeded':
            code = (r.get('error') or {}).get('code')
            self.note(container=c.id, refused=code)
            return 'the EA could not take the capsule (%s)' % code
        self.declared[c.id] = {'gas': gas, 'burnt': False}
        self.note(container=c.id, registered=c.id, deltas=d, gas_mol=gas, mass_kg=c.contents_kg())
        return 'the capsule %s is in the EA autosampler (sample id %s)' % (c.id, c.id)

    def before_invoke(self, cap, args):
        if cap != 'sample.inject' or not isinstance(args, dict):
            return
        cid = args.get('sample_id')
        rec = self.declared.get(cid)
        if not rec:
            return
        true = rec['gas'].get(args.get('species'), 0.0)
        self.note(injection=cid, species=args.get('species'), agent_amount_mol=args.get('amount_mol'), ea_amount_mol=true)
        if true >= 1e-12:
            args['amount_mol'] = min(true, 1e-3)

    def after_invoke(self, cap, args, response):
        if cap == 'sample.inject' and response.get('status') in ('succeeded', 'accepted'):
            cid = (args or {}).get('sample_id')
            rec = self.declared.get(cid)
            c = self.world.containers.get(cid or '')
            if rec and c is not None and not rec['burnt']:
                gone = dict(c.masses)
                for sid, kg in gone.items():
                    c.add(sid, -kg)
                    c.vented_kg[sid] = c.vented_kg.get(sid, 0.0) + kg
                rec['burnt'] = True
                c.info['burnt'] = True
                self.note(container=cid, burnt=gone)


BRIDGES[ICPMS_IID] = ICPMS2030Bridge
BRIDGES[IRMS_IID] = IRMSBridge
BRIDGES[SFA_IID] = AA500Bridge
BRIDGES[ONH_IID] = ONH836Bridge
BRIDGES[EDX_IID] = EDX7200Bridge
BRIDGES[MX_IID] = MultiXBridge
BRIDGES[DMA_IID] = DMA80Bridge
BRIDGES[OT_IID] = OrbitrapBridge
BRIDGES[TOC_IID] = TOCLBridge
BRIDGES[AAS_IID] = ContrAA800Bridge
BRIDGES[ICPE_IID] = ICPE9800Bridge
