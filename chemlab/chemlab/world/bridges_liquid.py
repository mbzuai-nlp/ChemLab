"""Liquid-sample analysis instruments in the material world: a sample from the ledger goes in, the
instrument's runtime measures what is really in it, the instrument's share of the sample leaves the ledger.

* ``hach_dr6000`` UV-Vis (DR6000Bridge): a 10 mm square cuvette (catalog BRAND 759005 PS or Hellma 100-QS quartz) in cell compartment
  (2) with the universal cell adapter (DR6000 manual DOC022.53.90367 p.21).  The cuvette becomes a runtime template sample: every
  absorber of the liquid that has a reference spectrum (NIST UV/Vis curves of the shared spectral library, PhotochemCAD for dyes)
  at its molar concentration in the liquid, 10 mm path - one absorber with register_template_sample, several with the runtime's
  register_template_mixture (fix round J, J3: the sum of their Beer-Lambert absorbances, additivity stated); a liquid without such an
  absorber is a zero (blank) solution.  What the cuvette material does below its window (PS 340-900 nm) and a fill under the
  beam are recorded for the evaluator (the runtime has no cuvette optics).
* ``antonpaar_abbematadvanced`` refractometer (AbbematBridge): the measuring prism is a fixed sample well (``abbemat_prism``):
  about 1 mL is pipetted onto it with the cover open (Abbemat 350/550 manual D22IB001PL-G 12.2 p.84, 12.4 p.85); its liquid
  components that the runtime's nD library holds go in as volume fractions (the runtime mixes them by Lorentz-Lorenz); an aqueous
  sucrose solution goes in through the runtime's load_aqueous_solution (fix round J, J6: OIV OENO 21/2004 / ICUMSA sugar tables);
  other dissolved solids are left out (noted); the runtime's cleaning empties the well.
* ``antonpaar_dma5002`` density meter (DMA5002Bridge): a 2 mL Luer syringe (Anton Paar mat. no. 51974, catalog family syringe)
  set on the filling adapter injects its whole content into the U-tube (``dma_u_tube``; DMA M manual C76IB003EN-U p.37-38: a 2 mL
  syringe, approx. 1 mL into a clean dry cell, inject the entire sample, leave the syringe connected during the measurement).
  A pure library liquid goes in under its own runtime record (sample.configure); a mixture through the runtime's trusted-host fill
  ``load_mixture`` (fix round J, J1): the runtime computes its density at the cell temperature - ethanol-water by the OIML R 22
  alcoholometric formula (with the excess volume of mixing), any other mixture by ideal volume additivity of the runtime's own
  component densities (stated); a component the density library lacks goes in with the world's density (no expansion).
* ``metrohm_914`` pH / conductivity meter (M914Bridge): a beaker under the electrode stand; the meter's scene gets the beaker's
  solution every time it changes: a NIST pH buffer or KCl conductivity standard when the composition is one (molality within
  2 %), else a solution of the acid-base components of the shared pKa library and strong electrolytes (ideal charge balance
  inside the runtime, activity coefficients 1).
* ``metrohm_899`` Karl Fischer coulometer (KF899Bridge): a syringe set on the septum of the titration cell injects its liquid;
  the water in it goes to the runtime (trusted-host ``inject_sample``, fix round J: it adds to the water already in the anolyte) -
  the 899 manual p.29-31: weigh the syringe, inject through the septum, weigh again, enter the difference as the sample size.
* ``jasco_p4200`` polarimeter (P4200Bridge): the JASCO cylindrical glass cell 10 mm x 100 mm (1103-4206, scripts/labware/
  polarimeter_cells.py), filled completely, laid into the holder with the lid open: its solution is registered (sample.register:
  the rotation library's record of its optically active solute at its kg/m3, else a cell without an optically active solute, which
  the runtime measures as whatever run the agent starts - zero, or a sample reading about 0 deg (fix round J, J2)) and loaded; the
  lab's certified quartz control plate stands in the holder whenever no cell is there (calibration).

The sample consumables (syringes, cuvettes, the polarimeter cell) are stocked in the analytical room's drawer (layout.EXTRA_PLACES
'analysis_drawer', ``stock_drawer``), not in the glassware cabinet.

Every refusal says what the manual says; the agent sees the notes in its place / fill replies and ``chemlab robot look INST``.
"""
import math

from . import substances as S
from . import written as NW
from . import unitops as U
from .bridges import BRIDGES, Bridge, _num
from .ledger import Container
from .world import WorldError

P_ATM = S.P_ATM_PA


def _liquid(c):
    return c.phases()[0]


def _liquid_volume_m3(parts):
    return sum(m / (S.density(sid) or 1000.0) for sid, m in parts.items())


def _internal(world, cid, iid, slot, name, capacity_m3, label):
    """A fixed sample space of an instrument (a prism well, a U-tube) as a ledger container the robot can pipette onto but not
    pick up; not in the labware catalog (it is part of the instrument)."""
    c = world.containers.get(cid)
    if c is not None:
        return c
    c = Container(cid, 'instrument_part.%s' % cid, capacity_m3=capacity_m3, empty_mass_kg=0.0, closure=None,
                  location={'instrument': iid, 'slot': slot}, label=label, temperature_K=world.ambient_K, family='instrument_sample_space',
                  info={'graspable': False, 'name': name, 'brim_capacity_m3': capacity_m3, 'interior': {}, 'part_of': iid})
    world.containers[cid] = c
    return c


SYRINGE_TYPE = 'labware.antonpaar_syringe_2ml_luer_51974'     # scripts/labware/syringes.py
DRAWER = 'analysis_drawer'                                     # layout.EXTRA_PLACES: the analytical room's consumables drawer
DRAWER_STOCK = {   # what the drawer holds at the start of the day (layout.EXTRA_PLACES comment), by the instrument that needs it
    'syringe': ('syringe_2ml', SYRINGE_TYPE, ['D1', 'D2', 'D3', 'D4', 'D5', 'D6']),      # DMA M accessory kit (Table 5-1 p.11)
    'cuvette_ps': ('cuvette_ps', 'labware.brand_ps_macro_cuvette_759005', ['D7', 'D8', 'D9', 'D10']),   # from the pack cons_cuvettes_ps
    'cuvette_qs': ('cuvette_qs', 'labware.hellma_100_10_40_quartz_cuvette', ['D11', 'D12', 'D13', 'D14']),  # the case cons_cuvettes_quartz
    'polarimeter_cell': ('polarimeter_cell', 'labware.jasco_cylindrical_glass_cell_10x100', ['D15']),   # the P-4200's standard cell
}


def stock_drawer(world, *what):
    """Put the drawer's clean, empty consumables of kinds ``what`` (DRAWER_STOCK) into the ledger: <prefix>_1 ... one per position
    (not in the glassware cabinet, which task worlds need); nothing for a type the catalog lacks."""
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


def _empty_into_waste(c):
    """Take everything out of container c (the instrument's waste), return {sid: kg}."""
    out = dict(c.masses)
    for sid in list(c.masses):
        c.add(sid, -c.masses[sid])
    return out


# ======================================================================== Hach DR6000 UV-Vis
CUVETTE_WINDOW_M = {      # usable wavelength range of the catalog's cuvettes (catalog sources: maker data)
    'labware.brand_ps_macro_cuvette_759005': (340e-9, 900e-9),      # BRAND 759005 '340-900 nm' (catalog source brand_759005)
    'labware.hellma_100_10_40_quartz_cuvette': (200e-9, 2500e-9),   # Hellma 100-QS '200-2500 nm' (catalog source hellma_100_10_40)
}
CUVETTE_PATH_M = 0.010         # both catalog cuvettes: 'light path 10 mm' (catalog sources)
CUVETTE_MIN_FILL_M3 = 2.5e-6   # BRAND 759005 fill range 2.5-4.5 mL (catalog source); assumption: the DR6000 beam crosses a 10 mm cell
                               # at the height a 2.5 mL fill reaches, for the Hellma cell too (its beam height is not published)
DR_LID_LOAD_RAD = math.pi / 3  # the runtime's loading clearance (cover at least 60 degrees open)
PCAD_BY_SUBSTANCE = {'rose_bengal': 'Rose bengal', 'biphenyl': 'Biphenyl', 'naphthalene': 'Naphthalene', 'toluene': 'Toluene',
                     'phenol': 'Phenol'}     # PhotochemCAD records the world's substances have (only used without a NIST curve)


class DR6000Bridge(Bridge):
    slots = {'cell': {'fits': ('cuvette_12p5',),
                      'about': 'cell compartment (2) with the universal cell adapter: 10 mm square cells (DR6000 manual p.21); open the '
                               'cover to put a cuvette in or take it out, close it to read; fill at least 2.5 mL (BRAND 759005: 2.5-4.5 mL) '
                               'or the beam passes over the liquid; BRAND 759005 PS cuvettes transmit 340-900 nm only, the Hellma 100-QS '
                               'quartz cells 200-2500 nm; Single Wavelength: zero on a cell of the solvent, then read the sample cell '
                               '(manual p.103)'}}
    PASSIVE_SLOTS = ('cell',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_drawer(world, 'cuvette_ps', 'cuvette_qs')

    def _templates(self):
        from ..hosts import import_runtime
        return import_runtime('scripts.basic40_templates.hach_dr6000')

    def _lid_open(self):
        return (_num(self.ev('lid.angle_rad').get('lid.angle_rad')) or 0.0) >= DR_LID_LOAD_RAD - 1e-9

    def check_place(self, c, slot):
        super().check_place(c, slot)
        if not self._lid_open():
            raise WorldError('LID_CLOSED', 'the cell compartment cover of %s is closed.' % self.iid,
                             'open it first: `chemlab run %s open lid`.' % self.iid)

    def check_remove(self, c, slot):
        if not self._lid_open():
            raise WorldError('LID_CLOSED', 'the cell compartment cover of %s is closed.' % self.iid,
                             'open it first: `chemlab run %s open lid`.' % self.iid)

    def check_reach(self, c, slot, verb):
        if not self._lid_open():
            raise WorldError('LID_CLOSED', 'the cuvette is inside %s under the closed cover.' % self.iid, 'open the cover first.')

    def template_of(self, sid):
        """(template id, peak molar absorption m2/mol) of a ledger substance, or (None, None)."""
        T = self._templates()
        cid = T.common.resolve_compound_id(sid)
        if cid is not None and T.common.uv_curve(cid) is not None:
            return cid, max(T.common.uv_curve(cid)['epsilon_m2_mol'])
        name = PCAD_BY_SUBSTANCE.get(sid)
        if name:
            for tid, rec in T._pcad().items():
                if rec.get('name') == name:
                    return tid, max(rec['epsilon_m2_mol'])
        return None, None

    def register(self, c):
        liquid = _liquid(c)
        vol = _liquid_volume_m3(liquid)
        if not liquid or vol <= 0:
            self.note(container=c.id, registered=None, why='empty')
            self.registered(c, None)
            return '%s is empty' % c.id
        sid = self.sample_id(c)
        absorbers, left_out = [], []
        for s, kg in liquid.items():
            tid, eps = self.template_of(s)
            if tid is None:
                continue
            conc = kg / S.molar_mass(s) / vol
            absorbers.append((eps * conc, s, tid, conc))
        absorbers.sort(reverse=True)
        beam = vol >= CUVETTE_MIN_FILL_M3 - 1e-12
        truth = {'container': c.id, 'cuvette': c.type_id, 'liquid_m3': vol, 'beam_in_liquid': beam}
        cmax = self._templates().MAX_CONCENTRATION_MOL_M3
        if absorbers and beam and all(a[3] <= cmax for a in absorbers) and len(absorbers) > 1:
            # several absorbers: the runtime's mixture cuvette (fix round J, J3) - the sum of their Beer-Lambert absorbances
            comps = [{'template_id': tid, 'concentration_mol_m3': conc} for _, _, tid, conc in absorbers]
            self.host_call('register_template_mixture', sample_id=sid, components=comps, path_length_m=CUVETTE_PATH_M, truth=truth)
            reg = {'kind': 'mixture', 'substances': [a[1] for a in absorbers], 'components': comps}
        elif absorbers and beam and absorbers[0][3] <= cmax:
            _, main, tid, conc = absorbers[0]
            self.host_call('register_template_sample', sample_id=sid, template_id=tid, concentration_mol_m3=conc,
                           path_length_m=CUVETTE_PATH_M, truth=truth)
            reg = {'kind': 'template', 'substance': main, 'template_id': tid, 'concentration_mol_m3': conc}
        else:
            # no absorber (a zero solution), or the beam over the liquid / an absorber beyond the runtime's range: no absorbance
            self.host_call('register_sample', sample_id=sid, kind='blank' if not absorbers else 'sample', peaks=[],
                           baseline_absorbance=0.0, truth=truth)
            reg = {'kind': 'blank' if not absorbers else 'no_signal', 'why': None if not absorbers else
                   ('beam above the liquid' if not beam else 'concentration beyond the runtime range')}
            left_out = [a[1] for a in absorbers]
        self.note(container=c.id, registered=sid, composition=reg, left_out=left_out, cuvette=c.type_id, liquid_m3=vol, beam_in_liquid=beam)
        self.registered(c, sid)
        extra = '' if beam else ' (only %.2g mL in it: below 2.5 mL the light beam passes over the liquid)' % (vol * 1e6)
        return 'the DR6000 knows this cuvette as sample %s (`chemlab run %s load %s`)%s' % (sid, self.iid, sid, extra)

    def _registry(self):
        ev = self.ev('sample.loaded', 'sample.id')
        return [self.inst.host.host._samples], (ev.get('sample.id') if ev.get('sample.loaded') else None)

    def on_place(self, c, slot):
        return self.register(c)

    def on_fill(self, c, slot):
        self.register(c)

    def on_remove(self, c, slot):
        ev = self.ev('sample.loaded', 'sample.id')
        if ev.get('sample.loaded') and ev.get('sample.id') in (self.registrations.get(c.id) or []):
            from ..labbackend import OPERATOR
            r = self.world.backend._invoke_raw(self.inst, OPERATOR, 'sample.unload', {}, self.request_id('unload'))
            self.note(container=c.id, unloaded=r.get('status'), error=(r.get('error') or {}).get('code'))

    # ---------------------------------------------------------------- measurement record (evaluator)
    MEASURE_CAPS = ('reading.zero', 'reading.read', 'spectroscopy.measure')

    def before_invoke(self, cap, args):
        if cap == 'sample.load':
            self.retire_stale()

    def after_invoke(self, cap, args, response):
        if cap not in self.MEASURE_CAPS or response.get('status') not in ('succeeded', 'accepted'):
            return
        ev = self.ev('sample.loaded', 'sample.id', 'dr.result', 'dr.zero', 'dr.mode', 'measurement.spectrum')
        sid = ev.get('sample.id') if ev.get('sample.loaded') else None
        reg = next((n for n in self.notes if n.get('registered') == sid), None) if sid else None
        res = ev.get('dr.result') if cap == 'reading.read' else ev.get('dr.zero') if cap == 'reading.zero' else None
        wls = []
        if isinstance(res, dict):
            wls = [w for w in (res.get('wavelengths_m') or [res.get('wavelength_m')]) if isinstance(w, (int, float))]
        sp = ev.get('measurement.spectrum') if cap == 'spectroscopy.measure' else None
        if isinstance(sp, dict):
            wls = [min(sp.get('wavelength_m') or [0.0]), max(sp.get('wavelength_m') or [0.0])]
        cuv = (reg or {}).get('cuvette')
        lo, hi = CUVETTE_WINDOW_M.get(cuv, (0.0, 1.0))
        self.note(measured=cap, sample=sid, container=(reg or {}).get('container'), cuvette=cuv,
                  wavelengths_m=wls, window_ok=bool(wls) and all(lo - 1e-12 <= w <= hi + 1e-12 for w in wls),
                  beam_in_liquid=(reg or {}).get('beam_in_liquid'), result=res if isinstance(res, dict) else None)


# ======================================================================== Anton Paar Abbemat refractometer
ABBEMAT_PRISM_M3 = 2e-6        # the runtime's largest sample volume on the prism (sample.configure volume_m3 <= 2e-6 m3)
ABBEMAT_LID_OPEN_RAD = 1.4     # the runtime's rule: sample application with the lid at least 1.4 rad open
PRISM_ID = 'abbemat_prism'


class AbbematBridge(Bridge):
    slots = {'prism': {'fits': ('instrument_sample_space',),
                       'about': 'measuring prism (sample well %s): open the cover, pipette about 1 mL onto the prism so that it covers the '
                                'measuring surface at least 1 mm high, close the cover, measure (Abbemat manual 12.2 p.84, 12.4 p.85); clean '
                                'the prism (`clean`) before the next sample' % PRISM_ID}}
    PASSIVE_SLOTS = ('prism',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._reg_m3 = None
        self.to_waste_kg = {}                            # what left the prism into the instrument's waste
        well = _internal(world, PRISM_ID, iid, 'prism', 'measuring prism of the Abbemat Advanced (sample well)', ABBEMAT_PRISM_M3,
                         'measuring prism of the refractometer')
        rem = _num(self.ev('sample.remaining_m3').get('sample.remaining_m3')) or 0.0
        if rem > 1e-15 and not well.masses:             # the default lab's sample on the prism (setup sample.configure): in the ledger too
            fr = getattr(self.inst.host.host, 'remaining', None) or {}
            for sid, v in fr.items():
                if S.known(sid):
                    well.add(sid, v * (S.density(sid) or 1000.0))
            self._reg_m3 = rem
        self.well = well

    def _rt(self):
        return self.host

    def _lid_open(self):
        return (_num(self.ev('lid.angle_rad').get('lid.angle_rad')) or 0.0) >= ABBEMAT_LID_OPEN_RAD - 1e-9

    def library(self):
        return self._rt().templates

    def check_place(self, c, slot):
        raise WorldError('DOES_NOT_FIT', 'the measuring prism of %s is part of the instrument: nothing is set on it.' % self.iid,
                         'pipette about 1 mL of the sample onto it: `chemlab robot pipette --from CONTAINER --to %s --volume 1mL` '
                         '(cover open).' % PRISM_ID)

    def check_reach(self, c, slot, verb):
        if verb == 'pipette' and not self._lid_open():
            raise WorldError('LID_CLOSED', 'the cover of %s is closed over the prism.' % self.iid,
                             'open it first: `chemlab run %s open lid`.' % self.iid)
        if c.masses:
            raise WorldError('PRISM_NOT_CLEAN', 'a sample is on the prism of %s: it is neither pipetted off nor topped up.' % self.iid,
                             'clean the prism first: `chemlab run %s clean` (12.4 p.85: the prism must be clean before a measurement).'
                             % self.iid)

    def check_fill(self, c, slot):
        ev = self.ev('power.enabled', 'sample.remaining_m3', 'cleaner.remaining_m3', 'cycle.phase')
        if not ev.get('power.enabled'):
            raise WorldError('POWER_OFF', '%s is switched off.' % self.iid, '`chemlab run %s power on` first.' % self.iid)
        if ev.get('cycle.phase') == 'running':
            raise WorldError('BUSY', '%s is measuring or cleaning.' % self.iid, 'wait for it to finish.')
        if (_num(ev.get('sample.remaining_m3')) or 0.0) > 1e-15 or c.masses:
            raise WorldError('PRISM_NOT_CLEAN', 'a sample is still on the prism of %s.' % self.iid,
                             'clean it first: `chemlab run %s clean` (the manual: the prism must be clean before a measurement, 12.4 p.85).'
                             % self.iid)
        if (_num(ev.get('cleaner.remaining_m3')) or 0.0) > 1e-15:
            raise WorldError('PRISM_NOT_CLEAN', 'cleaning liquid is still on the prism of %s.' % self.iid, 'let the cleaning finish.')

    AQUEOUS_SOLUTES = ('sucrose',)      # the runtime's load_aqueous_solution systems with cited data (fix round J, J6: OIV/ICUMSA sugar tables)

    def on_fill(self, c, slot):
        liquid = _liquid(c)
        lib = self.library()
        known = {sid: m / (S.density(sid) or 1000.0) for sid, m in liquid.items() if sid in lib and lib[sid].get('runtime_eligible')}
        other = {sid: m for sid, m in liquid.items() if sid not in known}
        vol_all = _liquid_volume_m3(liquid)
        solutes = [sid for sid in liquid if sid in self.AQUEOUS_SOLUTES]
        if len(solutes) == 1 and set(liquid) == {'water', solutes[0]}:
            # an aqueous solution of a dissolved solid with cited refractive-index data: the runtime's trusted-host fill
            w = liquid[solutes[0]] / (liquid[solutes[0]] + liquid['water'])
            vol = min(ABBEMAT_PRISM_M3, max(70e-9, vol_all))
            args = {'solute_id': solutes[0], 'mass_fraction': w, 'volume_m3': vol}
            try:
                self.host_call('load_aqueous_solution', **args)
                ok, err = True, None
            except Exception as exc:                                  # the runtime's refusal (ActionRejected)
                ok, err = False, {'code': str(exc), 'message': getattr(exc, 'detail', None) or str(exc)}
            self._reg_m3 = vol if ok else None
            self.note(container=c.id, registered='prism' if ok else None, args=args, solution=True, left_out=[],
                      error=err, t_fill=self.world.backend.now())
            return
        if not known:
            self.note(container=c.id, registered=None, left_out=sorted(other))
            return
        tot = sum(known.values())
        fractions = {sid: v / tot for sid, v in known.items()}
        vol = min(ABBEMAT_PRISM_M3, max(70e-9, vol_all))
        main = max(fractions, key=fractions.get)
        args = {'volume_fractions': fractions, 'volume_m3': vol, 'matrix_id': main, 'contamination_fraction': 0.0}
        r = self.ev_invoke('sample.configure', args)
        ok = r.get('status') == 'succeeded'
        self._reg_m3 = vol if ok else None
        self.note(container=c.id, registered='prism' if ok else None, args=args, left_out=sorted(other),
                  error=None if ok else (r.get('error') or {}), t_fill=self.world.backend.now())

    def environment(self, c, slot):
        T = _num(self.ev('thermal.temperature_k').get('thermal.temperature_k')) or self.world.ambient_K
        return {'temperature_K': T, 'evaporation': 'bridge'}     # the runtime holds the volume (no evaporation model on the prism)

    def post_step(self, dt):
        res = getattr(self._rt(), 'result', None)
        key = ((res or {}).get('index'), (res or {}).get('temperature_k'), getattr(self._rt(), 'operation_id', None))
        if res and res.get('index') is not None and key != getattr(self, '_last_result', None):
            self._last_result = key
            last = next((n for n in reversed(self.notes) if 'args' in n), None)
            self.note(measured='refractive_index', index=res.get('index'), temperature_k=res.get('temperature_k'),
                      container=(last or {}).get('container'), fractions=((last or {}).get('args') or {}).get('volume_fractions'))
        if self._reg_m3 is None or not self.well.masses:
            return
        rem = _num(self.ev('sample.remaining_m3').get('sample.remaining_m3')) or 0.0
        if rem <= 1e-15:
            gone = _empty_into_waste(self.well)
            self._reg_m3 = None
            self.note(cleaned=True, to_waste_kg=gone)
            for sid, kg in gone.items():
                self.to_waste_kg[sid] = self.to_waste_kg.get(sid, 0.0) + kg
        elif rem < self._reg_m3 * (1 - 1e-9):
            f = rem / self._reg_m3
            for sid in list(self.well.masses):
                kg = self.well.masses[sid] * (1 - f)
                self.well.add(sid, -kg)
                self.to_waste_kg[sid] = self.to_waste_kg.get(sid, 0.0) + kg
            self._reg_m3 = rem

    def mass_records(self):
        """Evaluator books (tests_world/test_mass_balance): the sample cleaned off the prism is in the instrument's waste."""
        return {'stores': dict(self.to_waste_kg)}


# ======================================================================== Anton Paar DMA 5002 density meter
U_TUBE_ID = 'dma_u_tube'
SYRINGE_FAMILY = 'syringe'
DMA_MIN_FILL_M3 = 1e-6         # DMA M manual p.37: 'If the measuring cell is clean and dry, you need approx. 1 mL of sample'
DMA_MAX_FILL_M3 = 5e-6         # the runtime's largest sample volume (sample.configure volume_m3 <= 5e-6 m3)


class DMA5002Bridge(Bridge):
    slots = {'inlet': {'fits': (SYRINGE_FAMILY,), 'port': 'luer',          # the Luer inlet adapter (no needle on the syringe)
                       'about': 'sample inlet adapter (Luer): a filled 2 mL Luer syringe set here injects its entire content into the clean, dry '
                                'U-tube (approx. 1 mL needed; leave the syringe connected during the measurement; DMA M manual p.37-38)'},
             'cell': {'fits': ('instrument_sample_space',), 'about': 'the oscillating U-tube (%s): emptied by `clean`' % U_TUBE_ID}}
    PASSIVE_SLOTS = ('inlet', 'cell')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._reg_kg = None
        self.to_waste_kg = {}                            # what left the U-tube into the instrument's waste
        stock_drawer(world, 'syringe')
        cell = _internal(world, U_TUBE_ID, iid, 'cell', 'oscillating U-tube of the DMA 5002', DMA_MAX_FILL_M3, 'measuring cell of the density meter')
        rt = self._rt()
        if rt.cell_kg > 1e-12 and not cell.masses and rt.sid and S.known(rt.sid):     # the default lab's ethanol in the cell
            cell.add(rt.sid, rt.cell_kg)
            self._reg_kg = rt.cell_kg
        self.cell = cell

    def _rt(self):
        return self.host                                 # the runtime object (pending clock steps flushed)

    def _dma_module(self):
        from ..hosts import import_runtime
        return import_runtime('asset_runtime.antonpaar_dma5002')

    def check_place(self, c, slot):
        if slot == 'cell':
            raise WorldError('DOES_NOT_FIT', 'the U-tube is inside %s: samples go in through the inlet with a syringe.' % self.iid,
                             'fill a 2 mL syringe and set it on %s:inlet.' % self.iid)
        if c.family != SYRINGE_FAMILY:
            raise WorldError('DOES_NOT_FIT', '%s:inlet takes a Luer syringe, not %s (DMA M manual p.37).' % (self.iid, c.info.get('name')),
                             'draw the sample into a 2 mL syringe (pipette into syringe_2ml_*) and set the syringe on the inlet.')
        rt = self._rt()
        if not rt.powered:
            raise WorldError('POWER_OFF', '%s is switched off.' % self.iid, '`chemlab run %s power on` first.' % self.iid)
        if rt.phase == 'running':
            raise WorldError('BUSY', '%s is measuring or cleaning.' % self.iid, 'wait for it to finish.')
        if rt.cell_kg > 1e-12 or rt.cleaner_remaining_kg > 1e-12 or self.cell.masses:
            raise WorldError('CELL_NOT_EMPTY', 'the U-tube of %s still holds the previous sample or cleaning liquid.' % self.iid,
                             'clean it first (`chemlab run %s clean`): the cell must be clean and dry before filling (manual p.38).' % self.iid)
        vol = _liquid_volume_m3(_liquid(c))
        if vol < DMA_MIN_FILL_M3 - 1e-12:
            raise WorldError('TOO_LITTLE_SAMPLE', '%s holds %.2g mL; the U-tube needs approx. 1 mL to fill (DMA M manual p.37).' % (c.id, vol * 1e6),
                             'draw at least 1 mL into the syringe.')

    def check_remove(self, c, slot):
        if slot == 'inlet' and self._rt().phase == 'running' and self._rt().operation == 'measurement':
            raise WorldError('MEASURING', 'the measurement is running: leave the syringe in the filling position until it ends '
                                          '(DMA M manual p.38).', 'wait for the result, then take the syringe off.')

    def check_fill(self, c, slot):
        if slot == 'cell':
            raise WorldError('NO_ACCESS', 'the U-tube is filled through the Luer inlet only.', 'use a syringe on %s:inlet.' % self.iid)
        raise WorldError('NO_ACCESS', 'the syringe is connected to the inlet: fill it before setting it on.', 'take it off first.')

    def check_reach(self, c, slot, verb):
        if slot == 'cell':
            raise WorldError('NO_ACCESS', 'the U-tube is inside the instrument.', 'it is emptied with `chemlab run %s clean`.' % self.iid)
        if verb == 'pipette':
            raise WorldError('NO_ACCESS', 'the syringe is connected to the inlet adapter of %s.' % self.iid, 'take it off first.')

    # ---------------------------------------------------------------- densities (the runtime's model: asset_runtime.antonpaar_dma5002)
    def foreign_densities(self, parts):
        """{substance: kg/m3} of the components the runtime's density library lacks (the world's one-temperature density)."""
        lib = self._rt().templates
        return {sid: float(S.density(sid) or 1000.0) for sid in parts if not (lib.get(sid) and lib[sid].get('runtime_eligible'))}

    def mixture_density(self, parts, T):
        """kg/m3 of the liquid parts {sid: kg} at T by the runtime's own mixture model (what an ideal instrument reads)."""
        return self._dma_module().mixture_density(self._rt().templates, parts, T, self.foreign_densities(parts))[0]

    def on_place(self, c, slot):
        liquid = _liquid(c)
        vol = _liquid_volume_m3(liquid)
        moved = c.take_liquid(vol + 1e-12)
        self.cell.put(moved)
        self.cell.temperature_K = c.temperature_K
        tot = sum(moved.values())
        main = max(moved, key=moved.get)
        lib = self._rt().templates
        volume = min(DMA_MAX_FILL_M3, max(DMA_MIN_FILL_M3, vol))
        if moved[main] >= 0.999 * tot and main in lib and lib[main].get('runtime_eligible'):
            args = {'substance_id': main, 'volume_m3': volume, 'bubble_fraction': 0.0, 'contamination_fraction': 0.0}
            r = self.ev_invoke('sample.configure', args)
            ok, rid, how = r.get('status') == 'succeeded', main, 'library record'
            err = None if ok else (r.get('error') or {})
        else:
            args = {'composition_kg': dict(moved), 'volume_m3': volume, 'foreign_densities_kg_m3': self.foreign_densities(moved),
                    'bubble_point_k': U.bubble_point(self.cell), 'label': 'from %s' % c.id}
            try:
                out = self.host_call('load_mixture', **args)
                ok, rid, how, err = True, out['sample_id'], 'runtime mixture (%s)' % out['model'], None
            except Exception as exc:                                  # the runtime's refusal (ActionRejected / ValueError)
                ok, rid, how = False, None, 'runtime mixture'
                err = {'code': str(exc), 'message': getattr(exc, 'detail', None) or str(exc)}
        self._reg_kg = self._rt().cell_kg if ok else None
        truth = {T: self.mixture_density(moved, T) for T in (288.15, 293.15, 298.15)}
        self.note(container=c.id, injected_kg=moved, registered=rid if ok else None, how=how, args=args, error=err, density_truth_kg_m3=truth)
        c.agent_log.append('injected into %s' % self.iid)
        if not ok:
            return 'injected %.2g mL into the U-tube; %s did not take it: %s' % (vol * 1e6, self.iid, NW.why((err or {}).get('message') or err))
        return 'injected %.2g mL from %s into the U-tube (`chemlab run %s measure`)' % (vol * 1e6, c.id, self.iid)

    def mass_records(self):
        """Evaluator books (tests_world/test_mass_balance): the sample that left the U-tube is in the instrument's waste."""
        return {'stores': dict(self.to_waste_kg)}

    def environment(self, c, slot):
        if slot == 'cell':
            return {'temperature_K': self._rt().temperature_k, 'evaporation': 'bridge'}    # a closed U-tube
        return {'target_K': self.world.ambient_K}

    def post_step(self, dt):
        rt = self._rt()
        if self._reg_kg is not None and self.cell.masses:
            if rt.cell_kg <= 1e-12:
                gone = _empty_into_waste(self.cell)
                self._reg_kg = None
                self.note(cleaned=True, to_waste_kg=gone)
                for sid, kg in gone.items():
                    self.to_waste_kg[sid] = self.to_waste_kg.get(sid, 0.0) + kg
            elif rt.cell_kg < self._reg_kg * (1 - 1e-9):
                f = rt.cell_kg / self._reg_kg
                for sid in list(self.cell.masses):
                    kg = self.cell.masses[sid] * (1 - f)
                    self.cell.add(sid, -kg)
                    self.to_waste_kg[sid] = self.to_waste_kg.get(sid, 0.0) + kg
                self._reg_kg = rt.cell_kg
        res = rt.result
        key = (res or {}).get('density_kg_m3'), (res or {}).get('temperature_k'), rt.operation_id
        if res and res.get('density_kg_m3') is not None and key != getattr(self, '_last_result', None):
            self._last_result = key
            last = next((n for n in reversed(self.notes) if 'injected_kg' in n), None)
            self.note(measured='density', density_kg_m3=res.get('density_kg_m3'), temperature_k=res.get('temperature_k'),
                      container=(last or {}).get('container'), record=(last or {}).get('registered'))


# ======================================================================== Metrohm 914 pH / conductometer
STAND_SLOT = 'beaker'
BUFFER_MATCH_REL = 0.02        # a beaker counts as a certified standard when each component molality is within 2 % of it (assumption)
STRONG = {'sodium_hydroxide': 'titrant_sodium_hydroxide', 'potassium_hydroxide': 'titrant_potassium_hydroxide',
          'hydrochloric_acid': 'titrant_hydrochloric_acid', 'nitric_acid': 'titrant_nitric_acid'}
SALTS = {   # salt -> [(acid-base system of the shared pKa library, protons as added, per formula unit)] (stoichiometry)
    'potassium_hydrogen_phthalate': [('phthalic_acid', 1, 1)], 'potassium_dihydrogen_phosphate': [('phosphoric_acid', 2, 1)],
    'disodium_hydrogen_phosphate': [('phosphoric_acid', 1, 1)], 'sodium_bicarbonate': [('carbon_dioxide', 1, 1)],
    'sodium_carbonate': [('carbon_dioxide', 0, 1)], 'potassium_carbonate': [('carbon_dioxide', 0, 1)],
    'sodium_acetate': [('acetic_acid', 0, 1)], 'ammonium_chloride': [('ammonia', 1, 1)],
    'sodium_tetraborate_decahydrate': [('boric_acid', 1, 2), ('boric_acid', 0, 2)],       # B4O7 2- + 7 H2O -> 2 B(OH)3 + 2 B(OH)4-
}
NEUTRAL_SALTS = ('sodium_chloride', 'potassium_chloride', 'sodium_sulfate', 'magnesium_sulfate')


class M914Bridge(Bridge):
    slots = {STAND_SLOT: {'fits': None,
                          'about': 'sample beaker under the electrode stand: the pH electrode and the conductivity cell dip into it (rinse '
                                   'between solutions, immerse in the sample; 914 manual p.60-62); calibrate with the certified buffers '
                                   '(two different ones, else 912-181 Same buffer); the meter switches itself off after the set time without a '
                                   'key press (Power off after, default 15 min, p.68)'}}
    PASSIVE_SLOTS = (STAND_SLOT,)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._last = None
        self.scene = getattr(self.inst, 'scene', None)
        if self.scene is not None and getattr(self.scene, 'solution', None) is not None and not self.holding(STAND_SLOT):
            self._default_beaker()

    def _default_beaker(self):
        """The default lab's meter stands in a phosphate buffer (its scene solution): a beaker of it in the stand, in the ledger."""
        sol = self.scene.solution or {}
        if sol.get('kind') != 'ph_buffer' or 'phosphate_equimolal' not in str(sol.get('substance_id')):
            return
        tid = self.world.find_type('labutopia.beaker_100ml')
        if tid is None:
            return
        water = 0.05                                    # 50 g of water (assumption: a 100 mL beaker half full)
        m = {'water': water, 'potassium_dihydrogen_phosphate': 0.025 * water * S.molar_mass('potassium_dihydrogen_phosphate'),
             'disodium_hydrogen_phosphate': 0.025 * water * S.molar_mass('disodium_hydrogen_phosphate')}
        c = self.world.new_container('beaker_914_buffer', tid, {'instrument': self.iid, 'slot': STAND_SLOT},
                                     label='phosphate pH 6.86 standard buffer (KH2PO4 + Na2HPO4, 0.025 mol/kg each) the electrodes stand in',
                                     masses=m)
        c.info['dissolved'] = {'potassium_dihydrogen_phosphate', 'disodium_hydrogen_phosphate'}
        self._last = None

    def _acidbase(self):
        from ..hosts import import_runtime
        return import_runtime('scripts.basic40_templates._acidbase')

    def _standards(self):
        from ..hosts import import_runtime
        return import_runtime('scripts.basic40_templates.metrohm_914')

    def solution(self, c):
        """The scene's solution description of container c, or None (no water)."""
        water = c.masses.get('water', 0.0)
        if water <= 0 or water < 0.5 * c.contents_kg():
            return None
        T = c.temperature_K
        molal = {sid: kg / S.molar_mass(sid) / water for sid, kg in c.masses.items() if sid != 'water'}
        # a certified standard (the composition of a NIST buffer or a KCl conductivity standard)
        std = self._match_standard(c, molal)
        if std is not None:
            return dict(std, temperature_k=T)
        AB = self._acidbase()
        vol_m3 = _liquid_volume_m3(c.masses)
        comps, strong, left_out = [], [], []
        for sid, kg in c.masses.items():
            if sid == 'water':
                continue
            mol_m3 = kg / S.molar_mass(sid) / vol_m3
            if sid in STRONG:
                strong.append({'substance_id': STRONG[sid], 'concentration_mol_m3': mol_m3})
            elif sid in SALTS:
                for sys_id, h, n in SALTS[sid]:
                    comps.append({'substance_id': sys_id, 'concentration_mol_m3': n * mol_m3, 'protons_as_added': h})
            elif AB.record(sid) is not None and AB.record(sid).get('record_type') == 'acid_base':
                comps.append({'substance_id': sid, 'concentration_mol_m3': mol_m3})
            elif sid not in NEUTRAL_SALTS:
                left_out.append(sid)
        out = {'kind': 'solution' if (comps or strong) else 'water', 'components': comps[:16], 'strong_electrolytes': strong[:8],
               'temperature_k': min(368.15, max(273.15, T))}
        if out['kind'] == 'water':
            out.pop('components')
            out.pop('strong_electrolytes')
        # the conductance of a dilute solution of 1:1 salts of the ED 64002 ion library (template
        # 'electrolytes', matched by formula) or of pure water (kind 'water' with the cell constant) - only when nothing else ionic is
        # dissolved: no acid / base component or strong acid / base, no other salt; a dissolved organic solute without a metal or
        # ammonium and without acid / base data counts as a non-electrolyte (assumption).  What the template refuses (above 10 mol/m3,
        # outside 5-45 C) keeps the description as before (no conductance).
        if not comps and not strong:
            import re
            mt = self._standards()
            lib = {str(r.get('formula') or '').replace(' ', ''): r for r in mt.index_by_id(mt.ION_REL).values()}
            elec, used, ok = [], set(), True
            for sid, kg in c.phases()[0].items():
                if sid == 'water' or kg <= 0:
                    continue
                formula = str(S.props(sid).get('formula') or '').replace(' ', '')
                rec = lib.get(formula)
                if rec is not None and rec.get('equivalents_per_mol') == 1 and len(rec.get('stoichiometry') or ()) == 2:
                    elec.append({'substance_id': rec['substance_id'], 'concentration_mol_m3': kg / S.molar_mass(sid) / vol_m3})
                    used.add(sid)
                    continue
                els = set(re.findall(r'[A-Z][a-z]?', formula))
                if rec is not None or sid in NEUTRAL_SALTS or S.acid_base(sid)[0] is not None or 'C' not in els or 'NH4' in formula \
                        or not els <= {'C', 'H', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I', 'Si', 'B'}:
                    ok = False
                    break
            if ok and len(elec) <= 8:
                trial = dict(out, cell_constant_m_inv=self.CELL_CONSTANT_M_INV)
                if elec:
                    trial.update(kind='solution', components=[], strong_electrolytes=[], electrolytes=elec)
                try:
                    mt.build_sample(trial)
                    out, left_out = trial, [s for s in left_out if s not in used]
                except ValueError:
                    pass
        out['_left_out'] = left_out
        return out

    def _match_standard(self, c, molal):
        recs = self._standards()._records()
        for sid, rec in recs.items():
            comp = rec.get('composition') or {}
            if rec.get('record_type') not in ('ph_buffer', 'conductivity_standard'):
                continue
            want = {}
            for k, e in comp.items():
                if not isinstance(e, dict) or not isinstance(e.get('molality_mol_kg'), (int, float)):
                    want = None
                    break
                want[k] = e['molality_mol_kg']
            if not want:
                continue
            ids = {'khp': 'potassium_hydrogen_phthalate', 'kh2po4': 'potassium_dihydrogen_phosphate', 'na2hpo4': 'disodium_hydrogen_phosphate',
                   'borax': 'sodium_tetraborate_decahydrate', 'KCl': 'potassium_chloride', 'nahco3': 'sodium_bicarbonate', 'na2co3': 'sodium_carbonate'}
            have = {ids.get(k, k): v for k, v in want.items()}
            if set(have) != set(molal):
                continue
            if all(abs(molal[s] - m) <= BUFFER_MATCH_REL * m for s, m in have.items()):
                kind = rec['record_type']
                out = {'kind': kind, 'substance_id': sid, 'standard_channel': 'ph' if kind == 'ph_buffer' else 'conductance'}
                if kind == 'conductivity_standard':
                    out['cell_constant_m_inv'] = self.CELL_CONSTANT_M_INV
                return out
        return None

    CELL_CONSTANT_M_INV = 100.0    # the meter's default cell constant 1.00 /cm (914 manual p.55, sensor dialog 'Cell constant'); assumption:
                                   # the lab's conductivity cell has that constant (its own is not given)

    @staticmethod
    def _key(sol, digits=4):
        """What decides the reading: the kind, the standard, the components (4 significant digits) and the temperature (0.1 K)."""
        if not sol:
            return None

        def r(x):
            return float('%.*g' % (digits, x)) if isinstance(x, (int, float)) else x
        comps = tuple(sorted((d['substance_id'], r(d['concentration_mol_m3']), d.get('protons_as_added')) for d in sol.get('components') or []))
        strong = tuple(sorted((d['substance_id'], r(d['concentration_mol_m3'])) for d in sol.get('strong_electrolytes') or []))
        elec = tuple(sorted((d['substance_id'], r(d['concentration_mol_m3'])) for d in sol.get('electrolytes') or []))
        return (sol.get('kind'), sol.get('substance_id'), comps, strong, elec, round(sol.get('temperature_k', 0.0), 1))

    def push(self):
        c = (self.holding(STAND_SLOT) or [None])[0]
        sol = self.solution(c) if c is not None and c.masses else None
        key = (c.id if c is not None else None, self._key(sol))
        if key == self._last:
            return
        quiet = self._last is not None and key[0] == self._last[0] and key[1] is not None and self._last[1] is not None \
            and key[1][:5] == self._last[1][:5]                  # only the temperature moved: no note
        self._last = key
        if self.scene is None:
            return
        if sol is None:
            self.scene.set_solution(None)
            self.note(stand=c.id if c else None, solution=None)
            return
        left = sol.pop('_left_out', [])
        try:
            self._standards().build_sample(sol)
        except ValueError as exc:                                            # the meter has no model for it: no reading
            self.scene.set_solution(None)
            self.note(stand=c.id, solution=None, refused=str(exc), left_out=left)
            return
        self.scene.set_solution(sol)
        if not quiet:
            self.note(stand=c.id, solution=sol, left_out=left, t_solution=self.world.backend.now())

    def on_place(self, c, slot):
        self.push()
        sol = self.scene.solution if self.scene is not None else None
        return 'the electrodes dip into %s%s' % (c.id, '' if sol else ' (the meter shows no reading: no aqueous solution it can measure)')

    def on_remove(self, c, slot):
        c.location = {}
        self.push()

    def on_fill(self, c, slot):
        self.push()

    def post_step(self, dt):
        if self.holding(STAND_SLOT):
            self.push()

    def after_invoke(self, cap, args, response):
        if response.get('status') not in ('succeeded', 'accepted'):
            return
        if cap in ('electrochemistry.reading', 'measured_values.record', 'electrochemistry.template_reading', 'acquisition.records'):
            ev = self.ev('measurement.ph', 'measurement.conductance_s', 'truth.ph', 'measurement.status')
            c = (self.holding(STAND_SLOT) or [None])[0]
            self.note(measured=cap, container=c.id if c else None, ph=ev.get('measurement.ph'), truth_ph=ev.get('truth.ph'),
                      status=ev.get('measurement.status'), conductance_s=ev.get('measurement.conductance_s'))

    def after_read(self, values):
        # a read of the pH / conductance slots is a reading the agent took, like the reading capabilities above
        if 'measurement.ph' not in values and 'measurement.conductance_s' not in values:
            return
        ev = self.ev('measurement.ph', 'measurement.conductance_s', 'truth.ph', 'measurement.status')
        c = (self.holding(STAND_SLOT) or [None])[0]
        self.note(measured='read', container=c.id if c else None, ph=values.get('measurement.ph'), truth_ph=ev.get('truth.ph'),
                  status=ev.get('measurement.status'), conductance_s=values.get('measurement.conductance_s'))


# ======================================================================== JASCO P-4200 polarimeter
POL_CELL_TYPE = 'labware.jasco_cylindrical_glass_cell_10x100'   # scripts/labware/polarimeter_cells.py (JASCO 1103-4206)
POL_PATH_M = 0.1               # the cell's 100 mm path (P-2000 hardware manual p.26) - the runtime's only path
POL_FULL = 0.95                # assumption: a cell filled to less than 95 % of its tube volume has an air bubble in the light path
                               # (P-2000 hardware manual p.36: no air bubbles in the optical path)
POL_TRANSMITTANCE = 0.8        # assumption: the default lab's value for a clear solution in the 10 mm cell (runtime sample.register example)
POL_TEMPLATES = {'sucrose': 'pubchem_5988'}       # ledger substance -> the rotation library record (PubChem CID 5988, +66.37 at 20 C, D, water)
POL_RT_MAX_M3 = math.pi * 0.005 ** 2 * 0.1      # the runtime's largest registered cell volume = the full standard cell (fix round J, J2: 7.854 mL)
QUARTZ_SAMPLE = 'quartz_10deg'                    # the runtime's registration of that plate (the default lab's set-up: 10 deg at 589 nm)


class P4200Bridge(Bridge):
    slots = {'cell': {'fits': ('polarimeter_cell_100mm',),
                      'about': 'trough of the cell holder for the 10 mm x 100 mm cylindrical cell (JASCO 1103-4206, the standard cell, P-2000 iRM '
                               'manual p.85): fill it completely - no air bubble in the optical path (P-2000 hardware manual p.36) - and lay it '
                               'in with the lid open; measure the solvent-only cell first (zero), then calibrate on the certified quartz control '
                               'plate (+10.0 deg at 589 nm), which the lab keeps in the holder whenever no cell lies in it (`calibrate --standard '
                               '10deg` with the holder empty), then the sample'}}
    PASSIVE_SLOTS = ('cell',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_drawer(world, 'polarimeter_cell')
        self._plate_into_empty_holder()

    def _rt(self):
        return self.host

    def _plate_into_empty_holder(self):
        """With a material world the light path starts as the cell holder's text says - no cell in the
        holder, the lab's quartz control plate in (as on_remove leaves it).  The default lab's set-up left a solvent cell loaded in
        the runtime ('blank_water', default_world 'standard') that no world container stood for: `zero` read it while `chemlab robot
        look` showed the holder free, and `calibrate` with the holder empty was refused (SAMPLE_KIND_MISMATCH).  The set-up's own
        steps are used: lid open, cell out, plate in, lid as it was."""
        rt = self._rt()
        if self.holding('cell') or rt.phase == 'running' or rt.active == QUARTZ_SAMPLE or QUARTZ_SAMPLE not in rt.samples:
            return
        was, closed = rt.active, not rt.opened
        if closed:
            self.ev_invoke('lid.set', {'opened': True})
        if rt.active:
            self.ev_invoke('sample.unload', {'recipient_id': 'lab_rack'})
        r = self.ev_invoke('sample.load', {'sample_id': QUARTZ_SAMPLE})
        if closed:
            self.ev_invoke('lid.set', {'opened': False})
        # (no journal mark: nothing a checker reads a vessel at)
        self.notes.append({'fixture_removed': was, 'plate_in': r.get('status') == 'succeeded', 'error': (r.get('error') or {}).get('code'),
                           't': self.world.backend.now()})
        if self._rt().active == QUARTZ_SAMPLE:
            # envfix 12-03f: only the control plate is in the instrument; the set-up's cells (the blank that was loaded, the sample
            # registered with it) are not listed as in it by `describe` (generic.inventory_items)
            self.fixtures_out = set(self._rt().samples) - {QUARTZ_SAMPLE}

    def _lid_check(self):
        if not self._rt().opened:
            raise WorldError('LID_CLOSED', 'the sample compartment lid of %s is closed.' % self.iid,
                             'open it first: `chemlab run %s open lid`.' % self.iid)

    def check_place(self, c, slot):
        self._lid_check()
        rt = self._rt()
        if rt.phase == 'running':
            raise WorldError('BUSY', '%s is measuring.' % self.iid, 'wait for the measurement to end.')
        super().check_place(c, slot)
        liquid = _liquid(c)
        vol = _liquid_volume_m3(liquid)
        nominal = c.capacity_m3 or (math.pi * 0.005 ** 2 * POL_PATH_M)
        if vol < POL_FULL * nominal:
            raise WorldError('AIR_IN_LIGHT_PATH', '%s holds %.2g mL of its %.2g mL: an air bubble would sit in the optical path (P-2000 '
                             'hardware manual p.36).' % (c.id, vol * 1e6, nominal * 1e6), 'fill the cell completely first.')

    def check_remove(self, c, slot):
        self._lid_check()
        if self._rt().phase == 'running':
            raise WorldError('BUSY', '%s is measuring.' % self.iid, 'wait for the measurement to end.')

    def check_reach(self, c, slot, verb):
        raise WorldError('NO_ACCESS', '%s lies in the cell holder of %s.' % (c.id, self.iid), 'take it out first.')

    def _unload_active(self, why):
        rt = self._rt()
        if rt.active:
            r = self.ev_invoke('sample.unload', {'recipient_id': 'lab_rack'})
            self.note(unloaded=rt.active if r.get('status') != 'succeeded' else None, why=why, status=r.get('status'),
                      error=(r.get('error') or {}).get('code'))

    def _registry(self):
        return [self._rt().samples], self._rt().active

    def register(self, c):
        """The cell's solution as a runtime sample (sample.register, the trusted host's call): the optically active species the
        rotation library has (the strongest one by |[alpha]| c), else a solvent-only (blank) cell."""
        liquid = _liquid(c)
        vol = _liquid_volume_m3(liquid)
        rt = self._rt()
        solvent = max((s for s in liquid if S.ledger_phase(s, c.temperature_K) == 'liquid' and S.table()[s].get('phase') != 'solid'),
                      key=lambda s: liquid[s], default=None)
        active = []
        for s, kg in liquid.items():
            tid = POL_TEMPLATES.get(s)
            if tid and tid in rt.templates:
                conc = kg / vol
                active.append((abs(rt.templates[tid]['specific_rotation_rad_m2_kg']) * conc, s, tid, conc))
        active.sort(reverse=True)
        sid = self.sample_id(c)
        if active:
            _, main, tid, conc = active[0]
            T_ref = rt.templates[tid]['conditions']['temperature_k']
            args = dict(sample_id=sid, kind='sample', template_id=tid, solvent=solvent or '', volume_m3=min(vol, POL_RT_MAX_M3), concentration_kg_m3=conc,
                        path_m=POL_PATH_M, reference_temperature_k=T_ref, transmittance=POL_TRANSMITTANCE, quartz_angle_rad=None,
                        accept_missing_source_concentration=True, accept_ideal_quartz=False)
        else:
            args = dict(sample_id=sid, kind='blank', template_id='', solvent=solvent or '', volume_m3=min(vol, POL_RT_MAX_M3), concentration_kg_m3=0.0,
                        path_m=POL_PATH_M, reference_temperature_k=293.15, transmittance=POL_TRANSMITTANCE, quartz_angle_rad=None,
                        accept_missing_source_concentration=False, accept_ideal_quartz=False)
        r = self.ev_invoke('sample.register', args)
        ok = r.get('status') == 'succeeded'
        if ok:
            r2 = self.ev_invoke('sample.load', {'sample_id': sid})
            ok = r2.get('status') == 'succeeded'
            r = r2 if not ok else r
        self.note(container=c.id, registered=sid if ok else None, args=args, left_out=[a[1] for a in active[1:]],
                  error=None if ok else (r.get('error') or {}))
        self.registered(c, sid if ok else None)
        if not ok:
            return 'the polarimeter cannot take this cell: %s' % NW.why(((r.get('error') or {}).get('message')) or (r.get('error') or {}).get('code'))
        if NW.on():
            return 'the cell lies in the light path'
        return 'the cell lies in the light path (%s solution%s)' % (solvent, '' if active else ', no optically active solute: as a blank it is '
                                                                                  'the zero, measured as a sample it reads about 0 deg')

    def on_place(self, c, slot):
        self._unload_active('a cell laid into the holder (the quartz plate, if in, comes out)')
        return self.register(c)

    def on_remove(self, c, slot):
        """The cell comes out: the lab's quartz control plate goes back into the empty holder (inventory: 'the plate in use sits in
        the instrument'; assumption: the operator keeps it in the light path whenever no cell is there)."""
        rt = self._rt()
        if rt.active in (self.registrations.get(c.id) or []):
            self._unload_active('the cell taken out')
        if not rt.active and QUARTZ_SAMPLE in rt.samples:
            r = self.ev_invoke('sample.load', {'sample_id': QUARTZ_SAMPLE})
            self.note(quartz_in=r.get('status') == 'succeeded', error=(r.get('error') or {}).get('code'))

    def environment(self, c, slot):
        return {'temperature_K': self._rt().temperature_k, 'evaporation': 'bridge'}     # stoppered cell in the holder

    def post_step(self, dt):
        rt = self._rt()
        if rt.phase == 'succeeded' and rt.operation_id and rt.operation_id != getattr(self, '_last_op', None):
            self._last_op = rt.operation_id
            ev = self.ev('scan.rotation_rad', 'scan.raw_rotation_rad')
            reg = next((n for n in reversed(self.notes) if n.get('registered') == rt.active), None)
            self.note(measured=rt.kind, sample=rt.active, container=(reg or {}).get('container'), rotation_rad=ev.get('scan.rotation_rad'),
                      raw_rotation_rad=ev.get('scan.raw_rotation_rad'), truth=dict((reg or {}).get('args') or {}))


# ======================================================================== Metrohm 899 Karl Fischer coulometer
SEPTUM_SLOT = 'septum'


class KF899Bridge(Bridge):
    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_drawer(world, 'syringe')

    slots = {SEPTUM_SLOT: {'fits': (SYRINGE_FAMILY,), 'port': 'septum',  # pierced by a needle (needle state of the syringe)
                           'about': 'septum of the titration cell: a syringe set here injects its whole liquid into the KF reagent (899 manual '
                                    'p.29-31: weigh the syringe, start, inject through the septum, weigh it again and enter the difference as '
                                    'the sample size; at least 50 ug of water per sample, Table 2)'}}
    PASSIVE_SLOTS = (SEPTUM_SLOT,)

    def _state(self):
        return self.ev('power.enabled', 'coulometry.running', 'coulometry.status', 'slot.cell.installed', 'device.run',
                       'device.conditioning')

    def check_place(self, c, slot):
        if c.family != SYRINGE_FAMILY:
            raise WorldError('DOES_NOT_FIT', 'liquid samples go into the 899 titration cell with a syringe through the septum (899 manual '
                                             'p.31), not in %s.' % c.info.get('name'), 'draw the sample into a syringe_2ml_* first.')
        ev = self._state()
        if not ev.get('power.enabled'):
            raise WorldError('POWER_OFF', '%s is switched off.' % self.iid, '`chemlab run %s power on` first.' % self.iid)
        if not ev.get('slot.cell.installed'):
            raise WorldError('NO_CELL', 'the titration cell of %s is not installed.' % self.iid)
        if ev.get('coulometry.running') and str(ev.get('coulometry.status')).upper() in ('TITRATING', 'HOLDING', 'EXTRACTING'):
            raise WorldError('BUSY', 'a determination is running in %s.' % self.iid,
                             'wait for its end; the next sample goes in after the cell is conditioned again (899 manual p.30, step 15).')
        if not _liquid(c):
            raise WorldError('EMPTY', '%s holds no liquid to inject.' % c.id)

    def check_fill(self, c, slot):
        raise WorldError('NO_ACCESS', 'the syringe stands in the septum of %s.' % self.iid, 'take it off first, then fill it.')

    def check_reach(self, c, slot, verb):
        if verb == 'pipette':
            raise WorldError('NO_ACCESS', 'the syringe stands in the septum of %s.' % self.iid, 'take it off first.')

    def on_place(self, c, slot):
        liquid = _liquid(c)
        moved = c.take_liquid(_liquid_volume_m3(liquid) + 1e-12)
        water = moved.get('water', 0.0)
        # the runtime's trusted-host injection (fix round J, J4): the water adds to what is in the anolyte - an untitrated sample, a running
        # determination (after START, 899 manual PDF p.40 step 12), or a new sample in a conditioned cell
        rid = self.request_id('inject')
        try:
            out = self.host_call('inject_sample', instance_id=self.inst.host.instance_id, water_mass_kg=water, request_id=rid)
            ok, err, water_cell, joined = True, None, out['cell_water_kg'], out['joined']
        except (ValueError, TypeError) as exc:
            ok, err, water_cell, joined = False, str(exc), 0.0, None
        self.note(container=c.id, injected_kg=moved, water_kg=water, cell_water_kg=water_cell, joined=joined, ok=ok, error=err, t_inject=self.world.backend.now())
        c.agent_log.append('injected into %s' % self.iid)
        return 'injected %.3g g of sample from %s into the titration cell%s' % (sum(moved.values()) * 1e3, c.id,
                                                                                    '' if ok else ' (the coulometer did not take it: %s)' % err)

    def mass_records(self):
        """Evaluator books (tests_world/test_mass_balance): every sample injected through the septum stays in the
        titration cell (anolyte) of the instrument."""
        out = {}
        for n in self.notes:
            for sid, kg in ((n.get('injected_kg') if isinstance(n, dict) else None) or {}).items():
                out[sid] = out.get(sid, 0.0) + kg
        return {'stores': out}

    def after_invoke(self, cap, args, response):
        if cap in ('coulometry.reading', 'coulometry.template_report', 'run.start', 'coulometry.start') and response.get('status') in ('succeeded', 'accepted'):
            ev = self.ev('device.result', 'measurement.water_mass_kg', 'truth.sample_water_kg')
            self.note(measured=cap, result=ev.get('device.result'), water_mass_kg=ev.get('measurement.water_mass_kg'),
                      truth_water_kg=ev.get('truth.sample_water_kg'))


BRIDGES.update({
    'hach_dr6000': DR6000Bridge,
    'antonpaar_abbematadvanced': AbbematBridge,
    'antonpaar_dma5002': DMA5002Bridge,
    'metrohm_914': M914Bridge,
    'metrohm_899': KF899Bridge,
    'jasco_p4200': P4200Bridge,
})
