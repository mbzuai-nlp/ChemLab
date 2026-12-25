"""Electrochemistry in the material world: five instruments couple a solution from the ledger and electrodes
the robot moves to their runtimes, and give what the electrochemistry did back to the ledger.  The data (couples, conductivity,
uncompensated resistance, electrode areas) and their sources are in world/echem.py; the electrodes and vials are real products in
the catalog (scripts/labware/echem_ware.py).

* ``gamry_reference620`` potentiostat (Reference620Bridge): a cell stand next to the potentiostat (CH Instruments CHI220-type simple
  cell stand: a beaker as the cell, a PTFE cell top with three electrode ports; CHI accessories page).  The robot sets a beaker with
  the solution into ``cell`` and electrodes from the electrochemistry drawer into ``port_1..3``; the agent clips the leads
  (`chemlab run gamry_reference620 connect working=ID reference=ID counter=ID cell=ID`).  When the leads name a working electrode, a
  reference electrode and a counter electrode standing in the cell, the tips are in the solution (at least 5 mm of liquid) and the
  cell lead names the cell, the bridge loads the runtime's template cell from the ledger (host_load_template_cell): the soluble couple
  in it (echem.COUPLES: ferrocene in acetonitrile) at its concentrations, the working electrode's disk area, the reference electrode's
  library record, the cell temperature, R_u = 1/(4 kappa r) from the solution's conductivity (no supporting electrolyte: about a MOhm,
  the CV collapses) and a double-layer capacitance; a cell without a modelled couple is a blank cell (double-layer current only,
  runtime 1.1.3).  Otherwise the template cell is taken out (host_unload_template_cell).  The default lab's phantom cell (set-up) stays
  until a world cell comes into the stand.  ``electrochem.template_cv`` takes the scan's lab time (2 |E_vertex - E_start| / v): the
  bridge advances the lab clock by it.  The cell top covers the beaker: no evaporation while it stands in the stand (assumption).  A CV
  converts nmol of the couple at the electrode and back: the bulk is not changed (stated).
* ``pine_wavevortex10`` RRDE rotator (WaveVortex10Bridge): ``cell`` (a beaker on the friction mat under the shaft; user guide DRU10158
  p.30-31), ``shaft`` (the Pine AFE6R1PT RRDE tip with a glassy-carbon disk; p.28: rotator off, window up to change it), ``port_1..2``
  (reference and counter electrode clamped in the cell).  The disk is driven by the lab's potentiostat: when the Gamry's working lead
  is on the tip, its reference and counter leads on the electrodes in this cell and its cell lead on the beaker, the potential the Gamry
  holds when an acquisition starts is the disk potential (the runtime's external bipotentiostat input, evaluator electrochem.configure);
  otherwise the disk is at open circuit (no faradaic current).  The ring is not connected (the Reference 620 has one channel).  The
  solution goes in as the runtime's sample (evaluator sample.load): the reducible metal ion of its library (Cu2+) at its concentration,
  else the main inert cation with its real E0 (no current in the window), kinematic viscosity of water, immersion 7.5 mm (p.32: 5-10
  mm); the default lab's oxygen bath is unloaded when a world cell comes in.  Copper plated on the disk leaves the solution (the
  runtime's disk electron count; template copper_electrodeposition_sulfate stoichiometry, O2 at the counter electrode).
* ``ika_electrasyn2`` (ElectraSynBridge): ``vial`` (IKA ElectraSyn glass vial complete 10 mL 0040003170 'incl. lid, glass and magnetic
  bar', brochure p.13).  The lid is the vial's own closure (catalog closure ``electrode_lid``) with the positions ``we`` / ``ce`` ("W" / "C"
  on the lid, operating instructions p.17-18; plate electrodes, IKA 0040002858 graphite): in the order
  of the operating instructions (06/2018 p.14 'Prepare vial'): the electrodes go into the lid while it is off the vial (``robot
  place ELECTRODE VIAL:we``, the lid off: ``robot uncap VIAL``), the stir bar is in the vial (part of the complete vial), the lid goes onto
  the vial (``robot recap VIAL``), then the vial into the holder, where the lid's contacts meet the head ("Place vial on plate
  (connection)").  The runtime's electrode cap (``cap.lift_m``) stands for the lid of the vial in the holder: down = on the vial with
  its contacts in the head, up = lifted off; the bridge keeps the two equal both ways (a robot uncap / recap in the holder moves the
  runtime's cap; ``chemlab run ika_electrasyn2 open`` / ``close`` lifts / sets the vial's lid).  Without a vial in the holder the cap is
  the runtime's alone (as before).  A capped vial with both electrodes in its lid goes to the runtime as a world cell
  (host_load_world_cell, runtime 1.1.5): the
  two-electrode circuit (decomposition voltage of the joined Faraday templates + ohmic drop gap/(kappa A), the 10 / 30 V limit).  The
  charge the runtime passes drives the world's level-5 templates in the vial (kinetics: silver / copper deposition, water
  electrolysis ...); a deposited metal goes onto the working electrode (the cathode: the runtime's cell voltage is CE minus WE), which
  can be taken out of the lid (lid off) and weighed.  The lid closes the vial (no evaporation, gases vent); stirring from the runtime's
  stir bar.
* ``ch_chi440c`` EQCM (CHI440CBridge): the CHI127 EQCM cell is part of the instrument (``eqcm_cell``, crystal CHI125A as its floor and
  working electrode, reference and counter electrode in its top: CHI brochure p.6): about 1-3 mL of a plating bath is pipetted in with
  the lid lifted; a copper bath goes to the runtime (evaluator sample.load, the runtime models copper plating only); a new bath after a
  plating goes onto a fresh crystal (the operator changes the crystal: the old film is discarded, noted).  The plated copper leaves the
  bath (runtime film mass) and stays on the crystal in the cell.
* ``ch_chi920d`` SECM (CHI920DBridge): the solution part only (the substrate - a specimen surface - is materials work, group 3B, out of
  scope: the cell floor acts as an inert insulating plane, no substrate reaction).  The SECM cell (``secm_cell``) takes a few mL with
  the probe retracted; a mediator of the runtime's library in it (Cu2+) goes to the runtime with its E0.

Not modelled (stated): the film of solution an electrode or a crystal carries out of a cell (drag-out; the operator rinses and dries it),
electrode fouling and polishing, migration currents (the supporting-electrolyte rule acts through the uncompensated resistance and the
cell voltage), hydrogen evolution as a side reaction of the plating (the Faraday templates carry the current efficiency), temperature
effects on potentials and diffusion (25 C library values).

Every refusal says what the manual says; ``chemlab robot look INST`` shows the slot texts (and, for the potentiostat and the rotator,
what the leads are on and whether the instrument sees a measurable cell).  The bridges' notes are the evaluator's
record (``measurements()``); the agent never sees concentrations, couples or resistances.
"""
import json
import math

from . import echem as E
from . import substances as S
from .bridges import BRIDGES, Bridge, _num
from .ledger import Container
from .world import WorldError

GAMRY, PINE, ESYN, EQCM, SECM = 'gamry_reference620', 'pine_wavevortex10', 'ika_electrasyn2', 'ch_chi440c', 'ch_chi920d'

DRAWER, TRAY = 'echem_drawer', 'electrasyn_tray'
DRAWER_STOCK = [   # (id prefix, catalog type, positions): the electrochemistry drawer of the analytical room (layout.EXTRA_PLACES)
    ('electrode_gc', 'labware.chi_chi104_gc_disk_3mm', ['E1', 'E2']),
    ('electrode_pt', 'labware.chi_chi115_pt_wire_counter', ['E3', 'E4']),
    ('electrode_sce', 'labware.chi_chi150_sce', ['E5', 'E6']),
    ('rrde_tip', 'labware.pine_afe6r1pt_gc_rrde', ['E7']),
    # real CV kit: the four glass cells of the CHI220 Simple Cell Stand (CHI brochure p.40)
    ('chi_cell', 'labware.chi_chi222_glass_cell', ['E8', 'E9', 'E10', 'E11']),
]
TRAY_STOCK = [     # the ElectraSyn tray in the fume hood
    ('electrasyn_vial', 'labware.ika_electrasyn_vial_10ml', ['X1', 'X2', 'X3']),
    ('electrode_graphite', 'labware.ika_electrasyn_electrode_graphite', ['X4', 'X5', 'X6', 'X7', 'X8']),
]
MIN_IMMERSION_M = 0.005        # electrode tips at least ~5 mm under the surface (ElectraSyn instructions p.18 'submerge the WE and RE tips by
                               # ~5 mm'; Pine user guide p.32: 5-10 mm)
RU_MAX_OHM = 1.0e6             # the Gamry template cell's schema limit for R_u (above it the CV is flat anyway)
CELL_BEAKERS = ('labutopia.beaker_50ml', 'labutopia.beaker_100ml', 'labutopia.beaker_150ml')   # beakers on the Pine rotator's mat
# the rotator's own cell is Pine's RDE / RRDE cell RRPG022 (150 mL, a 24/25 centre port for the
# shaft, four 14/20 side ports for the reference and counter electrodes; catalog entry 'ports').  One stands clean in the glassware cabinet
# of a lab with the rotator.  A beaker still stands on the mat, but it has no port: nothing holds an electrode in it.
PINE_CELLS = ('labware.pine_rrpg022_rde_cell',)
PINE_CELL_STOCK = [('pine_cell', 'labware.pine_rrpg022_rde_cell', ['G22'])]
# the electrodes Pine sells for that cell reach the solution through its side ports - the
# single-junction Ag/AgCl reference RREF0021 (9.5 mm x 190 mm, 4 M KCl with AgCl, +0.199 V vs NHE: Pine product page) and the platinum coil
# counter electrode AFCTR5 (6.5 mm x 180 mm, 4.7 cm2 of Pt wire).  They lie in the rotator's accessory tray on the analysis bench.  The
# short CH Instruments electrodes (CHI150 93 mm, CHI104 80 mm, CHI115 65 mm: brochure p.41) are made for the CHI220 cell stand.
RDE_TRAY = 'rde_tray'
RDE_TRAY_STOCK = [('electrode_agcl', 'labware.pine_rref0021_agagcl_reference', ['T1']),
                  ('electrode_ptcoil', 'labware.pine_afctr5_pt_coil_counter', ['T2'])]
from . import layout as _L120
_L120.register_place(RDE_TRAY, 'analysis', ['T1', 'T2'],
                     'accessory tray of the Pine rotator: the long electrodes of its RDE cell, lying (Pine RREF0021 Ag/AgCl reference, 190 mm; '
                     'Pine AFCTR5 platinum coil counter electrode, 180 mm)')
STAND_CELLS = ('labware.chi_chi222_glass_cell',)   # world-text-3: the Gamry cell stand is a CHI220 Simple Cell Stand: its glass cell
# as the CHI220 is used day to day, one working, one reference and one counter electrode stay mounted in the
# stand's cell top (the glassy-carbon disk CHI104 in port_1, the SCE CHI150 in port_2, the Pt wire CHI115 in port_3); the top slides on the stand's rod
# (part_moves_world: raise-top / lower-top).  At the start of the day it stands raised over the empty pedestal.  The other electrodes stay in the drawer.
STAND_MOUNTED = (('electrode_gc_1', 'port_1'), ('electrode_sce_1', 'port_2'), ('electrode_pt_1', 'port_3'))
MOUNT_TIP_OVER_FLOOR_M = 0.005   # labelled assumption: the electrodes are pushed through the cap so that, with the cap on the cell, each tip stands 5 mm over
                                 # the cell's inner floor (the brochure gives no depth); immersed = liquid height - 5 mm, at least MIN_IMMERSION_M
K0_CU_M_S = 1.0e-6             # assumption: standard rate constant of Cu2+/Cu for the Pine runtime's Tafel term (only the foot of the wave
                               # depends on it: the plateau is mass-transport limited; i0 = n F k0 c ~ 1 mA/cm2 at 50 mM, the order reported
                               # for copper in acid sulfate)
PINE_IMMERSION_M = 0.0075      # middle of the 5-10 mm of the user guide p.32
PINE_MIN_DEPTH_M = 0.010       # assumption: 7.5 mm immersion with the tip face at least 2.5 mm above the beaker floor
EQCM_CELL_M3 = 3.0e-6          # assumption: the CHI127 solution cell (35 mm across, 37 mm high in all; brochure p.6) holds a few mL; the
                               # runtime takes 1e-9..1e-5 m3
EQCM_RE_ID = 'refel_ag_agcl_3mol_kg_kcl'   # assumption: the CHI128 EQCM reference electrode is an Ag/AgCl electrode (fill not published;
                                           # 3 mol/kg KCl taken)
EQCM_AU_RADIUS_M = 0.00255     # gold electrode 5.1 mm across (CHI brochure p.6)
EQCM_J0_A_M2 = 10.0            # assumption: 1 mA/cm2 exchange current density of Cu2+/Cu (order for acid sulfate), times the 0.196 cm2 crystal
EQCM_CRYSTAL_AREA_M2 = 1.96e-5 # the CHI crystal area the brochure states (p.6: 0.196 cm2) and the runtime's set-up uses
SECM_CELL_M3 = 5.0e-6          # assumption: a few mL in the SECM cell (CHI920D cell not dimensioned in the local documents)
SECM_RE_ID = 'refel_ag_agcl_3mol_kg_kcl'   # assumption as for the EQCM


# ======================================================================== shared helpers
def stock(world, place, stock_list):
    """Put the clean consumables of ``stock_list`` into ``place`` (one per position, nothing for a type the catalog lacks)."""
    if place not in world.places:
        return
    for prefix, tid, positions in stock_list:
        if tid not in world.catalog():
            continue
        for k, pos in enumerate(positions, 1):
            cid = '%s_%d' % (prefix, k)
            if cid in world.containers or pos not in world.places[place]['positions'] or \
                    world.occupant({'place': place, 'position': pos}) is not None:
                continue
            world.new_container(cid, tid, {'place': place, 'position': pos},
                                label='clean %s' % (world.catalog()[tid].get('name_en') or tid))


def internal(world, cid, iid, slot, name, capacity_m3, label):
    """A fixed sample space of an instrument (the EQCM / SECM cell) as a ledger container: pipetted into, never picked up."""
    c = world.containers.get(cid)
    if c is not None:
        return c
    c = Container(cid, 'instrument_part.%s' % cid, capacity_m3=capacity_m3, empty_mass_kg=0.0, closure=None,
                  location={'instrument': iid, 'slot': slot}, label=label, temperature_K=world.ambient_K, family='instrument_sample_space',
                  info={'graspable': False, 'name': name, 'brim_capacity_m3': capacity_m3, 'interior': {}, 'part_of': iid})
    c.clock = world.backend.now
    world.containers[cid] = c
    return c


def role(world, c):
    return E.electrode_data(world, c).get('role')


def side_ports(world, c):
    # {port: data} of the side ports of a cell (catalog 'ports' without the centre port); {} for a vessel without ports.
    ports = (world.catalog().get(c.type_id) or {}).get('ports') or {}
    return {k: v for k, v in ports.items() if 'reference_electrode' in (v.get('fits') or ()) or 'counter_electrode' in (v.get('fits') or ())}


def _catalog_class(world, c):
    return (world.catalog().get(c.type_id) or {}).get('labware_class')


def _liquid(c):
    return c.phases()[0]


def book_deposition(cell, metal_ion, mol, onto=None):
    """mol of the metal of ``metal_ion`` plated out of ``cell``'s solution (negative: stripped back): the salt carrying the ion and water
    go, the metal goes onto ``onto`` (an electrode / the crystal: default the cell itself), O2 forms at the counter electrode and the acid
    of the salt's anion stays (templates copper_electrodeposition_sulfate / silver_electrodeposition_nitrate stoichiometry).  Returns
    {sid: kg} moved, or {} when the solution holds no such salt."""
    metal, n, _ = E.METAL_IONS[metal_ion]
    liquid = _liquid(cell)
    salt = E.metal_salt_of(liquid, metal_ion)
    if mol == 0 or salt is None and mol > 0:
        return {}
    anions = [ion for ion, _ in E.SALT_IONS.get(salt or '', ()) if ion != metal_ion]
    acid = {'so4_2_anion2': ('sulfuric_acid', 1.0), 'no3_anion1': ('nitric_acid', float(n))}.get(anions[0] if anions else None)
    if acid is None:
        return {}
    if mol > 0:
        mol = min(mol, cell.mass(salt) / S.molar_mass(salt), cell.mass('water') / S.molar_mass('water') * 2.0 / n)
    else:
        src = onto or cell
        mol = -min(-mol, src.mass(metal) / S.molar_mass(metal), cell.mass(acid[0]) / S.molar_mass(acid[0]) / acid[1])
    if abs(mol) <= 0:
        return {}
    moved = {salt: -mol * S.molar_mass(salt), 'water': -mol * n / 2.0 * S.molar_mass('water'),
             acid[0]: mol * acid[1] * S.molar_mass(acid[0]), 'oxygen': mol * n / 4.0 * S.molar_mass('oxygen')}
    for sid, kg in moved.items():
        cell.add(sid, kg)
    (onto or cell).add(metal, mol * S.molar_mass(metal))
    cell.vent()
    moved[metal] = mol * S.molar_mass(metal)
    return moved


# ======================================================================== Gamry Reference 620
class Reference620Bridge(Bridge):
    slots = {'cell': {'fits': ('chi220_glass_cell',),
                      'about': 'pedestal of the cell stand next to the potentiostat (CH Instruments CHI220 Simple Cell Stand, stainless steel and '
                               'Teflon, CHI brochure p.40-41): its glass cell (CHI222, 25 x 40 mm; four in the echem_drawer) with the solution stands '
                               'here, under the Teflon cell top that slides on the stand\'s rod with the electrodes mounted in it; the cell goes '
                               'on or off the pedestal with the top raised; lowered onto the cell, the top closes it and the electrode tips '
                               '(5 mm over the cell floor) are in the solution'},
             'port_1': {'fits': ('working_electrode', 'counter_electrode', 'reference_electrode'),
                        'about': 'electrode port 1 of the cell top (mounted: the glassy-carbon working electrode); with the top on the cell '
                                 'its tip must be at least 5 mm under the solution'},
             'port_2': {'fits': ('working_electrode', 'counter_electrode', 'reference_electrode'),
                        'about': 'electrode port 2 of the cell top (mounted: the saturated calomel reference electrode)'},
             'port_3': {'fits': ('working_electrode', 'counter_electrode', 'reference_electrode'),
                        'about': 'electrode port 3 of the cell top (mounted: the platinum-wire counter electrode); clip the potentiostat leads: '
                                 '`chemlab run gamry_reference620 connect '
                                 'working=ID reference=ID counter=ID cell=ID` (Reference 620 operator manual 988-00086, cell connections p.49-52); '
                                 'a usable voltammogram needs a supporting electrolyte in the solution'}}
    PORTS = ('port_1', 'port_2', 'port_3')
    PASSIVE_SLOTS = ('cell', 'port_1', 'port_2', 'port_3')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock(world, DRAWER, DRAWER_STOCK)
        for cid, port in STAND_MOUNTED:       # mounted in the stand's cell top, which stands raised at the start
            c = world.containers.get(cid)
            if c is not None and c.location.get('place') == DRAWER and not self.holding(port):
                c.location = {'instrument': iid, 'slot': port}
        from . import part_moves_world as _PMW
        _PMW.state(world).setdefault('%s:%s' % (iid, _PMW.TOPS.get(iid, 'top')), _PMW.TOP_UP_M)
        self._owned = False           # a world cell has been in the stand: from then on the bridge owns the runtime's template cell
        self._key = None
        self._pending = False
        self.cell_spec_now = None     # the spec loaded now (evaluator)
        self.cell_info_now = None     # what it was made from: container, electrodes, conductivity, couple (evaluator)

    @property
    def inst_id(self):
        return self.inst.host.instance_id

    def _rt_inst(self):
        return self.inst.host.host._instances.get(self.inst_id) or {}

    def running(self):
        return bool(self.ev('waveform.running').get('waveform.running'))

    def connections(self):
        ev = self.ev(*['slot.%s.connection_id' % p for p in ('working_electrode', 'reference_electrode', 'counter_electrode', 'cell')])
        return {p: ev.get('slot.%s.connection_id' % p) for p in ('working_electrode', 'reference_electrode', 'counter_electrode', 'cell')}

    def cell(self):
        h = self.holding('cell')
        return h[0] if h else None

    def electrodes(self):
        return {c.id: c for p in self.PORTS for c in self.holding(p)}

    def top_down(self):
        """the cell top stands down on the rod (its plug in the cell on the pedestal)."""
        from . import part_moves_world as _PMW
        return not _PMW.top_raised(self.world, self.iid)

    def top_m(self):
        """step 3: where the cell top stands on the rod, m over its seat on a cell (0 = the cap's disc on the rim)."""
        from . import part_moves_world as _PMW
        return max(0.0, _PMW.value(self.world, '%s:%s' % (self.iid, _PMW.TOPS.get(self.iid, 'top'))))

    def tips_over_floor_m(self):
        """step 3: the mounted electrodes' tips over the floor of a cell on the pedestal."""
        return MOUNT_TIP_OVER_FLOOR_M + self.top_m()

    def tips_block(self, c):
        """step 3: the tips stand below the rim of cell c on the pedestal (it cannot go in or out under them): the gap in m (< 0) or None."""
        inner = c.info.get('interior') or {}
        floor = float(inner.get('floor_m') or 0.0)
        rim = float(c.info.get('height_m') or inner.get('height_m') or 0.0)
        gap = floor + self.tips_over_floor_m() - rim
        return gap if gap < 0.0 else None

    def check_top(self, verb):
        """the facts a raise-top / lower-top meets (part_moves_world._top_verb)."""
        if self.running():
            raise WorldError('BUSY', '%s is playing a technique: the cell stays as it is.' % self.iid, 'wait for it or stop it first.')
        if verb == 'lower-top' and self.cell() is None and not self.top_down():
            raise WorldError('NO_CELL', 'there is no cell on the pedestal of the cell stand of %s: lowered, the cell top would set the electrode '
                             'tips on the bare pedestal.' % self.iid)

    # ---------------------------------------------------------------- the questions
    def check_place(self, c, slot):
        if self.running():
            raise WorldError('BUSY', '%s is playing a technique: the cell stays as it is.' % self.iid, 'wait for it or stop it first.')
        if slot == 'cell':
            if c.family == 'electrode' or c.type_id not in STAND_CELLS:
                raise WorldError('DOES_NOT_FIT', 'the CHI220 cell stand holds its own glass cell (CHI222, 25 x 40 mm) under the cell top, '
                                 'not %s (%s).' % (c.id, c.info.get('name')),
                                 'pour or pipette the solution into a clean chi_cell_* (echem_drawer) first.')
            if self.tips_block(c) is not None:   # the cap with its plug and the electrodes stands over the pedestal
                raise WorldError('TOP_DOWN', 'the cell top of the stand of %s stands %.0f mm up the rod: the electrode tips are %.1f mm below the rim of %s, '
                                 'which does not go onto the pedestal under them.' % (self.iid, self.top_m() * 1e3, -self.tips_block(c) * 1e3, c.id))
            return
        if c.family != 'electrode' or role(self.world, c) not in ('working', 'counter', 'reference'):
            raise WorldError('DOES_NOT_FIT', '%s:%s takes a working, reference or counter electrode, not %s.' % (self.iid, slot, c.info.get('name')),
                             'electrodes are in the echem_drawer (analysis station).')
        # the cell top stands on the stand's rod with or without a cell: an electrode goes into its port either way

    def check_remove(self, c, slot):
        if self.running():
            raise WorldError('BUSY', '%s is playing a technique: the cell stays as it is.' % self.iid, 'wait for it or stop it first.')
        if slot == 'cell' and self.tips_block(c) is not None:  # the electrodes reach into the cell
            raise WorldError('TOP_DOWN', 'the cell top of the stand of %s stands %.0f mm up the rod: the electrode tips are %.1f mm below the rim of %s; '
                             'the cell does not come off the pedestal under them.' % (self.iid, self.top_m() * 1e3, -self.tips_block(c) * 1e3, c.id))

    def check_fill(self, c, slot):
        if slot != 'cell':
            raise WorldError('NOT_A_VESSEL', 'an electrode is not a vessel.')
        if self.running():
            raise WorldError('BUSY', '%s is playing a technique.' % self.iid, 'wait for it or stop it first.')

    def environment(self, c, slot):
        return {'target_K': self.world.ambient_K, 'evaporation': 'bridge'} if slot == 'cell' else {'target_K': self.world.ambient_K}

    def on_place(self, c, slot):
        return self.sync() or ''

    def on_remove(self, c, slot):
        c.location = {}
        self.sync()

    def on_fill(self, c, slot):
        return self.sync() or None

    def look_extra(self):
        """What the leads are clipped to and whether the potentiostat sees a complete cell (the reason when not; no numbers)."""
        conn = self.connections()
        lead = '; '.join('%s lead -> %s' % (k.split('_')[0], conn[k] or 'nothing') for k in ('working_electrode', 'reference_electrode',
                                                                                          'counter_electrode', 'cell'))
        spec, why, info = self.cell_spec()
        if not self._owned and self._rt_inst().get('template_cell') is not None:
            return ['leads: %s' % lead, 'the potentiostat sees: the default set-up cell (no cell of this lab in the stand yet)']
        if info.get('remote'):
            state = 'the working lead drives the rotating disk of %s' % info['remote']
        else:
            state = 'complete cell' if spec is not None else 'no complete cell (%s)' % why
        top = 'cell top: %s' % ('down on the cell' if self.top_m() < 0.001 else '%.0f mm up the rod (the electrode tips %.1f mm over a cell floor)' % (
            self.top_m() * 1e3, self.tips_over_floor_m() * 1e3))
        return ['leads: %s' % lead, top, 'the potentiostat sees: %s' % state]

    def encloses(self, c, slot):
        return slot == 'cell' and self.top_m() < 0.008   # the PTFE cell top closes the cell while its 8 mm plug is in the mouth

    # ---------------------------------------------------------------- the cell the runtime gets
    def cell_spec(self):
        """(spec for host_load_template_cell | None, why, info) from the stand, the electrodes and the leads."""
        cell = self.cell()
        conn = self.connections()
        pine = self.world.bridges.get(PINE)
        if conn['working_electrode'] and pine is not None and conn['working_electrode'] in {x.id for x in pine.holding('shaft')}:
            return None, 'the working lead is on the RRDE tip of %s (the rotator cell)' % PINE, {'remote': PINE}
        if cell is None:
            return None, 'no cell in the stand', {}
        el = self.electrodes()
        we, ref, ce = (el.get(conn[k]) if conn[k] else None for k in ('working_electrode', 'reference_electrode', 'counter_electrode'))
        if we is None or role(self.world, we) != 'working':
            return None, 'the working lead is not on a working electrode in this cell', {}
        if ref is None or role(self.world, ref) != 'reference':
            return None, 'the reference lead is not on a reference electrode in this cell', {}
        if ce is None or ce is we or role(self.world, ce) not in ('counter', 'working'):
            return None, 'the counter lead is not on a counter electrode in this cell', {}
        if conn['cell'] != cell.id:
            return None, 'the cell lead does not name the cell in the stand', {}
        h = E.fill_height_m(cell)                # the electrodes are mounted in the cell top, wherever it stands on the rod
        if h - self.tips_over_floor_m() < MIN_IMMERSION_M:
            return None, 'the electrode tips are not in the solution (%.1f mm of liquid; the tips stand %.1f mm over the cell floor, the cell top %.0f mm up the rod)' % (
                h * 1e3, self.tips_over_floor_m() * 1e3, self.top_m() * 1e3), {}
        liquid = _liquid(cell)
        T = min(373.15, max(273.15, cell.temperature_K))
        kappa, parts = E.conductivity(liquid)
        wd = E.electrode_data(self.world, we)
        rd = E.electrode_data(self.world, ref)
        if not rd.get('reference_id') and rd.get('potential_vs_she_v') is not None:
            # the stand's cell goes to the runtime by a record of its reference library; an electrode with another filling has none
            return None, 'the reference electrode %s (%s, %+.3f V vs SHE) is not a record of the potentiostat\'s reference library' % (
                ref.id, rd.get('fill') or rd.get('kind'), float(rd['potential_vs_she_v'])), {}
        r = 0.5 * float(wd.get('disk_diameter_m') or 0.003)
        ru_raw = E.disk_resistance(kappa, r)
        spec = {'couple_id': None, 'oxidant_concentration_mol_m3': 0.0, 'reductant_concentration_mol_m3': 0.0,
                'electrode_area_m2': float(wd.get('area_m2') or math.pi * r * r), 'temperature_k': round(T, 3),
                'reference_electrode_id': rd.get('reference_id') or 'refel_sce_sat_kcl',
                'uncompensated_resistance_ohm': min(RU_MAX_OHM, ru_raw), 'double_layer_capacitance_f_m2': E.DOUBLE_LAYER_F_M2}
        info = {'kappa_s_m': kappa, 'conductivity_parts': parts, 'ru_ohm': ru_raw, 'ru_clamped': ru_raw > RU_MAX_OHM,
                'supporting_electrolyte_mol_m3': E.supporting_electrolyte(liquid), 'solvent': E.main_solvent(liquid),
                'electrodes': {'working': we.id, 'reference': ref.id, 'counter': ce.id}, 'cell': cell.id}
        couples = E.couples_in(liquid)
        if couples:
            cid, d, c_red, c_ox = couples[0]
            if d.get('reference_required') and spec['reference_electrode_id'] != d['reference_required']:
                info['left_out'] = '%s: the library value is only usable against %s' % (cid, d['reference_required'])
            else:
                spec.update(couple_id=d['record'], oxidant_concentration_mol_m3=min(1e4, c_ox), reductant_concentration_mol_m3=min(1e4, c_red),
                            diffusion_override_m2_s={'oxidant': d['D_ox_m2_s'], 'reductant': d['D_red_m2_s']})
                info.update(couple=cid, c_red_mol_m3=c_red, c_ox_mol_m3=c_ox, couple_source=d['source'])
        return spec, 'cell ready', info

    def sync(self):
        """Load / unload the runtime's template cell to match the world; returns a note for the agent's reply (no numbers)."""
        cell = self.cell()
        if cell is not None or (self.connections().get('working_electrode') or '') in self.world.containers:
            self._owned = True        # a world cell in the stand, or the working lead on a world electrode (e.g. the RRDE tip)
        if not self._owned:
            return ''                 # the default lab's phantom cell stays until a world cell comes into the stand
        spec, why, info = self.cell_spec()
        key = json.dumps([spec, why], sort_keys=True, default=str)
        if key == self._key:
            return ''
        if self.running():
            self._pending = True
            return ''
        try:
            if spec is None:
                r = self.host_call('host_unload_template_cell', instance_id=self.inst_id)
                self.note(unloaded=r, why=why, **info)
            else:
                self.host_call('host_load_template_cell', instance_id=self.inst_id, cell=spec)
                self.note(loaded=spec, why=why, **info)
            self._key = key
            self._pending = False
            self.cell_spec_now = spec
            self.cell_info_now = dict(info, why=why) if spec is not None else None
        except ValueError as exc:
            self.note(refused=str(exc), spec=spec, why=why)
            self._pending = True
            return ''
        if spec is None:
            return 'the potentiostat sees no complete cell (%s)' % why if cell is not None else ''
        return 'the leads, electrodes and cell form a complete cell'

    def post_step(self, dt):
        if self._pending and not self.running():
            self.sync()

    # ---------------------------------------------------------------- the agent's calls
    def before_invoke(self, cap, args):
        if cap in ('electrochem.template_cv', 'electrochem.start', 'electrochem.configure_waveform'):
            self.sync()

    def after_invoke(self, cap, args, response):
        ok = response.get('status') in ('succeeded', 'accepted')
        if cap in ('slot.set_connection', 'power.set') and ok:
            self.sync()
        if cap == 'electrochem.template_cv' and ok:
            res = response.get('result') or {}
            dur = _num((res.get('scan') or {}).get('duration_s')) or 0.0
            self.note(measured='template_cv', args=dict(args or {}), cell=self.cell_spec_now, info=self.cell_info_now,
                      container=(self.cell_info_now or {}).get('cell'), t_start=self.world.backend.now(), duration_s=dur,
                      result={k: res.get(k) for k in ('cathodic_peak', 'anodic_peak', 'peak_separation_v', 'half_wave_potential_v',
                                                      'randles_sevcik_peak_current_a', 'current_overload')})
            if dur > 0:
                self.world.backend.advance(dur)        # the scan takes its time on the lab clock
        if cap == 'electrochem.start' and ok:
            prog = self.ev('waveform.program').get('waveform.program') or {}
            vals = prog.get('values') or []
            self.note(measured='playback', cell=self.cell_spec_now, info=self.cell_info_now, container=(self.cell_info_now or {}).get('cell'),
                      t_start=self.world.backend.now(), mode=prog.get('mode'),
                      n_points=len(vals), interval_s=prog.get('sample_interval_s'),
                      e_range=[min(vals), max(vals)] if vals else None)

    # ---------------------------------------------------------------- the evaluator's record
    def measurements(self):
        """[{'t', 'kind': template_cv | playback, 'cell': spec (None: no cell), 'result', ...}] oldest first."""
        return [n for n in self.notes if n.get('measured')]


# ======================================================================== Pine WaveVortex 10
class WaveVortex10Bridge(Bridge):
    slots = {'cell': {'fits': ('rde_cell', 'open_vessel'),
                      'about': 'enclosure floor, on the friction mat under the shaft: the Pine RDE cell (pine_cell_*, 150 mL: centre port under '
                               'the shaft, side ports for the electrodes) with at least 10 mm of solution (user guide DRU10158 p.30-31); a '
                               'beaker of 50-150 mL also stands here but has no port for an electrode; window up to set it in or take it out'},
             'shaft': {'fits': ('rrde_tip',),
                       'about': 'end of the rotating shaft: the RRDE tip screws on by hand with the rotator switched off and the window up '
                                '(p.28); at most 3000 rpm with the E6R1 tip (p.53)'},
             'port_1': {'fits': ('reference_electrode', 'counter_electrode'),
                        'about': 'reference or counter electrode in a side port (14/20) of the cell on the mat (user guide 4.9: mounted in '
                                 'side ports of the cell; the long Pine electrodes of the rde_tray), wired to the potentiostat that drives the disk'},
             'port_2': {'fits': ('reference_electrode', 'counter_electrode'),
                        'about': 'second electrode in a side port of the cell; the disk potential comes from the potentiostat whose working lead is '
                                 'on the tip (gamry_reference620: connect working=TIP reference=RE counter=CE cell=BEAKER, then hold a potential '
                                 'with a technique while the rotator acquires); window down to rotate'}}
    PORTS = ('port_1', 'port_2')
    PASSIVE_SLOTS = ('cell', 'shaft', 'port_1', 'port_2')
    LIFT_OPEN_M = 0.20                 # the runtime's window-up threshold (sample.load / unload)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock(world, DRAWER, DRAWER_STOCK)
        stock(world, 'glassware_cabinet', PINE_CELL_STOCK)       # the rotator's RDE cell
        stock(world, RDE_TRAY, RDE_TRAY_STOCK)                   # its long electrodes
        self._owned = False
        self._key = None
        self._phase = None
        self._ed_booked = 0.0
        self.sample_now = None
        self.config_now = None

    def _state(self):
        return self.ev('enclosure.lift_m', 'motor.true_rad_s', 'power.enabled', 'sample.loaded', 'acquisition.phase', 'head.lift_m')

    def _window_up(self, st=None):
        st = st or self._state()
        return (_num(st.get('enclosure.lift_m')) or 0.0) >= self.LIFT_OPEN_M - 1e-9

    def _still(self, st=None):
        st = st or self._state()
        return (_num(st.get('motor.true_rad_s')) or 0.0) <= 2 * math.pi / 60.0 and st.get('acquisition.phase') != 'running'

    def cell(self):
        h = self.holding('cell')
        return h[0] if h else None

    def tip(self):
        h = self.holding('shaft')
        return h[0] if h else None

    def electrodes(self):
        return {c.id: c for p in self.PORTS for c in self.holding(p)}

    def _need_open(self, what):
        st = self._state()
        if not self._window_up(st):
            raise WorldError('WINDOW_DOWN', 'the enclosure window of %s is down: %s needs it up (user guide p.30).' % (self.iid, what),
                             '`chemlab run %s open` first.' % self.iid)
        if not self._still(st):
            raise WorldError('ROTATING', '%s is rotating or acquiring.' % self.iid, 'stop the rotation and wait until it stands.')
        return st

    def check_place(self, c, slot):
        st = self._need_open('setting %s in' % c.id)
        if slot == 'cell':
            if c.family == 'electrode' or c.type_id not in CELL_BEAKERS + PINE_CELLS:
                raise WorldError('DOES_NOT_FIT', 'the cell on the friction mat is the Pine RDE cell or a beaker of 50-150 mL (%s is a %s).'
                                 % (c.id, c.info.get('name')), 'the rotator\'s cell is pine_cell_1 in the glassware cabinet.')
        elif slot == 'shaft':
            if c.family != 'electrode' or role(self.world, c) != 'rrde':
                raise WorldError('DOES_NOT_FIT', 'the shaft takes a Pine rotating electrode tip, not %s.' % c.info.get('name'),
                                 'the RRDE tip is rrde_tip_1 in the echem_drawer.')
            if st.get('power.enabled'):
                raise WorldError('POWER_ON', 'switch the rotator off before installing an electrode tip (user guide p.28, rotating shaft warning).',
                                 '`chemlab run %s power off`.' % self.iid)
        else:
            if c.family != 'electrode' or role(self.world, c) not in ('reference', 'counter'):
                raise WorldError('DOES_NOT_FIT', '%s:%s takes a reference or counter electrode.' % (self.iid, slot))
            if self.cell() is None:
                raise WorldError('NO_CELL', 'there is no cell on the mat to mount %s in.' % c.id, 'set the cell into %s:cell first.' % self.iid)
            cell = self.cell()
            ports = side_ports(self.world, cell)
            if not ports:
                raise WorldError('NO_PORT', '%s (%s) has no port that holds an electrode: the reference and counter electrodes are mounted in '
                                 'side ports of the cell (user guide 4.9).' % (cell.id, cell.info.get('name')),
                                 'the rotator\'s cell with side ports is pine_cell_1 in the glassware cabinet.')
            if len(self.electrodes()) >= len(ports):
                raise WorldError('PORTS_FULL', 'every side port of %s holds an electrode.' % cell.id)
            dia = ((self.world.catalog().get(c.type_id) or {}).get('outer') or {}).get('diameter_m')
            bore = min(min(p.get('bore_m') or [1.0]) for p in ports.values())
            if dia and dia > bore:
                raise WorldError('DOES_NOT_FIT', '%s (%.1f mm across) does not pass the %.1f mm bore of a side port of %s.'
                                 % (c.id, dia * 1e3, bore * 1e3, cell.id))

    def check_remove(self, c, slot):
        st = self._need_open('taking %s out' % c.id)
        if slot == 'shaft' and st.get('power.enabled'):
            raise WorldError('POWER_ON', 'switch the rotator off before removing the electrode tip (user guide p.28).',
                             '`chemlab run %s power off`.' % self.iid)
        if slot == 'cell' and self.electrodes():
            raise WorldError('ELECTRODES_IN_CELL', 'electrodes are clamped in %s: take them out first.' % c.id,
                             'pick %s first.' % ', '.join(sorted(self.electrodes())))

    def check_reach(self, c, slot, verb):
        self._need_open('%s at %s' % (verb, c.id))

    def check_fill(self, c, slot):
        if slot != 'cell':
            raise WorldError('NOT_A_VESSEL', 'an electrode is not a vessel.')
        self._need_open('filling the cell')

    def environment(self, c, slot):
        return {'target_K': self.world.ambient_K}

    def on_place(self, c, slot):
        self.sync()
        if self.cell() is not None and self.tip() is not None and self.sample_now is None:
            return 'no measurable solution under the tip: %s' % self.sample_args()[1]
        return ''

    def on_remove(self, c, slot):
        c.location = {}
        self.sync()

    def look_extra(self):
        st = self._state()
        e, why, _ = self.disk_drive()
        return ['window %s; rotator %s; the disk: %s' % ('up' if self._window_up(st) else 'down', 'on' if st.get('power.enabled') else 'off',
                                                         why if e is None else 'held by the potentiostat'),
                'the solution under the tip: %s' % ('measurable' if self.sample_now is not None else
                                                    (self.sample_args()[1] if self.cell() is not None else 'no cell'))]

    def on_fill(self, c, slot):
        self.sync()
        if self.cell() is not None and self.tip() is not None and self.sample_now is None:
            return 'no measurable solution under the tip: %s' % self.sample_args()[1]
        return None

    # ---------------------------------------------------------------- the solution the runtime gets
    def sample_args(self):
        cell, tip = self.cell(), self.tip()
        if cell is None or tip is None:
            return None, 'no cell under the tip' if tip is not None else 'no tip on the shaft'
        liquid = _liquid(cell)
        vol = E.liquid_volume_m3(liquid)
        h = E.fill_height_m(cell)
        if h < PINE_MIN_DEPTH_M:
            return None, 'the tip does not reach 5-10 mm under the surface (%.1f mm of liquid)' % (h * 1e3)
        nu = E.kinematic_viscosity(liquid)
        if nu is None:
            return None, 'no cited kinematic viscosity for this solvent (aqueous solutions only)'
        lib = set(json.loads(E.PINE_LIBRARY.read_text(encoding='utf-8'))['substances'])
        ions = {k: v for k, v in E.ions(liquid, vol).items() if k in lib}
        metal = {k: v for k, v in ions.items() if k in E.METAL_IONS}
        if metal:
            ion = max(metal, key=metal.get)
            n = E.METAL_IONS[ion][1]
            e0 = E.e0_vs_she(E.METAL_IONS[ion][2])
        else:
            cations = {k: v for k, v in ions.items() if k.endswith(('cation1', 'cation2', 'cation3')) and k != 'h_cation1'}
            if not cations:
                return None, 'no ion of the runtime library in the solution'
            ion = max(cations, key=cations.get)
            n = int(json.loads(E.PINE_LIBRARY.read_text(encoding='utf-8'))['substances'][ion]['charge'])
            rec = {'na_cation1': 'redox_nap_to_na_s', 'k_cation1': 'redox_kp_to_k_s', 'li_cation1': 'redox_lip_to_li_s',
                   'mg_2_cation2': 'redox_mgp2_to_mg_s', 'ca_2_cation2': 'redox_cap2_to_ca_s'}.get(ion)
            e0 = E.e0_vs_she(rec) if rec else -2.0
        c_mol = max(1e-6, min(1e3, ions[ion]))
        args = {'substance_id': ion, 'volume_m3': max(1e-6, min(1e-3, vol)), 'concentration_mol_m3': c_mol,
                'kinematic_viscosity_m2_s': nu, 'immersion_m': PINE_IMMERSION_M, 'reaction': 'generator_collector',
                'disk_electrons': float(n), 'ring_electrons': 1.0, 'intermediate_fraction': 0.0, 'decay_rate_s': 0.0,
                'accept_effective_redox': True}
        return dict(args, _e0_vs_she=e0, _container=cell.id, _tip=tip.id), 'ready'

    def sync(self):
        cell = self.cell()
        if cell is not None:
            self._owned = True
        if not self._owned:
            return
        args, why = self.sample_args()
        key = json.dumps([args, why], sort_keys=True, default=str)
        if key == self._key:
            return
        st = self._state()
        if not self._window_up(st) or not self._still(st):
            return                       # the solution only changes with the window up (check_fill / check_reach)
        if st.get('sample.loaded'):
            r = self.ev_invoke('sample.unload', {})
            self.note(unloaded=r.get('status'), error=(r.get('error') or {}).get('code'))
        self._ed_booked = self._ledger().get('disk_electron_mol', 0.0)
        self.sample_now = None
        if args is not None:
            pub = {k: v for k, v in args.items() if not k.startswith('_')}
            pub['sample_id'] = self.sample_id(cell)
            r = self.ev_invoke('sample.load', pub)
            ok = r.get('status') == 'succeeded'
            self.note(container=cell.id, registered=pub['sample_id'] if ok else None, args=pub, e0_vs_she=args['_e0_vs_she'], why=why,
                      error=None if ok else (r.get('error') or {}))
            if ok:
                self.sample_now = args
        else:
            self.note(container=cell.id if cell else None, registered=None, why=why)
        self._key = key

    def _ledger(self):
        r = self.ev_invoke('ledger.read', {})
        return (r.get('result') or {}) if r.get('status') == 'succeeded' else {}

    # ---------------------------------------------------------------- the disk potential from the potentiostat
    def disk_drive(self):
        """(disk potential vs the RE in the cell or None for open circuit, why, the RE electrode or None)."""
        g = self.world.bridges.get(GAMRY)
        tip, cell = self.tip(), self.cell()
        if g is None or tip is None or cell is None:
            return None, 'no potentiostat drives the disk', None
        conn = g.connections()
        el = self.electrodes()
        ref, ce = el.get(conn['reference_electrode'] or ''), el.get(conn['counter_electrode'] or '')
        if conn['working_electrode'] != tip.id:
            return None, 'the potentiostat working lead is not on the tip', None
        if ref is None or role(self.world, ref) != 'reference':
            return None, 'the potentiostat reference lead is not on a reference electrode in this cell', None
        if ce is None or role(self.world, ce) not in ('counter', 'working'):
            return None, 'the potentiostat counter lead is not on a counter electrode in this cell', None
        if conn['cell'] != cell.id:
            return None, 'the potentiostat cell lead does not name this cell', None
        ev = g.ev('power.enabled', 'waveform.running', 'output.commanded_potential_v', 'waveform.program')
        e = _num(ev.get('output.commanded_potential_v'))
        if not ev.get('power.enabled') or not ev.get('waveform.running') or e is None:
            return None, 'the potentiostat holds no potential (switch it on and run a potential technique)', ref
        return e, 'disk at the potentiostat potential', ref

    def before_invoke(self, cap, args):
        if cap != 'acquisition.start' or self.sample_now is None:
            return
        e, why, ref = self.disk_drive()
        e0 = self.sample_now['_e0_vs_she'] - (E.electrode_reference_vs_she(self.world, ref) if ref else 0.0)   # that electrode's own potential
        open_circuit = e is None
        disk = (e0 + 1.0) if open_circuit else max(-3.0, min(3.0, e))
        cfg = {'reference_electrode': (E.describe_electrode(self.world, ref) if ref else 'none (open circuit)'),
               'disk_potential_v': disk, 'ring_potential_v': max(-3.0, min(3.0, e0 - 0.3)), 'disk_e0_v': max(-2.0, min(2.0, e0)),
               'ring_e0_v': max(-2.0, min(2.0, e0)), 'rate_m_s': K0_CU_M_S, 'ring_transition_v': 0.02, 'accept_external_bipotentiostat': True}
        r = self.ev_invoke('electrochem.configure', cfg)
        self.config_now = dict(cfg, open_circuit=open_circuit, why=why)
        self.note(configured=r.get('status'), electrochem=self.config_now)

    def after_invoke(self, cap, args, response):
        if cap == 'acquisition.start' and response.get('status') in ('succeeded', 'accepted'):
            ev = self.ev('speed.target_rad_s', 'motor.true_rad_s')
            self.note(measured='acquisition', t_start=self.world.backend.now(), args=dict(args or {}), sample=self.sample_now,
                      electrochem=self.config_now, target_rad_s=_num(ev.get('speed.target_rad_s')), rad_s=_num(ev.get('motor.true_rad_s')))

    def post_step(self, dt):
        if self.sample_now is None:
            return
        ph = self.ev('acquisition.phase').get('acquisition.phase')
        if ph == self._phase and ph != 'running':
            return
        self._phase = ph
        led = self._ledger()
        ed = float(led.get('disk_electron_mol') or 0.0)
        d = ed - self._ed_booked
        ion = self.sample_now.get('substance_id')
        if d > 0 and ion in E.METAL_IONS:
            cell = self.cell()
            if cell is not None:
                moved = book_deposition(cell, ion, d / E.METAL_IONS[ion][1], onto=self.tip())
                args, why = self.sample_args()                     # the runtime's own bath already lost what it plated
                self._key = json.dumps([args, why], sort_keys=True, default=str)
                acc = self._plated = getattr(self, '_plated', None) or {}
                for sid, kg in moved.items():
                    acc[sid] = acc.get(sid, 0.0) + kg
        self._ed_booked = ed
        if ph in ('succeeded', 'cancelled', 'failed'):
            r = self.ev_invoke('process.measure', {})
            pts = (r.get('result') or {}).get('points') or []
            self.note(acquisition_end=ph, n_points=len(pts), last=pts[-1] if pts else None, plated=getattr(self, '_plated', None) or {},
                      onto=self.tip().id if self.tip() else None)
            self._plated = {}

    def measurements(self):
        """Acquisitions: [{'t_start', 'sample', 'electrochem', 'target_rad_s', ...}] oldest first."""
        return [n for n in self.notes if n.get('measured')]


# ======================================================================== IKA ElectraSyn 2.0
class ElectraSynBridge(Bridge):
    slots = {'vial': {'fits': ('electrasyn_vial_10ml',),
                      'about': 'single vial holder: an IKA ElectraSyn 10 mL vial (stir bar included) with about 3-10 mL of the solution and '
                               'its lid on, the electrodes in the lid (operating instructions p.14 \'Prepare vial\': electrodes into the lid while '
                               'it is off the vial - `chemlab robot place ELECTRODE VIAL:we` / `VIAL:ce` with the lid off - then the lid onto '
                               'the vial, then the vial into the holder, where the lid\'s contacts meet the head); lid position W holds the '
                               'working electrode (the cell voltage is CE minus WE: with a positive current the cathode), C the counter '
                               'electrode, about 3 mm apart; the electrolysis needs a conducting solution (supporting electrolyte) or the '
                               'cell voltage reaches its limit'}}
    PASSIVE_SLOTS = ('vial',)
    CAP_UP_M = 0.079                   # the runtime's raised-cap threshold (sample.configure / unload)
    UPDATE_EVERY_S = 30.0              # circuit refresh while running

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock(world, TRAY, TRAY_STOCK)
        self._owned = False
        self._key = None
        self._q = None                 # the runtime's charge counter at the last world step
        self._extents = {}             # vial id -> {reaction id: extent mol booked onto the electrode}
        self._last_update = None
        self._plated = {}
        self.cell_now = None
        self._own_from_start()

    def _own_from_start(self):
        """the world owns the vial holder from the start.  The runtime comes up with a cell of its own (sample.loaded
        true) while the world's holder is empty, so `run ika_electrasyn2 start` / `call acquisition.start` ran with no vial; that
        cell is taken out now (the runtime unloads with its cap up; the cap is set back where it was), and from here the runtime's
        cell is the world's (sync)."""
        try:
            st = self._st()
            if self.vial() is None and st.get('sample.loaded'):
                was_down = not self.cap_up(st)
                self._owned = True
                self._set_lift(self.CAP_UP_M + 0.001, st)
                r = self.ev_invoke('sample.unload', {})
                self._key = json.dumps([None, 'vial and both electrodes needed'], sort_keys=True, default=str)
                if was_down:
                    self._set_lift(0.0)
                if r.get('status') not in ('succeeded', 'accepted'):
                    self.note(unloaded=r.get('status'), error=(r.get('error') or {}).get('code'), why='start: no vial in the holder')
        except Exception as exc:                                            # noqa: BLE001 - a runtime without these slots
            self.note(start_unload_failed='%s: %s' % (type(exc).__name__, exc))

    def _st(self, *extra):
        return self.ev('cap.lift_m', 'cycle.phase', 'sample.loaded', 'stir.actual_rad_s', 'power.enabled', *extra)

    def cap_up(self, st=None):
        st = st or self._st()
        return (_num(st.get('cap.lift_m')) or 0.0) >= self.CAP_UP_M - 1e-9

    def encloses(self, c, slot):
        return slot == 'vial' and bool(c.closure) and c.cap == 'on'       # the vial's own lid (with the electrodes) closes it

    def vial(self):
        h = self.holding('vial')
        return h[0] if h else None

    def electrode(self, slot):
        """The electrode at lid position ``slot`` of the vial in the holder, while that lid is on the vial (world-text-3)."""
        v = self.vial()
        if v is None or v.cap != 'on':
            return None
        for c in self.world.containers.values():
            if c.location.get('on') == v.id and c.location.get('position') == slot:
                return c
        return None

    def _not_running(self):
        st = self._st()
        if st.get('cycle.phase') == 'running':
            raise WorldError('BUSY', '%s is electrolysing.' % self.iid, 'stop the run first.')
        return st

    def check_place(self, c, slot):
        self._not_running()
        if c.type_id != 'labware.ika_electrasyn_vial_10ml':
            raise WorldError('DOES_NOT_FIT', 'the vial holder takes an IKA ElectraSyn 10 mL vial, not %s.' % c.info.get('name'),
                             'the vials are in the electrasyn_tray (fume hood).')

    def check_remove(self, c, slot):
        st = self._not_running()
        if slot == 'vial' and (_num(st.get('stir.actual_rad_s')) or 0.0) > 1e-9:
            raise WorldError('STIRRING', 'the stir bar is turning under %s.' % c.id, '`chemlab run %s stir 0` first.' % self.iid)

    def check_uncap(self, c, slot):
        self._not_running()

    def check_reach(self, c, slot, verb):
        self._not_running()

    def check_fill(self, c, slot):
        self._not_running()

    def environment(self, c, slot):
        st = self._st()
        if slot != 'vial':
            return {'target_K': self.world.ambient_K}
        env = {'target_K': self.world.ambient_K, 'stirred': (_num(st.get('stir.actual_rad_s')) or 0.0) > 0}
        if c.closure and c.cap == 'on':
            env['evaporation'] = 'bridge'          # the lid with the electrodes closes the vial (assumption: no solvent loss; gases vent)
            env['drives'] = {'cell_current_A': getattr(self, '_drive_A', 0.0)}
        return env

    def on_place(self, c, slot):
        self.sync()
        return ''

    def on_remove(self, c, slot):
        c.location = {}
        self.sync()

    def on_fill(self, c, slot):
        self.sync()

    # ---------------------------------------------------------------- the world cell
    def emf_v(self, vial):
        """Decomposition voltage of the electrolysis the solution supports (thermodynamic, echem module doc): O2/H2O against the most
        easily reduced metal ion, else water electrolysis 1.229 V (aqueous), else 2.0 V (assumption for an organic solution)."""
        liquid = _liquid(vial)
        metals = E.metal_ions_in(liquid)
        e_o2 = E.e0_vs_she(E.O2_H2O_RECORD)
        if metals:
            best = max(metals, key=lambda ion: E.e0_vs_she(E.METAL_IONS[ion][2]))
            return max(0.0, e_o2 - E.e0_vs_she(E.METAL_IONS[best][2]))
        return e_o2 if E.main_solvent(liquid) == 'water' else 2.0

    def cell_args(self):
        vial, we, ce = self.vial(), self.electrode('we'), self.electrode('ce')
        if vial is None or we is None or ce is None:
            return None, 'vial and both electrodes needed'
        liquid = _liquid(vial)
        vol = E.liquid_volume_m3(liquid)
        h = E.fill_height_m(vial)
        d = E.electrode_data(self.world, we)
        dip = h - float(d.get('bottom_clearance_m') or 0.005)
        if dip < MIN_IMMERSION_M or vol < 1e-6:
            return None, 'the electrodes do not dip into the solution (%.1f mm of liquid)' % (h * 1e3)
        if vol > 1e-5:
            return None, 'more than 10 mL in the vial'
        kappa, _ = E.conductivity(liquid)
        area = float(d.get('width_m') or 0.008) * dip
        args = {'container_id': vial.id, 'volume_m3': vol, 'mass_kg': max(1e-4, min(0.1, vial.contents_kg())),
                'conductivity_s_m': max(1e-6, min(100.0, kappa)), 'electrode_area_m2': max(1e-7, min(1e-3, area)),
                'electrode_gap_m': float(d.get('gap_m') or 0.003), 'emf_v': round(self.emf_v(vial), 4),
                'temperature_k': min(323.15, max(278.15, vial.temperature_K)),
                'working_material': d.get('material') or 'graphite',
                'counter_material': E.electrode_data(self.world, ce).get('material') or 'graphite'}
        return args, 'ready'

    def sync(self):
        if self.vial() is not None:
            self._owned = True
        if not self._owned:
            return
        args, why = self.cell_args()
        key = json.dumps([args, why], sort_keys=True, default=str)
        st = self._st()
        if st.get('cycle.phase') == 'running':
            return
        if key == self._key:
            self._lid_to_runtime(st)
            return
        if st.get('sample.loaded'):
            if (_num(st.get('stir.actual_rad_s')) or 0.0) > 1e-9:
                return
            self._set_lift(self.CAP_UP_M + 0.001, st)          # the runtime unloads / loads with its cap up
            r = self.ev_invoke('sample.unload', {})
            self.note(unloaded=r.get('status'), error=(r.get('error') or {}).get('code'))
        self.cell_now = None
        if args is not None:
            self._set_lift(self.CAP_UP_M + 0.001)
            try:
                self.host_call('host_load_world_cell', **args)
                self.cell_now = args
                self.note(loaded=args, why=why)
            except Exception as exc:                                    # noqa: BLE001 - the runtime's refusal
                self.note(refused=str(exc), args=args)
        else:
            self.note(loaded=None, why=why)
        self._key = key
        self._lid_to_runtime()

    def requirement_detail(self, slot):
        """what the world lacks when the runtime has no cell (``sample.loaded`` false), from the vial in the
        holder, its lid, the electrodes in the lid and the liquid (the same tests as cell_args); None: nothing found in the world."""
        if slot != 'sample.loaded':
            return None
        inst = self.iid
        v = self.vial()
        if v is None:
            return ('the vial holder of %s is empty: no ElectraSyn vial is in it.' % inst, 'see `chemlab robot look %s`.' % inst)
        look = 'see `chemlab robot look %s` and `chemlab robot look %s`.' % (inst, v.id)
        if v.cap != 'on':
            return ('%s is in the vial holder of %s with its lid off: the electrodes sit in the lid and meet the head of %s only '
                    'through the lid on the vial, so %s has no cell to run.' % (v.id, inst, inst, inst), look)
        missing = [name for pos, name in (('we', 'W (working electrode)'), ('ce', 'C (counter electrode)')) if self.electrode(pos) is None]
        if missing:
            return ('%s is in the vial holder of %s with its lid on, but the lid holds no electrode at position %s, so %s has no '
                    'cell to run.' % (v.id, inst, ' and none at '.join(missing), inst), look)
        args, why = self.cell_args()
        if args is None:
            return ('%s is in the vial holder of %s with both electrodes in its lid, but %s, so %s has no cell to run.' % (
                v.id, inst, why, inst), look)
        return None

    LID_UP_M = 0.08                    # the runtime's raised electrode cap (its slot maximum)

    def _set_lift(self, lift, st=None):
        """Trusted host: the runtime's electrode cap to ``lift`` (evaluator invoke, no agent call), when it is not there yet."""
        st = st or self._st()
        cur = _num(st.get('cap.lift_m')) or 0.0
        if (lift >= self.CAP_UP_M - 1e-9) == (cur >= self.CAP_UP_M - 1e-9):
            return
        r = self.ev_invoke('cap.set_lift', {'lift_m': min(self.LID_UP_M, lift) if lift >= self.CAP_UP_M - 1e-9 else 0.0})
        if r.get('status') not in ('succeeded', 'accepted'):
            self.note(cap_follow=lift, error=(r.get('error') or {}).get('code'))

    def _lid_to_runtime(self, st=None):
        """world-text-3: with a vial in the holder the runtime's cap is that vial's lid - down when the lid is on, up when it is off."""
        v = self.vial()
        if v is not None and v.closure:
            self._set_lift(0.0 if v.cap == 'on' else self.LID_UP_M, st)

    # ---------------------------------------------------------------- current -> world chemistry
    def pre_step(self, dt):
        """The charge the runtime passed over the last clock step drives the vial's Faraday templates (the runtime has already stepped:
        the backend defers the instruments before the world step)."""
        if self.cell_now is None:
            self._drive_A = 0.0
            return
        q = _num(self.ev('electrochem.charge_c').get('electrochem.charge_c')) or 0.0
        ph = self.ev('cycle.phase').get('cycle.phase')
        if self._q is None or q < self._q - 1e-12:          # a new run resets the runtime's counter
            self._q = 0.0 if ph == 'running' else q
        dq = max(0.0, q - self._q)
        self._q = q
        self._drive_A = dq / dt if dt > 0 else 0.0

    def post_step(self, dt):
        vial, we = self.vial(), self.electrode('we')
        if vial is not None and vial.closure and (vial.cap == 'on') != (not self.cap_up()):
            self.sync()                                         # a robot uncap / recap of the vial in the holder moved its lid
        if vial is None or vial.kinetics is None:
            return
        booked = self._extents.setdefault(vial.id, {})
        for t in vial.kinetics.templates:
            rid = t['reaction_id']
            if int(t['rate']['level']) != 5 or (t['rate'].get('electrode') or '') != 'cathode':
                continue
            metals = [sid for sid in t['products'] if sid in ('silver', 'copper')]
            if not metals:
                continue
            ext = vial.kinetics.extent_mol.get(rid, 0.0)
            d = ext - booked.get(rid, 0.0)
            if d <= 0:
                continue
            booked[rid] = ext
            if we is None:
                continue
            for sid in metals:
                kg = min(vial.mass(sid), d * float(t['products'][sid]) * S.molar_mass(sid))
                if kg > 0:
                    vial.add(sid, -kg)
                    we.add(sid, kg)
                    acc = self._plated.setdefault((we.id, rid), {})
                    acc[sid] = acc.get(sid, 0.0) + kg
        st_phase = self.ev('cycle.phase').get('cycle.phase')
        if st_phase == 'running':
            self._note_start()
        if st_phase != 'running' and self._plated:          # the run ended: one note of what went onto the electrode
            for (eid, rid), moved in self._plated.items():
                self.note(plated=moved, onto=eid, reaction=rid, run_phase=st_phase)
            self._plated = {}
        now = self.world.backend.now()
        if self.cell_now is not None and st_phase == 'running' and (self._last_update is None or now - self._last_update >= self.UPDATE_EVERY_S):
            self._last_update = now
            kappa, _ = E.conductivity(_liquid(vial))
            try:
                self.host_call('host_update_world_cell', conductivity_s_m=max(1e-6, min(100.0, kappa)), emf_v=round(self.emf_v(vial), 4))
            except Exception:                                           # noqa: BLE001
                pass

    def after_invoke(self, cap, args, response):
        ok = response.get('status') in ('succeeded', 'accepted')
        v = self.vial()
        if cap in ('cap.set_lift', 'panel.press', 'panel.turn') and ok and v is not None and v.closure:
            v.cap = 'off' if self.cap_up() else 'on'            # world-text-3: the agent lifted / set the vial's lid in the holder
        if cap in ('cap.set_lift', 'panel.press', 'panel.turn') and ok:
            self.sync()
        if ok and cap in ('acquisition.start', 'panel.press', 'panel.turn'):
            self._note_start()            # a run started by a call or by the panel (knob push on the edit screen)

    def _note_start(self):
        """One 'electrolysis' record per run (the runtime's operation id), with the method and the world cell it ran on."""
        op = getattr(self.inst.host.host, 'operation_id', None)
        if self.ev('cycle.phase').get('cycle.phase') != 'running' or op is None or op == getattr(self, '_noted_op', None):
            return
        self._noted_op = op
        m = self.ev('method.mode', 'method.current_a', 'method.cell_voltage_v', 'method.stop_by', 'method.duration_s',
                    'method.charge_target_c', 'stir.target_rad_s')
        self.note(measured='electrolysis', t_start=self.world.backend.now(), method=m, cell=self.cell_now, operation=op,
                  vial=self.vial().id if self.vial() else None, we=(self.electrode('we') or None) and self.electrode('we').id)

    def measurements(self):
        return [n for n in self.notes if n.get('measured')]


# ======================================================================== CH Instruments 440C EQCM
class CHI440CBridge(Bridge):
    CELL_ID = 'eqcm_cell'
    slots = {'cell': {'fits': ('instrument_sample_space',),
                      'about': 'the EQCM cell (CHI127, sample well eqcm_cell): the gold quartz crystal (CHI125A, 0.196 cm2) is its floor and working '
                               'electrode, its top holds the reference and counter electrodes (CHI brochure p.6); lift the lid (`chemlab run '
                               'ch_chi440c open`) and pipette 1-3 mL of the plating bath in, close it to measure; a new bath after a plating goes '
                               'onto a fresh crystal'}}
    PASSIVE_SLOTS = ('cell',)
    LID_OPEN_M = 0.03                   # the runtime's lid threshold (sample.load / unload / crystal.clean)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.cell = internal(world, self.CELL_ID, iid, 'cell', 'EQCM cell of the CHI 440C (CHI127, crystal CHI125A)', EQCM_CELL_M3,
                             'EQCM cell (sample well)')
        self._owned = False
        self._film_booked = 0.0
        self._key = None
        self.sample_now = None
        self._phase = None

    def _st(self):
        return self.ev('lid.lift_m', 'acquisition.phase', 'sample.loaded', 'film.true_mass_kg', 'power.enabled')

    def _lid_open(self, st=None):
        st = st or self._st()
        return (_num(st.get('lid.lift_m')) or 0.0) >= self.LID_OPEN_M - 1e-9

    def encloses(self, c, slot):
        return not self._lid_open()                      # the cell top with its electrodes closes the EQCM cell

    def check_place(self, c, slot):
        raise WorldError('DOES_NOT_FIT', 'the EQCM cell is part of %s: nothing is set into it.' % self.iid,
                         'pipette the bath into %s with the lid lifted (`chemlab robot pipette --from BOTTLE --to %s --volume 2mL`).'
                         % (self.CELL_ID, self.CELL_ID))

    def check_reach(self, c, slot, verb):
        st = self._st()
        if st.get('acquisition.phase') == 'running':
            raise WorldError('BUSY', '%s is acquiring.' % self.iid, 'wait for it or stop it.')
        if not self._lid_open(st):
            raise WorldError('LID_CLOSED', 'the cell lid of %s is down.' % self.iid, '`chemlab run %s open` first.' % self.iid)

    def check_fill(self, c, slot):
        self.check_reach(c, slot, 'fill')
        st = self._st()
        if (_num(st.get('film.true_mass_kg')) or 0.0) > 0 and _liquid(self.cell):
            raise WorldError('FILM_ON_CRYSTAL', 'the crystal carries a plated film under the bath in %s: a new bath goes onto a fresh crystal.'
                             % self.CELL_ID, 'pipette the bath out completely first (the crystal is then changed).')

    def environment(self, c, slot):
        return {'target_K': self.world.ambient_K, 'evaporation': 'bridge'}     # the cell top covers the bath (assumption)

    def on_fill(self, c, slot):
        self.sync()

    def sample_args(self):
        liquid = _liquid(self.cell)
        vol = E.liquid_volume_m3(liquid)
        if vol <= 0:
            return None, 'empty'
        cu = E.metal_ions_in(liquid).get('cu_2_cation2')
        if not cu:
            return None, 'no copper(II) in the bath: the EQCM runtime models copper plating only'
        kappa, _ = E.conductivity(liquid)
        e0 = E.e0_vs_she(E.METAL_IONS['cu_2_cation2'][2]) - E.reference_vs_she(EQCM_RE_ID)
        args = {'substance_id': 'copper', 'process': 'electrodeposition', 'volume_m3': max(1e-9, min(1e-5, vol)),
                'concentration_mol_m3': max(1e-9, min(1e4, cu)), 'formal_potential_v': round(e0, 4),
                'exchange_current_a': EQCM_J0_A_M2 * EQCM_CRYSTAL_AREA_M2,
                'series_resistance_ohm': min(1e9, E.disk_resistance(kappa, EQCM_AU_RADIUS_M)), 'site_capacity_mol': 1e-8,
                'adsorption_on_m3_mol_s': 0.0, 'desorption_off_s': 0.0, 'accept_kinetics_surrogate': True}
        return args, 'ready'

    def sync(self):
        if _liquid(self.cell):
            self._owned = True
        if not self._owned:
            return
        args, why = self.sample_args()
        key = json.dumps([args, why], sort_keys=True, default=str)
        if key == self._key:
            return
        st = self._st()
        if not self._lid_open(st) or st.get('acquisition.phase') == 'running':
            return
        if st.get('sample.loaded'):
            r = self.ev_invoke('sample.unload', {})
            self.note(unloaded=r.get('status'), error=(r.get('error') or {}).get('code'))
        film = _num(self._st().get('film.true_mass_kg')) or 0.0
        if film > 0 and args is not None:
            r = self.ev_invoke('crystal.clean', {})
            gone = self.cell.take_mass('copper', self.cell.mass('copper'))
            self.note(crystal_changed=True, waste_film_kg=film, removed_from_cell=gone, status=r.get('status'))
            self._film_booked = 0.0
        self.sample_now = None
        if args is not None:
            pub = dict(args, sample_id=self.sample_id(self.cell))
            r = self.ev_invoke('sample.load', pub)
            ok = r.get('status') == 'succeeded'
            self.note(container=self.cell.id, registered=pub['sample_id'] if ok else None, args=pub,
                      error=None if ok else (r.get('error') or {}))
            if ok:
                self.sample_now = pub
        else:
            self.note(container=self.cell.id, registered=None, why=why)
        self._key = key

    def post_step(self, dt):
        if self._owned and not _liquid(self.cell) and self.sample_now is not None:
            st = self._st()
            if self._lid_open(st) and st.get('acquisition.phase') != 'running':
                r = self.ev_invoke('sample.unload', {})
                self.note(unloaded=r.get('status'), why='the bath was taken out')
                self.sample_now = None
                self._key = None
        if self.sample_now is None:
            return
        st = self._st()
        ph = st.get('acquisition.phase')
        if ph == self._phase and ph != 'running':
            return
        self._phase = ph
        film = _num(st.get('film.true_mass_kg')) or 0.0
        d_mol = (film - self._film_booked) / S.molar_mass('copper')
        if abs(d_mol) > 0:
            moved = book_deposition(self.cell, 'cu_2_cation2', d_mol)
            if moved:
                self._film_booked = film
                # what the plating did to the bath is the runtime's own state: no re-registration (and no crystal change) for it
                args, why = self.sample_args()
                self._key = json.dumps([args, why], sort_keys=True, default=str)
                acc = self._plated = getattr(self, '_plated', None) or {}
                for sid, kg in moved.items():
                    acc[sid] = acc.get(sid, 0.0) + kg
        if ph in ('succeeded', 'cancelled', 'failed'):
            self.note(acquisition_end=ph, film_kg=film, plated=getattr(self, '_plated', None) or {})
            self._plated = {}

    def after_invoke(self, cap, args, response):
        if cap == 'acquisition.start' and response.get('status') in ('succeeded', 'accepted'):
            self.note(measured='eqcm', t_start=self.world.backend.now(), sample=self.sample_now,
                      method=self.ev('method.configured').get('method.configured'))
        if cap == 'lid.set' and response.get('status') == 'succeeded':
            self.sync()

    def measurements(self):
        return [n for n in self.notes if n.get('measured')]


# ======================================================================== CH Instruments 920D SECM
class CHI920DBridge(Bridge):
    CELL_ID = 'secm_cell'
    slots = {'cell': {'fits': ('instrument_sample_space',),
                      'about': 'the SECM cell (sample well secm_cell): with the probe retracted at least 1 mm, pipette a few mL of the mediator '
                               'solution in (the substrate under it is not part of this lab: the cell floor is an inert, insulating plane)'}}
    PASSIVE_SLOTS = ('cell',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.cell = internal(world, self.CELL_ID, iid, 'cell', 'SECM cell of the CHI 920D', SECM_CELL_M3, 'SECM cell (sample well)')
        self._owned = False
        self._key = None
        self.sample_now = None

    def _st(self):
        return self.ev('stage.z_m', 'acquisition.phase', 'sample.loaded')

    def check_place(self, c, slot):
        raise WorldError('DOES_NOT_FIT', 'the SECM cell is part of %s: nothing is set into it.' % self.iid,
                         'pipette the solution into %s with the probe retracted.' % self.CELL_ID)

    def check_reach(self, c, slot, verb):
        st = self._st()
        if st.get('acquisition.phase') == 'running':
            raise WorldError('BUSY', '%s is scanning.' % self.iid, 'wait for it or stop it.')
        if (_num(st.get('stage.z_m')) or 0.0) < 0.001:
            raise WorldError('PROBE_DOWN', 'the probe of %s is within 1 mm of the cell floor.' % self.iid,
                             'retract it first (`chemlab run %s move z=5mm`).' % self.iid)

    def check_fill(self, c, slot):
        self.check_reach(c, slot, 'fill')

    def environment(self, c, slot):
        return {'target_K': self.world.ambient_K, 'evaporation': 'bridge'}

    def on_fill(self, c, slot):
        self.sync()

    def sample_args(self):
        liquid = _liquid(self.cell)
        vol = E.liquid_volume_m3(liquid)
        if vol <= 0:
            return None, 'empty'
        lib = set(json.loads(E.PINE_LIBRARY.read_text(encoding='utf-8'))['substances'])
        metals = {k: v for k, v in E.metal_ions_in(liquid).items() if k in lib}
        if not metals:
            return None, 'no mediator of the runtime library in the solution'
        ion = max(metals, key=metals.get)
        metal, n, rec = E.METAL_IONS[ion]
        e0 = E.e0_vs_she(rec) - E.reference_vs_she(SECM_RE_ID)
        args = {'substance_id': ion, 'volume_m3': max(1e-12, min(1e-3, vol)), 'concentration_mol_m3': max(1e-9, min(1e5, metals[ion])),
                'oxidized_fraction': 1.0, 'electrons': n, 'formal_potential_v': round(e0, 4), 'surface_z_m': 0.0,
                'footprint_radius_m': 0.01, 'base_rate_m_s': 0.0, 'patch_rate_m_s': 0.0, 'patch_x_m': 0.0, 'patch_y_m': 0.0,
                'patch_sigma_m': 2e-5, 'accept_effective_redox': True}
        return args, 'ready'

    def sync(self):
        if _liquid(self.cell):
            self._owned = True
        if not self._owned:
            return
        args, why = self.sample_args()
        key = json.dumps([args, why], sort_keys=True, default=str)
        if key == self._key:
            return
        st = self._st()
        if st.get('acquisition.phase') == 'running' or (_num(st.get('stage.z_m')) or 0.0) < 0.001:
            return
        if st.get('sample.loaded'):
            r = self.ev_invoke('sample.unload', {})
            self.note(unloaded=r.get('status'), error=(r.get('error') or {}).get('code'))
        self.sample_now = None
        if args is not None:
            pub = dict(args, sample_id=self.sample_id(self.cell))
            r = self.ev_invoke('sample.load', pub)
            ok = r.get('status') == 'succeeded'
            self.note(container=self.cell.id, registered=pub['sample_id'] if ok else None, args=pub,
                      error=None if ok else (r.get('error') or {}))
            if ok:
                self.sample_now = pub
        else:
            self.note(container=self.cell.id, registered=None, why=why)
        self._key = key

    def after_invoke(self, cap, args, response):
        if cap == 'acquisition.start' and response.get('status') in ('succeeded', 'accepted'):
            self.note(measured='secm', t_start=self.world.backend.now(), sample=self.sample_now)

    def measurements(self):
        return [n for n in self.notes if n.get('measured')]


BRIDGES.update({GAMRY: Reference620Bridge, PINE: WaveVortex10Bridge, ESYN: ElectraSynBridge, EQCM: CHI440CBridge, SECM: CHI920DBridge})
