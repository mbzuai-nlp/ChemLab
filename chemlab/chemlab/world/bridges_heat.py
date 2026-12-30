"""Reaction calorimetry and fast kinetics in the material world: the reaction calorimeter, the adiabatic
(ARC) calorimeter, the isothermal microcalorimeter and the stopped-flow spectrometer take what is really in the ledger, their runtimes
measure it, and the outcome goes back to the ledger.  The heat models they share are in world/calorimetry.py.

* ``mt_rc1mxhfcal`` METTLER TOLEDO RC1mx + HFCal (RC1Bridge): the AP01-2 glass reactor is a fixed vessel of the instrument
  (ledger container ``rc1_reactor``, slot ``reactor``): liquid goes in through the open ST 45/40 port of the cover (robot pour ->
  the runtime's trusted-host ``reactor.charge`` with the poured parcel, its temperature and the mixture's viscosity / thermal
  conductivity priors), the feed bottle of the dosing unit stands on its balance on the accessory platform (slot ``dosing_feed``;
  RC1e operating instructions p.11: "The accessory platform serves for the installation of distillation, pump or dosing sets"),
  and the agent's ``dosing.start`` pumps from it: the bridge tells the runtime what the bottle really holds (RC1 1.2.2
  ``host_set_dosing_feed``: composition and temperature; the agent's substance entry stays an operator entry) and takes the dosed
  mass out of the bottle every clock step; an empty bottle ends the dose (``host_stop_dosing('FEED_EMPTY')``).  The runtime owns the
  reaction mass while it is in the reactor: its mole inventory (library liquids, NIST enthalpies of formation), its reactions with
  the world templates' Arrhenius kinetics (``reaction.configure`` from calorimetry.rc1_kinetics when the reactants are charged), the
  heat balance and the temperature; the ledger mirrors the runtime's moles and temperature after every clock step (world kinetics and
  evaporation stay off in the reactor: one model of the chemistry).  Model limits, stated in the refusals: only the liquids of the
  runtime's reaction-mass library can be charged or dosed (no dissolved solids, no catalyst outside the library), the twin has no
  sampling port (EasySampler not modelled) - the reaction mass stays in the reactor.  In a lab with the material world the RC1 doses
  only from a bottle on its dosing balance: a dose without one ends at once ('failed', NO_FEED).
* ``netzsch_mmc315`` NETZSCH MMC 315 Nexus, ARC module (ARCBridge): a NETZSCH titanium sample sphere (scripts/labware/heat_ware.py,
  NIB010813, stocked on the calorimetry_tray) filled with an initiator neat or in toluene goes onto the pressure line and the
  thermocouple with the module open - the operator's hands: robot verb ``calorimeter netzsch_mmc315 open|close`` (tray and lid by the
  runtime's own evaluator motions, plus 20 s handling, assumption).  The runtime's trusted-host ``sample.load`` gets the world's truth:
  the reactant (DTBP, CHP, AIBN - the ARC library's Nouryon first-order kinetics are the world templates' own), its mass fraction, the
  heat of decomposition -dH_r / M of the world template (NIST dfH), the gas yield (moles of gaseous products per mol: ethane, N2), the
  sphere's volume, mass and heat capacity (catalog), the sample cp (2099.3 J/(kg K) for a toluene solution, the runtime's value
  back-calculated from NETZSCH's DTBP example, MMC 274 brochure p.8; calorimetry.mixture_cp for a neat sample).  The previous user's
  demonstration sphere is taken out by the operator first.  During the test the ledger books the runtime's conversion (world template
  products, the gas kept in the sealed sphere); at the unload (module open, sphere below 60 C - the runtime's rule) the gas is vented
  through the pressure line.  The sphere's neck is on the pressure line: nothing goes in or out there.
* ``ta_tamiv`` TA Instruments TAM IV (TAMBridge): a sealed 20 mL glass ampoule (the Agilent 20 mL headspace vial stands in for the TA
  20 mL disposable glass ampoule 24 60 2001 with aluminium crimp caps, TAM Air manual p.56 - same 20 mL vial format, assumption) hangs
  on the raised lifter; ``calorimeter ta_tamiv lower|raise`` moves it (runtime sample.set_lift; NJIT TAM III SOP: lower, equilibrate,
  record).  The runtime (1.0.2 host_load_world_sample) gets the ampoule's mass and heat capacity (contents by calorimetry.cp_liquid,
  glass 800 J/(kg K) x its mass) and the one first-order world process in it - the world template's rate constant at the cell
  temperature (host_set_world_rate when it changes), its enthalpy and products - and makes the measured heat flow with its own
  three-node thermal model and sensor; the ledger books the runtime's conversion.  The reference side keeps the lab's inert water
  reference.
* ``applied_sx20`` Applied Photophysics SX20 (SX20Bridge): reservoir syringes (5 mL Luer, labware.hsw_normject_5ml_luer_4050; the
  manual p.51 recommends 5 or 10 mL plastic syringes) set on the Luer fittings of drive valves A / B load the 2.5 mL drive syringes
  (internal containers sx20_drive_a/_b; the old contents go to the waste vessel sx20_waste; the operator's load per manual p.30 / p.52
  in one placement - it takes the robot's place time only, shorter than a careful load by hand: stated).  The runtime (1.0.2 host_load_world_sample) gets the absorber with a cited world optical record
  (WORLD_OPTICS: DCPIP at 520 nm, 6.8 mM-1 cm-1, US 9051543 B2) and the pseudo-first-order rate constant k' = k2(T) [partner after
  mixing] of the second-order world template between the two sides (ascorbic acid + DCPIP: Karayannis, Talanta 1976, 56.5e3 L/(mol s));
  T = the room (the twin's bath follows an external circulator).  Each shot moves the stop volume from the drive syringes into the waste,
  where the world's own reaction runs.  Repeat shots from one load need no reload (runtime 1.0.3: each drive pushes the stop
  volume of fresh mixture through the cell - manual p.30 'at least 5 repeat drives', p.44); a new solution = a new reservoir syringe.
"""
import math

from . import calorimetry as K
from . import substances as S
from . import written as NW
from .bridges import BRIDGES, Bridge, _num
from .kinetics import VesselKinetics
from .ledger import Container
from .world import WorldError

P_ATM = S.P_ATM_PA


def _rt_module(name):
    from ..hosts import import_runtime
    return import_runtime('asset_runtime.%s' % name)


def _internal(world, cid, iid, slot, name, capacity_m3, label, family='instrument_vessel'):
    """A fixed vessel of an instrument as a ledger container the robot can pour into but not pick up (not in the labware catalog:
    it is part of the instrument).  World kinetics stay off in it (the instrument's runtime owns its chemistry)."""
    c = world.containers.get(cid)
    if c is not None:
        return c
    c = Container(cid, 'instrument_part.%s' % cid, capacity_m3=capacity_m3, empty_mass_kg=0.0, closure=None,
                  location={'instrument': iid, 'slot': slot}, label=label, temperature_K=world.ambient_K, family=family,
                  info={'graspable': False, 'name': name, 'brim_capacity_m3': capacity_m3, 'interior': {}, 'part_of': iid})
    c.clock = world.backend.now
    c.two_phase = False                       # the runtime's reaction mass is one well-stirred liquid
    c.kinetics = VesselKinetics(scope=[])     # no world reactions in it: the runtime reacts
    world.containers[cid] = c
    return c


# ======================================================================== METTLER TOLEDO RC1mx + HFCal
RC1_IID = 'mt_rc1mxhfcal'
RC1_REACTOR = 'rc1_reactor'
RC1_NOMINAL_M3 = 2.5e-3          # RC1e 9.5 AP01-2: nominal volume 2.5 L (runtime NOMINAL_VOLUME_M3)
RC1_OPERATING_M3 = (0.5e-3, 2.0e-3)   # RC1e 9.5 AP01-2: 0.5-2.0 L operating volume (runtime OPERATING_VOLUME_M3)
FEED_FAMILIES = ('reagent_bottle', 'solvent_bottle', 'open_vessel', 'powder_jar')
WATER_PRIORS = (0.00089, 0.607)  # viscosity Pa s, thermal conductivity W/(m K) of water at 25 C (the runtime's WATER_REF film reference)
ORGANIC_K_W_M_K = 0.13           # thermal conductivity of an organic liquid near 25 C (assumption: toluene 0.13, ethanol 0.17, acetic acid
                                 # 0.16 W/(m K) - typical handbook values; the runtime only uses it in its inner-film correlation)
ORGANIC_MU_PA_S = 0.0008         # viscosity of an organic liquid without a world value (assumption, typical solvents 0.3-1.2 mPa s)


class RC1Bridge(Bridge):
    slots = {
        'reactor': {'fits': ('instrument_vessel',),
                    'about': 'the AP01-2 glass reactor under its cover (2.5 L nominal, operating volume 0.5-2.0 L; RC1e operating '
                             'instructions 9.5): pour liquid in through the open port (robot pour --to rc1_reactor); it is fixed and '
                             'has no sampling port in this twin; the Tr sensor must be immersed (at least 0.5 L) for Tr control'},
        'dosing_feed': {'fits': FEED_FAMILIES,
                        'about': 'feed bottle of the dosing unit, on its balance on the accessory platform (RC1e p.11): the feed line '
                                 'goes into the open bottle; `chemlab run mt_rc1mxhfcal dose ...` pumps from it at the set rate'},
    }
    PASSIVE_SLOTS = ('reactor', 'dosing_feed')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.rt = _rt_module('mt_rc1mxhfcal')
        self.reactor = _internal(world, RC1_REACTOR, iid, 'reactor', 'METTLER TOLEDO AP01-2 glass reactor (RC1mx)', RC1_NOMINAL_M3,
                                 'the RC1mx reactor (AP01-2, 2.5 L; operating volume 0.5-2.0 L)')
        self.mirror = {}                 # {world sid: kg} the ledger last booked from the runtime
        self.dose = None                 # the running dose as the bridge follows it: {'op', 'feed', 'seen_kg', 'taken'}
        self.doses = []                  # evaluator record: every dose, what it really took from which bottle
        self.charges = []                # evaluator record: every charge
        self.configured = set()          # reaction ids configured in the runtime
        self.kinetics_from = {}          # runtime reaction id -> the world template whose kinetics it got
        self._pending_T = None
        self._sync(adopt=True)
        self._configure_reactions()

    # ---------------------------------------------------------------- runtime views
    def _rt(self):
        return self.host                 # the runtime object (flushed)

    def _lib(self):
        return self.rt.library()

    def _lib_ids(self):
        return set(self._lib()['substances'])

    def truth(self):
        h = self._rt()
        return {'T': h.T[0], 'n': dict(h.n), 'power': h.power}

    # ---------------------------------------------------------------- the ledger follows the runtime
    def _sync(self, adopt=False):
        """Mirror the runtime's mole inventory and temperature into rc1_reactor (world molar masses)."""
        h = self._rt()
        want = {}
        for sid, n in h.n.items():
            if n > 0 and S.known(sid):
                want[sid] = n * S.molar_mass(sid)
        c = self.reactor
        for sid in set(c.masses) | set(want):
            cur, target = c.masses.get(sid, 0.0), want.get(sid, 0.0)
            if target != cur:
                c.add(sid, -cur if target <= 0 else target - cur)
        c.temperature_K = float(h.T[0])
        self.mirror = dict(c.masses)
        if adopt and c.masses:
            c.label = 'the RC1mx reactor (AP01-2): reaction mass left from the last user'

    # ---------------------------------------------------------------- what the world may do
    def check_place(self, c, slot):
        super().check_place(c, slot)
        if slot == 'reactor':
            raise WorldError('FIXED_VESSEL', 'the reactor of %s is part of the instrument: nothing is set into its place.' % self.iid,
                             'pour liquid into it: `chemlab robot pour --to %s --volume V`.' % RC1_REACTOR)

    def check_remove(self, c, slot):
        if slot == 'reactor':
            raise WorldError('FIXED_VESSEL', 'the AP01-2 reactor is clamped into %s (split flanges, RC1e 7.1); it does not come out.' % self.iid)
        if slot == 'dosing_feed' and self._dosing():
            raise WorldError('DOSING_ACTIVE', 'the feed line of %s is in %s and the dosing unit is pumping.' % (self.iid, c.id),
                             'stop the dosing first (`chemlab run %s dose stop`).' % self.iid)

    def check_reach(self, c, slot, verb):
        if slot == 'reactor' and verb in ('pipette', 'scrape'):
            raise WorldError('NO_SAMPLING_PORT', 'this RC1mx twin has no sampling port (EasySampler not modelled): the reaction mass '
                                                 'stays in the reactor.')

    def check_fill(self, c, slot):
        if slot == 'reactor' and self.ev('drain.open').get('drain.open'):
            raise WorldError('DRAIN_OPEN', 'the bottom valve of the reactor is open: what goes in runs out below.')

    def check_fill_from(self, c, slot, src):
        if slot != 'reactor':
            return
        liquid, solid, _ = src.phases()
        lib = self._lib_ids()
        bad = sorted(sid for sid in list(liquid) + list(solid) if sid not in lib or sid in solid)
        if bad:
            raise WorldError('NOT_A_LIBRARY_LIQUID', 'the RC1mx twin\'s reaction-mass model holds only the liquids of its library '
                                                     '(NIST data); %s holds %s.' % (src.id, ', '.join(NW.said(bad))),
                             'charge library liquids only (water, alcohols, acids, esters, ketones, aromatics ...).')
        self._pending_T = src.temperature_K

    # ---------------------------------------------------------------- charging through the port
    def _priors(self, masses):
        """(viscosity Pa s, thermal conductivity W/(m K)) of the reaction mass for the runtime's film coefficient (module doc)."""
        tot = sum(masses.values())
        if tot <= 0:
            return WATER_PRIORS
        if masses.get('water', 0.0) > 0.5 * tot:
            return WATER_PRIORS
        lmu, kk = 0.0, 0.0
        for sid, m in masses.items():
            mu = None
            try:
                mu = S.props(sid).get('viscosity_pa_s')
            except KeyError:
                mu = None
            mu = mu if isinstance(mu, (int, float)) and mu > 0 else (WATER_PRIORS[0] if sid == 'water' else ORGANIC_MU_PA_S)
            lmu += m / tot * math.log(mu)
            kk += m / tot * (WATER_PRIORS[1] if sid == 'water' else ORGANIC_K_W_M_K)
        return min(2.0, max(2e-4, math.exp(lmu))), min(1.0, max(0.05, kk))

    def on_fill(self, c, slot):
        if slot != 'reactor':
            return None
        added = {sid: kg - self.mirror.get(sid, 0.0) for sid, kg in c.masses.items() if kg - self.mirror.get(sid, 0.0) > 1e-12}
        if not added:
            return None
        T_in = self._pending_T if self._pending_T is not None else self.world.ambient_K
        self._pending_T = None
        mu, k = self._priors(c.masses)
        args = {'substances': [{'substance_id': sid, 'mass_kg': round(kg, 12)} for sid, kg in sorted(added.items())],
                'temperature_k': float(min(373.15, max(253.15, T_in))), 'viscosity_pa_s': mu, 'thermal_conductivity_w_m_k': k,
                'accept_priors': True}
        r = self.ev_invoke('reactor.charge', args)
        if r.get('status') != 'succeeded':
            code = (r.get('error') or {}).get('code')
            for sid, kg in added.items():                 # the reactor would not take it: it ran over the rim into the collection tray
                c.add(sid, -min(kg, c.masses.get(sid, 0.0)))
            self.world.event('spill', container=RC1_REACTOR, why='the RC1mx did not take the charge (%s): it ran into the collection '
                                                                  'tray (RC1e p.11)' % code, spilled_kg=added)
            self.note(charge_refused=code, added=added)
            self._sync()
            return 'the reactor did not take it (%s): it ran into the collection tray' % code
        self.charges.append({'t': self.world.backend.now(), 'added_kg': added, 'T_K': args['temperature_k'], 'priors': (mu, k)})
        self.note(charged=added, T_K=args['temperature_k'])
        self._sync()
        if c.label.startswith('the RC1mx reactor (AP01-2, 2.5 L') or not c.label:
            c.label = 'the RC1mx reactor (AP01-2): reaction mass charged in this lab'
        return 'charged into the RC1mx reactor'

    def _configure_reactions(self):
        """Give the runtime the world templates' kinetics for its library reactions (trusted host reaction.configure; the runtime's
        library has the stoichiometry and the NIST enthalpies of formation): a library reaction with an uncatalysed level-3 world
        template of the same stoichiometry (the same id first).  A catalysed template is left out - its catalyst is no library liquid,
        so it cannot be in the reactor.  The runtime reacts only while every reactant is there."""
        lib = self._lib()['reactions']
        tpls = S.templates()
        items = []
        for rid, rx in sorted(lib.items()):
            t = tpls.get(rid)
            if t is None or t['reactants'] != rx['reactants'] or t['products'] != rx['products']:
                t = next((x for x in tpls.values() if x['reactants'] == rx['reactants'] and x['products'] == rx['products']), None)
            if t is None or t['conditions'].get('catalyst'):
                continue
            item = K.rc1_kinetics(t, rx)
            if item is None:
                continue
            item['reaction_id'] = rid
            items.append(item)
            self.kinetics_from[rid] = t['reaction_id']
        if not items:
            return
        r = self.ev_invoke('reaction.configure', {'reactions': items, 'accept_priors': True})
        if r.get('status') == 'succeeded':
            self.configured = {i['reaction_id'] for i in items}
            self.note(reactions_configured=sorted(self.configured), from_templates=dict(self.kinetics_from))

    # ---------------------------------------------------------------- dosing from the feed bottle
    def _dosing(self):
        h = self._rt()
        return h.dosing is not None

    def _feed(self):
        held = self.holding('dosing_feed')
        return held[0] if held else None

    def after_invoke(self, cap, args, response):
        if cap in ('dosing.start', 'panel.touch', 'panel.press'):
            self._follow_dosing_start()
        if cap in ('reactor.charge',):
            self._sync()

    def _follow_dosing_start(self):
        h = self._rt()
        if h.dosing is None or (self.dose is not None and self.dose['op'] == h.dosing['op']['operation_id']):
            return
        op = h.dosing['op']['operation_id']
        feed = self._feed()
        why = None
        if feed is None:
            why = 'NO_FEED'
        elif feed.closure and feed.cap == 'on':
            why = 'FEED_CAPPED'
        else:
            liquid, solid, _ = feed.phases()
            lib = self._lib_ids()
            if not liquid:
                why = 'FEED_EMPTY'
            elif any(sid not in lib for sid in liquid) or solid:
                why = 'FEED_NOT_MODELLED'
        if why:
            rec = self.host_call('host_stop_dosing', reason=why)
            self.note(dose_refused=why, operation=op, feed=feed.id if feed else None, record=rec)
            self.doses.append({'op': op, 't0': self.world.backend.now(), 'feed': feed.id if feed else None, 'stopped': why, 'taken_kg': {}})
            return
        liquid, _, _ = feed.phases()
        self.host_call('host_set_dosing_feed', composition=dict(liquid), temperature_k=float(min(400.0, max(200.0, feed.temperature_K))))
        self.dose = {'op': op, 'feed': feed.id, 'seen_kg': float(h.dosing['dosed']), 'taken': {}, 't0': self.world.backend.now(),
                     'entered': h.dosing['substance'], 'composition': dict(liquid)}
        self.doses.append(self.dose)
        self.note(dose_started=op, feed=feed.id, composition_kg_per_kg={k: v / sum(liquid.values()) for k, v in liquid.items()},
                  entered=h.dosing['substance'])

    def _follow_dosing(self):
        """Take what the runtime dosed since the last step out of the feed bottle; end the dose when the bottle runs dry."""
        d = self.dose
        if d is None:
            return
        h = self._rt()
        running = h.dosing is not None and h.dosing['op']['operation_id'] == d['op']
        dosed = float(h.dosing['dosed']) if running else float((h.operations.get(d['op']) or {}).get('dosed', d['seen_kg']))
        dm = dosed - d['seen_kg']
        d['seen_kg'] = dosed
        feed = self.world.containers.get(d['feed'])
        if dm > 0 and feed is not None:
            liquid, _, _ = feed.phases()
            tot = sum(liquid.values())
            take = min(dm, tot)
            for sid, kg in liquid.items():
                part = take * kg / tot if tot > 0 else 0.0
                feed.add(sid, -min(part, feed.masses.get(sid, 0.0)))
                d['taken'][sid] = d['taken'].get(sid, 0.0) + part
            if dm > take + 1e-9:
                d['short_kg'] = d.get('short_kg', 0.0) + (dm - take)     # dosed in the last step after the bottle ran dry (<= rate x step)
            if running and tot - take <= 1e-7:
                rec = self.host_call('host_stop_dosing', reason='FEED_EMPTY')
                self.note(dose_stopped='FEED_EMPTY', operation=d['op'], record=rec)
                running = False
        if not running:
            d['t1'] = self.world.backend.now()
            d['dosed_kg'] = dosed
            self.dose = None
            self.host_call('host_set_dosing_feed', composition=None)

    def active(self):
        return self.dose is not None

    def encloses(self, c, slot):
        return slot == 'reactor'          # the glass cover with its ports closes the reactor (RC1e 7.1); it stands in the fume hood

    def look_extra(self):
        h = self._rt()
        feed = self._feed()
        return ['reactor: %s; stirrer %s' % (self.reactor.by_eye(), ('%.0f rpm' % h.stir_rpm) if h.stir_rpm > 0 else 'off'),
                'dosing unit: %s; feed bottle on its balance: %s' % ('pumping' if h.dosing is not None else 'idle',
                                                                     ('%s (%s)' % (feed.id, 'open' if not (feed.closure and feed.cap == 'on')
                                                                                   else 'capped - the feed line cannot go in')) if feed else 'none')]

    # ---------------------------------------------------------------- the clock
    def environment(self, c, slot):
        if slot == 'reactor':
            h = self._rt()
            return {'temperature_K': float(h.T[0]), 'stirred': h.stir_rpm > 0, 'evaporation': 'bridge'}
        return {'target_K': self.world.ambient_K}

    def post_step(self, dt):
        self._follow_dosing_start()
        self._follow_dosing()
        self._sync()



# ======================================================================== the consumables tray of the calorimetry bench
TRAY = 'calorimetry_tray'        # layout.EXTRA_PLACES (analysis station, K1-K12), stocked here, not in the glassware cabinet
ARC_SPHERE_TYPE = 'labware.netzsch_arc_sphere_ti_1in_035'      # scripts/labware/heat_ware.py
SX_SYRINGE_TYPE = 'labware.hsw_normject_5ml_luer_4050'         # scripts/labware/heat_ware.py
TRAY_STOCK = {
    'arc_sphere': ('arc_sphere', ARC_SPHERE_TYPE, ['K1', 'K2', 'K3', 'K4']),          # NETZSCH 1" titanium ARC spheres (NIB010813)
    'sx_syringe': ('sx_syringe', SX_SYRINGE_TYPE, ['K5', 'K6', 'K7', 'K8', 'K9', 'K10']),   # 5 mL Luer reservoir syringes (SX20 manual p.51)
}


def stock_tray(world, *what):
    """Put the tray's clean, empty consumables of kinds ``what`` (TRAY_STOCK) into the ledger: <prefix>_1 ... one per position;
    nothing for a type the catalog lacks or when the lab has no tray.  The spheres stand with their transport cap off."""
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
            world.new_container(cid, tid, {'place': TRAY, 'position': pos}, cap='off' if kind == 'arc_sphere' else None,
                                label='clean, empty %s' % (world.catalog()[tid].get('name_en') or tid))


def _world_kinetics_off(c):
    c.kinetics = VesselKinetics(scope=[])        # the instrument's runtime owns the chemistry while the vessel is in it


def _world_kinetics_on(c):
    c.kinetics = None                            # the world builds it again on its next step (its templates join again)


# ======================================================================== NETZSCH MMC 315 Nexus, ARC module
ARC_IID = 'netzsch_mmc315'
# world reactant -> (ARC library template id, world decomposition template): the same Nouryon first-order kinetics on both sides
# (A, Ea of the ARC library = the world templates' sources: Nouryon 'Initiators for thermoplastics', cached text lines 987 / 693 / 1041)
ARC_REACTANTS = {'di_tert_butyl_peroxide': ('di_tbutyl_peroxide', 'di_tert_butyl_peroxide_decomposition'),
                 'aibn': ('2_2_azodi_isobutyronitrile', 'aibn_decomposition'),
                 'cumene_hydroperoxide': ('cumyl_hydroperoxide', 'cumene_hydroperoxide_thermal_decomposition')}
ARC_SOLVENTS = ('toluene',)                  # the runtime models toluene (NIST Antoine) or no solvent
TI_CP_J_KG_K = 576.8                         # titanium vessel: the runtime's value back-calculated from NETZSCH's example (phi 1.48)
TOLUENE_SOLUTION_CP_J_KG_K = 2099.3          # a peroxide solution in toluene over the ARC range: the runtime's value back-calculated from the
                                             # NETZSCH DTBP example (280.675 J/g / 133.7 K; MMC 274 brochure p.8) - used for any toluene solution
                                             # (assumption: the composition dependence at 5-30 % peroxide is not resolved by the data)
ARC_OPERATOR_S = 20.0                        # opening / closing the module by hand besides the motions (assumption)


class ARCBridge(Bridge):
    slots = {'cell': {'fits': ('arc_vessel',),
                      'about': 'the ARC module\'s calorimeter cell: a NETZSCH titanium sample sphere (arc_sphere_* on the calorimetry_tray, '
                               'analysis room) filled with the sample (a peroxide / azo initiator neat or in toluene, liquid at most 90 % of the '
                               'sphere) goes onto the pressure line and thermocouple with the module open - `chemlab robot calorimeter '
                               'netzsch_mmc315 open`, place, then `... close` before test.start; it comes out only after the test, cooled below '
                               '60 C, with the module open'}}
    PASSIVE_SLOTS = ('cell',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_tray(world, 'arc_sphere')
        self.loaded = None            # {'container', 'reactant', 'template', 'n0', 'base', 't'} of the sphere in the cell
        self.tests = []               # evaluator record: every load and what the runtime returned

    def _rt(self):
        return self.host

    def module_open(self):
        h = self._rt()
        return h._lid_open() and h.tray >= 0.25 - 1e-9 and h.tray_move is None

    def module_closed(self):
        h = self._rt()
        return h._lid_closed() and h._docked()

    # ---------------------------------------------------------------- the operator's hands (robot verb 'calorimeter')
    def operate(self, robot, action):
        h = self._rt()
        if action not in ('open', 'close'):
            raise WorldError('BAD_ARGUMENTS', 'the ARC module opens or closes: `chemlab robot calorimeter %s open|close`.' % self.iid)
        if h._test_active():
            raise WorldError('TEST_RUNNING', 'a test is running in %s: the module stays closed (lid and tray are locked).' % self.iid,
                             'wait for the end of the test (or stop it) and let the sample cool.')
        if h.plant is None:
            raise WorldError('NOT_SET_UP', '%s is not set up.' % self.iid)
        p = h.plant
        if action == 'open':
            steps = [('tray.move', {'extend': True}, 0.25 / p['tray_speed_m_s']), ('lid.set', {'open': True}, 1.90 / p['lid_speed_rad_s'])]
        else:
            steps = [('lid.set', {'open': False}, 1.90 / p['lid_speed_rad_s']), ('tray.move', {'extend': False}, 0.25 / p['tray_speed_m_s'])]
        for cap, args, t in steps:
            r = self.ev_invoke(cap, args)
            if r.get('status') != 'succeeded':
                raise WorldError('REFUSED', '%s refused %s: %s' % (self.iid, cap, (r.get('error') or {}).get('code')))
            robot._spend(t + 1.0, 'calorimeter', {'instrument': self.iid, 'action': action, 'step': cap})
        robot._spend(ARC_OPERATOR_S, 'calorimeter', {'instrument': self.iid, 'action': action, 'step': 'handling'})
        return 'the ARC module of %s is %s (tray %s, lid %s)' % (self.iid, 'open' if action == 'open' else 'closed and docked',
                                                                  'out' if action == 'open' else 'in', 'open' if action == 'open' else 'closed')

    # ---------------------------------------------------------------- what the world may do
    def _sample(self, c):
        """(reactant sid or None, solvent 'toluene'|'none', {sid: kg} of the condensed contents) or a WorldError for what the runtime
        cannot model."""
        liquid, solid, _ = c.phases()
        cont = dict(liquid)
        for sid, kg in solid.items():
            cont[sid] = cont.get(sid, 0.0) + kg
        if not cont:
            raise WorldError('EMPTY', '%s is empty: nothing to test.' % c.id)
        react = [sid for sid in cont if sid in ARC_REACTANTS]
        other = [sid for sid in cont if sid not in ARC_REACTANTS and sid not in ARC_SOLVENTS]
        if len(react) > 1 or other:
            raise WorldError('NOT_MODELLED', 'the ARC twin tests one peroxide / azo initiator (%s), neat or in toluene; %s holds %s.' % (
                ', '.join(sorted(ARC_REACTANTS)), c.id, ', '.join(NW.said(sorted(cont)))), 'fill a sphere with such a sample.')
        return (react[0] if react else None), ('toluene' if cont.get('toluene', 0.0) > 0 else 'none'), cont

    def check_place(self, c, slot):
        super().check_place(c, slot)
        h = self._rt()
        if h._test_active():
            raise WorldError('TEST_RUNNING', 'a test is running in %s.' % self.iid)
        if not self.module_open():
            raise WorldError('MODULE_CLOSED', 'the ARC module of %s is closed (tray in, lid down).' % self.iid,
                             '`chemlab robot calorimeter %s open` first.' % self.iid)
        self._sample(c)
        cap = c.capacity_m3 or 0.0
        if cap and c.fill_m3() > 0.9 * cap * (1 + 1e-9):
            raise WorldError('OVERFILLED', '%s holds %.2f mL: more than 90 %% of its %.2f mL (the pressure line and headspace need the rest).' % (
                c.id, c.fill_m3() * 1e6, cap * 1e6), 'take some out first.')
        if h.sample is not None and self.loaded is None:          # the previous user's sphere (the lab's DTBP demonstration): the operator
            r = self.ev_invoke('sample.unload', {})               # takes it out first (cool, module open)
            self.note(previous_sample_unloaded=r.get('status'), error=(r.get('error') or {}).get('code'))
            if r.get('status') != 'succeeded':
                raise WorldError('CELL_OCCUPIED', 'the cell of %s still holds the previous sphere (%s).' % (self.iid, (r.get('error') or {}).get('code')))

    def check_remove(self, c, slot):
        h = self._rt()
        if h._test_active():
            raise WorldError('TEST_RUNNING', 'a test is running in %s: the sphere stays on the pressure line.' % self.iid,
                             'wait for the end of the test (or stop it).')
        if not self.module_open():
            raise WorldError('MODULE_CLOSED', 'the ARC module of %s is closed.' % self.iid, '`chemlab robot calorimeter %s open` first.' % self.iid)
        if h.T_s > 333.15:
            raise WorldError('TOO_HOT', 'the sphere in %s is at %.0f C: it comes off the pressure line only below 60 C.' % (self.iid, h.T_s - 273.15),
                             'let it cool (the test cools to its cool-to temperature, then by itself).')

    def look_extra(self):
        h = self._rt()
        state = 'open (tray out, lid up)' if self.module_open() else 'closed (tray in, lid down)' if self.module_closed() else 'moving'
        return ['ARC module: %s; %s' % (state, 'test running' if h._test_active() else 'no test running')]

    def check_reach(self, c, slot, verb):
        raise WorldError('ON_PRESSURE_LINE', '%s sits on the pressure line of %s: nothing goes in or out of it there.' % (c.id, self.iid),
                         'take it out first (module open, sphere below 60 C).')

    def check_uncap(self, c, slot):
        self.check_reach(c, slot, 'uncap')

    def on_place(self, c, slot):
        react, solvent, cont = self._sample(c)
        m_s = sum(cont.values())
        w = cont.get(react, 0.0) / m_s if react else 0.0
        tid, wid = ARC_REACTANTS.get(react, ARC_REACTANTS['di_tert_butyl_peroxide'])
        t = S.templates().get(wid)
        M = S.molar_mass(react) if react else S.molar_mass('di_tert_butyl_peroxide')
        dH = K.template_enthalpy(t) if t else None
        gas = K.gas_mol_per_mol(t) if t else 0.0
        if solvent == 'toluene':
            cp_s, cp_src = TOLUENE_SOLUTION_CP_J_KG_K, 'NETZSCH DTBP example back-calculation (runtime)'
        else:
            cp_s, cp_src = K.mixture_cp(cont), 'calorimetry.mixture_cp'
        rho = m_s / sum(kg / (S.density(sid) or 1000.0) for sid, kg in cont.items())
        tinfo = self.world.catalog().get(c.type_id) or {}
        args = {'template_id': tid, 'sample_mass_kg': m_s, 'reactant_mass_fraction': w, 'solvent': solvent, 'container_material': 'titanium',
                'container_volume_m3': min(8.5e-6, max(0.5e-6, c.capacity_m3 or 6.9e-6)),
                'container_mass_kg': float(c.empty_mass_kg or tinfo.get('empty_mass_kg') or 0.010028),
                'container_cp_j_kg_k': float(tinfo.get('specific_heat_j_kg_k') or TI_CP_J_KG_K), 'sample_cp_j_kg_k': cp_s,
                'liquid_density_kg_m3': rho, 'heat_of_decomposition_j_kg': (-dH / M) if (dH is not None and w > 0) else None,
                'gas_yield_mol_per_mol': gas if w > 0 else None, 'reaction_order': 1.0, 'accept_priors': True}
        if w <= 0:
            args['heat_of_decomposition_j_kg'] = None
        r = self.ev_invoke('sample.load', args)
        rec = {'t': self.world.backend.now(), 'container': c.id, 'args': args, 'status': r.get('status'),
               'error': (r.get('error') or {}).get('code'), 'cp_source': cp_src, 'world_template': wid if react else None}
        self.tests.append(rec)
        self.note(loaded=c.id, **{k: v for k, v in rec.items() if k not in ('t',)})
        if r.get('status') != 'succeeded':
            return 'the operator could not connect %s: %s' % (c.id, NW.why(rec['error']))
        if c.closure:
            c.cap = 'on'                          # the neck is on the pressure line: sealed
        _world_kinetics_off(c)
        self.loaded = {'container': c.id, 'reactant': react, 'template': wid if react else None, 'M': M,
                       'n0': cont.get(react, 0.0) / M if react else 0.0, 'base': dict(c.masses), 't': self.world.backend.now()}
        return 'the operator connected %s to the pressure line and the thermocouple of %s; close the module before the test' % (c.id, self.iid)

    def _sync(self):
        """Book the runtime's conversion of the reactant into the sphere's ledger (the world template's products; the gas stays in the
        sealed sphere until it is vented at the unload)."""
        L = self.loaded
        if L is None or not L['reactant']:
            return
        c = self.world.containers.get(L['container'])
        h = self._rt()
        if c is None or h.sample is None:
            return
        alpha = float(h.sample['alpha'])
        t = S.templates().get(L['template'])
        if t is None:
            return
        xi = alpha * L['n0'] / float(t['reactants'][L['reactant']])
        want = dict(L['base'])
        for sid, nu in t['reactants'].items():
            want[sid] = max(0.0, want.get(sid, 0.0) - float(nu) * xi * S.molar_mass(sid))
        for sid, nu in t['products'].items():
            want[sid] = want.get(sid, 0.0) + float(nu) * xi * S.molar_mass(sid)
        for sid in set(want) | set(c.masses):
            cur, tgt = c.masses.get(sid, 0.0), want.get(sid, 0.0)
            if abs(tgt - cur) > 0:
                c.add(sid, -cur if tgt <= 0 else tgt - cur)

    def on_remove(self, c, slot):
        self._sync()
        alpha = self._last_alpha()
        r = self.ev_invoke('sample.unload', {})
        vented = {}
        if r.get('status') == 'succeeded':
            _, _, gas = c.phases()
            for sid, kg in gas.items():                 # the operator vents the sphere through the pressure line before taking it off
                c.add(sid, -kg)
                c.vented_kg[sid] = c.vented_kg.get(sid, 0.0) + kg
                vented[sid] = kg
        self.note(unloaded=c.id, status=r.get('status'), error=(r.get('error') or {}).get('code'), vented_kg=vented,
                  conversion=alpha)
        if self.tests:
            self.tests[-1]['unloaded_t'] = self.world.backend.now()
            self.tests[-1]['vented_kg'] = vented
        _world_kinetics_on(c)
        self.loaded = None

    def _last_alpha(self):
        h = self._rt()
        return float(h.sample['alpha']) if h.sample is not None else None

    def environment(self, c, slot):
        return {'temperature_K': float(self._rt().T_s), 'evaporation': 'bridge'}

    def post_step(self, dt):
        self._sync()


# ======================================================================== TA Instruments TAM IV
TAM_IID = 'ta_tamiv'
TAM_AMPOULE_ML = 20.0              # the 20 mL static ampoule channel (TAM IV brochure p.19: static ampoules 1, 3, 4, 5, 20 and 125 mL)
GLASS_CP_J_KG_K = 800.0            # borosilicate glass, as world/workup.CP_GLASS (DURAN mean c_p 20-100 C)
TAM_OPERATOR_S = 30.0              # attaching the lifting eyelet / lifter and lowering or raising by hand (assumption)


class TAMBridge(Bridge):
    slots = {'sample': {'fits': ('vial',),
                        'about': 'the 20 mL static ampoule position of the TAM IV channel (sample side; the reference side holds the lab\'s '
                                 'inert water reference): a sealed 20 mL glass vial (a headspace vial hs_vial_20ml_* stands in for the TA 20 mL '
                                 'disposable ampoule) goes onto the lifter in the raised position; `chemlab robot calorimeter ta_tamiv lower` '
                                 'lowers it into the measuring position, `... raise` lifts it out (TAM III SOP: lower, equilibrate, then '
                                 'record); the heat flow it shows is what happens in the ampoule at the bath temperature'}}
    PASSIVE_SLOTS = ('sample',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.loaded = None
        self.loads = []

    def _rt(self):
        return self.host

    def operate(self, robot, action):
        h = self._rt()
        if action not in ('lower', 'raise'):
            raise WorldError('BAD_ARGUMENTS', 'the TAM lifter goes down or up: `chemlab robot calorimeter %s lower|raise`.' % self.iid)
        if h.plant is None:
            raise WorldError('NOT_SET_UP', '%s is not set up.' % self.iid)
        if action == 'lower' and not h.sample:
            raise WorldError('NO_AMPOULE', 'there is no ampoule on the lifter of %s.' % self.iid, 'place a sealed 20 mL ampoule first.')
        if h.cal_power > 0:
            raise WorldError('CALIBRATION_HEATER_ON', 'the calibration heater of %s is on: the ampoule is not moved.' % self.iid,
                             'switch it off first (calibration.set_power --power_w 0).')
        target = 0.0 if action == 'lower' else 0.48
        r = self.ev_invoke('sample.set_lift', {'lift_m': target})
        if r.get('status') != 'succeeded':
            raise WorldError('REFUSED', '%s refused the lift: %s' % (self.iid, (r.get('error') or {}).get('code')))
        robot._spend(abs(h.lift - target) / h.plant['lift_speed_m_s'] + TAM_OPERATOR_S, 'calorimeter',
                     {'instrument': self.iid, 'action': action})
        return 'the ampoule of %s is %s' % (self.iid, 'in the measuring position' if action == 'lower' else 'raised out of the calorimeter')

    def _process(self, c, T):
        """(template, reactant sid, n mol, k 1/s) of the one first-order world process running in the ampoule's liquid, or None."""
        liquid, _, _ = c.phases()
        from .kinetics import solution_templates
        best = None
        for t in solution_templates():
            if len(t['reactants']) != 1 or not all(liquid.get(s, 0.0) > 0 for s in t['reactants']):
                continue
            if t['conditions'].get('catalyst') and liquid.get(t['conditions']['catalyst'], 0.0) <= 0:
                continue
            r = t['rate']
            if int(r['level']) not in (2, 3) or (int(r['level']) == 3 and int(r.get('order', 1)) != 1):
                continue
            sid = next(iter(t['reactants']))
            q, _ = K.heat_release_w(liquid, max(T, 273.16), [t])
            key = (q, t['reaction_id'])
            if best is None or key > best[0]:
                best = (key, t, sid)
        if best is None:
            return None
        return best[1], best[2]

    def _rate(self, t, T):
        """Per mol of reactant, first order: k of the template at T inside its window (0 outside), level 2 or level 3 order 1."""
        lo, hi = t['conditions'].get('temperature_K', [0.0, float('inf')])
        if not float(lo) <= T <= float(hi):
            return 0.0
        return K.rate_constant(t, T) or 0.0

    def check_place(self, c, slot):
        super().check_place(c, slot)
        h = self._rt()
        if abs((c.capacity_m3 or 0.0) * 1e6 - TAM_AMPOULE_ML) > 1.0:
            raise WorldError('DOES_NOT_FIT', '%s:%s takes a 20 mL static ampoule, not %s.' % (self.iid, slot, c.info.get('name')),
                             'use a sealed 20 mL glass vial (hs_vial_20ml_*).')
        if not (c.closure and c.cap == 'on'):
            raise WorldError('NOT_SEALED', 'a static ampoule goes into the TAM sealed (TAM IV brochure p.19: closed or sealed ampoules).',
                             '`chemlab robot recap %s` first.' % c.id)
        if h._moving() or h.lift < 0.46:
            raise WorldError('LIFTER_DOWN', 'the lifter of %s is not in the raised position.' % self.iid,
                             '`chemlab robot calorimeter %s raise` first.' % self.iid)
        if h.phase == 'running':
            raise WorldError('RECORDING', '%s is recording.' % self.iid, 'stop the acquisition first.')
        if h.sample is not None and self.loaded is None:     # the lab's demonstration ampoule: the operator takes it out first
            if h.cal_power > 0:
                self.ev_invoke('calibration.set_power', {'power_w': 0.0})
            r = self.ev_invoke('sample.remove', {})
            self.note(previous_ampoule_removed=r.get('status'), error=(r.get('error') or {}).get('code'))
            if r.get('status') != 'succeeded':
                raise WorldError('POSITION_OCCUPIED', 'the sample position of %s still holds an ampoule.' % self.iid)

    def on_place(self, c, slot):
        T = c.temperature_K
        proc = self._process(c, max(T, float(self._rt().target)))       # the process that will run at the bath's set point
        liquid, solid, _ = c.phases()
        cont = c.contents_kg()
        C = K.heat_capacity_j_k({sid: kg for sid, kg in c.masses.items() if S.ledger_phase(sid, T) != 'gas'}) + GLASS_CP_J_KG_K * c.empty_mass_kg
        args = {'sample_id': c.id, 'mass_kg': max(cont, 1e-9), 'heat_capacity_j_k': max(C, 1e-4),
                'initial_temperature_k': float(min(423.15, max(277.15, T))), 'source': {'world': True, 'container': c.id}}
        rec = {'t': self.world.backend.now(), 'container': c.id, 'template': None, 'contents_kg': cont, 'T_K': T}
        if proc is not None:
            t, sid = proc
            nu = float(t['reactants'][sid])
            M = S.molar_mass(sid)
            dH = K.template_enthalpy(t) or 0.0
            n = liquid.get(sid, 0.0) / M
            prods = [{'id': p, 'stoichiometry': float(v) / nu, 'molar_mass_kg_mol': S.molar_mass(p)} for p, v in t['products'].items()]
            bal = sum(p['stoichiometry'] * p['molar_mass_kg_mol'] for p in prods)
            if abs(bal - M) <= 1e-6 * M and n > 0:
                args.update(amount_mol=n, molar_mass_kg_mol=M, enthalpy_J_mol=dH / nu, rate_s_inv=self._rate(t, T), products=prods)
                rec.update(template=t['reaction_id'], reactant=sid, n0=n, nu=nu)
        r = self.host_call('host_load_world_sample', **args)
        rec['loaded'] = r
        self.loads.append(rec)
        self.note(loaded=c.id, template=rec['template'], n0_mol=rec.get('n0'))
        _world_kinetics_off(c)
        self.loaded = dict(rec, base=dict(c.masses), T_rate=T)
        return 'the operator hung %s on the lifter of %s (raised); lower it to measure' % (c.id, self.iid)

    TAM_IDLE_PIECE_S = 60.0    # the rate constant follows the ampoule's temperature at least once a minute in a wait

    def idle_piece_s(self):
        return self.TAM_IDLE_PIECE_S if self.loaded is not None and self.loaded.get('template') else None

    def _sync(self):
        L = self.loaded
        if L is None:
            return
        h = self._rt()
        c = self.world.containers.get(L['container'])
        if c is None or h.sample is None:
            return
        if L.get('template'):
            T = float(h._temperature(1))
            t = S.templates().get(L['template'])
            if abs(T - L['T_rate']) > 0.02 and t is not None:
                self.host_call('host_set_world_rate', rate_s_inv=self._rate(t, T))
                L['T_rate'] = T
            conv = float(h.sample['converted'])               # mol of reactant converted
            xi = conv / L['nu']
            want = dict(L['base'])
            for sid, nu in t['reactants'].items():
                want[sid] = max(0.0, want.get(sid, 0.0) - float(nu) * xi * S.molar_mass(sid))
            for sid, nu in t['products'].items():
                want[sid] = want.get(sid, 0.0) + float(nu) * xi * S.molar_mass(sid)
            for sid in set(want) | set(c.masses):
                cur, tgt = c.masses.get(sid, 0.0), want.get(sid, 0.0)
                if abs(tgt - cur) > 0:
                    c.add(sid, -cur if tgt <= 0 else tgt - cur)

    def check_remove(self, c, slot):
        h = self._rt()
        if h._moving() or h.lift < 0.46:
            raise WorldError('LIFTER_DOWN', '%s is in the calorimeter (lifter down).' % c.id,
                             '`chemlab robot calorimeter %s raise` first.' % self.iid)
        if h.phase == 'running':
            raise WorldError('RECORDING', '%s is recording.' % self.iid, 'stop the acquisition first.')

    def look_extra(self):
        h = self._rt()
        pos = 'moving' if h._moving() else 'raised (loading position)' if h.lift >= 0.46 else 'lowered (measuring position)' \
            if h.lift <= 1e-12 else 'part way'
        return ['ampoule lifter: %s; sample position: %s' % (pos, 'an ampoule' if h.sample else 'empty')]

    def check_reach(self, c, slot, verb):
        raise WorldError('ON_THE_LIFTER', '%s hangs on the lifter of %s: it is not opened there.' % (c.id, self.iid),
                         'take it off first.')

    def check_uncap(self, c, slot):
        self.check_reach(c, slot, 'uncap')

    def on_remove(self, c, slot):
        self._sync()
        h = self._rt()
        if h.cal_power > 0:
            self.ev_invoke('calibration.set_power', {'power_w': 0.0})
        r = self.ev_invoke('sample.remove', {})
        self.note(removed=c.id, status=r.get('status'), error=(r.get('error') or {}).get('code'))
        if self.loads:
            self.loads[-1]['removed_t'] = self.world.backend.now()
        _world_kinetics_on(c)
        self.loaded = None

    def environment(self, c, slot):
        return {'temperature_K': float(self._rt()._temperature(1)), 'evaporation': 'bridge'}

    def post_step(self, dt):
        self._sync()


# ======================================================================== robot verb: the operator's hands on the calorimeters
def robot_calorimeter(world, robot, verb, pos, opts):
    """chemlab robot calorimeter INSTRUMENT ACTION - netzsch_mmc315 open|close (the ARC module's tray and lid), ta_tamiv lower|raise
    (the ampoule lifter)."""
    if len(pos) != 2:
        raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot calorimeter INSTRUMENT ACTION',
                         'netzsch_mmc315 open|close (ARC module tray and lid); ta_tamiv lower|raise (ampoule lifter).')
    iid, action = pos
    b = world.bridges.get(iid)
    if not isinstance(b, (ARCBridge, TAMBridge)):
        raise WorldError('NOT_A_CALORIMETER', 'no calorimeter %r with an operator action in this lab.' % iid,
                         'netzsch_mmc315 (open|close) or ta_tamiv (lower|raise).')
    st = world.station_of({'instrument': iid})
    if st != robot.station:
        raise WorldError('NOT_AT_STATION', '%s is at the %s; the robot is at the %s.' % (iid, st, robot.station), '`chemlab robot goto %s` first.' % st)
    if robot.holding is not None:
        raise WorldError('GRIPPER_FULL', 'the gripper holds %s: the module and the lifter need the hand.' % robot.holding, 'place it first.')
    return b.operate(robot, action)


ROBOT_HELP = ('  calorimeter INSTRUMENT ACTION     the operator\'s hands on a calorimeter: netzsch_mmc315 open|close (ARC module tray and lid),'
              ' ta_tamiv lower|raise (ampoule lifter)',)


# ======================================================================== Applied Photophysics SX20 stopped-flow
SX_IID = 'applied_sx20'
SX_DRIVE_A_M3 = 2.5e-6             # two 2.5 ml drive syringes (SX20 user manual p.79); B as the plant declares (2.5, 1, 0.5 ... mL)
# Optical records of world absorbers the SX20's own library (PhotochemCAD spectra) lacks; cited, kept small.
WORLD_OPTICS = {
    'dcpip': {
        'substance_id': 'world_dcpip', 'name': '2,6-Dichlorophenolindophenol (DCPIP), 520 nm',
        'source': 'US 9051543 B2 (DirectSens GmbH, Cellobiose dehydrogenase), DCIP assay text: "the absorption coefficient for DCIP is pH '
                  'dependent but differs at 520 nm only about 3% within pH 3.0 to 8.0 ... was determined to be 6.8 mM-1 cm-1" '
                  '(https://patents.google.com/patent/US9051543B2/en, accessed 2026-10-28); 520 nm lies at the isosbestic point of the '
                  'acid (pink) and base (blue) forms, 522 nm (Loktyushkin et al., Moscow Univ. Biol. Sci. Bull. 76 (2021), '
                  'DOI 10.3103/S0096392521040088, abstract)',
        'conditions': {'solvent': 'water', 'note': 'aqueous, pH 3-8 (the cited range); used for the oxalic acid medium of the rate constant '
                                                   '(assumption: the 520 nm coefficient holds below pH 3 as well)'},
        'abs_wavelength_m': [515e-9, 525e-9], 'epsilon_m2_mol': [680.0, 680.0],
        'evidence': 'measured_literature (one wavelength); the +-5 nm band is an assumption (broad visible band, near the isosbestic point)'},
}
SX_TRANSPARENT = {'substance_id': 'world_transparent', 'name': 'no absorber in the drive syringes',
                  'source': 'chemlab material world: the loaded solutions hold no species with an optical record',
                  'conditions': {'solvent': 'water'}, 'abs_wavelength_m': [190e-9, 850e-9], 'epsilon_m2_mol': [0.0, 0.0],
                  'evidence': 'material_world_host_record'}


class SX20Bridge(Bridge):
    slots = {'reservoir_a': {'fits': ('syringe',), 'port': 'luer',         # Luer fittings of the drive valves
                             'about': 'Luer fitting of drive valve A: a reservoir syringe (5 mL Luer, sx_syringe_* on the calorimetry_tray; '
                                      'manual p.51) set here is pushed into the 2.5 mL drive syringe A (valve to Load, old contents to waste, '
                                      'valve back to Drive - manual p.30, p.52); the rest stays in the reservoir syringe'},
             'reservoir_b': {'fits': ('syringe',), 'port': 'luer',
                             'about': 'Luer fitting of drive valve B: the same for drive syringe B.  Mixing A:B is fixed by the drive syringe '
                                      'sizes.  Each load also flushes the flow circuit; repeat shots from the same load need no reload (each '
                                      'drive pushes fresh mixture through the cell, manual p.30, p.44)'}}
    PASSIVE_SLOTS = ('reservoir_a', 'reservoir_b', 'drive_a', 'drive_b', 'waste')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_tray(world, 'sx_syringe')
        h = self._rt()
        cap_b = float((h.plant or {}).get('drive_b_capacity_m3') or SX_DRIVE_A_M3)
        self.drive = {'a': _internal(world, 'sx20_drive_a', iid, 'drive_a', 'SX20 drive syringe A (2.5 mL, Kloehn)', SX_DRIVE_A_M3,
                                     'drive syringe A of the SX20 (2.5 mL)', family='instrument_syringe'),
                      'b': _internal(world, 'sx20_drive_b', iid, 'drive_b', 'SX20 drive syringe B', cap_b,
                                     'drive syringe B of the SX20 (%g mL)' % (cap_b * 1e6), family='instrument_syringe')}
        self.waste = _internal(world, 'sx20_waste', iid, 'waste', 'SX20 waste vessel (stop valve outlet)', 250e-6,
                               'waste vessel under the stop valve of the SX20 (manual p.79-80)', family='instrument_vessel')
        for c in list(self.drive.values()) + [self.waste]:
            c.kinetics = None                     # real solutions: the world's reactions run in them (the waste reacts to the end)
            c.two_phase = None
        self.seen = None                          # (runtime A volume, B volume) last booked
        self.loads = []                           # evaluator record: every reagent-pair load with its truth
        self.shots = []
        self._templates_done = set()

    def _rt(self):
        return self.host

    def check_place(self, c, slot):
        super().check_place(c, slot)
        if slot not in ('reservoir_a', 'reservoir_b'):
            raise WorldError('NOT_A_PORT', '%s:%s is part of the instrument.' % (self.iid, slot))
        if self._rt().phase == 'running':
            raise WorldError('SHOT_RUNNING', 'a shot is running on %s: the drive valves stay in Drive.' % self.iid)
        if c.liquid_volume_phase_m3() <= 0:
            raise WorldError('EMPTY', '%s holds no liquid to load.' % c.id, 'pipette the solution into the syringe first.')

    def check_remove(self, c, slot):
        if slot in ('drive_a', 'drive_b', 'waste'):
            raise WorldError('PART_OF_INSTRUMENT', '%s is part of %s.' % (c.id, self.iid))

    def check_reach(self, c, slot, verb):
        if slot in ('drive_a', 'drive_b', 'waste'):
            raise WorldError('PART_OF_INSTRUMENT', '%s is inside %s: it is filled from the reservoir syringes only.' % (c.id, self.iid))

    def check_fill(self, c, slot):
        if slot in ('drive_a', 'drive_b', 'waste'):
            raise WorldError('PART_OF_INSTRUMENT', '%s is filled from the reservoir syringes only.' % c.id,
                             'pipette into a reservoir syringe (sx_syringe_*) and set it on the drive valve.')

    def on_place(self, c, slot):
        side = slot[-1]
        drive = self.drive[side]
        old = dict(drive.masses)
        if old:                                   # the drive syringe's previous contents go to waste (manual p.30 step 3b)
            for sid, kg in old.items():
                drive.add(sid, -kg)
            self.waste.put(old)
        cap = drive.capacity_m3
        parcel = c.take_liquid(cap)
        drive.put(parcel)
        drive.temperature_K = c.temperature_K
        drive.label = 'drive syringe %s of the SX20: loaded from %s' % (side.upper(), c.id)
        msg = self._load_runtime(loaded_from={side: c.id})
        return 'the operator loaded drive syringe %s from %s (%.2f mL) and flushed the circuit%s' % (
            side.upper(), c.id, sum(kg / (S.density(s) or 1000.0) for s, kg in parcel.items()) * 1e6, ('; ' + msg) if msg else '')

    # ---------------------------------------------------------------- what the runtime is told
    def _register(self, rec):
        if rec['substance_id'] in self._templates_done and rec['substance_id'] in self._rt().templates:
            return
        self.host_call('host_register_world_template', record=rec)
        self._templates_done.add(rec['substance_id'])

    @staticmethod
    def _conc(c, sid):
        liquid = c.phases()[0]
        V = sum(kg / (S.density(s) or 1000.0) for s, kg in liquid.items())
        return liquid.get(sid, 0.0) / S.molar_mass(sid) / V if V > 0 else 0.0

    def _load_runtime(self, loaded_from=None):
        """Tell the runtime what the two drive syringes really hold: the absorber with a world optical record (its side is the runtime's
        'A' role: its concentration scaled by its own mixing fraction), the pseudo-first-order rate constant k' = k2(T) [partner] of a
        second-order world template between the two sides (concentrations after mixing), a colourless product."""
        h = self._rt()
        if h.plant is None:
            return ''
        r = h.plant['drive_b_capacity_m3']
        ratio = SX_DRIVE_A_M3 / r
        f = {'a': ratio / (1.0 + ratio), 'b': 1.0 / (1.0 + ratio)}           # volume fraction of each side in the mixture
        va = self.drive['a'].liquid_volume_phase_m3()
        vb = self.drive['b'].liquid_volume_phase_m3()
        absorber, side = None, None
        for s_ in ('a', 'b'):
            for sid in self.drive[s_].phases()[0]:
                if sid in WORLD_OPTICS and self._conc(self.drive[s_], sid) > 0:
                    absorber, side = sid, s_
                    break
            if absorber:
                break
        T = self.world.ambient_K                 # the SX20 bath follows an external circulator the twin does not control (temperature.set
        k1, partner, tpl = 0.0, None, None       # unsupported): the solutions are at room temperature (assumption)
        if absorber:
            other = 'b' if side == 'a' else 'a'
            for t in S.templates().values():
                if absorber not in t['reactants'] or int(t['rate'].get('level', 0)) != 3 or int(t['rate'].get('order', 1)) != 2:
                    continue
                part = [s for s in t['reactants'] if s != absorber]
                if len(part) != 1:
                    continue
                c_part = self._conc(self.drive[other], part[0]) * f[other]
                if c_part > 0:
                    k1 = K.pseudo_first_order_k(t, T, c_part) or 0.0
                    partner, tpl = part[0], t['reaction_id']
                    break
            rec = WORLD_OPTICS[absorber]
            c_abs = self._conc(self.drive[side], absorber)
            stock = c_abs * f[side] / f['a']                                  # the runtime mixes its 'A' stock by f['a']
        else:
            rec, stock = SX_TRANSPARENT, 0.0
        self._register(rec)
        args = {'sample_id': 'world-%d' % (len(self.loads) + 1), 'template_id': rec['substance_id'], 'solvent': rec['conditions']['solvent'],
                'stock_concentration_mol_m3': min(10.0, stock), 'k1_s_inv': min(1e5, k1), 'k2_s_inv': 1e5, 'intermediate_response': 0.0,
                'product_response': 0.0, 'volume_a_m3': min(SX_DRIVE_A_M3, va), 'volume_b_m3': min(r, vb)}
        try:
            self.host_call('host_load_world_sample', **args)
            ok = True
        except Exception as exc:                                             # noqa: BLE001 - recorded
            ok = False
            self.note(load_refused=str(exc), args=args)
        rec_ = {'t': self.world.backend.now(), 'args': args, 'ok': ok, 'absorber': absorber, 'absorber_side': side, 'partner': partner,
                'template': tpl, 'T_K': T, 'drive': {s_: dict(self.drive[s_].masses) for s_ in ('a', 'b')}, 'from': loaded_from}
        self.loads.append(rec_)
        self.note(load=len(self.loads), absorber=absorber, partner=partner, k1_s_inv=k1, stock=stock)
        self.seen = (h._va, h._vb)
        return ''

    # ---------------------------------------------------------------- shots move liquid from the drive syringes to the waste
    def post_step(self, dt):
        if self.seen is None:                     # nothing loaded from the world yet: leave the runtime's clock lazy
            return
        h = self._rt()
        if h.sample is None or not h.sample.get('world'):
            return
        va, vb = h._va, h._vb
        da, db = self.seen[0] - va, self.seen[1] - vb
        moved = {}
        for side, dv in (('a', da), ('b', db)):
            if dv > 1e-15:
                part = self.drive[side].take_liquid(dv)
                for sid, kg in part.items():
                    moved[sid] = moved.get(sid, 0.0) + kg
        if moved:
            self.waste.put(moved)
        self.seen = (va, vb)
        if h.operation_id and (not self.shots or self.shots[-1]['op'] != h.operation_id):
            self.shots.append({'op': h.operation_id, 't': self.world.backend.now(), 'load': len(self.loads),
                               'method': dict(h.method or {})})

    def after_invoke(self, cap, args, response):
        if cap == 'acquisition.start' and response.get('status') in ('accepted', 'succeeded'):
            self.post_step(0.0)

    def environment(self, c, slot):
        return {'target_K': self.world.ambient_K}

    def encloses(self, c, slot):
        return slot in ('drive_a', 'drive_b')     # glass drive syringes in the thermostatted water bath

    def look_extra(self):
        return ['drive syringe A: %s; drive syringe B: %s; waste vessel: %s' % (
            self.drive['a'].by_eye(), self.drive['b'].by_eye(), self.waste.by_eye())]


BRIDGES['mt_rc1mxhfcal'] = RC1Bridge
BRIDGES['netzsch_mmc315'] = ARCBridge
BRIDGES['ta_tamiv'] = TAMBridge
BRIDGES['applied_sx20'] = SX20Bridge
from .bridges import register_robot_verbs as _register_verbs                 # noqa: E402
_register_verbs({'calorimeter': robot_calorimeter}, ROBOT_HELP)
