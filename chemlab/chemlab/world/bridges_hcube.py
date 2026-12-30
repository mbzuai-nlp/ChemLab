"""ThalesNano H-Cube Pro (flow hydrogenation): the bottles on its lines, the receivers at its outlets and its water reservoir in
the material world; the hydraulics, the electrolysis, the gas-liquid transfer and the conversion come from the instrument
runtime (asset_runtime.thalesnano_hcube 1.1.1), the matter is moved by this bridge.

How the real unit is fed (H-Cube Pro brochure, references/manuals/thalesnano_hcube/datasheet__h_cube_pro_brochure.pdf): an
external HPLC pump draws the reactant solution and pushes it into the H-Cube, where it is mixed with hydrogen made from water by
two electrolytic cells (up to 60 mL/min, up to 100 bar), heated and passed through a CatCart (p.2); "two valves help chemists
to easily switch between the reaction mixture and solvent; the second valve at the end of the device directs the reaction
mixture towards the product collector or waste" (p.3); the product is collected in a flask (p.2, p.4); flow 0.3-3 mL/min,
10-150 degC, atmospheric to 100 bar, hydrogen 0-60 mL/min, water reservoir 300 mL (p.4 specifications).  So the bridge has
five places (``slots``):

* ``sample_inlet`` (the pump's reaction-mixture line) and ``solvent_inlet`` (its solvent line): open bottles the lines go into
  (through a ported bottle-top adapter, so nothing evaporates from them while connected; assumption, as the FLLEX bridge);
* ``product_out`` and ``waste_out``: open receivers under the outlet valve's two ports;
* ``water_reservoir``: the built-in 300 mL reservoir, a fixed (not graspable) world container ``hcube_water_reservoir``.  The
  robot pours deionised water into it with its lid open (`chemlab run thalesnano_hcube open water_lid`); the bridge hands the
  water to the runtime (its evaluator ``water.fill``) and mirrors the runtime's water level back into the ledger every step.

The runtime takes its set-up with ``plant.configure`` (carrier, CatCart, feed and solvent volumes, substrate concentration,
Henry constant, kLa; ``kinetics.configure``).  Whenever a bottle on a line changes (placed, taken off, topped up) the bridge sets
it up again from the bottles: with ``plant.configure`` on the running twin when the runtime allows it (thalesnano_hcube 1.1.2:
idle, clamp open, room temperature, same carrier; ``kinetics.configure`` again after a new CatCart), otherwise by rebuilding
the runtime (``LabBackend.reset_instrument``), keeping what the agent set (power, method, valve routes, stored methods, water
lid) and what the instrument holds (the reservoir's water, the CatCart and its activity).  A line in no bottle draws air: the runtime gets its minimum
volume (0.1 mL) for it, so the pump faults (``liquid_feed_empty``) within seconds, and nothing is booked for it.  Until a
container is first connected the H-Cube keeps the lab's demonstration set-up (its virtual feed is not booked).

Matter each clock step (post_step), from the runtime's own counters:

* in: the volumes the pump drew from the feed (runtime ``feed``) and the solvent (``solvent``) leave those bottles, every species
  in proportion (Container.take_liquid);
* the runtime models one substrate, cinnamyl alcohol (its formal A, M = 134.178 g/mol), and its hydrogenation product
  3-phenyl-1-propanol (B = A + H2), cell by cell (an inlet and an outlet dead volume around four packed-bed cells: CSTRs in
  series, H2 from the electrolysis dissolved by kLa up to Henry x (P - Psat), A + H2 -> B at k x activity); this is the shared
  template ``cinnamyl_alcohol_hydrogenation_phenylpropanol``.  Every other species (the carrier, other solutes, cinnamyl alcohol
  or product left in the module from an earlier set-up) is passive: it sits in the module's holdup (one well-mixed pool, the
  runtime's cell volume) and leaves with the outflow (fraction = outflow volume / cell volume);
* out: what the runtime routed to its product or waste port (volume, mol A, mol B) goes to the receiver at that port, A and B as
  the runtime says, the passive species by the pool fraction; hydrogen still dissolved in it degasses (vented); with no
  receiver under the port the liquid drips into the hood (a spill event); a receiver over its brim spills the excess;
* the water the electrolysis used leaves the reservoir (H2O -> H2 + 1/2 O2); the oxygen and the unreacted hydrogen are vented.

Mass balance (checked by ``balance()``): bottles + reservoir + holdup + receivers + spilled + vented + the hydrogen dissolved in
the runtime's cells is constant; cinnamyl alcohol + 3-phenyl-1-propanol (mol) is conserved.

Refusals, as the real unit or its maker's rules have them: bottles cannot be changed during a run (the active receiver neither);
a line goes into an open bottle; solvents the maker's solvent-resistance table excludes are not connected (cyclohexane, toluene,
methylene chloride: they attack the HPLC pump's seals; acetonitrile: it is hydrogenated itself - other__h_cube_advance_pro_
solvent_resistance.pdf p.1), nor the neat carriers the runtime refuses (benzene, ethyl acetate, acetic anhydride, carbon
tetrachloride); the reservoir takes only deionised water, with its lid open, and not during a run.  The runtime refuses the rest
itself (start without water when hydrogen is asked for, clamp or lid open, boiling or over-pressure margins, flows and
pressures out of range) and faults during a run (``water_empty``, ``liquid_feed_empty``; 1.1.2 has no collector limit: the
receivers are the lab's vessels, and a receiver over its brim spills in the world).

Model parameters (each cited or an assumption with its reason):

* CatCart volumes 30 x 4 mm 296 uL, 70 x 4 mm 799 uL empty (CatCart size chart p.1, as the runtime's CARTS); the lab's CatCart is a
  70 mm 10 % Pd/C one (the conversion labels below were measured with a 10 % Pd/C CatCart; size assumed 70 mm, the size the
  brochure p.3 quotes for high throughput);
* no catalyst deactivation (brochure p.4: the 70 mm CatCarts "reduce over 10 g of material in a day with no sign of catalyst
  deactivation");
* kLa = 0.19 1/s and k_ref = 2 1/s at 313.15 K: fitted by this bridge's author to the three measured steady-state conversions of
  0.5 M cinnamyl alcohol in methanol on an H-Cube Pro, 10 % Pd/C CatCart, 40 degC, 40 bar, 42 mL/min H2: 100 / 73 / 40 % at
  1 / 2 / 3 mL/min (Magritek application note "H-Cube Pro + Spinsolve", Figure 8, p.6; the runtime's conversion_reference.json).
  The model reproduces 99.7 / 69.1 / 46.1 % (least squares over a grid; the data are mass-transfer limited, so k_ref is only
  bounded below: any k_ref >= 1 1/s fits as well, 2 is taken).  Only the flow dependence at 40 bar is calibrated.  The pressure
  dependence is the runtime's structure (the transfer driving force Henry x (P - Psat) grows in proportion to the pressure), not
  data: the maker's 2,4-dinitroanisole note (other__h_cube_pro_app_note_increased_throughput.pdf, Table 1, H-Cube Pro, 1 mL/min,
  6 H2 per molecule: > 99 % at 0.10 M and 1 bar in full-H2 mode, > 99 % up to 0.14 M and 80 % at 0.15 M at 100 bar, 100 degC)
  points to a much weaker pressure dependence for that substrate, so tasks lean on the flow, which the measured labels cover;
* activation energy 8.0 kJ/mol: the shared template's q10 = 1.1 (its source: the same app note, "changes in temperature do not
  lead to a substantial increase in conversion"), Ea = R ln(q10) / (1/313.15 - 1/323.15);
* H2 solubility: methanol from Hosseini, Sci. Rep. 12, 9615 (2022), Eq. 12 with Table 3 (methanol: alpha 0.029876 1/MPa,
  beta -0.000180, lambda 856.184 K; fitted to Descamps et al. 2005, d'Angelo & Francesconi 2001, Brunner et al. 1987), as the
  mole fraction per Pa at 313.15 K times the molar density of methanol: 4.79e-5 mol m^-3 Pa^-1; ethanol from the same equation
  and table (alpha 0.023976, beta 0.256236, lambda 941.611; d'Angelo & Francesconi 2001 data, 3.7-9 MPa) at 313.15 K and 4 MPa
  divided by 4 MPa: 7.45e-5 mol m^-3 Pa^-1.  The runtime takes one constant, so the value at 40 degC is used at every
  temperature (assumption: between 20 and 80 degC the correlation changes it by about +-25 %).  Other carriers: the methanol
  mole fraction per Pa times their own molar density (assumption, stated in the load note);
* porosity 0.4, particle diameter 0.5 mm, dead volumes 10 uL each, gas-drag multiplier 0.1, thermal time constant 10 s: the
  runtime contract's example values (assumptions; the maker publishes none of them);
* deionised water conductivity 5.5e-6 S/m: the theoretical conductivity of pure water at 25 degC (0.055 uS/cm, 18.2 MOhm cm,
  ASTM D1193 Type I), what an ultrapure water system delivers.
"""
import copy
import math

from . import substances as S
from . import written as NW
from .bridges import BRIDGES, Bridge
from .ledger import Container
from .world import WorldError

IID = 'thalesnano_hcube'
INLETS = {'sample_inlet': 'sample', 'solvent_inlet': 'solvent'}
OUTLETS = {'product_out': 'product', 'waste_out': 'waste'}
RESERVOIR_SLOT = 'water_reservoir'
RESERVOIR_ID = 'hcube_water_reservoir'
RESERVOIR_M3 = 300e-6                 # brochure p.4: water reservoir capacity 300 mL
LID_OPEN_M = 0.029                    # the runtime's water.fill rule: lid lifted at least 29 mm (of 30)
DRY_LINE_M3 = 1e-7                    # the runtime's smallest feed / solvent volume: a line in no bottle (air)
MAX_LINE_M3 = 1e-3                    # the runtime's largest feed / solvent volume (plant.configure schema)
MAX_CONC_MOL_M3 = 500.0               # the runtime's largest substrate concentration (plant.configure schema): 0.5 mol/L
SUBSTRATE, PRODUCT = 'cinnamyl_alcohol', 'phenylpropanol'
TEMPLATE = 'cinnamyl_alcohol_hydrogenation_phenylpropanol'
STORAGE_CARRIER = 'ethanol'           # what the lab's demonstration set-up left in the lines (all203.json: plant.configure example)
UP_WATER_S_M = 5.5e-6                 # pure water at 25 degC (module doc)

# CatCart volumes (CatCart size chart p.1) are the runtime's CARTS; what the lab has installed (module doc)
DEFAULT_CATCART = {'id': 'catcart_70mm_pd_c_10', 'size': '70mm', 'catalyst': '10 % Pd/C', 'activity': 1.0}
KLA_S_INV = 0.19                      # fitted to the Magritek Figure 8 labels (module doc)
K_REF_S_INV = 2.0                     # ditto (bounded below: any >= 1 1/s fits)
T_REF_K = 313.15
EA_J_MOL = 8.314462618 * math.log(1.1) / (1.0 / 313.15 - 1.0 / 323.15)     # q10 1.1 of the shared template: 8.0 kJ/mol
DEACTIVATION_S_INV = 0.0              # brochure p.4: no sign of catalyst deactivation
CALIBRATION = ('kLa 0.19 1/s, k_ref 2 1/s fitted to Magritek app note H-Cube Pro + Spinsolve Fig. 8 (0.5 M cinnamyl alcohol, MeOH, '
               '10 % Pd/C, 40 C, 40 bar, 42 mL/min H2: 100/73/40 % at 1/2/3 mL/min); Ea from the shared template q10 1.1; no '
               'deactivation (H-Cube Pro brochure p.4)')
PLANT_ASSUMED = {'porosity': 0.4, 'particle_diameter_m': 5e-4, 'dead_volumes_m3': [1e-8, 1e-8], 'gas_drag_multiplier': 0.1,
                 'thermal_tau_s': 10.0}            # the contract's example values (module doc)


def _hosseini_x_per_pa(alpha, beta, lam, T_K=313.15, P_MPa=4.0):
    """H2 mole fraction per Pa from Hosseini 2022 Eq. 12, x = (alpha P + beta) exp(-lambda / T), at T_K and P_MPa."""
    return (alpha * P_MPa + beta) * math.exp(-lam / T_K) / (P_MPa * 1e6)


H2_X_PER_PA = {'methanol': _hosseini_x_per_pa(0.029876, -0.000180, 856.1840),
               'ethanol': _hosseini_x_per_pa(0.023976, 0.256236, 941.6110)}
NOT_RECOMMENDED = {      # solvent-resistance table p.1 (module doc)
    'cyclohexane': 'it can interact with the sealing of the HPLC pump', 'toluene': 'it can interact with the sealing of the HPLC pump',
    'dichloromethane': 'it can interact with the sealing of the HPLC pump',
    'acetonitrile': 'it may get hydrogenated instead of, or in parallel with, the starting material'}
RUNTIME_BANNED = ('benzene', 'ethyl_acetate', 'acetic_anhydride', 'carbon_tetrachloride')   # runtime plant.configure refusal


def henry_mol_m3_pa(carrier):
    """(Henry constant for the runtime in mol m^-3 Pa^-1, source word) for a carrier: cited for methanol and ethanol, else
    the methanol mole fraction per Pa times the carrier's molar density (assumption)."""
    rho, M = S.density(carrier) or 1000.0, S.molar_mass(carrier)
    if carrier in H2_X_PER_PA:
        return H2_X_PER_PA[carrier] * rho / M, 'cited'
    return H2_X_PER_PA['methanol'] * rho / M, 'assumed'


def _viscosity(sid):
    v = (S.table().get(sid) or {}).get('viscosity_Pa_s')
    return float(v) if isinstance(v, (int, float)) and v > 0 else 1e-3


def _add(pool, parcel, f=1.0):
    for sid, kg in parcel.items():
        if kg * f > 0:
            pool[sid] = pool.get(sid, 0.0) + kg * f


def _take(pool, f):
    out = {}
    f = min(1.0, max(0.0, f))
    for sid in list(pool):
        kg = pool[sid] * f
        if kg > 0:
            out[sid] = kg
            pool[sid] -= kg
            if pool[sid] <= 1e-18:
                del pool[sid]
    return out


class HCubeBridge(Bridge):
    RBF_SLOTS = ('sample_inlet', 'solvent_inlet', 'product_out', 'waste_out')        # flasks stand in rings by the unit
    PASSIVE_SLOTS = (RESERVOIR_SLOT,)     # the fixed reservoir alone needs no 1 s clock (its level is copied after each step)
    slots = {
        'sample_inlet': {'fits': None, 'about': 'reaction-mixture line of the HPLC pump (inlet valve "sample"); connect the bottle open'},
        'solvent_inlet': {'fits': None, 'about': 'solvent line of the HPLC pump (inlet valve "solvent"); connect the bottle open'},
        'product_out': {'fits': None, 'about': 'product collector under the outlet valve\'s product port'},
        'waste_out': {'fits': None, 'about': 'waste receiver under the outlet valve\'s waste port'},
        RESERVOIR_SLOT: {'fits': (), 'about': 'built-in 300 mL water reservoir (deionised water only; pour it in with the lid open)'},
    }

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.taken = False                       # the bridge has replaced the lab's demonstration set-up
        self.catcart = dict(DEFAULT_CATCART)
        self.plant = None                        # the plant.configure arguments of the current build
        self.hold = {}                           # passive species in the module (kg)
        self.loads, self.runs = [], []
        self.vented = {}                         # hydrogen / oxygen (kg)
        self.spilled = {}                        # what dripped or overflowed (kg)
        self.reconcile_kg = 0.0                  # feed cinnamyl alcohol the runtime did not count (should stay ~0)
        self.debt_mol = 0.0                      # substrate the runtime counted in but the bottle did not have (taken out of the
                                                 # outflow before it is delivered, so nothing is made from nothing)
        self.out_of_service = None
        self.water_in_kg = 0.0                   # deionised water the robot poured in
        self.last = None
        self._seq = 0
        self._spill_flags = set()
        rt = self.host
        self.reservoir = Container(RESERVOIR_ID, 'instrument_part.thalesnano_hcube_water_reservoir', capacity_m3=RESERVOIR_M3,
                                   empty_mass_kg=0.0, location={'instrument': iid, 'slot': RESERVOIR_SLOT},
                                   label='water reservoir of the H-Cube Pro (built in, 300 mL, deionised water only)',
                                   masses={'water': rt.water_kg} if rt.water_kg > 0 else {}, temperature_K=world.ambient_K,
                                   family='instrument_reservoir',
                                   info={'graspable': False, 'name': 'H-Cube Pro water reservoir', 'brim_capacity_m3': RESERVOIR_M3,
                                         'interior': {}, 'od_m': None, 'stands_upright': True})
        world.containers[RESERVOIR_ID] = self.reservoir
        self.water_start_kg = rt.water_kg
        self.last = self._counters()             # the demonstration set-up: only its water and gas are booked

    # ---------------------------------------------------------------- runtime access
    def _call(self, principal, cap, args):
        from ..labbackend import EVALUATOR, OPERATOR
        self._seq += 1
        p = EVALUATOR if principal == 'evaluator' else OPERATOR
        return self.world.backend._invoke_raw(self.inst, p, cap, copy.deepcopy(args), 'world-hcube-%s-%d' % (cap, self._seq))

    def _running(self):
        return self.host.phase == 'running'

    def _counters(self):
        rt = self.host
        return {'feed': rt.feed, 'solvent': rt.solvent, 'product': copy.deepcopy(rt.product), 'waste': copy.deepcopy(rt.waste),
                'h2_generated': rt.h2_generated, 'h2_reacted': rt.h2_reacted, 'h2_vented': rt.h2_vented, 'o2_vented': rt.o2_vented,
                'water_kg': rt.water_kg, 'phase': rt.phase, 'inlet': rt.inlet, 'outlet': rt.outlet,
                'cell_h2_mol': sum(c[2] for c in rt.cells) if rt.plant else 0.0}

    def _at(self, slot):
        cs = [c for c in self.holding(slot) if c.id != RESERVOIR_ID]
        return cs[0] if cs else None

    # ---------------------------------------------------------------- what is in a bottle
    @staticmethod
    def _carrier(c):
        """The main liquid species of container c other than the substrate (the runtime's carrier), or None."""
        if c is None:
            return None
        liquid, _, _ = c.phases()
        cands = {sid: kg for sid, kg in liquid.items() if sid != SUBSTRATE and S.ledger_phase(sid, c.temperature_K) == 'liquid'}
        return max(cands, key=cands.get) if cands else None

    def _carrier_problem(self, c):
        """Why the maker's rules or the runtime keep the liquid in c off the H-Cube's lines (None when it may go on)."""
        carrier = self._carrier(c)
        if carrier is None:
            return None
        if carrier in NOT_RECOMMENDED:
            return ('INCOMPATIBLE_SOLVENT', '%s holds mainly %s, which the maker rules out for the H-Cube Pro: %s (H-Cube Advance/Pro '
                    'solvent resistance, p.1).' % (c.id, NW.said(carrier, 'a liquid').replace('_', ' '), NW.said(
                        NOT_RECOMMENDED[carrier], 'it is on the list of solvents to keep out')))
        if carrier in RUNTIME_BANNED:
            return ('INCOMPATIBLE_SOLVENT', '%s holds mainly %s, which this H-Cube does not take as a carrier (wetted-part '
                    'compatibility).' % (c.id, NW.said(carrier, 'a liquid').replace('_', ' ')))
        rec = (getattr(self.host, 'templates', {}) or {}).get(carrier)
        if rec is None or rec.get('manufacturer_carrier_not_recommended'):
            return ('NO_CARRIER_MODEL', 'the H-Cube twin has no vapour-pressure model for %s as a carrier, so it cannot run it.' % NW.said(carrier, 'this liquid'),)
        return None

    def _feed_conc(self, c):
        """(mol/m3 of dissolved substrate, liquid volume m3) of the feed bottle."""
        liquid, _, _ = c.phases()
        v = sum(m / (S.density(sid) or 1000.0) for sid, m in liquid.items())
        n = liquid.get(SUBSTRATE, 0.0) / S.molar_mass(SUBSTRATE)
        return (n / v if v > 0 else 0.0), v

    # ---------------------------------------------------------------- the (re)build
    def _fit(self, carrier, temps):
        """The Antoine fit id of the runtime library that covers the most of temps (ambient, the agent's method temperature)."""
        rec = (self.host.templates or {}).get(carrier) or {}
        best, score = None, None
        for f in rec.get('fits') or []:
            lo, hi = f['runtime_temperature_range_k']
            s = (sum(1 for t in temps if lo <= t <= hi), hi)
            if score is None or s > score:
                best, score = f['fit_id'], s
        return best, rec

    def _plant_args(self, feed, solvent, rt_old):
        carrier = self._carrier(feed) or self._carrier(solvent) or (self.plant or {}).get('solvent_id') or STORAGE_CARRIER
        substituted = None
        lib = getattr(rt_old, 'templates', {}) or {}
        if carrier in NOT_RECOMMENDED or carrier in RUNTIME_BANNED or not (lib.get(carrier) or {}).get('fits') or \
                (lib.get(carrier) or {}).get('manufacturer_carrier_not_recommended'):
            # a bottle that became mainly something the H-Cube does not take after it was connected (topped up): the twin keeps
            # its last carrier for the hydraulics and says so (the matter is still booked as it is)
            substituted, carrier = carrier, (self.plant or {}).get('solvent_id') or STORAGE_CARRIER
        T_now = min(max(rt_old.temp_k, 283.15), 423.15)
        fit, rec = self._fit(carrier, [T_now, float(rt_old.method['temperature_k']), self.world.ambient_K])
        lo, hi = next(f['runtime_temperature_range_k'] for f in rec['fits'] if f['fit_id'] == fit)
        conc, vf = self._feed_conc(feed) if feed is not None else (0.0, 0.0)
        vs = solvent.liquid_volume_phase_m3() if solvent is not None else 0.0
        if feed is not None:
            liquid, _, _ = feed.phases()
            rho = sum(liquid.values()) / vf if vf > 0 else (S.density(carrier) or 1000.0)
        else:
            rho = S.density(carrier) or 1000.0
        henry, how = henry_mol_m3_pa(carrier)
        cart = self.catcart or DEFAULT_CATCART
        args = dict(solvent_id=carrier, fit_id=fit, cartridge_id=cart['id'], cartridge_size=cart['size'],
                    external_pump_connected=True, materials_and_recipe_reviewed=True, pure_carrier_confirmed=True, pre_equilibrated=True,
                    density_kg_m3=min(max(rho, 1.0), 5000.0), viscosity_pa_s=min(max(_viscosity(carrier), 1e-5), 0.1),
                    initial_temperature_k=min(max(T_now, lo), hi),
                    feed_volume_m3=min(max(vf, DRY_LINE_M3), MAX_LINE_M3), solvent_volume_m3=min(max(vs, DRY_LINE_M3), MAX_LINE_M3),
                    substrate_concentration_mol_m3=min(conc, MAX_CONC_MOL_M3) if vf >= DRY_LINE_M3 else 0.0, henry_mol_m3_pa=min(henry, 0.01),
                    kla_s_inv=KLA_S_INV, **copy.deepcopy(PLANT_ASSUMED))
        info = {'carrier': carrier, 'henry': how, 'feed_dry': vf < DRY_LINE_M3, 'solvent_dry': vs < DRY_LINE_M3,
                'feed_clipped': vf > MAX_LINE_M3, 'solvent_clipped': vs > MAX_LINE_M3,
                'solvent_carrier': self._carrier(solvent), 'fit_range_K': [lo, hi], 'carrier_substituted': substituted}
        return args, info

    def rebuild(self, why, water_kg=None, activity=None):
        """A fresh runtime set up from the bottles now on the lines (module doc); returns the load record.  ``water_kg`` /
        ``activity``: set the reservoir level / the CatCart activity instead of keeping them (task worlds, service)."""
        rt_old = self.host
        if self.last is not None:
            self.post_step(0.0)                  # book what the old runtime did up to now
        keep = {'powered': rt_old.powered, 'method': copy.deepcopy(rt_old.method), 'inlet': rt_old.inlet, 'outlet': rt_old.outlet,
                'methods': copy.deepcopy(rt_old.methods), 'water_lift': rt_old.water_lift,
                'water_kg': rt_old.water_kg if water_kg is None else max(0.0, min(float(water_kg), RESERVOIR_M3 * 997.0)),
                'activity': (rt_old.activity if (rt_old.kinetics and self.taken) else (self.catcart or DEFAULT_CATCART)['activity'])
                if activity is None else float(activity)}
        residue = {}
        if self.taken and rt_old.plant:          # the old cells' substrate and product stay in the module, as passive species
            a = sum(c[0] for c in rt_old.cells)
            b = sum(c[1] for c in rt_old.cells)
            a, b = self._pay_debt(a, b)
            residue = {SUBSTRATE: a * S.molar_mass(SUBSTRATE), PRODUCT: b * S.molar_mass(PRODUCT)}
            h = sum(c[2] for c in rt_old.cells) * S.molar_mass('hydrogen')
            if h > 0:
                self.vented['hydrogen'] = self.vented.get('hydrogen', 0.0) + h      # the dissolved hydrogen degasses
        elif not self.taken:                     # the lines hold the demonstration carrier
            p = rt_old.plant or {}
            if p:
                h = sum(c[2] for c in rt_old.cells) * S.molar_mass('hydrogen')
                if h > 0:
                    self.vented['hydrogen'] = self.vented.get('hydrogen', 0.0) + h
                vol = sum(rt_old.volumes)
                carrier = p.get('solvent_id') or STORAGE_CARRIER
                self.hold = {carrier: vol * (S.density(carrier) or 1000.0)}
        _add(self.hold, residue)
        feed, solvent = self._at('sample_inlet'), self._at('solvent_inlet')
        plant, info = self._plant_args(feed, solvent, rt_old)
        load = self._reconfigure(why, plant, info, feed, solvent, residue, rt_old, keep)
        if load is not None:
            return load
        self.world.backend.reset_instrument(self.iid)
        rt = self.host
        if self.catcart is not None:             # plant.configure is the runtime's cartridge attachment: no CatCart, no plant
            steps = [('operator', 'clamp.set_lift', {'lift_m': 0.05}), ('evaluator', 'plant.configure', plant),
                     ('evaluator', 'kinetics.configure', dict(k_ref_s_inv=K_REF_S_INV, reference_temperature_k=T_REF_K,
                                                              activation_energy_j_mol=EA_J_MOL, deactivation_s_inv=DEACTIVATION_S_INV,
                                                              initial_activity=min(max(keep['activity'], 0.0), 1.0),
                                                              calibration_evidence=CALIBRATION)),
                     ('operator', 'clamp.set_lift', {'lift_m': 0.0})]
        else:
            steps = []
        if keep['water_kg'] > 0:
            steps += [('operator', 'water_lid.set_lift', {'lift_m': 0.03}),
                      ('evaluator', 'water.fill', {'volume_m3': min(keep['water_kg'] / 997.0, RESERVOIR_M3),
                                                   'conductivity_s_m': UP_WATER_S_M})]
        steps.append(('operator', 'water_lid.set_lift', {'lift_m': keep['water_lift']}))
        for i, m in enumerate(keep['methods']):
            if m is not None:
                steps += [('operator', 'method.configure', m), ('operator', 'methods.save', {'slot': i + 1})]
        steps += [('operator', 'method.configure', keep['method']), ('operator', 'inlet.set', {'route': keep['inlet']}),
                  ('operator', 'outlet.set', {'route': keep['outlet']})]
        if keep['powered']:
            steps.append(('operator', 'power.set', {'enabled': True}))
        out = []
        for who, cap, args in steps:
            r = self._call(who, cap, args)
            out.append((cap, r.get('status'), (r.get('error') or {}).get('code')))
        ok = all(s in ('succeeded', 'accepted') for cap, s, _ in out if cap in ('clamp.set_lift', 'plant.configure', 'kinetics.configure',
                                                                                 'water.fill', 'water_lid.set_lift', 'power.set'))
        self.plant = plant if rt.plant else None
        self.reservoir.masses = {'water': rt.water_kg} if rt.water_kg > 0 else {}
        self.taken = True
        self.last = self._counters()
        load = {'n': len(self.loads) + 1, 't': self.world.backend.now(), 'why': why, 'ok': ok, 'steps': out, 'plant': copy.deepcopy(plant),
                'info': info, 'feed': feed.id if feed else None, 'solvent': solvent.id if solvent else None,
                'catcart': dict(self.catcart) if self.catcart else None, 'residue_kg': residue}
        self.loads.append(load)
        self.note(rebuild=why, ok=ok, steps=out, plant=plant, info=info)
        return load

    def _reconfigure(self, why, plant, info, feed, solvent, residue, rt_old, keep):
        """thalesnano_hcube 1.1.2 : plant.configure runs again on a configured, idle unit with the clamp open, at
        room temperature and the same carrier - the bottles (and the CatCart) change without rebuilding the runtime; its power,
        methods, valves and reservoir stay as they are.  A new cartridge id needs kinetics.configure again.  Returns the load
        record, or None when the runtime does not take it (another carrier, hot, running): the caller rebuilds then."""
        if not (self.taken and rt_old.plant and self.catcart is not None and not self._running()):
            return None
        if plant.get('solvent_id') != rt_old.plant.get('solvent_id'):
            return None
        new_cart = plant.get('cartridge_id') != rt_old.plant.get('cartridge_id') or not rt_old.kinetics
        # the same carrier: the runtime wants its density unchanged (the bridge's feed density moves a little with the solute)
        plant = dict(plant, density_kg_m3=rt_old.plant.get('density_kg_m3', plant.get('density_kg_m3')))
        steps = [('operator', 'clamp.set_lift', {'lift_m': 0.05}), ('evaluator', 'plant.configure', plant)]
        out = []
        for who, cap, args in steps:
            r = self._call(who, cap, args)
            out.append((cap, r.get('status'), (r.get('error') or {}).get('code')))
        if out[-1][1] not in ('succeeded', 'accepted'):
            r = self._call('operator', 'clamp.set_lift', {'lift_m': 0.0})
            self.note(reconfigure_refused=why, steps=out)
            return None
        tail = []
        if new_cart:
            tail.append(('evaluator', 'kinetics.configure', dict(k_ref_s_inv=K_REF_S_INV, reference_temperature_k=T_REF_K,
                                                                 activation_energy_j_mol=EA_J_MOL, deactivation_s_inv=DEACTIVATION_S_INV,
                                                                 initial_activity=min(max(keep['activity'], 0.0), 1.0),
                                                                 calibration_evidence=CALIBRATION)))
        tail.append(('operator', 'clamp.set_lift', {'lift_m': 0.0}))
        for who, cap, args in tail:
            r = self._call(who, cap, args)
            out.append((cap, r.get('status'), (r.get('error') or {}).get('code')))
        rt = self.host
        ok = all(st in ('succeeded', 'accepted') for _, st, _ in out)
        self.plant = plant if rt.plant else None
        self.reservoir.masses = {'water': rt.water_kg} if rt.water_kg > 0 else {}
        self.last = self._counters()
        load = {'n': len(self.loads) + 1, 't': self.world.backend.now(), 'why': why, 'ok': ok, 'steps': out, 'plant': copy.deepcopy(plant),
                'info': info, 'feed': feed.id if feed else None, 'solvent': solvent.id if solvent else None,
                'catcart': dict(self.catcart) if self.catcart else None, 'residue_kg': residue, 'reconfigured': True}
        self.loads.append(load)
        self.note(reconfigure=why, ok=ok, steps=out, plant=plant, info=info)
        return load

    def _load_text(self, load):
        p, info = load['plant'], load['info']
        if self.catcart is None:
            return ('there is no CatCart in the clamp of %s: it cannot run (the lines are connected; a catalyst cartridge must be '
                    'installed by the lab operator)' % self.iid)
        if not load['ok'] or self.plant is None:
            bad = [s for s in load['steps'] if s[1] not in ('succeeded', 'accepted')]
            return 'the H-Cube did not take the new set-up (%s)' % ', '.join('%s %s' % (c, e) for c, _, e in bad)
        lost = [c for c, st, _ in load['steps'] if c == 'method.configure' and st not in ('succeeded', 'accepted')]
        parts = []
        parts.append('sample line: %s' % ('%s, %.1f mL%s' % (load['feed'], p['feed_volume_m3'] * 1e6, '' if NW.on() else
                                                             ', %.3f mol/L cinnamyl alcohol' % (p['substrate_concentration_mol_m3'] / 1000.0))
                                          if not info['feed_dry'] else 'in no bottle (it draws air)'))
        parts.append('solvent line: %s' % ('%s, %.1f mL' % (load['solvent'], p['solvent_volume_m3'] * 1e6) if not info['solvent_dry']
                                           else 'in no bottle (it draws air)'))
        txt = 'the H-Cube is set up for %s (%s)%s' % ('; '.join(parts), self.catcart['size'] + ' CatCart, ' + self.catcart['catalyst'],
                                                    '' if NW.on() else '; carrier %s' % info['carrier'])
        if info['solvent_carrier'] and info['solvent_carrier'] != info['carrier']:
            txt += ' (the solvent bottle holds %s: the twin runs both lines as %s)' % (NW.said(info['solvent_carrier'], 'another liquid'),
                                                                                      NW.said(info['carrier'], 'the one of the sample'))
        if info.get('carrier_substituted'):
            txt += ' (a line holds mainly %s, which the H-Cube does not take: the twin runs it as %s)' % (
                NW.said(info['carrier_substituted'], 'a liquid'), info['carrier'])
        if info['henry'] == 'assumed':
            txt += '; hydrogen solubility in %s is estimated' % NW.said(info['carrier'], 'it')
        if info['feed_clipped'] or info['solvent_clipped']:
            txt += '; the twin counts at most 1 L per line'
        if lost:
            txt += ('; the method set before could not be kept (its temperature is outside %.0f-%.0f degC, the range of the %s model): '
                    'set it again' % (info['fit_range_K'][0] - 273.15, info['fit_range_K'][1] - 273.15, NW.said(info['carrier'], 'liquid')))
        return txt

    # ---------------------------------------------------------------- the questions
    def check_place(self, c, slot):
        if slot == RESERVOIR_SLOT:
            raise WorldError('BUILT_IN', 'the water reservoir is built into %s; nothing stands in it.' % self.iid,
                             'pour deionised water into %s with its lid open (`chemlab run %s open water_lid`).' % (RESERVOIR_ID, self.iid))
        if self._running() and (slot in INLETS or OUTLETS.get(slot) == self.host.outlet):
            raise WorldError('RUNNING', '%s is running a hydrogenation; its %s cannot be changed now.' % (
                self.iid, 'lines' if slot in INLETS else 'active receiver'), 'stop the run first (`chemlab run %s stop`).' % self.iid)
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s is capped; the %s goes into an open container.' % (c.id, 'line' if slot in INLETS else 'outlet tube'),
                             'uncap it first (it must stand: on a pad), then place it.')
        if not c.capacity_m3:
            raise WorldError('DOES_NOT_FIT', '%s has no known volume for a line of %s.' % (c.id, self.iid))
        if slot in INLETS:
            bad = self._carrier_problem(c)
            if bad:
                raise WorldError(bad[0], bad[1], 'use a solvent the H-Cube Pro takes, e.g. methanol or ethanol.')
            if slot == 'sample_inlet':
                conc, v = self._feed_conc(c)
                if conc > MAX_CONC_MOL_M3 * 1.01:
                    raise WorldError('TOO_CONCENTRATED', '%s holds about %.2f mol/L cinnamyl alcohol; this H-Cube twin\'s hydrogenation model '
                                                         'covers feeds up to 0.50 mol/L.' % (c.id, conc / 1000.0),
                                     'dilute it with the carrier solvent first.')

    def check_remove(self, c, slot):
        if c.id == RESERVOIR_ID:
            raise WorldError('BUILT_IN', 'the water reservoir is part of %s.' % self.iid)
        if self._running() and (slot in INLETS or OUTLETS.get(slot) == self.host.outlet):
            raise WorldError('RUNNING', '%s is running; taking %s off now would %s.' % (
                self.iid, c.id, 'let the pump draw air' if slot in INLETS else 'let the outlet drip into the hood'),
                'stop the run first (`chemlab run %s stop`)%s.' % (self.iid, '' if slot in INLETS else
                                                                   ', or turn the outlet valve to the other port'))

    def check_fill(self, c, slot):
        if c.id != RESERVOIR_ID:
            return
        if self.host.phase == 'running':
            raise WorldError('RUNNING', 'the reservoir of %s cannot be filled during a run (its lid stays closed).' % self.iid,
                             'stop the run first.')
        if self.out_of_service:
            raise WorldError('OUT_OF_SERVICE', '%s is out of service: %s.' % (self.iid, self.out_of_service), 'ask the lab operator.')
        if self.host.water_lift < LID_OPEN_M:
            raise WorldError('LID_CLOSED', 'the water reservoir lid of %s is closed.' % self.iid,
                             'open it first: `chemlab run %s open water_lid`.' % self.iid)
        src = self.world.containers.get(self.world.robot.holding or '')
        if src is not None:
            liquid, _, _ = src.phases()
            other = [sid for sid, kg in liquid.items() if sid != 'water' and kg > 1e-9 * max(1e-12, sum(liquid.values()))]
            if other or not liquid:
                raise WorldError('NOT_DEIONISED_WATER', 'the electrolysis cells of %s take deionised water only; %s holds %s.' % (
                    self.iid, src.id, ', '.join(NW.said(other)) or 'no liquid'), 'use ultrapure water (the bench shelf has a bottle).')

    def environment(self, c, slot):
        env = {'target_K': self.world.ambient_K}
        if c.id == RESERVOIR_ID or (slot in INLETS and c.closure):
            env['evaporation'] = 'bridge'          # the reservoir under its lid; a bottle closed by the line adapter
        return env

    def active(self):
        return self.taken and self._running()

    def on_place(self, c, slot):
        msg = {'sample_inlet': 'the sample (reaction-mixture) line of %s is in %s; the pump draws from it when the inlet valve is on '
                               'sample (`chemlab call %s inlet.set --route sample`)',
               'solvent_inlet': 'the solvent line of %s is in %s; the pump draws from it when the inlet valve is on solvent '
                                '(`chemlab call %s inlet.set --route solvent`)',
               'product_out': 'the product port of %s drips into %s when the outlet valve is on product (`chemlab call %s outlet.set '
                              '--route product`)',
               'waste_out': 'the waste port of %s drips into %s when the outlet valve is on waste (`chemlab call %s outlet.set --route '
                            'waste`)'}[slot] % (self.iid, c.id, self.iid)
        if slot in INLETS or not self.taken:
            load = self.rebuild('%s placed at %s' % (c.id, slot))
            msg += '; ' + self._load_text(load)
        if slot in OUTLETS:
            c.agent_log.append('under the %s port of %s' % (OUTLETS[slot], self.iid))
        return msg

    def on_remove(self, c, slot):
        if not self.taken:
            return None
        self.post_step(0.0)
        c.location = {}                            # off the line now (the robot books where it goes): the rebuild must not count it
        if slot in INLETS:
            self.rebuild('%s taken off %s' % (c.id, slot))
        elif slot == 'product_out' and self.host.product[0] > 0 and not self._running():
            r = self._call('evaluator', 'collector.unload', {'container_id': 'product_01'})     # the runtime's count starts again
            self.note(unloaded=r.get('status'), container=c.id)
            self.last = self._counters()
        return None

    def on_fill(self, c, slot):
        if c.id == RESERVOIR_ID:
            self._fill_reservoir()
            return
        if slot in INLETS and self.taken:
            if self._running():
                self._top_up_running(c, slot)
            else:
                self.rebuild('%s topped up' % c.id)

    def _top_up_running(self, c, slot):
        """A bottle on a line topped up during a run : the external pump draws from the bottle, so what was
        added is there for it.  plant.configure is refused while the pump runs, so the trusted host sets the runtime's line to the
        bottle as it is now: its volume (runtime ``feed`` / ``solvent``, at most the 1 L line) and, for the reaction-mixture line,
        the substrate concentration the pump now draws (a rinse dilutes it, more stock does not), with the runtime's own input
        books moved by the same amounts (``initial_liquid``, ``initial_a``: its balances stay closed) and the bridge's plant record
        too.  Before, the top-up was only noted, the pump faulted (liquid_feed_empty) when the old volume ran out and the added
        liquid stayed in the bottle (l5_phenylpropanol: a 2 mL methanol rinse, dry 39 s later)."""
        self.post_step(0.0)                        # book what the pump drew up to now (from the bottle as it is now)
        rt = self.host
        key = 'feed' if INLETS[slot] == 'sample' else 'solvent'
        old_v = getattr(rt, key)
        if key == 'feed':
            conc, v = self._feed_conc(c)
            conc = min(conc, MAX_CONC_MOL_M3)
        else:
            conc, v = 0.0, c.liquid_volume_phase_m3()
        new_v = min(v, MAX_LINE_M3)
        if new_v - old_v <= 1e-12:
            self.note(fill_during_run=c.id, slot=slot, added_m3=0.0)
            return
        lock = getattr(rt, '_lock', None)
        if lock is not None:
            with lock:
                old_c = self._set_line(rt, key, old_v, new_v, conc)
        else:
            old_c = self._set_line(rt, key, old_v, new_v, conc)
        if key == 'feed' and self.plant:
            self.plant['substrate_concentration_mol_m3'] = conc
        self.last = self._counters()               # the counter moved by the host, not by the pump: nothing to book for it
        self.note(fill_during_run=c.id, slot=slot, added_m3=new_v - old_v, line_m3=new_v,
                  **({'conc_mol_m3': [old_c, conc]} if key == 'feed' else {}))

    @staticmethod
    def _set_line(rt, key, old_v, new_v, conc):
        old_c = None
        if key == 'feed' and rt.plant:
            old_c = rt.plant['substrate_concentration_mol_m3']
            rt.initial_a += new_v * conc - old_v * old_c
            rt.plant['substrate_concentration_mol_m3'] = conc
        rt.initial_liquid += new_v - old_v
        setattr(rt, key, new_v)
        return old_c

    def _fill_reservoir(self):
        """Hand what was just poured or pipetted into the reservoir to the runtime (module doc)."""
        rt = self.host
        c = self.reservoir
        other = {sid: kg for sid, kg in c.masses.items() if sid != 'water'}
        added = c.mass('water') - rt.water_kg
        if rt.water_lift < LID_OPEN_M or rt.phase == 'running':    # a pipette jet on the closed lid (no check_fill on that path)
            lost = {'water': max(0.0, added)}
            lost.update(other)
            for sid, kg in lost.items():
                c.add(sid, -min(kg, c.mass(sid)))
            _add(self.spilled, lost)
            self.world.event('spill', container=RESERVOIR_ID, why='poured onto the closed reservoir lid', spilled_kg=lost)
            return
        if other:                                  # not deionised water: the electrolysis cells are fouled
            self.out_of_service = 'its water reservoir was filled with something other than deionised water (%s)' % ', '.join(NW.said(list(other), 'not named'))
            self.world.event('safety', rule='hcube_reservoir_contaminated', instrument=self.iid, why=self.out_of_service, kg=other)
            drained = dict(c.masses)
            _add(self.spilled, drained)            # the reservoir is drained for service: no hydrogen until then
            c.masses = {}
            self.rebuild('reservoir contaminated: drained', water_kg=0.0)
            return
        if added <= 0:
            return
        room = max(0.0, RESERVOIR_M3 - rt.water_kg / 997.0)
        vol = min(added / 997.0, room)
        if vol > 1e-12:
            r = self._call('evaluator', 'water.fill', {'volume_m3': vol, 'conductivity_s_m': UP_WATER_S_M})
            self.note(water_fill=vol, status=r.get('status'), error=(r.get('error') or {}).get('code'))
            if r.get('status') == 'succeeded':
                self.water_in_kg += vol * 997.0
        rest = c.mass('water') - rt.water_kg
        if rest > 1e-12:                           # over the 300 mL mark
            c.add('water', -rest)
            _add(self.spilled, {'water': rest})
            self.world.event('spill', container=RESERVOIR_ID, why='the reservoir overflowed', spilled_kg={'water': rest})
        if self.last is not None:
            self.last['water_kg'] = rt.water_kg

    def before_invoke(self, cap, args):
        if cap != 'acquisition.start' or not self.taken or self._running():
            return
        # thalesnano_hcube 1.1.2 : no collector_full at 100 mL any more - the receivers are the lab's vessels -
        # so the bridge no longer rebuilds before a start when a port's count is above 50 mL

    def after_invoke(self, cap, args, response):
        if not self.taken:
            return
        if cap != 'acquisition.start' and response.get('status') in ('succeeded', 'accepted'):
            self._sync_run()                       # valve switches, stop, power: the run record follows at once
            return
        if cap == 'acquisition.start' and response.get('status') in ('succeeded', 'accepted'):
            rt = self.host
            if self.runs and self.runs[-1]['operation_id'] == rt.operation_id:
                return
            self.runs.append({'n': len(self.runs) + 1, 't_start': self.world.backend.now(), 'operation_id': rt.operation_id,
                              'method': copy.deepcopy(rt.method), 'load': len(self.loads), 'routes': [(self.world.backend.now(), rt.inlet, rt.outlet)],
                              'to_container_kg': {}, 'spilled_kg': {}, 'end': None})

    # ---------------------------------------------------------------- matter
    def _deliver(self, slot, parcel):
        c = self._at(slot)
        run = self.runs[-1] if self.runs and self.runs[-1]['end'] is None else None
        if c is None:
            _add(self.spilled, parcel)
            if run is not None:
                _add(run['spilled_kg'], parcel)
            key = ('nothing', slot, run['n'] if run else 0)
            if key not in self._spill_flags:
                self._spill_flags.add(key)
                self.world.event('spill', container=None, where='%s:%s' % (self.iid, slot),
                                 why='no receiver under the %s port: the outlet drips into the hood' % OUTLETS[slot])
            return
        c.put(parcel)
        if run is not None:
            _add(run['to_container_kg'].setdefault(c.id, {}), parcel)
        if not c.label or c.label.startswith('clean, empty'):
            c.label = 'liquid collected from the %s port of %s' % (OUTLETS[slot], self.iid)
        brim = c.info.get('brim_capacity_m3') or (c.capacity_m3 * 1.15 if c.capacity_m3 else None)
        if brim and c.fill_m3() > brim:
            over = c.take_liquid(c.fill_m3() - brim)
            _add(self.spilled, over)
            key = ('overflow', c.id, run['n'] if run else 0)
            if key not in self._spill_flags:
                self._spill_flags.add(key)
                self.world.event('spill', container=c.id, why='%s overflowed under the %s port of %s' % (c.id, OUTLETS[slot], self.iid),
                                 spilled_kg=over)

    def post_step(self, dt):
        if self.last is None:
            return
        rt = self.host
        now = self._counters()
        last = self.last
        if not self.taken:                       # the demonstration set-up: its feed is virtual; the water and gas are real
            self._gas_and_water(now, last)
            self.last = now
            return
        # in: the pump drew from the bottles
        for slot, key in (('sample_inlet', 'feed'), ('solvent_inlet', 'solvent')):
            dv = last[key] - now[key]
            if dv <= 0:
                continue
            c = self._at(slot)
            if c is None:
                continue                             # a dry line: air
            parcel = c.take_liquid(dv)
            if key == 'feed' and self.plant:         # the runtime counts this substrate in its cells
                a_rt = dv * self.plant['substrate_concentration_mol_m3'] * S.molar_mass(SUBSTRATE)
                got = parcel.pop(SUBSTRATE, 0.0)
                if got > a_rt:
                    parcel[SUBSTRATE] = got - a_rt   # more than the runtime counted (an open feed lost solvent): passive
                else:
                    self.debt_mol += (a_rt - got) / S.molar_mass(SUBSTRATE)
                self.reconcile_kg += got - a_rt
            _add(self.hold, parcel)
        # out: what the runtime routed to its ports
        v_cells = sum(rt.volumes) if rt.plant else 0.0
        for port, slot in (('product', 'product_out'), ('waste', 'waste_out')):
            old, new = last[port], now[port]
            if new[0] < old[0] - 1e-15:              # the runtime's count was reset (collector.unload)
                old = [0.0, [0.0, 0.0, 0.0]]
            dv = new[0] - old[0]
            if dv <= 1e-18:
                continue
            da, db, dh = (max(0.0, new[1][i] - old[1][i]) for i in range(3))
            da, db = self._pay_debt(da, db)
            parcel = _take(self.hold, dv / v_cells) if v_cells > 0 else {}
            if da > 0:
                parcel[SUBSTRATE] = parcel.get(SUBSTRATE, 0.0) + da * S.molar_mass(SUBSTRATE)
            if db > 0:
                parcel[PRODUCT] = parcel.get(PRODUCT, 0.0) + db * S.molar_mass(PRODUCT)
            if dh > 0:
                self.vented['hydrogen'] = self.vented.get('hydrogen', 0.0) + dh * S.molar_mass('hydrogen')
            self._deliver(slot, parcel)
        self._gas_and_water(now, last)
        self._sync_run()
        self.last = now

    def _sync_run(self):
        """Run records: a run started from the touch screen (no after_invoke of acquisition.start) is found here; valve routes
        and the end follow the runtime."""
        rt = self.host
        run = self.runs[-1] if self.runs and self.runs[-1]['end'] is None else None
        if rt.phase == 'running' and (run is None or run['operation_id'] != rt.operation_id):
            self.after_invoke('acquisition.start', {}, {'status': 'accepted'})
            run = self.runs[-1]
        if run is not None:
            if (rt.inlet, rt.outlet) != tuple(run['routes'][-1][1:]):
                run['routes'].append((self.world.backend.now(), rt.inlet, rt.outlet))
            if rt.phase != 'running':
                run['end'] = {'t': self.world.backend.now(), 'phase': rt.phase, 'fault': rt.fault, 'elapsed_s': rt.elapsed_s}

    def _gas_and_water(self, now, last):
        for key, sid in (('h2_vented', 'hydrogen'), ('o2_vented', 'oxygen')):
            d = now[key] - last[key]
            if d > 0:
                self.vented[sid] = self.vented.get(sid, 0.0) + d * S.molar_mass(sid)
        self.reservoir.masses = {'water': now['water_kg']} if now['water_kg'] > 0 else {}

    def _pay_debt(self, a, b):
        """Substrate / product mol leaving the runtime's cells, less what the bridge owes (substrate it never got)."""
        for i, x in enumerate((a, b)):
            take = min(self.debt_mol, x)
            self.debt_mol -= take
            if i == 0:
                a = x - take
            else:
                b = x - take
        return a, b

    # ---------------------------------------------------------------- evaluator view
    def balance(self):
        """Mass (kg) by where it is now, for the conservation check: the H-Cube's own part (holdup, reservoir, dissolved H2 in
        the runtime's cells and its substrate / product in them, vented, spilled)."""
        rt = self.host
        cells = {'cinnamyl_alcohol': 0.0, 'phenylpropanol': 0.0, 'hydrogen': 0.0}
        if rt.plant:
            cells = {SUBSTRATE: sum(c[0] for c in rt.cells) * S.molar_mass(SUBSTRATE),
                     PRODUCT: sum(c[1] for c in rt.cells) * S.molar_mass(PRODUCT),
                     'hydrogen': sum(c[2] for c in rt.cells) * S.molar_mass('hydrogen')}
        return {'hold_kg': sum(self.hold.values()), 'cells_kg': sum(cells.values()), 'reservoir_kg': rt.water_kg,
                'vented_kg': sum(self.vented.values()), 'spilled_kg': sum(self.spilled.values()), 'cells': cells}

    def truth(self):
        rt = self.host
        return {'taken': self.taken, 'catcart': dict(self.catcart), 'plant': copy.deepcopy(self.plant), 'loads': copy.deepcopy(self.loads),
                'runs': copy.deepcopy(self.runs), 'hold_kg': dict(self.hold), 'vented_kg': dict(self.vented),
                'spilled_kg': dict(self.spilled), 'water_kg': rt.water_kg, 'water_in_kg': self.water_in_kg,
                'reconcile_kg': self.reconcile_kg, 'out_of_service': self.out_of_service, 'phase': rt.phase, 'fault': rt.fault,
                'activity': rt.activity}

    # ---------------------------------------------------------------- task-world set-up (trusted host)
    def set_catcart(self, size='70mm', activity=1.0, catalyst='10 % Pd/C', cid=None):
        """Install another CatCart (task world; size None: none in the clamp): the runtime is rebuilt from the lines as they are."""
        self.catcart = None if size is None else {'id': cid or 'catcart_%s_pd_c_10' % size, 'size': size, 'catalyst': catalyst,
                                                  'activity': float(activity)}
        self.rebuild('CatCart changed', activity=float(activity))

    def set_water(self, kg):
        """Set the reservoir's water (task world): the runtime is rebuilt with that level (its own water.fill)."""
        self.rebuild('task world: reservoir level', water_kg=kg)
        self.water_start_kg = self.host.water_kg


BRIDGES.update({IID: HCubeBridge})
