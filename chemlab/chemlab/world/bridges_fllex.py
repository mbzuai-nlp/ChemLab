"""Syrris Asia FLLEX (flow liquid-liquid extraction module): feed bottles and receivers on the module, the matter moved by the
material world, the hydraulics and the timing by the instrument runtime.

The module has four container positions (``slots``): the organic and the aqueous feed bottle (the suction lines of the two
external pumps) and the receivers of the two outlets (after the back-pressure regulators).  A connected bottle is open (its
own cap off): the line goes in through a ported bottle-top adapter, so nothing evaporates from it while it is connected
(assumption: closed bottle-top line adapters, as Syrris Asia reagent bottles use; an open beaker still evaporates).  A Syrris Asia
input bottle (the FLLEX manual v1.3 p.5 'Only use the labelled input bottles supplied with
the system') connects with its own septum cap on: the cap carries the line fitting (Pressurized Input Store manual v1.2 p.9-10, p.12
4.2.1 step 6; catalog closure 'line_fittings').  Six such bottles (the Input Store's four 250 mL bottles and the two output bottles of
the 250 mL bottle set 2110717) stand clean in the glassware cabinet (G67, G82-G84, G69, G68; labware-6 11-03) of a lab with the FLLEX.

The runtime (``SyrrisAsiaFllexRuntime``) takes one dilute neutral solute per sample, water / 1-octanol only, and has no
unload: a sample stays until the instrument is rebuilt, and the method can only be set before a sample is loaded.  The bridge
works with that:

* load: when all four positions are taken and the agent has set a method (in either order), the bridge rebuilds the runtime
  (``LabBackend.reset_instrument``) and sets it up as the lab does (plant boundary with the receivers' free volume as the
  collection capacities, power as it was, membrane), puts the agent's method back and loads the feeds (``sample.configure``:
  the feed bottles' liquid volumes).  A method belongs to one run (its duration is the run's): to change it after the load,
  disconnect a bottle, set it, connect the bottle again.  The runtime's solute is one library compound found in the feeds
  (its real mass, clipped to the dilute bound), else a 1 ug hydraulic tracer of the library's reference solute (mephenesin):
  the runtime's flows, pressures, phase breakthrough, membrane wetting, feed-empty and collection-full events are used, its
  solute numbers are not (the evaluator reads them as ``product.read``).
* run: every clock step the volumes the runtime pumped out of each feed are taken from the feed bottles into the module's
  100 uL holdup (two well-mixed phase pools, as the runtime's own model), equilibrated (``unitops.partition`` at the aqueous
  pH), and the outlet volumes the runtime routed (separated, organic breakthrough, wetted-membrane leak) leave the pools to
  the receivers (each pool loses the fraction its routed outflow is of the holdup phase volume: a CSTR, mass conserved).
* unload: taking a container out after (or before) a run books the last step and rebuilds the runtime without a sample and
  without a method (pressures released), so the next run's method and bottles can follow.  The holdup stays in the module
  and is pushed into the receivers of the next load by its priming (the prime is drawn from the new feeds).  A wetted
  membrane (``MEMBRANE_WETTING``) stays wetted in the runtime until the agent replaces it (``membrane.replace``, syrris_asiafllex
  1.1.3: flow stopped, pressure released): the bridge never rebuilds a wetted module (that would silently give it a new
  membrane) and holds it out of service only while the membrane is wetted (the module is out of
  service, as the runtime says).

The aqueous pH is a charge balance (Na+, K+, H+ against OH-, HSO4- / SO4--, the carbonate system, carboxylates, strong-acid
anions) over the acids and bases of both phases in the contactor (assumption: what the base neutralizes at the interface counts,
as in a reactive extraction).  CO2 from a bicarbonate wash: it stays dissolved in the contactor, so the bicarbonate / CO2 buffer
sets the pH there (assumption, stated: the module runs liquid-full behind its back-pressure regulators - the runtime's plant -
so the gas is held in solution while the phases are in contact; a wash that makes more CO2 than the aqueous flow can dissolve at
the regulator pressure (CO2 in water ~0.03 mol/L per bar at 25 C: Henry constant 3.3e-4 mol/(m3 Pa), Sander, Atmos.
Chem. Phys. 15, 4399 (2015)) would outgas in a real module and upset the membrane
separation - not modelled).  The CO2 degasses in the open aqueous receiver, after the phases are split; the ledger books no
neutralization products (below), so no CO2 is booked there either.
The ledger books no neutralization product (the shared reaction library has no acid + bicarbonate template for acetic or
sulfuric acid): an acid washed out arrives in the aqueous receiver as itself, next to the bicarbonate.
"""
import copy

from . import kinetics as KIN
from . import substances as S
from . import unitops as U
from .bridges import BRIDGES, Bridge
from .world import WorldError

FEEDS = {'organic_feed': 'org', 'aqueous_feed': 'aq'}
OUTLETS = {'aqueous_out': 'aqueous_outlet', 'organic_out': 'organic_outlet'}
HOLDUP_M3 = 100e-9            # the module's liquid holdup (runtime V = 100 uL; Asia FLLEX 100 uL module)
PLANT_K = (293.15, 303.15)    # the runtime's declared plant temperature domain (plant.configure temperature_k): feeds must be at room temperature
SYRRIS_BOTTLE = 'labware.syrris_asia_bottle_250ml'          # world-text-3: the labelled input bottles
SYRRIS_STOCK = ('syrris_bottle', 'glassware_cabinet', ['G67', 'G82', 'G83', 'G84', 'G69', 'G68'])
# labware-6 11-03: G81 / G85 / G86 are the cabinet's partition / side-wall columns, where the robot's level grip meets the
# cabinet (hand vs cabinet -29.4 mm at G81) -> bottles 1 / 5 / 6 in the free middle slots of the 0.49 m tier's back row (G67 / G69 / G68,
# left empty by the watch-glass move; Isaac syr_slots: G67 / G69 pick + put back OK); bottles 2-4 stay at G82-G84.
TRACER_ID = 'cas_59-47-2'     # mephenesin: the library's reference solute (the contract's sample.configure example)
TRACER_KG = 1e-9              # 1 ug: a hydraulic tracer, far below the runtime's dilute bound
RUNTIME_SOLUTE_MAX_KG = 1e-3  # sample.configure: at most 1 g of solute per phase
DILUTE_MARGIN = 0.95          # stay below the plant's max_dilute_concentration_kg_m3

# ------------------------------------------------------------------ acid / base data for the pH and the partition
KW = 1.0e-14                  # ion product of water, 25 degC (CRC Handbook of Chemistry and Physics, "Ionization constant of water")
H2SO4_PKA2 = 1.99             # HSO4- <-> SO4-- + H+, 25 degC (CRC Handbook, "Dissociation constants of inorganic acids and bases")
H2CO3_PKA = (6.35, 10.33)     # carbonic acid pKa1 (CO2(aq) + H2O), pKa2, 25 degC (CRC Handbook, same table)
STRONG_ACIDS = ('hydrochloric_acid', 'nitric_acid')
# salts and bases: (alkali cations Na+ / K+ per formula unit, what the anion is); every other acid or base by its acid_base / pKa
# in assets/reactions/material_properties.json (substances.acid_base), as unitops.partition reads it.  Round 4: the potassium
# salts (K2CO3 / KHCO3 washes and the Suzuki base, KOH, the halides) count in the charge balance like their sodium twins - they
# used to go through acid_base as neutral one-proton bases (K2CO3 then neutralized half the acid it does)
SALTS = {'sodium_bicarbonate': (1, 'carbonate'), 'sodium_carbonate': (2, 'carbonate'), 'sodium_hydroxide': (1, 'hydroxide'),
         'sodium_chloride': (1, 'strong'), 'sodium_nitrate': (1, 'strong'), 'sodium_sulfate': (2, 'sulfate'),
         'sodium_acetate': (1, 'acetic_acid'),
         'potassium_bicarbonate': (1, 'carbonate'), 'potassium_carbonate': (2, 'carbonate'), 'potassium_hydroxide': (1, 'hydroxide'),
         'potassium_chloride': (1, 'strong'), 'potassium_bromide': (1, 'strong'), 'potassium_iodide': (1, 'strong'),
         'potassium_nitrate': (1, 'strong'), 'potassium_sulfate': (2, 'sulfate')}


def _pool_volume(pool):
    return sum(m / (S.density(s) or 1000.0) for s, m in pool.items())


def aqueous_pH(pools, v_aq_m3):
    """pH of the aqueous phase from a charge balance over the acids and bases of ``pools`` ({sid: kg} dicts), in v_aq_m3 of
    water (module doc).  7.0 when no acid or base is present."""
    v_l = max(v_aq_m3 * 1e3, 1e-9)
    na = strong = s_t = c_t = 0.0
    weak, bases = [], []
    seen = False
    tot = {}
    for pool in pools:
        for sid, kg in pool.items():
            tot[sid] = tot.get(sid, 0.0) + kg
    for sid, kg in tot.items():
        if kg <= 0 or sid == 'water':
            continue
        n = kg / S.molar_mass(sid) / v_l                    # mol/L
        if sid == 'sulfuric_acid':
            s_t += n
        elif sid in STRONG_ACIDS:
            strong += n
        elif sid == 'carbon_dioxide':
            c_t += n
        elif sid in SALTS:
            k, anion = SALTS[sid]
            na += k * n
            if anion == 'carbonate':
                c_t += n
            elif anion == 'strong':
                strong += n
            elif anion == 'sulfate':
                s_t += n
            elif anion != 'hydroxide':                      # a carboxylate: the conjugate base of a weak acid
                kind, pk = S.acid_base(anion)
                if pk is not None:
                    weak.append((n, 10 ** -pk))
        else:
            kind, pk = S.acid_base(sid)
            if kind == 'acid' and pk is not None:
                weak.append((n, 10 ** -pk))
            elif kind == 'base' and pk is not None:
                bases.append((n, 10 ** -pk))
            else:
                continue
        seen = True
    if not seen:
        return 7.0
    ka2 = 10 ** -H2SO4_PKA2
    k1, k2 = 10 ** -H2CO3_PKA[0], 10 ** -H2CO3_PKA[1]
    # total sulfate s_t carries HSO4- (one charge, the first proton is strong) plus its SO4-- share (second charge)

    def excess(pH):
        h = 10 ** -pH
        pos = na + h + sum(b * h / (h + ka) for b, ka in bases)
        neg = (KW / h + strong + s_t * (1 + ka2 / (h + ka2)) + c_t * (k1 * h + 2 * k1 * k2) / (h * h + k1 * h + k1 * k2)
               + sum(a * ka / (h + ka) for a, ka in weak))
        return pos - neg
    lo, hi = -1.0, 15.0
    if excess(lo) <= 0:
        return lo
    if excess(hi) >= 0:
        return hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if excess(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def equilibrate(org, aq):
    """(new organic pool, new aqueous pool, pH): unitops.partition at the charge-balance pH of the aqueous phase."""
    v_aq = sum(m / (S.density(s) or 1000.0) for s, m in aq.items() if s == 'water' or not U.is_organic(s) or U.is_ionic(s))
    pH = aqueous_pH((org, aq), v_aq if v_aq > 0 else _pool_volume(aq))
    new_org, new_aq = U.partition(org, aq, pH)
    return new_org, new_aq, pH


def _draw(c, volume_m3, now):
    """What the pump's suction line takes from feed bottle c (twophase): from a settled two-phase feed the lower layer first
    - the line's inlet lies at the bottom of the bottle (assumption: the FLLEX manual v1.3 p.5 only asks for the labelled input
    bottles supplied with the system and says nothing of the inlet; a suction line on the bottle floor is how feed bottles are
    drawn to the last mL); one phase or a dispersed feed: all of it in proportion."""
    from . import lle as LLE
    if LLE.state(c, now) == 'settled':
        return LLE.take_layer(c, volume_m3, 'lower')
    return c.take_liquid(volume_m3)


def _add(pool, parcel, f=1.0):
    for sid, kg in parcel.items():
        if kg * f > 0:
            pool[sid] = pool.get(sid, 0.0) + kg * f


def _take(pool, f):
    out = {}
    for sid in list(pool):
        kg = pool[sid] * f
        if kg > 0:
            out[sid] = kg
            pool[sid] -= kg
            if pool[sid] <= 1e-18:
                del pool[sid]
    return out


class FllexBridge(Bridge):
    RBF_SLOTS = ('organic_feed', 'aqueous_feed', 'aqueous_out', 'organic_out')      # bottles and flasks stand in rings by the pumps
    slots = {
        'organic_feed': {'fits': None, 'about': 'organic feed bottle (suction line of the external organic pump): a Syrris Asia input '
                                                'bottle (FLLEX manual v1.3 p.5: only the labelled input bottles supplied with the '
                                                'system; syrris_bottle_* in the glassware cabinet), connected with its septum cap on '
                                                '(the line fitting is in the cap); another container connects open'},
        'aqueous_feed': {'fits': None, 'about': 'aqueous feed bottle (suction line of the external aqueous pump): a Syrris Asia input '
                                                'bottle, connected capped (as the organic feed)'},
        'aqueous_out': {'fits': None, 'about': 'receiver of the aqueous outlet (after the aqueous back-pressure regulator)'},
        'organic_out': {'fits': None, 'about': 'receiver of the organic outlet (permeate of the PTFE membrane)'},
    }
    # the manual's advice on the separation window, for `look` and the load notes (no values for a pair)
    SEPARATION_NOTE = (
        'separating (Asia FLLEX manual 5.4, p.24-25): the cross-membrane pressure (cmp) decides it - set too high, it forces water '
        'through the membrane (aqueous breakthrough: water in the organic outlet, the membrane wets), set too low, organic stays in '
        'the aqueous outlet (organic breakthrough); start at an average cmp (the manual: e.g. 250 mbar), watch the outlets and '
        'step it down or up until both run clean, then take the middle of the working range; the cmp available grows with the back '
        'pressure (p.11: 1 bar 0-120, 2 bar 0-220, 3 bar 0-250, 4 bar 0-300, 5 bar 0-350 mbar); too fast a flow also defeats the '
        'membrane (5.6, p.26-27: easy pairs up to about 1 mL/min, difficult ones about 200 uL/min) - this lab\'s set-up takes at '
        'most 250 uL/min per phase and 5 bar back pressure (6 bar gas supply)')
    slots['organic_out'] = dict(slots['organic_out'], about=slots['organic_out']['about'] + '; ' + SEPARATION_NOTE)
    VOLUMES = ['truth.%s_%s_m3' % (place, ph) for place in ('feed', 'holdup', 'aqueous_outlet', 'organic_outlet')
               for ph in ('aqueous', 'organic')]

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.loaded = None                      # the current load (dict) or None
        self.hold = {'aq': {}, 'org': {}}       # what the module's holdup holds, per phase pool (kg per substance)
        self.method = None                      # the agent's last method (args of method.configure)
        self.runs = []                          # evaluator record, one per load
        self._stock_bottles()
        self.out_of_service = None
        self._seq = 0

    # ---------------------------------------------------------------- runtime access
    def _call(self, principal, cap, args):
        from ..labbackend import EVALUATOR, OPERATOR
        self._seq += 1
        p = EVALUATOR if principal == 'evaluator' else OPERATOR
        return self.world.backend._invoke_raw(self.inst, p, cap, copy.deepcopy(args), 'world-fllex-%s-%d' % (cap, self._seq))

    def _example(self, cap):
        return copy.deepcopy((self.inst.contract['capabilities'].get(cap) or {}).get('example_arguments') or {})

    def _rt(self):
        return self.host                        # SyrrisAsiaFllexRuntime (trusted host side; read only here)

    def _phase(self):
        return self.ev('cycle.phase').get('cycle.phase')

    def _running(self):
        return self._phase() == 'running'

    def _volumes(self):
        ev = self.ev(*self.VOLUMES)
        return {k: float(ev.get(k) or 0.0) for k in self.VOLUMES}

    def _wetted(self):
        return bool(self.ev('membrane.wetted').get('membrane.wetted'))

    def rebuild(self, plant_over=None, keep_method=True, why=''):
        """A fresh runtime set up as the lab does, the agent's method put back (see the module doc).  Never for a module whose
        membrane is wetted (syrris_asiafllex 1.1.3: the agent replaces it with ``membrane.replace``; a rebuild would silently give
        it a new one)."""
        if self._wetted():
            self.note(rebuild_refused=why, reason='membrane wetted: replace it first (membrane.replace)')
            return False
        rt = self._rt()
        method = copy.deepcopy(getattr(rt, 'method', None)) if keep_method else None
        powered = bool(self.ev('power.enabled').get('power.enabled'))
        self.world.backend.reset_instrument(self.iid)
        plant = self._example('plant.configure')
        plant['temperature_k'] = min(max(self.world.ambient_K, PLANT_K[0]), PLANT_K[1])
        plant.update(plant_over or {})
        steps = [('evaluator', 'plant.configure', plant)]
        if powered:                             # the rear switch as it was (the panel engine invokes power.set at once)
            steps.append(('operator', 'panel.switch', {'input_id': 'power_switch', 'position': 'on'})
                         if 'panel.switch' in self.inst.contract['capabilities'] else ('operator', 'power.set', {'enabled': True}))
        steps += [('evaluator', 'tray.set_extension', {'extension_m': 0.07}), ('evaluator', 'separator.set_opening', {'opening_m': 0.04}),
                  ('evaluator', 'membrane.configure', self._example('membrane.configure')),
                  ('evaluator', 'separator.set_opening', {'opening_m': 0.0}), ('evaluator', 'tray.set_extension', {'extension_m': 0.0})]
        if method:
            steps.append(('operator', 'method.configure', method))
        out = []
        for who, cap, args in steps:
            r = self._call(who, cap, args)
            out.append((cap, r.get('status'), (r.get('error') or {}).get('code')))
        self.note(rebuild=why, steps=out, method=method)
        return all(s == 'succeeded' for _, s, _ in out)

    # ---------------------------------------------------------------- the questions
    def check_place(self, c, slot):
        if self._running():
            raise WorldError('RUNNING', '%s is running an extraction; its bottles cannot be changed now.' % self.iid,
                             'wait for the end of the run (or `chemlab run %s stop`).' % self.iid)
        if c.closure and c.cap == 'on' and not self.line_cap(c):
            raise WorldError('CAPPED', '%s is capped; the %s line goes into an open container.' % (c.id, slot.replace('_', ' ')),
                             'uncap it first (it must stand: on a pad), then place it.')
        if not c.capacity_m3:
            raise WorldError('DOES_NOT_FIT', '%s has no known volume for a line of %s.' % (c.id, self.iid))
        if slot in FEEDS and c.masses and c.temperature_K > PLANT_K[1] + 1e-6:
            raise WorldError('TOO_WARM', '%s is at %.0f degC; %s works with feeds at room temperature (20-30 degC).' % (
                c.id, c.temperature_K - 273.15, self.iid), 'let it cool to room temperature first.')

    def line_cap(self, c):
        """True when the cap of c carries a fluidic line fitting (a Syrris Asia bottle cap): it connects with the cap on."""
        cl = (self.world.catalog().get(c.type_id) or {}).get('closure')
        return isinstance(cl, dict) and int(cl.get('line_fittings') or 0) > 0

    def _stock_bottles(self):
        """world-text-3: the clean, capped Syrris bottles in the glassware cabinet (module doc)."""
        w = self.world
        prefix, place, positions = SYRRIS_STOCK
        if SYRRIS_BOTTLE not in w.catalog() or place not in w.places:
            return
        name = w.catalog()[SYRRIS_BOTTLE].get('name_en') or SYRRIS_BOTTLE
        for k, pos in enumerate(positions, 1):
            cid = '%s_%d' % (prefix, k)
            if cid in w.containers or pos not in w.places[place]['positions'] or w.occupant({'place': place, 'position': pos}) is not None:
                continue
            w.new_container(cid, SYRRIS_BOTTLE, {'place': place, 'position': pos}, label='clean, empty %s' % name)

    def check_remove(self, c, slot):
        if self._running():
            raise WorldError('RUNNING', '%s is running an extraction; disconnecting %s now would let its pump run dry or spill its '
                                        'outlet.' % (self.iid, c.id), 'wait for the end of the run (or `chemlab run %s stop`).' % self.iid)

    def environment(self, c, slot):
        env = {'target_K': self.world.ambient_K}
        if c.closure:
            env['evaporation'] = 'bridge'       # closed by the ported bottle-top line adapter (module doc)
        return env

    def active(self):
        return self.loaded is not None

    def on_place(self, c, slot):
        if self.loaded is None and self.out_of_service is None and self.ev('sample.configured').get('sample.configured'):
            self.rebuild(keep_method=False, why='the lab\'s demonstration sample was disconnected')
        return self._try_load()

    def on_remove(self, c, slot):
        if self.loaded is not None:
            self.post_step(0.0)
            self._end_load('%s taken out' % c.id)
        c.location = {}

    def on_fill(self, c, slot):
        if self.loaded is None:
            self.note(after_fill=self._try_load())

    def after_invoke(self, cap, args, response):
        if cap == 'membrane.replace' and response.get('status') == 'succeeded' and not self._wetted():
            # syrris_asiafllex 1.1.3 : the agent put in a new membrane - the module is in service again; a load
            # that ended while the membrane was wetted left the old sample in the runtime: unload it now
            was = self.out_of_service
            self.out_of_service = None
            self.note(membrane_replaced=True, was_out_of_service=was)
            if self.loaded is None and self.ev('sample.configured').get('sample.configured'):
                self.rebuild(keep_method=False, why='membrane replaced after the load ended')
            return
        if cap == 'method.configure' and response.get('status') == 'succeeded':
            self.method = copy.deepcopy(args)
            if self.loaded is None:
                msg = self._try_load()
                self.note(after_method=msg)

    # ---------------------------------------------------------------- load / unload
    def _at(self, slot):
        cs = self.holding(slot)
        return cs[0] if cs else None

    def _runtime_solute(self, feeds, vols, plant):
        """(substance_id, aqueous kg, organic kg, what): a library solute found in the feeds, else the hydraulic tracer."""
        lib = getattr(self._rt(), 'templates', {}) or {}
        best = None
        for ph, c in feeds.items():
            liquid, _, _ = c.phases()
            for sid, kg in liquid.items():
                cas = (S.table().get(sid) or {}).get('cas')
                if cas and ('cas_' + cas) in lib and (best is None or kg > best[2]):
                    best = (sid, 'cas_' + cas, kg)
        if best is None:
            return TRACER_ID, TRACER_KG, 0.0, 'hydraulic tracer (no feed species is in the partition library)'
        sid, lib_id = best[0], best[1]
        cap = plant['max_dilute_concentration_kg_m3'] * DILUTE_MARGIN
        kg = {}
        for ph, c in feeds.items():
            liquid, _, _ = c.phases()
            kg[ph] = min(liquid.get(sid, 0.0), cap * vols[ph], RUNTIME_SOLUTE_MAX_KG)
        if kg['aq'] + kg['org'] <= 0:
            return TRACER_ID, TRACER_KG, 0.0, 'hydraulic tracer'
        return lib_id, kg['aq'], kg['org'], '%s (feed species %s, clipped to the dilute bound)' % (lib_id, sid)

    def _try_load(self):
        """Load the feeds when everything is there (module doc); returns the note for the agent."""
        if self.loaded is not None:
            return 'the module is loaded (run %d); start it with `chemlab run %s start`' % (self.loaded['run'], self.iid)
        if self.out_of_service:
            if self._wetted():
                return ('%s is out of service (%s): `chemlab call %s membrane.replace` with the flow stopped and the pressure released'
                        % (self.iid, self.out_of_service, self.iid))
            self.out_of_service = None                  # replaced meanwhile (out of service only while the membrane is wetted)
        have = {s: self._at(s) for s in self.slots}
        missing = [s.replace('_', ' ') for s, c in have.items() if c is None]
        if missing:
            return 'connected; still to connect: %s' % ', '.join(missing)
        rt = self._rt()
        if not self.ev('method.configured').get('method.configured'):
            return ('feeds and receivers are connected; set the method (`chemlab run %s method aqueous=... organic=... bpr=... '
                    'cmp=... time=... timeout=...`) and the module loads them; %s' % (self.iid, self.SEPARATION_NOTE))
        feeds = {FEEDS[s]: have[s] for s in FEEDS}
        q = {'aq': float(rt.method['aqueous_flow_m3_s']), 'org': float(rt.method['organic_flow_m3_s'])}
        prime = {ph: HOLDUP_M3 * q[ph] / (q['aq'] + q['org']) for ph in q}
        for ph, c in feeds.items():
            if c.liquid_volume_phase_m3() < prime[ph] + 1e-9:
                return '%s has too little liquid to prime the module (it needs more than %.2f mL)' % (c.id, (prime[ph] + 1e-9) * 1e6)
        recv = {s: have[s] for s in OUTLETS}
        room = {s: max(1e-9, min(0.1, c.capacity_m3 - c.fill_m3())) for s, c in recv.items()}
        over = {'aqueous_collection_capacity_m3': room['aqueous_out'], 'organic_collection_capacity_m3': room['organic_out']}
        plant = dict(self._example('plant.configure'), **over)
        if not self.rebuild(over, why='load'):
            return 'the module did not take the set-up (see the evaluator notes)'
        # the feeds as the runtime gets them: what is left after the prime (the 100 uL it fills from them)
        vols = {ph: feeds[ph].liquid_volume_phase_m3() - prime[ph] for ph in feeds}
        sub, kg_aq, kg_org, what = self._runtime_solute(feeds, vols, plant)
        n = len(self.runs) + 1
        args = {'sample_id': 'fllex-load-%d' % n, 'substance_id': sub, 'aqueous_feed_volume_m3': max(vols['aq'], 1e-9),
                'organic_feed_volume_m3': max(vols['org'], 1e-9), 'aqueous_solute_mass_kg': kg_aq, 'organic_solute_mass_kg': kg_org,
                'neutral_dilute_stable_solute_confirmed': True}
        r = self._call('evaluator', 'sample.configure', args)
        if r.get('status') != 'succeeded':
            self.note(load_refused=(r.get('error') or {}).get('code'), args=args)
            return 'the module did not take the feeds (%s)' % ((r.get('error') or {}).get('code'))
        # the prime: the new feeds push the old holdup into the new receivers and fill the 100 uL
        old = {'aqueous_out': self.hold['aq'], 'organic_out': self.hold['org']}
        for s, pool in old.items():
            if pool:
                self._deliver(recv[s], pool)
        parcels = {ph: _draw(feeds[ph], prime[ph], self.world.backend.now()) for ph in feeds}
        org, aq, pH = equilibrate(parcels['org'], parcels['aq'])
        self.hold = {'org': org, 'aq': aq}
        run = {'run': n, 't_load': self.world.backend.now(), 'feeds': {s: have[s].id for s in FEEDS},
               'receivers': {s: have[s].id for s in OUTLETS}, 'method': copy.deepcopy(self._rt().method), 'runtime_solute': what,
               'feed_volume_m3': dict(vols), 'prime_m3': dict(prime), 'pumped_m3': {'aq': 0.0, 'org': 0.0},
               'to_receiver_kg': {s: {} for s in OUTLETS}, 'pH': [pH, pH], 'pH_last': pH, 'end': None}
        self.runs.append(run)
        self.loaded = dict(run=n, last=self._volumes(), feeds=feeds, receivers=recv, record=run)
        for s, c in recv.items():
            c.agent_log.append('receiver of the %s of %s (run %d)' % (OUTLETS[s].replace('_', ' '), self.iid, n))
        return ('the module is loaded (run %d): organic feed %s %.2f mL, aqueous feed %s %.2f mL; start it with `chemlab run %s start`'
                % (n, feeds['org'].id, vols['org'] * 1e6, feeds['aq'].id, vols['aq'] * 1e6, self.iid))

    def _end_load(self, why):
        L = self.loaded
        if L is None:
            return
        L['record']['end'] = {'t': self.world.backend.now(), 'why': why, 'phase': self._phase(),
                              'fault': self.ev('cycle.fault').get('cycle.fault'), 'holdup_kg': copy.deepcopy(self.hold)}
        self.loaded = None
        if self.ev('membrane.wetted').get('membrane.wetted'):
            self.out_of_service = 'its PTFE membrane is wetted by the aqueous phase (MEMBRANE_WETTING); the membrane must be replaced'
            self.note(out_of_service=self.out_of_service)
            return
        self.rebuild(keep_method=False, why='unload: %s' % why)

    # ---------------------------------------------------------------- matter
    def _deliver(self, c, parcel):
        """Put a parcel from the module into receiver c (dissolved solids stay dissolved: they arrive in solution)."""
        c.put(parcel)
        diss = c.info.setdefault('dissolved', set())
        for sid in parcel:
            if S.ledger_phase(sid, c.temperature_K) == 'solid':
                diss.add(sid)
        c.info['mixed_until'] = max(c.info.get('mixed_until', -1.0), self.world.backend.now() + 30.0)
        if not c.label or c.label.startswith('clean, empty'):
            c.label = 'liquid collected from an outlet of %s' % self.iid

    def post_step(self, dt):
        L = self.loaded
        if L is None:
            return
        now = self._volumes()
        last = L['last']
        d = {k: max(0.0, (now[k] - last[k]) if 'outlet' in k else (last[k] - now[k])) for k in now}
        L['last'] = now
        fa, fo = d['truth.feed_aqueous_m3'], d['truth.feed_organic_m3']
        outs = {('aq', 'aqueous_out'): d['truth.aqueous_outlet_aqueous_m3'], ('org', 'aqueous_out'): d['truth.aqueous_outlet_organic_m3'],
                ('aq', 'organic_out'): d['truth.organic_outlet_aqueous_m3'], ('org', 'organic_out'): d['truth.organic_outlet_organic_m3']}
        if fa <= 0 and fo <= 0 and not any(v > 0 for v in outs.values()):
            return
        rec = L['record']
        if fa > 0:
            _add(self.hold['aq'], _draw(L['feeds']['aq'], fa, self.world.backend.now()))
            rec['pumped_m3']['aq'] += fa
        if fo > 0:
            _add(self.hold['org'], _draw(L['feeds']['org'], fo, self.world.backend.now()))
            rec['pumped_m3']['org'] += fo
        org, aq, pH = equilibrate(self.hold['org'], self.hold['aq'])
        # alkaline ester hydrolysis in the well-mixed holdup over this step
        # (kinetics.hydrolyse_pools: the products go to the aqueous pool, the next partition moves them)
        org, aq, ext = KIN.hydrolyse_pools(org, aq, self.world.ambient_K, dt)
        if ext:
            acc = rec.setdefault('hydrolysis_mol', {})
            for rid, x in ext.items():
                acc[rid] = acc.get(rid, 0.0) + x
        self.hold = {'org': org, 'aq': aq}
        rec['pH'] = [min(rec['pH'][0], pH), max(rec['pH'][1], pH)]
        rec['pH_last'] = pH
        v_hold = {'aq': now['truth.holdup_aqueous_m3'], 'org': now['truth.holdup_organic_m3']}
        for ph in ('aq', 'org'):
            tot = sum(v for (p, _), v in outs.items() if p == ph)
            if tot <= 0 or not self.hold[ph]:
                continue
            gone = _take(self.hold[ph], tot / (max(v_hold[ph], 1e-12) + tot))
            for (p, s), v in outs.items():
                if p != ph or v <= 0:
                    continue
                part = {sid: kg * v / tot for sid, kg in gone.items()}
                self._deliver(L['receivers'][s], part)
                acc = rec['to_receiver_kg'][s]
                for sid, kg in part.items():
                    acc[sid] = acc.get(sid, 0.0) + kg

    # ---------------------------------------------------------------- evaluator view
    def truth(self):
        return {'runs': copy.deepcopy(self.runs), 'holdup_kg': copy.deepcopy(self.hold), 'loaded': self.loaded['run'] if self.loaded else None,
                'out_of_service': self.out_of_service}


BRIDGES.update({'syrris_asiafllex': FllexBridge})
