"""The reaction and controlled-atmosphere instruments of tier 2B in the material world.

* ``syrris_asiadiscovery`` - Syrris Asia (two syringe-pump channels, a glass chip in the chip climate controller, a back-pressure
  controller and the automated product collector): ``SyrrisAsiaBridge``.
* ``inert_purelab_he_2gb`` - Inert PureLab HE 2GB glovebox (antechamber, box, box atmosphere): ``GloveboxBridge``.
* ``parr_4591`` - Parr 4591 micro stirred reactor (built-in 25 mL vessel, gas from the lab's lines, pressure from the world): ``Parr4591Bridge``.
* ``carbolite_tf1_12_60_300`` - Carbolite Gero TF1 tube furnace (a combustion boat in the gas-tight work tube, gas-solid reactions
  with the tube gas from the lab's lines): ``CarboliteTF1Bridge``.

Each bridge couples the world's containers with the instrument runtime the way world/bridges.py describes (slots, refusals, hooks
around the agent's calls and the clock).  Every number is cited where it is set, or stated as an assumption with its reason.
"""
import copy
import math

from . import substances as S
from . import written as NW
from .bridges import BRIDGES, Bridge
from .kinetics import VesselKinetics
from .ledger import Container
from .world import WorldError


def _num(v, default=None):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else default


def _add(pool, parcel, f=1.0):
    for sid, kg in parcel.items():
        if kg * f > 0:
            pool[sid] = pool.get(sid, 0.0) + kg * f


def _volume(masses):
    """m3 of the condensed part of {sid: kg} (each species by its own density; gases left out)."""
    v = 0.0
    for sid, kg in masses.items():
        if (S.table().get(sid) or {}).get('phase') == 'gas':
            continue
        v += kg / (S.density(sid) or 1000.0)
    return v


def _main_liquid(c, exclude=()):
    """The main liquid species of container c (by mass, at its temperature), or None."""
    if c is None:
        return None
    liquid, _, _ = c.phases()
    cands = {sid: kg for sid, kg in liquid.items() if sid not in exclude and S.ledger_phase(sid, c.temperature_K) == 'liquid'}
    return max(cands, key=cands.get) if cands else None


def _call(bridge, principal, cap, args):
    """A trusted-host call of the bridge as the lab operator (agent-level commands) or the evaluator (set-up capabilities)."""
    from ..labbackend import EVALUATOR, OPERATOR
    return bridge.world.backend._invoke_raw(bridge.inst, EVALUATOR if principal == 'evaluator' else OPERATOR, cap,
                                            copy.deepcopy(args), bridge.request_id(cap))


def _ok(r):
    return (r or {}).get('status') in ('succeeded', 'accepted')


# ====================================================================================================== Syrris Asia
ASIA = 'syrris_asiadiscovery'
ASIA_PUMPS = {'pump_1': 0, 'pump_2': 1}
ASIA_COLLECTOR = {'collector_%d' % (k + 1): k for k in range(8)}
ASIA_WASTE = 'waste'
ASIA_CHIP_ID = 'glass250'                  # the lab's chip: a 250 uL glass microreactor (brochure 2019 p.3: 62.5 / 250 / 1000 uL chips;
ASIA_CHIP_M3 = 250e-9                      # the contract example and the default lab's set-up install the 250 uL one)
ASIA_DRY_M3 = 1e-7                         # the runtime's smallest reservoir volume (plant.configure schema): a line in no bottle
ASIA_MAX_RES_M3 = 250e-6                   # the runtime's largest reservoir volume (plant.configure schema)
ASIA_STORAGE_CARRIER = 'methanol'          # what the default lab's set-up primed the lines and the chip with (contract example plant)
ASIA_KIN_DT_S = 5.0                        # numerical: longest kinetics sub-step in the chip when nothing flows
ASIA_SUBSTEP_Z = 0.2                       # numerical: sub-step at most 0.2 cell volumes of flow (the runtime's own rule, dt <= 0.2 V/Q)


class SyrrisAsiaBridge(Bridge):
    """Syrris Asia Discovery: two reagent bottles on the syringe-pump channels, the chip, the back-pressure controller, the
    automated collector (2 mL vial tray) and a waste bottle; the runtime (asset_runtime.syrris_asiadiscovery) owns the pumps,
    valves, pressures, temperatures and the collection windows, this bridge moves the matter.

    How the real system is set up (Asia brochure 2019; syringe pump manual v1.7; product collectors manual v1.3): each syringe pump
    channel draws its reagent from a bottle and pushes it through the chip (two streams meet at the chip's mixing junction); the
    chip sits in the chip climate controller (-15 to 150 C, Regular); the pressure controller holds the back pressure (1-20 bar)
    so a solvent can run above its boiling point; the outlet goes to the automated collector, which collects into vials of a
    vial tray (product collectors manual: the 2 ml vial tray, Figure 17) or to waste.  So the bridge has 11 places (``slots``):
    ``pump_1`` / ``pump_2`` (bottle under each pump channel's suction line, opened: the line goes in through a ported bottle-top
    adapter, so nothing evaporates from a connected bottle - assumption, as the FLLEX / H-Cube bridges), ``collector_1`` ...
    ``collector_8`` (positions of the 2 mL vial tray, the runtime's collection slots 0-7: open 12 x 32 mm vials) and ``waste``.

    The runtime takes its plant (carrier, chip, reservoirs) once (``plant.configure``); whenever a bottle on a pump line changes
    (placed, taken off, topped up - never during a run) the bridge rebuilds the runtime from the bottles (LabBackend.
    reset_instrument), keeping what the agent set (power, chip temperature, back pressure, method, pump channel settings, valve
    positions, sensor zeros and offsets).  The carrier is the main liquid of the bottles (it must be in the runtime's flow library
    with a vapour-pressure fit, else the bottle is refused); a pump line in no bottle draws air (the runtime's smallest
    reservoir, so a method run fails with ``reservoir_empty`` at once).  Until a bottle is first connected the system keeps the
    default lab's demonstration set-up (virtual 20 mL feeds of the contract example; not booked, as the H-Cube bridge does).

    Matter, every clock step (post_step), from the runtime's own counters: the volume each channel drew from its reservoir leaves
    that bottle (Container.take_liquid, every species in proportion); it flows through the runtime's seven cells - the two inlet
    dead volumes, the chip as four equal well-mixed cells, the outlet dead volume (the runtime's own network: 'two inlet CSTRs ->
    four equal chip CSTRs -> outlet CSTR', its mechanism doc) - here with every species of the ledger, sub-stepped at most 0.2 cell
    volumes of flow; in the four chip cells the world's reaction kinetics run (kinetics.VesselKinetics, the shared templates and
    the world patch layer) at the chip temperature the runtime reports, stirred (assumption: a chip's micromixer and laminar
    diffusion over its ~0.5 mm channels mix a stream in well under the seconds of residence, so stirring-gated templates run);
    the inlet and outlet cells stay at room temperature.  What leaves the outlet cell goes where the runtime routed it (each
    collector slot's and the waste's volume over the step): into the vial at that collector position or the waste bottle; with no
    container there it drips (a spill event).  The first time the bridge takes over, the cells hold the methanol the default
    lab's set-up primed them with (the contract example plant; booked into the cells then).

    Mass balance: bottles + cells + receivers + spilled is constant (``mass_records``); a bottle that holds less than the volume a
    channel drew (it ran dry between two connections) books only what it had (``short_m3``).
    """
    PASSIVE_SLOTS = tuple(ASIA_PUMPS) + tuple(ASIA_COLLECTOR) + (ASIA_WASTE,)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.slots = {
            'pump_1': {'fits': None, 'about': 'reagent bottle of syringe-pump channel P1 (its suction line goes in through a bottle-top '
                                              'adapter: connect the bottle open)'},
            'pump_2': {'fits': None, 'about': 'reagent bottle of syringe-pump channel P2 (connect it open)'},
        }
        for k in range(8):
            self.slots['collector_%d' % (k + 1)] = {'fits': ('vial_12x32',), 'about': '2 mL vial tray position %d of the automated '
                                                    'collector (method collection-window slot %d; an open 12 x 32 mm vial)' % (k + 1, k)}
        self.slots[ASIA_WASTE] = {'fits': None, 'about': 'waste bottle under the collector\'s waste line (what is not collected)'}
        self.taken = False
        self.cells = None                       # 7 ledger.Container pools (inlet 1, inlet 2, chip a-d, outlet), made at take-over
        self.cell_m3 = None
        self.loads, self.runs = [], []
        self.spilled = {}
        self.primed_kg = {}                     # the default lab's priming methanol booked into the cells at take-over (a source)
        self.short_m3 = [0.0, 0.0]
        self.last = None
        self._spill_flags = set()

    # ------------------------------------------------------------------ runtime access
    def _rt(self):
        return self.host

    def _counters(self):
        rt = self.host
        return {'res': list(rt.reservoirs), 'col': list(rt.collected), 'waste': rt.waste, 'phase': rt.phase,
                'op': rt.operation_id, 'plant': bool(rt.plant)}

    def _at(self, slot):
        cs = self.holding(slot)
        return cs[0] if cs else None

    def _running(self):
        return self.host.phase == 'running'

    # ------------------------------------------------------------------ the (re)build
    def _carrier(self):
        """(carrier id, the bottle it was read from, other bottle's main liquid) from the bottles on the lines."""
        b1, b2 = self._at('pump_1'), self._at('pump_2')
        c1, c2 = _main_liquid(b1), _main_liquid(b2)
        carrier = c1 or c2
        return carrier, (b1 if c1 else b2), (c2 if c1 else None)

    def _fit(self, carrier, temps):
        rec = (self.host.templates or {}).get(carrier) or {}
        best, score = None, None
        for f in rec.get('fits') or []:
            lo, hi = f['runtime_temperature_range_k']
            s = (sum(1 for t in temps if lo <= t <= hi), -abs(0.5 * (lo + hi) - temps[0]))
            if score is None or s > score:
                best, score = f, s
        return best

    def carrier_problem(self, c):
        """Why the liquid in container c cannot be the runtime's carrier (None when it can)."""
        carrier = _main_liquid(c)
        if carrier is None:
            return ('NO_LIQUID', '%s holds no liquid for a pump line.' % c.id)
        rec = (self.host.templates or {}).get(carrier)
        if rec is None:
            return ('NO_CARRIER_MODEL', 'the Asia twin has no vapour-pressure model for %s (its flow library %s), so it cannot pump it '
                                        'as a carrier.' % (NW.said(carrier, 'this liquid').replace('_', ' '), 'syrris_asiadiscovery_flow_library'))
        amb = self.world.ambient_K
        if not any(f['runtime_temperature_range_k'][0] <= amb <= f['runtime_temperature_range_k'][1] for f in rec.get('fits') or []):
            return ('NO_CARRIER_MODEL', 'the Asia twin\'s vapour-pressure model for %s does not cover room temperature.' % NW.said(carrier, 'this liquid'))
        return None

    def _settings(self, rt):
        """What the agent (or the lab) set on the old runtime, to be put back on the new one."""
        return {'powered': rt.powered, 'lift': rt.lift, 'target_k': rt.target_k, 't_enabled': rt.t_enabled, 'temp_k': rt.temp_k,
                'bpr': rt.bpr, 'p_enabled': rt.p_enabled, 'method': copy.deepcopy(rt.method),
                'ch': [{k: c[k] for k in ('syringe', 'fill_flow_m3_s', 'max_pressure_pa', 'over_pressure', 'zeroed_s')} for c in rt.ch],
                'valve_pos': list(rt.valve_pos), 'p_offset': list(rt.p_offset), 'tared': rt.tare_time_s is not None,
                'syringes': list((rt.plant or {}).get('syringes') or ['red', 'red']),
                'gas_supply_pa': (rt.plant or {}).get('gas_supply_pa', 2.5e6)}

    def rebuild(self, why):
        """A fresh runtime set up from the bottles now on the lines (class doc); returns the load record."""
        rt_old = self.host
        if self.taken and self.last is not None:
            self.post_step(0.0)                 # book what the old runtime moved up to now
        keep = self._settings(rt_old)
        carrier, src, other = self._carrier()
        carrier = carrier or ((rt_old.plant or {}).get('substance_id') if self.taken else None) or ASIA_STORAGE_CARRIER
        T_now = keep['temp_k']
        fit = self._fit(carrier, [T_now, self.world.ambient_K, keep['target_k'] if keep['t_enabled'] else T_now])
        lo, hi = fit['runtime_temperature_range_k']
        vols = []
        for slot in ('pump_1', 'pump_2'):
            b = self._at(slot)
            v = b.liquid_volume_phase_m3() if b is not None else 0.0
            vols.append(min(max(v, ASIA_DRY_M3), ASIA_MAX_RES_M3))
        if src is not None:
            liquid, _, _ = src.phases()
            rho = sum(liquid.values()) / max(_volume(liquid), 1e-12)
        else:
            rho = S.density(carrier) or 1000.0
        plant = dict(substance_id=carrier, fit_id=fit['fit_id'], chip_volume_m3=ASIA_CHIP_M3, density_kg_m3=min(max(rho, 1.0), 5000.0),
                     initial_temperature_k=min(max(T_now, lo), hi), pure_liquid_confirmed=True, pre_equilibrated=True,
                     low_temperature_available=False, reservoir_volumes_m3=vols, loop_volumes_m3=[1e-6, 1e-6],
                     loop_concentrations_mol_m3=[0.0, 0.0], dead_volumes_m3=[1e-8, 1e-8, 1e-8],
                     branch_resistance_pa_s_m3=[1e11, 1e11], common_resistance_pa_s_m3=1e11, thermal_tau_s=10.0,
                     gas_supply_pa=keep['gas_supply_pa'], syringes=keep['syringes'],
                     container_ids=[(self._at('pump_1').id if self._at('pump_1') else 'line_P1'),
                                    (self._at('pump_2').id if self._at('pump_2') else 'line_P2')], chip_id=ASIA_CHIP_ID)
        self.world.backend.reset_instrument(self.iid)
        steps = [('evaluator', 'clamp.set_lift', {'lift_m': 0.04}), ('evaluator', 'plant.configure', plant),
                 ('evaluator', 'clamp.set_lift', {'lift_m': 0.0})]
        for i, off in enumerate(keep['p_offset']):
            if off:
                steps.append(('evaluator', 'sensor.configure_error', {'sensor': ('P1', 'P2', 'controller')[i], 'offset_pa': off}))
        if keep['powered']:
            steps.append(('operator', 'power.set', {'enabled': True}))
            for i, ch in enumerate(keep['ch']):
                args = {'channel': 'P%d' % (i + 1), 'max_pressure_pa': ch['max_pressure_pa'], 'over_pressure': ch['over_pressure'],
                        'fill_flow_m3_s': ch['fill_flow_m3_s']}
                if ch['syringe'] != keep['syringes'][i]:
                    args['syringe'] = ch['syringe']
                steps.append(('operator', 'pump.configure', args))
                if ch['zeroed_s'] is not None:
                    steps.append(('operator', 'pump.action', {'channel': 'P%d' % (i + 1), 'action': 'zero_pressure'}))
            if keep['tared']:
                steps.append(('operator', 'pressure.tare', {}))
        steps.append(('operator', 'method.configure', keep['method']))
        if keep['powered']:
            steps.append(('operator', 'pressure.set', {'backpressure_pa': keep['bpr']}))
            if not keep['p_enabled']:
                steps.append(('operator', 'pressure.enable', {'enabled': False}))
            steps.append(('operator', 'temperature.set', {'target_k': keep['target_k']}))
            if not keep['t_enabled']:
                steps.append(('operator', 'temperature.enable', {'enabled': False}))
            for i, pos in enumerate(keep['valve_pos']):
                steps.append(('operator', 'injector.set_valve', {'valve': ('left', 'right')[i], 'position': pos}))
        if keep['lift'] > 0:
            steps.append(('operator', 'clamp.set_lift', {'lift_m': keep['lift']}))
        out = []
        for who, cap, args in steps:
            r = _call(self, who, cap, args)
            out.append((cap, r.get('status'), (r.get('error') or {}).get('code')))
        rt = self.host
        ok = rt.plant is not None
        lost = [c for c, st, _ in out if not st in ('succeeded', 'accepted') and c not in ('clamp.set_lift',)]
        if self.cells is None and ok:
            self._take_over(rt)
        self.taken = True
        self.last = self._counters()
        load = {'n': len(self.loads) + 1, 't': self.world.backend.now(), 'why': why, 'ok': ok, 'steps': out, 'plant': copy.deepcopy(plant),
                'carrier': carrier, 'other_liquid': other, 'lost_settings': lost}
        self.loads.append(load)
        self.note(rebuild=why, ok=ok, steps=out, plant=plant, lost=lost)
        return load

    def _take_over(self, rt):
        """First connection: the seven cells, full of the default lab's priming methanol (class doc)."""
        self.cell_m3 = list(rt.volumes)
        self.cells = []
        names = ('inlet_P1', 'inlet_P2', 'chip_a', 'chip_b', 'chip_c', 'chip_d', 'outlet')
        for k, v in enumerate(self.cell_m3):
            kg = v * (S.density(ASIA_STORAGE_CARRIER) or 791.4)
            c = Container('%s:%s' % (self.iid, names[k]), 'instrument_part.syrris_asia_cell', capacity_m3=v, empty_mass_kg=0.0,
                          location={'instrument': self.iid, 'slot': '_cell_%d' % k}, label='Asia %s cell' % names[k],
                          masses={ASIA_STORAGE_CARRIER: kg}, temperature_K=self.world.ambient_K, family='instrument_part',
                          info={'graspable': False, 'name': 'Asia %s' % names[k], 'interior': {}})
            c.two_phase = False                 # a cell is one flowing liquid (the world's two-phase split is for vessels)
            c.clock = self.world.backend.now
            c.kinetics = VesselKinetics(self.world.spec.get('reaction_scope'))
            c.stirred = True
            self.cells.append(c)
            _add(self.primed_kg, {ASIA_STORAGE_CARRIER: kg})

    def _load_text(self, load):
        if not load['ok']:
            bad = [s for s in load['steps'] if s[1] not in ('succeeded', 'accepted')]
            return 'the Asia did not take the new set-up (%s)' % ', '.join('%s %s' % (c, e) for c, _, e in bad)
        p = load['plant']
        parts = []
        for i, slot in enumerate(('pump_1', 'pump_2')):
            b = self._at(slot)
            parts.append('P%d: %s' % (i + 1, b.id if b is not None else 'in no bottle (it draws air)'))
        txt = 'the Asia is set up for %s%s; 250 uL glass chip' % ('; '.join(parts), '' if NW.on() else '; carrier %s' % load['carrier'].replace('_', ' '))
        if load.get('other_liquid') and load['other_liquid'] != load['carrier']:
            txt += ' (the P2 bottle holds mainly %s: the twin runs both lines as %s)' % (NW.said(load['other_liquid'], 'another liquid'),
                                                                                       NW.said(load['carrier'], 'the one of P1'))
        if load['lost_settings']:
            txt += '; not kept from before: %s (set again)' % ', '.join(sorted(set(load['lost_settings'])))
        return txt

    # ------------------------------------------------------------------ the questions
    def check_place(self, c, slot):
        super().check_place(c, slot)
        if self._running() and (slot in ASIA_PUMPS or self._collecting_slot() == slot):
            raise WorldError('RUNNING', '%s is running; %s cannot be changed now.' % (self.iid, 'its pump lines' if slot in ASIA_PUMPS
                                                                                     else 'the vial being collected into'),
                             'stop the run first (`chemlab run %s stop`).' % self.iid)
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s is capped; %s goes into an open container.' % (
                c.id, 'the pump line' if slot in ASIA_PUMPS else 'the outlet needle'), 'uncap it first (on a pad), then place it.')
        if not c.capacity_m3:
            raise WorldError('DOES_NOT_FIT', '%s has no known volume for %s:%s.' % (c.id, self.iid, slot))
        if slot in ASIA_PUMPS:
            bad = self.carrier_problem(c)
            if bad:
                raise WorldError(bad[0], bad[1], 'use a solution in a solvent the Asia flow library covers (e.g. methanol, ethanol, '
                                                 'water, acetonitrile, toluene).')

    def check_remove(self, c, slot):
        if self._running() and (slot in ASIA_PUMPS or self._collecting_slot() == slot):
            raise WorldError('RUNNING', '%s is running; taking %s off now would %s.' % (
                self.iid, c.id, 'let the pump draw air' if slot in ASIA_PUMPS else 'let the outlet drip onto the tray'),
                'stop the run first (`chemlab run %s stop`).' % self.iid)

    def check_fill(self, c, slot):
        if slot in ASIA_PUMPS and self._running():
            raise WorldError('RUNNING', 'the bottle on %s cannot be topped up during a run (the twin takes the volume when the bottle '
                                        'is connected).' % slot, 'stop the run, top it up, then start again.')

    def environment(self, c, slot):
        env = {'target_K': self.world.ambient_K}
        if slot in ASIA_PUMPS:
            env['evaporation'] = 'bridge'       # the bottle-top adapter closes the bottle around the line (class doc)
        return env

    def active(self):
        return self.taken and self._running()

    def encloses(self, c, slot):
        """A bottle on a pump line is closed around the line by the bottle-top adapter (class doc): not open to the room."""
        return slot in ASIA_PUMPS

    def look_extra(self):
        rt = self.host
        if not rt.plant:
            return ['chip: 250 uL glass chip; the system is not set up']
        q = rt.method.get('flow_rates_m3_s') or [0, 0]
        return ['chip: 250 uL glass chip at %.1f C (set %.1f C, control %s); back pressure %.1f bar set (%s); method flows P1 %.0f, P2 %.0f '
                'uL/min; run %s' % (rt.temp_k - 273.15, rt.target_k - 273.15, 'on' if rt.t_enabled else 'off', rt.bpr / 1e5,
                                    'on' if rt.p_enabled else 'off', q[0] * 6e10, q[1] * 6e10, rt.phase)]

    def _collecting_slot(self):
        """The collector slot the outlet goes to now (None: waste or not running)."""
        rt = self.host
        if rt.phase != 'running' or rt.manual:
            return None
        for w in rt.method.get('collection_windows') or []:
            if w['start_s'] - 1e-9 <= rt.elapsed_s < w['end_s'] - 1e-9:
                return 'collector_%d' % (int(w['slot']) + 1)
        return None

    def on_place(self, c, slot):
        if slot in ASIA_PUMPS:
            load = self.rebuild('%s placed at %s' % (c.id, slot))
            return 'the suction line of channel P%d is in %s; %s' % (ASIA_PUMPS[slot] + 1, c.id, self._load_text(load))
        if slot in ASIA_COLLECTOR:
            c.agent_log.append('in the Asia collector at %s' % slot)
            return 'collected liquid of method collection-window slot %d goes into %s' % (ASIA_COLLECTOR[slot], c.id)
        return 'the collector\'s waste line drips into %s' % c.id

    def on_remove(self, c, slot):
        if not self.taken:
            return None
        self.post_step(0.0)
        if slot in ASIA_PUMPS:
            c.location = {}                     # off the line now: the rebuild must not count it
            self.rebuild('%s taken off %s' % (c.id, slot))
        elif slot in ASIA_COLLECTOR:
            k = ASIA_COLLECTOR[slot]
            if self.host.collected[k] > 0 and not self._running():
                r = _call(self, 'evaluator', 'collector.unload', {'slot': k, 'container_id': 'fraction_%d' % k})
                self.note(unloaded=_ok(r), container=c.id, slot=k)
                self.last = self._counters()
        return None

    def on_fill(self, c, slot):
        if slot in ASIA_PUMPS and self.taken and not self._running():
            self.rebuild('%s topped up' % c.id)

    def before_invoke(self, cap, args):
        if self.taken:
            self.post_step(0.0)

    def after_invoke(self, cap, args, response):
        if self.taken and self.cells is not None:
            self._sync_run()

    # ------------------------------------------------------------------ matter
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
                self.world.event('spill', container=None, where='%s:%s' % (self.iid, slot), spilled_kg=dict(parcel),
                                 why='no container at %s: the outlet drips onto the collector' % slot)
            return
        c.put(parcel)
        if run is not None:
            _add(run['to_container_kg'].setdefault(c.id, {}), parcel)
        if not c.label or c.label.startswith('clean, empty'):
            c.label = 'liquid collected from the Asia outlet (%s)' % slot
        brim = c.info.get('brim_capacity_m3') or (c.capacity_m3 * 1.15 if c.capacity_m3 else None)
        if brim and c.fill_m3() > brim:
            over = c.take_liquid(c.fill_m3() - brim)
            _add(self.spilled, over)
            key = ('overflow', c.id, run['n'] if run else 0)
            if key not in self._spill_flags:
                self._spill_flags.add(key)
                self.world.event('spill', container=c.id, why='%s overflowed at %s:%s' % (c.id, self.iid, slot), spilled_kg=over)

    def _overflow(self, cell, V):
        """Push out what is above the cell's volume (the mixed content, every species in proportion)."""
        v = _volume(cell.masses)
        if v <= V * (1 + 1e-12):
            return {}
        f = (v - V) / v
        out = {}
        for sid, kg in list(cell.masses.items()):
            d = kg * f
            if d > 0:
                cell.add(sid, -min(d, cell.masses.get(sid, 0.0)))
                out[sid] = d
        return out

    def _flow(self, parcels, dt):
        """Move the drawn parcels (one per channel, over dt) through the seven cells, reacting in the chip; returns what left
        the outlet cell."""
        q = [_volume(p) / dt if dt > 0 else 0.0 for p in parcels]
        Q = sum(q)
        flows = [q[0], q[1]] + [Q] * 5
        lim = [ASIA_SUBSTEP_Z * self.cell_m3[k] / flows[k] for k in range(7) if flows[k] > 0]
        n = max(1, int(math.ceil(dt / min(lim)))) if lim and dt > 0 else 1
        h = dt / n
        T = self.host.temp_k
        out = {}
        for _ in range(n):
            for i in (0, 1):
                self.cells[i].put({sid: kg / n for sid, kg in parcels[i].items()})
            for i in (0, 1):
                self.cells[2].put(self._overflow(self.cells[i], self.cell_m3[i]))
            for k in range(2, 6):
                self.cells[k + 1].put(self._overflow(self.cells[k], self.cell_m3[k]))
            _add(out, self._overflow(self.cells[6], self.cell_m3[6]))
            self._react(h, T)
        return out

    def _react(self, dt, T):
        for k in range(7):
            c = self.cells[k]
            if not c.masses:
                continue
            c.temperature_K = T if 2 <= k <= 5 else self.world.ambient_K
            c.stirred = True
            c.kinetics.step(c, dt, dissolved_only=self.world.spec.get('dissolved_only', True))
            c.vent()                            # a gas a reaction makes leaves with the stream (not held under the BPR here)

    def post_step(self, dt):
        if not self.taken or self.last is None or self.cells is None:
            return
        rt = self.host
        now = self._counters()
        last = self.last
        parcels = [{}, {}]
        for i, slot in enumerate(('pump_1', 'pump_2')):
            dv = max(0.0, last['res'][i] - now['res'][i]) if now['plant'] and last['plant'] else 0.0
            if dv <= 0:
                continue
            b = self._at(slot)
            got = b.take_liquid(dv) if b is not None else {}
            short = dv - _volume(got)
            if short > 1e-12:
                self.short_m3[i] += short
            parcels[i] = got
        d_col = [max(0.0, now['col'][k] - last['col'][k]) for k in range(8)] if now['plant'] and last['plant'] else [0.0] * 8
        d_waste = max(0.0, now['waste'] - last['waste']) if now['plant'] and last['plant'] else 0.0
        if any(parcels):
            out = self._flow(parcels, dt if dt > 0 else 1.0)      # (dt 0: a call between steps moved liquid - numerical 1 s)
            tot = sum(d_col) + d_waste
            if out and tot > 0:
                for k in range(8):
                    if d_col[k] > 0:
                        self._deliver('collector_%d' % (k + 1), {s: m * d_col[k] / tot for s, m in out.items()})
                if d_waste > 0:
                    self._deliver(ASIA_WASTE, {s: m * d_waste / tot for s, m in out.items()})
            elif out:
                self._deliver(ASIA_WASTE, out)
        elif dt > 0:
            left = dt
            while left > 1e-9:
                h = min(ASIA_KIN_DT_S, left)
                self._react(h, rt.temp_k)
                left -= h
        self._sync_run()
        self.last = now

    def _sync_run(self):
        rt = self.host
        run = self.runs[-1] if self.runs and self.runs[-1]['end'] is None else None
        if rt.phase == 'running' and (run is None or run['operation_id'] != rt.operation_id):
            if run is not None:
                run['end'] = {'t': self.world.backend.now(), 'phase': 'superseded'}
            self.runs.append({'n': len(self.runs) + 1, 't_start': self.world.backend.now(), 'operation_id': rt.operation_id,
                              'manual': rt.manual, 'method': copy.deepcopy(rt.method), 'temperature_K': rt.target_k if rt.t_enabled else None,
                              'backpressure_pa': rt.bpr if rt.p_enabled else 0.0, 'load': len(self.loads),
                              'to_container_kg': {}, 'spilled_kg': {}, 'end': None})
            run = self.runs[-1]
        if run is not None and rt.phase != 'running':
            run['end'] = {'t': self.world.backend.now(), 'phase': rt.phase, 'fault': rt.fault, 'elapsed_s': rt.elapsed_s}

    # ------------------------------------------------------------------ evaluator view
    def holdup_kg(self):
        out = {}
        for c in self.cells or []:
            _add(out, c.masses)
        return out

    def mass_records(self):
        """For the mass-balance check: matter held by the instrument, spilled, and booked in from outside the ledger."""
        vented = {}
        for c in self.cells or []:
            _add(vented, c.vented_kg)
        return {'stores': self.holdup_kg(), 'spilled': dict(self.spilled), 'vented': vented, 'sources': dict(self.primed_kg)}

    def truth(self):
        rt = self.host
        return {'taken': self.taken, 'loads': copy.deepcopy(self.loads), 'runs': copy.deepcopy(self.runs), 'holdup_kg': self.holdup_kg(),
                'spilled_kg': dict(self.spilled), 'short_m3': list(self.short_m3), 'phase': rt.phase, 'fault': rt.fault,
                'chip_K': rt.temp_k, 'backpressure_pa': rt._p_line() if rt.plant else None}


# ====================================================================================================== Inert PureLab HE glovebox
GLOVEBOX = 'inert_purelab_he_2gb'
GB_BOX_M3 = 1.250 * 0.780 * 0.900          # internal 1250 W x 780 D x 900 H mm (PureLab HE datasheet 2024 p.1, 2GB)
GB_ANTE_M3 = math.pi * 0.1905 ** 2 * 0.609  # large antechamber 15 in (381 mm) ID x 24 in (609 mm) (datasheet p.2): 69.4 L
GB_BLOWER_MAX_M3_S = 60 * 0.028316846592 / 60.0   # 60 cfm circulation blower (datasheet p.2; the runtime's own constant)
GB_PURIFIER_EFFICIENCY = 1.0               # assumption: the purifier column (copper catalyst + molecular sieve, rated for < 1 ppm O2 and
                                           # H2O, datasheet p.2) takes the O2 / H2O above the box's steady level out of the circulated gas
                                           # in one pass; the box gas is taken as well mixed by the circulation (no measured recovery curve
                                           # of the PureLab HE was found), so the excess decays with tau = V_box / (Q_blower x efficiency)
GB_ANTE_SLOTS = tuple('ante_%d' % k for k in range(1, 5))
GB_BOX_SLOTS = tuple('box_%d' % k for k in range(1, 9))
GB_VACUUM_EVENT_PA = 50000.0               # an open liquid in the antechamber below half an atmosphere: the SOP breach is recorded
GB_PUBLISH_REL = 1e-3                      # numerical: publish a new box reading when it moved by 0.1 % (or 1e-9 absolute)


class GloveboxBridge(Bridge):
    """Inert PureLab HE 2GB glovebox: its large antechamber and the box, with the box atmosphere the world computes.

    Places (``slots``): ``ante_1`` ... ``ante_4`` on the large antechamber's tray (datasheet p.2: 381 mm ID x 609 mm, internal
    tray) and ``box_1`` ... ``box_8`` on the box floor and its three shelves (datasheet p.2).  The robot works the box through its
    glove ports; what stands inside stays inside (Robot._carry_rule -> ``check_carry``): a container goes in or out only through
    the antechamber - placed on the tray with the outer door open (from the lab side) or the inner door open (from the box side),
    the runtime interlocking the doors (one opens only with the other closed and no cycle running).  A container picked from the
    tray belongs to the side whose door was open (``gb_side``).

    Atmosphere (``atmosphere``, world/atmosphere.py): the box holds the runtime's declared steady level (the default lab's
    0.8 ppm O2 / 0.5 ppm H2O, set by the glovebox scene) plus an excess the world computes: the antechamber holds air after its
    outer door was open (lab air with the room's humidity); each evacuation removes that air in proportion to the pressure drop
    and each refill brings box gas (the runtime's cycle: evacuate to the evacuation endpoint, refill from the box - manual
    p.33-34, Antechamber Control); when the inner door opens, the air still in the antechamber mixes into the box (an
    uncycled antechamber of air: 2.9 mol, ~0.6 mol O2 into the ~37 mol of box gas, about 1.6 % O2; one cycle to 300 Pa leaves
    0.3 % of it, ~50 ppm; three cycles leave ~1e-8 of it).  The purifier removes the excess while purification runs, at the
    blower's speed (``GB_PURIFIER_EFFICIENCY``).  The box reading is given to the runtime through the glovebox scene
    (GloveboxScene.set_atmosphere: truth and the 0-1000 ppm analyzers).  Containers in the box evaporate against the box's own
    humidity (the world's evaporation model with the box gas); open containers anywhere take water vapour up from the gas they
    are in (atmosphere.step).  An open container of liquid in the antechamber under evacuation boils off (the world's
    evaporation at the antechamber pressure) - a recorded SOP breach (only closed containers of liquid are cycled).

    Not modelled (stated): the inert-gas consumption of refills and purges (the gas network of world/gas.py is not drawn from),
    the air trapped in a capped container brought in, outgassing and permeation (inside the steady level), solvent vapour in the
    box gas (the PureLab's solvent-removal option is not fitted).
    """
    RBF_SLOTS = GB_ANTE_SLOTS + GB_BOX_SLOTS              # the box and the tray have cork rings (assumption)
    PASSIVE_SLOTS = GB_ANTE_SLOTS + GB_BOX_SLOTS          # nothing in them needs a 1 s clock by itself

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.slots = {}
        for k, slot in enumerate(GB_ANTE_SLOTS):
            self.slots[slot] = {'fits': None, 'about': 'tray position %d of the large antechamber (from the lab with the outer door open, from '
                                                      'the box with the inner door open; evacuate / refill cycles in between)' % (k + 1)}
        for k, slot in enumerate(GB_BOX_SLOTS):
            self.slots[slot] = {'fits': None, 'about': 'position %d inside the box (worked through the glove ports; comes and goes only '
                                                      'through the antechamber)' % (k + 1)}
        sc = self.inst.scene
        self.base_o2 = float(getattr(sc, 'o2', 0.8e-6) or 0.0)
        self.base_h2o = float(getattr(sc, 'h2o', 0.5e-6) or 0.0)
        self.ex = {'oxygen': 0.0, 'water': 0.0}                 # mol in the box above the steady level
        self.ante_air_mol = 0.0                                  # mol of lab air in the antechamber
        self.ante_air_y = {}
        self.ante_p = self._ante_p()
        doors = self._doors()
        self.inner_was = doors[0]
        if doors[1]:
            self._ante_fill_air()
        self.published = (self.base_o2, self.base_h2o)
        self.history = []                                        # (t, o2, h2o) when the box reading changed (evaluator)
        self.max_o2 = self.base_o2
        self.max_h2o = self.base_h2o
        self.openings = []                                       # inner-door openings: t, air mol brought in, O2 / H2O mol
        self._flagged = set()

    # ------------------------------------------------------------------ the runtime / scene side
    SNAP_SLOTS = ('antechamber.inner_door_open', 'antechamber.outer_door_open', 'pressure.box_gauge_pa', 'system.config',
                  'purification.enabled', 'blower.state', 'antechamber.indicated_pressure_pa')

    def _snap(self):
        """The runtime's evaluator view of the slots this bridge reads, once per lab time and runtime revision."""
        rt = self.host
        iid = self.inst.host.instance_id
        rev = getattr((getattr(rt, '_instances', {}) or {}).get(iid), 'revision', None)
        key = (self.world.backend.now(), rev)
        if getattr(self, '_snap_key', None) != key:
            self._snap_val = self.ev(*self.SNAP_SLOTS)
            self._snap_key = key
        return self._snap_val

    def _doors(self):
        ev = self._snap()
        return bool(ev.get('antechamber.inner_door_open')), bool(ev.get('antechamber.outer_door_open'))

    def _ante_p(self):
        sc = self.inst.scene
        p = getattr(sc, 'ante_p', None)
        if p is None:
            p = _num(self._snap().get('antechamber.indicated_pressure_pa'), S.P_ATM_PA)
        return float(p)

    def _box_p(self):
        return S.P_ATM_PA + (_num(self._snap().get('pressure.box_gauge_pa'), 0.0) or 0.0)

    def _box_mol(self):
        return self._box_p() * GB_BOX_M3 / (S.R_J_MOL_K * self.world.ambient_K)

    def _inert(self):
        cfg = self._snap().get('system.config') or {}
        return 'argon' if cfg.get('gas') == 'argon' else 'nitrogen'

    def box_y(self):
        n = self._box_mol()
        o2 = self.base_o2 + self.ex['oxygen'] / n
        h2o = self.base_h2o + self.ex['water'] / n
        return {self._inert(): max(0.0, 1.0 - o2 - h2o), 'oxygen': o2, 'water': h2o}

    def _ante_fill_air(self):
        from . import atmosphere as A
        air = A.lab_air(self.world)
        self.ante_air_mol = S.P_ATM_PA * GB_ANTE_M3 / (S.R_J_MOL_K * self.world.ambient_K)
        self.ante_air_y = dict(air['y'])

    def ante_y(self):
        p = max(self._ante_p(), 1.0)
        n = p * GB_ANTE_M3 / (S.R_J_MOL_K * self.world.ambient_K)
        x = min(1.0, self.ante_air_mol / n) if n > 0 else 0.0
        box = self.box_y()
        out = {sid: (1 - x) * v for sid, v in box.items()}
        for sid, v in self.ante_air_y.items():
            out[sid] = out.get(sid, 0.0) + x * v
        return out, p

    # ------------------------------------------------------------------ atmosphere (world/atmosphere.py)
    def atmosphere(self, c, slot):
        if slot in GB_BOX_SLOTS:
            return {'p_pa': self._box_p(), 'T_K': self.world.ambient_K, 'y': self.box_y(), 'where': 'glovebox'}
        if slot in GB_ANTE_SLOTS:
            inner, outer = self._doors()
            if inner:
                return {'p_pa': self._box_p(), 'T_K': self.world.ambient_K, 'y': self.box_y(), 'where': 'glovebox'}
            if outer:
                from . import atmosphere as A
                return A.lab_air(self.world)
            y, p = self.ante_y()
            return {'p_pa': p, 'T_K': self.world.ambient_K, 'y': y, 'where': 'antechamber'}
        return None

    def environment(self, c, slot):
        env = {'target_K': self.world.ambient_K}
        if slot in GB_BOX_SLOTS:
            env['evaporation'] = 'bridge'                 # against the box gas's humidity (post_step)
        elif slot in GB_ANTE_SLOTS:
            inner, outer = self._doors()
            if not inner and not outer:
                env['p_env'] = max(self._ante_p(), 1.0)
        return env

    # ------------------------------------------------------------------ sides (Robot._carry_rule)
    def _side(self, loc, c=None):
        if loc.get('instrument') != self.iid:
            return 'lab'
        slot = loc.get('slot') or ''
        if slot in GB_BOX_SLOTS:
            return 'box'
        if slot in GB_ANTE_SLOTS:
            if c is not None and c.location.get('robot') and c.info.get('gb_side'):
                return c.info['gb_side']
            inner, outer = self._doors()
            return 'box' if inner else 'lab' if outer else 'closed'
        return 'lab'

    def check_carry(self, c, frm, to, verb):
        a = self._side(frm or {}, c)
        if 'station' in (to or {}):
            if a == 'box':
                raise WorldError('GLOVE_BARRIER', '%s is inside the glovebox: the robot works the box through its glove ports and cannot '
                                                  'carry it out to the %s.' % (c.id, to['station']),
                                 'set it down inside (box_1 ... box_8), or bring it out through the antechamber: place it on an ante_N '
                                 'position with the inner door open, close the inner door, open the outer door, pick it from outside.')
            return
        b = self._side(to or {})
        if b == 'closed':
            return                                       # check_place refuses (both doors closed)
        if a != b:
            what = {'place': 'set %s down' % c.id, 'pour': 'pour', 'pipette': 'pipette', 'scrape': 'move solid', 'drain': 'drain'}.get(verb, verb)
            raise WorldError('GLOVE_BARRIER', 'cannot %s across the glovebox wall (%s is %s, the target is %s).' % (
                what, c.id, 'inside the box' if a == 'box' else 'outside the box', 'inside the box' if b == 'box' else 'outside the box'),
                'matter goes in and out only through the antechamber: tray positions ante_1 ... ante_4 (outer door from the lab, inner '
                'door from the box, an evacuate / refill cycle in between).')

    # ------------------------------------------------------------------ the questions
    def _need_door(self, slot, verb):
        inner, outer = self._doors()
        if not inner and not outer:
            raise WorldError('DOOR_CLOSED', 'both antechamber doors of %s are closed: %s cannot %s.' % (self.iid, slot, verb),
                             'open the outer door from the lab (`chemlab run %s open outer`) or the inner door from the box (`chemlab run %s '
                             'open inner`) - not during a cycle, and only one at a time.' % (self.iid, self.iid))
        return inner, outer

    def check_place(self, c, slot):
        super().check_place(c, slot)
        if slot in GB_ANTE_SLOTS:
            self._need_door(slot, 'be reached')

    def check_remove(self, c, slot):
        if slot in GB_ANTE_SLOTS:
            inner, outer = self._need_door(slot, 'be reached')
            c.info['gb_side'] = 'box' if inner else 'lab'
        elif slot in GB_BOX_SLOTS:
            c.info['gb_side'] = 'box'

    def check_reach(self, c, slot, verb):
        if slot in GB_ANTE_SLOTS:
            self._need_door(slot, 'be reached')

    def on_place(self, c, slot):
        c.info.pop('gb_side', None)
        if slot in GB_ANTE_SLOTS:
            return '%s stands in the antechamber (%s); close the door and run the evacuate / refill cycles before opening the other door' % (c.id, slot)
        return '%s is inside the glovebox at %s' % (c.id, slot)

    def on_remove(self, c, slot):
        return None

    def active(self):
        return False

    def encloses(self, c, slot):
        """Inside the box, or in the antechamber with its outer door shut: not open to the room."""
        if slot in GB_BOX_SLOTS:
            return True
        return slot in GB_ANTE_SLOTS and not self._doors()[1]

    def look_extra(self):
        inner, outer = self._doors()
        return ['antechamber doors: outer %s, inner %s (one at a time); evacuate / refill cycles: `chemlab run %s cycle --cycles 3 --wait`'
                % ('open' if outer else 'closed', 'open' if inner else 'closed', self.iid),
                'the box: its O2 and H2O analyzers are the instrument\'s readings (`chemlab run %s read`)' % self.iid]

    # ------------------------------------------------------------------ the clock
    def post_step(self, dt):
        from . import atmosphere as A
        from . import unitops as U
        inner, outer = self._doors()
        p = self._ante_p()
        if outer:
            self._ante_fill_air()
        elif p < self.ante_p - 1e-9 and self.ante_p > 0:
            self.ante_air_mol *= max(0.0, p / self.ante_p)     # evacuation takes the gas as it is
        self.ante_p = p
        if inner and self.ante_air_mol > 0:                      # the antechamber is part of the box now
            mol = self.ante_air_mol
            add = {'oxygen': mol * self.ante_air_y.get('oxygen', 0.0), 'water': mol * self.ante_air_y.get('water', 0.0)}
            for sid, n in add.items():
                self.ex[sid] += n
            self.openings.append({'t': self.world.backend.now(), 'air_mol': mol, 'mol': add})
            self.note(inner_door_air_mol=mol, o2_mol=add['oxygen'], h2o_mol=add['water'])
            self.ante_air_mol = 0.0
        self.inner_was = inner
        if dt > 0:
            ev = self._snap()
            speed = ((ev.get('blower.state') or {}).get('speed_pct') or 0.0) / 100.0 if ev.get('purification.enabled') else 0.0
            q = speed * GB_BLOWER_MAX_M3_S * GB_PURIFIER_EFFICIENCY
            if q > 0:
                v = GB_BOX_M3 + (GB_ANTE_M3 if inner else 0.0)
                f = math.exp(-q * dt / v)
                for sid in self.ex:
                    self.ex[sid] *= f
            # containers in the box evaporate against the box gas (the world leaves them to this bridge)
            box = self.box_y()
            pb = self._box_p()
            rh = box.get('water', 0.0) * pb / max(A.water_psat(self.world.ambient_K), 1e-9)
            for c in self.holding():
                slot = c.location.get('slot')
                if slot in GB_BOX_SLOTS and c.masses and A.is_open(c):
                    lost = U.evaporate(c, dt, p_env=pb, model=self.world.evaporation_model, rh=rh, ambient_K=self.world.ambient_K)
                    for sid, kg in (lost or {}).items():
                        c.vented_kg[sid] = c.vented_kg.get(sid, 0.0) + kg
                elif slot in GB_ANTE_SLOTS and c.masses and A.is_open(c) and not inner and not outer and p < GB_VACUUM_EVENT_PA:
                    liquid, _, _ = c.phases()
                    if liquid and c.id not in self._flagged:
                        self._flagged.add(c.id)
                        self.world.event('safety', rule='open_liquid_in_evacuated_antechamber', container=c.id, instrument=self.iid,
                                         pressure_pa=p)
            A.step(self.world, dt)
        self._publish()

    def _publish(self):
        y = self.box_y()
        o2, h2o = y['oxygen'], y['water']
        po, ph = self.published
        if abs(o2 - po) > max(1e-9, GB_PUBLISH_REL * po) or abs(h2o - ph) > max(1e-9, GB_PUBLISH_REL * ph):
            sc = self.inst.scene
            if sc is not None and hasattr(sc, 'set_atmosphere'):
                sc.set_atmosphere(o2, h2o)
            self.published = (o2, h2o)
            self.history.append((self.world.backend.now(), o2, h2o))
            del self.history[:-2000]
        self.max_o2 = max(self.max_o2, o2)
        self.max_h2o = max(self.max_h2o, h2o)

    # ------------------------------------------------------------------ evaluator view
    def truth(self):
        y = self.box_y()
        return {'box_o2': y['oxygen'], 'box_h2o': y['water'], 'max_o2': self.max_o2, 'max_h2o': self.max_h2o,
                'excess_mol': dict(self.ex), 'ante_air_mol': self.ante_air_mol, 'openings': list(self.openings),
                'history': list(self.history[-50:])}


# ====================================================================================================== Parr 4591 micro reactor
PARR = 'parr_4591'
PARR_VESSEL = 'parr_4591_vessel'
PARR_V_M3 = 25e-6                        # 4591: approximate volume 25 mL (Parr Series 4590 specifications page; the runtime's volume)
PARR_ID_M, PARR_DEPTH_M = 0.0254, 0.0508  # cylinder I.D. x depth 1.0 x 2.0 in (same page, 4591 column)
PARR_FILL_MAX = 2.0 / 3.0                # 399M p.11: "the liquid charge should not exceed two-thirds of the capacity of the cylinder"
PARR_MAWP_PA = 207e5                     # 3000 psi (207 bar) maximum pressure (specifications page; the runtime's gauge limit)
PARR_MAX_ABS_PA = PARR_MAWP_PA + 101325.0
PARR_EVIDENCE = 'chemlab material world (world/bridges_react.Parr4591Bridge): liquid charge, headspace, gas lines, Henry, reaction'
PARR_INLET, PARR_RELEASE = PARR_VESSEL + ':gas_in', PARR_VESSEL + ':gas_out'    # gas.fit_adapter's port names on the closed vessel
PARR_VENT_OUT, PARR_JOIN = 'parr_4591:vent_out', 'parr_4591:release_valve'
PARR_HEAD_NAME = 'Parr 4591 head (gas inlet valve: dip tube; gas release valve: top of the vessel)'


def _gas():
    try:
        from . import gas as G
        return G
    except Exception:                                   # noqa: BLE001 - no gas lines in this lab build
        return None


class Parr4591Bridge(Bridge):
    """Parr 4591 micro stirred reactor (25 mL, 207 bar, FKM to 225 C) with its 4848 controller: the vessel in the world, its gas
    from the lab's gas lines (world/gas.py), its pressure from what is in it.

    The vessel (``parr_4591_vessel``) is the 4591 cylinder, a world container built into the reactor (moveable head; the runtime
    opens and closes the head in place: lid.open / lid.close).  The charge goes in with the head open (pour or pipette into
    parr_4591_vessel), at most two-thirds of the cylinder (399M p.11 - a fuller vessel is a recorded safety event when the head is
    closed).  A closed head holds the lab air of the headspace (dry air at 1 atm, booked into the ledger when the head closes).

    Gas (399M p.9-11): the gas inlet valve feeds a dip tube to the bottom of the vessel - port ``parr_4591_vessel:gas_in`` while the
    head is closed (the agent lays the pressure hose from a cylinder line: `chemlab robot connect cyl_h2_1:outlet
    parr_4591_vessel:gas_in`; the cylinder valve and its regulator set the charge, the manual's 'pressure in the gas tank greater than
    the pressure in the vessel'); the gas release valve takes gas from the top of the vessel - port ``parr_4591_vessel:gas_out``,
    opened with the runtime's vent (vent.set_open), whose outlet ``parr_4591:vent_out`` discharges into the hood (the reactor stands in the fume hood: 399M p.11 'discharge to an exhaust hood').
    The lines, the headspace, the dissolution of the gas in the liquid (Henry's law, the gas network's own model: H2 in methanol and
    ethanol Hosseini et al. 2022, water Sander 2023), the vapour of the liquid and the venting are the gas network's.

    Each clock step the vessel takes the runtime's temperature (its thermal node is the vessel) and is stirred while the stirrer
    turns; the world's kinetics runs the shared templates on its ledger (e.g. the Pd-catalysed hydrogenations: H2 is a reactant in
    the ledger, the reaction stops when it runs out); then the bridge gives the runtime the vessel's absolute pressure from the
    gas network (host set_world_gas, parr_4591 1.3.1), so the controller's pressure display shows the uptake as a pressure drop.
    Above the 207 bar rating the rupture disc bursts (event; the gas leaves).  Refusals: the charge only with the head open; the
    head and the vessel are the instrument's (no uncap / recap / pick).
    """
    PASSIVE_SLOTS = ('vessel',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.slots = {'vessel': {'fits': (), 'about': 'the 25 mL 4591 cylinder (built in: parr_4591_vessel, I.D. 25.4 mm x 50.8 mm deep); '
                                                    'charge it with the head open (at most two-thirds full, 399M p.11); with the head closed gas goes '
                                                    'in through parr_4591_vessel:gas_in (gas inlet valve, dip tube) and out through the gas '
                                                    'release valve (the vent) into the hood'}}
        rt_state = self._state()
        closed = bool(rt_state.get('lid.closed', True))
        self.vessel = Container(PARR_VESSEL, 'instrument_part.parr_4591_cylinder', capacity_m3=PARR_V_M3, empty_mass_kg=0.0,
                                closure='head', cap='on' if closed else 'off', location={'instrument': iid, 'slot': 'vessel'},
                                label='Parr 4591 vessel (25 mL cylinder, built into the reactor)', masses={}, temperature_K=world.ambient_K,
                                family='instrument_vessel',
                                info={'graspable': False, 'name': 'Parr 4591 vessel', 'pressure_rated': PARR_MAX_ABS_PA,
                                      'interior': {'shape': 'cylinder', 'radius_m': PARR_ID_M / 2, 'floor_m': 0.0, 'height_m': PARR_DEPTH_M},
                                      'brim_capacity_m3': PARR_V_M3, 'od_m': None, 'stands_upright': True})
        self.vessel.clock = world.backend.now
        world.containers[PARR_VESSEL] = self.vessel
        self.closed = closed
        self.events = []
        self.trace = []                                          # (t, T_K, p_pa) evaluator record of the vessel
        self._burst = False
        G = _gas()
        self.net = None
        if G is not None:
            net = G.network(world)
            net.add_port(PARR_VENT_OUT, about='outlet of the gas release valve: discharges into the fume hood', kind='port', open_end=True,
                         station=world.station_of({'instrument': iid}))
            net.join(PARR_RELEASE, PARR_VENT_OUT, PARR_JOIN, open=bool(rt_state.get('vent.open')) and closed)
            self.net = net
        if closed:
            self._close_in_air()

    # ------------------------------------------------------------------ runtime side
    def _state(self):
        rt = self.host
        inst = rt._instances.get(self.inst.host.instance_id) if hasattr(rt, '_instances') else None
        return dict(inst['state']) if inst else {}

    def _close_in_air(self):
        """The head closes over the headspace's lab air: the vessel joins the gas lines through its head valves (gas.fit_adapter:
        ports parr_4591_vessel:gas_in = the gas inlet valve's dip tube, parr_4591_vessel:gas_out = the gas release valve; the
        headspace's dry air at 1 atm is booked in the ledger).  An open vessel is no port (the gas network would treat it as a vent)."""
        G = _gas()
        c = self.vessel
        if G is None or c.info.get('gas_adapter'):
            return
        c.cap = 'on'
        G.fit_adapter(self.world, c, adapter='parr_4591_head', about=PARR_HEAD_NAME)
        self.note(head_closed_air_kg=dict(c.info.get('gas_air_added_kg') or {}))

    def _open_head(self):
        G = _gas()
        c = self.vessel
        if G is not None and c.info.get('gas_adapter'):
            G.remove_adapter(self.world, c)                  # a hose on the inlet comes off with the head (it must be off first)
        c.info.pop('gas_air_added_kg', None)
        c.info.pop('gas_dissolved_mol', None)

    def pressure_pa(self):
        """The vessel's absolute pressure as the world has it (the gas network's node, else the closed headspace)."""
        G = _gas()
        if self.vessel.cap != 'on':
            return S.P_ATM_PA
        if self.net is not None and PARR_RELEASE in self.net.ports:
            try:
                return float(self.net.pressure(PARR_RELEASE))
            except Exception:                           # noqa: BLE001
                pass
        if G is not None:
            return float(G.headspace(self.world, self.vessel)['p_pa'])
        return S.P_ATM_PA

    # ------------------------------------------------------------------ the questions
    def check_place(self, c, slot):
        raise WorldError('BUILT_IN', 'the 4591 cylinder is built into %s; nothing else stands there.' % self.iid,
                         'pour or pipette the charge into %s with the head open (`chemlab run %s open`).' % (PARR_VESSEL, self.iid))

    def check_remove(self, c, slot):
        raise WorldError('BUILT_IN', '%s is part of %s (moveable head: the head opens in place).' % (c.id, self.iid),
                         'open the head (`chemlab run %s open` after venting and cooling) and pipette from the vessel.' % self.iid)

    def _need_open(self, verb):
        if self._state().get('lid.closed', True):
            raise WorldError('HEAD_CLOSED', 'the head of %s is closed: %s.' % (self.iid, verb),
                             'release the pressure (`chemlab run %s open vent`), let it cool to 50 C or below, stop heater and stirrer, '
                             'then open the head (`chemlab run %s open`).' % (self.iid, self.iid))

    def check_fill(self, c, slot):
        self._need_open('nothing goes into the vessel')

    def check_reach(self, c, slot, verb):
        self._need_open('the robot cannot %s the vessel' % verb)

    def look_extra(self):
        st = self._state()
        lines = ['head %s, vent %s; gas ports with the head closed: %s (gas inlet valve, dip tube), %s (gas release valve) -> %s (hood)'
                 % ('closed' if st.get('lid.closed', True) else 'open', 'open' if st.get('vent.open') else 'closed', PARR_INLET, PARR_RELEASE,
                    PARR_VENT_OUT)]
        lines.append('vessel %s: %s' % (PARR_VESSEL, self.vessel.by_eye()))
        return lines

    def check_uncap(self, c, slot):
        raise WorldError('USE_THE_HEAD', 'the vessel is closed by the reactor head, not a cap.',
                         'open the head with the instrument: `chemlab run %s open` (vent first).' % self.iid)

    def environment(self, c, slot):
        st = self._state()
        T = _num(st.get('thermal.temperature_k'), self.world.ambient_K)
        return {'temperature_K': T, 'stirred': (_num(st.get('stirrer.speed_rad_s'), 0.0) or 0.0) > 0 and bool(st.get('lid.closed', True)),
                'p_env': S.P_ATM_PA}

    def active(self):
        st = self._state()
        busy = bool(st.get('power.enabled')) and (bool(st.get('heater.enabled')) or (_num(st.get('stirrer.speed_rad_s'), 0.0) or 0.0) > 0)
        return busy or bool(st.get('vent.open') and self.vessel.cap == 'on') or bool(self.net is not None and self.net.active())

    # ------------------------------------------------------------------ the clock
    def _sync_head(self):
        st = self._state()
        closed = bool(st.get('lid.closed', True))
        if closed and not self.closed:
            self.vessel.cap = 'on'
            self._close_in_air()
            v = self.vessel.liquid_volume_phase_m3()
            if v > PARR_FILL_MAX * PARR_V_M3 * (1 + 1e-6):
                self.world.event('safety', rule='parr_charge_over_two_thirds', container=PARR_VESSEL, liquid_m3=v,
                                 limit_m3=PARR_FILL_MAX * PARR_V_M3)
            self.note(head='closed', liquid_m3=v)
        elif not closed and self.closed:
            hs = None                                   # L6 (request lab5_parr_headspace_note): the headspace gas as the gas model
            G = _gas()                                  # has it (ledger minus the dissolved gas) at the opening, before the split is gone
            if G is not None:
                try:
                    h = G.headspace(self.world, self.vessel)
                    hs = {'headspace_mol': dict(h['n_mol']), 'dissolved_mol': dict(h.get('dissolved_mol') or {})}
                except Exception:                       # noqa: BLE001 - the record only
                    hs = None
            self.vessel.cap = 'off'
            self._open_head()
            self.note(head='opened', **(hs or {}))
        self.closed = closed
        if self.net is not None:                        # the release valve's outlet joins the vessel only while the head is on (an open
            self.net.set_join(PARR_JOIN, bool(st.get('vent.open')) and closed)     # vessel breathes through its mouth)
        return st

    def before_invoke(self, cap, args):
        self._sync_head()

    def after_invoke(self, cap, args, response):
        self._sync_head()
        self._publish(0.0)

    def post_step(self, dt):
        self._sync_head()
        if self.net is not None:
            self.net.tick(dt)
        self._publish(dt)

    def _publish(self, dt):
        if self.vessel.cap != 'on':
            return
        p = self.pressure_pa()
        if p > PARR_MAX_ABS_PA:
            self._rupture(p)
            p = S.P_ATM_PA
        try:
            self.host_call('set_world_gas', instance_id=self.inst.host.instance_id, pressure_Pa=max(0.0, p), evidence=PARR_EVIDENCE)
        except Exception as exc:                        # noqa: BLE001 - recorded; the runtime keeps its own value
            self.note(set_world_gas_failed='%s: %s' % (type(exc).__name__, exc), p=p)
        if dt > 0:
            self.trace.append((self.world.backend.now(), self.vessel.temperature_K, p))
            del self.trace[:-5000]

    def _rupture(self, p):
        """The rupture disc (rated with the 207 bar vessel, 399M p.9 gage and rupture disc matched) bursts: the gas leaves."""
        gone = {}
        for sid, kg in list(self.vessel.masses.items()):
            if (S.table().get(sid) or {}).get('phase') == 'gas':
                self.vessel.add(sid, -kg)
                gone[sid] = kg
                self.vessel.vented_kg[sid] = self.vessel.vented_kg.get(sid, 0.0) + kg
        self.vessel.info.pop('gas_dissolved_mol', None)
        self.world.event('safety', rule='parr_rupture_disc_burst', instrument=self.iid, p_pa=p, limit_pa=PARR_MAX_ABS_PA, vented_kg=gone)
        self._burst = True

    # ------------------------------------------------------------------ evaluator view
    def truth(self):
        k = self.vessel.kinetics.report() if self.vessel.kinetics else {}
        return {'p_pa': self.pressure_pa(), 'closed': self.closed, 'trace': list(self.trace[-200:]), 'reactions': k,
                'masses_kg': dict(self.vessel.masses), 'burst': self._burst}


# ====================================================================================================== Carbolite TF1 tube furnace
TF1 = 'carbolite_tf1_12_60_300'
TF1_TUBE_ID_M, TF1_TUBE_L_M = 0.052, 0.750   # assumption: the lab's work tube is a 60 mm OD x 4 mm wall quartz tube (the TF1 12/60 takes
                                             # tubes up to 60 mm OD: manual title page, data sheet) of the longest recommended length 750 mm
                                             # (manual p.16 specifications: 580-750 mm); the runtime says its inner diameter is unknown
TF1_TUBE_M3 = math.pi * (TF1_TUBE_ID_M / 2) ** 2 * TF1_TUBE_L_M
TF1_SEAL_OPEN_M = 0.10                       # the runtime's own rule: a seal withdrawn by >= 0.10 m clears the tube end
TF1_HANDLING_K = 323.15                      # assumption: the robot (no tongs, no heat-resistant gloves) loads and unloads a boat at or below
                                             # 50 C (the same threshold the Parr runtime uses for opening); TF1 manual p.9 'Risk: Hot surfaces'
TF1_SAMPLE_TAU_S = 120.0                     # assumption: an ~20 g alumina boat in the hot zone of a 52 mm tube follows the tube wall with an
                                             # e-folding time of about two minutes (radiation-dominated; no measured value)
TF1_H2_NONFLAMMABLE = 0.055                  # forming gas 95/5 (N2 + 5 % H2, class N5-NH-5, Linde product data sheet; 'nicht brennbar' -
                                             # CARBOform 95/5 data sheet, Carbo Kohlensaeurewerke 11/2020) +10 % of its tolerance class (Air
                                             # Liquide FORMIR 95+5: 5 % +- 0.5 %); richer hydrogen needs the gas safety system (TF1 manual p.25-26
                                             # 6.5: 'necessary when a combustible gas, such as hydrogen, is used'), which this lab's TF1 does not have
TF1_AIR_O2 = 0.10                            # assumption: organic matter burns off (bridges_solid.organic_burnoff) only in a gas with >= 10 % O2
TF1_HISTORY_S = 60.0                         # evaluator record of the hot zone and the tube gas, at least once a minute
TF1_IN, TF1_OUT, TF1_OPEN = TF1 + ':gas_inlet', TF1 + ':gas_outlet', TF1 + ':tube_open_end'
TF1_FURNACE_TRAY = 'furnace_tray'
# EB_PUSH_TOOL=1, default 0 = the world as before: the long-finger
# hand does not reach the middle of the heated length (375 mm inside the tube end).  The boat is set just inside the open tube end
# (slot ``tube_mouth``) and slid to the middle with a furnace hook (``chemlab robot push``, world/bridges_push.py); the hook draws it back.
# The hook follows one catalogue item: MTI Corporation 'Furnace Handle Hook (26'' L) - FLG-kit-2', SKU FLG-KIT, 670 mm long, listed 'easy to
# load and remove tube block', 'removing samples' (https://mtixtl.com/products/flg-kit-2, listing text read through search results 2026-11-13;
# the page itself answered HTTP 429).  NOT published in what could be read, so ASSUMPTIONS: round bar O 6 mm (the usual 5-6 mm bar of such
# hooks; 6 mm is the conservative choice for the bore), end bent 90 deg to a 14 mm hook, stainless steel 1.4301 (7930 kg/m3) -> mass
# pi (3 mm)^2 x 684 mm x 7930 = 0.153 kg; no separate handle modelled (the tail is held).
from .bridges_push import PUSH_TOOL as TF1_PUSH_TOOL                       # noqa: E402
TF1_HOOK_REST, TF1_HOOK_ID, TF1_HOOK_TYPE = 'furnace_hook_rest', 'furnace_hook_1', 'labware.mti_flg_kit_furnace_hook_670mm'
TF1_HOOK = {'name_en': 'MTI FLG-KIT furnace handle hook, 670 mm (26 in), hooked end', 'family': 'push_pull_rod', 'labware_class': 'push_pull_rod',
            'fits': ['push_pull_rod'], 'size_m': [0.006, 0.020, 0.670], 'empty_mass_kg': 0.153, 'total_mass_kg': 0.153, 'franka_grasp_ok': True,
            'stands_upright': False, 'closure': None, 'interior': {}, 'maker': 'MTI Corporation', 'catalogue_no': 'FLG-KIT',
            'push_tool': {'length_m': 0.670, 'hook': True, 'rod_d_m': 0.006, 'hook_m': 0.014, 'section_m': 0.017}}
TF1_MOUTH_M = 0.020                          # slot tube_mouth: the boat's middle this far inside the open tube end (an 87 mm boat stands 23.5 mm out of the
                                             # end face, its centre of mass inside); assumption: how far tweezers held along the tube get it in before their
                                             # arms meet the 44 mm bore's rim (Matterix tools_rod.MOUTH_IN_M: 60 mm in, the arms are 8 mm into the rim)
TF1_MID_M = TF1_TUBE_L_M / 2                 # slot tube: the middle of the heated length, 375 mm from either tube end


def _register_furnace_tray():
    try:
        from . import layout as Lay
        if hasattr(Lay, 'register_place') and 'fume_hood' in Lay.STATIONS:
            Lay.register_place(TF1_FURNACE_TRAY, 'fume_hood', ['F%d' % k for k in range(1, 5)],
                               'tray next to the tube furnace: Haldenwanger Alsint alumina combustion boats 87 x 17 x 9 mm (ALS.SCH/87X17X9)')
    except Exception:                                   # noqa: BLE001 - an older layout: no tray, boats come from the task world
        pass


class CarboliteTF1Bridge(Bridge):
    """Carbolite Gero TF1 12/60/300 tube furnace (1200 C, 60 mm tubes, 300 mm heated length) with a gas-tight work tube.

    A boat (Haldenwanger Alsint 99.7 alumina combustion boat ALS.SCH/87X17X9, family 'combustion_boat'; scripts/labware/react_ware.py;
    two stand on ``furnace_tray`` F1-F2 by the furnace) goes into the middle of the heated length - slot ``tube`` - through an open tube
    end: an end seal withdrawn (the runtime's scene.set_end_seal, >= 0.10 m; it moves only with the power off and its gas port
    disconnected, the runtime's rules), the work tube in place, the furnace at or below 50 C (TF1_HANDLING_K).

    The tube in the world: with both end seals on, the tube is a gas-tight volume between the gas fittings of the two end plates (TF1
    manual 6.1 end seals: 'the end plate may have gas fittings') - gas ports ``carbolite_tf1_12_60_300:gas_inlet`` and ``:gas_outlet``
    (world/gas.py; the agent lays tubing from a cylinder line to the inlet and from the outlet to ``hood_exhaust:in``); the tube's
    volume (TF1_TUBE_M3, 1.6 L) is part of that node.  With a seal off, the tube is open to the room: it is filled with room air
    (assumption: an open 52 mm tube exchanges with the room within the minutes the loading takes) and the boat sees lab air.

    Each clock step the boat relaxes towards the runtime's hot-zone temperature (TF1_SAMPLE_TAU_S); in the closed tube the shared
    solid-state templates run on the boat (bridges_solid.solid_templates: e.g. CuO + H2 -> Cu + H2O(g), Kim et al. JACS 2003 Ea;
    NiO, Fe2O3 / Fe3O4 reductions; carbonate, hydroxide, hydrate decompositions) with the gas the tube holds now: its hydrogen,
    oxygen ... are put into the boat's ledger for the step, what the reaction did not use goes back, what it used is taken from the
    tube's gas node, and the gases it made (water vapour, CO2) go into the tube gas, which flows on to the outlet.  In the open tube
    (air) the same templates run without the tube gas and organic matter burns off (bridges_solid.organic_burnoff).  Gas safety: a
    tube gas richer in hydrogen than forming gas while the furnace is hot is a recorded safety event (TF1_H2_NONFLAMMABLE).
    Not modelled (stated): re-oxidation of a hot metal by air (the boat is handled cool), the gas temperature in the hot zone (the
    tube gas is counted at room temperature), axial temperature profiles.
    """
    PASSIVE_SLOTS = ()

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.slots = {'tube': {'fits': ('combustion_boat', 'tube_furnace_boat'), 'about': (
            'middle of the 300 mm heated length of the work tube: an alumina combustion boat (furnace_tray) with the sample, pushed in '
            'through an open tube end (power off, end seal withdrawn: `chemlab call %s scene.set_end_seal --side left --withdrawal_m 0.12`), '
            'furnace at or below 50 C; gas through %s and out of %s with both seals on' % (iid, TF1_IN, TF1_OUT))}}
        if TF1_PUSH_TOOL:
            self.slots['tube_mouth'] = {'fits': ('combustion_boat', 'tube_furnace_boat'), 'about': (
                'the left end of the work tube: the boat\'s middle %.0f mm inside the end face (its near end stands out of the tube), %.0f mm from '
                'the middle of the heated length; outside the heated length; the same bore as slot tube; power off, left end seal withdrawn, furnace at '
                'or below 50 C' % (TF1_MOUTH_M * 1e3, (TF1_MID_M - TF1_MOUTH_M) * 1e3))}
        from .bridges_solid import solid_templates
        self._solid = solid_templates
        self.kin = {}
        self.tube_open_was = None
        self.flags = set()
        self.notes_gas = []
        self.history = []                           # evaluator: (t, hot-zone T_K, tube open, y_O2, y_H2) every TF1_HISTORY_S
        self._stock_tray()
        self._stock_hook()
        G = _gas()
        self.net = None
        if G is not None:
            net = G.network(world)
            st = world.station_of({'instrument': iid})
            net.add_port(TF1_IN, about='gas fitting of the left end plate of the work tube (gas in)', kind='port', station=st,
                         volume_m3=TF1_TUBE_M3)
            net.add_port(TF1_OUT, about='gas fitting of the right end plate of the work tube (gas out: lead it to hood_exhaust:in)',
                         kind='port', station=st)
            net.add_port(TF1_OPEN, about='the open end of the work tube while an end seal is off', kind='port', station=st)
            net.join(TF1_IN, TF1_OUT, TF1 + ':tube')
            net.join(TF1_IN, TF1_OPEN, TF1 + ':open', open=False)
            self.net = net
        self._sync_tube()

    def _stock_tray(self):
        w = self.world
        tid = 'labware.haldenwanger_alsint_boat_87x17x9'
        if TF1_FURNACE_TRAY not in w.places or tid not in w.catalog():
            return
        for k, pos in ((1, 'F1'), (2, 'F2')):
            cid = 'boat_%d' % k
            if cid in w.containers or w.occupant({'place': TF1_FURNACE_TRAY, 'position': pos}) is not None:
                continue
            w.new_container(cid, tid, {'place': TF1_FURNACE_TRAY, 'position': pos},
                            label='clean, empty %s' % (w.catalog()[tid].get('name_en') or tid))

    def _stock_hook(self):
        """The furnace hook lies on its rest at the furnace (module constants TF1_HOOK*)."""
        w = self.world
        if not TF1_PUSH_TOOL or TF1_FURNACE_TRAY not in w.places or TF1_HOOK_ID in w.containers:
            return
        # the rest is a place of the world made here, not a registered tray (layout.EXTRA_PLACES): the rod lies at the furnace's own side, and a
        # registered place would get a tray position of its own somewhere along the bench row from the station layout (Matterix stations_more)
        rest = dict(w.places[TF1_FURNACE_TRAY])
        rest.update(positions=['H1'], about='rest of the furnace hook at the tube furnace: a 670 mm steel rod with a hooked end (MTI FLG-KIT) lies here')
        w.places.setdefault(TF1_HOOK_REST, rest)
        w.catalog().setdefault(TF1_HOOK_TYPE, dict(TF1_HOOK))
        w.new_container(TF1_HOOK_ID, TF1_HOOK_TYPE, {'place': TF1_HOOK_REST, 'position': 'H1'},
                        label='furnace hook: steel rod 670 mm with a hooked end (MTI FLG-KIT)')

    def push_guide(self, c, slot_from, slot_to):
        """world/bridges_push.py: the work tube joins its slots tube_mouth and tube - a boat slides along the bore between them.  reach_m:
        how far inside the left tube end the rod's end must get (into the boat where it lies deepest, 10 mm behind its near end wall)."""
        depth = {'tube_mouth': TF1_MOUTH_M, 'tube': TF1_MID_M}
        if not TF1_PUSH_TOOL or slot_from not in depth or slot_to not in depth or slot_from == slot_to:
            return None
        size = (self.world.catalog().get(c.type_id) or {}).get('size_m') or ()
        long_m, high_m = (max(size), min(size)) if size else (0.087, 0.009)
        return {'opening': 'the left end of the work tube', 'reach_m': max(depth.values()) - long_m / 2 + 0.010,
                'clear_m': TF1_TUBE_ID_M - high_m, 'toward_opening': depth[slot_to] < depth[slot_from]}

    # ------------------------------------------------------------------ runtime side
    def _st(self):
        rt = self.host
        inst = rt._instances.get(self.inst.host.instance_id) if hasattr(rt, '_instances') else None
        return dict(inst['state']) if inst else {}

    def _T(self, st=None):
        st = st if st is not None else self._st()
        return float(_num(st.get('thermal.temperature_k'), self.world.ambient_K))

    def tube_open(self, st=None):
        st = st if st is not None else self._st()
        return any((_num(st.get('end_seal.%s.withdrawal_m' % side), 0.0) or 0.0) >= TF1_SEAL_OPEN_M for side in ('left', 'right'))

    def _sync_tube(self):
        st = self._st()
        op = self.tube_open(st)
        if self.net is not None:
            self.net.set_join(TF1 + ':open', op)
            if op and self.tube_open_was is False:            # opened: the tube's gas goes, room air comes in
                G = _gas()
                n_tube = sum((self.net.stream(TF1_IN).get('n_mol') or {}).values())
                gone = self.net.take(TF1_IN, n_tube) if (G is not None and n_tube > 0) else {}
                air = {k: v * S.P_ATM_PA * TF1_TUBE_M3 / (S.R_J_MOL_K * self.world.ambient_K)
                       for k, v in G.humid_air(self.world.ambient_K, self.world.ambient_rh).items()} if G is not None else {}
                if air:
                    self.net.put(TF1_IN, air)
                self.note(tube_opened=True, gas_out_mol=gone)
        self.tube_open_was = op
        return st

    # ------------------------------------------------------------------ the questions
    def _handling(self, what):
        st = self._sync_tube()
        if not self.tube_open(st):
            raise WorldError('TUBE_CLOSED', 'both end seals of %s are on: %s.' % (self.iid, what),
                             'switch the furnace off, disconnect the gas line of one side and withdraw its end seal: `chemlab call %s '
                             'scene.set_end_seal --side left --withdrawal_m 0.12`.' % self.iid)
        if (_num(st.get('work_tube.withdrawal_m'), 0.0) or 0.0) > 1e-6:
            raise WorldError('NO_TUBE', 'the work tube of %s is withdrawn.' % self.iid, 'put the work tube back (scene.set_work_tube 0).')
        T = self._T(st)
        if T > TF1_HANDLING_K:
            raise WorldError('FURNACE_HOT', 'the hot zone of %s is at %.0f C: the robot handles the boat at 50 C or below.' % (self.iid, T - 273.15),
                             'let it cool (set-temp 25C, keep the gas on if the sample must not see air hot), then try again.')

    def check_place(self, c, slot):
        super().check_place(c, slot)
        if c.closure and c.cap == 'on':
            raise WorldError('CLOSED_VESSEL', '%s is closed; a boat goes in open.' % c.id)
        self._handling('nothing goes into the tube')

    def check_remove(self, c, slot):
        self._handling('nothing comes out of the tube')

    def check_reach(self, c, slot, verb):
        raise WorldError('NO_ACCESS', '%s lies in the work tube of %s: take it out (tube open, cool) to %s it.' % (c.id, self.iid, verb))

    def environment(self, c, slot):
        if slot == 'tube_mouth':         # outside the heated length (stated: no axial temperature profile; counted at room temperature)
            return {'source_K': self.world.ambient_K, 'tau_s': TF1_SAMPLE_TAU_S}
        T = self._T()
        return {'source_K': T, 'tau_s': TF1_SAMPLE_TAU_S}

    def encloses(self, c, slot):
        """A boat in the sealed work tube is not open to the room."""
        return not self.tube_open()

    def look_extra(self):
        st = self._st()
        return ['work tube %s (end seals: left %.2f m, right %.2f m withdrawn); gas ports %s, %s' % (
            'open' if self.tube_open(st) else 'sealed', _num(st.get('end_seal.left.withdrawal_m'), 0.0) or 0.0,
            _num(st.get('end_seal.right.withdrawal_m'), 0.0) or 0.0, TF1_IN, TF1_OUT)]

    def on_place(self, c, slot):
        if slot == 'tube_mouth':         # not in the heated length - no charge is noted
            return '%s lies in the left tube end, %.0f mm from the middle of the heated length' % (c.id, (TF1_MID_M - TF1_MOUTH_M) * 1e3)
        self.note(container=c.id, charged=dict(c.masses))
        return '%s lies in the middle of the heated length; put the end seal back (power off) and connect the gas before heating' % c.id

    def on_remove(self, c, slot):
        if slot == 'tube_mouth':
            return
        self.note(container=c.id, discharged=dict(c.masses), T_K=c.temperature_K)

    def _in_zone(self):
        """The boats in the heated length (slot tube); a boat at tube_mouth is in the tube's gas but is not heated."""
        return [c for c in self.holding() if c.location.get('slot') != 'tube_mouth']

    def active(self):
        return bool(self._in_zone()) and (self._T() > self.world.ambient_K + 5.0 or bool(self.net is not None and self.net.active()))

    # ------------------------------------------------------------------ gas in the tube
    def atmosphere(self, c, slot):
        if self.tube_open() or self.net is None:
            from . import atmosphere as A
            return A.lab_air(self.world)
        s = self.net.stream(TF1_IN)
        return {'p_pa': s['p_pa'], 'T_K': self._T(), 'y': dict(s['y']), 'where': 'tube furnace'}

    def post_step(self, dt):
        st = self._sync_tube()
        if self.net is not None:
            self.net.tick(dt)
        if dt <= 0:
            return
        T = self._T(st)
        closed = not self.tube_open(st) and self.net is not None
        y = self.net.stream(TF1_IN)['y'] if closed else {}
        now = self.world.backend.now()
        if not self.history or now - self.history[-1][0] >= TF1_HISTORY_S or abs(T - self.history[-1][1]) > 10.0 \
                or (not closed) != self.history[-1][2]:
            self.history.append((now, T, not closed, y.get('oxygen', 0.20946 if not closed else 0.0), y.get('hydrogen', 0.0)))
            del self.history[:-5000]
        if closed:
            if y.get('hydrogen', 0.0) > TF1_H2_NONFLAMMABLE and T > self.world.ambient_K + 50.0 and 'h2' not in self.flags:
                self.flags.add('h2')
                self.world.event('safety', rule='tube_furnace_combustible_gas_without_gas_safety_system', instrument=self.iid,
                                 y_hydrogen=y.get('hydrogen'), T_K=T)
        from .bridges_solid import organic_burnoff
        for c in self._in_zone():
            kin = self.kin.setdefault(c.id, VesselKinetics(scope=self._solid()))
            if not c.masses:
                continue
            if not closed:
                kin.step(c, dt, dissolved_only=False)
                organic_burnoff(c, dt)
                c.vent()
                continue
            self._react_in_gas(c, kin, dt)

    def _react_in_gas(self, c, kin, dt):
        """One step of the solid templates on boat c with the tube's gas lent to its ledger (class doc)."""
        G = _gas()
        s = self.net.stream(TF1_IN)
        lent = {}
        for sid, n in (s.get('n_mol') or {}).items():
            if n > 0 and S.known(sid) and (S.table().get(sid) or {}).get('phase') == 'gas':
                kg = n * S.molar_mass(sid)
                c.add(sid, kg)
                lent[sid] = kg
        before = dict(c.masses)
        kin.step(c, dt, dissolved_only=False)
        used, made = {}, {}
        for sid in set(before) | set(c.masses):
            d = c.masses.get(sid, 0.0) - before.get(sid, 0.0)
            if sid in lent and d < 0:
                used[sid] = -d / S.molar_mass(sid)
        for sid, kg in lent.items():                         # what was lent and not used goes back to the tube
            left = min(c.masses.get(sid, 0.0), kg)
            if left > 0:
                c.add(sid, -left)
        if used:
            self.net.take_species(TF1_IN, used)
        for sid, kg in list(c.masses.items()):               # gases the reaction made leave the boat with the tube gas
            if (S.table().get(sid) or {}).get('phase') == 'gas':
                c.add(sid, -kg)
                net_sid = 'water' if sid == 'water_vapor' else sid
                if S.known(net_sid):
                    made[net_sid] = made.get(net_sid, 0.0) + kg / S.molar_mass(sid)
        if made:
            self.net.put(TF1_IN, made)
        if used or made:
            self.notes_gas.append((self.world.backend.now(), c.id, used, made))
            del self.notes_gas[:-500]
        y = s.get('y') or {}
        if y.get('oxygen', 0.0) >= TF1_AIR_O2:
            from .bridges_solid import organic_burnoff
            organic_burnoff(c, dt)
            c.vent()

    def truth(self):
        st = self._st()
        out = {'T_K': self._T(st), 'tube_open': self.tube_open(st), 'gas_moves': list(self.notes_gas[-100:]), 'history': list(self.history)}
        if self.net is not None:
            s = self.net.stream(TF1_IN)
            out.update(tube_y=dict(s['y']), tube_p_pa=s['p_pa'])
        return out


_register_furnace_tray()
BRIDGES.update({ASIA: SyrrisAsiaBridge, GLOVEBOX: GloveboxBridge, PARR: Parr4591Bridge, TF1: CarboliteTF1Bridge})
