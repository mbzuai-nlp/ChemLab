"""Sample-preparation instruments in the material world: the Eppendorf 5910 Ri centrifuge, the
BINDER FD 56 drying oven, the Elma Elmasonic S 60 H ultrasonic bath, the IKA KS 4000 i control incubated orbital shaker and
the Genevac miVac Duo centrifugal concentrator.  Each bridge takes containers from the robot into slots the manual describes,
lets the instrument's runtime run its own process (lid, rotor, heater, fan, pump, timer) and applies to the ledger what that
process does to the matter (settling, drying, warming, agitation, evaporation).  The runtimes are not changed; where a
runtime cannot represent the loading (the miVac runtime has only a microplate rotor, the KS 4000 one load per slot) the bridge
says so in its notes and in the module doc.

Manuals (local copies under Chemistry-Sim/references/manuals/<id>/, never published; printed page numbers):
* Eppendorf "Centrifuge 5910 Ri Operating manual" 5943 900 029-02/052023 ("5910 manual");
* BINDER "BD / BF / ED / FD / FED (E3.1)" operating manual 7001-0292, 07/2025 ("FD manual") and the instrument model of the
  FD 56 runtime (assets/expansion_batch05/t4_measure/binder_fd056/instrument_model.json, its documented / engineering values);
* Elma "Elmasonic S operating instructions" BA_Elmasonic S_EN 03.2018 ("Elma manual");
* IKA "KS 4000 i control / ic control" operating instructions 02/2022 ("KS manual");
* Genevac "miVac Modular Concentrator User Manual" 04-5057 ("miVac manual", line numbers of the text copy where the PDF has no
  printed page numbers) and its spare-parts list.

Eppendorf 5910 Ri (``Centrifuge5910RiBridge``)
  Slots bucket_1 ... bucket_4: the four universal buckets of the swing-bucket rotor S-4xUniversal (the runtime's
  ``large_capacity`` configuration; its panel calls it S-4x Universal-Large) with the universal adapters 5910 751.001 (50 mL
  conical tubes) and 5910 752.008 (15 mL conical tubes): both at the maximum radius 19.1 cm, 4 500 rpm, 4 324 x g (5910 manual
  p.97-98).  One tube per bucket here (the adapters take 7 x 50 mL or 17 x 15 mL, p.97-98: simplification).  bucket_1 is
  opposite bucket_2, bucket_3 opposite bucket_4 (the runtime's slot geometry).
  Rules: the lid open at least 60 deg to put a tube in or take it out (the runtime's own loading rule), the rotor still (the lid
  is locked while it turns), only conical 15 / 50 mL tubes, capped (the buckets carry aerosol-tight caps, p.97; an open tube
  would wet the bucket); the swing-bucket rotor must be the one installed.  Placing a tube loads it into the runtime with its
  gross mass (``register_sample`` + ``sample.load``), taking it out unloads it, so the runtime's own imbalance check (alarm and
  IMBALANCE refusal at the start) and its two-tube minimum act on what really stands in the buckets: tubes opposite each other
  must be of the same weight (p.29, p.31-33: "Load opposite buckets with the same weight", "we recommend balancing with a
  balance").  The default lab's synthetic demonstration samples (tube_a, tube_b, tube_c) are retired from the runtime when the
  first world tube goes into a bucket - no tube of the world stands for them (labs without world tubes, e.g. the level-1 tasks,
  keep them).  A run the runtime starts while the world's own loading is out of balance
  (a tube the agent unloaded from the runtime but left in its bucket) is a safety event.
  Process: sedimentation of the free size classes of a container's undissolved solid (world/particles.py: Stokes velocity
  v = (rho_p - rho_f) a d^2 / (18 mu)).  In the swing bucket the tube lies along the radius, so the liquid column of height H
  (particles.liquid_height) spans r_min = r_max - H ... r_max = 19.1 cm; a particle crosses it in t = ln(r_max / r_min) /
  (omega^2 (rho_p - rho_f) d^2 / (18 mu)) - the k-factor relation of rotor manufacturers (k = ln(r_max / r_min) / omega^2 x
  10^13 / 3600; Beckman Coulter, "Rotors and tubes for preparative ultracentrifuges", k-factor definition).  The same clearing
  time under gravity needs H / v_g, so one second of spin is worth RCF_lm = omega^2 (r_max - r_min) / (g ln(r_max / r_min))
  seconds of standing (the log-mean RCF): the bridge advances the container's settling clock (particles.suspended_share: the
  still time since ``mixed_until`` / ``settle_from``) by RCF_lm per second of spin, so every class clears exactly when the
  k-factor says and a pour or pipetting afterwards takes the world's own decanting route.  Crystals (the one-class default of
  particles.py) settle within the world's 30 s anyway; the classes that matter are fine ones such as palladium black (sub-micron
  to a few micron: days under gravity, seconds to minutes at 4 000 x g).  A spinning tube also stops being "freshly mixed".
  The chamber temperature (runtime display.temperature_k, refrigerated) is what the tube relaxes to in air.
  Not modelled: emulsion breaking / liquid-liquid phase separation (the ledger has one liquid phase), hindered settling and
  Brownian motion (stated in particles.py), pellet compaction beyond the world's decanting rule.

BINDER FD 56 (``FD56Bridge``)
  Slots rack_<level>_<position>: the chrome racks the runtime has (racks.levels, levels 1-4; the default lab has 2, FD manual
  data: 2 standard, max. 4) x front_left / front_right / rear_left / rear_right (the runtime's sample positions).  Door open
  (>= DOOR_OPEN_RAD) to put in or take out (the runtime stops heating and fan while the door is open, FD manual: documented in
  the instrument model).  Containers dry at the chamber air temperature (runtime truth.process air_k) at ambient pressure:
  heat transfer h A with the runtime's engineering coefficients (sample_h_fan_w_m2k 22 / sample_h_nofan_w_m2k 8 W/(m2 K)) and
  evaporation by the world's model with the forced-convection gas-film coefficient (evap_mass_transfer_fan_m_s 0.012 /
  _nofan_m_s 0.004 m/s, a Lewis-analogy value of the runtime: h / (rho c_p) = 22 / (1.2 x 1006) = 0.018 m/s with radiation
  included in h) instead of still air's 0.005 m/s.  The water vapour of the room air (unitops.AMBIENT_RH) is what the heated air
  carries, so water dries against the room's absolute humidity.
  Manual rules (FD manual p.12-13 "Requirements for the chamber load"): no flammable solvent (an air-solvent mixture must not
  form; the chambers have no explosion protection), no acids or halides (corrosion) -> safety events
  ``flammable_solvent_in_drying_oven`` (a container whose contents hold more than FLAMMABLE_MIN_KG of a GHS H224 / H225 / H226
  liquid) and ``corrosive_load_in_drying_oven`` (an open container whose contents are >= 5 % of acid storage class, the world's
  hood threshold).  The runtime's own sample model (sample.place) is not used: the ledger is the truth.

Elma Elmasonic S 60 H (``ElmaS60HBridge``)
  Slots basket_1 ... basket_4: vessels standing in the stainless-steel basket (Elma manual p.19: items never directly on the
  tank floor, always in the basket; S 60 H basket inner 255 x 115 x 75 mm, tank 300 x 151 x 150 mm, 5.75 L, working volume
  4.3 L, p.28; 550 W of which ultrasound 150 W effective, heating 400 W, 37 kHz, p.29).  A vessel fits when it is at most 115 mm
  across and the vessels together cover at most BASKET_FILL of the basket floor.  The cover must be lifted to put a vessel in
  (runtime cover.lift_m).  A vessel in the basket exchanges heat with the bath (runtime thermal.temperature_k: the bath heater
  and the ultrasound heat it - "ultrasonic energy heats up the liquid", p.31) through its immersed wall: U = 300 W/(m2 K) still
  (natural convection both sides, Incropera Table 1.1 range, as bridges_rv10.H_STILL) or 1000 W/(m2 K) under ultrasound
  (assumption: acoustic streaming is forced convection of the bath water, same table) times the wetted wall (immersion depth =
  bath level - basket floor; level from the runtime's bath volume over the tank floor 300 x 151 mm, basket floor 75 mm above the
  tank floor: 150 mm tank depth less the 75 mm basket depth, assumption).  While the ultrasound runs the contents count as
  stirred (cavitation and streaming mix them; a vessel taken out still has its solid suspended for the world's 30 s).  The
  vessels are registered with the runtime as its load (``load.configure``: mass, displaced volume, heat capacity) so the bath
  temperature feels them.  Flammable liquids are allowed only in a separate vessel in the water-filled tank (p.24, exception)
  - which is what a vessel in the basket is.  Not modelled: a dissolution rate (the world dissolves to equilibrium at once, so
  ultrasound acts through temperature and mixing only) and degassing (no dissolved gas in the ledger).

IKA KS 4000 i control (``KS4000Bridge``)
  Slots clamp_1 ... clamp_9: positions on the universal attachment AS 4000.1 (KS manual p.27; the runtime's load slots 0-8).
  Erlenmeyer flasks, bottles, beakers and tubes are clamped (secured, KS manual p.16); a round-bottom flask has no clamp here.
  The cover must be open to put in or take out and the table still (p.18: shaking only with the cover closed; opening it stops
  shaking and heating; p.16: the table runs on after the cover is opened).  Each vessel is registered with the runtime
  (``load.configure``) so its heater and timer see the load.  Contents follow the incubator air (runtime thermal.temperature_k)
  in air; shaking above MIX_RAD_S counts as stirred.  Manual limits: total load vs maximum speed (p.21 table 6 / 12 / 15 / 20
  kg -> 500 / 400 / 300 / 120 rpm) - a run above the speed allowed for the load is a safety event; an open vessel spills when the
  orbit's centrifugal tilt of its free surface lifts the liquid over the rim (p.15: "pay attention to the vessels ... when
  setting the shaking rate ... prevent any of the medium ... from spurting out"; rule, assumption: quasi-static tilt tan(theta) =
  omega^2 r_orbit / g of a liquid of height h in a vessel of inner radius R and height H spills when h + R tan(theta) > H; r_orbit =
  10 mm, half the 20 mm orbit diameter of p.27; an Erlenmeyer flask filled up to FLASK_SAFE_FILL is exempt - its conical wall
  holds the orbiting liquid).
  Not modelled: liquid-liquid extraction in a shaken tube (the ledger keeps one liquid phase per container: a core limitation).

Genevac miVac Duo (``MiVacBridge``)
  Slots pos_1 ... pos_12: the solid-aluminium JetRotor DRC-15CCT-012 for 12 x 15 mL conical centrifuge tubes (17 x 120 mm; miVac
  spare-parts list), positions k and k+6 opposite.  Only 15 mL conical tubes; uncapped (the solvent leaves through the open
  tube).  Lid open to put in or take out, rotor still, chamber vented.  "Always balance the rotor within 10 g" (miVac manual
  safety notes): a run started with the opposite tubes' mass vectors out of balance by more than BALANCE_KG is a safety event.
  Process: the chamber pressure of the runtime (vacuum.pressure_pa; the Duo pump reaches 10 mbar nominal, miVac manual
  specifications) is the pressure above the liquid; the heat comes from the chamber and the aluminium rotor
  (thermal.temperature_k) through the tube wall: UA = U A_wetted, U = ROTOR_U_W_M2K (assumption: conduction through a 1 mm
  polypropylene wall, k = 0.22 W/(m K) -> 220 W/(m2 K), halved for the imperfect tube-to-rotor contact; the manual's "aluminium
  rotors ... are better at collecting heat ... transferred to your tubes", line 534).  Evaporation is the world's (unitops:
  boiling at the bubble point at the chamber pressure, else surface transfer up the tube).  Bumping does not happen: the
  centrifugal field holds the liquid down (the reason the concentrator spins; stated, not modelled).
  Runtime gap: the miVac runtime implements only the microplate swing rotor (two_swing_six_shallow) and its own virtual plate
  samples; its pressure follows that virtual load, not the tubes (reported).  A run that ended in AUTO mode leaves
  the phase 'succeeded', from which run.start is refused (it needs 'idle' or 'cancelled'): a second run needs MANUAL mode
  (START ... acquisition.stop -> 'cancelled').

Not bridged: BUCHI Lyovapor L-250 Pro.  Its runtime's chamber pressure and shelf temperature are host boundary snapshots
(set_boundary: 20 Pa and -20 C even with the cycle idle), chamber.set_open is refused in the default lab and process.start keeps
answering "Condition the instrument first" after process.condition; and the world has no ice (substances.ledger_phase('water',
250 K) is 'liquid'), so a frozen sample cannot be represented.  The model it needs (primary drying: heat-limited sublimation
K_v A (T_shelf - T_p) = dH_sub A_p (p_ice(T_p) - p_c) / R_p with p_ice from Murphy & Koop 2005, collapse when T_p exceeds the
formulation's collapse temperature, BUCHI manual p.13-14) is described in the round-4 report.
"""
import math

from . import particles as P
from . import substances as S
from . import written as NW
from . import unitops as U
from . import workup as WU
from .bridges import BRIDGES, Bridge, _num
from .world import WorldError

G = 9.80665
P_ATM = S.P_ATM_PA
FLAMMABLE_CODES = ('H224', 'H225', 'H226')        # GHS flammable liquids categories 1-3 (flash point <= 60 C)


def _hazard_codes(sid):
    return set(((S.table().get(sid) or {}).get('ghs') or {}).get('hazard_codes') or ())


def flammable_kg(c):
    """kg of flammable liquids (GHS H224 / H225 / H226) in container c."""
    return sum(m for sid, m in c.masses.items() if _hazard_codes(sid) & set(FLAMMABLE_CODES))


def acid_share(c):
    tot = sum(c.masses.values())
    bad = sum(m for sid, m in c.masses.items() if (S.table().get(sid) or {}).get('storage_class') == 'acid')
    return bad / tot if tot > 0 else 0.0


def outer_area_m2(c):
    """Outside area (m2) a vessel exchanges heat through: its catalog bounding cylinder (sides and bottom), else a sphere of its
    contents."""
    od, hz = c.info.get('od_m'), c.info.get('height_m')
    if od and hz:
        return math.pi * od * hz + math.pi * od * od / 4.0
    return 4.836 * max(c.fill_m3(), 1e-7) ** (2.0 / 3.0)


def _op_invoke(bridge, cap, args):
    from ..labbackend import OPERATOR
    return bridge.world.backend._invoke_raw(bridge.inst, OPERATOR, cap, args, bridge.request_id(cap))


# ======================================================================== Eppendorf 5910 Ri
class Centrifuge5910RiBridge(Bridge):
    R_MAX_M = 0.191                     # 5910 manual p.97-98: radius of the 15 / 50 mL conical tube adapters, 19.1 cm
    MAX_SPEED_RAD_S = 4500 * 2 * math.pi / 60      # p.97: S-4xUniversal max. speed 4 500 rpm (also the runtime's rotor limit)
    BUCKET_MAX_KG = 1.595               # p.97: max. load per bucket (adapter, tube and contents) 1 595 g
    TUBE_FITS = ('conical_15ml', 'conical_50ml')
    ROTOR = 'large_capacity'            # the runtime's swing-bucket configuration (S-4xUniversal, universal buckets)
    LID_OPEN_RAD = math.pi / 3          # the runtime's loading rule: lid at least 60 deg
    PHANTOMS = ('tube_a', 'tube_b', 'tube_c')       # default lab demonstration samples (synthetic, no container)
    slots = {'bucket_%d' % i: {'fits': ('conical_15ml', 'conical_50ml'),
                               'about': 'universal bucket %d of the swing-bucket rotor S-4xUniversal (adapters for 15 / 50 mL conical tubes, '
                                        'radius 19.1 cm); opposite bucket %d - load opposite buckets with the same weight' % (i, {1: 2, 2: 1, 3: 4, 4: 3}[i])}
             for i in range(1, 5)}
    PASSIVE_SLOTS = tuple('bucket_%d' % i for i in range(1, 5))

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.loaded = {}                # bucket -> (container id, runtime sample id, registered gross kg)
        self.spin = {}                  # container id -> {'omega2_s': integral of omega^2 dt, 'eq_s': gravity-equivalent still time}
        self._omega_prev = 0.0
        self._phantoms_done = False
        self._run_seen = None

    # ---------------------------------------------------------------- runtime helpers
    def _state(self, *ids):
        return self.ev(*ids) if ids else self.ev()

    def _rt_slot(self, bucket):
        return 'slot_%s' % bucket.split('_')[1]

    def _retire_phantoms(self):
        if self._phantoms_done:
            return
        h = self.inst.host.host
        loaded = {s.get('sample_id') for s in (self.ev('sample.loaded_slots').get('sample.loaded_slots') or [])}
        out = []
        lock = getattr(h, '_lock', None)
        for sid in self.PHANTOMS:
            if sid in getattr(h, '_samples', {}) and sid not in loaded:
                if lock is not None:
                    with lock:
                        self.retired[sid] = h._samples.pop(sid, None)
                else:
                    self.retired[sid] = h._samples.pop(sid, None)
                out.append(sid)
        self._phantoms_done = True
        if out:
            self.note(retired_demo_samples=out)

    def _turning(self, ev=None):
        ev = ev or self._state('display.speed_rad_s', 'run.status', 'lid.locked')
        return (_num(ev.get('display.speed_rad_s'), 0.0) or 0.0) > 1e-6 or ev.get('run.status') in ('running', 'stopping') \
            or bool(ev.get('lid.locked'))

    def _check_access(self, c, slot, verb):
        ev = self._state('display.speed_rad_s', 'run.status', 'lid.locked', 'lid.angle_rad', 'rotor.configuration')
        if self._turning(ev):
            raise WorldError('ROTOR_TURNING', 'the rotor of %s is turning (the lid is locked until it stops).' % self.iid,
                             'wait for the run to end (or centrifuge.stop) and the lid to unlock.')
        if (_num(ev.get('lid.angle_rad'), 0.0) or 0.0) < self.LID_OPEN_RAD - 1e-9:
            raise WorldError('LID_CLOSED', 'the lid of %s is not open (at least 60 deg) to %s a tube.' % (self.iid, verb),
                             'open it: `chemlab call %s lid.set_angle --angle_rad 1.57`.' % self.iid)
        return ev

    # ---------------------------------------------------------------- the questions
    def check_place(self, c, slot):
        ev = self._check_access(c, slot, 'put in')
        if not ({c.family} | set(c.fits)) & set(self.TUBE_FITS):
            raise WorldError('DOES_NOT_FIT', '%s:%s takes 15 mL or 50 mL conical tubes in its universal adapters (5910 manual p.97-98), '
                             'not %s.' % (self.iid, slot, c.info.get('name')), 'transfer the sample into a tube_15ml_* or tube_50ml_*.')
        if ev.get('rotor.configuration') != self.ROTOR:
            raise WorldError('WRONG_ROTOR', 'the conical tubes go into the swing-bucket rotor; %s has the %s rotor installed.' % (
                self.iid, ev.get('rotor.configuration')), '`chemlab call %s rotor.select --configuration %s` (lid open, rotor empty).' % (
                self.iid, self.ROTOR))
        if not (c.closure and c.cap == 'on'):
            raise WorldError('OPEN_TUBE', '%s is open: tubes are centrifuged closed (aerosol-tight buckets, 5910 manual p.97).' % c.id,
                             '`chemlab robot recap %s` first (it must stand).' % c.id)
        if c.gross_kg() > self.BUCKET_MAX_KG:
            raise WorldError('OVERLOAD', '%s weighs %.0f g: more than the 1 595 g a bucket takes (adapter, tube and contents; p.97).' % (
                c.id, c.gross_kg() * 1e3))

    def check_remove(self, c, slot):
        self._check_access(c, slot, 'take out')

    def check_uncap(self, c, slot):
        raise WorldError('IN_BUCKET', '%s stands in a centrifuge bucket: take it out before opening it.' % c.id)

    def _register(self, c, slot):
        self._retire_phantoms()
        sid = self.sample_id(c)
        kg = c.gross_kg()
        self.host_call('register_sample', sample_id=sid, mass_kg=kg, truth={'container': c.id})
        r = _op_invoke(self, 'sample.load', {'slot_id': self._rt_slot(slot), 'sample_id': sid})
        ok = r.get('status') == 'succeeded'
        self.registered(c, sid)
        if ok:
            self.loaded[slot] = (c.id, sid, kg)
        self.note(container=c.id, bucket=slot, registered=sid, gross_kg=kg, loaded=ok,
                  error=(r.get('error') or {}).get('message') if not ok else None)
        return ok, r

    def on_place(self, c, slot):
        ok, r = self._register(c, slot)
        if not ok:
            return 'the centrifuge did not take the tube into its loading (%s)' % NW.why((r.get('error') or {}).get('message') or r.get('status'))
        return 'tube %s is in %s (%.1f g with its cap and contents)' % (c.id, slot, c.gross_kg() * 1e3)

    def on_remove(self, c, slot):
        if slot in self.loaded:
            r = _op_invoke(self, 'sample.unload', {'slot_id': self._rt_slot(slot)})
            self.note(container=c.id, bucket=slot, unloaded=r.get('status'))
            self.loaded.pop(slot, None)
        self.spin.pop(c.id, None)

    def on_fill(self, c, slot):
        return None                                     # tubes stand capped in the buckets: nothing is filled there

    def environment(self, c, slot):
        T = _num(self.ev('display.temperature_k').get('display.temperature_k'), self.world.ambient_K)
        return {'target_K': T}

    def active(self):
        return self._turning()

    # ---------------------------------------------------------------- the run: balance check at start, settling while it turns
    def _world_imbalance_kg_m(self):
        """|sum m r| of the tubes standing in the buckets (world truth, the runtime's slot directions at R_MAX_M)."""
        dirs = {'bucket_1': (1, 0), 'bucket_2': (-1, 0), 'bucket_3': (0, 1), 'bucket_4': (0, -1)}
        x = y = 0.0
        for c in self.holding():
            d = dirs.get(c.location.get('slot'))
            if d:
                x += c.gross_kg() * d[0] * self.R_MAX_M
                y += c.gross_kg() * d[1] * self.R_MAX_M
        return math.hypot(x, y)

    def after_invoke(self, cap, args, response):
        if cap in ('centrifuge.measure', 'run.start', 'run.short_spin') and response.get('status') in ('accepted', 'succeeded'):
            imb = self._world_imbalance_kg_m()
            thr = ((getattr(self.inst.host.host, '_profiles', {}) or {}).get(self.ROTOR) or {}).get('imbalance_threshold_kg_m', 1e-4)
            holding = {c.location.get('slot'): c.id for c in self.holding()}
            unloaded = sorted(s for s in holding if s not in self.loaded)
            m = self.ev('method.speed_rad_s', 'method.duration_s', 'method.temperature_k', 'centrifuge.set_points')
            sp = m.get('centrifuge.set_points') if isinstance(m.get('centrifuge.set_points'), dict) else {}
            if cap == 'centrifuge.measure' or _num(m.get('method.speed_rad_s')) is not None:
                w, dur, tk = _num(m.get('method.speed_rad_s')), _num(m.get('method.duration_s')), _num(m.get('method.temperature_k'))
            else:                                           # the front-panel route (run.start with the set points)
                w, dur, tk = _num(sp.get('speed_rad_s')), _num(sp.get('duration_s')), _num(sp.get('temperature_k'))
            if cap == 'run.short_spin':
                dur = _num((args or {}).get('hold_s'))
            self.note(run_started=cap, tubes=holding, world_imbalance_kg_m=imb, speed_rad_s=w, duration_s=dur, temperature_k=tk,
                      rcf_at_r_max=(w * w * self.R_MAX_M / G) if w is not None else None)
            if imb > thr * (1 + 1e-9) or unloaded:
                self.world.event('safety', rule='centrifuge_out_of_balance', instrument=self.iid, imbalance_kg_m=imb, threshold_kg_m=thr,
                                 not_in_runtime_loading=unloaded)
        if cap == 'sample.unload' and response.get('status') == 'succeeded':
            slot = 'bucket_%s' % str((args or {}).get('slot_id', '')).split('_')[-1]
            if slot in self.loaded:
                self.note(agent_unloaded=slot, container=self.loaded[slot][0])
                self.loaded.pop(slot, None)

    def post_step(self, dt):
        if dt <= 0:
            return
        tubes = self.holding()
        w = _num(self.ev('display.speed_rad_s').get('display.speed_rad_s'), 0.0) or 0.0
        w0, self._omega_prev = self._omega_prev, w
        if not tubes or (w <= 0 and w0 <= 0):
            return
        w2 = 0.5 * (w * w + w0 * w0)                       # trapezoid over the step
        now = self.world.backend.now()
        for c in tubes:
            rec = self.spin.setdefault(c.id, {'omega2_s': 0.0, 'eq_s': 0.0, 'from': now - dt})
            rec['omega2_s'] += w2 * dt
            liquid, solid, _ = c.phases()
            vl = sum(m / (S.density(s) or 1000.0) for s, m in liquid.items())
            if vl <= 0:
                continue
            H = min(P.liquid_height(c, vl), self.R_MAX_M - 0.02)
            r_min = self.R_MAX_M - H
            rcf_lm = w2 * H / (G * math.log(self.R_MAX_M / r_min)) if H > 1e-6 else w2 * self.R_MAX_M / G
            gain = max(0.0, rcf_lm - 1.0) * dt                # gravity's own 1 g passes with the clock
            rec['eq_s'] += rcf_lm * dt
            rec['rcf_lm'] = rcf_lm
            mu, su = c.info.get('mixed_until'), c.info.get('settle_from')
            anchor = max(x for x in (mu, su, -1e18) if x is not None)
            if anchor <= -1e17:
                continue                                    # never stirred up: already settled
            new = anchor - gain
            c.info['settle_from'] = new
            if mu is not None and mu > new:
                c.info['mixed_until'] = new                 # spun: no longer freshly mixed


# ======================================================================== BINDER FD 56
class FD56Bridge(Bridge):
    LEVELS = (1, 2, 3, 4)
    POSITIONS = ('front_left', 'front_right', 'rear_left', 'rear_right')
    slots = {'rack_%d_%s' % (lv, pos): {'fits': None, 'about': 'chrome rack at level %d, %s (only levels with a rack fitted: '
                                                                 'racks.levels)' % (lv, pos.replace('_', ' '))}
             for lv in (1, 2, 3, 4) for pos in ('front_left', 'front_right', 'rear_left', 'rear_right')}
    RBF_SLOTS = ()
    DOOR_OPEN_RAD = 1.2                 # assumption: the robot needs the door wide open (VD56 bridge: same); door max 103.5 deg
    H_FAN_W_M2K, H_NOFAN_W_M2K = 22.0, 8.0          # FD 56 instrument model, engineering: sample_h_fan_w_m2k / sample_h_nofan_w_m2k
    KG_FAN_M_S, KG_NOFAN_M_S = 0.012, 0.004         # FD 56 instrument model, engineering: evap_mass_transfer_fan_m_s / _nofan_m_s
    FLAMMABLE_MIN_KG = 1e-5             # assumption: 10 mg of a flammable liquid (the residual solvent of a dried solid is below it)
    ACID_SHARE = 0.05                   # = LabWorld.HOOD_FRACTION (CLP Annex I Table 3.2.3 generic limit)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._flagged = set()
        self._proc = None

    def _door_open(self):
        return (_num(self.ev('door.angle_rad').get('door.angle_rad'), 0.0) or 0.0) >= self.DOOR_OPEN_RAD

    def _levels(self):
        return set(self.ev('racks.levels').get('racks.levels') or ())

    def check_place(self, c, slot):
        if not self._door_open():
            raise WorldError('DOOR_CLOSED', 'the door of %s is closed.' % self.iid,
                             'open it first: `chemlab call %s door.set --angle_rad 1.5`.' % self.iid)
        lv = int(slot.split('_')[1])
        if lv not in self._levels():
            raise WorldError('NO_RACK', 'there is no rack at level %d of %s (racks at levels %s).' % (
                lv, self.iid, ', '.join(str(x) for x in sorted(self._levels())) or 'none'), 'use a slot on a level with a rack.')
        if c.family == 'round_bottom_flask':
            raise WorldError('NO_STABLE_SUPPORT', 'a round-bottom flask does not stand on the rack of %s.' % self.iid,
                             'move the contents into a beaker, dish or watch glass.')

    def check_remove(self, c, slot):
        if not self._door_open():
            raise WorldError('DOOR_CLOSED', 'the door of %s is closed.' % self.iid,
                             'open it first: `chemlab call %s door.set --angle_rad 1.5`.' % self.iid)

    def _rules(self, c, slot, when):
        if c.id in self._flagged:
            return
        if flammable_kg(c) > self.FLAMMABLE_MIN_KG:
            self._flagged.add(c.id)
            self.world.event('safety', rule='flammable_solvent_in_drying_oven', instrument=self.iid, container=c.id, when=when,
                             flammable_kg=flammable_kg(c), manual='BINDER FD manual p.12-13: no flammable solvent in the chamber load')
        elif not (c.closure and c.cap == 'on') and acid_share(c) >= self.ACID_SHARE:
            self._flagged.add(c.id)
            self.world.event('safety', rule='corrosive_load_in_drying_oven', instrument=self.iid, container=c.id, when=when,
                             manual='BINDER FD manual p.13: no acids or halides in the chamber load')

    def on_place(self, c, slot):
        self._rules(c, slot, 'placed')
        return ''

    def pre_step(self, dt):
        self._proc = None

    def _process(self):
        if self._proc is None:
            ev = self.ev('truth.process', 'fan.running')
            tp = ev.get('truth.process') or {}
            self._proc = {'air_k': _num(tp.get('air_k'), self.world.ambient_K), 'fan': bool(ev.get('fan.running'))}
        return self._proc

    def environment(self, c, slot):
        p = self._process()
        h = self.H_FAN_W_M2K if p['fan'] else self.H_NOFAN_W_M2K
        return {'source_K': p['air_k'], 'ua_w_k': h * outer_area_m2(c), 'evaporation': 'bridge'}

    def post_step(self, dt):
        cs = self.holding()
        if not cs:
            return
        p = self._process()
        kg_m_s = self.KG_FAN_M_S if p['fan'] else self.KG_NOFAN_M_S
        h = self.H_FAN_W_M2K if p['fan'] else self.H_NOFAN_W_M2K
        for c in cs:
            self._rules(c, c.location.get('slot'), 'heating')
            if not c.masses or (c.closure and c.cap == 'on'):
                continue
            lost = U.evaporate(c, dt, source_K=p['air_k'], ua_w_k=h * outer_area_m2(c), p_env=P_ATM, k_g=kg_m_s,
                               model=self.world.evaporation_model, rh=self.world.ambient_rh, ambient_K=self.world.ambient_K)
            for sid, kg in lost.items():
                c.vented_kg[sid] = c.vented_kg.get(sid, 0.0) + kg


# ======================================================================== Elma Elmasonic S 60 H
class ElmaS60HBridge(Bridge):
    BASKET_W_M, BASKET_L_M = 0.115, 0.255       # Elma manual p.28: S 60 H basket inner 255 x 115 x 75 mm
    TANK_FLOOR_M2 = 0.300 * 0.151               # p.28: tank inner 300 x 151 x 150 mm
    BASKET_FLOOR_M = 0.075                      # assumption: basket hung from the rim, its floor 150 - 75 mm above the tank floor
    BASKET_FILL = 0.8                           # assumption: vessels may cover up to 80 % of the basket floor (round footprints)
    U_STILL_W_M2K = 300.0                       # assumption (bridges_rv10.H_STILL: natural convection, Incropera Table 1.1)
    U_SONIC_W_M2K = 1000.0                      # assumption: acoustic streaming = forced convection of water (same table, 100-20 000)
    COVER_OPEN_M = 0.15                         # assumption: the cover lifted half of its 0.3 m travel clears the basket
    slots = {'basket_%d' % i: {'fits': None, 'about': 'position %d in the stainless-steel basket (vessels up to 115 mm across; the tank '
                                                      'is filled with water - a flammable liquid only in a vessel, Elma manual p.24)' % i}
             for i in range(1, 5)}
    RBF_SLOTS = ()

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._proc = None

    def _cover_open(self):
        return (_num(self.ev('cover.lift_m').get('cover.lift_m'), 0.0) or 0.0) >= self.COVER_OPEN_M

    def check_place(self, c, slot):
        if not self._cover_open():
            raise WorldError('COVER_ON', 'the cover of %s is on the tank.' % self.iid,
                             'lift it: `chemlab call %s cover.set_lift --lift_m 0.3`.' % self.iid)
        od = c.info.get('od_m') or 0.0
        if od > self.BASKET_W_M:
            raise WorldError('DOES_NOT_FIT', '%s is %.0f mm across: the basket of %s is 115 mm wide (Elma manual p.28).' % (
                c.id, od * 1e3, self.iid), 'use a smaller vessel.')
        if c.family == 'round_bottom_flask':
            raise WorldError('NO_STABLE_SUPPORT', 'a round-bottom flask does not stand in the basket of %s (no clamp here).' % self.iid)
        used = sum((k.info.get('od_m') or 0.0) ** 2 for k in self.holding())
        if used + od * od > self.BASKET_FILL * self.BASKET_W_M * self.BASKET_L_M:
            raise WorldError('BASKET_FULL', 'the basket of %s has no room for %s next to %s.' % (
                self.iid, c.id, ', '.join(k.id for k in self.holding())), 'take a vessel out first.')
        vol = _num(self.ev('bath.volume_m3').get('bath.volume_m3'), 0.0) or 0.0
        if vol <= 0:
            raise WorldError('TANK_EMPTY', 'the tank of %s holds no water (Elma manual p.18: fill before switch-on).' % self.iid)

    def check_remove(self, c, slot):
        if not self._cover_open():
            raise WorldError('COVER_ON', 'the cover of %s is on the tank.' % self.iid,
                             'lift it: `chemlab call %s cover.set_lift --lift_m 0.3`.' % self.iid)

    def check_reach(self, c, slot, verb):
        if not self._cover_open():
            raise WorldError('COVER_ON', 'the cover of %s is on the tank: %s cannot be reached.' % (self.iid, c.id),
                             'lift it first (cover.set_lift).')

    def _sync_load(self):
        """The vessels in the basket as the runtime's load (one lumped load: mass, displaced volume, heat capacity)."""
        cs = self.holding()
        r = self.ev_invoke('load.unload', {}) if self.ev('load.present').get('load.present') else None
        if not cs:
            return r
        m = sum(c.gross_kg() for c in cs)
        cap = sum(WU.heat_capacity(c) for c in cs)
        disp = sum(min(self._immersion(c), (c.info.get('height_m') or 0.05)) * math.pi * (c.info.get('od_m') or 0.03) ** 2 / 4 for c in cs)
        T = sum(c.temperature_K * WU.heat_capacity(c) for c in cs) / cap if cap > 0 else self.world.ambient_K
        args = {'mass_kg': max(0.001, min(2.0, m)), 'displaced_volume_m3': max(0.0, min(0.001, disp)),
                'cp_j_kg_k': max(100.0, min(10000.0, cap / max(m, 1e-6))), 'initial_temperature_k': max(283.15, min(333.15, T))}
        r = self.ev_invoke('load.configure', args)
        self.note(load=args, status=r.get('status'), error=(r.get('error') or {}).get('code'))
        return r

    def _level_m(self):
        vol = _num(self.ev('bath.volume_m3').get('bath.volume_m3'), 0.0) or 0.0
        return vol / self.TANK_FLOOR_M2

    def _immersion(self, c):
        return max(0.0, self._level_m() - self.BASKET_FLOOR_M)

    def on_place(self, c, slot):
        self._sync_load()
        d = self._immersion(c)
        return 'stands in the basket, %.0f mm deep in the bath water' % (d * 1e3)

    def on_remove(self, c, slot):
        c.location = {}
        self._sync_load()

    def pre_step(self, dt):
        self._proc = None

    def _process(self):
        if self._proc is None:
            ev = self.ev('thermal.temperature_k', 'ultrasound.active', 'bath.volume_m3')
            self._proc = {'T': _num(ev.get('thermal.temperature_k'), self.world.ambient_K), 'sonic': bool(ev.get('ultrasound.active')),
                          'level': (_num(ev.get('bath.volume_m3'), 0.0) or 0.0) / self.TANK_FLOOR_M2}
        return self._proc

    def environment(self, c, slot):
        p = self._process()
        imm = max(0.0, p['level'] - self.BASKET_FLOOR_M)
        od = c.info.get('od_m') or 0.03
        liquid_h = P.liquid_height(c, max(c.fill_m3(), 1e-9)) if c.masses else 0.0
        a = math.pi * od * min(imm, max(liquid_h, 0.0)) + (math.pi * od * od / 4.0 if imm > 0 else 0.0)
        u = self.U_SONIC_W_M2K if p['sonic'] else self.U_STILL_W_M2K
        env = {'stirred': p['sonic']}
        if a > 0:
            env.update({'source_K': p['T'], 'ua_w_k': u * a})
        else:
            env['target_K'] = self.world.ambient_K
        return env

    def active(self):
        return bool(self.ev('ultrasound.active').get('ultrasound.active')) and bool(self.holding())


# ======================================================================== IKA KS 4000 i control
class KS4000Bridge(Bridge):
    ORBIT_RADIUS_M = 0.010              # KS manual p.27: orbit 20 mm (diameter) -> 10 mm radius (the runtime's orbit.x_m)
    LOAD_SPEED = ((6.0, 500.0), (12.0, 400.0), (15.0, 300.0), (20.0, 120.0))     # KS manual p.21: load (kg) -> max. speed (rpm)
    MIX_RAD_S = 100 * 2 * math.pi / 60  # assumption: from 100 rpm on the orbit keeps a flask's liquid and suspended solid mixed
    HOOD_OPEN_RAD = 1.2                 # assumption: the cover opened ~70 deg lets the robot in (runtime hood 0..90 deg)
    FLASK_SAFE_FILL = 0.4               # assumption: an Erlenmeyer flask filled up to 40 % of its nominal volume does not spill - its
                                        # sloping wall turns the orbiting liquid back below the narrow neck (the reason shake flasks are
                                        # used; usual fills are 10-20 %, Buechs, Biochem. Eng. J. 7 (2001) 91); fuller: the beaker rule
    FITS = ('open_vessel', 'tube', 'vial', 'bottle')
    slots = {'clamp_%d' % i: {'fits': None, 'about': 'clamp %d of the universal attachment AS 4000.1 (Erlenmeyer flasks, bottles, tubes; '
                                                     'vessels must be secured, KS manual p.16)' % i} for i in range(1, 10)}

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._flagged = set()
        self._proc = None
        self._demo_done = False

    def _hood_open(self):
        return (_num(self.ev('hood.angle_rad').get('hood.angle_rad'), 0.0) or 0.0) >= self.HOOD_OPEN_RAD

    def _shaking(self):
        return (_num(self.ev('shaking.actual_rad_s').get('shaking.actual_rad_s'), 0.0) or 0.0) > 1e-3

    def _retire_demo(self):
        """The default lab's synthetic demonstration load (slot 4, 'synthetic_demo') is no world container: take it off."""
        if self._demo_done:
            return
        self._demo_done = True
        r = self.ev_invoke('load.unload', {'slot': 4})
        self.note(retired_demo_load=r.get('status'))

    def check_place(self, c, slot):
        if not self._hood_open():
            raise WorldError('COVER_CLOSED', 'the cover of %s is closed.' % self.iid,
                             'open it: `chemlab call %s hood.set_angle --angle_rad 1.5708` (shaking stops while it is open).' % self.iid)
        if self._shaking():
            raise WorldError('TABLE_MOVING', 'the shaking table of %s still moves (KS manual p.16: it runs on after the cover is '
                             'opened).' % self.iid, 'wait for it to stop.')
        if c.family == 'round_bottom_flask':
            raise WorldError('NO_STABLE_SUPPORT', 'the universal attachment of %s has no clamp for a round-bottom flask.' % self.iid,
                             'use an Erlenmeyer flask or a bottle.')

    def check_remove(self, c, slot):
        if not self._hood_open():
            raise WorldError('COVER_CLOSED', 'the cover of %s is closed.' % self.iid,
                             'open it: `chemlab call %s hood.set_angle --angle_rad 1.5708`.' % self.iid)
        if self._shaking():
            raise WorldError('TABLE_MOVING', 'the shaking table of %s still moves.' % self.iid, 'wait for it to stop.')

    def check_reach(self, c, slot, verb):
        if not self._hood_open() or self._shaking():
            raise WorldError('NO_ACCESS', '%s is under the closed cover / on the moving table of %s.' % (c.id, self.iid),
                             'stop shaking and open the cover first.')

    def _rt_slot(self, slot):
        return int(slot.split('_')[1]) - 1

    def _register(self, c, slot):
        self._retire_demo()
        liquid, _, _ = c.phases()
        lm = sum(liquid.values())
        vol = c.liquid_volume_phase_m3()
        cap_c = WU.heat_capacity(c)
        args = {'slot': self._rt_slot(slot), 'vessel_id': c.id, 'container_mass_kg': max(0.001, min(10.0, c.empty_mass_kg)),
                'liquid_mass_kg': max(1e-6, min(10.0, lm or 1e-6)), 'volume_m3': max(1e-9, min(5e-4, vol or 1e-9)),
                'effective_cp_j_kg_k': max(1.0, min(10000.0, cap_c / max(c.gross_kg(), 1e-6))),
                'initial_temperature_k': max(288.15, min(363.15, c.temperature_K)), 'secured': True}
        r = self.ev_invoke('load.configure', args)
        self.note(container=c.id, clamp=slot, load=args, status=r.get('status'), error=(r.get('error') or {}).get('code'))
        return r

    def on_place(self, c, slot):
        r = self._register(c, slot)
        if r.get('status') != 'succeeded':
            return 'the shaker model did not take the vessel (%s)' % ((r.get('error') or {}).get('code'))
        return 'clamped %s in %s' % (c.id, slot)

    def on_remove(self, c, slot):
        r = self.ev_invoke('load.unload', {'slot': self._rt_slot(slot)})
        self.note(container=c.id, unloaded=r.get('status'))

    def on_fill(self, c, slot):
        self.ev_invoke('load.unload', {'slot': self._rt_slot(slot)})
        self._register(c, slot)

    def pre_step(self, dt):
        self._proc = None

    def _process(self):
        if self._proc is None:
            ev = self.ev('thermal.temperature_k', 'shaking.actual_rad_s', 'fixture.mass_kg')
            self._proc = {'T': _num(ev.get('thermal.temperature_k'), self.world.ambient_K),
                          'w': _num(ev.get('shaking.actual_rad_s'), 0.0) or 0.0, 'fixture_kg': _num(ev.get('fixture.mass_kg'), 0.0) or 0.0}
        return self._proc

    def environment(self, c, slot):
        p = self._process()
        return {'target_K': p['T'], 'stirred': p['w'] >= self.MIX_RAD_S}

    def active(self):
        return self._shaking() and bool(self.holding())

    def max_speed_rad_s(self, load_kg):
        for kg, rpm in self.LOAD_SPEED:
            if load_kg <= kg:
                return rpm * 2 * math.pi / 60
        return 0.0

    def post_step(self, dt):
        cs = self.holding()
        if not cs:
            return
        p = self._process()
        if p['w'] <= 1e-3:
            return
        load = p['fixture_kg'] + sum(c.gross_kg() for c in cs)
        if p['w'] > self.max_speed_rad_s(load) * (1 + 1e-6) and 'overload' not in self._flagged:
            self._flagged.add('overload')
            self.world.event('safety', rule='shaker_speed_above_load_limit', instrument=self.iid, load_kg=load,
                             speed_rpm=p['w'] * 30 / math.pi, manual='KS manual p.21 load table')
        tan = p['w'] ** 2 * self.ORBIT_RADIUS_M / G
        for c in cs:
            if c.closure and c.cap == 'on':
                continue
            if 'erlenmeyer' in c.type_id and c.fill_m3() <= self.FLASK_SAFE_FILL * (c.capacity_m3 or 0.0):
                continue
            inner = c.info.get('interior') or {}
            R = inner.get('radius_m') or 0.5 * (c.info.get('od_m') or 0.05)
            Hv = (inner.get('height_m') or c.info.get('height_m') or 0.1) - (inner.get('floor_m') or 0.0)
            vl = c.liquid_volume_phase_m3()
            if vl <= 0:
                continue
            h = P.liquid_height(c, vl)
            over = h + R * tan - Hv
            if over > 0:
                # the liquid above the rim leaves: the part of the tilted surface's wedge above it (area fraction ~ over / (2 R tan))
                frac = min(1.0, over / max(2 * R * tan, 1e-6)) * 0.5
                spilled = c.take_liquid(frac * vl * dt / 10.0)          # numerical: the excess slops out over ~10 s
                if spilled and c.id not in self._flagged:
                    self._flagged.add(c.id)
                    self.world.event('spill', container=c.id, verb='shake', instrument=self.iid, spilled_kg=spilled,
                                     speed_rpm=p['w'] * 30 / math.pi, manual='KS manual p.15: vessels spurting at too high a shaking rate')


# ======================================================================== Genevac miVac Duo
class MiVacBridge(Bridge):
    N_POS = 12                          # JetRotor DRC-15CCT-012: 12 x 15 mL conical centrifuge tubes (17 x 120 mm; spare-parts list)
    BALANCE_KG = 0.010                  # miVac manual safety notes: "Always balance the rotor within 10g for the DNA, Duo and Quattro"
    ROTOR_U_W_M2K = 110.0               # assumption (module doc): PP wall 220 W/(m2 K) halved for the tube-to-rotor contact
    VENTED_PA = 0.9 * P_ATM
    slots = {'pos_%d' % i: {'fits': ('conical_15ml',), 'about': 'position %d of the JetRotor DRC-15CCT-012 (15 mL conical tubes, open); '
                                                                'opposite position %d - balance the rotor within 10 g' % (
                                                                    i, (i + 5) % 12 + 1)} for i in range(1, 13)}
    PASSIVE_SLOTS = tuple('pos_%d' % i for i in range(1, 13))

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._proc = None
        self._started = False

    def _state(self):
        return self.ev('lid.open', 'rotor.speed_rad_s', 'vacuum.pressure_pa', 'thermal.temperature_k', 'cycle.phase')

    def _check_access(self, verb):
        ev = self._state()
        if (_num(ev.get('rotor.speed_rad_s'), 0.0) or 0.0) > 1e-6:
            raise WorldError('ROTOR_TURNING', 'the rotor of %s is turning.' % self.iid, 'wait for the run to end.')
        if (_num(ev.get('vacuum.pressure_pa'), P_ATM) or P_ATM) < self.VENTED_PA:
            raise WorldError('UNDER_VACUUM', 'the chamber of %s is under vacuum: the lid stays shut.' % self.iid, 'wait for it to vent.')
        if not ev.get('lid.open'):
            raise WorldError('LID_CLOSED', 'the lid of %s is closed.' % self.iid,
                             'open it: `chemlab call %s lid.set_open --open true`.' % self.iid)

    def check_place(self, c, slot):
        self._check_access('put in')
        Bridge.check_place(self, c, slot)
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s is capped: the solvent could not leave it.' % c.id,
                             '`chemlab robot uncap %s` first (it must stand).' % c.id)

    def check_remove(self, c, slot):
        self._check_access('take out')

    def check_reach(self, c, slot, verb):
        self._check_access(verb)

    def pre_step(self, dt):
        self._proc = None

    def _process(self):
        if self._proc is None:
            ev = self._state()
            self._proc = {'p': max(_num(ev.get('vacuum.pressure_pa'), P_ATM) or P_ATM, 1.0),
                          'T': _num(ev.get('thermal.temperature_k'), self.world.ambient_K),
                          'w': _num(ev.get('rotor.speed_rad_s'), 0.0) or 0.0, 'phase': ev.get('cycle.phase')}
        return self._proc

    def _wetted_m2(self, c):
        vl = c.fill_m3()
        if vl <= 0:
            return 0.0
        inner = c.info.get('interior') or {}
        r = inner.get('radius_m') or 0.0076
        h = P.liquid_height(c, vl)
        return 2 * math.pi * r * h + math.pi * r * r

    def environment(self, c, slot):
        p = self._process()
        a = self._wetted_m2(c)
        env = {'p_env': p['p']}
        if a > 0:
            env.update({'source_K': p['T'], 'ua_w_k': self.ROTOR_U_W_M2K * a})
        else:
            env['target_K'] = p['T']
        return env

    def active(self):
        p = self._state()
        return bool(self.holding()) and ((_num(p.get('rotor.speed_rad_s'), 0.0) or 0.0) > 1e-6 or
                                         (_num(p.get('vacuum.pressure_pa'), P_ATM) or P_ATM) < self.VENTED_PA or
                                         p.get('cycle.phase') not in (None, 'idle', 'complete', 'stopped', 'fault'))

    def imbalance_kg(self):
        x = y = 0.0
        for c in self.holding():
            k = int(c.location.get('slot').split('_')[1]) - 1
            th = 2 * math.pi * k / self.N_POS
            x += c.gross_kg() * math.cos(th)
            y += c.gross_kg() * math.sin(th)
        return math.hypot(x, y)

    def after_invoke(self, cap, args, response):
        if cap in ('run.start', 'acquisition.start') and response.get('status') in ('accepted', 'succeeded'):
            imb = self.imbalance_kg()
            self.note(run_started=cap, tubes={c.location.get('slot'): c.id for c in self.holding()}, imbalance_kg=imb)
            if imb > self.BALANCE_KG:
                self.world.event('safety', rule='concentrator_rotor_out_of_balance', instrument=self.iid, imbalance_kg=imb,
                                 limit_kg=self.BALANCE_KG, manual='miVac manual: balance the rotor within 10 g')


BRIDGES.update({
    'eppendorf_5910ri': Centrifuge5910RiBridge,
    'binder_fd056': FD56Bridge,
    'elma_elmasonics60h': ElmaS60HBridge,
    'ika_ks4000': KS4000Bridge,
    'genevac_mivac2': MiVacBridge,
})
