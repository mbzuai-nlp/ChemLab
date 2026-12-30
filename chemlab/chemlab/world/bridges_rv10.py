"""IKA RV 10 digital V rotary evaporator: the evaporating flask on the rotary joint, the receiving flask on the condenser, the
matter moved by the material world, the bath, lift and rotation by the instrument runtime, the vacuum by the VACUUBRAND PC 3001
VARIO select's runtime (the rotavap's vacuum source in the hood).

Sources: the IKA RV 10 basic / digital operating instructions (doc. 36 785 00, 2009; local copy
references/manuals/ika_rv10_digital_v/operating_manual__rv10_basic_digital_nist.pdf, printed page numbers below, "manual"),
the IKA RV 10.1 vertical glassware data sheet (same folder, "glassware data sheet") and the cited values next to each constant.

Slots (``slots``): ``flask`` is the rotary joint (the vapour duct of the RV 10.1 vertical glassware ends in an NS 29/32 cone,
manual p.25); a flask with an NS 29/32 socket goes on it directly (IKA RV 10.8x evaporating flasks), a flask with an NS 24/29
socket (the Radleys Carousel 6 Plus flasks the Mya 4 takes) through the expansion adapter the lab keeps with the rotavap: the
labware catalog's joint adapter whose socket is NS 29/32 and whose cone is the flask's joint (``adapter_for``: DWK DURAN
expansion adapter 28 654 82 01, scripts/labware/flash_ware.py; spares in the glassware cabinet, default inventory).  The
robot fits it with the flask; its mass counts toward the drive's 3 kg load (p.24).  It moves the flask mouth 60 mm further
out along the vapour duct (the catalog's flask_mouth_offset_m), 30 mm lower at the drive angle of about 30 deg the manual sets
(p.19); the lab sets the lower end stop for the flask in use (p.23: "the evaporator piston should be 2/3 immersed", the end
stop's path 0-6 cm), so the immersion model below (2/3 at the lowest lift position) holds with the adapter as without; the
140 mm stroke (p.27) less those 30 mm still lifts the catalog's NS 24/29 flasks clear of the bath (Radleys 50 / 100 mL: 2/3
of the bulb = 33 / 43 mm).  ``receiver`` is the receiving
flask on the condenser outlet (KS 35/20 spherical joint, manual p.25: RV 10.100-105 receiving flasks).  Both are round-bottom
flasks held at their joints (RBF_SLOTS).  When the catalog has an IKA receiving flask, the bridge puts one on the condenser at
the start of the day (``RECEIVER_ID``; the RV 10.1 glassware set includes a receiving flask, glassware data sheet).

Rules from the manual, as the robot meets them:

* a flask goes on or comes off only with the lift raised (the flask out of the bath), the drive stopped and the glass vented
  (an evacuated flask is held by the vacuum); refused otherwise, with the fix (``check_place`` / ``check_remove``);
* the flask holds at most half its volume (p.24) and the flask with contents at most 3 kg (p.24): an over-half-full flask is a
  safety event, a heavier one is refused;
* the glassware is rated for vacuum down to 10 mbar (p.17): lower is a safety event;
* "Avoid delayed boiling!  Never heat the evaporating flask in the heating bath without switching on the rotary drive" (p.17)
  and "the equipment must be evacuated prior to heating" (p.17): both are the bump rule below.

The process each clock step (``pre_step`` reads the runtimes once; ``environment`` and ``post_step`` use it):

* pressure: the rotavap is a closed system only with both flasks on; then its pressure is the pump's chamber pressure (the
  PC 3001 runtime's ``vacuum.pressure_pa``; assumption: the pump's lumped chamber stands for line, trap and rotavap glass, and
  the vapour load is not fed back to it), else 1 atm (an open joint).  The value goes into the RV 10 runtime as its external
  pressure snapshot (``set_external_pressure``), so the rotavap's own pressure reading follows the line.
* immersion: the lab's lower end stop puts the flask 2/3 into the bath at the lift's lowest position (p.23, "should be 2/3
  immersed"): immersion depth = 2/3 x bulb diameter - lift position (m), 0 when lifted out.
* heat: bath (the runtime's ``thermal.temperature_k``) to flask through UA = U x A; A = the immersed zone of the bulb (rotating:
  the drive spreads the charge as a film over the whole immersed wall) or the part of it under the still pool's level (not
  rotating).  U from series resistances, bath film + glass wall + inside film (``U_ROTATING_W_M2K`` / ``U_STILL_W_M2K``).
* evaporation: unitops.evaporate (the world's model: Raoult bubble point; boiling with q = UA (T_bath - T_bubble) / dHvap, the
  vapour split by y_i = x_i p_i*/p; below the bubble point gas-film transfer), called by this bridge with the bath as heat
  source, this UA and the rotavap's pressure.  Rotation enlarges the evaporating surface: the film model's area is the film over
  the immersed zone of the bulb when rotating, the pool's free surface when not (k_g scaled by that area over unitops' own
  surface for the container, its neck).  Round 4: the lab's evaporation model is passed on - with 'headspace' (the
  default) the vapour of a charge below its bubble point leaves through the flask's neck by diffusion (Stefan, D ~ 1/p from
  Fuller) in series with that enlarged film, so the rate depends on the pressure (D and the bulk-flow factor) and is limited
  by the neck, not by the film; the film coefficient itself also scales as p^-1/2 (unitops.FILM_PRESSURE_EXPONENT).  Below the
  bubble point a high boiler now leaves at the neck-limited rate (methyl benzoate at 40 C / 150 mbar: ~0.08 mg/min from a
  50 mL flask; the film route alone would give ~19 mg/min, and was ~6 mg/min pressure-independent before, l5mb), and when the bubble point of the remaining mixture reaches the bath
  temperature the last solvent keeps leaving at that rate instead of stopping (unitops.evaporate fall-through).
* condensation: the vapour goes to the condenser; it condenses at ETA_CONDENSER up to the condenser's capacity
  UA_c (T_vapour - T_coolant) (cooling surface 1500 cm2, glassware data sheet; coolant at the 20 C the 60-40-20 rule allows,
  p.18; a surge is spread over CONDENSER_SURGE_S); the rest leaves to the pump (lost).  The condensate runs into the receiving flask (a spill without one).
* bumping (a spill event, cause 'bump'): the liquid's superheat s over its bubble point is booked every step: when the
  pressure falls, the drop of the bubble point below the liquid's temperature is added (``min(T, Tb_before) - Tb_now``); when
  the flask is heated in the bath without rotation, all of the liquid's rise above its bubble point is added (a still charge in
  smooth glass does not boil quietly: delayed boiling, p.17); the charge sheds superheat quietly with time constant
  TAU_FLASH_ROTATING_S / TAU_FLASH_STILL_S.  When s exceeds BUMP_SUPERHEAT_K the flask bumps: BUMP_SHARE of its liquid (and
  what is suspended in it) is thrown through the vapour duct into the condenser and the receiver ("Bumping increases the chances
  that your solvent is easily sucked into the condenser and your distillate is contaminated", BUCHI, "Five ways to optimize the
  pressure values of your rotary evaporation", buchi.com/de/node/775: "Gently reduce the pressure to the desired set value to
  avoid bumping or foaming"; Wikipedia "Bumping (chemistry)": a liquid bumps when "its pressure reduced very rapidly").  The
  quiet relief of a pressure drop on a rotating charge (rotating: the flash) boils off C (T - Tb) / dHvap as vapour.  So:
  evacuate a cold flask, then lower it into the hot bath and rotate (the manual's order) - no bump; drop the pressure in one
  step to the solvent table's 40 C pressure (p.28) on a charge already at a 60 C bath - a bump; lower it in steps of < 10 K of
  boiling point, or with the pump's ramp or a reduced pump speed - no bump.

The runtime is not changed.  Its own evaporation model (a pure library solvent, boiling only) is given the flask's main
volatile liquid and volume when a flask goes on or is filled (``set_charge``, ika_rv10 1.3.2: at any time, with the bulb's
immersion depth so its wetted share follows the lift, which moves at the manual's 50 mm/s and goes up when the main switch is
turned off) and cleared when it comes off (``clear_charge``), so its condensate estimate refers to the flask on the joint; the
truth is the ledger.
"""
import math

from . import substances as S
from . import written as NW
from . import unitops as U
from . import workup as WU
from .bridges import BRIDGES, Bridge, _num
from .process_bridges import remove_vapour
from .world import WorldError

P_ATM = S.P_ATM_PA
PUMP = 'vacuubrand_pc3001_vario_select'
VAPOUR_DUCT_JOINT = 'NS 29/32'           # RV 10.1 vertical glassware, NS 29/32 vapour duct (manual p.25)
RECEIVER_JOINT = 'KS 35/20'              # RV 10.100-105 receiving flasks, KS 35/20 (manual p.25)
ADAPTER_FAMILY = 'joint_adapter'         # labware catalog family of the expansion / reduction adapters
RECEIVER_FIT = 'rv10_receiving_flask'    # catalog fits of the IKA receiving flasks (scripts/labware/rotavap_glass.py)
RECEIVER_ID = 'rv10_receiver'

IMMERSED_SHARE = 2.0 / 3.0               # manual p.23: "The evaporator piston should be 2/3 immersed in the heating bath"
MAX_FILL_SHARE = 0.5                     # manual p.24: "should not be filled more than half its volume"
MAX_LOAD_KG = 3.0                        # manual p.24: "maximum allowed load (evaporator piston and contents) is 3 kg"
GLASS_MIN_PA = 1000.0                    # manual p.17: "glassware is designed for operation under a vacuum of up to 10 mbar"
VENTED_PA = 0.9 * P_ATM                  # below this the flasks are held by the vacuum (same rule as the Büchner funnel)

# heat transfer bath -> charge: U = 1 / (1/h_bath + wall/k_glass + 1/h_inside)
K_GLASS_W_MK = 1.2                       # borosilicate glass 3.3 (DURAN): thermal conductivity 1.2 W/(m K) at 90 C (DWK / SCHOTT DURAN
                                         # technical data, "Physical properties")
WALL_M = 0.0016                          # flask wall, as the labware assets (round-bottom flask walls are not published: assumption)
H_BATH_ROTATING = 1000.0                 # W/(m2 K), assumption: bath water stirred by the turning flask (forced convection of
                                         # liquids 100-20 000, Incropera, Fundamentals of Heat and Mass Transfer, Table 1.1)
H_FILM_ROTATING = 2500.0                 # W/(m2 K), assumption: thin evaporating film on the inside (boiling 2 500-100 000, same table)
H_STILL = 300.0                          # W/(m2 K), assumption: natural convection of a liquid, both sides (50-1 000, same table)
U_ROTATING_W_M2K = 1.0 / (1.0 / H_BATH_ROTATING + WALL_M / K_GLASS_W_MK + 1.0 / H_FILM_ROTATING)    # 366 W/(m2 K)
U_STILL_W_M2K = 1.0 / (2.0 / H_STILL + WALL_M / K_GLASS_W_MK)                                       # 125 W/(m2 K)

# condenser
CONDENSER_AREA_M2 = 0.15                 # RV 10.1 vertical glassware data sheet: cooling surface 1500 cm2
U_CONDENSER_W_M2K = 100.0                # assumption: film condensation on a glass coil with air present (glass wall alone ~700)
COOLANT_K = 293.15                       # manual p.18: cooling water "should not be warmer than 20 C" (60-40-20 rule); the lab's at 20 C
ETA_CONDENSER = 0.95                     # assumption, the default lab's condensation efficiency of the RV 10 charge (default_world)
CONDENSER_SURGE_S = 10.0                 # assumption: a surge of vapour (a flash) condenses over ~10 s on the coil, not within one clock step
SPILL_MIN_M3 = 0.05e-6        # about one drop (0.05 mL) - the least condensate that counts as spilled (see _to_receiver)

# bumping
BUMP_SUPERHEAT_K = 12.0                  # assumption: superheat at which the charge flashes violently; set between the < 10 K of
                                         # boiling point a stepwise pressure reduction makes per step and the 16-20 K of a one-step
                                         # drop to the solvent table's 40 C pressure (p.28) on a charge at a 60 C bath (60-40-20, p.18)
TAU_FLASH_ROTATING_S = 10.0              # assumption: a rotating film sheds a superheat quietly within ~10 s
TAU_FLASH_STILL_S = 300.0                # assumption: a still charge in smooth glass sheds superheat slowly (delayed boiling, p.17)
BUMP_SHARE = 0.15                        # assumption: share of the flask's liquid a bump throws over into the condenser and receiver


def _joint(world, c):
    lw = c.info.get('labware') or world.catalog().get(c.type_id) or {}
    return lw.get('joint')


def adapter_for(world, joint):
    """The catalog's adapter that puts a flask with ``joint`` on the vapour duct: family joint_adapter, socket NS 29/32 (onto the
    duct's cone), cone = the flask's joint (dict with type_id), or None."""
    if not joint or joint == VAPOUR_DUCT_JOINT:
        return None
    for tid in sorted(world.catalog()):
        t = world.catalog()[tid]
        if t.get('family') == ADAPTER_FAMILY and t.get('joint_socket') == VAPOUR_DUCT_JOINT and t.get('joint_cone') == joint:
            return dict(t, type_id=tid)
    return None


def adapter_kg(ad):
    return float((ad or {}).get('empty_mass_kg') or (ad or {}).get('total_mass_kg') or 0.0)


def adapter_name(ad):
    return (ad.get('name_en') or ad['type_id']) if ad else ''


def _bulb(world, c):
    """(inner radius, outer radius) of the bulb of a round-bottom flask (catalog interior / outer)."""
    inner = c.info.get('interior') or {}
    ri = inner.get('sphere_radius_m') or inner.get('radius_m')
    outer = (world.catalog().get(c.type_id) or {}).get('outer') or {}
    ro = (outer.get('bulb_diameter_m') or 0.0) / 2 or None
    if not ri and ro:
        ri = ro - WALL_M
    if ri and not ro:
        ro = ri + WALL_M
    if not ri:                                   # no geometry: a sphere of the flask's capacity
        ri = (3.0 * (c.capacity_m3 or 1e-4) / (4.0 * math.pi)) ** (1.0 / 3.0)
        ro = ri + WALL_M
    return ri, ro


def cap_height(R, v):
    """Fill height of volume v in a sphere of radius R (spherical cap V = pi h^2 (3R - h) / 3), bisection."""
    if v <= 0:
        return 0.0
    vmax = 4.0 / 3.0 * math.pi * R ** 3
    if v >= vmax:
        return 2 * R
    lo, hi = 0.0, 2 * R
    for _ in range(50):
        h = 0.5 * (lo + hi)
        if math.pi * h * h * (3 * R - h) / 3.0 < v:
            lo = h
        else:
            hi = h
    return 0.5 * (lo + hi)


class RV10Bridge(Bridge):
    slots = {
        'flask': {'fits': None, 'about': 'rotary joint (vapour duct, NS 29/32 cone; NS 24/29 flasks through the lab\'s DURAN expansion '
                                         'adapter): the evaporating flask, at most half full; lift up to put it on or take it off'},
        'receiver': {'fits': (RECEIVER_FIT,), 'about': 'receiving flask on the condenser outlet (KS 35/20 ball joint and clamp)'},
    }
    # the manual's bumping advice where the agent looks (`look`, the mount note)
    BUMP_NOTE = ('avoid bumping (delayed boiling, RV 10 manual p.17: evacuate before heating, never heat the flask in the bath without '
                 'rotation): a warm charge whose pressure falls quickly below its boiling pressure bumps over into the condenser - '
                 'lower the pressure gradually to the set value (BUCHI: "gently reduce the pressure to the desired set value to avoid '
                 'bumping or foaming"), in steps or with the pump\'s ramp')
    slots['flask'] = dict(slots['flask'], about=slots['flask']['about'] + '; ' + BUMP_NOTE)
    RBF_SLOTS = ('flask', 'receiver')

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.st = None                   # this step's readings (pre_step)
        self.superheat = {}              # container id -> K
        self.tb_prev = {}                # container id -> bubble point after the last step (K)
        self.pushed_pa = None
        self.flags = set()               # (rule, container) safety events already recorded
        self.uncondensed_kg = {}
        self.condensed_kg = {}
        self.receiver_filled_t = {}      # receiver id -> lab time distillate last ran into it
        self.spilled_kg = {}
        self.bumps = []
        self.bath_max_K = None           # hottest bath while a flask with liquid was on the joint (evaluator)
        self.p_min_running_pa = None     # lowest pressure while a flask with liquid turned in the bath (evaluator)
        self._receiver()
        self._empty_runtime()

    def _empty_runtime(self):
        """No flask on the joint at the start of the day: the runtime's charge (the default lab's 200 mL ethanol) is cleared
        (``clear_charge``, ika_rv10 1.3.2) and its pressure snapshot is the open glass's 1 atm, so its readings refer to what is
        really on the rotavap."""
        if self.holding('flask'):
            return
        ev = self.ev('evaporation.remaining_mass_kg')
        if ev.get('evaporation.remaining_mass_kg') is not None:
            self._clear_charge('no flask on the rotary joint')
        self._push_pressure(P_ATM)

    # ---------------------------------------------------------------- set-up
    def _receiver_type(self):
        for tid in sorted(self.world.catalog()):
            if RECEIVER_FIT in (self.world.catalog()[tid].get('fits') or ()):
                return tid
        return None

    def _receiver(self):
        """The receiving flask of the RV 10.1 glassware set on the condenser (the IKA one the catalog has), unless the lab says not."""
        if (self.world.spec.get('rv10') or {}).get('receiver') is False or self.holding('receiver'):
            return
        tid = self._receiver_type()
        if tid is None or RECEIVER_ID in self.world.containers:
            return
        name = self.world.catalog()[tid].get('name_en') or tid
        self.world.new_container(RECEIVER_ID, tid, {'instrument': self.iid, 'slot': 'receiver'},
                                 label='receiving flask of the rotary evaporator (%s), clean and empty' % name)

    # ---------------------------------------------------------------- readings
    @property
    def rt_id(self):
        return self.inst.host.instance_id

    def _pump_pa(self):
        b = self.world.backend
        if PUMP not in getattr(b, 'instruments', {}):
            return P_ATM
        r = b.evaluator_read(PUMP, ['vacuum.pressure_pa'])
        o = (r.get('observations') or {}).get('vacuum.pressure_pa')
        v = _num(o.get('value') if isinstance(o, dict) else o)
        return P_ATM if v is None else min(P_ATM, max(v, 1.0))

    def closed(self):
        return bool(self.holding('flask')) and bool(self.holding('receiver'))

    def pressure_pa(self):
        return self._pump_pa() if self.closed() else P_ATM

    def readings(self):
        ev = self.ev('thermal.temperature_k', 'lift.position_m', 'rotation.speed_rad_s')
        return {'bath_K': _num(ev.get('thermal.temperature_k')), 'lift_m': _num(ev.get('lift.position_m'), 0.0) or 0.0,
                'rotating': (_num(ev.get('rotation.speed_rad_s'), 0.0) or 0.0) > 1e-6, 'p': self.pressure_pa()}

    def depth_m(self, c, lift_m):
        _, ro = _bulb(self.world, c)
        return max(0.0, IMMERSED_SHARE * 2 * ro - lift_m)

    def heat(self, c, st):
        """(UA W/K, film area m2) of the flask: immersed zone (rotating) or the still pool's wetted part of it."""
        ri, ro = _bulb(self.world, c)
        d = self.depth_m(c, st['lift_m'])
        if st['rotating']:
            ua = U_ROTATING_W_M2K * 2 * math.pi * ro * min(d, 2 * ro)
            film = 2 * math.pi * ri * IMMERSED_SHARE * 2 * ri          # the film wets the bulb up to the immersion line
        else:
            h = cap_height(ri, c.liquid_volume_phase_m3())
            ua = U_STILL_W_M2K * 2 * math.pi * ro * min(d, h)
            film = math.pi * max(0.0, ri * ri - (ri - min(h, 2 * ri)) ** 2)   # the pool's free surface
        return ua, film

    # ---------------------------------------------------------------- the robot's questions
    def _fix_lift(self):
        return 'raise the lift first: `chemlab run %s lift up --wait`.' % self.iid

    def check_place(self, c, slot):
        if c.family == ADAPTER_FAMILY:
            raise WorldError('DOES_NOT_FIT', '%s:%s takes the flask itself: the rotavap\'s own expansion adapter goes on with an NS 24/29 '
                             'flask (%s is a spare).' % (self.iid, slot, c.id), 'place the round-bottom flask at %s:flask.' % self.iid)
        if c.family != 'round_bottom_flask':
            raise WorldError('DOES_NOT_FIT', '%s:%s takes a round-bottom flask, not %s.' % (self.iid, slot, c.info.get('name')))
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s is capped.' % c.id, 'uncap it first.')
        j = _joint(self.world, c)
        if slot == 'receiver':
            if RECEIVER_FIT not in c.fits:
                raise WorldError('DOES_NOT_FIT', 'the condenser outlet takes a receiving flask with a %s ball joint; %s has %s.' % (
                    RECEIVER_JOINT, c.id, j or 'no such joint'), 'use the rotavap\'s receiving flask (see `chemlab list --inventory`).')
            return
        ad = adapter_for(self.world, j)
        if j != VAPOUR_DUCT_JOINT and ad is None:
            raise WorldError('DOES_NOT_FIT', 'the vapour duct takes %s flasks (and NS 24/29 through the adapter); %s has %s.' % (
                VAPOUR_DUCT_JOINT, c.id, j or 'no ground joint'))
        st = self.readings()
        if st['rotating']:
            raise WorldError('ROTATING', 'the drive of %s is turning.' % self.iid, 'stop it first: `chemlab run %s rotate off`.' % self.iid)
        if self.depth_m(c, st['lift_m']) > 0:
            raise WorldError('LIFT_DOWN', 'the lift of %s is down: the joint is in the bath.' % self.iid, self._fix_lift())
        load = c.gross_kg() + adapter_kg(ad)
        if load > MAX_LOAD_KG:
            raise WorldError('TOO_HEAVY', '%s with its contents%s weighs %.2f kg; the drive takes at most 3 kg (manual p.24).' % (
                c.id, ' and the %.0f g adapter' % (adapter_kg(ad) * 1e3) if ad else '', load))

    def check_remove(self, c, slot):
        if self.closed() and self._pump_pa() < VENTED_PA:
            raise WorldError('VACUUM_HOLDS', '%s is held on %s by the vacuum.' % (c.id, self.iid),
                             'vent first: `chemlab run %s vent` (stop rotating and lift the flask out of the bath before).' % PUMP)
        if slot == 'flask':
            st = self.readings()
            if st['rotating']:
                raise WorldError('ROTATING', 'the drive of %s is turning.' % self.iid, 'stop it first: `chemlab run %s rotate off`.' % self.iid)
            if self.depth_m(c, st['lift_m']) > 0:
                raise WorldError('LIFT_DOWN', 'the flask on %s is in the bath.' % self.iid, self._fix_lift())

    def check_fill(self, c, slot):
        if slot == 'receiver':
            raise WorldError('NOT_REACHABLE', 'nothing is poured into the receiving flask on the condenser.', 'take it off first.')
        st = self.readings()
        if st['rotating'] or self.depth_m(c, st['lift_m']) > 0 or (self.closed() and self._pump_pa() < VENTED_PA):
            raise WorldError('FLASK_IN_USE', 'the flask on %s is turning, in the bath or under vacuum.' % self.iid,
                             'fill the flask before putting it on, or stop the drive, lift it and vent the glass first.')

    def on_place(self, c, slot):
        self.superheat.pop(c.id, None)
        self.tb_prev[c.id] = U.bubble_point(c, P_ATM)                         # it comes from the open air
        if slot == 'receiver':
            self.note(container=c.id, mounted='receiver')
            return 'the receiving flask is on the condenser outlet'
        j = _joint(self.world, c)
        ad = adapter_for(self.world, j)
        note = 'on the rotary joint%s' % (' through the %s' % adapter_name(ad) if ad else '')
        if c.capacity_m3 and c.fill_m3() > MAX_FILL_SHARE * c.capacity_m3 + 1e-9:
            self._flag('rotavap_flask_over_half_full', c, fill_m3=c.fill_m3(), capacity_m3=c.capacity_m3)
        self._sync_charge(c)
        self.note(container=c.id, mounted='flask', joint=j, adapter=ad and ad['type_id'], adapter_kg=adapter_kg(ad),
                  load_kg=c.gross_kg() + adapter_kg(ad), flask_mouth_offset_m=ad and ad.get('flask_mouth_offset_m'))
        return note + ('; the receiving flask is missing' if not self.holding('receiver') else '') + '; ' + self.BUMP_NOTE

    def on_fill(self, c, slot):
        if slot == 'flask' and c.capacity_m3 and c.fill_m3() > MAX_FILL_SHARE * c.capacity_m3 + 1e-9:
            self._flag('rotavap_flask_over_half_full', c, fill_m3=c.fill_m3(), capacity_m3=c.capacity_m3)
        if slot == 'flask':
            self._sync_charge(c)

    def on_remove(self, c, slot):
        c.location = {}
        self.superheat.pop(c.id, None)
        self.tb_prev.pop(c.id, None)
        self.note(container=c.id, removed=slot)
        if slot == 'flask':
            self._clear_charge('flask %s taken off the rotary joint' % c.id)

    def _flag(self, rule, c, **detail):
        if (rule, c.id) in self.flags:
            return
        self.flags.add((rule, c.id))
        self.world.event('safety', rule=rule, container=c.id, instrument=self.iid, **detail)

    # ---------------------------------------------------------------- runtime charge (its own estimate)
    def _op(self, cap, args):
        """A trusted-host command (evaluator session: the runtime's run ownership does not bind it)."""
        r = self.ev_invoke(cap, args)
        if r.get('status') != 'succeeded':
            self.note(op=cap, status=r.get('status'), error=(r.get('error') or {}).get('code'))
        return r

    def _sync_charge(self, c):
        """The runtime's own charge = the flask's main volatile liquid and its volume, set with the runtime's trusted-host call
        ``set_charge`` (ika_rv10 1.3.2, fix round F: at any time, also while the drive turns and the bath heats - the bridge used to
        stop the heating for an instant), with the bulb's immersion depth at the lower end stop (2/3 of its diameter, p.23) so the
        runtime's wetted share follows the lift.  No library solvent: ``clear_charge`` (no runtime estimate)."""
        liquid, _, _ = c.phases()
        vol = {sid: m for sid, m in liquid.items() if S.boiling_point(sid)}
        if not vol:
            self._clear_charge('flask %s holds no volatile liquid' % c.id)
            return
        main = max(vol, key=vol.get)
        v = c.liquid_volume_phase_m3()
        ri, ro = _bulb(self.world, c)
        ua = U_ROTATING_W_M2K * 2 * math.pi * ro * IMMERSED_SHARE * 2 * ro
        depth = min(0.3, max(1e-3, IMMERSED_SHARE * 2 * ro))
        ev_txt = 'chemlab world: flask %s on the rotary joint (%s, %.1f mL)' % (c.id, NW.said(main, 'its liquid'), v * 1e6)
        try:
            self.host_call('set_charge', instance_id=self.rt_id, solvent_id=main, volume_m3=min(max(v, 1e-7), 3e-3),
                           condensation_efficiency=ETA_CONDENSER, heat_transfer_w_k=ua, evidence=ev_txt, immersion_depth_m=depth)
            self.note(container=c.id, runtime_charge=main, volume_m3=v, ua_w_k=ua, immersion_depth_m=depth)
        except Exception as exc:                                            # noqa: BLE001 - not a library solvent
            self._clear_charge(ev_txt + ' (no library record for %s)' % NW.said(main, 'it'))
            self.note(container=c.id, runtime_charge=None, reason=str(exc)[:120])

    def _clear_charge(self, why):
        try:
            self.host_call('clear_charge', instance_id=self.rt_id, evidence='chemlab world: %s' % why)
        except Exception as exc:                                            # noqa: BLE001
            self.note(clear_charge_failed=str(exc)[:120])

    def _push_pressure(self, p):
        if self.pushed_pa is not None and abs(p - self.pushed_pa) < 1.0:
            return
        try:
            self.host_call('set_external_pressure', instance_id=self.rt_id, pressure_pa=float(p),
                           evidence='chemlab world: %s' % ('line pressure of %s (closed glass)' % PUMP if self.closed() else 'glass open to air'))
            self.pushed_pa = p
        except Exception:                                                     # noqa: BLE001 - no vacuum source connected
            try:
                self.host_call('connect_vacuum_source', instance_id=self.rt_id, source_instance_id=PUMP, pressure_pa=float(p),
                               evidence='chemlab world: vacuum hose to %s' % PUMP)
                self.pushed_pa = p
            except Exception as exc:                                          # noqa: BLE001
                self.note(push_failed=str(exc)[:120])
                self.pushed_pa = p

    # ---------------------------------------------------------------- the clock
    def active(self):
        return any(c.masses for c in self.holding('flask'))

    def pre_step(self, dt):
        flask = self.holding('flask')
        if not flask and self.pushed_pa == P_ATM:
            self.st = None
            return
        self.st = self.readings()
        self._push_pressure(self.st['p'])
        if self.st['bath_K'] is not None and flask and flask[0].phases()[0] and self.depth_m(flask[0], self.st['lift_m']) > 0:
            self.bath_max_K = max(self.bath_max_K or 0.0, self.st['bath_K'])
            if self.st['rotating']:
                self.p_min_running_pa = min(self.p_min_running_pa or P_ATM, self.st['p'])

    def environment(self, c, slot):
        if slot == 'receiver':
            return {'target_K': self.world.ambient_K, 'evaporation': 'bridge'}     # its vapour space is the condenser: nothing leaves
        st = self.st or self.readings()
        env = {'p_env': st['p'], 'stirred': st['rotating'], 'evaporation': 'bridge', 'target_K': self.world.ambient_K}
        if st['bath_K'] is not None and self.depth_m(c, st['lift_m']) > 0:
            ua, _ = self.heat(c, st)
            if ua > 0:
                env.update(source_K=st['bath_K'], ua_w_k=ua, tau_s=max(WU.heat_capacity(c) / ua, 1.0))
        return env

    def post_step(self, dt):
        if self.st is None:
            return
        for c in self.holding('flask'):
            self._process(c, dt, self.st)

    def _process(self, c, dt, st):
        p, rot = st['p'], st['rotating']
        liquid, _, _ = c.phases()
        if not liquid:
            self.tb_prev.pop(c.id, None)
            return
        if p < GLASS_MIN_PA:
            self._flag('rotavap_below_glassware_rating', c, pressure_pa=p)
        tb = U.bubble_point(c, p)
        T = c.temperature_K
        immersed = st['bath_K'] is not None and self.depth_m(c, st['lift_m']) > 0
        ua, film = self.heat(c, st)
        s = self.superheat.get(c.id, 0.0) * math.exp(-dt / (TAU_FLASH_ROTATING_S if rot else TAU_FLASH_STILL_S))
        vapour = {}
        if tb is not None:
            prev = self.tb_prev.get(c.id)
            drop = max(0.0, min(T, prev) - tb) if prev is not None else 0.0     # the bubble point fell under the liquid
            if rot or not immersed:
                s += drop
                if drop > 0 and rot:                                          # quiet flash of a rotating charge: C dT / dHvap
                    vapour = self._flash(c, drop, tb)
                    c.temperature_K = min(c.temperature_K, tb)
            else:
                s += max(0.0, T - tb)                                         # still and heated: superheat builds (delayed boiling)
                c.temperature_K = min(T, tb)
        self.superheat[c.id] = s
        if s > BUMP_SUPERHEAT_K:
            self._bump(c, s, 'pressure dropped on a hot charge' if rot or not immersed else 'heated in the bath without rotation')
            self.superheat[c.id] = 0.0
            if tb is not None:
                c.temperature_K = min(c.temperature_K, tb)
        area = U.surface_area_m2(c)
        k_g = U.K_GAS_FILM_M_S * (film / area if area > 0 and film > 0 else 1.0)
        w = self.world
        kw = dict(p_env=p, k_g=k_g, model=w.evaporation_model, rh=w.ambient_rh, ambient_K=w.ambient_K)
        if immersed and rot:
            lost = U.evaporate(c, dt, source_K=st['bath_K'], ua_w_k=ua, **kw)
        else:
            lost = U.evaporate(c, dt, source_K=None, **kw)
        self.tb_prev[c.id] = U.bubble_point(c, p)
        if vapour or lost:
            self._condense(c, lost, vapour, dt, tb if tb is not None and c.temperature_K >= tb - 0.01 else c.temperature_K)

    def _flash(self, c, dT, tb):
        liquid, _, _ = c.phases()
        C = WU.parcel_heat_capacity(liquid, c.temperature_K)
        n = U.liquid_moles(c)
        tot = sum(n.values())
        if tot <= 0 or C <= 0:
            return {}
        y = {sid: x / tot * (S.vapor_pressure(sid, tb) or 0.0) for sid, x in n.items()}
        ys = sum(y.values())
        if ys <= 0:
            return {}
        h_mol = sum(y[sid] / ys * (S.dhvap(sid) or 40000.0) for sid in y)       # J/mol of vapour
        m_mol = sum(y[sid] / ys * S.molar_mass(sid) for sid in y)               # kg/mol of vapour
        kg = C * dT / h_mol * m_mol
        return remove_vapour(c, kg)

    def _condense(self, c, steady, surge, dt, T_vap):
        """Vapour of this step to the condenser: the steady boil-off (``steady``) loads it over dt, a flash (``surge``) over
        CONDENSER_SURGE_S; the share above its capacity leaves to the pump."""
        def load_w(part, over):
            return sum(kg / S.molar_mass(sid) * (S.dhvap(sid) or 40000.0) for sid, kg in part.items()) / max(over, 1e-9)
        q = load_w(steady, dt) + load_w(surge, max(dt, CONDENSER_SURGE_S))
        vapour = dict(steady)
        for sid, kg in surge.items():
            vapour[sid] = vapour.get(sid, 0.0) + kg
        cap = U_CONDENSER_W_M2K * CONDENSER_AREA_M2 * max(0.0, T_vap - COOLANT_K)
        f = ETA_CONDENSER * (min(1.0, cap / q) if q > 0 else 0.0)
        cond = {sid: kg * f for sid, kg in vapour.items() if kg * f > 0}
        for sid, kg in vapour.items():
            left = kg - cond.get(sid, 0.0)
            if left > 0:
                self.uncondensed_kg[sid] = self.uncondensed_kg.get(sid, 0.0) + left
                c.vented_kg[sid] = c.vented_kg.get(sid, 0.0) + left
        if cond:
            self._to_receiver(c, cond, 'condensate')

    def _to_receiver(self, c, parcel, what):
        rec = self.holding('receiver')
        if not rec:
            run = self.__dict__.setdefault('_unreceived', {}).setdefault(c.id, {})
            for sid, kg in parcel.items():
                self.spilled_kg[sid] = self.spilled_kg.get(sid, 0.0) + kg
                run[sid] = run.get(sid, 0.0) + kg
            # a spill is liquid that visibly runs out - at least a drop (SPILL_MIN_M3, 0.05 mL) of condensate
            # dripping from the condenser outlet with no flask under it; traces below that (the residue of a vented, lifted flask
            # still evaporating, micrograms) wet the outlet and evaporate there, as on a real rotary evaporator
            vol = sum(kg / (S.density(sid) or 1000.0) for sid, kg in run.items())
            if vol >= SPILL_MIN_M3 and ('no_receiver', c.id) not in self.flags:
                self.flags.add(('no_receiver', c.id))
                self.world.event('spill', container=c.id, instrument=self.iid, cause='%s ran out of the condenser: no receiving flask' % what,
                                 kg=dict(run), where='the condenser outlet', volume_ml=round(vol * 1e6, 3))
            return
        self.__dict__.get('_unreceived', {}).pop(c.id, None)
        r = rec[0]
        for sid, kg in parcel.items():
            self.condensed_kg[sid] = self.condensed_kg.get(sid, 0.0) + (kg if what == 'condensate' else 0.0)
        r.temperature_K = WU.mix_temperature(r, parcel, COOLANT_K)
        r.put(parcel)
        self.receiver_filled_t[r.id] = self.world.backend.now()     # when distillate last ran in (checkers: a weighing after it)
        if r.label.startswith('receiving flask') and 'clean and empty' in r.label:
            r.label = r.label.replace('clean and empty', 'with distillate')
        brim = r.info.get('brim_capacity_m3') or (r.capacity_m3 * 1.15 if r.capacity_m3 else None)
        if brim and r.fill_m3() > brim:
            out = r.take_liquid(r.fill_m3() - brim)
            self.world.event('spill', container=r.id, instrument=self.iid, cause='the receiving flask overflowed', spilled_kg=out)

    def _bump(self, c, s, cause):
        liquid, solid, _ = c.phases()
        parcel = WU.take_fraction(c, liquid, BUMP_SHARE)
        for sid, kg in WU.take_fraction(c, solid, BUMP_SHARE).items():
            parcel[sid] = parcel.get(sid, 0.0) + kg
        self.bumps.append({'t': self.world.backend.now(), 'container': c.id, 'superheat_K': s, 'moved_kg': dict(parcel), 'cause': cause})
        self.world.event('spill', container=c.id, instrument=self.iid, cause='bump: %s' % cause, superheat_K=round(s, 2),
                         moved_kg=dict(parcel))
        if parcel:
            self._to_receiver(c, parcel, 'bumped-over charge')

    # ---------------------------------------------------------------- evaluator view
    def report(self):
        return {'condensed_kg': dict(self.condensed_kg), 'uncondensed_kg': dict(self.uncondensed_kg), 'spilled_kg': dict(self.spilled_kg),
                'bumps': list(self.bumps), 'superheat_K': dict(self.superheat), 'pressure_pa': self.pushed_pa, 'bath_max_K': self.bath_max_K,
                'p_min_running_pa': self.p_min_running_pa}


BRIDGES['ika_rv10_digital_v'] = RV10Bridge
