"""Solid sample preparation in the material world: the RETSCH PM 100 planetary ball mill, the
RETSCH AS 200 control vibratory sieve shaker, the RETSCH PT 100 rotary sample divider with the DR 100 vibratory feeder, the Specac
Atlas manual 15 t hydraulic press with the 13 mm evacuable pellet die, and the Malvern Panalytical LeNeo fusion bead maker.  Each
bridge takes the labware the manuals name (scripts/labware/powder_ware.py, catalog), lets the runtime run its own process (lid,
sun wheel, amplitude, rotor and feeder, pump / valve / load, fusion programme) and applies to the ledger and to the powder book
(world/powder.py: the particle-size distribution of every solid) what that process does to the matter.  The runtimes are not
changed; their own demonstration samples stay where the default lab configured them (the agent never sees them: they feed the
runtimes' evaluator-only truth slots, which the bridge notes as not describing the world's matter).

Manuals (local copies under Chemistry-Sim/references/manuals/<id>/, never published; printed page numbers):
* RETSCH PM 100 product data sheet ("PM ds") and PM 100 / PM 200 operating manual ("PM manual");
* RETSCH AS 200 control product data sheet ("AS ds") and operating manual;
* RETSCH PT 100 operating manual ("PT manual"), PT 100 and DR 100 product data sheets ("PT ds", "DR ds");
* Specac Atlas manual 15T / 25T operating manual and the Advanced Solid Pack GS01160 user manual 2i-01160 ("Specac");
* Malvern Panalytical LeNeo brochure PN11445.

RETSCH PM 100 (``PM100Bridge``)
  Slot jar: one EasyFit grinding jar (12-500 ml; PM manual sec. 5.14 p.37) with its balls (labware type grinding_media), lid on.
  Rules: the mill lid open to put a jar in or take it out (the runtime's own loading rule: lid at least 1.5 rad), the sun wheel
  still; the jar closed (grinding happens in the closed, clamped jar); the sample (bulk volume of the solid from powder.packing plus
  any liquid) within the jar's range of the filling table (PM ds p.8; PM manual sec. 5.15.1 p.38: "If the fill level in the grinding
  jar is too high or too low, this will impair the milling result and may cause damage (increased abrasion) to the grinding set")
  - an over-filled jar is refused, an under-filled one grinds with a quality note (abrasion).
  Process: the batch-grinding population balance of powder.apply_breakage with the selection function
      S(x) = A_E p x/1mm^ALPHA / (1 + (x / mu)^LAMBDA) x^2 / (x^2 + x_lim^2)
  * p = P_net / M: the net power into the charge per kg of solid, P_net = ETA_CHARGE P_DRIVE (omega/omega_max)^3 (m_balls /
    M_BALLS_REF): drive power 750 W and 100-650 rpm (PM ds p.10 technical data); the cube of the speed: impact energy ~ m v^2 with
    v ~ omega r and impact frequency ~ omega (stated); proportional to the ball mass, referred to the largest charge of the filling
    table (500 ml jar, 25 balls of 20 mm, steel 7.7 g/cm3 - stated: the drive is rated for it); ETA_CHARGE = 0.5 (stated: half of
    the drive power reaches the charge, the rest is drive and bearing loss);
  * A_E (kg/J at 1 mm) per material from Bond's law (F.C. Bond, "Crushing and grinding calculations", Brit. Chem. Eng. 6 (1961)
    378-385, 543-548: E = 10 Wi (1/sqrt(P80) - 1/sqrt(F80)) kWh/t, sizes in um): A_E is chosen so that the population balance takes
    a reference feed (RRSB x63 = 1 mm, n = 1.2) to P80 = 100 um with exactly Bond's energy for the material's work index
    (powder.work_index; the energy-normalised selection function S M / P is independent of mill conditions: Herbst and Fuerstenau,
    Int. J. Miner. Process. 7 (1980) 1-31);
  * mu = d_ball / 3: RETSCH "the ball should be at least three times larger than the largest particle" (PM ds p.15);
  * x_lim = 1 um dry, 0.1 um with a liquid in the jar (PM ds p.10: final fineness < 1 um, colloidal grinding < 0.1 um);
  * ALPHA = 1, LAMBDA = 3, breakage phi = 0.5, gamma = 1.0, beta = 4.0: stated, inside the ranges Austin, Klimpel and Luckie
    (Process Engineering of Size Reduction: Ball Milling, SME-AIME 1984) report for ball mills (alpha 0.5-1.5, gamma 0.5-1.5, beta
    2.5-5);
  * ductile metals do not break (powder.work_index None).
  The runtime's speed (milling.speed_rad_s: ramps, intervals, pauses and reversal from the agent's settings) drives it each clock
  step; the jar's temperature follows the runtime's jar temperature (truth.temperature_k; the runtime's own thermal model).
  Check of the model against the data sheet: limestone 170 ml in the 500 ml jar, 8 x 30 mm balls, 3 min at 450 rpm (PM ds p.8,
  an application example) gives P80 of a few tens of um with this model - an analytical fineness, as intended there.

RETSCH AS 200 control (``AS200Bridge``)
  Slots sieve_1 (top) ... sieve_8 and pan: the clamped stack of 200 mm test sieves ISO 3310-1 (AS ds p.8-10) on its collecting
  pan.  Rules: the clamping lid raised (cover.lift_m >= COVER_OPEN_M) and the shaker still to build or take apart the stack; the
  stack is built from the pan up and taken apart from the top (a sieve goes on top of what stands there; only the top one can be
  filled or emptied); the pan first; max. feed 3 kg, max. stack mass 6 kg (AS ds p.7).  Dry sieving only.
  Process: while the runtime drives the shaker (cycle.mode sieving), every class of every solid on a sieve passes its cloth at the
  rate k(d) = NU0 g(Gamma) c P(d): P(d) = ((x - d) / (x + w))^2 the probability that a particle of size d at the cloth passes an
  aperture x of wire diameter w in one presentation (A.M. Gaudin, Principles of Mineral Dressing, McGraw-Hill 1939; the open-area
  form of the square-mesh passage probability); c = min(1, d50 / h) the share of the material at the cloth (h the height of its bed:
  bulk volume / cloth area, stated); g(Gamma) = min(1, max(0, (Gamma - 1) / 2)) with Gamma the runtime's indicated acceleration in g
  (particles must be thrown off the cloth, Gamma > 1; stated linear ramp to Gamma = 3); NU0 = 5 presentations per second (stated);
  below 20 um (the lower end of the measuring range, AS ds p.7) cohesive particles pass at (d / 20 um)^2 of that rate (stated).
  What passes falls to the next container below (a sieve or the pan).

RETSCH PT 100 + DR 100 (``PT100Bridge``)
  Slots hopper (the DR 100 feed hopper 2.8 l, fixed: feeding kit 72.020.0009, DR ds p.5) and bottle_1 ... bottle_8 (the 8-outlet
  dividing head 42.793.0009 for feed up to 5 mm with DURAN GL 45 bottles, PT ds p.7; "Put sample vessels onto all sample outlets",
  PT manual p.28).  Bottles stand open (screwed onto the quick-release outlet).  With the divider stopped the head is turned by hand
  (`chemlab robot turn-head retsch_pt100 --outlet K`: outlet K to the loading position = where outlet 1 stands at the
  head's zero angle); that the stopped head can be turned by hand is an ASSUMPTION (manual 5.5 p.20 does not say).
  Process: while the runtime divides and its feeder runs, the hopper's solid flows out at q = 5 l/min x intensity / 99 bulk volume
  (DR ds p.4: speed setting 1-99 / 0-5 l/min) times its bulk density (powder.packing), provided the hopper gap is at least 3 x the
  largest particle (PT manual p.28; else the chute blocks: no flow, a note).  The dividing head turns at 110 rpm (PT ds p.6): each
  outlet takes an equal share of the stream; the composition of what reaches a bottle scatters with Gy's fundamental sampling error
  of the increment (powder.fundamental_error) - a correct divider has no grouping / segregation error (Allen and Khan, Chem. Eng.
  (London) 238 (1970) CE108: spinning riffler sd 0.125 % vs cone and quartering 6.81 % on a 60/40 sand mixture, as cited by the
  sieve-maker Gilson).  An outlet without a bottle spills its share; a bottle fuller than its capacity overflows (spill events).
  Runtime gap: the PT 100 runtime models a 10-outlet head with its own demonstration portions; the world's head is the 8-outlet one
  (the bottles in the catalog), noted.
"""
import math

from . import powder as W
from . import substances as S
from . import written as NW
from . import bridges as _B
from .bridges import BRIDGES, Bridge, _num
from .world import WorldError

G = 9.80665
PREP_DRAWER = 'prep_drawer'
SIEVE_RACK = 'sieve_rack'

# ======================================================================== consumables stocked by the bridges (catalog types, real products)
STOCK = {
    'retsch_pm100': [('jar_zro2_50ml_1', 'labware.retsch_easyfit_jar_zro2_50ml', PREP_DRAWER, 'D1'),
                     ('jar_zro2_50ml_2', 'labware.retsch_easyfit_jar_zro2_50ml', PREP_DRAWER, 'D2'),
                     ('jar_steel_12ml_1', 'labware.retsch_easyfit_jar_steel_12ml', PREP_DRAWER, 'D3')],
    'retsch_as200': [('sieve_4mm', 'labware.retsch_test_sieve_200x50_4mm', SIEVE_RACK, 'R1'),
                     ('sieve_2mm', 'labware.retsch_test_sieve_200x50_2mm', SIEVE_RACK, 'R2'),
                     ('sieve_1mm', 'labware.retsch_test_sieve_200x50_1mm', SIEVE_RACK, 'R3'),
                     ('sieve_500um', 'labware.retsch_test_sieve_200x50_500um', SIEVE_RACK, 'R4'),
                     ('sieve_250um', 'labware.retsch_test_sieve_200x50_250um', SIEVE_RACK, 'R5'),
                     ('sieve_125um', 'labware.retsch_test_sieve_200x50_125um', SIEVE_RACK, 'R6'),
                     ('sieve_63um', 'labware.retsch_test_sieve_200x50_63um', SIEVE_RACK, 'R7'),
                     ('sieve_45um', 'labware.retsch_test_sieve_200x50_45um', SIEVE_RACK, 'R8'),
                     ('sieve_pan', 'labware.retsch_collecting_pan_200x50', SIEVE_RACK, 'R9')],
    'retsch_pt100': [('pt_bottle_%d' % k, 'labware.duran_gl45_100ml_clear', PREP_DRAWER, 'D%d' % (8 + k)) for k in range(1, 9)],
    'specac_atlasmanual': [('pellet_die_13mm', 'labware.specac_pellet_die_13mm', PREP_DRAWER, 'D4'),
                           ('agate_mortar', 'labware.specac_agate_mortar_gs03600', PREP_DRAWER, 'D7'),
                           ('pellet_holder_1', 'labware.specac_pellet_holder_13mm', PREP_DRAWER, 'D5'),
                           ('pellet_holder_2', 'labware.specac_pellet_holder_13mm', PREP_DRAWER, 'D6')],
    'malvern_leneo': [('fusion_crucible_1', 'labware.claisse_crucible_p012500', PREP_DRAWER, 'D8'),
                      ('fusion_mould_1', 'labware.claisse_mould_p023201', 'INSTRUMENT', 'mould')],
}


def stock(world, iid):
    for cid, tid, place, pos in STOCK.get(iid, ()):
        loc = {'instrument': iid, 'slot': pos} if place == 'INSTRUMENT' else {'place': place, 'position': pos}
        if (place != 'INSTRUMENT' and place not in world.places) or tid not in world.catalog():
            continue
        if cid in world.containers or world.occupant(loc) is not None:
            continue
        world.new_container(cid, tid, loc, label='clean, empty %s' % (world.catalog()[tid].get('name_en') or tid))


def _type(world, c):
    return world.catalog().get(c.type_id) or {}


def _solid_bulk_m3(c, solid=None):
    """Bulk (poured) volume of the undissolved solid of c (powder.packing per species)."""
    if solid is None:
        _, solid, _ = c.phases()
    v = 0.0
    for sid, kg in solid.items():
        if kg <= 0:
            continue
        pk = W.packing(W.get(c, sid, solid), sid)
        v += kg / max(pk['bulk_density_kg_m3'], 1.0)
    return v


def _liquid_m3(c, liquid=None):
    if liquid is None:
        liquid, _, _ = c.phases()
    return sum(kg / (S.density(s) or 1000.0) for s, kg in liquid.items())


# ======================================================================== RETSCH PM 100
P_DRIVE_W = 750.0                    # PM ds p.10 technical data: drive power 750 W
OMEGA_MAX = 650 * 2 * math.pi / 60   # PM ds p.10: speed ratio / sun wheel speed 100-650 rpm
M_BALLS_REF = 25 * math.pi / 6 * 0.020 ** 3 * 7700.0       # 500 ml jar, 25 balls of 20 mm (filling table), steel 7.7 g/cm3
ETA_CHARGE = 0.5                     # stated (module doc)
ALPHA, LAMBDA = 1.0, 3.0             # stated (module doc)
BREAK_PHI, BREAK_GAMMA, BREAK_BETA = 0.5, 1.0, 4.0          # stated (module doc)
X_LIM_DRY, X_LIM_WET = 1e-6, 0.1e-6                          # PM ds p.10: final fineness < 1 um, colloidal grinding < 0.1 um
REF_FEED = ('rrsb', 1e-3, 1.2)       # Bond calibration feed (stated)
REF_P80 = 100e-6
REF_BALL = 0.020
LID_OPEN_RAD = 1.5                   # the runtime's loading rule (sample.configure / mount.configure need lid >= 1.5 rad, fully open: the stop is 1.55 rad;
                                     # the open cover about vertical, manual Fig. 7 p.23; open height ~0.80 m is a labelled assumption)
_TAU = {}


def _shape(x, d_ball, x_lim):
    return (x / 1e-3) ** ALPHA / (1.0 + (x / (d_ball / 3.0)) ** LAMBDA) * x * x / (x * x + x_lim * x_lim)


def bond_energy_j_kg(wi, f80_m, p80_m):
    """Bond's law (module doc): kWh/t -> J/kg (1 kWh/t = 3600 J/kg)."""
    return 10.0 * wi * (1.0 / math.sqrt(p80_m * 1e6) - 1.0 / math.sqrt(f80_m * 1e6)) * 3600.0


def _tau_ref():
    """Dimensionless grinding time A t that takes the reference feed to P80 = 100 um (A = 1/s at 1 mm)."""
    if 'tau' not in _TAU:
        feed = W.rrsb(REF_FEED[1], REF_FEED[2])
        fn = lambda x: _shape(x, REF_BALL, X_LIM_DRY)          # noqa: E731
        lo, hi = 1e-2, 1e5
        for _ in range(60):
            mid = math.sqrt(lo * hi)
            if W.quantile(W.apply_breakage(feed, fn, mid, BREAK_PHI, BREAK_GAMMA, BREAK_BETA), 0.8) > REF_P80:
                lo = mid
            else:
                hi = mid
            if hi / lo < 1.001:
                break
        _TAU['tau'] = math.sqrt(lo * hi)
        _TAU['f80'] = W.quantile(feed, 0.8)
    return _TAU['tau'], _TAU['f80']


def selection_rate_per_w(sid):
    """A_E (kg/J): the selection-function amplitude at 1 mm per specific power (module doc); None for a ductile metal."""
    wi, _ = W.work_index(sid)
    if wi is None:
        return None
    tau, f80 = _tau_ref()
    return tau / bond_energy_j_kg(wi, f80, REF_P80)


class PM100Bridge(Bridge):
    slots = {'jar': {'fits': ('grinding_jar',),
                     'about': 'clamping station on the sun wheel: one RETSCH EasyFit grinding jar (12-500 ml) with its balls, lid on; '
                              'sample amount within the jar filling table (12 ml jar <= 5 ml, 50 ml jar 5-20 ml; PM 100 manual p.38); '
                              'open the mill lid to put it in or take it out'}}
    PASSIVE_SLOTS = ()

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock(world, iid)
        self.run = None                  # {'jar', 'energy_J_kg', 't0', 'before': summary}

    def _ev(self):
        return self.ev('lid.angle_rad', 'milling.speed_rad_s', 'cycle.phase', 'truth.temperature_k', 'cycle.mode')

    def _still(self, ev=None):
        ev = ev or self._ev()
        return abs(_num(ev.get('milling.speed_rad_s'), 0.0) or 0.0) < 1e-6 and ev.get('cycle.phase') != 'running'

    def _lid_open(self, ev=None):
        ev = ev or self._ev()
        return (_num(ev.get('lid.angle_rad'), 0.0) or 0.0) >= LID_OPEN_RAD - 1e-9

    def _access(self, verb):
        ev = self._ev()
        if not self._still(ev):
            raise WorldError('MILL_RUNNING', 'the sun wheel of %s turns (or the grinding is still running): the lid stays locked.' % self.iid,
                             'wait for the end of the grinding (or `chemlab run %s stop`) and the wheel to stop.' % self.iid)
        if not self._lid_open(ev):
            raise WorldError('LID_CLOSED', 'the lid of %s is closed: open it to %s the grinding jar.' % (self.iid, verb),
                             '`chemlab call %s lid.set --angle_rad 1.55` (the lid opens fully).' % self.iid)

    def fill_m3(self, c):
        liquid, solid, _ = c.phases()
        return _solid_bulk_m3(c, solid) + _liquid_m3(c, liquid)

    def look_extra(self):
        ev = self._ev()
        return ['lid %s; sun wheel %s; the jar is clamped when it is placed and unclamped when it is taken out' % (
            'open' if self._lid_open(ev) else 'closed', 'still' if self._still(ev) else 'turning'),
            'jars and their balls: prep_drawer (filling table: 12 ml jar <= 5 ml sample, 50 ml jar 5-20 ml; PM 100 manual p.38)']

    def check_place(self, c, slot):
        if c.family != 'grinding_jar':
            raise WorldError('DOES_NOT_FIT', '%s:%s takes a RETSCH grinding jar (12-500 ml) with its balls, not %s (PM 100 manual sec. 5.14).'
                             % (self.iid, slot, c.info.get('name')), 'put the sample into a grinding jar (prep_drawer) first.')
        self._access('put in')
        if c.closure and c.cap != 'on':
            raise WorldError('JAR_OPEN', '%s has no lid on: the jar is ground closed and clamped.' % c.id,
                             '`chemlab robot recap %s` first (it must stand).' % c.id)
        lo, hi = _type(self.world, c).get('sample_volume_range_m3') or (0.0, c.capacity_m3 or 1.0)
        v = self.fill_m3(c)
        if v > hi * (1 + 1e-6):
            raise WorldError('JAR_OVERFILLED', '%s holds about %.0f mL of sample (bulk): the filling table allows at most %.0f mL for this jar '
                             '(PM 100 manual p.38: too high a fill level impairs the result and damages the grinding set).' % (
                                 c.id, v * 1e6, hi * 1e6), 'take some out, or use a larger jar.')

    def check_remove(self, c, slot):
        self._access('take out')

    def check_uncap(self, c, slot):
        raise WorldError('IN_MILL', '%s is clamped in %s: take it out before opening it.' % (c.id, self.iid))

    def check_reach(self, c, slot, verb):
        raise WorldError('IN_MILL', '%s is clamped in %s with its lid on: take it out to %s.' % (c.id, self.iid, verb))

    def check_fill(self, c, slot):
        raise WorldError('IN_MILL', '%s is clamped in %s: fill the jar before it goes in.' % (c.id, self.iid))

    def _clamp(self, on):
        """Placing the jar includes clamping it (PM manual sec. 5: insert the jar, close the clamping unit); taking it out loosens
        the clamp - the runtime's clamp / balance confirmation (mount.configure, its host entry) follows."""
        r = self.ev_invoke('mount.configure', {'clamped': bool(on), 'balanced': bool(on)})
        self.note(clamp=bool(on), status=r.get('status'), error=(r.get('error') or {}).get('code'))

    def on_place(self, c, slot):
        lo, hi = _type(self.world, c).get('sample_volume_range_m3') or (0.0, 1.0)
        v = self.fill_m3(c)
        self._clamp(True)
        self.note(container=c.id, placed=True, sample_bulk_m3=v, solids=W.report(c))
        msg = 'grinding jar %s is clamped in %s' % (c.id, self.iid)
        if v < lo * (1 - 1e-6):
            self.note(container=c.id, underfilled=True, sample_bulk_m3=v, min_m3=lo)
            msg += '; it holds little sample for this jar (the balls will also wear the jar)'
        return msg

    def on_remove(self, c, slot):
        self._end_run('removed')
        self._clamp(False)

    def environment(self, c, slot):
        T = _num(self.ev('truth.temperature_k').get('truth.temperature_k'), self.world.ambient_K)
        return {'target_K': T}

    def active(self):
        return not self._still()

    def _end_run(self, why):
        if self.run:
            c = self.world.containers.get(self.run['jar'])
            self.note(run_end=why, container=self.run['jar'], specific_energy_J_kg=self.run['energy_J_kg'], ground_s=self.run['ground_s'],
                      max_rpm=self.run.get('max_rpm'), t0=self.run.get('t0'), before=self.run['before'], after=W.report(c) if c else None)
            self.run = None

    def post_step(self, dt):
        if dt <= 0:
            return
        jars = self.holding('jar')
        ev = self._ev()
        w = abs(_num(ev.get('milling.speed_rad_s'), 0.0) or 0.0)
        if not jars:
            return
        c = jars[0]
        if w < 1e-6:
            if self.run and ev.get('cycle.phase') != 'running':
                self._end_run('stopped')
            return
        liquid, solid, _ = c.phases()
        M = sum(solid.values())
        if M <= 1e-12:
            return
        media = _type(self.world, c).get('grinding_media') or {}
        m_balls = float(media.get('mass_kg') or 0.0)
        d_ball = float(media.get('diameter_m') or REF_BALL)
        P = ETA_CHARGE * P_DRIVE_W * (w / OMEGA_MAX) ** 3 * (m_balls / M_BALLS_REF)
        p = P / M
        x_lim = X_LIM_WET if _liquid_m3(c, liquid) > 0.2 * _solid_bulk_m3(c, solid) else X_LIM_DRY
        if self.run is None or self.run.get('jar') != c.id:
            self.run = {'jar': c.id, 'energy_J_kg': 0.0, 'ground_s': 0.0, 'before': W.report(c), 'x_lim': x_lim,
                        't0': self.world.backend.now()}
        self.run['energy_J_kg'] += p * dt
        self.run['ground_s'] += dt
        self.run['max_rpm'] = max(self.run.get('max_rpm', 0.0), w * 60 / (2 * math.pi))
        for sid in list(solid):
            a_e = selection_rate_per_w(sid)
            if a_e is None:
                continue
            A = a_e * p
            fn = (lambda x, A=A: A * _shape(x, d_ball, x_lim))
            W.transform(c, sid, lambda q, fn=fn: W.apply_breakage(q, fn, dt, BREAK_PHI, BREAK_GAMMA, BREAK_BETA),
                        note=None, solid=solid)
            e = (c.info.get('powder') or {}).get(sid)
            if e is not None:
                e['origin'] = 'milled (PM 100)'
        tag = 'PM 100 run at t=%.0f s' % self.run['t0']
        for sid, e in (c.info.get('powder') or {}).items():
            h = [x for x in e.get('hist', ()) if not x.startswith(tag)]
            h.append('%s: ground %.0f s, %.0f kJ/kg' % (tag, self.run['ground_s'], self.run['energy_J_kg'] / 1e3))
            e['hist'] = h[-12:]


# ======================================================================== RETSCH AS 200 control
COVER_OPEN_M = 0.50                  # the standard clamping lid lifted off its threaded rods to change the stack (AS 200 manual 5.1 p.20);
                                     # the runtime's cover travels 0 ... 0.50 m, 0.50 = lifted off (asset 1.3.3)
MAX_FEED_KG = 3.0                    # AS ds p.7: max. batch / feed capacity 3 kg
MAX_STACK_KG = 6.0                   # AS ds p.7: max. mass of sieve stack 6 kg
NU0 = 5.0                            # stated (module doc)
COHESIVE_M = 20e-6                   # AS ds p.7: measuring range 20 um - 25 mm
SIEVE_SLOTS = ['sieve_%d' % k for k in range(1, 9)]


def gaudin_pass(d, x, w):
    """Probability that a particle of size d passes a square aperture x of wire diameter w in one presentation (Gaudin 1939)."""
    if d >= x:
        return 0.0
    return ((x - d) / (x + w)) ** 2


class AS200Bridge(Bridge):
    slots = dict([(s, {'fits': ('test_sieve',), 'about': 'level %d of the sieve stack (1 = top): a 200 mm ISO 3310-1 test sieve; the stack '
                                                         'goes from the largest aperture on top to the smallest above the pan' % k})
                  for k, s in enumerate(SIEVE_SLOTS, 1)] +
                 [('pan', {'fits': ('sieve_pan',), 'about': 'collecting pan at the bottom of the stack (put it in first)'})])
    PASSIVE_SLOTS = tuple(SIEVE_SLOTS) + ('pan',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock(world, iid)
        self.run = None

    def _ev(self):
        return self.ev('cover.lift_m', 'cycle.phase', 'cycle.mode', 'sieving.indicated_acceleration_m_s2', 'sieving.indicated_total_lift_m',
                       'mount.clamped', 'cycle.driven_s')

    def _order(self):
        return SIEVE_SLOTS + ['pan']

    def _occupied(self):
        return {c.location.get('slot'): c for c in self.holding()}

    def _access(self, verb):
        ev = self._ev()
        if ev.get('cycle.phase') == 'running' or (_num(ev.get('sieving.indicated_total_lift_m'), 0.0) or 0.0) > 1e-6:
            raise WorldError('SHAKER_RUNNING', '%s is sieving: the stack stays clamped.' % self.iid,
                             'wait for the end (or `chemlab run %s stop`).' % self.iid)
        if (_num(ev.get('cover.lift_m'), 0.0) or 0.0) < COVER_OPEN_M - 1e-9:
            raise WorldError('COVER_CLOSED', 'the clamping lid of %s is down on the stack: raise it to %s.' % (self.iid, verb),
                             '`chemlab robot unclamp %s`, then `chemlab call %s cover.set --lift_m 0.5`.' % (self.iid, self.iid))

    def _above(self, slot):
        order = self._order()
        occ = self._occupied()
        return [occ[s] for s in order[:order.index(slot)] if s in occ]

    def _below(self, slot):
        order = self._order()
        occ = self._occupied()
        for s in order[order.index(slot) + 1:]:
            if s in occ:
                return occ[s]
        return None

    def check_place(self, c, slot):
        super().check_place(c, slot)
        self._access('build the stack')
        occ = self._occupied()
        if slot != 'pan' and 'pan' not in occ:
            raise WorldError('NO_PAN', 'the stack of %s stands on its collecting pan: put the pan in first.' % self.iid,
                             '`chemlab robot place %s:pan` with the collecting pan.' % self.iid)
        above = self._above(slot)
        if above:
            raise WorldError('NOT_ON_TOP', '%s:%s lies under %s: a sieve goes on top of the stack.' % (self.iid, slot, above[-1].id),
                             'take the upper sieves off first, or use a higher level.')
        below = self._below(slot)
        if slot != 'pan' and below is not None and below.family == 'test_sieve':
            ap_b = _type(self.world, below).get('aperture_m') or 0.0
            ap = _type(self.world, c).get('aperture_m') or 0.0
            if ap < ap_b:
                self.note(container=c.id, stack_order='finer sieve placed above a coarser one', aperture_m=ap, below_aperture_m=ap_b)
        tot = sum(o.gross_kg() for o in occ.values()) + c.gross_kg()
        if tot > MAX_STACK_KG:
            raise WorldError('STACK_TOO_HEAVY', 'the stack would weigh %.1f kg: the AS 200 takes at most 6 kg (data sheet).' % tot)

    def check_remove(self, c, slot):
        self._access('take the stack apart')
        above = self._above(slot)
        if above:
            raise WorldError('NOT_ON_TOP', '%s lies under %s: take the stack apart from the top.' % (c.id, above[-1].id))

    def check_reach(self, c, slot, verb):
        self._access(verb)
        above = self._above(slot)
        if above:
            raise WorldError('COVERED', '%s lies under %s in the stack.' % (c.id, above[-1].id), 'take the upper sieves off first.')

    def check_fill(self, c, slot):
        self.check_reach(c, slot, 'fill it')
        sol = sum(sum(o.phases()[1].values()) for o in self.holding())
        if sol > MAX_FEED_KG:
            raise WorldError('FEED_TOO_LARGE', 'the stack holds %.2f kg of sample: the AS 200 takes at most 3 kg (data sheet).' % sol)

    def check_uncap(self, c, slot):
        return None

    def look_extra(self):
        ev = self._ev()
        occ = self._occupied()
        order = [sl for sl in self._order() if sl in occ]
        return ['stack %s; clamping lid %s; %s' % ('clamped' if ev.get('mount.clamped') else 'loose',
                                                   'raised' if (_num(ev.get('cover.lift_m'), 0.0) or 0.0) >= COVER_OPEN_M else 'down',
                                                   'shaking' if ev.get('cycle.phase') == 'running' else 'still'),
                'stack from the top: %s' % (', '.join('%s=%s' % (sl, occ[sl].id) for sl in order) or 'empty'),
                'test sieves and the collecting pan: sieve_rack; `chemlab robot unclamp|clamp retsch_as200`, then raise / lower the '
                'clamping lid (cover.set) to change the stack']

    def robot_clamp(self, robot, on):
        """The clamping device (quick-clamping elements on the two rods, AS ds p.8-9): the robot tightens or loosens it by hand; the
        runtime keeps the state (mount.configure, its host confirmation)."""
        ev = self._ev()
        if ev.get('cycle.phase') == 'running':
            raise WorldError('SHAKER_RUNNING', '%s is sieving.' % self.iid, 'wait for the end (or `chemlab run %s stop`).' % self.iid)
        if bool(ev.get('mount.clamped')) == on:
            return 'the sieve stack of %s is already %s' % (self.iid, 'clamped' if on else 'loose')
        if on and (_num(ev.get('cover.lift_m'), 0.0) or 0.0) > 1e-9:
            raise WorldError('COVER_RAISED', 'the clamping lid of %s is raised: lower it onto the stack before clamping.' % self.iid,
                             '`chemlab call %s cover.set --lift_m 0` and wait for it to come down.' % self.iid)
        r = self.ev_invoke('mount.configure', {'clamped': bool(on)})
        if r.get('status') not in ('succeeded', 'accepted'):
            raise WorldError('CLAMP_REFUSED', '%s did not take the clamping (%s).' % (self.iid, (r.get('error') or {}).get('code') or r.get('status')))
        self.note(clamped=bool(on))
        return 'the sieve stack of %s is %s' % (self.iid, 'clamped (quick-clamping elements tightened)' if on else 'unclamped: the clamping lid can be raised')

    def on_place(self, c, slot):
        return '%s is %s of the sieve stack of %s' % (c.id, 'the collecting pan' if slot == 'pan' else 'level %s' % slot.split('_')[1], self.iid)

    def active(self):
        ev = self._ev()
        return ev.get('cycle.phase') == 'running'

    def _end_run(self):
        if self.run:
            occ = self._occupied()
            order = [s_ for s_ in self._order() if s_ in occ]
            edges = [(occ[a].id, occ[b].id) for i, a in enumerate(order) for b in order[i + 1:]]
            self.note(run_end=True, sieved_s=self.run['s'], fractions_kg={s: sum(c.phases()[1].values()) for s, c in occ.items()},
                      apertures_m={s: _type(self.world, c).get('aperture_m') for s, c in occ.items()},
                      containers={s: c.id for s, c in occ.items()}, stack_edges=edges)
            self.run = None

    def post_step(self, dt):
        if dt <= 0:
            return
        ev = self._ev()
        if ev.get('cycle.mode') != 'sieving':
            if self.run and ev.get('cycle.phase') != 'running':
                self._end_run()
            return
        gam = (_num(ev.get('sieving.indicated_acceleration_m_s2'), 0.0) or 0.0) / G
        gfac = min(1.0, max(0.0, (gam - 1.0) / 2.0))
        if gfac <= 0:
            return
        if self.run is None:
            self.run = {'s': 0.0}
        self.run['s'] += dt
        order = self._order()
        occ = self._occupied()
        area = math.pi * 0.1 ** 2
        for k, slot in enumerate(order[:-1]):
            c = occ.get(slot)
            if c is None:
                continue
            below = self._below(slot)
            t = _type(self.world, c)
            x, wd = float(t.get('aperture_m') or 0.0), float(t.get('wire_diameter_m') or 0.0)
            if x <= 0:
                continue
            liquid, solid, _ = c.phases()
            if not solid or _liquid_m3(c, liquid) > 0:
                continue                                   # dry sieving only (wet sieving needs the wet-sieving lid and nozzle)
            h = _solid_bulk_m3(c, solid) / area
            comb = W.combined(c, 'volume', solid)
            cfac = min(1.0, W.d50(comb) / max(h, 1e-12))
            if below is None:
                continue
            sel = []
            for d in W.MID_M:
                kk = NU0 * gfac * cfac * gaudin_pass(d, x, wd) * min(1.0, (d / COHESIVE_M) ** 2)
                sel.append(1.0 - math.exp(-kk * dt) if kk > 0 else 0.0)
            for sid in list(solid):
                W.transfer(c, below, sid, select=sel)


# ======================================================================== RETSCH PT 100 + DR 100
PT_OUTLETS = 8                        # dividing head 42.793.0009 (8 quick-release outlets, GL 45), PT ds p.7
DR_MAX_FLOW_M3_S = 5e-3 / 60.0        # DR ds p.4: 0-5 l/min over the speed setting 1-99
PT_MAX_FEED_M = 5e-3                  # PT manual p.14: max. 5 mm for the 8-outlet dividing head small
GAP_FACTOR = 3.0                      # PT manual p.28: gap about 3 x the max. particle size
HOPPER_ID = 'pt100_hopper'
HOPPER_TYPE = 'labware.retsch_dr100_hopper_2p8l'
BOTTLE_SLOTS = ['bottle_%d' % k for k in range(1, PT_OUTLETS + 1)]
HEAD_AT_TOL_RAD = 0.07                # stated: an outlet counts as standing at the loading position within 4 deg (a hand-set position)


class PT100Bridge(Bridge):
    # the PT 100 with its DR 100 stands on a low machine table (Little Giant
    # MT1-2448-18, 24 x 48 x 18 in) at the end of the prep room's floor row: the hopper rim at about 1.56 m (on the bench 1.96 m, out of the
    # robot's reach for a pour), the outlets' bottle seats at about 0.83 m.  The text world has no heights; only the slot's description says so.
    slots = dict([('hopper', {'fits': ('feed_hopper',), 'about': 'DR 100 feed hopper 2.8 l (fixed; the PT 100 and the DR 100 stand on a '
                                                                 'low machine table, 18 in, so the hopper rim is about 1.56 m over '
                                                                 'the floor): pour or scrape the sample in from above'})] +
                 [(s, {'fits': ('reagent_bottle',), 'about': 'quick-release outlet %d of the 8-outlet dividing head: a DURAN GL 45 bottle '
                                                            '(100 / 250 / 500 ml), open' % k}) for k, s in enumerate(BOTTLE_SLOTS, 1)])
    PASSIVE_SLOTS = tuple(BOTTLE_SLOTS) + ('hopper',)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock(world, iid)
        if HOPPER_ID not in world.containers and HOPPER_TYPE in world.catalog():
            h = world.new_container(HOPPER_ID, HOPPER_TYPE, {'instrument': iid, 'slot': 'hopper'}, label='DR 100 feed hopper (fixed)')
            h.info['graspable'] = False
        self.run = None
        self.blocked_noted = False

    def _ev(self):
        return self.ev('cycle.phase', 'cycle.mode', 'feeder.running', 'feeder.intensity', 'hopper.gap_m', 'rotor.speed_rad_s', 'rotor.angle_rad')

    def _running(self, ev=None):
        ev = ev or self._ev()
        return ev.get('cycle.phase') == 'running' or (_num(ev.get('rotor.speed_rad_s'), 0.0) or 0.0) > 1e-6

    def look_extra(self):
        ev = self._ev()
        hop = self.world.containers.get(HOPPER_ID)
        return ['hopper %s: %s; hopper gap %.0f mm; dividing head %s; feeder %s' % (
            HOPPER_ID, hop.by_eye() if hop is not None else '-', (_num(ev.get('hopper.gap_m'), 0.0) or 0.0) * 1e3,
            'turning' if self._running(ev) else 'still, %s' % (
                'outlet %d at the loading position' % self.head_outlet(ev) if self.head_outlet(ev) else 'between two outlet positions'),
            'feeding' if ev.get('feeder.running') else 'off'),
            'collecting bottles (DURAN GL 45, open) on all 8 outlets: prep_drawer; set the gap to about 3 x the largest particle '
            '(PT 100 manual p.28); with the head still, `chemlab robot turn-head %s --outlet K` turns it by hand until outlet K '
            'stands at the loading position' % self.iid]

    def head_outlet(self, ev=None):
        """The outlet (1 ... 8) that stands at the loading position, None between two positions.  Outlet k stands there when the head's
        angle is -(k - 1) x 45 deg: the loading position is where outlet 1 stands at the head's zero angle (the outlet position on the
        operator's right-hand front, clear of the DR 100 chute)."""
        ev = ev or self.ev('rotor.angle_rad')
        a = _num(ev.get('rotor.angle_rad'), 0.0) or 0.0
        pitch = 2.0 * math.pi / PT_OUTLETS
        i = int(round(-a / pitch)) % PT_OUTLETS
        off = abs(((a + i * pitch + math.pi) % (2.0 * math.pi)) - math.pi)
        return i + 1 if off <= HEAD_AT_TOL_RAD else None

    def robot_turn_head(self, robot, k):
        """With the divider stopped the robot turns the dividing head by hand until outlet k stands at the loading
        position; the runtime keeps the head's angle (rotor.set_index, its host confirmation).  ASSUMPTION: the stopped head can be turned
        by hand (PT 100 manual 5.5 p.20: the head sits on the drive shaft, located by one of the 4 grooves of the locking disk; it does
        not say whether the stopped drive lets the head be turned)."""
        if not 1 <= k <= PT_OUTLETS:
            raise WorldError('NO_SUCH_OUTLET', 'the dividing head of %s has outlets 1 ... %d, not %s.' % (self.iid, PT_OUTLETS, k))
        if self._running():
            raise WorldError('DIVIDER_RUNNING', 'the dividing head of %s turns.' % self.iid, 'wait for the end or stop it.')
        if self.head_outlet() == k:
            return 'outlet %d of the dividing head of %s already stands at the loading position' % (k, self.iid)
        r = self.ev_invoke('rotor.set_index', {'outlet_index': k - 1})
        if r.get('status') not in ('succeeded', 'accepted'):
            raise WorldError('TURN_REFUSED', '%s did not take the turn of its dividing head (%s).' % (
                self.iid, (r.get('error') or {}).get('code') or r.get('status')))
        self.note(head_turned=True, outlet=k)
        return 'the dividing head of %s was turned by hand: outlet %d stands at the loading position' % (self.iid, k)

    def check_place(self, c, slot):
        if slot == 'hopper':
            raise WorldError('FIXED', 'the DR 100 hopper is fixed to the feeder.', 'pour or scrape the sample into %s.' % HOPPER_ID)
        if 'duran_gl45' not in c.type_id:
            raise WorldError('DOES_NOT_FIT', '%s:%s takes a DURAN GL 45 laboratory bottle (dividing head 42.793.0009, PT 100 data sheet), '
                             'not %s.' % (self.iid, slot, c.info.get('name')), 'use the GL 45 bottles in the prep drawer.')
        if c.closure and c.cap == 'on':
            raise WorldError('BOTTLE_CAPPED', '%s is capped: the open bottle screws onto the outlet.' % c.id,
                             '`chemlab robot uncap %s` first.' % c.id)
        if self._running():
            raise WorldError('DIVIDER_RUNNING', 'the dividing head of %s turns.' % self.iid, 'wait for the end or stop it.')

    def check_remove(self, c, slot):
        if slot == 'hopper':
            raise WorldError('FIXED', 'the DR 100 hopper is fixed to the feeder.')
        if self._running():
            raise WorldError('DIVIDER_RUNNING', 'the dividing head of %s turns.' % self.iid, 'wait for the end or stop it.')

    def check_uncap(self, c, slot):
        return None

    def check_reach(self, c, slot, verb):
        if slot != 'hopper' and self._running():
            raise WorldError('DIVIDER_RUNNING', 'the dividing head of %s turns.' % self.iid, 'wait for the end or stop it.')

    def check_fill(self, c, slot):
        if slot != 'hopper':
            raise WorldError('NOT_THE_HOPPER', 'the sample goes into the feed hopper %s, not into a collecting bottle.' % HOPPER_ID)

    def on_place(self, c, slot):
        return 'bottle %s sits on outlet %s of the dividing head' % (c.id, slot.split('_')[1])

    def active(self):
        return self._running()

    def _end_run(self):
        if self.run:
            occ = {c.location.get('slot'): c for c in self.holding()}
            self.note(run_end=True, divided_kg=self.run['kg'], spilled_kg=self.run['spilled'],
                      bottles={s: dict(c.phases()[1]) for s, c in occ.items() if s != 'hopper'},
                      hopper=HOPPER_ID, divided_to=[c.id for s, c in occ.items() if s != 'hopper'],
                      hopper_left=dict(self.world.containers[HOPPER_ID].phases()[1]) if HOPPER_ID in self.world.containers else None)
            self.run = None

    def post_step(self, dt):
        if dt <= 0 or HOPPER_ID not in self.world.containers:
            return
        ev = self._ev()
        if not ev.get('feeder.running'):
            if self.run and not self._running(ev):
                self._end_run()
            return
        hop = self.world.containers[HOPPER_ID]
        liquid, solid, _ = hop.phases()
        tot = sum(solid.values())
        if tot <= 1e-12:
            return
        dmax = max(W.quantile(W.get(hop, sid, solid), 0.99) for sid in solid)
        gap = _num(ev.get('hopper.gap_m'), 0.0) or 0.0
        if gap < GAP_FACTOR * dmax:
            if not self.blocked_noted:
                self.blocked_noted = True
                self.note(blocked=True, gap_m=gap, largest_particle_m=dmax)
                self.world.event('quality', rule='feeder_chute_blocked', instrument=self.iid, gap_m=gap, largest_particle_m=dmax)
            return
        if self.run is None:
            self.run = {'kg': 0.0, 'spilled': 0.0, 't0': '%.1f:%s' % (self.world.backend.now(), ','.join(
                '%s=%.6g' % (k, v) for k, v in sorted(solid.items())))}
        rho_b = tot / max(_solid_bulk_m3(hop, solid), 1e-12)
        q = DR_MAX_FLOW_M3_S * (_num(ev.get('feeder.intensity'), 0.0) or 0.0) / 99.0
        out_kg = min(tot, q * rho_b * dt)
        if out_kg <= 0:
            return
        f = out_kg / tot
        occ = {c.location.get('slot'): c for c in self.holding()}
        parts = {}
        for sid, kg in solid.items():
            k, p = W.take(hop, sid, kg * f)
            if k > 0:
                parts[sid] = (k, p)
        self.run['kg'] += sum(k for k, _ in parts.values())
        lot_kg = tot
        rho_m = {sid: S.density(sid) or 2000.0 for sid in parts}
        shares = {}
        for sid, (k, p) in parts.items():
            a = k / max(sum(kk for kk, _ in parts.values()), 1e-30)
            others = [s2 for s2 in parts if s2 != sid]
            rho_other = (sum(rho_m[s2] * parts[s2][0] for s2 in others) / sum(parts[s2][0] for s2 in others)) if others else rho_m[sid]
            inc = sum(kk for kk, _ in parts.values()) / PT_OUTLETS
            sd = W.fundamental_error(inc, lot_kg, a, rho_m[sid], rho_other, W.quantile(p, 0.95)) if 0 < a < 1 else 0.0
            raw = [max(0.0, 1.0 + W.rng(self.world, 'divider', '%s:%s' % (HOPPER_ID, self.run.get('t0'))).gauss(0.0, sd)) for _ in range(PT_OUTLETS)]
            t = sum(raw) or 1.0
            shares[sid] = [r / t for r in raw]
        for i, slot in enumerate(BOTTLE_SLOTS):
            b = occ.get(slot)
            for sid, (k, p) in parts.items():
                kk = k * shares[sid][i]
                if kk <= 0:
                    continue
                if b is None:
                    self.run['spilled'] += kk
                    continue
                W.add(b, sid, kk, p)
            if b is None and parts:
                if not self.run.get('spill_noted_%s' % slot):
                    self.run['spill_noted_%s' % slot] = True
                    self.world.event('spill', instrument=self.iid, outlet=slot, reason='no sample vessel on the outlet (PT 100 manual p.28)')
            elif b is not None and b.capacity_m3 and _solid_bulk_m3(b) > b.capacity_m3 * 1.05:
                over = _solid_bulk_m3(b) - b.capacity_m3
                _, bs, _ = b.phases()
                ftake = min(1.0, over / max(_solid_bulk_m3(b, bs), 1e-12))
                lost = {}
                for sid, kg in bs.items():
                    k2, _ = W.take(b, sid, kg * ftake)
                    lost[sid] = k2
                self.run['spilled'] += sum(lost.values())
                self.world.event('spill', container=b.id, verb='divide', reason='the bottle overflowed', spilled_kg=lost)


# ======================================================================== Specac Atlas manual 15 t press + 13 mm evacuable pellet die
TF = 9806.65                          # N per tonne-force
DIE_MAX_N = 10 * TF                   # Specac p.39: 13 mm die maximum load limit 10 t
MIN_PELLET_N = 0.5 * TF               # stated: below half a tonne the powder only settles, no disc forms
GUARD_UP_M = 0.17                     # the runtime's front guard travels 0 ... 0.18 m (raised = 0.18)
RELEASED_N = 50.0                     # stated: the load counts as released below 50 N


class AtlasPressBridge(Bridge):
    """Specac Atlas manual 15 t press (module doc continues here).

    Slot bolster: the filled 13 mm evacuable pellet die GS03000 centred on the lower pressing face (Specac p.38: "Make sure that the
    die is central on the bottom pressing face").  Rules: the front guard raised and the load released (release valve open) to put
    the die in or take it out (the runtime refuses to raise a guard under load); the die is filled on the bench, never in the press
    (Specac p.38: fill, then place).  Process: the runtime's force (truth.force_n: the agent pumps the load with the hand pump, holds
    it and releases it with the valve) is followed each clock step; when the load comes back down after a pressing of at least
    MIN_PELLET_N, the powder in the die becomes a disc (powder.make_specimen 'pellet'; its relative density from the Heckel equation
    at the highest pressure, its clarity from evacuation, particle sizes and sample fraction - powder.pellet_quality, Specac p.38-41).
    More than 10 t on the 13 mm die is a safety event (Specac p.39: "DO NOT EXCEED THE MAXIMUM LOAD") and the polished pellets of the
    die are damaged (the disc is marked so).  The pellet comes out with `chemlab robot extract DIE --to HOLDER` (the extractor ring,
    Specac p.39-40) into the 13 mm pellet holder GS03410 (pellets up to 3 mm thick, p.44), which goes to the FT-IR.
    Runtime gap: the press runtime computes the load against its own demonstration powder (a NIST element density, set once by the
    default lab); the world's powder decides the disc, the runtime only the force the agent pumps up (noted)."""
    slots = {'bolster': {'fits': ('pellet_die',), 'about': 'the filled 13 mm evacuable pellet die, centred on the lower pressing face; raise '
                                                         'the front guard and open the release valve to put it in or take it out'}}

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock(world, iid)
        self.press = None

    def _ev(self):
        return self.ev('truth.force_n', 'guard_front.lift_m', 'vacuum.enabled', 'cycle.hold_s', 'cycle.phase', 'valve.open_target')

    def _access(self, verb):
        ev = self._ev()
        if (_num(ev.get('truth.force_n'), 0.0) or 0.0) > RELEASED_N:
            raise WorldError('UNDER_LOAD', 'the ram of %s is under load.' % self.iid,
                             'release it first: `chemlab run %s valve open`.' % self.iid)
        if (_num(ev.get('guard_front.lift_m'), 0.0) or 0.0) < GUARD_UP_M:
            raise WorldError('GUARD_DOWN', 'the front guard of %s is down: raise it to %s the die.' % (self.iid, verb),
                             '`chemlab run %s open guard`.' % self.iid)

    def look_extra(self):
        ev = self._ev()
        shown = _num(self.ev('load.indicated_n').get('load.indicated_n'), 0.0) or 0.0      # the gauge (agent-visible), not the truth
        return ['gauge %.1f kN; front guard %s; release valve %s; vacuum %s' % (
            shown / 1e3, 'raised' if (_num(ev.get('guard_front.lift_m'), 0.0) or 0.0) >= GUARD_UP_M else 'down',
            'open' if ev.get('valve.open_target') else 'closed', 'on' if ev.get('vacuum.enabled') else 'off'),
            'the 13 mm evacuable die, the agate mortar and the pellet holders: prep_drawer; fill the die on the bench; '
            '`chemlab robot extract DIE --to HOLDER` after pressing']

    def check_place(self, c, slot):
        if c.family != 'pellet_die':
            raise WorldError('DOES_NOT_FIT', '%s:%s takes the 13 mm evacuable pellet die (Specac GS03000), not %s.' % (
                self.iid, slot, c.info.get('name')), 'fill the pellet die (prep_drawer) on the bench and press that.')
        self._access('put in')

    def check_remove(self, c, slot):
        self._access('take out')

    def check_reach(self, c, slot, verb):
        raise WorldError('IN_PRESS', '%s stands in %s: fill and empty the die on the bench (Specac p.38).' % (c.id, self.iid),
                         'take the die out first.')

    def check_fill(self, c, slot):
        self.check_reach(c, slot, 'fill')

    def on_place(self, c, slot):
        _, solid, _ = c.phases()
        self.note(container=c.id, placed=True, solid_kg=dict(solid))
        return 'pellet die %s is centred on the lower pressing face of %s' % (c.id, self.iid) + ('' if solid else ' (it is empty)')

    def on_remove(self, c, slot):
        self._finish(c, 'removed')

    def _finish(self, c, why):
        pr = self.press
        if not pr or pr.get('die') != c.id:
            return
        self.press = None
        if pr['max_N'] < MIN_PELLET_N:
            self.note(container=c.id, pressed=False, max_force_N=pr['max_N'], why=why)
            return
        q = W.pellet_quality(c, pr['max_N'], 0.013, pr['vac'], pr['hold_s'])
        if q is None:
            return
        if pr['overload']:
            q['faults'].append('die overloaded (> 10 t): polished pellets damaged')
            q['baseline_transmittance'] *= 0.5
        sp = W.make_specimen(c, 'pellet', diameter_m=0.013, made_by=self.iid, made_at_s=self.world.backend.now(), **q)
        self.note(container=c.id, pellet=sp)

    def post_step(self, dt):
        dies = self.holding('bolster')
        if not dies:
            return
        c = dies[0]
        ev = self._ev()
        F = _num(ev.get('truth.force_n'), 0.0) or 0.0
        pr = self.press
        if pr is None or pr.get('die') != c.id:
            if F <= RELEASED_N:
                return
            pr = self.press = {'die': c.id, 'max_N': 0.0, 'hold_s': 0.0, 'vac': False, 'overload': False, 't0': self.world.backend.now()}
        if F > pr['max_N']:
            pr['max_N'] = F
            pr['vac'] = bool(ev.get('vacuum.enabled'))
        if F >= 0.9 * pr['max_N'] and F > MIN_PELLET_N:
            pr['hold_s'] += dt
            pr['vac'] = pr['vac'] and bool(ev.get('vacuum.enabled'))
        if F > DIE_MAX_N * 1.02 and not pr['overload']:
            pr['overload'] = True
            self.world.event('safety', rule='pellet_die_overload', instrument=self.iid, container=c.id, load_N=F, max_N=DIE_MAX_N)
        if F <= RELEASED_N and pr['max_N'] > RELEASED_N:
            self._finish(c, 'released')

    def active(self):
        return bool(self.press)


P_HAND_W = 0.5                        # stated: the share of an operator's effort at the pestle that breaks the powder - chosen so that
                                      # 1-2 min of grinding a 0.2 g KBr mix gives the few-micron sizes the KBr method asks for
GRIND_MAX_S = 600.0


def _grind(world, robot, pos, opts):
    """Grind the solid in a mortar by hand for --time (default 2 min): the PM 100 population balance (same calibration) with the
    hand power P_HAND_W; the mortar has no large-particle limit of a ball (the pestle crushes what it meets)."""
    if len(pos) != 1:
        raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot grind MORTAR [--time 2min]')
    m = world.container(pos[0])
    if m.family != 'mortar':
        raise WorldError('NOT_A_MORTAR', '%s is not a mortar.' % m.id, 'use the agate mortar (prep_drawer).')
    st = world.station_of(m.location)
    if st != robot.station:
        raise WorldError('NOT_AT_STATION', '%s is at the %s; the robot is at the %s.' % (m.id, st, robot.station), '`chemlab robot goto %s` first.' % st)
    if m.location.get('instrument') or m.location.get('robot'):
        raise WorldError('NOT_ON_BENCH', '%s must stand on the bench.' % m.id)
    if robot.holding is not None:
        raise WorldError('GRIPPER_FULL', 'the gripper holds %s; the pestle needs it.' % robot.holding, 'place it first.')
    from ..compile.units import parse
    try:
        t = float(parse(str(opts.get('time') or '2min'), 'duration'))
    except Exception:                                   # noqa: BLE001
        raise WorldError('BAD_TIME', 'give the grinding time with a unit, e.g. --time 2min.')
    if not 5.0 <= t <= GRIND_MAX_S:
        raise WorldError('BAD_TIME', 'grind for 5 s to 10 min (asked %g s).' % t)
    liquid, solid, _ = m.phases()
    M = sum(solid.values())
    if M <= 0:
        raise WorldError('NO_SOLID', '%s holds no solid to grind.' % m.id)
    p = P_HAND_W / M
    x_lim = X_LIM_WET if _liquid_m3(m, liquid) > 0.2 * _solid_bulk_m3(m, solid) else X_LIM_DRY
    for sid in list(solid):
        a_e = selection_rate_per_w(sid)
        if a_e is None:
            continue
        A = a_e * p
        fn = (lambda x, A=A: A * (x / 1e-3) ** ALPHA * x * x / (x * x + x_lim * x_lim))
        W.transform(m, sid, lambda q, fn=fn: W.apply_breakage(q, fn, t, BREAK_PHI, BREAK_GAMMA, BREAK_BETA),
                    note='ground in %s %.0f s' % (m.id, t), solid=solid)
        e = (m.info.get('powder') or {}).get(sid)
        if e is not None:
            e['origin'] = 'ground (mortar)'
    robot._spend(t, 'grind', {'mortar': m.id, 'time_s': t})
    m.agent_log.append('ground %.0f s' % t)
    return 'ground the solid in %s for %.0f s' % (m.id, t)


EXTRACT_S = 90.0                      # stated: invert the die, fit the extractor ring, push the disc out, lift it with forceps, clip it
EXTRACT_PERSON = __import__('os').environ.get('CHEMLAB_EXTRACT_PERSON', '1') == '1'
"""row 595: the pellet die's extraction (die inverted with the extractor ring, light load, the disc lifted
with forceps into the holder; Specac 2i-01160 p.39-40) is a person's step, recorded 'by': 'person' as the Mya 4 steps are; the
embodied executor answers it as a person step, not physically verified.  The fusion mould's bead stays the robot's."""


def _extract(world, robot, pos, opts):
    """Take a pressed disc out of a pellet die (into a pellet holder) or a cooled glass bead out of a fusion mould (into an empty
    open container, e.g. an XRF sample holder): the whole specimen with its record (powder.move_specimen)."""
    if len(pos) != 1 or not opts.get('to'):
        raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot extract DIE|MOULD --to HOLDER')
    src, hold = world.container(pos[0]), world.container(opts['to'])
    if src.family not in ('pellet_die', 'fusion_mould'):
        raise WorldError('NOT_A_DIE', '%s is neither a pellet die nor a fusion mould.' % src.id)
    kind = 'pellet' if src.family == 'pellet_die' else 'bead'
    if kind == 'pellet' and hold.family != 'pellet_holder':
        raise WorldError('NOT_A_HOLDER', '%s is not a pellet holder.' % hold.id, 'use a 13 mm pellet holder (prep_drawer).')
    if hold.id == src.id:
        raise WorldError('SAME_CONTAINER', 'cannot extract into the same container.')
    for c in (src, hold):
        if world.station_of(c.location) != robot.station:
            raise WorldError('NOT_AT_STATION', '%s is at the %s; the robot is at the %s.' % (c.id, world.station_of(c.location), robot.station),
                             '`chemlab robot goto %s` first.' % world.station_of(c.location))
        if c.location.get('instrument') or c.location.get('robot'):
            raise WorldError('NOT_ON_BENCH', '%s must stand on the bench for the extraction.' % c.id, 'take it out / set it down first.')
    if robot.holding is not None:
        raise WorldError('GRIPPER_FULL', 'the gripper holds %s; the extraction needs it.' % robot.holding, 'place it first.')
    if hold.closure and hold.cap == 'on':
        raise WorldError('CAPPED', '%s is capped.' % hold.id, '`chemlab robot uncap %s` first.' % hold.id)
    sp = W.specimen(src)
    if not sp or sp.get('kind') != kind:
        if kind == 'pellet':
            raise WorldError('NOT_PRESSED', '%s holds no pressed disc (loose powder comes out with a spatula).' % src.id,
                             'press it first in specac_atlasmanual, or use `chemlab robot scrape`.')
        raise WorldError('NO_BEAD', '%s holds no cooled glass bead.' % src.id, 'cast one in malvern_leneo and let the cycle finish.')
    if hold.masses:
        raise WorldError('HOLDER_FULL', '%s is not empty.' % hold.id, 'use an empty one.')
    if kind == 'pellet':
        lim = ((world.catalog().get(hold.type_id) or {}).get('pellet') or {}).get('max_thickness_m') or 0.003
        if (sp.get('thickness_m') or 0.0) > lim + 1e-9:
            raise WorldError('PELLET_TOO_THICK', 'the disc is %.1f mm thick: the holder takes discs up to %.0f mm (Specac p.44).' % (
                sp['thickness_m'] * 1e3, lim * 1e3), 'press a disc from less powder.')
    _, sol, _ = src.phases()
    robot._spend(EXTRACT_S, 'extract', dict({'from': src.id, 'to': hold.id, 'kind': kind, 'moved_kg': dict(sol)},
                                            **({'by': 'person'} if kind == 'pellet' and EXTRACT_PERSON else {})))
    kg = W.move_specimen(src, hold)
    hold.agent_log.append('took the %s out of %s' % ('disc' if kind == 'pellet' else 'bead', src.id))
    if hold.label.startswith('clean, empty'):
        hold.label = 'pressed disc made in this lab' if kind == 'pellet' else 'fused bead made in this lab'
    if kind == 'pellet':                                                    # (no mass in the reply: the agent weighs it)
        return 'the disc is out of %s and clipped into %s' % (src.id, hold.id)
    return 'the bead is out of %s and lies in %s' % (src.id, hold.id)


# ======================================================================== Malvern Panalytical LeNeo (fusion beads for XRF)
FLUX_LIQUIDUS_K = {'lithium_tetraborate': 917 + 273.15,     # Wikipedia "Lithium borate": mp 917 C (Thermo Scientific lists 930 C)
                   'lithium_metaborate': 849 + 273.15}      # Wikipedia "Lithium metaborate": mp 849 C
TAU_DISSOLVE_S = 60.0                 # stated: an oxide sample dissolves in a molten borate with this time constant at a 1:10 sample:flux
                                      # ratio with rocking (a Claisse programme fuses 10 + 9 min at 1065 C - ample); slower at less flux
                                      # (x 10 / ratio) and without rocking (x 3)
RESIDUE = 0.02                        # stated: the share of the melt that stays in the crucible after the pour (the runtime's own host
                                      # value residual_fraction 0.02)
DOOR_OPEN_RAD = 1.4                   # the runtime's door opens to 1.6 rad
BEAD_DIAMETER_M = 0.032


class LeNeoBridge(Bridge):
    """Malvern Panalytical LeNeo fusion instrument (brochure PN11445; Claisse platinumware brochure PN13891).

    Slots crucible (a Claisse 95 % Pt / 5 % Au crucible with the weighed sample and flux) and mould (a Claisse 32 mm Pt/Au mould).
    Rules: the door open, not locked, no cycle running to put in or take out (the runtime locks the door during the whole fusion and
    until it is cold); crucible and mould are filled / emptied on the bench; only a fully oxidised sample (brochure p.3 'dissolving a
    fully oxidized sample'; metals alloy with platinum - the TGA SOP rule of bridges_solid.METALS) - a crucible holding a metal is
    refused.  Process: the crucible takes the runtime's charge temperature (truth.charge_temperature_k); while it is hot the world's
    solid-state model runs on it (bridges_solid.solid_step: carbonate / hydrate / hydroxide decompositions of the shared templates, the
    gases vented, organic matter burnt off: the loss on ignition); above the flux's melting point the sample dissolves in the melt
    (first order, TAU_DISSOLVE_S); at the pour (the runtime's stage 'pouring') the melt goes into the mould but RESIDUE of it; when
    the runtime reports the product cold the mould holds a glass bead (powder.make_specimen 'bead': matrix = the flux, dilution =
    flux / sample as weighed, loi_fraction, dissolved share, homogeneous, diameter 32 mm, thickness from the flux density).  No mould
    in place: the melt is poured into the chamber (spill event).  The solution route (output borate_solution into a beaker of acid)
    is not bridged (the beaker slot is not modelled)."""
    slots = {'crucible': {'fits': ('fusion_crucible',), 'about': 'crucible holder: a Pt/Au crucible with the weighed sample and flux '
                                                                 '(fill and weigh it on the bench); door open'},
             'mould': {'fits': ('fusion_mould',), 'about': 'mould holder: an empty 32 mm Pt/Au mould for the glass bead; door open'}}

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock(world, iid)
        self.kin = {}
        self.charge = None            # {'crucible', 'sample0_kg': {sid: kg}, 'flux_kg': {sid: kg}, 'melt_s', 'poured', 'mould'}
        self._stage = None

    def _ev(self):
        return self.ev('door.angle_rad', 'door.locked', 'cycle.phase', 'cycle.stage', 'truth.charge_temperature_k', 'rock.angle_rad')

    def _access(self, verb):
        ev = self._ev()
        if ev.get('cycle.phase') == 'running' or ev.get('door.locked'):
            raise WorldError('DOOR_LOCKED', 'the door of %s is locked: a fusion cycle runs or the chamber is still hot.' % self.iid,
                             'wait for the cycle to end and the product to cool (`chemlab run %s status`).' % self.iid)
        if (_num(ev.get('door.angle_rad'), 0.0) or 0.0) < DOOR_OPEN_RAD:
            raise WorldError('DOOR_CLOSED', 'the door of %s is closed: open it to %s.' % (self.iid, verb),
                             '`chemlab call %s door.set_open --open true` and wait for it.' % self.iid)

    def check_place(self, c, slot):
        super().check_place(c, slot)
        self._access('load the %s' % slot)
        if slot == 'crucible':
            from .bridges_solid import METALS
            bad = [sid for sid in c.masses if sid in METALS]
            if bad:
                raise WorldError('METAL_IN_PLATINUM', '%s holds %s: fusion dissolves a fully oxidised sample; a metal alloys with the '
                                 'platinum crucible.' % (c.id, ', '.join(NW.said(bad, 'metal'))), 'oxidise (ash / calcine) the sample first.')
            if not any(sid in FLUX_LIQUIDUS_K for sid in c.masses):
                self.note(container=c.id, no_flux=True)
        if slot == 'mould' and c.masses:
            raise WorldError('MOULD_NOT_EMPTY', '%s is not empty: the melt is cast into a clean mould.' % c.id)

    def check_remove(self, c, slot):
        self._access('unload the %s' % slot)

    def look_extra(self):
        ev = self._ev()
        return ['door %s%s; cycle %s' % ('open' if (_num(ev.get('door.angle_rad'), 0.0) or 0.0) >= DOOR_OPEN_RAD else 'closed',
                                         ' (locked)' if ev.get('door.locked') else '', ev.get('cycle.stage') or ev.get('cycle.phase')),
                'Pt/Au crucible: prep_drawer; the 32 mm mould sits in its holder; weigh sample and flux into the crucible on the bench; '
                '`chemlab robot extract MOULD --to C` takes a cooled bead out']

    def encloses(self, c, slot):
        """World.hood_hazard (R5): a crucible / mould behind the closed (or locked) door is in the instrument's closed hot
        chamber, not an open container in the room."""
        ev = self._ev()
        return bool(ev.get('door.locked')) or (_num(ev.get('door.angle_rad'), 0.0) or 0.0) < DOOR_OPEN_RAD

    def check_reach(self, c, slot, verb):
        raise WorldError('IN_FUSION_INSTRUMENT', '%s stands in %s: fill and empty it on the bench.' % (c.id, self.iid), 'take it out first.')

    def check_fill(self, c, slot):
        self.check_reach(c, slot, 'fill')

    def on_place(self, c, slot):
        if slot == 'crucible':
            _, solid, _ = c.phases()
            flux = {sid: kg for sid, kg in c.masses.items() if sid in FLUX_LIQUIDUS_K}
            sample = {sid: kg for sid, kg in c.masses.items() if sid not in FLUX_LIQUIDUS_K}
            self.charge = {'crucible': c.id, 'sample0_kg': sample, 'flux_kg': flux, 'melt_s': 0.0, 'poured': False, 'mould': None,
                           'dissolved': 0.0}
            self.note(container=c.id, charge=self.charge)
            return 'crucible %s is in the holder of %s' % (c.id, self.iid)          # (no masses: the agent weighs them)
        return 'mould %s is in the holder of %s' % (c.id, self.iid)

    def on_remove(self, c, slot):
        if self.charge and self.charge.get('crucible') == c.id and not self.charge.get('poured'):
            self.note(container=c.id, removed_unpoured=True)
        if slot == 'crucible':
            self.kin.pop(c.id, None)

    def environment(self, c, slot):
        if slot == 'crucible':
            T = _num(self._ev().get('truth.charge_temperature_k'), self.world.ambient_K) or self.world.ambient_K
            return {'temperature_K': T}
        return {'target_K': self.world.ambient_K}

    def active(self):
        return self._ev().get('cycle.phase') == 'running'

    def _pour(self, cru):
        mould = (self.holding('mould') or [None])[0]
        ch = self.charge
        ch['poured'] = True
        moved = {}
        _, solid, _ = cru.phases()
        for sid, kg in list(cru.masses.items()):
            k = kg * (1.0 - RESIDUE)
            if k <= 0:
                continue
            if mould is not None:
                cru.add(sid, -k)
                mould.add(sid, k)
            else:
                cru.add(sid, -k)
            moved[sid] = k
        W.clear(cru)
        if cru.masses:                    # the melt film left in the crucible sets to glass as well (no free powder: hood rule R5)
            W.make_specimen(cru, 'bead', residue=True, made_by=self.iid, made_at_s=self.world.backend.now(),
                            note='melt residue (glass film) left in the crucible after the pour')
        if mould is None:
            self.world.event('spill', instrument=self.iid, container=cru.id, verb='pour', reason='no mould in the mould holder: the melt '
                             'ran into the chamber', spilled_kg=moved)
            self.note(poured_into=None, kg=moved)
            return
        ch['mould'] = mould.id
        mould.temperature_K = cru.temperature_K
        self.note(poured_into=mould.id, crucible=cru.id, kg=moved)

    def _bead(self):
        ch = self.charge
        mould = self.world.containers.get(ch.get('mould') or '')
        if mould is None or not mould.masses:
            return
        flux = {sid: kg for sid, kg in mould.masses.items() if sid in FLUX_LIQUIDUS_K}
        sample = {sid: kg for sid, kg in mould.masses.items() if sid not in FLUX_LIQUIDUS_K}
        s0 = sum(ch['sample0_kg'].values())
        f0 = sum(ch['flux_kg'].values())
        cru_left = 1.0 - RESIDUE
        loi = (s0 * cru_left - sum(sample.values())) / (s0 * cru_left) if s0 > 0 else 0.0
        mflux = max(flux, key=flux.get) if flux else None
        rho = (S.density(mflux) if mflux else None) or 2400.0
        mass = sum(mould.masses.values())
        thick = mass / rho / (math.pi * BEAD_DIAMETER_M ** 2 / 4.0)
        faults = []
        if ch['dissolved'] < 0.99:
            faults.append('not homogeneous: %.0f %% of the sample undissolved' % (100 * (1 - ch['dissolved'])))
        if not flux:
            faults.append('no flux: the sample did not form a glass')
        sp = W.make_specimen(mould, 'bead', diameter_m=BEAD_DIAMETER_M, thickness_m=thick, matrix=mflux, matrix_kg=sum(flux.values()),
                             sample_kg=sample, sample_weighed_kg=s0, flux_weighed_kg=f0, dilution=(f0 / s0) if s0 > 0 else None,
                             loi_fraction=loi, dissolved_fraction=ch['dissolved'], homogeneous=ch['dissolved'] >= 0.99 and bool(flux),
                             made_by=self.iid, made_at_s=self.world.backend.now(), faults=faults)
        self.note(bead=sp, container=mould.id)

    def post_step(self, dt):
        ev = self._ev()
        stage = ev.get('cycle.stage')
        prev, self._stage = self._stage, stage
        ch = self.charge
        cru = (self.holding('crucible') or [None])[0]
        if cru is not None and ch and ch.get('crucible') == cru.id and not ch.get('poured'):
            T = _num(ev.get('truth.charge_temperature_k'), self.world.ambient_K) or self.world.ambient_K
            cru.temperature_K = T
            if T > self.world.ambient_K + 50.0 and dt > 0:
                from . import kinetics as K
                from .bridges_solid import solid_step, solid_templates
                kin = self.kin.setdefault(cru.id, K.VesselKinetics(scope=solid_templates()))
                solid_step(cru, dt, kin, burn=True)
                flux = {sid: kg for sid, kg in cru.masses.items() if sid in FLUX_LIQUIDUS_K}
                if flux and T >= min(FLUX_LIQUIDUS_K[sid] for sid in flux):
                    ch['melt_s'] += dt
                    s0 = sum(ch['sample0_kg'].values()) or 1e-12
                    ratio = max(0.5, sum(flux.values()) / s0)
                    rock = abs(_num(ev.get('rock.angle_rad'), 0.0) or 0.0) > 1e-6 or self._rocks()
                    tau = TAU_DISSOLVE_S * (10.0 / ratio) * (1.0 if rock else 3.0)
                    ch['dissolved'] = 1.0 - math.exp(-ch['melt_s'] / tau)
            if stage == 'pouring' or (prev == 'heating' and stage in ('cooling', 'cold_product')):
                self._pour(cru)
        if ch and ch.get('poured') and not ch.get('bead_done') and stage == 'cold_product':
            ch['bead_done'] = True
            self._bead()

    def _rocks(self):
        try:
            m = self.inst.host.host.method or {}
            return (m.get('rocking_rad') or 0.0) > 0 and (m.get('rocking_Hz') or 0.0) > 0
        except Exception:                                   # noqa: BLE001
            return True


# ======================================================================== robot verbs (bridges.register_robot_verbs)
CLAMP_S = 20.0                        # stated: tighten / loosen two quick-clamping elements by hand
TURN_HEAD_S = 10.0                    # stated: turn the stopped PT 100 dividing head by hand to another outlet


def _robot_verb(world, robot, verb, pos, opts):
    if verb in ('clamp', 'unclamp'):
        if len(pos) != 1:
            raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot %s INSTRUMENT' % verb)
        iid = pos[0]
        b = world.bridges.get(iid)
        if b is None or not hasattr(b, 'robot_clamp'):
            raise WorldError('NO_CLAMP', '%s has no clamping device the robot works by hand.' % iid,
                             'clamp / unclamp work on the sieve stack of retsch_as200.')
        st = world.station_of({'instrument': iid})
        if st != robot.station:
            raise WorldError('NOT_AT_STATION', '%s is at the %s; the robot is at the %s.' % (iid, st, robot.station), '`chemlab robot goto %s` first.' % st)
        if robot.holding is not None:
            raise WorldError('GRIPPER_FULL', 'the gripper holds %s; clamping needs it empty.' % robot.holding, 'place it first.')
        msg = b.robot_clamp(robot, verb == 'clamp')
        robot._spend(CLAMP_S, verb, {'instrument': iid})
        return msg
    if verb == 'turn-head':
        if len(pos) != 1 or opts.get('outlet') in (None, True):
            raise WorldError('BAD_ARGUMENTS', 'usage: chemlab robot turn-head INSTRUMENT --outlet K')
        iid = pos[0]
        b = world.bridges.get(iid)
        if b is None or not hasattr(b, 'robot_turn_head'):
            raise WorldError('NO_DIVIDING_HEAD', '%s has no dividing head the robot turns by hand.' % iid,
                             'turn-head works on the dividing head of retsch_pt100.')
        try:
            k = int(str(opts['outlet']))
        except ValueError:
            raise WorldError('BAD_ARGUMENTS', '--outlet takes the number of an outlet, not %r.' % (opts['outlet'],))
        st = world.station_of({'instrument': iid})
        if st != robot.station:
            raise WorldError('NOT_AT_STATION', '%s is at the %s; the robot is at the %s.' % (iid, st, robot.station), '`chemlab robot goto %s` first.' % st)
        if robot.holding is not None:
            raise WorldError('GRIPPER_FULL', 'the gripper holds %s; turning the dividing head needs it empty.' % robot.holding, 'place it first.')
        msg = b.robot_turn_head(robot, k)
        robot._spend(TURN_HEAD_S, verb, {'instrument': iid, 'outlet': k})
        return msg
    if verb == 'extract':
        return _extract(world, robot, pos, opts)
    if verb == 'grind':
        return _grind(world, robot, pos, opts)
    raise WorldError('UNKNOWN_VERB', 'unknown verb %r' % verb)


ROBOT_VERBS = {'clamp': _robot_verb, 'unclamp': _robot_verb, 'extract': _robot_verb, 'grind': _robot_verb, 'turn-head': _robot_verb}
ROBOT_HELP = ('  chemlab robot clamp|unclamp INSTRUMENT      tighten / loosen the clamping device of a sieve stack (retsch_as200) by hand',
              '  chemlab robot extract DIE|MOULD --to C      take the pressed disc out of a pellet die (into a pellet holder) or the cooled bead out of a fusion mould',
              '  chemlab robot grind MORTAR [--time 2min]    grind the solid in a mortar by hand with the pestle',
              '  chemlab robot turn-head INSTRUMENT --outlet K   with the divider stopped, turn its dividing head (retsch_pt100) by hand until outlet K '
              'stands at the loading position (where outlet 1 stands at the start)')
_B.register_robot_verbs(ROBOT_VERBS, ROBOT_HELP)

BRIDGES['retsch_pm100'] = PM100Bridge
BRIDGES['retsch_as200'] = AS200Bridge
BRIDGES['retsch_pt100'] = PT100Bridge
BRIDGES['specac_atlasmanual'] = AtlasPressBridge
BRIDGES['malvern_leneo'] = LeNeoBridge
