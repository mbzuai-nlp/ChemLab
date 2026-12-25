"""Distillation in the material world: the PILODIST 104 batch fractional distillation unit and the UIC KDL 1
BASIC short-path (wiped-film, molecular) still.  The matter, its vapour-liquid equilibrium and its movement are the world's
(world/vle.py); each runtime stays the instrument's controller and display, coupled through its trusted-host world interface
(pilodist_pilodist104 / uic_kdl1basic 1.0.2: world_attach, world_status, world_update - the built-in ideal models are not run).

Sources: PILODIST 104 data sheet (references/manuals/pilodist_pilodist104/datasheet__pilodist_104_mtb.pdf, p.2 "Technical Data":
flask size 6 l, charge volume 100 - 4000 ml, operating temperature 20 - 250 C, operating pressure 1000 - 0.1 mbar, separation
efficiency up to 90 theoretical plates; "a concentric-tube-column and a wire gauze trickling column (DN 25)"; "temperature controlled
oil bath"; DCD4001 "heating control for oil bath and heating mantle, automatic reflux control, vacuum control, fraction collector
control"), the PILODIST 104 product page (same folder: "a spider type automatic fraction collector with 6 receivers of 1 L volume
each"), the PILODIST company brochure (same folder, p.8: "large load ranges of 150 to 3,000 ml/H" for its distillation and recovery
columns); the UIC KDL1 product page (references/manuals/uic_kdl1basic/other__uic_kdl1_product_page.html: 0.01 m2 wiped heating
surface, up to 250 C, feed dosing vessel 0.25 l, vacuum pump to 0.05 mbar, cold trap filled by hand with liquid nitrogen or dry ice,
3 round-neck flasks each for distillate and concentrate of 0.1 l, "The system is operated manually", "up to two different cuts can be
taken without having to interrupt the distillation process in a vacuum") and the UIC laboratory brochure (same folder, p.3: KDL 1
BASIC typical feed rate 0.1 - 0.4 kg/h, temperatures up to 200 C, from 0.05 mbar, minimum sample 50 g, start-up minimum 15 min).
Every other number is a module constant with its reason.

PILODIST 104 (PilodistBridge).  Fixed parts of the instrument as ledger containers the robot cannot pick up:
* ``pilodist_boiler`` - the 6 l still pot in the oil bath: charged by pouring (the robot holds the bottle) while no run is running,
  the glass is vented and the pot is below CHARGE_MAX_K; 100-4000 ml (data sheet; more is a safety event, it overflows at the brim);
* ``pilodist_column`` - what the column and the reflux head hold up (not reachable);
* ``pilodist_receiver_0`` ... ``_5`` - the six 1 l receivers of the spider fraction collector, numbered as the collector's
  ``fraction.select`` index: a pipette reaches one when the system is vented and the collector is not delivering into it.
Each clock step (``post_step``): the runtime's bath temperature heats the pot through U A (oil bath -> immersed wetted bulb), the
bare upper half loses heat to the room; below the pot's bubble point (vle.bubble, the cited activity model) the charge warms, at it
the net heat boils off V = Q / dHvap of the vapour; the vapour goes into vle.BatchColumn (the runtime's column.configure: stages and
holdups - the lab's calibration of the fitted column; the default lab's untouched contract example of 3 stages is replaced by
DEFAULT_COLUMN), reflux fraction L/V from the runtime's divider, take-off only while a run is running and the collector selector
is not moving (the runtime's own rule), into the receiver the runtime has selected; the pot, the column holdup and the receivers are
pushed back to the runtime (boiler and head temperature, boil-up, the charge and every volume), so its display, its cut-volume
collector stepping and its end conditions follow the world.  A boil-up above the column's load limit (LOAD_MAX_ML_H, falling as the
square root of the pressure) floods it: a safety event, and the stages mix while it lasts.  Evaluator records: the cuts delivered into
each receiver and the time of its last distillate, the runs (method, start, end), the head-temperature trace, the peak load and the
hottest pot while a run was running.

KDL 1 BASIC (KDL1Bridge).  Fixed parts: ``kdl1_feed`` (the 0.25 l dosing vessel: poured into while stopped and vented),
``kdl1_film`` (the film on the evaporator wall, not reachable), ``kdl1_cold_trap``.  ``kdl1_distillate_0..2`` and ``kdl1_residue_0..2``
are the 0.1 l round-neck flasks (numbered as the runtime's bottle index; the runtime's selection says which two are on the valves).
the flasks come off.  Each hangs by its neck on an outlet arm's ground joint, held by a joint clip
(asset data, assets/expansion_batch03/t2_vacuum/uic_kdl1basic/geometry_manifest.json: port_distillate_k / port_concentrate_k 'flask NS
ground joint (nominal 0.1 L)', joint_clips 'amber plastic joint clips at the glass ground joints (photo of the unit)', receiver 2 'spare:
exchanged by the host after stop and venting'; UIC product page: '3 round-neck flasks each for distillate and concentrate (0.1 l
capacity/per flask)').  The joint size is not published (unknown).  A flask is taken off and put back only while the still is stopped,
vented and the wiper stands (the runtime's own exchange interlock, the same one the pipette has); off the still it is a round-bottom
flask (it stands in a cork ring); a run does not start with a selected outlet open; a stream that reaches an outlet without a flask is
spilled.
While the runtime is ready (running at its set points with the valves in place) the feed flows at the method's rate onto the film
(three cells in series, each passing its liquid on with time constant RESIDENCE_S / 3; vle.film_step: heat-limited boiling down
to the bubble point at the still pressure, then the molecular Langmuir flux through the vapour gap), vapour condenses on the internal condenser (vle.condensed_share) into the distillate flask on the
valve (as far as its partial pressure exceeds its vapour pressure at the condenser temperature), the rest is caught by the cold trap
(its capture share and capacity from the runtime's plant) or leaves to the pump; the film leaving the last cell runs into the residue
flask.  The feed, the actual feed rate and the flask volumes go back to the runtime.  A flask is reached by the pipette only when the still is stopped, vented and the wiper stands (the runtime's own exchange
interlock).
"""
import math

import numpy as np

from . import substances as S
from . import unitops as U
from . import vle as VLE
from . import workup as WU
from .bridges import BRIDGES, Bridge, _num
from .ledger import Container
from .world import WorldError

P_ATM = S.P_ATM_PA
VENTED_PA = 0.9 * P_ATM           # as world/bridges_rv10.py: below this the glass is under vacuum


def _part(world, cid, iid, slot, name, capacity_m3, label, empty_kg=0.0, about=None, graspable=False, family='instrument_vessel'):
    """A fixed part of an instrument as a ledger container (not in the labware catalog, not graspable).  ``graspable``:
    a part the operator takes off the instrument and puts back (the KDL 1 flasks) - the bridge's check_remove / check_place say when."""
    c = world.containers.get(cid)
    if c is not None:
        return c
    c = Container(cid, 'instrument_part.%s' % cid, capacity_m3=capacity_m3, empty_mass_kg=empty_kg, closure=None,
                  location={'instrument': iid, 'slot': slot}, label=label, temperature_K=world.ambient_K, family=family,
                  info={'graspable': bool(graspable), 'name': name, 'brim_capacity_m3': capacity_m3 * 1.08, 'interior': {}, 'part_of': iid})
    c.clock = world.backend.now
    c.two_phase = False                # a still pot / receiver mixes its liquids for the VLE (two liquid phases: not modelled here)
    world.containers[cid] = c
    return c


def _liquid_moles(c):
    liquid, _, _ = c.phases()
    return {sid: kg / S.molar_mass(sid) for sid, kg in liquid.items() if kg > 0}


def _to_kg(sids, mol):
    return {s: float(n) * S.molar_mass(s) for s, n in zip(sids, mol) if n > 0}


def _take(c, parcel):
    """Take {sid: kg} out of c (each species at most what c holds); returns what was taken."""
    out = {}
    for sid, kg in parcel.items():
        k = min(kg, c.mass(sid))
        if k > 0:
            c.add(sid, -k)
            out[sid] = k
    return out


def _vol_m3(c):
    return c.fill_m3()


def _cap_height(R, v):
    """Fill height of volume v in a sphere of radius R (spherical cap V = pi h^2 (3R - h) / 3), bisection."""
    if v <= 0:
        return 0.0
    if v >= 4.0 / 3.0 * math.pi * R ** 3:
        return 2 * R
    lo, hi = 0.0, 2 * R
    for _ in range(50):
        h = 0.5 * (lo + hi)
        if math.pi * h * h * (3 * R - h) / 3.0 < v:
            lo = h
        else:
            hi = h
    return 0.5 * (lo + hi)


# ======================================================================== PILODIST 104
PILODIST = 'pilodist_pilodist104'
BOILER_ID, COLUMN_ID = 'pilodist_boiler', 'pilodist_column'
RECEIVER_IDS = ['pilodist_receiver_%d' % k for k in range(6)]
FLASK_M3 = 6e-3                   # data sheet p.2: flask size 6 l
CHARGE_MIN_M3, CHARGE_MAX_M3 = 1e-4, 4e-3      # data sheet p.2: charge volume 100 - 4000 ml
RECEIVER_M3 = 1e-3                # product page: 6 receivers of 1 L volume each
BOILER_R_M = (3 * FLASK_M3 / (4 * math.pi)) ** (1.0 / 3.0)      # 0.1127 m: a sphere of the 6 l flask (bulb geometry not published)
BOILER_GLASS_KG = 1.2             # assumption: mass of a 6 l borosilicate round-bottom flask (not published for the PILODIST flask)
RECEIVER_GLASS_KG = 0.35          # assumption: a 1 l receiving flask
IMMERSION_DEPTH_M = BOILER_R_M    # assumption: the raised bath (runtime bath.lift_m at its 0.15 m working position) covers the flask to
                                  # its equator, the usual immersion of a round flask in a heating bath
WALL_M = 0.0025                   # assumption: wall of a 6 l round-bottom flask
H_OIL_W_M2K = 600.0               # assumption: circulated oil bath ("temperature controlled oil bath with product circulation", data
                                  # sheet); forced convection of a viscous silicone oil, the lower part of 100-20 000 W/(m2 K) (Incropera Table 1.1)
H_BOIL_W_M2K = 2500.0             # assumption: nucleate boiling inside, low end of 2 500-100 000 (Incropera Table 1.1)
H_STILL_W_M2K = 300.0             # assumption: natural convection of the charge before it boils (50-1 000, same table)
K_GLASS = 1.2                     # borosilicate 3.3, W/(m K) (as bridges_rv10)
U_BOIL_W_M2K = 1.0 / (1.0 / H_OIL_W_M2K + WALL_M / K_GLASS + 1.0 / H_BOIL_W_M2K)       # 241 W/(m2 K)
U_HEAT_W_M2K = 1.0 / (1.0 / H_OIL_W_M2K + WALL_M / K_GLASS + 1.0 / H_STILL_W_M2K)      # 141 W/(m2 K)
H_LOSS_W_M2K = 10.0               # assumption: the flask's bare upper half (above the bath, wetted inside by condensing vapour) to the room:
                                  # free convection of air + radiation, mid of 2-25 W/(m2 K) for free convection of gases (Incropera Table 1.1);
                                  # unitops' 28 W/(m2 K) was measured on a small open jar of water (with its evaporation, Conti et al. 2014)
BOIL_BAND_K = 0.5                 # numerical: a charge within 0.5 K of its bubble point counts as boiling (nucleate boiling inside)
CHARGE_MAX_K = 313.15             # assumption: the pot is charged at most at 40 C (a warm flask flashes volatile solvent out of the neck)
SAMPLE_MAX_K = 323.15             # assumption: the pot is sampled with a pipette at most at 50 C
BATH_TAU_S = 600.0                # assumption: first-order heat-up of the oil bath (the runtime's bath model): a few litres of silicone oil
                                  # (~7 kJ/K) on a ~1.5 kW heater rise ~0.2 K/s, i.e. ~150 K in 10-15 min (heater and volume not published)
LOAD_MAX_ML_H = {'wire_gauze': 3000.0, 'concentric_tube': 600.0}
                                  # flooding limit as liquid load: wire gauze = the top of PILODIST's load range 150-3 000 ml/h (company
                                  # brochure p.8); concentric tube = assumption (built for small loads and low holdup, no figure published).
                                  # Under vacuum the limit falls as sqrt(P / 1 atm): a packed column floods at a constant F-factor
                                  # u sqrt(rho_V), so the vapour mass it carries scales with sqrt(rho_V) ~ sqrt(P) (assumption: the F-factor
                                  # rule of packed-column capacity at the load range's 1 atm value)


def flood_load_ml_h(column_type, P):
    return LOAD_MAX_ML_H.get(column_type, 3000.0) * math.sqrt(min(max(P, 1.0), P_ATM) / P_ATM)
DEFAULT_COLUMN = dict(column_type='wire_gauze', effective_stages=25, stage_holdup_mol=0.01, condenser_holdup_mol=0.03,
                      configuration_reviewed=True)
                                  # assumption (the lab's calibration of its column, entered by column.configure): a DN25 wire-gauze bed of
                                  # ~1 m at an HETP of ~4 cm = 25 theoretical stages (within the data sheet's "up to 90"), ~1 ml (0.01 mol of
                                  # a 100 ml/mol solvent) of liquid holdup per stage, 3 ml in the reflux head
CONTRACT_EXAMPLE_STAGES = 3       # the runtime's contract-example column (default lab set-up), replaced by DEFAULT_COLUMN

ABOUT_BOILER = ('the 6 l still pot in the oil bath (data sheet: charge 100-4000 ml).  Charge it by pouring while no run is running, '
                'the system is vented and the pot is cool; set the DCD4001 method first if it must change (method, then start).  '
                'Sampled with the pipette when stopped, vented and below 50 C')
ABOUT_RECEIVER = ('receiver %d of the spider fraction collector (1 l; `chemlab run pilodist_pilodist104 fraction %d` sends the take-off '
                  'here; the collector moves on by itself when the method\'s cut volume is reached).  A GL45 bottle screwed into its cap on '
                  'the distributor, which is open only through the distillate inlet port (8.8 mm): a pipette or syringe does not go in there.  '
                  'It is unscrewed and taken off the collector (the cap stays on the distributor) while no run is running and the system is '
                  'vented, sampled where it stands, and screwed back onto its own cap; a run starts only with all six receivers on')
# as the KDL 1 flasks: the receivers come off the collector.  Geometry
# (Chemistry-Sim/assets/expansion_batch03/t2_vacuum/pilodist_pilodist104/geometry_manifest.json): receiver_k = '1 L fraction receiver,
# GL45 laboratory bottle shape' on the receiver shelf; receiver_cap_k 'GL45 blue cap (with inlet hole)'; port_receiver_k the inlet tube into
# the cap, collision radius 4.4 mm.  So the bottle is open to the room only through that port while it is on.
RECEIVER_FIT = 'pilodist_receiver'
RECEIVER_PORT_BORE_M = 0.0088     # asset: port_receiver_k collision cylinder radius 0.0045 m (bore 4.4 mm radius, engineering estimate)


class PilodistBridge(Bridge):
    slots = dict({'boiler': {'fits': (), 'about': ABOUT_BOILER},
                  'column': {'fits': (), 'about': 'the column (DN 25) and reflux head: their liquid holdup (not reachable)'}},
                 **{'receiver_%d' % k: {'fits': (RECEIVER_FIT,), 'about': ABOUT_RECEIVER % (k, k)} for k in range(6)})
    PASSIVE_SLOTS = tuple(['boiler', 'column'] + ['receiver_%d' % k for k in range(6)])
    RECEIVER_SLOTS = tuple('receiver_%d' % k for k in range(6))

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.boiler = _part(world, BOILER_ID, iid, 'boiler', 'PILODIST 104 still pot (6 l)', FLASK_M3,
                            'still pot of the PILODIST 104 (6 l flask in the oil bath), empty', BOILER_GLASS_KG)
        self.column_c = _part(world, COLUMN_ID, iid, 'column', 'PILODIST 104 column and reflux head holdup', 2e-4,
                              'column and reflux head of the PILODIST 104 (their liquid holdup)')
        self.receivers = [_part(world, rid, iid, 'receiver_%d' % k, 'PILODIST 104 receiver %d (1 l)' % k, RECEIVER_M3,
                                'receiver %d of the PILODIST 104 fraction collector, clean and empty' % k, RECEIVER_GLASS_KG,
                                graspable=True, family='reagent_bottle')
                          for k, rid in enumerate(RECEIVER_IDS)]
        for c in self.receivers:          # a GL45 bottle that comes off the collector and stands on any pad
            c.fits = (RECEIVER_FIT,)
        self.col = None
        self.col_cfg = None
        self.st = None
        self.V = 0.0
        self.flags = set()
        self.cuts = {k: {} for k in range(6)}           # receiver -> {sid: kg} delivered (evaluator)
        self.last_delivery = {}                         # receiver -> lab time of its last distillate (evaluator: a sample taken later is final)
        self.runs = []                                  # run records: start/end, method, head temperature trace (evaluator)
        self.head_trace = []                            # (t, T_head, receiver, V) every 30 s while boiling (evaluator)
        self._last_trace = -1e9
        self.peak_load_ml_h = 0.0
        self.pot_max_running_K = None                   # hottest pot while a run was running (evaluator: heat-sensitive charges)
        self._col_key = None
        self._attach()

    # ---------------------------------------------------------------- runtime coupling
    @property
    def rt_id(self):
        return self.inst.host.instance_id

    def _attach(self):
        try:
            r = self.host_call('world_attach', instance_id=self.rt_id, bath_tau_s=BATH_TAU_S,
                               evidence='chemlab material world: the pot, column holdup and receivers are world containers')
            self.note(attached=r)
        except Exception as exc:                                                    # noqa: BLE001
            self.note(attach_failed=str(exc)[:200])
            return
        st = self.status()
        col = (st or {}).get('column') or {}
        if not col or (col.get('effective_stages') == CONTRACT_EXAMPLE_STAGES and col.get('column_type') == 'concentric_tube'):
            r = self.ev_invoke('column.configure', dict(DEFAULT_COLUMN))
            self.note(column_configured=dict(DEFAULT_COLUMN), status=r.get('status'), error=(r.get('error') or {}).get('code'))
        self._push()

    def status(self):
        try:
            return self.host_call('world_status', instance_id=self.rt_id)
        except Exception as exc:                                                    # noqa: BLE001
            self.note(status_failed=str(exc)[:160])
            return None

    def _push(self):
        liq = self.boiler.liquid_volume_phase_m3()
        vols = [_vol_m3(c) for c in self.receivers]
        n_b = sum(_liquid_moles(self.boiler).values())
        n_f = sum(sum(_liquid_moles(c).values()) for c in self.receivers)
        head = self.col.T_head if self.col is not None else self.world.ambient_K
        try:
            self.host_call('world_update', instance_id=self.rt_id, charged=liq > 1e-7, boiler_volume_m3=liq, fraction_volumes_m3=vols,
                           boiler_temperature_k=self.boiler.temperature_K, top_temperature_k=head, boilup_mol_s=self.V,
                           boiler_mol=n_b, fractions_mol=n_f)
        except Exception as exc:                                                    # noqa: BLE001
            self.note(update_failed=str(exc)[:160])

    # ---------------------------------------------------------------- the robot's questions
    def check_place(self, c, slot):
        if slot not in self.RECEIVER_SLOTS:
            raise WorldError('FIXED_PART', '%s:%s is a fixed part of the PILODIST 104 (%s), not a place for a container.' % (
                self.iid, slot, self.slots[slot]['about'].split(':')[0].split('(')[0].strip()),
                'pour into %s; the receivers come off the collector to be sampled (chemlab robot look %s).' % (BOILER_ID, self.iid))
        k = int(slot.split('_')[1])
        if c.id != RECEIVER_IDS[k]:
            raise WorldError('DOES_NOT_FIT', 'the cap of %s:%s on the distributor takes its own receiver %s (GL45), not %s.' % (
                self.iid, slot, RECEIVER_IDS[k], c.id))
        self._interlock(self.status() or {}, 'the collector')

    def check_remove(self, c, slot):
        if slot not in self.RECEIVER_SLOTS:
            raise WorldError('FIXED_PART', '%s is part of the PILODIST 104 and stays on it.' % c.id,
                             'take liquid out of the still pot with the pipette when it is cool.')
        self._interlock(self.status() or {}, c.id)

    def on_remove(self, c, slot):
        self.note(receiver_off=c.id, slot=slot)
        self._push()
        return None

    def on_place(self, c, slot):
        self.note(receiver_on=c.id, slot=slot)
        self._push()
        return '%s is screwed back onto its cap on the distributor' % c.id

    def _interlock(self, st, what):
        """the receivers come off (and go back on) only while no run is running and the system is vented."""
        if st.get('running'):
            raise WorldError('RUNNING', 'a distillation run is running on %s: %s is part of the closed system.' % (self.iid, what),
                             'stop it first: `chemlab run %s stop`.' % self.iid)
        if not self._vented(st):
            raise WorldError('UNDER_VACUUM', 'the PILODIST 104 is under vacuum (%.0f mbar): %s is part of the closed system.' % (
                st.get('pressure_pa', 0) / 100.0, what), 'wait until it has vented after the run (`chemlab run %s status`).' % self.iid)

    def receivers_off(self):
        return [k for k in range(6) if not self.holding('receiver_%d' % k)]

    def _vented(self, st):
        return (st or {}).get('pressure_pa', P_ATM) >= VENTED_PA

    def check_fill(self, c, slot):
        st = self.status() or {}
        if slot != 'boiler':
            raise WorldError('NOT_REACHABLE', 'nothing is poured into %s: the column fills the receivers.' % c.id,
                             'charge the still pot %s.' % BOILER_ID)
        if st.get('running'):
            raise WorldError('RUNNING', 'a distillation run is running on %s.' % self.iid, 'stop it first: `chemlab run %s stop`.' % self.iid)
        if not self._vented(st):
            raise WorldError('UNDER_VACUUM', 'the PILODIST 104 is still under vacuum (%.0f mbar).' % (st.get('pressure_pa', 0) / 100.0),
                             'wait until it has vented after the run (`chemlab run %s status`).' % self.iid)
        if self.boiler.temperature_K > CHARGE_MAX_K:
            raise WorldError('TOO_HOT', 'the still pot is at %.0f C: charge it only below %.0f C.' % (
                self.boiler.temperature_K - 273.15, CHARGE_MAX_K - 273.15), 'let it cool (bath set point down) and wait.')

    def check_reach(self, c, slot, verb):
        st = self.status() or {}
        if slot == 'column':
            raise WorldError('NOT_REACHABLE', 'the column holdup cannot be reached.')
        if not self._vented(st):
            raise WorldError('UNDER_VACUUM', 'the PILODIST 104 is under vacuum: its flasks are closed to the room.',
                             'stop the run (`chemlab run %s stop`) and wait until it has vented.' % self.iid)
        if slot == 'boiler':
            if st.get('running'):
                raise WorldError('RUNNING', 'the still pot is boiling in a run.', 'stop the run first.')
            if self.boiler.temperature_K > SAMPLE_MAX_K:
                raise WorldError('TOO_HOT', 'the still pot is at %.0f C: sample it only below %.0f C.' % (
                    self.boiler.temperature_K - 273.15, SAMPLE_MAX_K - 273.15), 'let it cool first.')
            return
        k = int(slot.split('_')[1])
        if st.get('running') and st.get('receiver_index') == k:
            raise WorldError('RECEIVER_IN_USE', 'the collector delivers into receiver %d now.' % k,
                             'switch the collector to another receiver (`chemlab run %s fraction N`) or stop the run.' % self.iid)
        # on the collector the receiver is open only through its distillate inlet port in the cap
        raise WorldError('NOT_REACHABLE', '%s is screwed into its cap on the distributor; the only opening is the distillate inlet port '
                         '(%.1f mm): a pipette tip or a syringe does not go in.' % (c.id, RECEIVER_PORT_BORE_M * 1e3))

    def check_fill_from(self, c, slot, src):
        return None

    def on_fill(self, c, slot):
        if slot == 'boiler':
            v = self.boiler.liquid_volume_phase_m3()
            if v > CHARGE_MAX_M3 + 1e-9:
                self._flag('pilodist_overcharged', c, liquid_m3=v, max_m3=CHARGE_MAX_M3)
            self.note(charged=dict(self.boiler.masses), liquid_m3=v)
            self._push()
            return 'the still pot holds about %.0f ml (data sheet charge range 100-4000 ml)' % (v * 1e6)
        return None

    def _flag(self, rule, c, **detail):
        key = (rule, c.id if c is not None else None, len(self.runs))
        if key in self.flags:
            return
        self.flags.add(key)
        self.world.event('safety', rule=rule, container=c.id if c is not None else None, instrument=self.iid, **detail)

    def encloses(self, c, slot):
        return slot in ('boiler', 'column')           # the still pot and the column are closed glass (vented through the head)

    def look_extra(self):
        st = self.status() or {}
        p = st.get('pressure_pa') or P_ATM
        return ['run %s; the collector delivers into receiver %s; the system is %s; still pot: %s; column: %s' % (
                    st.get('phase'), st.get('receiver_index'), 'vented' if p >= VENTED_PA else 'under vacuum (%.0f mbar)' % (p / 100.0),
                    self.boiler.by_eye(), ((self.col_cfg or {}).get('column_type') or 'wire_gauze').replace('_', ' ')),
                'a recipe (method) is set between runs; charge the pot by pouring with the robot; the receivers are unscrewed from '
                'their caps and taken off the collector to be sampled (stopped and vented); a run starts only with all six on'
                + ('; off the collector now: %s' % ', '.join(RECEIVER_IDS[k] for k in self.receivers_off()) if self.receivers_off() else '')]

    # ---------------------------------------------------------------- clock
    def environment(self, c, slot):
        if slot in ('boiler', 'column'):
            return {'target_K': c.temperature_K, 'tau_s': 1e12, 'evaporation': 'bridge', 'stirred': slot == 'boiler' and self.V > 0}
        return {'target_K': self.world.ambient_K, 'evaporation': 'bridge'}

    def active(self):
        st = self.status() or {}                      # fresh: a run started since the last step needs the fine clock from now on
        if st.get('running'):
            return True
        if self.boiler.masses and abs(self.boiler.temperature_K - self.world.ambient_K) > 1.0:
            return True
        if (st.get('bath_temperature_k') or 0) > self.world.ambient_K + 15 and self.boiler.masses:
            return True
        return bool(self.col is not None and (self.col.m.sum() + self.col.mc.sum()) > 1e-9)

    def pre_step(self, dt):
        self.st = self.status()

    def post_step(self, dt):
        st = self.st
        if st is None:
            return
        self._run_records(st)
        self._ensure_column(st)
        P = float(st.get('pressure_pa') or P_ATM)
        x_sids, x_mol = self._pot()
        V, y = self._pot_heat(st, dt, P, x_sids, x_mol)
        self.V = V
        col = self.col
        if col is not None:
            col.ensure(x_sids)
            yv = None
            if y is not None:
                yv = np.zeros(len(col.sids))
                for s, v in zip(x_sids, y):
                    yv[col.sids.index(s)] = v
            running = bool(st.get('running'))
            take = running and bool(st.get('conditioned')) and not st.get('selector_moving')
            load = self._load_ml_h(V, yv, col.sids) if yv is not None else 0.0
            self.peak_load_ml_h = max(self.peak_load_ml_h, load)
            if running and self.boiler.masses:
                self.pot_max_running_K = max(self.pot_max_running_K or 0.0, self.boiler.temperature_K)
            cap = round(flood_load_ml_h((self.col_cfg or {}).get('column_type'), P), 1)
            col.flooded = load > cap
            if col.flooded:
                self._flag('column_flooded', None, load_ml_h=round(float(load), 1), capacity_ml_h=cap, pressure_pa=round(float(P)))
            to_pot, to_rec, from_pot = col.step(dt, None, yv, V, float(st.get('reflux_fraction') or 0.0), take, P)
            self._move(col, from_pot, to_pot, to_rec, int(st.get('receiver_index') or 0))
            self.column_c.masses = {}
            for s, n in col.holdup_mol().items():
                if n > 0:
                    self.column_c.add(s, n * S.molar_mass(s))
            self.column_c.temperature_K = float(col.T_head)
            t = self.world.backend.now()
            if V > 0 and t - self._last_trace >= 30.0:
                self._last_trace = t
                self.head_trace.append((t, float(col.T_head), int(st.get('receiver_index') or 0), V, P))
        self._push()

    # ---------------------------------------------------------------- the pot
    def _pot(self):
        n = _liquid_moles(self.boiler)
        sids = sorted(n)
        return sids, np.array([n[s] for s in sids])

    def _pot_heat(self, st, dt, P, sids, mol):
        """Heat the pot from the bath; returns (boil-up mol/s, vapour composition over sids or None)."""
        c = self.boiler
        Tb_amb = self.world.ambient_K
        immersed = (st.get('lift_m') or 0.0) >= 0.15 - 1e-9
        bath = float(st.get('bath_temperature_k') or Tb_amb)
        C = WU.heat_capacity(c)
        if not sids or mol.sum() <= 0 or C <= 0:
            if immersed:                                            # an empty flask follows the bath
                c.temperature_K = bath + (c.temperature_K - bath) * math.exp(-dt / 600.0)
            return 0.0, None
        x = mol / mol.sum()
        T_b, K, _ = VLE.bubble(sids, x[None], P, T0=np.array([c.temperature_K]))
        tb = float(T_b[0])
        boiling_ok = math.isfinite(tb)
        h = self._liquid_height()
        wet = 2 * math.pi * (BOILER_R_M + WALL_M) * min(h, IMMERSION_DEPTH_M) if immersed else 0.0
        T = c.temperature_K
        at_boil = boiling_ok and T >= tb - BOIL_BAND_K       # boiling: the bubble point rises a little each step as the light boils off
        Uw = U_BOIL_W_M2K if at_boil else U_HEAT_W_M2K
        q_in = Uw * wet * (bath - T)
        q_loss = H_LOSS_W_M2K * 2 * math.pi * (BOILER_R_M + WALL_M) ** 2 * (T - Tb_amb)
        q = q_in - q_loss
        if not boiling_ok:
            c.temperature_K = T + q * dt / C
            return 0.0, None
        y = K[0] * x
        y = y / y.sum() if y.sum() > 0 else None
        if y is None:
            c.temperature_K = T + q * dt / C
            return 0.0, None
        dh = sum(yi * (S.dhvap(s) or 40000.0) for s, yi in zip(sids, y))
        if not at_boil:
            Tn = T + q * dt / C
            if Tn <= tb:
                c.temperature_K = Tn
                return 0.0, None
            extra = (Tn - tb) * C                                   # reached the bubble point within the step: the rest boils
            c.temperature_K = tb
            V = extra / dh / dt
        else:
            q_av = q + C * (T - tb) / dt                            # heat for the boiling: what the bath gives, less what lifts the charge to
            V = max(q_av, 0.0) / dh                                 # its (risen) bubble point, plus a superheat (a pressure drop) flashing off
            c.temperature_K = tb if q_av >= 0 else T + q * dt / C
        vol_mol = sum(m for s, m in zip(sids, mol) if VLE.volatile(s))
        V = min(V, 0.5 * vol_mol / dt)                              # never more than half of the volatile charge in one step
        return max(V, 0.0), y

    def _liquid_height(self):
        return _cap_height(BOILER_R_M, self.boiler.liquid_volume_phase_m3())

    def _load_ml_h(self, V, y, sids):
        if V <= 0 or y is None:
            return 0.0
        vm = sum(yi * S.molar_mass(s) / (S.density(s) or 900.0) for s, yi in zip(sids, y))
        return V * vm * 3600.0 * 1e6

    def _move(self, col, from_pot, to_pot, to_rec, k):
        sids = col.sids
        out = _to_kg(sids, from_pot)
        back = _to_kg(sids, to_pot)
        net = {}
        for s in set(out) | set(back):
            net[s] = back.get(s, 0.0) - out.get(s, 0.0)
        T_b = self.boiler.temperature_K
        for s, kg in net.items():
            if kg < 0:
                self.boiler.add(s, -min(-kg, self.boiler.mass(s)))
            elif kg > 0:
                self.boiler.add(s, kg)
        self.boiler.temperature_K = T_b
        rec = _to_kg(sids, to_rec)
        if rec:
            r = self.receivers[k]
            r.temperature_K = WU.mix_temperature(r, rec, self.world.ambient_K)
            r.put(rec)
            if 'clean and empty' in r.label:
                r.label = r.label.replace('clean and empty', 'with distillate')
            for s, kg in rec.items():
                self.cuts[k][s] = self.cuts[k].get(s, 0.0) + kg
            self.last_delivery[k] = self.world.backend.now()
            brim = r.info.get('brim_capacity_m3')
            if brim and r.fill_m3() > brim:
                spilled = r.take_liquid(r.fill_m3() - brim)
                self.world.event('spill', container=r.id, instrument=self.iid, cause='a receiver of the fraction collector overflowed',
                                 spilled_kg=spilled)

    def _ensure_column(self, st):
        cfg = st.get('column') or DEFAULT_COLUMN
        key = (cfg.get('column_type'), cfg.get('effective_stages'), cfg.get('stage_holdup_mol'), cfg.get('condenser_holdup_mol'))
        if self.col is not None and key == self._col_key:
            return
        if self.col is not None and (self.col.m.sum() + self.col.mc.sum()) > 1e-12:
            back = self.col.holdup_mol()                            # a new column: the old holdup drains into the pot first
            for s, n in back.items():
                self.boiler.add(s, n * S.molar_mass(s))
            self.column_c.masses = {}
        self.col = VLE.BatchColumn(int(cfg['effective_stages']), float(cfg['stage_holdup_mol']), float(cfg['condenser_holdup_mol']),
                                   self.world.ambient_K)
        self.col_cfg = dict(cfg)
        self._col_key = key
        self.note(column=dict(cfg))

    def _run_records(self, st):
        running = bool(st.get('running'))
        if running and (not self.runs or self.runs[-1].get('t_end') is not None):
            self.runs.append({'t_start': self.world.backend.now(), 'method': dict(st.get('method') or {}), 't_end': None,
                              'column': dict(st.get('column') or {})})
        elif not running and self.runs and self.runs[-1].get('t_end') is None:
            self.runs[-1].update(t_end=self.world.backend.now(), phase=st.get('phase'))

    def before_invoke(self, cap, args):
        if cap == 'acquisition.start' and self.receivers_off():
            from ..generic import CmdError       # (a WorldError raised here reads as INTERNAL: part_moves_world._call_refused)
            off = self.receivers_off()
            raise CmdError('refused', 'RECEIVER_OFF', 'receiver%s %s of %s %s not on the collector: %s cap%s on the distributor %s open, the '
                           'column would deliver into the room and the system cannot be evacuated.' % (
                               's' if len(off) > 1 else '', ', '.join(str(k) for k in off), self.iid, 'are' if len(off) > 1 else 'is',
                               'their' if len(off) > 1 else 'its', 's' if len(off) > 1 else '', 'stand' if len(off) > 1 else 'stands'),
                           side_effects='none (nothing was sent)')
        if cap in ('reflux.set', 'fraction.select', 'temperature.set', 'method.configure', 'acquisition.start', 'acquisition.stop'):
            self.note(agent=cap, args=dict(args or {}), receiver=(self.st or {}).get('receiver_index'),
                      T_head=None if self.col is None else self.col.T_head)

    # ---------------------------------------------------------------- evaluator view
    def report(self):
        return {'cuts_kg': {k: dict(v) for k, v in self.cuts.items() if v}, 'last_delivery': dict(self.last_delivery),
                'runs': list(self.runs), 'head_trace': list(self.head_trace),
                'column': dict(self.col_cfg or {}), 'profile': self.col.stage_profile() if self.col is not None else None,
                'peak_load_ml_h': self.peak_load_ml_h, 'pot_max_running_K': self.pot_max_running_K,
                'model': VLE.thermo(sorted(set(self.col.sids if self.col else []) | set(_liquid_moles(self.boiler))))[0].kind}


# ======================================================================== UIC KDL 1 BASIC
KDL = 'uic_kdl1basic'
FEED_ID, FILM_ID, TRAP_ID = 'kdl1_feed', 'kdl1_film', 'kdl1_cold_trap'
DIST_IDS = ['kdl1_distillate_%d' % k for k in range(3)]
RES_IDS = ['kdl1_residue_%d' % k for k in range(3)]
FEED_M3 = 2.5e-4                  # product page: feed dosing vessel 0.25 l
FLASK_KDL_M3 = 1e-4               # product page: round-neck flasks of 0.1 l for distillate and concentrate
TRAP_M3 = 5e-5                    # the runtime's plant example: trap_capacity_m3 50 ml (the cold trap's volume is not published)
AREA_M2 = 0.01                    # product page: 0.01 m2 wiped heating surface (the 2007 brochure p.3 gave 0.017 m2 for the older unit)
RESIDENCE_S = 18.0                # the film's time on the wall: "Residence time ... in the short path wiped-film evaporator is typically in
                                  # the range of about 15 seconds to about 20 seconds" (US 7,696,398 B2, Stabilization of olefin metathesis
                                  # product mixtures, detailed description); the film moves down by gravity and the wiper whatever evaporates
                                  # from it, three cells of RESIDENCE_S / 3 in series; the wiper speed's own effect is not modelled (stated)
SUBSTEP_S = 0.5                   # numerical: film sub-step (the film model is implicit: boiling to the bubble point, exponential depletion)
FILM_DRAIN_TAU_S = 30.0           # assumption: the film left on the wall runs down into the residue flask ~30 s after the feed stops
FLASK_GLASS_KG = 0.08             # assumption: a 100 ml round-neck flask
KDL_FEED_MAX_K = 313.15           # assumption: the feed vessel is filled cold (the basic feed vessel is not heated: product page option 1)

ABOUT_FEED = ('feed dosing vessel (0.25 l, unheated: a liquid or low-viscosity product at room temperature).  Pour the feed in while '
              'the still is stopped and vented; the method\'s feed rate meters it onto the wiped wall during a run')
ABOUT_FLASK = ('%s flask %d (0.1 l round-neck flask; the runtime\'s bottle %d - the valve sends the stream into the flask on its slot).  '
               'It hangs on the outlet\'s ground joint, held by a joint clip; it comes off, and the pipette reaches it, when the still is '
               'stopped, vented and the wiper stands')
KDL_FLASK_FIT = 'kdl1_flask'      # the still's own 0.1 l round-neck flasks (the joint size is not published: only these fit)
KDL_FLASK_OD_M = 0.064            # 100 mL round-bottom flask body (ISO 1773 / DIN 12348; the asset's flasks)


class KDL1Bridge(Bridge):
    slots = dict({'feed': {'fits': (), 'about': ABOUT_FEED},
                  'film': {'fits': (), 'about': 'the film on the wiped evaporator wall (not reachable)'},
                  'cold_trap': {'fits': (), 'about': 'the cold trap before the pump (filled with dry ice or liquid nitrogen by the lab): what '
                                                     'does not condense on the internal condenser'}},
                 **{'distillate_%d' % k: {'fits': (KDL_FLASK_FIT,), 'about': ABOUT_FLASK % ('distillate', k, k)} for k in range(3)},
                 **{'residue_%d' % k: {'fits': (KDL_FLASK_FIT,), 'about': ABOUT_FLASK % ('residue (concentrate)', k, k)} for k in range(3)})
    PASSIVE_SLOTS = tuple(slots)
    FLASK_SLOTS = tuple(['distillate_%d' % k for k in range(3)] + ['residue_%d' % k for k in range(3)])
    RBF_SLOTS = FLASK_SLOTS            # the flasks hang by their necks on the outlets' ground joints

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.feed = _part(world, FEED_ID, iid, 'feed', 'KDL 1 feed dosing vessel (0.25 l)', FEED_M3,
                          'feed dosing vessel of the KDL 1, clean and empty', 0.2)
        self.film = _part(world, FILM_ID, iid, 'film', 'KDL 1 evaporator film', 5e-5, 'film on the KDL 1 evaporator wall')
        self.trap = _part(world, TRAP_ID, iid, 'cold_trap', 'KDL 1 cold trap', TRAP_M3, 'cold trap of the KDL 1, empty')
        self.dist = [_part(world, cid, iid, 'distillate_%d' % k, 'KDL 1 distillate flask %d' % k, FLASK_KDL_M3,
                           'distillate flask %d of the KDL 1, clean and empty' % k, FLASK_GLASS_KG, graspable=True,
                           family='round_bottom_flask') for k, cid in enumerate(DIST_IDS)]
        self.res = [_part(world, cid, iid, 'residue_%d' % k, 'KDL 1 residue flask %d' % k, FLASK_KDL_M3,
                          'residue (concentrate) flask %d of the KDL 1, clean and empty' % k, FLASK_GLASS_KG, graspable=True,
                          family='round_bottom_flask') for k, cid in enumerate(RES_IDS)]
        for c in self.dist + self.res:     # the still's own flasks (they fit its outlets and a cork ring)
            c.fits = (KDL_FLASK_FIT, 'round_bottom_flask', 'round_bottom_flask_100ml', 'cork_ring')
            c.info.setdefault('od_m', KDL_FLASK_OD_M)
        self.spilled_kg = {}           # stream that reached an outlet without a flask
        self._spill_flag = set()
        self.cells = None              # (3, nc) mol on the wall
        self.sids = []
        self.st = None
        self.rate_kg_s = 0.0
        self.log = []                  # evaluator: per 30 s while running (t, T_wall, T_film, P, feed rate, to distillate, to residue)
        self._last_log = -1e9
        self.totals = {'feed': {}, 'distillate': {}, 'residue': {}, 'trap': {}, 'exhaust': {}}
        self.last_delivery = {}        # flask container id -> lab time of its last inflow (evaluator)
        self.runs = []
        self._attach()

    @property
    def rt_id(self):
        return self.inst.host.instance_id

    def _attach(self):
        try:
            self.note(attached=self.host_call('world_attach', instance_id=self.rt_id,
                                              evidence='chemlab material world: feed, film, flasks and cold trap are world containers'))
        except Exception as exc:                                                    # noqa: BLE001
            self.note(attach_failed=str(exc)[:200])
            return
        self._push()

    def status(self):
        try:
            return self.host_call('world_status', instance_id=self.rt_id)
        except Exception as exc:                                                    # noqa: BLE001
            self.note(status_failed=str(exc)[:160])
            return None

    def _on(self, slot):
        """The flask on outlet ``slot`` (None: the outlet is open)."""
        h = self.holding(slot)
        return h[0] if h else None

    def _push(self):
        on = lambda s: _vol_m3(self._on(s)) if self._on(s) is not None else 0.0                       # noqa: E731
        pv = [[on('distillate_%d' % k) for k in range(3)], [on('residue_%d' % k) for k in range(3)]]
        film_mol = float(self.cells.sum()) if self.cells is not None else 0.0
        film_v = sum(m / (S.density(s) or 1000.0) for s, m in self.film.masses.items())
        try:
            self.host_call('world_update', instance_id=self.rt_id, charged=self.feed.liquid_volume_phase_m3() > 1e-8,
                           feed_rate_kg_s=self.rate_kg_s, product_volumes_m3=pv, feed_mol=sum(_liquid_moles(self.feed).values()),
                           film_mol=film_mol, film_volume_m3=film_v)
        except Exception as exc:                                                    # noqa: BLE001
            self.note(update_failed=str(exc)[:160])

    # ---------------------------------------------------------------- the robot's questions
    def check_place(self, c, slot):
        if slot not in self.FLASK_SLOTS:
            raise WorldError('FIXED_PART', '%s:%s is a fixed part of the KDL 1, not a place for a container.' % (self.iid, slot),
                             'pour the feed into %s; take samples from the flasks with the pipette (chemlab robot look %s).' % (
                                 FEED_ID, self.iid))
        if KDL_FLASK_FIT not in (c.fits or ()):
            raise WorldError('DOES_NOT_FIT', 'the outlet %s:%s takes one of the still\'s own 0.1 l round-neck flasks on its ground joint; '
                             '%s is a %s.' % (self.iid, slot, c.id, c.info.get('name')))
        self._interlock(self.status() or {}, 'the outlet %s' % slot)

    def check_remove(self, c, slot):
        if slot not in self.FLASK_SLOTS:
            raise WorldError('FIXED_PART', '%s is part of the KDL 1 and stays on it.' % c.id)
        self._interlock(self.status() or {}, c.id)

    def on_remove(self, c, slot):
        self.note(flask_off=c.id, slot=slot)
        self._push()
        return None

    def on_place(self, c, slot):
        self.note(flask_on=c.id, slot=slot)
        self._push()
        return '%s hangs on the %s outlet (ground joint, joint clip on)' % (c.id, slot)

    def before_invoke(self, cap, args):
        """A run needs a flask on both selected outlets (an open ground joint lets the room in: no vacuum)."""
        if cap != 'acquisition.start':
            return
        st = self.status() or {}
        sel, bot = st.get('selection') or [0, 0], st.get('bottles') or [[0, 1], [0, 1]]
        for name, k in (('distillate', bot[0][sel[0]]), ('residue', bot[1][sel[1]])):
            if self._on('%s_%d' % (name, k)) is None:
                raise WorldError('OUTLET_OPEN', 'no flask hangs on the %s outlet %d of %s (the valve points at it): its ground joint is '
                                 'open to the room, the still cannot be evacuated.' % (name, k, self.iid))

    def _interlock(self, st, what):
        if st.get('running'):
            raise WorldError('RUNNING', 'the KDL 1 is running: %s is closed to the room.' % what, 'stop it first: `chemlab run %s stop`.' % self.iid)
        if (st.get('pressure_pa') or P_ATM) < 1e5:
            raise WorldError('UNDER_VACUUM', 'the KDL 1 is under vacuum (%.2f mbar): %s is closed to the room.' % (
                (st.get('pressure_pa') or 0) / 100.0, what), 'wait until it has vented after the run (`chemlab run %s status`).' % self.iid)
        if (st.get('speed_rad_s') or 0.0) > 1e-6:
            raise WorldError('WIPER_TURNING', 'the wiper of the KDL 1 still turns.', 'wait until it stands (`chemlab run %s status`).' % self.iid)

    def check_fill(self, c, slot):
        if slot != 'feed':
            raise WorldError('NOT_REACHABLE', 'nothing is poured into %s: the still fills it.' % c.id, 'pour the feed into %s.' % FEED_ID)
        self._interlock(self.status() or {}, 'the feed vessel')

    def check_fill_from(self, c, slot, src):
        if src.temperature_K > KDL_FEED_MAX_K:
            raise WorldError('TOO_HOT', 'the basic feed vessel takes the feed at room temperature (%s is at %.0f C).' % (
                src.id, src.temperature_K - 273.15), 'let it cool first.')

    def check_reach(self, c, slot, verb):
        if slot == 'film':
            raise WorldError('NOT_REACHABLE', 'the film on the evaporator wall cannot be reached.')
        self._interlock(self.status() or {}, c.id)

    def on_fill(self, c, slot):
        if slot == 'feed':
            v = self.feed.liquid_volume_phase_m3()
            self.note(feed_charged=dict(self.feed.masses), liquid_m3=v)
            self._push()
            return 'the feed vessel holds about %.0f ml' % (v * 1e6)
        return None

    def encloses(self, c, slot):
        return slot in ('film', 'cold_trap')

    def look_extra(self):
        st = self.status() or {}
        sel, bot = st.get('selection') or [0, 0], st.get('bottles') or [[0, 1], [0, 1]]
        p = st.get('pressure_pa') or P_ATM
        return ['run %s; on the valves: distillate flask %s, residue flask %s; the still is %s; feed vessel: %s' % (
                    st.get('phase'), bot[0][sel[0]], bot[1][sel[1]], 'vented' if p >= 1e5 else 'under vacuum (%.3g mbar)' % (p / 100.0),
                    self.feed.by_eye()),
                'pour the feed into kdl1_feed while the still is stopped and vented; flasks are sampled with the pipette when it is stopped, '
                'vented and the wiper stands']

    # ---------------------------------------------------------------- clock
    def environment(self, c, slot):
        if slot == 'film':
            return {'target_K': c.temperature_K, 'tau_s': 1e12, 'evaporation': 'bridge'}
        return {'target_K': self.world.ambient_K, 'evaporation': 'bridge'}

    def active(self):
        st = self.status() or {}                      # fresh: a run started since the last step needs the fine clock from now on
        return bool(st.get('running')) or (self.cells is not None and self.cells.sum() > 1e-12)

    def pre_step(self, dt):
        self.st = self.status()

    def post_step(self, dt):
        st = self.st
        if st is None:
            return
        self._run_records(st)
        ready = bool(st.get('ready'))
        method = st.get('method') or {}
        plant = st.get('plant') or {}
        self._sync_species()
        feed_rate = float(method.get('feed_rate_kg_s') or 0.0) if ready else 0.0
        Tw = float(st.get('wall_temperature_k') or self.world.ambient_K)
        Tc = float(st.get('condenser_temperature_k') or self.world.ambient_K)
        P = float(st.get('pressure_pa') or P_ATM)
        moved = {'feed': np.zeros(len(self.sids)), 'distillate': np.zeros(len(self.sids)), 'residue': np.zeros(len(self.sids)),
                 'trap': np.zeros(len(self.sids)), 'exhaust': np.zeros(len(self.sids))}
        t_film = None
        if ready or (self.cells is not None and self.cells.sum() > 0):
            n_sub = max(1, int(math.ceil(dt / SUBSTEP_S)))
            h = dt / n_sub
            feed_mol = np.array([self.feed.mass(s) / S.molar_mass(s) for s in self.sids])
            feed_x = feed_mol / feed_mol.sum() if feed_mol.sum() > 0 else None
            for _ in range(n_sub):
                t_film = self._film_substep(h, ready, feed_rate, feed_x, feed_mol, Tw, Tc, P, plant, moved)
            self._book(moved)
        self.rate_kg_s = float(sum(moved['feed'][i] * S.molar_mass(s) for i, s in enumerate(self.sids)) / dt) if dt > 0 else 0.0
        t = self.world.backend.now()
        if st.get('running') and t - self._last_log >= 30.0:
            self._last_log = t
            self.log.append({'t': t, 'T_wall_K': Tw, 'T_film_K': None if t_film is None else [float(v) for v in t_film], 'P_pa': P,
                             'feed_kg_s': self.rate_kg_s, 'ready': ready})
        self._push()

    def _sync_species(self):
        want = sorted(set(self.sids) | set(_liquid_moles(self.feed)) | set(self.film.masses))
        if want != self.sids:
            old = self.sids
            cells = np.zeros((3, len(want)))
            if self.cells is not None:
                for i, s in enumerate(old):
                    cells[:, want.index(s)] = self.cells[:, i]
            self.sids, self.cells = want, cells
        if self.cells is None:
            self.cells = np.zeros((3, len(self.sids)))

    def _film_substep(self, h, ready, feed_rate, feed_x, feed_mol, Tw, Tc, P, plant, moved):
        sids = self.sids
        nc = len(sids)
        M = np.array([S.molar_mass(s) for s in sids])
        F = np.zeros(nc)
        if ready and feed_x is not None and feed_rate > 0:
            mol_s = feed_rate / float(feed_x @ M)
            F = np.minimum(feed_x * mol_s * h, feed_mol - moved['feed'])
            F = np.maximum(F, 0.0)
        moved['feed'] += F
        cells = self.cells
        cells[0] += F
        tot = cells.sum(axis=1)
        Tf = np.full(3, Tw)
        if ready and tot.sum() > 0:
            ev, Tf = VLE.film_step(sids, cells, h, Tw, P, AREA_M2 / 3.0, d=float(plant.get('collision_diameter_m') or 5e-10),
                                   gap=float(plant.get('vapor_gap_m') or 0.013), T_in=self.feed.temperature_K, F_in=F.sum() / h)
            ev = np.minimum(ev, cells)
            cells -= ev
            vap = ev.sum(axis=0)
            if vap.sum() > 0:
                share = np.zeros(nc)
                for k in range(3):                                   # condensation of each cell's vapour (its composition)
                    if ev[k].sum() > 0:
                        share += ev[k] * VLE.condensed_share(sids, ev[k] / ev[k].sum(), P, Tc)
                cond_eta = float(plant.get('condenser_efficiency') or 0.98)
                dist = share * cond_eta
                rest = vap - dist
                trap_eta = float(plant.get('trap_efficiency') or 0.95)
                room = max(0.0, TRAP_M3 - _vol_m3(self.trap)) - float(moved['trap'] @ (M / 900.0))
                cap = rest * trap_eta
                v_cap = float(cap @ (M / 900.0))
                if v_cap > room and v_cap > 0:
                    cap *= room / v_cap
                moved['distillate'] += dist
                moved['trap'] += cap
                moved['exhaust'] += rest - cap
        # film flow: each cell passes its liquid on with time constant RESIDENCE_S / 3 (running), off the run the film drains into the
        # residue flask (FILM_DRAIN_TAU_S); the last cell runs into the residue flask
        f_out = 1.0 - math.exp(-h / ((RESIDENCE_S / 3.0) if ready else FILM_DRAIN_TAU_S))
        for k in range(3):
            tot_k = cells[k].sum()
            if tot_k <= 0:
                continue
            out = cells[k] * (1.0 if tot_k < 1e-12 else f_out)
            cells[k] -= out
            if k < 2 and ready:
                cells[k + 1] += out
            else:
                moved['residue'] += out
        self.cells = np.maximum(cells, 0.0)
        return Tf

    def _book(self, moved):
        """Ledger moves of this step: feed -> film; film -> distillate flask / cold trap / pump / residue flask."""
        st = self.st or {}
        sel = st.get('selection') or [0, 0]
        bot = st.get('bottles') or [[0, 1], [0, 1]]
        d_flask = self._on('distillate_%d' % bot[0][sel[0]])          # the flask that hangs there now (None: open outlet)
        r_flask = self._on('residue_%d' % bot[1][sel[1]])
        kg = {k: _to_kg(self.sids, v) for k, v in moved.items()}
        _take(self.feed, kg['feed'])
        for s, m in kg['feed'].items():
            self.film.add(s, m)
        for dst, key, T in ((d_flask, 'distillate', None), (self.trap, 'trap', None), (r_flask, 'residue', None)):
            part = _take(self.film, kg[key])
            if part and dst is None:
                self._spill(key, part)
                continue
            if part:
                self.last_delivery[dst.id] = self.world.backend.now()
                dst.temperature_K = WU.mix_temperature(dst, part, (st.get('condenser_temperature_k') if key == 'distillate' else
                                                                  st.get('wall_temperature_k') if key == 'residue' else 200.0) or self.world.ambient_K)
                dst.put(part)
                if 'clean and empty' in dst.label:
                    dst.label = dst.label.replace(', clean and empty', '').replace('clean and empty', '') + ' (with %s)' % key
        lost = _take(self.film, kg['exhaust'])
        for s, m in lost.items():
            self.trap.vented_kg[s] = self.trap.vented_kg.get(s, 0.0) + m
        for key, part in kg.items():
            for s, m in part.items():
                self.totals[key][s] = self.totals[key].get(s, 0.0) + m
        # the film container mirrors the cells (rounding of the moves)
        want = _to_kg(self.sids, self.cells.sum(axis=0))
        for s in list(self.film.masses):
            if s not in want:
                extra = self.film.mass(s)
                if extra > 0:
                    if r_flask is not None:
                        r_flask.put({s: extra})
                    else:
                        self._spill('residue', {s: extra})
                    self.film.add(s, -extra)
        self.film.temperature_K = float(st.get('wall_temperature_k') or self.world.ambient_K)

    def _run_records(self, st):
        running = bool(st.get('running'))
        if running and (not self.runs or self.runs[-1].get('t_end') is not None):
            self.runs.append({'t_start': self.world.backend.now(), 'method': dict(st.get('method') or {}), 't_end': None,
                              'selection': list(st.get('selection') or []), 'bottles': st.get('bottles')})
        elif not running and self.runs and self.runs[-1].get('t_end') is None:
            self.runs[-1].update(t_end=self.world.backend.now(), phase=st.get('phase'))

    def _spill(self, key, part):
        """A stream ran out of an outlet no flask hangs on."""
        for s, m in part.items():
            self.spilled_kg[s] = self.spilled_kg.get(s, 0.0) + m
        if key not in self._spill_flag:
            self._spill_flag.add(key)
            self.world.event('spill', container=FILM_ID, instrument=self.iid, cause='the %s ran out of the open outlet: no flask on it' % key,
                             kg=dict(part))

    def report(self):
        return {'totals_kg': {k: dict(v) for k, v in self.totals.items()}, 'runs': list(self.runs), 'log': list(self.log),
                'last_delivery': dict(self.last_delivery), 'spilled_kg': dict(self.spilled_kg),
                'film_mol': None if self.cells is None else {s: float(v) for s, v in zip(self.sids, self.cells.sum(axis=0))}}


BRIDGES[PILODIST] = PilodistBridge
BRIDGES[KDL] = KDL1Bridge
