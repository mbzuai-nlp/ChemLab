"""World bridge: BUCHI Lyovapor L-250 Pro freeze dryer (item Z4).

Real configuration: BUCHI drying chamber with 4 heatable shelves (order no. 11DCPH24100, technical data sheet 11594484 p.6): acrylic
chamber 36.46 L (operation manual 11594477 p.80), rack 11065102 (shelf distance 30-75 mm, p.92) with four heatable shelves 11086519
(aluminium, Ø 219.5 mm, 376 cm², p.92).  The robot loads open vessels with a frozen product onto the shelves (p.41: "Load the top-mount
drying rack with frozen samples"; p.13: the freezing phase runs outside the instrument, at atmospheric pressure, e.g. in a freezer);
the chamber must be open (``chamber.set_open``; the runtime refuses it under vacuum or while a process runs).

The instrument runtime (Lyovapor 1.3.3, its own plant: host ``configure_plant``) gives the chamber pressure, the shelf and condenser
temperatures from its status and set points; this bridge gives the samples:

* primary drying (chamber below the triple point of water, 611 Pa, and frozen water in the product): quasi-steady heat and mass
  balance of Pikal's model (the basis of the steady-state models in "Practical advice on scientific design of freeze-drying process:
  2023 update", Pharm. Res. 2023, PMC10661802, section "Inputs in primary drying model"): heat from the shelf
  q = Kv(P) A_v (T_shelf - T_p), Kv(P) = KC + KP P / (1 + KD P); sublimation m' = A_p (p_ice(T_p) - P_c) / Rp, Rp = R0 + A1 l / (1 + A2 l)
  with l the dried-layer thickness; q = dH_sub m' fixes the product temperature T_p (bisection).  p_ice and dH_sub: Murphy & Koop
  (2005) Eqs. 7 and 5 (substances.ice_vapor_pressure / ice_dhsub).  Kv and Rp parameters: the example inputs of LyoPRONTO
  (Shivkumar et al., AAPS PharmSciTech 20, 328 (2019); github.com/LyoHUB/LyoPRONTO main.py: KC 2.75e-4 cal/(s K cm²), KP 8.93e-4
  cal/(s K cm² Torr), KD 0.46 1/Torr; R0 1.4 cm² h Torr/g, A1 16 cm h Torr/g, A2 0 for 5 % solids) - a tubing vial's Kv used for every
  vessel standing on a shelf and one Rp for every product (assumptions: no vessel- or formulation-specific data in the world; the 2023
  update quotes 15 cm² h Torr/g at 1 cm for 10 % solids, the same order).  A_v = the vessel's outer bottom area, A_p = its inner one.
* the vapour goes to the ice condenser: the runtime's condenser ice grows (host ``world_sample``, capacity 5 kg, p.19);
* collapse (p.13-14: above the collapse temperature Tc / glass transition Tg' of an amorphous product the matrix collapses; above the
  eutectic temperature Te a crystalline one melts): when T_p rises above the product's critical temperature (the runtime's formulation
  library, assets/reactions/buchi_lyovapor_l250_formulation_library: Tc, else min(Tg', Te)) while ice is left, an evaluator event
  'quality' (collapse or meltback) is recorded once and the label says what one sees (a shrunken cake); a collapsed cake also keeps its
  unfrozen water longer (DESORB_COLLAPSED, assumption);
* secondary drying (p.14: the unfrozen water left after primary drying, 5-10 %, desorbs when the shelves are heated, to 1-5 % in
  several hours): once no ice is left, the liquid water desorbs at k(T) m_w, k = K_DESORB_REF exp(-E_DESORB/R (1/T - 1/T_REF))
  (calibration to p.14, assumption); the product temperature follows the shelf (Kv A_v / C);
* at or above 611 Pa (loading, aerated, a run not yet evacuated) the world's own physics runs: the shelf is the heat source
  (Kv(P) A_v), evaporation and freezing / melting as anywhere (a frozen product on a warm shelf at 1 atm melts back).
A liquid (unfrozen) product under vacuum boils: evaluator event 'quality' rule 'not_frozen_under_vacuum' (p.41: frozen samples only).
The sample probe (thermal.sample_temperature_k) is the product temperature of the first loaded vessel (shelf 1 position 1 first).
"""
import math

from . import substances as S
from .bridges import BRIDGES, Bridge, _num
from .world import WorldError

CAL = 4.184
KC = 2.75e-4 * CAL * 1e4                 # W/(m2 K)   (LyoPRONTO example input, cal/(s K cm2) -> SI)
KP = 8.93e-4 * CAL * 1e4 / 133.322       # W/(m2 K Pa)
KD = 0.46 / 133.322                      # 1/Pa
RP_SI = 1e-4 * 3600.0 * 133.322 / 1e-3   # 1 cm2 h Torr/g in Pa s m2/kg
R0 = 1.4 * RP_SI                         # Pa s m2/kg
A1 = 16.0 * RP_SI / 0.01                 # Pa s m2/kg per m of dried layer
A2 = 0.0
TRIPLE_PA = 611.657                      # water triple point pressure (Murphy & Koop 2005)
K_DESORB_REF = math.log(5.0) / 7200.0    # 1/s at T_REF: residual water 10 % -> 2 % in 2 h on a 25 C shelf (manual p.14: 5-10 % after
T_REF = 298.15                           # primary drying, 1-5 % after secondary drying held "several hours"; assumption: first order)
E_DESORB = 40000.0                       # J/mol, assumption: activation energy of water desorption from an amorphous cake (order of
                                         # the heat of sorption of water, 40-60 kJ/mol); makes a cold shelf desorb slowly
DESORB_COLLAPSED = 0.1                   # assumption: a collapsed cake (lost specific surface) desorbs 10x slower
DRY_FLOOR_KG = 1.0e-7                    # = world.LIQUID_FLOOR_KG (0.1 mg, the XPR204 readability)
SHELVES = (1, 2, 3, 4)
POSITIONS = (1, 2, 3, 4)
SHELF_D_M = 0.2195                       # heatable shelf 11086519, Ø 219.5 mm, 376 cm2 (manual p.92)
MAX_HEIGHT_M = 0.075                     # rack 11065102: shelf distance 30-75 mm (p.92); the rack set to its largest spacing (assumption)
SHELF_FILL = 0.8                         # assumption: the vessels' od^2 may add up to 80 % of the shelf diameter^2 (round footprints)


def kv(p_pa):
    """Vessel heat-transfer coefficient (W/(m2 K)) at chamber pressure p (Pikal form, LyoPRONTO parameters)."""
    return KC + KP * p_pa / (1.0 + KD * p_pa)


def critical_temperature(sid):
    """(critical temperature K, basis) of a world substance from the Lyovapor formulation library (substances.freeze_critical)."""
    return S.freeze_critical(sid)


class LyovaporBridge(Bridge):
    slots = {'shelf_%d_p%d' % (n, p): {'fits': None, 'about': 'heatable shelf %d (of 4), place %d: BUCHI shelf 11086519, Ø 219.5 mm (manual '
                                                                  'p.92); open vessels up to 75 mm tall (rack shelf distance 30-75 mm) with a '
                                                                  'FROZEN product (p.41); chamber open to load (chamber.set_open)' % (n, p)}
             for n in SHELVES for p in POSITIONS}
    RBF_SLOTS = ()
    PASSIVE_SLOTS = tuple('shelf_%d_p%d' % (n, p) for n in SHELVES for p in POSITIONS)

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self._state = None
        self._flagged = set()
        self.record = {}                 # container id -> drying record for the evaluator

    # ---------------------------------------------------------------- runtime
    @property
    def rt_id(self):
        return self.inst.host.instance_id

    def _rt_inst(self):
        try:
            return self.host._instances.get(self.rt_id)
        except Exception:                                                  # noqa: BLE001
            return None

    def _plant_on(self):
        inst = self._rt_inst()
        return inst is not None and (getattr(inst, 'g03', None) or {}).get('plant') is not None

    def _ensure_plant(self):
        if self._plant_on():
            return True
        try:
            self.host_call('configure_plant', instance_id=self.rt_id, ambient_temperature_k=min(303.15, max(278.15, self.world.ambient_K)),
                           ambient_pressure_pa=S.P_ATM_PA, evidence='chemlab world: the freeze dryer runs its own plant')
            self.note(plant='configured')
            return True
        except Exception as exc:                                           # noqa: BLE001 - e.g. a run in progress
            self.note(plant_error=str(exc))
            return False

    def _rt(self):
        if self._state is None:
            ev = self.ev('vacuum.pressure_pa', 'thermal.shelf_temperature_k', 'condenser.temperature_k', 'chamber.open', 'system.status',
                         'power.enabled')
            self._state = {'P': _num(ev.get('vacuum.pressure_pa'), S.P_ATM_PA), 'Tsh': _num(ev.get('thermal.shelf_temperature_k'), self.world.ambient_K),
                           'Tc': _num(ev.get('condenser.temperature_k'), self.world.ambient_K), 'open': bool(ev.get('chamber.open')),
                           'status': ev.get('system.status')}
        return self._state

    # ---------------------------------------------------------------- the questions
    def _need_open(self, c, verb):
        if not self._rt()['open']:
            raise WorldError('CHAMBER_CLOSED', 'the drying chamber of %s is closed.' % self.iid,
                             'open it first (only at atmospheric pressure, no process running): `chemlab call %s chamber.set_open --open true`.'
                             % self.iid)

    def check_place(self, c, slot):
        self._state = None
        self._need_open(c, 'place')
        if c.family == 'round_bottom_flask':
            raise WorldError('NO_STABLE_SUPPORT', 'a round-bottom flask does not stand on a shelf of %s (flasks go on a manifold drying '
                                                  'chamber, not fitted here).' % self.iid, 'freeze the product in a flat open vessel.')
        h = c.info.get('height_m') or 0.0
        if h > MAX_HEIGHT_M + 1e-4:
            raise WorldError('DOES_NOT_FIT', '%s is %.0f mm tall: the shelves of %s are at most 75 mm apart (rack 11065102, manual p.92).'
                             % (c.id, h * 1e3, self.iid), 'use a flatter open vessel (a watch glass, a crucible ...).')
        if c.closure and c.cap == 'on':
            raise WorldError('CAPPED', '%s is capped: the vapour must leave the product.' % c.id, '`chemlab robot uncap %s` first.' % c.id)
        shelf = slot.rsplit('_p', 1)[0]
        used = sum((k.info.get('od_m') or 0.0) ** 2 for k in self.holding() if k.location.get('slot', '').startswith(shelf + '_'))
        if used + (c.info.get('od_m') or 0.0) ** 2 > SHELF_FILL * SHELF_D_M ** 2 + 1e-12:
            raise WorldError('SHELF_FULL', 'no room left on %s of %s (Ø 219.5 mm).' % (shelf.replace('_', ' '), self.iid),
                             'use another shelf.')

    def check_remove(self, c, slot):
        self._state = None
        self._need_open(c, 'remove')

    def check_reach(self, c, slot, verb):
        self._state = None
        self._need_open(c, verb)

    def on_place(self, c, slot):
        self._ensure_plant()
        ice = min((c.info.get('frozen') or {}).get('water', 0.0), c.mass('water'))
        if c.id not in self.record:
            self.record[c.id] = {'placed_t': self.world.backend.now(), 'ice0_kg': None, 'L0_m': None, 'Tp_max_K': None, 'collapsed': False,
                                 'sublimed_kg': 0.0, 'desorbed_kg': 0.0}
        self.record[c.id].update(ice_load_kg=ice, water_load_kg=c.mass('water'), sublimed_at_load_kg=self.record[c.id].get('sublimed_kg', 0.0),
                                 frozen_share_at_load=(ice / c.mass('water')) if c.mass('water') > 0 else None)
        self._push(0.0)
        return ''

    def on_remove(self, c, slot):
        self._push(0.0)
        return None

    def environment(self, c, slot):
        st = self._rt()
        if st['P'] < TRIPLE_PA:
            return {'temperature_K': c.temperature_K, 'evaporation': 'bridge'}     # the bridge moves heat and vapour (post_step)
        a_v = math.pi * (0.5 * (c.info.get('od_m') or 0.05)) ** 2
        return {'source_K': st['Tsh'], 'ua_w_k': kv(st['P']) * a_v, 'p_env': st['P']}

    def pre_step(self, dt):
        self._state = None

    # ---------------------------------------------------------------- drying
    def _areas(self, c):
        inner = c.info.get('interior') or {}
        r_in = inner.get('radius_m') or 0.5 * (c.info.get('od_m') or 0.05)
        return math.pi * (0.5 * (c.info.get('od_m') or 2 * r_in)) ** 2, math.pi * r_in ** 2

    def _critical(self, c):
        _, solid, _ = c.phases()
        best = (None, None)
        for sid in c.masses:
            if sid == 'water':
                continue
            t, basis = critical_temperature(sid)
            if t is not None and (best[0] is None or t < best[0]):
                best = (t, basis)
        return best

    def _flag(self, c, rule, **kw):
        if (c.id, rule) in self._flagged:
            return
        self._flagged.add((c.id, rule))
        self.world.event('quality', rule=rule, instrument=self.iid, container=c.id, **kw)
        if rule in ('collapse', 'meltback'):
            if 'collapsed' not in c.label:
                c.label = (c.label + '; ' if c.label else '') + 'looks: collapsed, shrunken cake'
            self.record.setdefault(c.id, {})['collapsed'] = True

    def _sublime(self, c, st, dt):
        rec = self.record.setdefault(c.id, {'ice0_kg': None, 'L0_m': None, 'Tp_max_K': None, 'collapsed': False, 'sublimed_kg': 0.0,
                                            'desorbed_kg': 0.0})
        frozen = c.info.get('frozen') or {}
        ice = min(frozen.get('water', 0.0), c.mass('water'))
        a_v, a_p = self._areas(c)
        if rec.get('ice0_kg') is None or ice > rec['ice0_kg']:
            rec['ice0_kg'] = ice
            rec['L0_m'] = ice / 917.0 / max(a_p, 1e-6)                    # frozen layer thickness (ice 917 kg/m3, CRC)
        l = rec['L0_m'] * max(0.0, 1.0 - ice / rec['ice0_kg']) if rec['ice0_kg'] else 0.0
        rp = R0 + A1 * l / (1.0 + A2 * l)
        P, Tsh = st['P'], st['Tsh']
        dhs = S.ice_dhsub(250.0) / S.molar_mass('water')
        k = kv(P) * a_v

        def f(T):
            return k * (Tsh - T) - dhs * a_p * (S.ice_vapor_pressure(T) - P) / rp
        if f(Tsh) >= 0:                                                    # no driving force: the product warms towards the shelf
            Tp = Tsh
            mdot = 0.0
        else:
            lo, hi = 150.0, Tsh
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if f(mid) > 0:
                    lo = mid
                else:
                    hi = mid
            Tp = 0.5 * (lo + hi)
            mdot = max(0.0, a_p * (S.ice_vapor_pressure(Tp) - P) / rp)
        got = min(ice, mdot * dt)
        if got > 0:
            c.add('water', -got)
            frozen['water'] = frozen.get('water', 0.0) - got
            if frozen['water'] <= 1e-12:
                frozen.pop('water', None)
                if not frozen:
                    c.info.pop('frozen', None)
            c.vented_kg['water'] = c.vented_kg.get('water', 0.0) + got
            rec['sublimed_kg'] = rec.get('sublimed_kg', 0.0) + got
        c.temperature_K = Tp
        rec['Tp_max_K'] = Tp if rec.get('Tp_max_K') is None else max(rec['Tp_max_K'], Tp)
        crit, basis = self._critical(c)
        if crit is not None and Tp > crit and l > 0 and ice > got:
            self._flag(c, 'meltback' if basis == 'te' else 'collapse', product_temperature_K=Tp, critical_temperature_K=crit, basis=basis,
                       manual='BUCHI Lyovapor manual p.13-14: keep the product below the collapse / eutectic temperature')
        return got

    def _desorb(self, c, st, dt):
        """No ice left: the unfrozen (bound) water desorbs; the product follows the shelf."""
        from .workup import heat_capacity
        a_v, _ = self._areas(c)
        C = max(heat_capacity(c), 1e-3)
        c.temperature_K = st['Tsh'] + (c.temperature_K - st['Tsh']) * math.exp(-kv(st['P']) * a_v * dt / C)
        w = c.mass('water')
        if w <= 0:
            return 0.0
        kk = K_DESORB_REF * math.exp(-E_DESORB / S.R_J_MOL_K * (1.0 / c.temperature_K - 1.0 / T_REF))
        if self.record.get(c.id, {}).get('collapsed'):
            kk *= DESORB_COLLAPSED
        got = w * (1.0 - math.exp(-kk * dt))
        if w - got < DRY_FLOOR_KG:
            got = w
        c.add('water', -got)
        c.vented_kg['water'] = c.vented_kg.get('water', 0.0) + got
        rec = self.record.setdefault(c.id, {})
        rec['desorbed_kg'] = rec.get('desorbed_kg', 0.0) + got
        return got

    def post_step(self, dt):
        cs = self.holding()
        if not cs:
            return
        st = self._rt()
        condensed = 0.0
        if st['P'] < TRIPLE_PA:
            for c in cs:
                ice = (c.info.get('frozen') or {}).get('water', 0.0)
                liquid, _, _ = c.phases()
                lw = liquid.get('water', 0.0)
                if ice > 0:
                    condensed += self._sublime(c, st, dt)
                elif lw > 0:
                    solids = sum(m for s, m in c.masses.items() if s != 'water')
                    if lw > 0.5 * (lw + solids) and (c.id, 'not_frozen_under_vacuum') not in self._flagged:
                        self._flag(c, 'not_frozen_under_vacuum', water_kg=lw,
                                   manual='BUCHI Lyovapor manual p.13, p.41: freeze the product before loading; a liquid boils under vacuum')
                    condensed += self._desorb(c, st, dt)
                else:
                    self._desorb(c, st, dt)
        else:                                                              # at atmospheric pressure: the ice must not melt on the shelf
            for c in cs:
                rec = self.record.get(c.id) or {}
                ice = min((c.info.get('frozen') or {}).get('water', 0.0), c.mass('water'))
                lost = (rec.get('ice_load_kg') or 0.0) - (rec.get('sublimed_kg', 0.0) - rec.get('sublimed_at_load_kg', 0.0)) - ice
                if ice > 0 and rec.get('ice_load_kg') and lost > 0.05 * rec['ice_load_kg']:
                    self._flag(c, 'meltback', melted_kg=lost, shelf_temperature_K=st['Tsh'], chamber_pressure_pa=st['P'],
                               manual='BUCHI Lyovapor manual p.13-14: the frozen product melts above its eutectic / melting temperature')
        self._push(condensed)

    def _push(self, condensed):
        """Tell the runtime what stands on the shelves (pools, probe temperature) and what reached the condenser."""
        if not self._plant_on():
            return
        cs = sorted(self.holding(), key=lambda k: list(self.slots).index(k.location.get('slot')) if k.location.get('slot') in self.slots else 99)
        if not cs:
            kw = dict(loaded=False)
        else:
            ice = sum(min((k.info.get('frozen') or {}).get('water', 0.0), k.mass('water')) for k in cs)
            water = sum(k.mass('water') for k in cs)
            dry = sum(m for k in cs for s, m in k.masses.items() if s != 'water')
            kw = dict(loaded=True, sample_temperature_k=min(400.0, max(100.0, cs[0].temperature_K)), dry_mass_kg=dry, ice_mass_kg=ice,
                      bound_water_mass_kg=max(0.0, water - ice))
        try:
            self.host_call('world_sample', instance_id=self.rt_id, condensed_kg=max(0.0, condensed), evidence='chemlab world: shelves', **kw)
        except Exception as exc:                                           # noqa: BLE001
            self.note(world_sample_error=str(exc))


BRIDGES.update({'buchi_lyovapor_l250_pro': LyovaporBridge})
