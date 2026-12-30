"""Anton Paar Monowave 400 (sealed-vessel microwave reactor): a sealed G30 vial in the cavity, the heating, the pressure, the
stirring and the compressed-air cooling by the instrument runtime, the chemistry and the mixture's pressure by the material
world.

The vial position (``slots``: 'vial') takes the Anton Paar Reaction Vial G30 with its snap cap on (catalog family
microwave_vial, fits monowave_g30; scripts/labware/microwave_vials.py).  The runtime (``AntonpaarMonowave400Runtime``) models
one sealed G30 with one pure liquid of its thermophysical library (since runtime 1.2.3: a chain of its Antoine fits by temperature,
starting from the cold-start fit chosen at the load and joined log-linearly in 1/T - fit_chain / chain_psat_pa; a fixed
headspace of 30 mL minus the fill; the air in it as a non-condensable gas); its ``sample.configure`` is the trusted host's
load event and ``sample.unload`` its removal.  The bridge works with that:

* load (robot places the vial; the lid must be open, as the runtime's own load rule): the vial's liquid is described to the
  runtime as the library liquid that dominates its vapour (largest x_i p_i*(373 K) of the world's substances; Raoult), with
  the cold-start fit that reaches highest; the vial's whole condensed contents as its mass (heat capacity: the runtime's
  NIST liquid Cp of that liquid), the occupied volume (liquid + undissolved solid) as its fill, the air enclosed at capping
  as its non-condensable pressure (1 atm minus the liquid's vapour pressure at the load temperature), the vial's glass heat
  capacity from the catalog (glass mass x cp of borosilicate 3.3), and the runtime's own example values for the microwave
  absorption fraction (0.5), the passive loss (0.1 W/K) and the compressed-air cooling (2 W/K) - assumptions of the runtime's
  contract, not measured for this vial.  The SOP's filling range (G30 6-20 mL, CEITEC SOP p.1 note a; spec sheet p.12) and
  the runtime's load conditions (at most 50 C and 1.2 bar, sealed) are checked before the vial goes in.  A G10 vial is
  refused: the runtime models only the sealed G30 (experiment.start refuses other vial types).
* run: the vial's ledger takes the runtime's vessel temperature (the runtime's IR channel shows the same value) and its
  stirring (the 10 x 3 mm stir bar every reaction vial holds, microwave_vials.py), and the world's kinetics run at it.  The
  closed vial is pressure rated (catalog pressure_rating_pa, 30 bar in the Monowave 400, spec p.13): heating it above the
  boiling point is no closed-vessel event.  The pressure the agent sees is the runtime's (pure-liquid Antoine + the air);
  the evaluator also gets the mixture's pressure, sum x_i p_i*(T) over the vial's liquid (world substances, Raoult) + the
  enclosed air at T.  The runtime's pressure-limit abort (fault pressure_limit: heating stopped, cooling) is a safety event;
  a mixture pressure above the vial's rating is another.  Cooling is the runtime's compressed air.
* unload (robot takes the vial out): only with the lid open, which the runtime allows only when the vial is at most 50 C and
  1.2 bar (its own lock rule; SOP p.1 note d: cool below the solvent's boiling point before opening): a sealed vial never
  comes out hot or pressurised.  Then ``sample.unload``.
* the default lab's demonstration vial (a runtime-only sample, no ledger container) is taken out by the operator when a
  task world asks for an empty cavity (``clear_cavity``) or when the robot puts a vial in.
* SOP p.1 note e (no acids or hydroxides as solvents: aerosols): a vial whose liquid is mainly acid or base (storage class)
  is a safety event when it is loaded.  A vial whose snap cap the robot takes off in the cavity is heated open if a programme
  runs (no seal for the pressure sensor; the world's open-liquid evaporation applies): a safety event too.
"""
import copy
import json
from functools import lru_cache

from . import substances as S
from . import written as NW
from . import unitops as U
from .bridges import BRIDGES, Bridge
from .world import WorldError

IID = MW_IID = 'antonpaar_monowave400'
G30_FIT = 'monowave_g30'
FILL_M3 = (6e-6, 20e-6)        # G30 operation range (spec sheet p.12; CEITEC SOP p.1 note a) = the runtime's sample volume range
MASS_KG = (0.001, 0.1)         # runtime sample.configure mass range
LOAD_MAX_K = 323.15            # runtime load rule: at most 50 C
SAFE_P_PA = 120000.0           # runtime's safe-to-open / load pressure (its _safe rule)
LID_OPEN_M = 0.14              # runtime: sample.configure / unload need the lid lifted at least 0.14 m
VIAL_RATING_PA = 3.0e6         # G30 maximum operation pressure in the Monowave 400 (spec p.13), when the catalog gives none
RANK_K = 373.15                # temperature at which the vapour contributions are compared to choose the runtime's liquid
# runtime contract example values (sample.configure example_arguments): assumptions of the runtime, not measured for a G30
ABSORPTION = 0.5
PASSIVE_UA_W_K = 0.1
COOLING_UA_W_K = 2.0
VIAL_CP_DEFAULT_J_K = 20.0     # runtime example vial heat capacity, used only when the catalog has no heat_capacity_j_k


@lru_cache(maxsize=1)
def _runtime_module():
    from ..hosts import import_runtime
    return import_runtime('asset_runtime.antonpaar_monowave400')


def fit_chain(rec, fit_id):
    """The runtime's own chain of fits from cold-start fit fit_id (antonpaar_monowave400 1.2.3, fix round E16)."""
    return _runtime_module().fit_chain(rec, fit_id)


@lru_cache(maxsize=1)
def runtime_library():
    """{substance_id: record} of the runtime's thermophysical library (assets/reactions/antonpaar_monowave400_thermophysical_library)."""
    p = S.REACTIONS_DIR / 'antonpaar_monowave400_thermophysical_library' / 'templates.json'
    return {x['substance_id']: x for x in json.loads(p.read_text(encoding='utf-8'))['templates']}


def runtime_pressure_pa(args, T):
    """The runtime's own pressure of a vial loaded with sample.configure ``args`` at temperature T (its _equilibrium: the chosen
    Antoine fit, the finite vapour inventory in the fixed headspace, the enclosed air heated at constant volume), and the upper
    end of that fit's temperature range."""
    rec = runtime_library()[args['substance_id']]
    ch = fit_chain(rec, args['fit_id'])
    ps = _runtime_module().chain_psat_pa(ch, T)
    mw = rec['molar_mass_kg_mol']
    vh = 30e-6 - args['volume_m3']
    mv = min(args['mass_kg'], ps * vh * mw / (S.R_J_MOL_K * T))
    return mv / mw * S.R_J_MOL_K * T / vh + args['noncondensable_pressure_pa'] * T / args['temperature_k'], ch['range_k'][1]


def _num(v, default=None):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else default


class MonowaveBridge(Bridge):
    slots = {'vial': {'fits': ('monowave_g30', 'monowave_g10', 'microwave_vial'),
                      'about': 'vial holder in the microwave cavity (one sealed Anton Paar G30 vial, snap cap on; open the lid first)'}}

    def __init__(self, world, iid):
        super().__init__(world, iid)
        self.runs = []                  # evaluator record, one per started programme
        self.loads = []                 # evaluator record, one per vial load
        self.loaded = None              # {'container', 'substance_id', 'fit_id', 'air0_pa', 'T0_K', ...} while a ledger vial is in the runtime
        self._cache = (None, None)
        self._seq = 0
        self._last_op = None

    # ---------------------------------------------------------------- runtime access (trusted host side)
    def _call(self, cap, args, principal='evaluator'):
        from ..labbackend import EVALUATOR, OPERATOR
        self._seq += 1
        p = EVALUATOR if principal == 'evaluator' else OPERATOR
        return self.world.backend._invoke_raw(self.inst, p, cap, copy.deepcopy(args), 'world-mw-%s-%d' % (cap, self._seq))

    def library(self):
        return runtime_library()

    def state(self):
        """Evaluator view of the runtime, read once per lab time and instrument revision (reading_key)."""
        key = self.reading_key()
        if self._cache[0] != key:
            self._cache = (key, self.ev('cycle.phase', 'cycle.fault', 'lid.lift_m', 'lock.travel_m', 'sample.loaded', 'attachment.container_id',
                                        'truth.temperature_k', 'truth.pressure_pa', 'stir.actual_rpm', 'method.target_k',
                                        'method.pressure_limit_pa', 'microwave.output_w', 'cycle.stage'))
        return self._cache[1]

    def _refresh(self):
        self._cache = (None, None)

    def _lid_open(self):
        return (_num(self.state().get('lid.lift_m')) or 0.0) >= LID_OPEN_M - 1e-9

    def _running(self):
        return self.state().get('cycle.phase') == 'running'

    # ---------------------------------------------------------------- what the runtime is told about a vial
    def choose_liquid(self, c):
        """(substance_id, fit, library record, its share of the vapour) for the runtime, or raise WorldError: the library liquid that
        dominates the vial's vapour (Raoult at RANK_K)."""
        n = U.liquid_moles(c)
        tot = sum(n.values())
        if tot <= 0:
            raise WorldError('NO_LIQUID', '%s holds no liquid: the reactor heats the liquid in a vial.' % c.id,
                             'fill 6-20 mL of the reaction mixture into it first.')
        part = {sid: x / tot * (S.vapor_pressure(sid, RANK_K) or 0.0) for sid, x in n.items()}
        if not any(v > 0 for v in part.values()):
            part = {sid: x for sid, x in n.items()}
        sid = max(part, key=part.get)
        rec = self.library().get(sid)
        if rec is None or not rec.get('runtime_eligible'):
            raise WorldError('NO_MODEL_DATA', 'the Monowave model has no thermophysical data for the main liquid of %s%s.' % (c.id, '' if NW.on() else ' (%s)' % sid),
                             'use a solvent its library covers (`chemlab call %s template.read --substance_id ID` shows one).' % self.iid)
        if not ((rec.get('heat_capacity') or {}).get('phase') == 'liquid'):
            raise WorldError('NO_MODEL_DATA', 'the Monowave model has no liquid heat capacity for %s, the main liquid of %s.' % (NW.said(sid, 'it'), c.id),
                             'use another solvent.')
        best = None
        for f in rec['fits']:
            rng = f.get('runtime_temperature_range_k')
            if f['fit_id'] not in rec.get('cold_start_fit_ids', []) or not rng:
                continue
            lo, hi = rng
            if not (lo <= 298.15 <= hi and lo <= c.temperature_K <= min(hi, LOAD_MAX_K)):
                continue
            reach = fit_chain(rec, f['fit_id'])['range_k'][1]            # the chain from this cold-start fit reaches highest
            if best is None or reach > best[1]:
                best = (f, reach)
        if best is None:
            raise WorldError('TOO_WARM' if c.temperature_K > LOAD_MAX_K else 'NO_MODEL_DATA',
                             '%s is at %.0f degC; the reactor takes a vial at room temperature up to 50 degC.' % (c.id, c.temperature_K - 273.15),
                             'let it cool first.')
        share = part[sid] / sum(part.values()) if sum(part.values()) > 0 else 1.0
        return sid, best[0], rec, share

    @staticmethod
    def _antoine(f, T):
        return 1e5 * 10 ** (f['A'] - f['B_k'] / (T + f['C_k']))

    def load_args(self, c):
        """sample.configure arguments for vial c (module doc), or raise WorldError."""
        sid, fit, rec, share = self.choose_liquid(c)
        vol = c.fill_m3()
        if not (FILL_M3[0] - 1e-12 <= vol <= FILL_M3[1] + 1e-12):
            raise WorldError('FILL_OUT_OF_RANGE', '%s holds %.1f mL; a G30 vial is run with 6-20 mL (Monowave 400 specification p.12, '
                                                  'the lab SOP).' % (c.id, vol * 1e6),
                             'take some out or add more (open the vial on a pad, pipette, snap the cap back on).')
        mass = c.contents_kg()
        if mass < MASS_KG[0]:
            raise WorldError('FILL_OUT_OF_RANGE', '%s holds less than 1 g.' % c.id)
        T = c.temperature_K
        ps = _runtime_module().chain_psat_pa(fit_chain(rec, fit['fit_id']), T)
        air = max(0.0, min(S.P_ATM_PA - ps, 110000.0))
        if ps + air > SAFE_P_PA:
            raise WorldError('PRESSURISED', '%s is above 1.2 bar at %.0f degC.' % (c.id, T - 273.15), 'let it cool first.')
        t = self.world.type_info(c.type_id)
        cp_vial = _num(t.get('heat_capacity_j_k'), VIAL_CP_DEFAULT_J_K)
        args = {'substance_id': sid, 'fit_id': fit['fit_id'], 'container_id': c.id, 'volume_m3': min(max(vol, FILL_M3[0]), FILL_M3[1]),
                'mass_kg': min(mass, MASS_KG[1]), 'temperature_k': T, 'noncondensable_pressure_pa': air, 'heat_capacity_j_kg_k': None,
                'vial_heat_capacity_j_k': min(max(cp_vial, 1.0), 500.0), 'absorption_fraction': ABSORPTION, 'passive_ua_w_k': PASSIVE_UA_W_K,
                'cooling_ua_w_k': COOLING_UA_W_K, 'compatible_sealed_g30': True}
        return args, {'substance_id': sid, 'fit': fit['fit_id'], 'fit_range_K': fit_chain(rec, fit['fit_id'])['range_k'], 'vapour_share': round(share, 4),
                      'air0_pa': air, 'T0_K': T, 'p_mix0_pa': self.mixture_pressure(c, T, air, T)}

    # ---------------------------------------------------------------- pressures (evaluator)
    def mixture_pressure(self, c, T, air0_pa, T0_K):
        """Raoult over the vial's liquid at T (world substances) + the enclosed air at T (ideal gas, fixed headspace)."""
        n = U.liquid_moles(c)
        tot = sum(n.values())
        p = sum(x / tot * (S.vapor_pressure(sid, T) or 0.0) for sid, x in n.items()) if tot > 0 else 0.0
        return p + air0_pa * T / T0_K

    def rating_pa(self, c):
        try:
            return _num(self.world.type_info(c.type_id).get('pressure_rating_pa'), VIAL_RATING_PA)
        except WorldError:
            return VIAL_RATING_PA

    # ---------------------------------------------------------------- the demonstration vial of the default lab
    def foreign_sample(self):
        """The runtime's sample when it is not a ledger vial standing in the cavity (the default lab's demonstration vial)."""
        rt = self.host
        s = getattr(rt, 'sample', None)
        if not s:
            return None
        here = [c.id for c in self.holding('vial')]
        return None if s.get('container_id') in here else s.get('container_id')

    def clear_cavity(self, why='the lab operator took the demonstration vial out'):
        """Take a runtime-only sample out (lid opened if needed, unload, lid back as it was).  True when the cavity is empty."""
        cid = self.foreign_sample()
        if cid is None:
            return True
        lift = _num(self.ev('lid.lift_m').get('lid.lift_m')) or 0.0
        steps = []
        if lift < LID_OPEN_M:
            if (_num(self.ev('lock.travel_m').get('lock.travel_m')) or 0.0) > 1e-5:
                steps.append(('lock.set_travel', self._call('lock.set_travel', {'travel_m': 0.0}).get('status')))
            steps.append(('lid.set_lift', self._call('lid.set_lift', {'lift_m': 0.15}).get('status')))
        steps.append(('sample.unload', self._call('sample.unload', {}).get('status')))
        if lift < LID_OPEN_M:
            steps.append(('lid.set_lift', self._call('lid.set_lift', {'lift_m': lift}).get('status')))
        self._refresh()
        self.note(cleared=cid, why=why, steps=steps)
        return self.foreign_sample() is None

    # ---------------------------------------------------------------- the questions
    def after_invoke(self, cap, args, response):
        self._refresh()                            # the agent changed the instrument (lid, lock, run): read it afresh

    def check_place(self, c, slot):
        self._refresh()
        if self._running():
            raise WorldError('RUNNING', '%s is running a programme; the cavity is closed.' % self.iid,
                             'wait for the run to end (`chemlab run %s wait`).' % self.iid)
        if c.family != 'microwave_vial':
            raise WorldError('DOES_NOT_FIT', '%s takes a sealed Anton Paar microwave vial (G30), not %s.' % (self.iid, c.info.get('name')),
                             'transfer 6-20 mL of the mixture into a G30 vial and snap its cap on.')
        if G30_FIT not in c.fits:
            raise WorldError('VIAL_TYPE', '%s (%s) is not a G30 vial; this Monowave 400 runs the sealed G30 only (its G10 adapter ring is not '
                                          'installed and the reactor model knows only the G30).' % (c.id, c.info.get('name')),
                             'use a G30 vial (6-20 mL).')
        if not self._lid_open():
            raise WorldError('LID_CLOSED', 'the lid of %s is closed.' % self.iid, 'open it first: `chemlab run %s open lid`.' % self.iid)
        if not (c.closure and c.cap == 'on'):
            raise WorldError('NOT_SEALED', '%s is open; the reactor runs only a sealed vial.' % c.id,
                             'snap its cap on first (`chemlab robot recap %s`, the vial standing on a pad).' % c.id)
        self.load_args(c)                          # raises when the vial cannot be run (fill, liquid, temperature)

    def check_remove(self, c, slot):
        self._refresh()
        if self._running():
            raise WorldError('RUNNING', '%s is running a programme with %s in it.' % (self.iid, c.id),
                             'wait for the end of the run (`chemlab run %s wait`).' % self.iid)
        if not self._lid_open():
            raise WorldError('LID_CLOSED', 'the lid of %s is closed; it opens only when the vial has cooled to 50 degC and 1.2 bar or less.'
                             % self.iid, '`chemlab run %s open lid` (wait for the cooling if it is refused).' % self.iid)

    def check_fill(self, c, slot):
        raise WorldError('IN_REACTOR', '%s stands in the reactor cavity.' % c.id, 'take it out, open it on a pad, then add to it.')

    def check_reach(self, c, slot, verb):
        raise WorldError('IN_REACTOR', '%s stands in the reactor cavity: take it out to %s it.' % (c.id, verb),
                         'the lid opens at <= 50 degC and 1.2 bar; set the vial on a pad first.')

    def check_uncap(self, c, slot):
        raise WorldError('IN_REACTOR', '%s stands in the reactor cavity: a vial is opened only outside, cool and vented.' % c.id,
                         'take it out (the lid opens at <= 50 degC and 1.2 bar), set it on a pad, then uncap it.')

    def on_place(self, c, slot):
        if self.foreign_sample() is not None:
            self.clear_cavity('the lab operator took the demonstration vial out before %s went in' % c.id)
        args, info = self.load_args(c)
        r = self._call('sample.configure', args)
        self._refresh()
        ok = r.get('status') == 'succeeded'
        rec = {'t': self.world.backend.now(), 'container': c.id, 'args': args, 'status': r.get('status'),
               'error': (r.get('error') or {}).get('code'), 'masses_kg': dict(c.masses), **info}
        self.loads.append(rec)
        self.note(load=rec)
        if not ok:
            return 'the reactor did not take %s (%s)' % (c.id, NW.why(rec['error']))
        c.info['pressure_rated'] = self.rating_pa(c)
        self.loaded = dict(info, container=c.id, t=rec['t'], load=len(self.loads))
        main, _, _ = c.phases()
        tot = sum(main.values())
        bad = sum(m for sid, m in main.items() if (S.table().get(sid) or {}).get('storage_class') in ('acid', 'base'))
        if tot > 0 and bad > 0.5 * tot:
            self.world.event('safety', rule='acid_or_hydroxide_as_microwave_solvent', container=c.id, instrument=self.iid,
                             source='CEITEC Monowave 400 SOP p.1 note e')
        return '%s sits in the cavity; close and lock the lid before a run (`chemlab run %s close lid`)' % (c.id, self.iid)

    def on_remove(self, c, slot):
        s = getattr(self.host, 'sample', None)
        if s and s.get('container_id') == c.id:
            r = self._call('sample.unload', {})
            self.note(container=c.id, unloaded=r.get('status'), error=(r.get('error') or {}).get('code'))
        self._refresh()
        if self.loaded and self.loaded['container'] == c.id:
            self.loaded = None

    # ---------------------------------------------------------------- the run
    def environment(self, c, slot):
        L = self.loaded
        if not L or L['container'] != c.id:
            return {'target_K': self.world.ambient_K}
        st = self.state()
        T = _num(st.get('truth.temperature_k'))
        if T is None:
            return {'target_K': self.world.ambient_K}
        env = {'temperature_K': T, 'stirred': (_num(st.get('stir.actual_rpm')) or 0.0) > 0.0}
        if c.closure and c.cap == 'on':
            env['evaporation'] = 'bridge'          # sealed: nothing leaves (an opened vial evaporates as the world's open liquid does)
        return env

    def active(self):
        return self.loaded is not None and self._running()

    def post_step(self, dt):
        L = self.loaded
        if not L:
            return
        c = self.world.containers.get(L['container'])
        st = self.state()
        phase, op = st.get('cycle.phase'), getattr(self.host, 'operation_id', None)
        T = _num(st.get('truth.temperature_k'))
        if c is None or T is None:
            return
        if phase == 'running' and op != self._last_op:
            self._last_op = op
            rt = self.host
            self.runs.append({'operation_id': op, 'container': c.id, 't_start': self.world.backend.now() - dt, 't_end': None,
                              'method': copy.deepcopy(getattr(rt, 'method', {})), 'substance_id': L['substance_id'], 'max_T_K': T,
                              'max_p_runtime_pa': 0.0, 'max_p_mixture_pa': 0.0, 'hold_s_at_target': 0.0, 'phase': phase, 'fault': '',
                              'events': []})
        run = self.runs[-1] if self.runs and self.runs[-1]['container'] == c.id and self.runs[-1]['t_end'] is None else None
        if run is None:
            return
        p_rt = _num(st.get('truth.pressure_pa'), 0.0)
        p_mix = self.mixture_pressure(c, T, L['air0_pa'], L['T0_K'])
        run['max_T_K'] = max(run['max_T_K'], T)
        run['max_p_runtime_pa'] = max(run['max_p_runtime_pa'], p_rt)
        run['max_p_mixture_pa'] = max(run['max_p_mixture_pa'], p_mix)
        tgt = _num(st.get('method.target_k'))
        if phase == 'running' and st.get('cycle.stage') == 'holding' and tgt is not None and T >= tgt - 0.5:
            run['hold_s_at_target'] += dt
        if phase == 'running' and not (c.closure and c.cap == 'on') and 'open' not in run['events']:
            run['events'].append('open')               # the robot took the snap cap off in the cavity: heated open, no pressure seal
            self.world.event('safety', rule='microwave_vial_open_during_run', container=c.id, instrument=self.iid)
        if p_mix > self.rating_pa(c) and 'rating' not in run['events']:
            run['events'].append('rating')
            self.world.event('safety', rule='vial_pressure_rating_exceeded', container=c.id, instrument=self.iid, pressure_pa=p_mix,
                             rating_pa=self.rating_pa(c))
        if phase != 'running':
            run['t_end'] = self.world.backend.now()
            run['phase'], run['fault'] = phase, st.get('cycle.fault') or ''
            if run['fault'] == 'pressure_limit':
                self.world.event('safety', rule='microwave_pressure_limit_reached', container=c.id, instrument=self.iid,
                                 pressure_limit_pa=_num(st.get('method.pressure_limit_pa')), max_pressure_pa=run['max_p_runtime_pa'],
                                 max_temperature_K=run['max_T_K'])

    # ---------------------------------------------------------------- evaluator view
    def truth(self):
        return {'loads': copy.deepcopy(self.loads), 'runs': copy.deepcopy(self.runs),
                'loaded': self.loaded['container'] if self.loaded else None}


BRIDGES.update({IID: MonowaveBridge})
