"""Solid analysis in the material world: the TA Instruments TGA 5500, the Nabertherm L 9/11/SKM muffle
furnace and the Rigaku MiniFlex 600 powder diffractometer take samples from the ledger.

Shared solid-state model (TGA pan and furnace crucible).  What happens to what is in an open pan or crucible at the instrument's
temperature is the world's: liquids evaporate and boil with the world's own model (unitops.evaporate: the bridge gives the
container the instrument's temperature, the furnace as the heat source and a heat conductance); solids decompose by the
solid-phase templates of the shared reaction file (assets/reactions/reaction_templates.json, conditions.phase 'solid': hydrate
dehydrations, carbonate / hydroxide / oxalate decompositions, each with its own onset temperature, rate and sources - the upper
bound of a window, the end of the TGA step in the file, is lifted (``solid_templates``); the same templates for the TGA and the
furnace) run by the world's kinetics on the container's temperature, the gases vented; organic
matter burns off in air (``organic_burnoff``, stated assumption below).  At 10 K/min these templates give (tga_sim, progress file):
CaC2O4.H2O 182-225 / 510-550 / 935-961 C (to CaO 38.4 %), CuSO4.5H2O 87-147 and ~268 C (63.9 %), Mg(OH)2 384-493 C, NaHCO3
143-201 C, MgCO3 514-640 C, ZnCO3 332-428 C, Cu2(OH)2CO3 321-407 C, CaCO3 873-983 C; gypsum stops at the hemihydrate (the
hemihydrate -> anhydrite step is not in the shared file) and anhydrous CuSO4 does not decompose (its 650 C step is not modelled):
tasks avoid those two above 200 C.
Organic burn-off (assumption, anchored on the standard ignition temperatures: Ph. Eur. 2.4.14 / USP <281> residue on ignition
600 +- 50 C, ASTM E1755 biomass ash 575 +- 25 C): organic species (ledger.is_organic, no metal in the formula: ``burnable``) in an open vessel in air are oxidised away
first-order, rate 0 below 300 C rising linearly to 1/600 s at 550 C and above (an organic film is gone within an hour at 600 C);
no char, no soot, no oxygen balance; inorganic salts, oxides and carbonates stay (their own templates decide).

TGA 5500 (``ta_tga5500``).  The robot sets a TA 100 uL platinum (952018.906) or ceramic (952018.907) pan with the sample on a free
autosampler tray position ``tray_2`` ... ``tray_25`` (25 positions: the runtime's carousel; the default lab keeps its polymer
reference pan in 1); the pan becomes a world-driven runtime sample (ta_tga5500 1.2.3 ``register_world_sample`` + evaluator
``tray.place``); ``autosampler.load`` hangs it on the balance in the furnace (the world follows the runtime's transfers), and
while it is there the bridge gives the runtime the cumulative mass loss of the ledger (``set_world_mass_loss``) after each step.
Refusals (manual): only TGA pans; not empty; not over the rim; a free tray position; no metal in a platinum pan (WWU TGA 5500 SOP
p.2: metals alloy with platinum, use alumina); pans go to the tray, never by hand onto the hook (SOP p.1: the autosampler loads).
The runtime's own limits hold (balance range, pan temperature limits: platinum 1000 C, ceramic 1200 C).

Nabertherm L 9/11/SKM (``nabertherm_l9``).  Up to four porcelain crucibles (Haldenwanger 79 MF/6, family 'crucible') stand on the
hearth (``hearth_1`` ... ``hearth_4``; chamber 230 x 240 x 170 mm, catalogue p.?; leave space between the charge and to the walls,
manual p.50).  The crucibles take the chamber temperature (runtime slot thermal.temperature_k) with the furnace as heat source.
Rules (operating instructions M01.1060): load and unload only with the door open (the heating switches off when it opens) and no
heating program running ("the heating program must be stopped while the furnace is being loaded", p.50-51); not hot ("if it can
be at all avoided, do not open the furnace when it is hot", p.51; charging furniture "must not be removed when hot", p.58: the
robot handles crucibles at or below 200 C - assumption, it holds no tongs); organic matter per charge at most 1 g (p.25: organic
gases must never exceed 3 % of the LEL in furnaces other than LV(T); the LV 9/11 ashing furnace with 6 air changes per minute
takes 15 g per charge, p.27 table - the 1 g for the L 9/11/SKM without forced air exchange is an assumption).

MiniFlex 600 (``rigaku_miniflex600_external_cooling``).  A glass sample holder with a 0.2 mm well (labware.rigaku_glass_holder_0p2mm,
the MiniFlex standard stage: Boise State SOP p.4, brochure p.6) filled with powder goes into the sample slot (``sample``) with the
door open; the bridge connects it (evaluator ``slot.set_sample`` with the holder's id) and, before every scan, gives the runtime
the pattern of what is in it (``host_load_template_sample``: the library's RRUFF / COD phases by weight fraction of the holder's
crystalline species; species without a library phase - organic crystals, liquids, glass - are the non-diffracting remainder:
the runtime renders no amorphous halo and no background, stated).  A holder with no library phase gives no response (the scan
is refused, as for an empty holder).  Holders: solid_tray S7-S8.

Consumables: the bridges stock the analysis station's solid tray ``solid_tray`` (layout.EXTRA_PLACES, not the glassware cabinet):
S1-S3 TGA platinum pans, S4-S6 porcelain crucibles, S7-S8 XRD glass holders.
"""
import json

from . import kinetics as K
from . import substances as S
from . import written as NW
from .bridges import BRIDGES, Bridge, _num
from .ledger import is_organic
from .world import WorldError

SOLID_TRAY = 'solid_tray'
SOLID_STOCK = {
    'tga_pan': ('tga_pan', 'labware.ta_tga_pan_pt_100ul', ['S1', 'S2', 'S3']),
    'crucible': ('crucible', 'labware.haldenwanger_crucible_79mf6', ['S4', 'S5', 'S6']),
    'xrd_holder': ('xrd_holder', 'labware.rigaku_glass_holder_0p2mm', ['S7', 'S8']),
}


def stock_solid_tray(world, *what):
    if SOLID_TRAY not in world.places:
        return
    for kind in what:
        prefix, tid, positions = SOLID_STOCK[kind]
        if tid not in world.catalog():
            continue
        for k, pos in enumerate(positions, 1):
            cid = '%s_%d' % (prefix, k)
            if cid in world.containers or world.occupant({'place': SOLID_TRAY, 'position': pos}) is not None:
                continue
            world.new_container(cid, tid, {'place': SOLID_TRAY, 'position': pos},
                                label='clean, empty %s' % (world.catalog()[tid].get('name_en') or tid))


# ======================================================================== shared solid-state model
_SOLID = {}


SOLID_T_MAX_K = 1473.15     # the hottest the TGA (ceramic pan) or the L9 (1100 C) gets


def solid_templates():
    """The shared reaction file's solid-phase templates (not the drying ovens' evaporation-as-reaction ones), each with the upper
    bound of its temperature window lifted to SOLID_T_MAX_K: in the shared file that bound is the end of the TGA step (a
    decomposition window such as 673-873 K for CaC2O4 -> CaCO3), not a temperature above which the solid stops decomposing - a
    calcination above it must still convert (stated model choice; the lower bound, the rate and the stoichiometry are the file's)."""
    if 'v' not in _SOLID:
        import copy
        out = []
        for t in S.templates().values():
            if t['conditions'].get('phase') != 'solid' or K.is_evaporation(t):
                continue
            t = copy.deepcopy(t)
            lo, hi = t['conditions'].get('temperature_K', [0.0, SOLID_T_MAX_K])
            t['conditions']['temperature_K'] = [lo, max(float(hi), SOLID_T_MAX_K)]
            out.append(t)
        _SOLID['v'] = out
    return _SOLID['v']


BURN_T0_K = 573.15          # organic burn-off starts (assumption, module doc)
BURN_T1_K = 823.15          # full rate from 550 C (ASTM E1755 575 +- 25 C, Ph. Eur. 2.4.14 / USP <281> 600 +- 50 C)
BURN_K_MAX = 1.0 / 600.0    # 1/s (assumption: an organic film is gone within an hour at 600 C)


def burn_rate(T):
    if T <= BURN_T0_K:
        return 0.0
    return BURN_K_MAX * min(1.0, (T - BURN_T0_K) / (BURN_T1_K - BURN_T0_K))


ORGANIC_ELEMENTS = {'C', 'H', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I'}


def burnable(sid):
    """Organic matter that burns off: ledger.is_organic and no metal in the formula (calcium oxalate hydrate, a metal salt of an
    organic acid, decomposes by its own templates instead)."""
    import re
    f = (S.table().get(sid) or {}).get('formula') or ''
    return is_organic(sid) and set(re.findall(r'[A-Z][a-z]?', f)) <= ORGANIC_ELEMENTS


def organic_burnoff(c, dt, T=None):
    """Organic species of an open container in air burn off (module doc); returns {sid: kg}."""
    import math
    k = burn_rate(c.temperature_K if T is None else T)
    gone = {}
    if k <= 0 or (c.closure and c.cap == 'on'):
        return gone
    f = -math.expm1(-k * dt)
    for sid, kg in list(c.masses.items()):
        if kg > 0 and burnable(sid):
            d = kg * f
            c.add(sid, -d)
            c.vented_kg[sid] = c.vented_kg.get(sid, 0.0) + d
            gone[sid] = d
    return gone


def solid_step(c, dt, kin, *, burn=True):
    """One step of the solid-state model on container c at its temperature (kinetics of the solid templates, gases vented)."""
    if not c.masses:
        return
    kin.step(c, dt, dissolved_only=False)
    if burn:
        organic_burnoff(c, dt)
    c.vent()


METALS = {'copper', 'iron', 'zinc', 'nickel', 'silver', 'palladium', 'indium', 'cadmium', 'gold', 'tin', 'aluminium', 'silicon'}


# ======================================================================== TGA 5500
TGA_IID = 'ta_tga5500'
TGA_N = 25
TGA_HEAT_CP = 1000.0        # J/(kg K) the runtime's sensible heat of the sample (its own example value; inorganic solids ~0.8-1.2 kJ/(kg K))


class TGA5500Bridge(Bridge):
    """TA TGA 5500 with its 25-position autosampler (module doc)."""
    slots = dict({'tray_%d' % n: {'fits': ('tga_pan',), 'about': (
        'autosampler tray position %d: a TA 100 uL platinum or ceramic TGA pan with 5-20 mg of sample (pans from solid_tray); the '
        'autosampler hangs it on the balance: `chemlab run %s load` (autosampler.load --position N) with the furnace open; position '
        '1 holds the lab\'s polymer reference pan; metals only in ceramic pans' % (n, TGA_IID)) if n == 2 else
        'autosampler tray position %d (TGA pan)' % n} for n in range(1, TGA_N + 1)},
        balance={'fits': (), 'about': 'the balance hook in the furnace: only the autosampler hangs a pan there or takes it off'})
    PASSIVE_SLOTS = tuple('tray_%d' % n for n in range(1, TGA_N + 1))

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_solid_tray(world, 'tga_pan')
        self.kin = {}               # container id -> VesselKinetics (solid templates)
        self.on_balance = None      # container id of the pan on the balance
        self.base_kg = None         # the runtime's sample mass at load (the loss is counted from it)
        self._load_from = None
        self._unload_to = None
        self.refs = {}              # container id -> world reference id

    @staticmethod
    def _pos(slot):
        return int(slot.split('_')[1]) if slot and slot.startswith('tray_') else None

    def _tray(self):
        return list(getattr(self.host, 'tray', None) or [None] * TGA_N)

    def check_place(self, c, slot):
        if slot == 'balance':
            raise WorldError('AUTOSAMPLER_ONLY', 'pans go onto the %s balance only with the autosampler (never by hand onto the hook).' % self.iid,
                             'place the pan on a tray position (%s:tray_N), then `chemlab call %s autosampler.load --position N`.' % (self.iid, self.iid))
        if c.family != 'tga_pan':
            raise WorldError('DOES_NOT_FIT', 'the %s autosampler takes TA TGA sample pans, not %s.' % (self.iid, c.info.get('name')),
                             'scrape 5-20 mg of the sample into a TGA pan (tga_pan_* on solid_tray), then place the pan.')
        if not c.masses:
            raise WorldError('EMPTY_PAN', '%s is empty: the balance is tared with the empty pan, a run needs a sample.' % c.id,
                             'scrape 5-20 mg of the sample into it first.')
        brim = c.info.get('brim_capacity_m3') or c.capacity_m3
        if brim and c.fill_m3() > brim * (1 + 1e-9):
            raise WorldError('PAN_OVERFILLED', '%s is filled above its rim: the sample would fall off in the furnace.' % c.id, 'use less sample.')
        metals = [sid for sid in c.masses if sid in METALS]
        if metals and 'platinum' in (c.info.get('name') or '').lower():
            raise WorldError('METAL_IN_PLATINUM', '%s holds %s: metals alloy with a platinum pan and ruin it (TGA SOP: metals only in '
                             'alumina pans).' % (c.id, ', '.join(NW.said(metals, 'metal'))), 'use a ceramic (alumina) TGA pan for this sample.')
        n = self._pos(slot)
        if self._tray()[n - 1] is not None:
            raise WorldError('TRAY_POSITION_OCCUPIED', 'tray position %d of %s holds a pan already.' % (n, self.iid),
                             '`chemlab robot look %s` lists the free positions.' % self.iid)

    def check_remove(self, c, slot):
        if slot == 'balance' or c.id == self.on_balance:
            raise WorldError('IN_FURNACE', '%s hangs on the %s balance: only the autosampler takes it off.' % (c.id, self.iid),
                             '`chemlab call %s autosampler.unload --position N` (a free tray position; furnace open and cold).' % self.iid)
        n = self._pos(slot)
        if n is not None and getattr(self.host, 'transfer', None) and self.host.transfer.get('position') == n:
            raise WorldError('SAMPLER_MOVING', 'the autosampler is working at tray position %d.' % n, 'wait until it has finished.')

    def check_reach(self, c, slot, verb):
        raise WorldError('NO_ACCESS', '%s stands in the %s autosampler (%s): pick it up first to %s it.' % (c.id, self.iid, slot, verb))

    def _sample(self, c, rid):
        mat = 'platinum' if 'platinum' in (c.info.get('name') or '').lower() else 'ceramic'
        return {'reference_id': rid, 'mass_kg': c.contents_kg(), 'pan_material': mat, 'heat_capacity_j_kg_k': TGA_HEAT_CP,
                'loss_relaxation_s': 1.0, 'loss_heat_j_kg': 0.0, 'oxidation_capacity_fraction': 0.0, 'oxidation_rate_s_inv': 0.1,
                'oxidation_activation_j_mol': 50000.0, 'oxidation_reference_temperature_k': 600.0, 'oxidation_heat_j_kg': 0.0,
                'accept_engineering': True, 'accept_curve_projection': True, 'accept_condition_transfer': True, 'accept_cold_extension': True}

    def on_place(self, c, slot):
        n = self._pos(slot)
        if n is None:
            return ''
        sid = self.sample_id(c)
        rid = 'world:%s' % sid
        try:
            self.host_call('register_world_sample', reference_id=rid, evidence='world ledger of %s (bridges_solid: world evaporation, '
                           'solid templates, organic burn-off)' % c.id,
                           maximum_temperature_k=1273.15 if 'platinum' in (c.info.get('name') or '').lower() else 1473.15)
        except Exception as exc:
            self.note(container=c.id, position=n, refused=str(exc)[:160])
            return 'the TGA did not take the pan: %s' % NW.why(exc)
        r = self.ev_invoke('tray.place', {'position': n, 'sample': self._sample(c, rid)})
        if r.get('status') != 'succeeded':
            self.note(container=c.id, position=n, refused=r.get('error'))
            return 'the TGA did not take the pan: %s' % NW.why((r.get('error') or {}).get('message') or (r.get('error') or {}).get('code'))
        self.refs[c.id] = rid
        self.note(container=c.id, position=n, registered=sid, reference=rid, mass_kg=c.contents_kg())
        return 'the pan is on autosampler tray position %d (`chemlab call %s autosampler.load --position %d` hangs it on the balance)' % (n, self.iid, n)

    def on_remove(self, c, slot):
        n = self._pos(slot)
        if n is not None and self._tray()[n - 1] is not None:
            r = self.ev_invoke('tray.remove', {'position': n})
            self.note(container=c.id, position=n, removed=r.get('status'))

    def after_invoke(self, cap, args, response):
        if response.get('status') not in ('succeeded', 'accepted'):
            return
        if cap == 'autosampler.load':
            n = (args or {}).get('position')
            occ = self.world.occupant({'instrument': self.iid, 'slot': 'tray_%s' % n})
            self._load_from = (occ.id if occ is not None else None, n)
        if cap == 'autosampler.unload':
            self._unload_to = (args or {}).get('position')
        self.sync()
        if cap == 'acquisition.start':
            self.note(run=(response.get('result') or {}).get('operation_id') or getattr(self.host, 'operation_id', None), pan=self.on_balance)

    def runs(self):
        """[{'run', 'pan', 't', 'result': the runtime's frozen result or None}] of the agent's TGA runs (evaluator)."""
        rec = getattr(self.host, 'records', None) or {}
        return [dict(n, result=rec.get(n['run'])) for n in self.notes if 'run' in n]

    def sync(self):
        h = self.host
        if getattr(h, 'transfer', None):
            return
        if self._load_from is not None and h.sample is not None and getattr(h, 'balance_origin', None) == self._load_from[1]:
            cid = self._load_from[0]
            self._load_from = None
            if cid is not None:
                c = self.world.containers[cid]
                c.location = {'instrument': self.iid, 'slot': 'balance'}
                self.on_balance = cid
                self.base_kg = float(h.sample['mass_kg'])
                self._push(c)
        elif self._load_from is not None and h.sample is None and self._tray()[self._load_from[1] - 1] is not None:
            self._load_from = None
        if self.on_balance is not None and h.sample is None:
            n = self._unload_to
            if n is None or self._tray()[n - 1] is None:
                return
            c = self.world.containers[self.on_balance]
            c.location = {'instrument': self.iid, 'slot': 'tray_%d' % n}
            self.note(container=c.id, unloaded_to=n)
            self.on_balance = None
            self.base_kg = None
            self._unload_to = None

    def _push(self, c):
        if self.base_kg is None:
            return
        loss = max(0.0, min(self.base_kg, self.base_kg - c.contents_kg()))
        try:
            self.host_call('set_world_mass_loss', loss_kg=loss)
        except Exception as exc:
            self.note(container=c.id, push_failed=str(exc)[:120])

    def environment(self, c, slot):
        if slot == 'balance':
            h = self.host
            g = float(((getattr(h, 'plant', None) or {}).get('sample_conductance_w_k')) or 0.05)
            return {'temperature_K': float(getattr(h, 'sample_temperature', self.world.ambient_K)),
                    'source_K': float(getattr(h, 'furnace', self.world.ambient_K)), 'ua_w_k': g}
        return {'target_K': self.world.ambient_K}

    def post_step(self, dt):
        if self._load_from is not None or self._unload_to is not None:
            self.sync()
        if self.on_balance is None:
            return
        c = self.world.containers[self.on_balance]
        kin = self.kin.setdefault(c.id, K.VesselKinetics(scope=solid_templates()))
        ox = float((self.ev('gas.oxygen_fraction').get('gas.oxygen_fraction')) or 0.0)
        solid_step(c, dt, kin, burn=ox >= 0.15)            # organics burn only in an oxygen-rich purge (air 0.21)
        self._push(c)

    def active(self):
        return self.on_balance is not None or bool(getattr(self.host, 'transfer', None)) or self._load_from is not None


# ======================================================================== Nabertherm L 9/11/SKM
L9_IID = 'nabertherm_l9'
L9_HEARTH = 4
L9_HOT_HANDLING_K = 473.15      # assumption (module doc): the robot handles crucibles at or below 200 C
L9_ORGANIC_LIMIT_KG = 1e-3      # assumption (module doc): 1 g organic matter per charge
L9_UA_W_K = 0.5                 # assumption: heat conductance chamber -> crucible contents (radiation + convection; boiling heat only)


class NaberthermL9Bridge(Bridge):
    """Nabertherm L 9/11/SKM muffle furnace (module doc)."""
    slots = dict({'hearth_%d' % n: {'fits': ('crucible',), 'about': (
        'hearth position %d of the furnace chamber: a porcelain crucible (crucible_* on solid_tray) with the sample, open; door '
        'open, no heating program running and the chamber at or below 200 C to load or unload (manual p.50-51); at most 1 g of '
        'organic matter per charge; `chemlab run %s set-temp ..` or a program heats it' % (n, L9_IID)) if n == 1 else
        'hearth position %d (porcelain crucible)' % n} for n in range(1, L9_HEARTH + 1)})

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_solid_tray(world, 'crucible')
        self.kin = {}
        self._charged = {}          # container id -> time it went in

    def _state(self):
        return self.ev('door.closed', 'program.running', 'thermal.temperature_k')

    def _T(self):
        return float(_num(self.ev('thermal.temperature_k').get('thermal.temperature_k')) or self.world.ambient_K)

    def _handling(self, c, what):
        st = self._state()
        if st.get('door.closed'):
            raise WorldError('DOOR_CLOSED', 'the door of %s is closed: %s.' % (self.iid, what), '`chemlab run %s door open`.' % self.iid)
        if st.get('program.running'):
            raise WorldError('PROGRAM_RUNNING', 'a heating program runs in %s: the program must be stopped while the furnace is loaded '
                             '(operating instructions p.50).' % self.iid, '`chemlab call %s thermal.stop_program` (or program.stop) first.' % self.iid)
        T = float(_num(st.get('thermal.temperature_k')) or self.world.ambient_K)
        if T > L9_HOT_HANDLING_K:
            raise WorldError('FURNACE_HOT', 'the chamber of %s is at %.0f C: crucibles are loaded and taken out cool (at most 200 C here; '
                             'manual p.51, p.58).' % (self.iid, T - 273.15),
                             'let it cool (set-temp 25C or switch the heating off; an open door cools faster), then try again.')

    def check_place(self, c, slot):
        if c.family != 'crucible':
            raise WorldError('DOES_NOT_FIT', 'the hearth of %s takes porcelain crucibles, not %s.' % (self.iid, c.info.get('name')),
                             'put the sample into a crucible (crucible_* on solid_tray) and place that.')
        if c.closure and c.cap == 'on':
            raise WorldError('CLOSED_VESSEL', '%s is closed: ashing needs an open crucible.' % c.id, 'remove the lid first.')
        self._handling(c, 'nothing goes in')
        org = sum(kg for x in self.holding() for sid, kg in x.masses.items() if burnable(sid)) + \
            sum(kg for sid, kg in c.masses.items() if burnable(sid))
        if org > L9_ORGANIC_LIMIT_KG:
            raise WorldError('ORGANIC_LOAD', 'the charge would hold %s of organic matter: the L 9/11/SKM has no exhaust system for '
                             'ashing (organic gases must stay below 3 %% of the LEL, manual p.25; this lab allows 1 g per charge).' % NW.said(
                                 '%.2f g' % (org * 1e3), 'more than 1 g'),
                             'use less sample per crucible or fewer crucibles.')

    def check_remove(self, c, slot):
        self._handling(c, 'nothing comes out')

    def check_reach(self, c, slot, verb):
        raise WorldError('NO_ACCESS', '%s stands in the %s chamber: take it out (door open, cool) to %s it.' % (c.id, self.iid, verb))

    def encloses(self, c, slot):
        """The closed furnace chamber is not open to the room (world.hood_hazard's closed-chamber rule; request lab3_cao_hood_rule (a),
        11-26): with the door shut the crucibles on the hearth are inside the insulated chamber."""
        return bool(self._state().get('door.closed'))

    def on_place(self, c, slot):
        self._charged[c.id] = self.world.backend.now()
        self.note(container=c.id, slot=slot, charged=dict(c.masses))
        return '%s is on the hearth (%s); close the door and heat (set-temp or a program)' % (c.id, slot)

    def on_remove(self, c, slot):
        self.note(container=c.id, slot=slot, discharged=dict(c.masses), T_K=c.temperature_K)

    def environment(self, c, slot):
        T = self._T()
        return {'temperature_K': T, 'source_K': T, 'ua_w_k': L9_UA_W_K}

    def post_step(self, dt):
        for c in self.holding():
            kin = self.kin.setdefault(c.id, K.VesselKinetics(scope=solid_templates()))
            solid_step(c, dt, kin, burn=True)

    def active(self):
        if not self.holding():
            return False
        return self._T() > self.world.ambient_K + 5.0 or bool(self.ev('program.running').get('program.running'))


# ======================================================================== MiniFlex 600
XRD_IID = 'rigaku_miniflex600_external_cooling'
XRD_PHASES = {   # shared-table id -> XRD library phase (RRUFF / COD record of the same compound; formula checked at import)
    'calcium_carbonate': 'calcite', 'calcium_oxide': 'lime', 'calcium_sulfate_dihydrate': 'gypsum', 'copper_sulfate_pentahydrate': 'chalcanthite',
    'calcium_oxalate_monohydrate': 'whewellite', 'sodium_chloride': 'halite', 'potassium_chloride': 'sylvite', 'silica': 'quartz',
    'magnesium_oxide': 'periclase', 'magnesium_hydroxide': 'brucite', 'zinc_oxide': 'zincite', 'copper_oxide': 'tenorite',
    'iron_oxide_hematite': 'hematite', 'iron_oxide_magnetite': 'magnetite', 'aluminium_oxide': 'corundum', 'sodium_bicarbonate': 'nahcolite',
    'sodium_carbonate': 'natrite', 'magnesium_carbonate': 'magnesite', 'zinc_carbonate': 'smithsonite', 'basic_copper_carbonate': 'malachite',
    'ammonium_chloride': 'salammoniac', 'sodium_nitrate': 'nitratine', 'potassium_nitrate': 'niter', 'silver_nitrate': 'silver_nitrate',
    'boric_acid': 'sassolite', 'silicon': 'silicon', 'graphite': 'graphite', 'manganese_dioxide': 'pyrolusite', 'nickel_oxide': 'bunsenite',
    'sodium_sulfate': 'thenardite', 'silver_chloride': 'chlorargyrite', 'copper': 'copper', 'iron': 'iron', 'nickel': 'nickel',
    'palladium': 'palladium', 'silver': 'silver', 'sodium_tetraborate_decahydrate': 'borax'}


def _xrd_library():
    if 'v' not in _XRD:
        p = S.REACTIONS_DIR / 'rigaku_miniflex600_xrd_library' / 'templates.json'
        _XRD['v'] = {t['substance_id']: t for t in json.loads(p.read_text(encoding='utf-8'))['templates']}
    return _XRD['v']


_XRD = {}


def xrd_phases(masses):
    """[{'phase_id', 'weight_fraction'}] of contents {sid: kg} (crystalline species with a library phase; the rest does not diffract)."""
    tot = sum(masses.values())
    if tot <= 0:
        return []
    lib = _xrd_library()
    acc = {}
    for sid, kg in masses.items():
        ph = XRD_PHASES.get(sid)
        if ph and ph in lib and kg > 0 and S.ledger_phase(sid, 298.15) == 'solid':
            acc[ph] = acc.get(ph, 0.0) + kg / tot
    out = [{'phase_id': p, 'weight_fraction': round(min(1.0, w), 6)} for p, w in sorted(acc.items(), key=lambda x: -x[1]) if w >= 1e-4][:8]
    over = round(sum(p['weight_fraction'] for p in out) - 1.0, 6)
    if over > 0:                                    # rounding: the loader takes no phases that add up to more than 1; the largest gives way
        out[0]['weight_fraction'] = round(out[0]['weight_fraction'] - over, 6)
    return out


class MiniFlex600Bridge(Bridge):
    """Rigaku MiniFlex 600 (module doc)."""
    slots = {'sample': {'fits': ('xrd_holder',), 'about': (
        'sample slot of the standard stage: a glass holder with a 0.2 mm well (xrd_holder_* on solid_tray) filled flush with the '
        'powder (scrape about 50-80 mg into it on a pad); open the door first (`chemlab call %s access.set_door_angle --angle_rad '
        '1.2`), close it for the scan; the library holds 86 inorganic phases (RRUFF / COD): a holder with none of them gives no '
        'pattern' % XRD_IID)}}

    def __init__(self, world, iid):
        super().__init__(world, iid)
        stock_solid_tray(world, 'xrd_holder')
        self.loaded_key = None
        self._was = None

    def _inst(self):
        h = self.host
        return h._instances.get(self.inst.host.instance_id) if hasattr(h, '_instances') else None

    def _door_open(self):
        return (_num(self.ev('access.door_angle_rad').get('access.door_angle_rad')) or 0.0) > 1e-6

    def _need_access(self, what):
        inst = self._inst() or {}
        if inst.get('running'):
            raise WorldError('SCAN_RUNNING', 'a scan runs in %s: %s.' % (self.iid, what), 'wait for it to end (or stop it).')
        if not self._door_open():
            raise WorldError('DOOR_CLOSED', 'the door of %s is closed: %s.' % (self.iid, what),
                             '`chemlab call %s access.set_door_angle --angle_rad 1.2`.' % self.iid)

    def check_place(self, c, slot):
        if c.family != 'xrd_holder':
            raise WorldError('DOES_NOT_FIT', 'the %s stage takes a flat sample holder, not %s.' % (self.iid, c.info.get('name')),
                             'fill an XRD glass holder (xrd_holder_* on solid_tray) with the powder and place that.')
        if not c.masses:
            raise WorldError('EMPTY_HOLDER', '%s is empty: fill its well with the powder first.' % c.id,
                             '`chemlab robot scrape --from X --to %s --mass 60mg` on a pad.' % c.id)
        self._need_access('the sample slot cannot be reached')
        if self.holding('sample'):
            raise WorldError('SLOT_OCCUPIED', 'the sample slot of %s holds %s.' % (self.iid, self.holding('sample')[0].id), 'take it out first.')

    def check_remove(self, c, slot):
        self._need_access('the holder cannot be taken out')

    def check_reach(self, c, slot, verb):
        raise WorldError('NO_ACCESS', '%s is in the %s: take it out to %s it.' % (c.id, self.iid, verb))

    def on_place(self, c, slot):
        r = self.ev_invoke('slot.set_sample', {'connection_id': c.id})
        self.loaded_key = None
        self.note(container=c.id, connected=r.get('status'), phases=xrd_phases(dict(c.masses)))
        self.load(c)
        return '%s is in the sample slot (close the door, switch the X-ray source on and scan)' % c.id

    def on_remove(self, c, slot):
        inst = self._inst() or {}
        if inst.get('sample') == c.id:
            self.ev_invoke('slot.set_sample', {'connection_id': None})
        self.loaded_key = None

    def load(self, c):
        """The holder's pattern into the runtime for the current tube / slit settings (no-op while a scan runs or nothing changed)."""
        inst = self._inst()
        if inst is None or inst.get('running') or inst.get('sample') != c.id or None in (inst.get('voltage'), inst.get('current'), inst.get('slit')):
            return None
        phases = xrd_phases(dict(c.masses))
        key = (c.id, json.dumps(phases, sort_keys=True), inst.get('voltage'), inst.get('current'), inst.get('slit'))
        if key == self.loaded_key and inst.get('response') is not None:
            return None
        if not phases:
            self.note(container=c.id, no_library_phase=sorted(c.masses))
            self.loaded_key = key
            return None
        try:
            meta = self.host_call('host_load_template_sample', instance_id=self.inst.host.instance_id, phases=phases)
        except Exception as exc:
            self.note(container=c.id, load_failed=str(exc)[:160])
            return None
        self.loaded_key = key
        self.note(container=c.id, loaded=phases, non_diffracting=meta.get('non_diffracting_fraction'))
        return meta

    def before_invoke(self, cap, args):
        if cap == 'xrd.start_scan':
            for c in self.holding('sample'):
                self.load(c)

    def after_invoke(self, cap, args, response):
        if cap == 'xrd.start_scan' and response.get('status') in ('succeeded', 'accepted'):
            hold = self.holding('sample')
            inst = self._inst() or {}
            self.note(scan=self.world.backend.now(), holder=hold[0].id if hold else None, phases=xrd_phases(dict(hold[0].masses)) if hold else [],
                      started_at=inst.get('started_at'), method=dict(inst.get('method') or {}))

    def scans(self):
        """[{'holder', 'phases', 't', 'status', 'points'}] of the agent's scans (evaluator; status from the runtime when it is the last)."""
        out = [dict(n) for n in self.notes if 'scan' in n]
        inst = self._inst() or {}
        for k, n in enumerate(out):
            last = k == len(out) - 1
            n['status'] = inst.get('status') if last else 'superseded'
            n['points'] = len(inst.get('pattern') or []) if last else None
        ends = [n for n in self.notes if 'scan_end' in n]
        for n in out:
            e = [x for x in ends if x.get('started_at') == n.get('started_at')]
            if e:
                n['status'] = e[-1]['status']
                n['points'] = e[-1]['points']
        return out

    def post_step(self, dt):
        inst = self._inst() or {}
        st = inst.get('status')
        if self._was == 'running' and st != 'running':
            self.note(scan_end=self.world.backend.now(), started_at=inst.get('started_at'), status=st, points=len(inst.get('pattern') or []))
        self._was = st

    def active(self):
        return bool((self._inst() or {}).get('running'))


BRIDGES[TGA_IID] = TGA5500Bridge
BRIDGES[L9_IID] = NaberthermL9Bridge
BRIDGES[XRD_IID] = MiniFlex600Bridge
