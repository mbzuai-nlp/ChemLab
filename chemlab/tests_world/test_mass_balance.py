"""World self-test: mass and element balance of the material world.

1. Every reaction template the world can run (the shared library + the world patch layer, substances.templates()) balances: the
   reactant mass equals the product mass (molar masses of substances.json, the template's stoichiometry) and every element
   balances (formulas of substances.json; polymer formulas '(..)n' are checked by mass only).
2. A kinetics step conserves mass and elements for every solution template (a container with its reactants, gates and drives).
3. Alkaline ester hydrolysis (kinetics.py 'alkaline_hydrolysis'): conserved in a container and in the FLLEX pool hook.
4. A task gold run, traced: every change of a container's ledger is booked by the code that made it (Container.add and a
   whole-ledger assignment, wrapped for the run only); at the end the world's matter must close:
       ledger at the start (all containers, after the task world is set up) + recorded sources
         = ledger at the end + recorded sinks + what instruments hold
   per element (mol) and in total (kg).  Recorded sinks: the containers' vented_kg (evaporation, venting, rotavap pumping, oven
   drying), spill events (spilled_kg), used filter papers with solid the robot discarded ('discarded' events), MP70 capillaries
   (bridge notes, mass_kg).  Instrument stores: the FLLEX holdup, the
   H-Cube line holdup, vented gas, spills and the runtime's cells (substrate, product, hydrogen), the Selekt holdup and waste
   (sample part).  Sources from outside the ledger: oxygen the photoreactor dissolves from the air, the Selekt eluent from the
   instrument's own solvent lines (booked from the trace: the inlet solvents' net flow).  Reactions (kinetics.py) must conserve
   mass and every element on their own.
   The gas network (world/gas.py) is part of the books: the gas in its lines (ports, tubing, condensate) is a
   store, what it vented (relief, open ends, leaks, draws to the room, disconnected tubing) a sink; sources are the gas the
   cylinders and generators delivered, the lab air and spray gas that entered lines and vessels; a bridge's net.take / net.put
   (traced by caller) is a sink / source unless it trades with a ledger in the same call (GAS_INTERNAL_CALLERS: the tube
   furnace's gas-solid reaction).  The CEM evaporator's holdup (pool, outlet, liquid in the gas line, condensate in its line)
   is a store, its bleed a sink, a feed from its default bottle a source.  Bridges with mass_records(): KF 899 (samples in the
   titration cell), DMA 5002 and Abbemat (sample cleaned into their waste), Syrris Asia.  Booked from the trace as sources: water
   vapour an open container takes up from the surrounding gas (world/atmosphere.py), what bridges_mix's _book brings in (PureSolv
   solvent from its reservoirs, water a sorption chamber's humidity puts on a sample).

    cd chemlab/tests_world && python -m unittest test_mass_balance          (about 2 min: two L5 + three short L4 golds)
    python test_mass_balance.py --tasks ID[,ID...] [--json OUT]           (any task gold; the L4/L5 sweep)
    CHEMLAB_MASS_BALANCE_TASKS=id1,id2 <python> -m unittest test_mass_balance          (other golds in the unit test)
"""
import json
import math
import os
import re
import sys
import tempfile
import time
import unittest
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemlab.world import kinetics as K                    # noqa: E402
from chemlab.world import ledger as LG                     # noqa: E402
from chemlab.world import substances as S                  # noqa: E402

LEDGER_FILE = os.path.abspath(LG.__file__)
MASS_REL_TOL = 1e-3            # template mass balance: table molar masses are rounded (largest seen 4.3e-5)
ELEMENT_ABS_TOL = 1e-6         # template element balance, atoms per formula unit
TASK_REL_TOL = 1e-6            # task closure: |residual| / matter moved during the run
RX_REL_TOL = 1e-4              # reactions of a run: net mass / mass reacted, element residual / atoms reacted (molar-mass rounding)
DEFAULT_TASKS = ('l5_photooxygenation', 'l5_isoamyl_acetate',
                 'l4_parr_h2_charge_1', 'l4_kf_water_1', 'l4_liquid_identity_1')   # gas network, KF 899, DMA + Abbemat books
GAS_INTERNAL_CALLERS = ('bridges_react.py:_react_in_gas',)   # net.take / net.put that trade with a container ledger in the same call

# ---------------------------------------------------------------------------------------------- formulas
ATOMIC = {'H': 1.008, 'C': 12.011, 'N': 14.007, 'O': 15.999, 'Na': 22.990, 'K': 39.098, 'Cl': 35.45, 'S': 32.06, 'P': 30.974,
          'Br': 79.904, 'I': 126.904, 'F': 18.998, 'B': 10.81, 'Si': 28.085, 'Fe': 55.845, 'Cu': 63.546, 'Zn': 65.38, 'Mg': 24.305,
          'Ca': 40.078, 'Pd': 106.42, 'Ag': 107.868, 'Mn': 54.938, 'Ti': 47.867, 'Al': 26.982, 'Li': 6.94, 'Co': 58.933,
          'Ni': 58.693, 'Pt': 195.08, 'Au': 196.97, 'Cr': 51.996, 'Sn': 118.71, 'Ba': 137.33, 'Ce': 140.12, 'Zr': 91.224,
          'Hg': 200.59, 'Pb': 207.2, 'Se': 78.971, 'Ru': 101.07, 'Rh': 102.91, 'Ga': 69.723, 'In': 114.82, 'Mo': 95.95, 'W': 183.84,
          'V': 50.942, 'Sr': 87.62, 'Cs': 132.91, 'Bi': 208.98, 'As': 74.922, 'Sb': 121.76, 'Te': 127.6, 'Ge': 72.63, 'Y': 88.906,
          'La': 138.91, 'Nd': 144.24, 'Eu': 151.96, 'Gd': 157.25, 'Er': 167.26, 'Yb': 173.05, 'Hf': 178.49, 'Ta': 180.95,
          'Ir': 192.22, 'Os': 190.23, 'Re': 186.21, 'Cd': 112.41, 'Rb': 85.468, 'Be': 9.0122, 'Sc': 44.956, 'Nb': 92.906,
          'Tl': 204.38, 'U': 238.03, 'Ar': 39.948, 'He': 4.0026, 'Ne': 20.18, 'Xe': 131.29, 'Kr': 83.798, 'D': 2.014}


def parse_formula(formula):
    """{element: count} of a condensed formula of substances.json ('CH3COO(CH2)3CH3', 'K3[Fe(C2O4)3]', 'CaSO4·0.5H2O',
    'C2H5OH(g)', '(Z)-C6H5N=NC6H5', 'C21H19O2+ Cl2CHCOO−'); None for a polymer '(..)n' or an unreadable one."""
    f = re.sub(r'\((g|l|s|aq)\)$', '', (formula or '').strip())
    if not f or re.search(r'\)n$', f):
        return None
    f = re.sub(r'^\((Z|E)\)-', '', f)
    f = f.replace('[', '(').replace(']', ')').replace('=', '').replace('≡', '').replace('+', ' ').replace('−', ' ')
    total = {}
    for ion in f.split():
        for part in ion.split('·'):
            m = re.match(r'^(\d+(?:\.\d+)?)(.*)$', part)
            mult, body = (float(m.group(1)), m.group(2)) if m else (1.0, part)
            stack, i = [{}], 0
            while i < len(body):
                ch = body[i]
                if ch == '(':
                    stack.append({})
                    i += 1
                elif ch == ')':
                    i += 1
                    j = i
                    while j < len(body) and body[j].isdigit():
                        j += 1
                    n = int(body[i:j]) if j > i else 1
                    i = j
                    if len(stack) < 2:
                        return None
                    for e, c in stack.pop().items():
                        stack[-1][e] = stack[-1].get(e, 0) + c * n
                else:
                    m2 = re.match(r'([A-Z][a-z]?)(\d*)', body[i:])
                    if not m2 or m2.group(1) not in ATOMIC:
                        return None
                    stack[-1][m2.group(1)] = stack[-1].get(m2.group(1), 0) + (int(m2.group(2)) if m2.group(2) else 1)
                    i += len(m2.group(0))
            if len(stack) != 1:
                return None
            for e, c in stack[0].items():
                total[e] = total.get(e, 0) + c * mult
    return total


def elements_of(sid):
    rec = S.table().get(sid) or {}
    return parse_formula(rec.get('formula'))


def element_vector(masses):
    """{element: mol} of {sid: kg}; species without a readable formula under their own key ('#sid' in kg)."""
    out = defaultdict(float)
    for sid, kg in masses.items():
        if not kg:
            continue
        el = elements_of(sid) if S.known(sid) and S.table()[sid].get('molar_mass_kg_mol') else None
        if el is None:
            out['#' + sid] += kg
            continue
        n = kg / S.molar_mass(sid)
        for e, c in el.items():
            out[e] += n * c
    return out


def template_balance(t):
    """(reactant kg/mol, product kg/mol, {element: product - reactant atoms} or None when a formula is unreadable)."""
    def side(key):
        m, el, ok = 0.0, defaultdict(float), True
        for sid, nu in t[key].items():
            m += float(nu) * S.molar_mass(sid)
            p = elements_of(sid)
            if p is None:
                ok = False
                continue
            for e, c in p.items():
                el[e] += float(nu) * c
        return m, el, ok
    mr, er, okr = side('reactants')
    mp, ep, okp = side('products')
    diff = {e: ep.get(e, 0.0) - er.get(e, 0.0) for e in set(er) | set(ep)} if okr and okp else None
    return mr, mp, diff


# ---------------------------------------------------------------------------------------------- the tracer
class Tracer:
    """Books every ledger change (kg per substance) by the code that made it ('file.py:function', the first frame outside
    ledger.py).  install() wraps Container.add and the 'masses' attribute; uninstall() restores them."""

    def __init__(self):
        self.book = defaultdict(lambda: defaultdict(float))
        self.gas_book = defaultdict(lambda: defaultdict(float))     # caller -> {sid: mol} put into (+) / taken out of (-) the gas network
        self.direct_supply = defaultdict(float)                      # {sid: mol} a bridge drew from a cylinder / generator itself
        self._orig = None
        self._gas_orig = None

    @staticmethod
    def _caller():
        f = sys._getframe(2)
        while f is not None and os.path.abspath(f.f_code.co_filename) == LEDGER_FILE:
            f = f.f_back
        return '?' if f is None else '%s:%s' % (os.path.basename(f.f_code.co_filename), f.f_code.co_name)

    def install(self):
        tracer = self
        orig_add = LG.Container.add
        had_setattr = '__setattr__' in LG.Container.__dict__
        self._orig = (orig_add, had_setattr, LG.Container.__dict__.get('__setattr__'))

        def add(c, sid, kg):
            before = c.masses.get(sid, 0.0)
            orig_add(c, sid, kg)
            d = c.masses.get(sid, 0.0) - before
            if d:
                tracer.book[tracer._caller()][sid] += d

        def setattr_(c, name, value):
            if name == 'masses' and 'masses' in c.__dict__ and isinstance(value, dict):
                old = c.__dict__['masses']
                who = tracer._caller() + '(masses=)'
                for sid in set(old) | set(value):
                    d = value.get(sid, 0.0) - old.get(sid, 0.0)
                    if d:
                        tracer.book[who][sid] += d
            object.__setattr__(c, name, value)
        LG.Container.add = add
        LG.Container.__setattr__ = setattr_
        self._install_gas()
        return self

    def _install_gas(self):
        """Book a bridge's net.take / take_species (-) and net.put (+) per caller (the first frame outside world/gas.py)."""
        try:
            from chemlab.world import gas as GAS
        except Exception:                                   # noqa: BLE001 - no gas network in this tree
            return
        tracer, Net = self, GAS.GasNetwork
        gas_file = os.path.abspath(GAS.__file__)
        o_take, o_take_sp, o_put = Net.take, Net.take_species, Net.put

        def who():
            f = sys._getframe(2)
            while f is not None and os.path.abspath(f.f_code.co_filename) == gas_file:
                f = f.f_back
            return '?' if f is None else '%s:%s' % (os.path.basename(f.f_code.co_filename), f.f_code.co_name)

        def take(net, pid, mol):
            out = o_take(net, pid, mol)
            w = who()
            for sid, n in (out or {}).items():
                tracer.gas_book[w][sid] -= n
            return out

        def take_species(net, pid, species):
            out = o_take_sp(net, pid, species)
            w = who()
            for sid, n in (out or {}).items():
                tracer.gas_book[w][sid] -= n
            return out

        def put(net, pid, species, T_K=None):
            r = o_put(net, pid, species, T_K)
            w = who()
            for sid, n in (species or {}).items():
                if n > 0:
                    tracer.gas_book[w][sid] += n
            return r
        Net.take, Net.take_species, Net.put = take, take_species, put
        # a bridge that draws gas from a cylinder for its instrument itself (bridges_quant: ICP argon, ...) bypasses the network:
        # that gas is in Source.supplied but never entered the network - booked here (direct calls from outside gas.py only)
        sup = []
        for cls in (GAS.Source, GAS.Cylinder, GAS.FnSource):
            orig = cls.__dict__.get('supply')
            if orig is None:
                continue

            def supply(src, net, mol, _orig=orig):
                out = _orig(src, net, mol)
                if os.path.abspath(sys._getframe(1).f_code.co_filename) != gas_file:
                    for sid, n in (out or {}).items():
                        tracer.direct_supply[sid] += n
                return out
            cls.supply = supply
            sup.append((cls, orig))
        self._gas_orig = (Net, o_take, o_take_sp, o_put, sup)

    def gas_external(self):
        """({sid: kg} put into the network from outside, {sid: kg} taken out of it) by the callers not in GAS_INTERNAL_CALLERS."""
        put, took = defaultdict(float), defaultdict(float)
        for w, d in self.gas_book.items():
            if w in GAS_INTERNAL_CALLERS:
                continue
            for sid, n in d.items():
                if S.known(sid):
                    (put if n > 0 else took)[sid] += abs(n) * S.molar_mass(sid)
        return put, took

    def uninstall(self):
        if self._orig is None:
            return
        orig_add, had_setattr, sa = self._orig
        LG.Container.add = orig_add
        if had_setattr:
            LG.Container.__setattr__ = sa
        else:
            del LG.Container.__setattr__
        self._orig = None
        if self._gas_orig is not None:
            Net, o_take, o_take_sp, o_put, sup = self._gas_orig
            Net.take, Net.take_species, Net.put = o_take, o_take_sp, o_put
            for cls, orig in sup:
                cls.supply = orig
            self._gas_orig = None

    def reset(self):
        self.book.clear()
        self.gas_book.clear()
        self.direct_supply.clear()

    def flows(self, prefix):
        out = defaultdict(float)
        for who, d in self.book.items():
            if who.startswith(prefix):
                for sid, kg in d.items():
                    out[sid] += kg
        return out


# ---------------------------------------------------------------------------------------------- task closure
def _add_to(acc, d, f=1.0):
    for sid, kg in (d or {}).items():
        if isinstance(kg, (int, float)) and kg:
            acc[sid] += f * kg


def ledger_now(w):
    m = defaultdict(float)
    for c in w.containers.values():
        _add_to(m, c.masses)
    return m


def _add_mol(acc, d):
    """acc {sid: kg} += d {sid: mol}."""
    for sid, n in (d or {}).items():
        if isinstance(n, (int, float)) and n and S.known(sid):
            acc[sid] += n * S.molar_mass(sid)


def gas_books(w):
    """The gas network's books (kg per sid; module doc): 'stores' (gas and condensate in its lines), 'vented', 'sources'
    (cumulative: cylinders / generators delivered, lab air and spray gas let in)."""
    stores, vented, src = defaultdict(float), defaultdict(float), defaultdict(float)
    net = getattr(w, 'gas', None)
    if net is None:
        return {'stores': stores, 'vented': vented, 'sources': src}
    for p in net.ports.values():
        if p.kind != 'vessel':                                 # a vessel's gas is in its ledger
            _add_mol(stores, p.n)
            _add_mol(stores, p.cond)
    for c in net.connections.values():
        _add_mol(stores, c.n)
        _add_mol(stores, c.cond)
    for v in net.vented.values():
        _add_mol(vented, v)
    for s in net.sources.values():
        _add_mol(src, getattr(s, 'supplied', None))
    _add_mol(src, net.air_added)
    _add_mol(src, getattr(net, 'spray_in', None))
    return {'stores': stores, 'vented': vented, 'sources': src}


def recorded(w):
    """{'vented', 'spilled', 'capillaries', 'stores'}: the world's records of matter that left the containers (kg per sid)."""
    vented, spilled, caps, stores, sel = (defaultdict(float) for _ in range(5))
    gb = gas_books(w)
    _add_to(stores, gb['stores'])
    _add_to(vented, gb['vented'])
    gas_src = gb['sources']
    for c in w.containers.values():
        _add_to(vented, c.vented_kg)
    for e in w.events:                                     # spills, and what the robot threw away (a used filter paper with solid)
        if e.get('kind') in ('spill', 'discarded'):
            for key in ('spilled_kg', 'kg'):
                if isinstance(e.get(key), dict):
                    _add_to(spilled, e[key])
    for iid, b in w.bridges.items():
        mr = getattr(b, 'mass_records', None)            # a bridge books its own stores / vented / spilled
        if callable(mr):
            r = mr() or {}
            _add_to(stores, r.get('stores') or {})
            _add_to(vented, r.get('vented') or {})
            _add_to(spilled, r.get('spilled') or {})
        for n in getattr(b, 'notes', []) or []:
            a = n.get('args') if isinstance(n, dict) else None
            if isinstance(a, dict) and 'mass_kg' in a and 'channel' in a and 'substance_id' in a and n.get('container'):
                sid = a['substance_id'] if S.known(a['substance_id']) else None
                for k, v in getattr(b, 'ALIASES', {}).items():
                    if v == a['substance_id']:
                        sid = k
                if sid:
                    caps[sid] += float(a['mass_kg'])
        if iid == 'syrris_asiafllex':
            for pool in (getattr(b, 'hold', None) or {}).values():
                _add_to(stores, pool)
        elif iid == 'thalesnano_hcube':
            _add_to(stores, getattr(b, 'hold', {}))
            _add_to(vented, getattr(b, 'vented', {}))
            _add_to(spilled, getattr(b, 'spilled', {}))
            rt = b.host
            if getattr(rt, 'plant', None):
                from chemlab.world import bridges_hcube as BH
                for cell in rt.cells:
                    stores[BH.SUBSTRATE] += cell[0] * S.molar_mass(BH.SUBSTRATE)
                    stores[BH.PRODUCT] += cell[1] * S.molar_mass(BH.PRODUCT)
                    stores['hydrogen'] += cell[2] * S.molar_mass('hydrogen')
        elif iid == 'biotage_selekt':
            for rec in getattr(b, 'loads', []) or []:
                if rec.get('status') == 'succeeded':
                    _add_to(stores, rec.get('holdup_kg'))
                    _add_to(stores, rec.get('waste_kg'))
                    _add_to(spilled, rec.get('spilled_kg'))
                    _add_to(sel, rec.get('holdup_kg'))
                    _add_to(sel, rec.get('waste_kg'))
        elif iid == 'bronkhorst_cemw':                     # the evaporator's holdup (its runtime's own books), bleed, default feed
            rt = b.rt
            _add_to(stores, getattr(rt, 'pool', None))
            _add_mol(stores, getattr(rt, 'outlet', None))
            _add_to(stores, getattr(rt, 'gas_line_kg', None))
            for sid, d in (getattr(rt, 'led', None) or {}).items():
                if S.known(sid):
                    stores[sid] += d.get('condensed_in_line_kg', 0.0)
                    vented[sid] += d.get('bled_kg', 0.0)
            _add_to(gas_src, getattr(b, 'default_feed_kg', None))
            for n in getattr(b, 'notes', []) or []:
                _add_to(gas_src, n.get('feed_short_kg') if isinstance(n, dict) else None)
    return {'vented': vented, 'spilled': spilled, 'capillaries': caps, 'stores': stores, 'selekt_stores': sel, 'gas_sources': gas_src}


def sources(w, tracer, rec0=None):
    """Matter that entered the ledger from outside it, booked from the trace: O2 the photoreactor dissolves from the air (or
    degasses), the Selekt eluent from the instrument's solvent lines (an inlet solvent's net flow out of the Selekt bridge plus
    what of it went into the Selekt's holdup / waste records: a sample dissolved in the eluent's solvent is booked there)."""
    src = defaultdict(float)
    _add_to(src, tracer.flows('bridges_photoredox.py:_oxygen'))
    _add_to(src, tracer.flows('atmosphere.py:water_uptake'))  # water vapour an open container takes up from the air / the glovebox gas
    _add_to(src, tracer.flows('bridges_mix.py:_book'))        # PureSolv solvent from its reservoirs, DVS water from the chamber humidity
    g1, g0 = recorded(w)['gas_sources'], (rec0 or {}).get('gas_sources') or {}
    for sid in set(g1) | set(g0):                          # the gas network and the CEM: matter let in during the run
        src[sid] += g1.get(sid, 0.0) - g0.get(sid, 0.0)
    _add_to(src, tracer.gas_external()[0])               # a bridge's net.put from outside (room air into an opened tube, ...)
    for sid, n in tracer.direct_supply.items():          # cylinder gas a bridge drew for its instrument never entered the books
        if S.known(sid):
            src[sid] -= n * S.molar_mass(sid)
    for b in w.bridges.values():                        # matter a bridge brought in from outside the ledger
        mr = getattr(b, 'mass_records', None)
        if callable(mr):
            _add_to(src, (mr() or {}).get('sources') or {})
    b = w.bridges.get('biotage_selekt')
    if b is not None:
        sel = tracer.flows('bridges_selekt.py:')
        st1 = defaultdict(float)
        for rec in getattr(b, 'loads', []) or []:
            if rec.get('status') == 'succeeded':
                _add_to(st1, rec.get('holdup_kg'))
                _add_to(st1, rec.get('waste_kg'))
        st0 = (rec0 or {}).get('selekt_stores') or {}
        for sid in set(getattr(b, 'inlets', []) or []):
            src[sid] += sel.get(sid, 0.0) + st1.get(sid, 0.0) - st0.get(sid, 0.0)
    return src


def closure(w, tracer, start, rec0):
    """The balance of a traced run (module doc).  start: ledger_now() at the start; rec0: recorded() at the start."""
    end = ledger_now(w)
    rec = recorded(w)
    src = sources(w, tracer, rec0)
    out_kg = defaultdict(float)            # what left the containers into the records during the run
    for key in ('vented', 'spilled', 'capillaries', 'stores'):
        for sid in set(rec[key]) | set(rec0[key]):
            out_kg[sid] += rec[key].get(sid, 0.0) - rec0[key].get(sid, 0.0)
    gas_in, gas_out = tracer.gas_external()
    _add_to(out_kg, gas_out)                               # a bridge's net.take to outside (an analyzer's pump, the room)
    lhs, rhs = defaultdict(float), defaultdict(float)
    _add_to(lhs, start)
    _add_to(lhs, src)
    _add_to(rhs, end)
    _add_to(rhs, out_kg)
    res_kg = sum(lhs.values()) - sum(rhs.values())
    el_l, el_r = element_vector(lhs), element_vector(rhs)
    res_el = {e: el_l.get(e, 0.0) - el_r.get(e, 0.0) for e in set(el_l) | set(el_r)}
    g1, g0 = rec['gas_sources'], rec0.get('gas_sources') or {}
    direct = {s: n * S.molar_mass(s) for s, n in tracer.direct_supply.items() if S.known(s)}
    moved = (sum(abs(v) for d in tracer.book.values() for v in d.values()) / 2.0      # ledger changes, plus what crossed the gas
             + sum(abs(g1.get(s, 0.0) - g0.get(s, 0.0) - direct.get(s, 0.0)) for s in set(g1) | set(g0))   # network's edge
             + sum(gas_in.values()) + sum(gas_out.values())) or 1e-12
    rx = tracer.flows('kinetics.py:')
    rx_el = element_vector({s: v for s, v in rx.items() if v > 0})
    rx_el_minus = element_vector({s: -v for s, v in rx.items() if v < 0})
    rx_res = {e: rx_el.get(e, 0.0) - rx_el_minus.get(e, 0.0) for e in set(rx_el) | set(rx_el_minus)}
    rx_scale = sum(abs(v) for v in rx.values()) or 1e-12
    rx_el_rel = max([abs(v) / max(rx_el.get(e, 0.0), 1e-30) for e, v in rx_res.items() if abs(v) > 1e-15] or [0.0])
    # the largest per-substance residuals and the callers that moved that substance across the ledger's edge
    per_sid = {s: lhs.get(s, 0.0) - rhs.get(s, 0.0) for s in set(lhs) | set(rhs)}
    top = sorted(per_sid.items(), key=lambda kv: -abs(kv[1]))[:6]
    return {'residual_kg': res_kg, 'moved_kg': moved, 'residual_rel': abs(res_kg) / moved,
            'residual_elements_mol': {e: v for e, v in res_el.items() if abs(v) > 1e-12},
            'reaction_net_kg': sum(rx.values()), 'reaction_rel': abs(sum(rx.values())) / rx_scale,
            'reaction_element_residual_mol': {e: v for e, v in rx_res.items() if abs(v) > 1e-12}, 'reaction_element_rel': rx_el_rel,
            'per_substance_residual_kg': {s: v for s, v in top if abs(v) > 1e-12},
            'recorded_out_kg': {k: sum(rec[k].values()) - sum(rec0[k].values()) for k in ('vented', 'spilled', 'capillaries', 'stores')},
            'sources_kg': sum(src.values()), 'gas_taken_out_kg': sum(gas_out.values()),
            'callers': {who: sum(d.values()) for who, d in tracer.book.items()}}


def traced_gold(task_id, timeout=3600):
    """Run the task's gold in-process (no sandbox: trusted golds) with the tracer on from the start of the gold."""
    from chemlab.compile.tasks.common import judge, make_lab
    from chemlab.rl.tasks import resolve
    t = resolve(task_id, drop_heldout=False)
    out = tempfile.mkdtemp(prefix='massbal_')
    tracer = Tracer().install()
    try:
        t0 = time.monotonic()
        lab = make_lab(t, out, sandbox=False)
        w = lab.backend.world
        if w is None:                                      # a class-world task without the material world: nothing to balance
            lab.stop()
            return {'task': task_id, 'no_world': True}
        start, rec0 = ledger_now(w), recorded(w)
        tracer.reset()
        r = lab.sh(t['gold'], timeout=timeout)
        lab.stop()
        res = judge(t, lab, out, t0, r, t['gold'])
        bal = closure(w, tracer, start, rec0)
    finally:
        tracer.uninstall()
    bal.update({'task': task_id, 'passed': res.get('passed'), 'score': res.get('score')})
    return bal


# ---------------------------------------------------------------------------------------------- tests
class Templates(unittest.TestCase):
    def test_every_template_balances(self):
        bad = []
        for rid, t in sorted(S.templates().items()):
            mr, mp, diff = template_balance(t)
            if abs(mp - mr) > MASS_REL_TOL * mr:
                bad.append((rid, 'mass', mr, mp))
            if diff is not None and any(abs(v) > ELEMENT_ABS_TOL for v in diff.values()):
                bad.append((rid, 'elements', {e: v for e, v in diff.items() if abs(v) > ELEMENT_ABS_TOL}))
        self.assertEqual(bad, [])

    def test_formula_parser(self):
        self.assertEqual(parse_formula('CH3COO(CH2)3CH3'), {'C': 6, 'H': 12, 'O': 2})
        self.assertEqual(parse_formula('K3[Fe(C2O4)3]'), {'K': 3, 'Fe': 1, 'C': 6, 'O': 12})
        self.assertEqual(parse_formula('CaSO4·0.5H2O'), {'Ca': 1, 'S': 1, 'O': 4.5, 'H': 1.0})
        self.assertIsNone(parse_formula('(C8H8)n'))
        # every formula of a substance a world template uses is readable (polymers aside)
        sids = {s for t in S.templates().values() for s in list(t['reactants']) + list(t['products'])}
        unread = sorted(s for s in sids if elements_of(s) is None and not re.search(r'\)n$', S.table()[s].get('formula') or ''))
        self.assertEqual(unread, [])


def _container(masses, T, *, stirred=True, info=None):
    c = LG.Container('mb', 't', capacity_m3=2e-4, empty_mass_kg=0.05, info=info or {})
    for sid, kg in masses.items():
        c.add(sid, kg)
    c.temperature_K, c.stirred = T, stirred
    return c


class KineticsSteps(unittest.TestCase):
    def test_every_solution_template_conserves(self):
        """A container with 1 mmol x nu of each reactant (+ water for aqueous ones, the gate species, light or current) stepped
        for 10 x 60 s in the middle of the window: total mass and every element conserved."""
        bad, ran = [], 0
        for t in K.solution_templates():
            masses = {sid: 1e-3 * float(nu) * S.molar_mass(sid) for sid, nu in t['reactants'].items()}
            if t['conditions'].get('phase') == 'aqueous' and 'water' not in masses:
                masses['water'] = 0.01
            for gate in (t['conditions'].get('catalyst'), t['conditions'].get('electrolyte'), t['rate'].get('absorber')):
                if gate:
                    masses[gate] = masses.get(gate, 0.0) + 1e-5
            lo, hi = t['conditions'].get('temperature_K', [298.15, 298.15])
            T = min(max(298.15, float(lo)), float(hi)) if math.isfinite(float(hi)) else max(298.15, float(lo))
            c = _container(masses, T)
            if int(t['rate']['level']) == 4:
                band = t['rate']['wavelength_band_m']
                c.drives = {'photon_flux_einstein_s': 1e-6, 'wavelength_m': 0.5 * (band[0] + band[1])}
                c.info['optical_path_length_m'] = 0.01
            elif int(t['rate']['level']) == 5:
                c.drives = {'cell_current_A': 0.01}
            el0, m0 = element_vector(c.masses), sum(c.masses.values())
            k = K.VesselKinetics(scope=[t])
            for _ in range(10):
                k.step(c, 60.0)
            ran += k.extent_mol.get(t['reaction_id'], 0.0) > 0
            el1, m1 = element_vector(c.masses), sum(c.masses.values())
            xi = k.extent_mol.get(t['reaction_id'], 0.0)
            mr, mp, _ = template_balance(t)
            # the mass changes by exactly extent x (product - reactant molar masses): the table's rounding of molar masses only
            if abs((m1 - m0) - xi * (mp - mr)) > 1e-12 + 1e-12 * m0:
                bad.append((t['reaction_id'], 'mass', m0, m1, xi * (mp - mr)))
            d = {e: el1.get(e, 0.0) - el0.get(e, 0.0) for e in set(el0) | set(el1)}
            atoms = defaultdict(float)
            for sid, nu in t['reactants'].items():
                for e, n in (elements_of(sid) or {}).items():
                    atoms[e] += float(nu) * n * xi
            if any(abs(v) > 1e-4 * atoms.get(e, 0.0) + 1e-15 for e, v in d.items() if not e.startswith('#')):
                bad.append((t['reaction_id'], 'elements', {e: v for e, v in d.items() if abs(v) > 1e-15}))
        self.assertEqual(bad, [])
        self.assertGreater(ran, 30)                      # most templates did react in the probe

    def test_hydrolysis_conserves_in_a_container_and_in_pools(self):
        c = _container({'isoamyl_acetate': 2.6e-3, 'ethyl_acetate': 1e-3, 'water': 0.01, 'sodium_hydroxide': 2e-4,
                        'sodium_carbonate': 5e-4, 'sodium_bicarbonate': 5e-4}, 295.15, info={'dissolved': {'sodium_hydroxide',
                                                                                                         'sodium_carbonate',
                                                                                                         'sodium_bicarbonate'}})
        el0, m0 = element_vector(c.masses), sum(c.masses.values())
        k = K.VesselKinetics()
        for _ in range(60):
            k.step(c, 60.0)
        self.assertGreater(sum(v for r, v in k.extent_mol.items() if r.startswith('saponification_')), 0)
        el1 = element_vector(c.masses)
        self.assertAlmostEqual(sum(c.masses.values()), m0, delta=1e-12)
        for e in el0:
            self.assertAlmostEqual(el1[e], el0[e], delta=1e-12 + 1e-9 * el0[e], msg=e)
        org = {'methyl_benzoate': 4e-6, 'ethyl_acetate': 4e-5}
        aq = {'water': 6e-5, 'sodium_hydroxide': 2.4e-6}
        o2, a2, ext = K.hydrolyse_pools(org, aq, 295.15, 30.0)
        self.assertTrue(ext)
        before = element_vector({s: org.get(s, 0) + aq.get(s, 0) for s in set(org) | set(aq)})
        after = element_vector({s: o2.get(s, 0) + a2.get(s, 0) for s in set(o2) | set(a2)})
        for e in before:
            self.assertAlmostEqual(after[e], before[e], delta=1e-15 + 1e-9 * before[e], msg=e)


class TaskGolds(unittest.TestCase):
    """Traced golds close (module doc).  CHEMLAB_MASS_BALANCE_TASKS=id,id picks others."""

    def test_golds_close(self):
        ids = [x for x in os.environ.get('CHEMLAB_MASS_BALANCE_TASKS', ','.join(DEFAULT_TASKS)).split(',') if x]
        for tid in ids:
            with self.subTest(task=tid):
                b = traced_gold(tid)        # the gold's own pass is the task suites' business; here only the books must close
                self.assertIn('residual_rel', b, b)
                # reactions conserve mass and elements up to the shared table's rounding of molar masses (template audit: at
                # most 4.3e-5 relative; the photo-oxygenation template 1.1e-6)
                self.assertLess(b['reaction_rel'], RX_REL_TOL, b['reaction_net_kg'])
                self.assertLess(b['reaction_element_rel'], RX_REL_TOL, b['reaction_element_residual_mol'])
                self.assertLess(b['residual_rel'], TASK_REL_TOL, {k: b[k] for k in ('residual_kg', 'moved_kg', 'per_substance_residual_kg')})


def _main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--json')
    a = ap.parse_args(argv)
    rows = []
    for tid in a.tasks.split(','):
        try:
            b = traced_gold(tid)
        except Exception as exc:                 # noqa: BLE001 - one task's failure is a row, not the end of the sweep
            b = {'task': tid, 'error': '%s: %s' % (type(exc).__name__, exc)}
        rows.append(b)
        print('BAL ' + json.dumps(b, default=float))
    if a.json:
        with open(a.json, 'a') as f:
            for b in rows:
                f.write(json.dumps(b, default=float) + '\n')


if __name__ == '__main__':
    _main(sys.argv[1:])
