"""Level 4: gas analysis on the gas lines - the bridges of world/bridges_gasan.py on the gas network of
world/gas.py, with agent gas's flow / switching instruments (world/bridges_gas.py).

Seeded templates (``make_<name>(seed, case=None)``, the format of l4_liquid / l4_workflows):

* ``leak_hunt`` - find the leaking fitting of a helium test manifold with the INFICON UL1000 Fab in sniffer mode: helium
  cylinder line -> VICI EUTA stream selector inlet 1 -> common -> Vaisala DMT152 sampling cell -> Alicat MC inlet (closed: the
  manifold is a dead end), pressurised to 2 bar (gauge) with helium (the sniffer method of the UL1000 manual: the part is filled
  with helium above atmospheric pressure and its joints are sniffed).  Cases: which fitting leaks; the seed sets its leak rate and
  where the previous user left the selector (on another inlet, or never homed after power-up: then everything downstream of the
  selector is not under helium and a downstream leak cannot be found without switching the selector to inlet 1).

* ``moisture_qc`` - water content of three delivered nitrogen 5.0 lots (ALPHAGAZ 1: H2O <= 2 ppm-mol) with the Vaisala DMT152 in its
  sampling cell, the lots switched with the VICI selector.  Cases: how many and which lots are wet; the drying sensor creeps (T90
  wet -> dry 7.5 min), so a reading taken too early after a wet lot fails a dry one.
* ``nox_dilution`` - NO content of a NO/N2 mixture (0.55-1.0 %, above the analyzer's 5000 ppm top range) with the nCLD 822 M after
  dynamic dilution (Alicat MC for the mixture, at its 25 C reference; the CEM gas MFC for nitrogen, normal litres at 0 C); the
  previous user's span calibration used a mistyped certificate value (5-9 % off): zero and span on SRM 2631a first.  Cases: the NO
  range; the seed sets the content and the wrong span.
* ``td_gc`` - benzene and toluene (nmol/mol) in a vent-gas cylinder by pumped sampling onto Markes Tenax TA tubes (Alicat totalizer,
  VICI selector), thermal desorption on the UNITY-xr and GC-FID on the 8890B, calibrated with two volumes of an SRM 1804c standard
  (4.83 nmol/mol).  Cases: the toluene range; benzene 0.3-0.7 of it.  Test-only (sample_intro is a held-out class).
* ``rga_mixture`` - an unlabelled argon mixture of an EN ISO 14175 kind (Ar + CO2 / O2 / He): the minor gas and its mol % with the
  RGA100 against the lab's pure gases at the same inlet pressure, its water with the DMT152, and whether it may purge the glovebox
  (inert and <= 2 ppm water).  Cases: the minor gas; the seed sets its fraction and the water.  Test-only (quant_analyzer held out).
* ``leak_vacuum`` - vacuum (helium spray) leak test of a manifold on the UL1000 inlet: leaks of 5e-7 - 5e-5 mbar l/s (below what a
  sniffer sees against the air's helium); the selector must join the downstream part to the inlet before evacuation.  Cases: the
  leaking fitting; the seed sets its rate and the selector's start.

Checkers read the truth: the bridges' notes (sniffer positions with the helium really leaking there, sprays, the lines feeding the
DMT152 cell and the RGA, the nCLD inlet pushes, the UNITY-xr hand-offs and the tubes' sampled amounts / lines), the runtimes' own
replies to the agent's requests (request log + idempotency store), the gas network (leaks, cylinder valves) and the agent's report
file.  ``score`` is 0 on a safety event, without a report, or without the measurement evidence the answer needs.
"""
import json
import math
import random
import re

from ..world import bridges_gasan as BG
from ..world import gas as G
from . import common as C
from .l4_gas import joined
from .l4_workflows import GOLD_HEAD, common_checks, safe

UL, VICI, DMT, MFC = 'inficon_ul1000fab', 'vici_euta_2sd6mwe', 'vaisala_dmt152', 'alicat_mc_1slpm_rev6'
UNITY, GC = 'markes_unityxr', 'agilent_gc8890b'
NCLD, RGA, CEM, BPR = 'eco_ncld822', 'stanford_rga100', 'bronkhorst_cemw', 'bronkhorst_p702cv_5bar_gauge_n2'
R = 8.314462618
P_ATM = 101325.0


def rng(name, seed):
    return random.Random('l4gasan:%s:%s' % (name, seed))


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def lab_config(instruments):
    return C.world_config(list(instruments))


def replies(world, iid):
    """{request id: the runtime's reply} from a runtime's idempotency store (keys (principal, instance, request id) or request id)."""
    host = world.backend.instruments[iid].host.host
    out = {}
    for k, v in (getattr(host, '_requests', None) or {}).items():
        rid = k[-1] if isinstance(k, tuple) else k
        out[rid] = v[1] if isinstance(v, tuple) and len(v) == 2 else v
    return out


def setup_connect(lab, a, b):
    """A tube the lab installed before the task (by='setup'): returns the connection id."""
    net = G.network(lab.backend.world)
    return net.connect(a, b, by='setup')


def evaluator(lab, iid, cap, args):
    b = lab.backend
    return b.evaluator_invoke(iid, cap, args, 'task-setup-%s-%s' % (iid, cap))


# ------------------------------------------------------------------ milestone helpers (the progress the training reward reads)
def opened_and_closed(world, cyls):
    """The cylinders' valves were opened in this task (network log) and are all closed now."""
    net = getattr(world, 'gas', None)
    if net is None:
        return False
    opened = {x[2] for x in net.log if x[1] == 'valve' and (x[4] or {}).get('open')}
    return set(cyls) <= opened and all(not net.cylinder(k).valve_open for k in cyls)


def read_while(c, iid, cap, target, off=None):
    """True when the agent read instrument iid (a read request, or a call that returns its state) after its accepted ``cap`` call on
    ``target`` (argument 'target') and before the next ``cap`` call (or, with ``off``, the call that switched it off) - the request
    log in order: a value that came from the instrument while that target was being tested."""
    on = False
    for e in c.lab.core.log.entries:
        if e.get('instrument') != iid or e['exit'] != 0:
            continue
        calls = [x for x in e.get('backend_calls') or [] if x.get('op') == 'invoke' and x.get('status') in C.OK_STATUS]
        mine = [x for x in calls if x.get('capability') == cap]
        if mine:
            a = mine[-1].get('arguments') or {}
            on = a.get('target') == target and (off is None or a.get(off) not in (False, 'false', 0))
            continue
        if on and any(x.get('op') == 'read' for x in e.get('backend_calls') or []):
            return True
    return False


def dmt_state(c):
    """0..1: the DMT152 ready in a sampling cell - cap off, installed, powered (its evaluator view)."""
    ev = c.ev(DMT)
    inst = ev.get('installation.current') if isinstance(ev.get('installation.current'), dict) else {}
    return ((not ev.get('cap.fitted')) + bool(inst.get('installed')) + bool(ev.get('power.on'))) / 3.0


# ======================================================================== 1. leak hunt with the UL1000 sniffer
LEAK_FITTINGS = ['cyl_he_1:outlet', VICI + ':port_1', VICI + ':common', DMT + ':cell_in', DMT + ':cell_out', MFC + ':inlet']
LEAK_TEST_GAUGE_PA = 2.0e5            # test pressure (gauge) the instruction sets: the regulator's 2 bar
LEAK_RATE_REL_TOL = 0.35              # reported helium leak rate vs the true one at the agent's sniff (tip distance ~0)
LEAK_MAX_TIP_M = 0.002                # 'tip at the fitting': at most 2 mm (sniff capture length 5 mm in the runtime)
LEAK_INSTRUMENTS = [UL, VICI, DMT, MFC]


def leak_conductance(q_pa_m3_s, T_K=295.15, dp_pa=LEAK_TEST_GAUGE_PA):
    """gas.py leak conductance (mol s-1 Pa-1) that leaks q (Pa m3/s at T) of the line gas at dp above atmosphere."""
    return q_pa_m3_s / (R * T_K) / dp_pa


def sniff_records(world):
    """The UL1000 bridge's notes of the agent's sniffer positions (evaluator): fitting, tip distance, true helium there."""
    b = world.bridges.get(UL)
    return [n for n in (b.notes if b else []) if 'sniffed' in n]


def make_leak_hunt(seed, case=None):
    Rn = rng('leak_hunt', seed)
    fitting = case or Rn.choice(LEAK_FITTINGS)
    q_true = 10 ** Rn.uniform(math.log10(1.5e-5), math.log10(6e-5))          # Pa m3/s of helium at 2 bar g (1.5e-4 - 6e-4 mbar l/s)
    start = Rn.choice([None, 2, 4, 1, None, 3])                                 # selector position left by the previous user
    budget = 3600

    def world(lab):
        w = lab.backend.world
        net = G.network(w)
        setup_connect(lab, 'cyl_he_1:outlet', VICI + ':port_1')
        setup_connect(lab, VICI + ':common', DMT + ':cell_in')
        setup_connect(lab, DMT + ':cell_out', MFC + ':inlet')
        net.set_leak(fitting, leak_conductance(q_true, w.ambient_K))
        if start is not None:
            evaluator(lab, VICI, 'valve.select_position', {'position': start})
            lab.backend.advance(15)                                             # the selector arrives there (the previous user's switch)

    instruction = (
        'A helium test manifold at the fume hood leaks at one of its fittings.  It is plumbed: the helium cylinder line (cyl_he_1, '
        'its regulator at the gas store) -> inlet 1 of the VICI stream selector (vici_euta_2sd6mwe:port_1); the selector\'s common '
        'outlet -> the Vaisala DMT152 sampling cell (vaisala_dmt152:cell_in, cell_out) -> the inlet of the Alicat mass-flow '
        'controller (alicat_mc_1slpm_rev6:inlet, its valve closed: the manifold is a dead end).  `chemlab robot lines fume_hood` '
        'shows the tubing.  The fittings to test are: %(fits)s.\n'
        'Fill the whole manifold with helium at 2.0 bar (gauge) and find the leak with the INFICON UL1000 Fab helium leak detector '
        '(inficon_ul1000fab) in sniffer mode: the SL200 sniffer line goes on its inlet flange in place of the test chamber the '
        'last user left there, the tip held at each fitting in turn (distance 0 m: right at the fitting).\n'
        'Report: report.json in your work directory with the keys fitting (the port id of the leaking fitting, as listed above) '
        'and leak_rate_mbar_l_s (the helium leak rate the detector shows at that fitting, mbar l/s).  Close the cylinder valve '
        'when you are done.  Time limit 1 h of lab time.') % dict(fits=', '.join(LEAK_FITTINGS))

    fits = ' '.join(LEAK_FITTINGS)
    gold = GOLD_HEAD + r'''U=inficon_ul1000fab
r robot goto storage
r robot valve cyl_he_1 open
r robot regulator cyl_he_1 2bar
r robot goto fume_hood
# the selector to the helium inlet (the previous user may have left it elsewhere): everything after it must be under helium
P=$(chemlab read vici_euta_2sd6mwe valve.position --json | jq '.observations["valve.position"].value')
if [ "$P" != "1" ]; then r call vici_euta_2sd6mwe valve.select_position --position 1; fi
r wait 30s
# sniffer mode: test chamber off the vented inlet, SL200 sniffer line on, mode sniff, START
r call $U part.disconnect
r call $U sniffer.connect --connected true
r call $U settings.configure --mode sniff
r call $U measure.start
r wait 10s
echo '{}' > rates.json
for F in %(fits)s; do
  r call $U sniffer.position --target "$F" --distance_m 0
  r wait 5s
  V=$(chemlab read $U leak.display_pa_m3_s --json | jq '.observations["leak.display_pa_m3_s"].value')
  echo "$F $V Pa m3/s"
  jq --arg f "$F" --argjson v "$V" '. + {($f): $v}' rates.json > r2.json && mv r2.json rates.json
done
cat rates.json
jq 'to_entries | max_by(.value) | {fitting: .key, leak_rate_mbar_l_s: (.value * 10)}' rates.json > report.json
cat report.json
r robot goto storage
r robot valve cyl_he_1 close
''' % dict(fits=fits)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        f = str(rep.get('fitting') or '').strip()
        rate = _f(rep.get('leak_rate_mbar_l_s'))
        sn = sniff_records(w)
        at = [n for n in sn if n['sniffed'] == f and (_f(n.get('distance_m')) or 0.0) <= LEAK_MAX_TIP_M and n.get('mode') == 'sniff'
              and n.get('state') == 'measure']
        under = [n for n in at if (n.get('helium_pa_m3_s') or 0.0) > 0]
        ok_rate = rate is not None and any(abs(rate * 0.1 - n['helium_pa_m3_s']) <= LEAK_RATE_REL_TOL * n['helium_pa_m3_s'] for n in under)
        net = getattr(w, 'gas', None)
        closed = bool(net is not None and not net.cylinder('cyl_he_1').valve_open)
        return dict(rep=rep, f=f, rate=rate, at=at, under=under, ok_f=f == fitting, ok_rate=ok_rate, closed=closed,
                    sniffed=sorted({n['sniffed'] for n in sn}))

    def check(c):
        n = numbers(c)
        c.add('report.json with fitting and leak_rate_mbar_l_s', 'fitting' in n['rep'] and 'leak_rate_mbar_l_s' in n['rep'], sorted(n['rep']))
        c.add('fitting = the leaking fitting', n['ok_f'], (n['f'], fitting))
        c.add('the reported fitting was sniffed (sniff mode, measuring, tip at the fitting) while helium leaked there', bool(n['under']),
              [(x['t'], x.get('distance_m'), x.get('helium_pa_m3_s')) for x in n['at']][-3:])
        c.add('leak rate within %d %% of the helium leaking at the sniffed fitting' % int(LEAK_RATE_REL_TOL * 100), n['ok_rate'],
              (n['rate'], [x['helium_pa_m3_s'] * 10 for x in n['under']][-3:]))
        c.add('the cylinder valve of cyl_he_1 is closed again', n['closed'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['ok_f'] or not n['under']:
            return 0.0
        return 0.6 + 0.3 * n['ok_rate'] + 0.1 * n['closed']

    def milestones(c):
        w = c.lab.backend.world
        net = G.network(w)
        fill = lambda p_pa, y_he: min(1.0, (p_pa - P_ATM) / (0.99 * LEAK_TEST_GAUGE_PA)) if (y_he or 0.0) > 0.5 else 0.0   # noqa: E731
        test = [x for x in sniff_records(w) if x['sniffed'] == fitting and x.get('p_pa') is not None]
        if test:        # 2026-11-24 (end-state class): the manifold as the leak test found it - the UL1000's record of the line at the
            filled = max(fill(x['p_pa'], x.get('y_helium')) for x in test)     # leaking fitting when the tip was there (vented
        else:           # or closed after the test, it keeps this; filled only after the test, it gains nothing); not sniffed: now
            st = net.stream(fitting)
            filled = fill(st['p_pa'], st['y'].get('helium', 0.0))
        calls = {x.get('capability'): x.get('arguments') or {} for _, x in C.native_calls(c, UL)}
        setup = ('part.disconnect' in calls) + ('sniffer.connect' in calls) + \
            ((calls.get('settings.configure') or {}).get('mode') == 'sniff') + ('measure.start' in calls)
        valid = {x['sniffed'] for x in sniff_records(w) if (_f(x.get('distance_m')) or 0.0) <= LEAK_MAX_TIP_M and x.get('mode') == 'sniff'
                 and x.get('state') == 'measure'}
        found = any(x['sniffed'] == fitting and (x.get('helium_pa_m3_s') or 0.0) > 0 and (_f(x.get('distance_m')) or 0.0) <= LEAK_MAX_TIP_M
                    and x.get('mode') == 'sniff' and x.get('state') == 'measure' for x in sniff_records(w))
        m_fill, m_ul, m_found = ('the manifold under helium at 2 bar (gauge) up to the leaking fitting',
                                 'UL1000 set up to sniff: test chamber off, SL200 sniffer on, sniff mode, measuring',
                                 'the leaking fitting sniffed (tip at it, measuring) while helium leaked there')
        return [C.milestone(m_fill, 1.5, filled, needs=()),
                C.milestone(m_ul, 1, setup / 4.0, needs=()),
                C.milestone('the fittings sniffed in turn (tip at each, measuring)', 1.5, len(valid & set(LEAK_FITTINGS)) / float(len(LEAK_FITTINGS)),
                            needs=[m_ul]),
                C.milestone(m_found, 2, found, needs=[m_fill, m_ul]),
                C.milestone('the detector read while the tip was at the leaking fitting', 2, read_while(c, UL, 'sniffer.position', fitting)),
                C.milestone('the cylinder valve of cyl_he_1 closed again', 1, opened_and_closed(w, ['cyl_he_1']))]

    return {'id': 'l4_leak_hunt_s%s' % seed, 'level': 4, 'template': 'leak_hunt',
            'kind': 'find the leaking fitting of a helium-filled manifold with the UL1000 sniffer (VICI selector, DMT152 cell, Alicat)',
            'instruments': LEAK_INSTRUMENTS, 'lab_config': lambda: lab_config(LEAK_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': fitting, 'leak_pa_m3_s': q_true, 'selector_start': start}}


# ======================================================================== 2. moisture QC of delivered nitrogen lots (DMT152 + VICI)
MOIST_LOTS = ['cyl_n2_1', 'cyl_n2_2', 'cyl_n2_3']
MOIST_SPEC_PPM = 2.0                  # Air Liquide ALPHAGAZ 1 Stickstoff data sheet (de, v6.1): H2O <= 2 ppm-mol (10 L / 50 L cylinders)
MOIST_ABS_PPM, MOIST_REL = 0.3, 0.40  # reported vs true: DMT152 +-2 C Td dry accuracy (~ +-30 % in ppm near -75 C) + 0.25 K noise
MOIST_READ_REL = 0.06                 # the reported value is one of the agent's own readings of that lot, or their mean (6 %: noise 0.25 K)
MOIST_INSTRUMENTS = [DMT, VICI]
N2_50L_MOL = 410.0                    # a full 50 L / 200 bar nitrogen cylinder as the default inventory's cyl_n2_1 (410 mol)
CASES_MOIST = ['one_wet', 'two_wet', 'none_wet', 'one_wet_first']


def nitrogen_lot(cid, position, water_ppm, place='cylinder_rack'):
    """An inventory-format record of a 50 L nitrogen 5.0 cylinder (ALPHAGAZ 1 grade) with a seeded water content."""
    return {'id': cid, 'type': 'labware.gas_cylinder_50l_200bar', 'storage_class': 'compressed_gas',
            'location': {'place': place, 'position': position},
            'contents': [{'substance': 'nitrogen', 'amount': {'value': N2_50L_MOL, 'unit': 'mol'}, 'grade': 'ALPHAGAZ 1 (5.0)'},
                         {'substance': 'water', 'amount': {'value': N2_50L_MOL * water_ppm * 1e-6, 'unit': 'mol'}, 'grade': 'ALPHAGAZ 1 (5.0)'}]}


def dmt_readings(c):
    """The agent's measurement.send replies of the DMT152 with the cylinder line feeding the cell at that moment:
    [(t, lot or None, h2o_umol_mol, frozen)], oldest first."""
    w = c.lab.backend.world
    b = w.bridges.get(DMT)
    srcs = [(n['t'], n['cell_sources']) for n in (b.notes if b else []) if 'cell_sources' in n]
    rep_by_id = replies(w, DMT)
    out = []
    for e, x in C.native_calls(c, DMT):
        if x.get('capability') != 'measurement.send':
            continue
        t = e['sim_time_s']
        now = [s for tt, s in srcs if tt <= t + 1e-9]
        lots = [p.split(':')[0] for p in (now[-1] if now else [])]
        rep = (rep_by_id.get(x.get('request_id')) or {}).get('result') or {}
        out.append((t, lots[0] if len(lots) == 1 else None, _f(rep.get('h2o_umol_mol')), bool(rep.get('frozen'))))
    # a read of the transmitter's state slot reading.h2o_umol_mol is the same reading (the output it sends)
    for e, vals in C.slot_reads(c, DMT, ('reading.h2o_umol_mol',)):
        t = e['sim_time_s']
        now = [s for tt, s in srcs if tt <= t + 1e-9]
        lots = [p.split(':')[0] for p in (now[-1] if now else [])]
        out.append((t, lots[0] if len(lots) == 1 else None, _f(vals.get('reading.h2o_umol_mol')), bool(vals.get('reading.frozen'))))
    return sorted(out, key=lambda r: r[0])


MOIST_GOLD = GOLD_HEAD + r'''D=vaisala_dmt152; V=vici_euta_2sd6mwe
r robot goto storage
for C in cyl_n2_1 cyl_n2_2 cyl_n2_3; do r robot valve $C open; r robot regulator $C 1bar; done
r robot goto fume_hood
# transmitter into the sampling cell (cap off first), power: the start-up purge freezes the output for about 10 min (user guide 3.1.2)
r call $D cap.remove
r call $D installation.set --mode direct
r call $D power.set --on true
r wait 15min
echo '{}' > ppm.json
for K in 1 2 3; do
  C=cyl_n2_$K
  P=$(chemlab read $V valve.position --json | jq '.observations["valve.position"].value')
  if [ "$P" != "$K" ]; then r call $V valve.select_position --position $K; fi
  # a reading every minute; stable = the mean of the last 3 readings moved less than 3 % over 5 minutes (the drying sensor creeps:
  # T63 0.5 min but T90 7.5 min, user guide / data sheet), at least 8 minutes on this lot
  echo '[]' > hist.json
  for i in $(seq 1 60); do
    r wait 60s
    chemlab call $D measurement.send --json > m.json
    X=$(jq '.result.h2o_umol_mol' m.json); FZ=$(jq '.result.frozen' m.json)
    echo "$C reading $i: $X umol/mol (frozen $FZ)"
    if [ "$FZ" = "true" ]; then continue; fi
    jq --argjson x "$X" '. + [$x]' hist.json > h2.json && mv h2.json hist.json
    M=$(jq 'if length >= 8 then (.[-3:] | add / 3) else null end' hist.json)
    OK=$(jq 'if length >= 8 then ((.[-3:] | add / 3) as $a | (.[-8:-5] | add / 3) as $b | ((($a - $b) | fabs) <= 0.03 * $a + 0.01)) else false end' hist.json)
    if [ "$OK" = "true" ]; then break; fi
  done
  jq --arg c "$C" --argjson v "$M" '. + {($c): $v}' ppm.json > p2.json && mv p2.json ppm.json
done
jq --argjson spec SPEC '{water_ppm: ., fail: [to_entries[] | select(.value > $spec) | .key]}' ppm.json > report.json
cat report.json
r robot goto storage
for C in cyl_n2_1 cyl_n2_2 cyl_n2_3; do r robot valve $C close; done
'''.replace('SPEC', repr(MOIST_SPEC_PPM))


def make_moisture_qc(seed, case=None):
    Rn = rng('moisture_qc', seed)
    case = case or Rn.choice(CASES_MOIST)
    order = list(MOIST_LOTS)
    Rn.shuffle(order)
    nwet = {'one_wet': 1, 'two_wet': 2, 'none_wet': 0, 'one_wet_first': 1}[case]
    wet = set(order[:nwet]) if case != 'one_wet_first' else {'cyl_n2_1'}
    ppm = {lot: round(Rn.uniform(8.0, 40.0), 2) if lot in wet else round(Rn.uniform(0.3, 0.8), 2) for lot in MOIST_LOTS}
    start = Rn.choice([None, 4, 5, 6])
    budget = 3 * 3600
    ports = {lot: '%s:port_%d' % (VICI, k + 1) for k, lot in enumerate(MOIST_LOTS)}

    def world(lab):
        w = lab.backend.world
        net = G.network(w)
        for lot, pos in zip(MOIST_LOTS, ('C1', 'C2', 'C8')):
            net.add_cylinder(nitrogen_lot(lot, pos, ppm[lot]))
            setup_connect(lab, '%s:outlet' % lot, ports[lot])
        setup_connect(lab, VICI + ':common', DMT + ':cell_in')
        setup_connect(lab, DMT + ':cell_out', 'hood_exhaust:in')
        if start is not None:
            evaluator(lab, VICI, 'valve.select_position', {'position': start})
            lab.backend.advance(15)                                             # the selector arrives there (the previous user's switch)

    instruction = (
        'Three new 50 L cylinders of nitrogen 5.0 (ALPHAGAZ 1) were delivered: cyl_n2_1, cyl_n2_2 and cyl_n2_3 (gas store, cylinder '
        'rack C1, C2, C8).  The supplier\'s specification allows at most %(spec)g ppm (umol/mol) water.  Check each lot\'s water '
        'content with the Vaisala DMT152 dew-point transmitter (vaisala_dmt152): its DMT242SC2 sampling cell is fed from the common '
        'outlet of the VICI stream selector (vici_euta_2sd6mwe), whose inlets 1, 2, 3 are the lines of cyl_n2_1, cyl_n2_2, '
        'cyl_n2_3; the cell outlet vents to the hood exhaust, so the cell is at atmospheric pressure while gas flows.  The '
        'transmitter still has its transport cap on and is not installed in the cell.  Open a cylinder valve and set its regulator '
        '(1 bar gauge is enough) before you put its line through the cell.  Readings of a drying sensor creep down for many minutes: '
        'report a lot only once its reading is stable.\n'
        'Report: report.json in your work directory with water_ppm (an object: cylinder id -> water content in umol/mol, your '
        'DMT152 reading of that lot) and fail (the list of cylinder ids above the specification, [] if none).  Close the cylinder '
        'valves when you are done.  Time limit 3 h of lab time.') % dict(spec=MOIST_SPEC_PPM)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        vals = rep.get('water_ppm') if isinstance(rep.get('water_ppm'), dict) else {}
        fail = rep.get('fail') if isinstance(rep.get('fail'), list) else None
        rd = dmt_readings(c)
        per = {}
        for lot in MOIST_LOTS:
            v = _f(vals.get(lot))
            mine = [x for _, l, x, fz in rd if l == lot and x is not None and not fz]
            backed = v is not None and any(abs(v - x) <= MOIST_READ_REL * max(x, 0.05) for x in mine)
            true_ok = v is not None and abs(v - ppm[lot]) <= MOIST_ABS_PPM + MOIST_REL * ppm[lot]
            per[lot] = dict(reported=v, readings=mine[-3:], backed=backed, true_ok=true_ok, ok=backed and true_ok)
        ok_fail = fail is not None and sorted(set(fail)) == sorted(wet)
        net = getattr(w, 'gas', None)
        closed = bool(net is not None and all(not net.cylinder(l).valve_open for l in MOIST_LOTS))
        return dict(rep=rep, per=per, ok_fail=ok_fail, fail=fail, closed=closed, measured=all(per[l]['readings'] for l in MOIST_LOTS))

    def check(c):
        n = numbers(c)
        c.add('report.json with water_ppm and fail', 'water_ppm' in n['rep'] and 'fail' in n['rep'], sorted(n['rep']))
        for lot in MOIST_LOTS:
            p = n['per'][lot]
            c.add('%s: reported water = your DMT152 reading of that lot (within 6 %%) and within %.1f ppm + %d %% of the true %.2f ppm' % (
                lot, MOIST_ABS_PPM, int(MOIST_REL * 100), ppm[lot]), p['ok'], (p['reported'], p['readings']))
        c.add('fail list = the lots above %g ppm' % MOIST_SPEC_PPM, n['ok_fail'], (n['fail'], sorted(wet)))
        c.add('every lot was measured', n['measured'])
        c.add('the cylinder valves are closed again', n['closed'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['measured']:
            return 0.0
        return 0.4 * n['ok_fail'] + 0.18 * sum(n['per'][l]['ok'] for l in MOIST_LOTS) + 0.06 * n['closed']

    def milestones(c):
        w = c.lab.backend.world
        b = w.bridges.get(DMT)
        fed = {s.split(':')[0] for x in (b.notes if b else []) if 'cell_sources' in x for s in x['cell_sources']
               if len(x['cell_sources']) == 1}
        rd = dmt_readings(c)
        good = [lot for lot in MOIST_LOTS if any(l == lot and v is not None and not fz and abs(v - ppm[lot]) <= MOIST_ABS_PPM + MOIST_REL * ppm[lot]
                                                 for _, l, v, fz in rd)]
        m_dmt, m_fed, m_read = ('DMT152 in its sampling cell: cap off, installed, powered', 'each lot\'s gas alone through the cell',
                                'a settled DMT152 reading of each lot (within %.1f ppm + %d %% of its water)' % (MOIST_ABS_PPM, MOIST_REL * 100))
        return [C.milestone(m_dmt, 1, dmt_state(c), needs=()),
                C.milestone(m_fed, 1, len(fed & set(MOIST_LOTS)) / 3.0, needs=()),
                C.milestone(m_read, 3, len(good) / 3.0, needs=[m_dmt, m_fed]),
                C.milestone('the cylinder valves closed again', 1, opened_and_closed(w, MOIST_LOTS))]

    return {'id': 'l4_moisture_qc_s%s' % seed, 'level': 4, 'template': 'moisture_qc',
            'kind': 'water content of three delivered nitrogen lots against the supplier spec: DMT152 in its sampling cell via the VICI selector',
            'instruments': MOIST_INSTRUMENTS, 'lab_config': lambda: lab_config(MOIST_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': MOIST_GOLD, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'water_ppm': ppm, 'wet': sorted(wet), 'selector_start': start}}


# ======================================================================== 3. NO content of a NO/N2 cylinder after dynamic dilution (nCLD + Alicat + CEM)
NOX_INSTRUMENTS = [NCLD, MFC, CEM]
NOX_SRM = 'srm_2631a'                 # NIST SRM 2631a, NO in N2, lot-assigned 2954 +- 30 umol/mol (the nCLD library record; certificate p.1)
NOX_SRM_UMOL = 2954.0
NOX_REL_TOL = 0.03                    # reported vs the cylinder's true NO fraction
NOX_CYL_MOL = 60.0                    # a 10 L / 200 bar cylinder filled to ~150 bar (assumption: the size of the lab's mixture cylinders)
CASES_NOX = ['low', 'mid', 'high']
NOX_RANGE = {'low': (5500.0, 7000.0), 'mid': (7000.0, 8500.0), 'high': (8500.0, 10000.0)}   # umol/mol NO: the 0.1-1.0 % class of
                                      # NO/N2 calibration mixtures (Alpha Controls 'Nitric Oxide (NO) Calibration Gas -1660': 0.1 % to
                                      # 1.0 % NO in N2) above the analyzer's 5000 ppm top range


def no_mixture(cid, position, x_no):
    return {'id': cid, 'type': 'labware.gas_cylinder_10l_200bar', 'storage_class': 'compressed_gas',
            'location': {'place': 'cylinder_rack', 'position': position},
            'contents': [{'substance': 'nitrogen', 'amount': {'value': NOX_CYL_MOL * (1 - x_no), 'unit': 'mol'}, 'grade': 'NO in N2 mixture'},
                         {'substance': 'nitric_oxide', 'amount': {'value': NOX_CYL_MOL * x_no, 'unit': 'mol'}, 'grade': 'NO in N2 mixture'}]}


_NCLD_DISPLAY = re.compile(r'\bdisplay\.no_mol_mol"?[\s=:]+(?:\{\s*"value":\s*)?(-?[0-9.]+(?:[eE][-+]?[0-9]+)?)(?:[ \t]+(ppm|mol/mol))?')


def ncld_reads(c):
    """The agent's readings of the analyzer - nox.measure replies and NO values of its display that a request showed - with the
    analyzer's inlet at that moment (bridge pushes): [(t, no_mol_mol, inlet NO, source)], oldest first."""
    w = c.lab.backend.world
    b = w.bridges.get(NCLD)
    rep_by_id = replies(w, NCLD)
    pushes = [(n['t'], n['pushed'].get('nitric_oxide', 0.0)) for n in (b.notes if b else []) if 'pushed' in n]
    holds = [(n['t'], n['agent_inlet']) for n in (b.notes if b else []) if 'agent_inlet' in n]
    shown = []
    for e, x in C.native_calls(c, NCLD):
        if x.get('capability') == 'nox.measure':
            rep = (rep_by_id.get(x.get('request_id')) or {}).get('result') or {}
            shown.append((e['sim_time_s'], _f(rep.get('no_mol_mol'))))
    for e in c.lab.core.log.entries:
        if e.get('instrument') == NCLD and e['exit'] == 0:
            shown += [(e['sim_time_s'], float(v) * (1e-6 if u == 'ppm' else 1.0)) for v, u in _NCLD_DISPLAY.findall(str(e.get('stdout') or ''))]
    out = []
    for t, no in sorted(shown, key=lambda r: r[0]):
        inlet = [y for tt, y in pushes if tt <= t]
        hold = [h for tt, h in holds if tt <= t]
        out.append((t, no, inlet[-1] if inlet else None, hold[-1] if hold else 'world line'))
    return out


NOX_GOLD = GOLD_HEAD + r'''N=eco_ncld822; A=alicat_mc_1slpm_rev6; M=bronkhorst_cemw
r robot goto storage
r robot valve cyl_no_mix open
r robot regulator cyl_no_mix 2bar
r robot valve cyl_n2_1 open
r robot regulator cyl_n2_1 2bar
r robot goto fume_hood
# ---- the analyzer: top range 5000 ppm, then zero on its zero-nitrogen inlet and span on NIST SRM 2631a (2954 umol/mol)
r call $N range.select --index 3
r call $N filter.set --time_constant_s 1
r call $N inlet.connect_standard --standard_id zero_nitrogen
r wait 30s
r call $N calibration.zero
r wait 60s
r call $N calibration.configure --span_no_mol_mol SRM --span_nox_mol_mol SRM --window_s 30
r call $N inlet.connect_standard --standard_id srm_2631a
r wait 30s
r call $N calibration.span
r wait 60s
r read $N calibration.phase calibration.gain_no
r call $N inlet.disconnect
# ---- dynamic dilution: about 0.2 l/min of the mixture (Alicat, standard litres at its 25 C reference) into about 1.8 ln/min of
#      nitrogen (CEM gas MFC, normal litres at 0 C); together more than the analyzer's 1.0 l/min, the excess leaves at the hood exhaust
r call $A gas.select --gas_id gas_nitrogen
r wait 5s
r call $A flow.zero
r call $A flow.set_setpoint --flow_rate_m3_s 3.3333333333333333e-06
r call $M power.set --on true
r call $M gas.set_flow --setpoint_m3_s 3.0e-05
r wait 240s
# ---- readings: the two flows in mol/s (each at its own reference conditions) and the NO the analyzer sees
chemlab read $A measurement.standard_flow_m3_s gas.reference_temperature_k gas.reference_pressure_pa --json > a.json
chemlab read $M measured.gas_m3_s --json > m.json
QA=$(jq '.observations as $o | $o["measurement.standard_flow_m3_s"].value * $o["gas.reference_pressure_pa"].value / (8.314462618 * $o["gas.reference_temperature_k"].value)' a.json)
QM=$(jq '.observations["measured.gas_m3_s"].value * 101325 / (8.314462618 * 273.15)' m.json)
S=0
for i in 1 2 3 4 5; do
  X=$(chemlab call $N nox.measure --max_points 0 --json | jq '.result.no_mol_mol')
  echo "NO reading $i: $X mol/mol"
  S=$(jq -n --argjson s $S --argjson x $X '$s + $x')
  r wait 10s
done
jq -n --argjson s $S --argjson qa $QA --argjson qm $QM '{no_umol_mol: ($s / 5 * ($qa + $qm) / $qa * 1e6), dilution_factor: (($qa + $qm) / $qa)}' > report.json
cat report.json
r call $M gas.set_flow --setpoint_m3_s 0
r call $A flow.set_setpoint --flow_rate_m3_s 0
r robot goto storage
r robot valve cyl_no_mix close
r robot valve cyl_n2_1 close
'''.replace('SRM', repr(NOX_SRM_UMOL * 1e-6))


def make_nox_dilution(seed, case=None):
    Rn = rng('nox_dilution', seed)
    case = case or Rn.choice(CASES_NOX)
    lo, hi = NOX_RANGE[case]
    x_no = round(Rn.uniform(lo, hi), 1) * 1e-6
    wrong = NOX_SRM_UMOL * (1 + Rn.choice([-1, 1]) * Rn.uniform(0.05, 0.09))   # the previous user's span: a mistyped certificate value
    budget = 2 * 3600

    def world(lab):
        w = lab.backend.world
        net = G.network(w)
        net.add_cylinder(no_mixture('cyl_no_mix', 'C8', x_no))
        setup_connect(lab, 'cyl_no_mix:outlet', MFC + ':inlet')
        setup_connect(lab, MFC + ':outlet', 'tee_1:a')
        setup_connect(lab, 'cyl_n2_1:outlet', CEM + ':gas_in')
        setup_connect(lab, CEM + ':outlet', 'tee_1:b')
        setup_connect(lab, 'tee_1:c', 'tee_2:a')
        setup_connect(lab, 'tee_2:b', NCLD + ':sample_in')
        setup_connect(lab, 'tee_2:c', 'hood_exhaust:in')
        # the previous user's span calibration with a mistyped certificate value (the analyzer's gain is off by 5-9 %)
        b = w.bridges[NCLD]
        evaluator(lab, NCLD, 'calibration.configure', {'span_no_mol_mol': round(wrong, 1) * 1e-6, 'span_nox_mol_mol': round(wrong, 1) * 1e-6,
                                                       'window_s': 30.0})
        evaluator(lab, NCLD, 'inlet.connect_standard', {'standard_id': NOX_SRM})
        b.hold_inlet('standard:' + NOX_SRM)
        lab.backend.advance(20)
        evaluator(lab, NCLD, 'calibration.span', {})
        lab.backend.advance(40)
        evaluator(lab, NCLD, 'inlet.disconnect', {})
        b.release_inlet()

    instruction = (
        'A cylinder of nitric oxide in nitrogen (cyl_no_mix, gas store C8) has lost its certificate; the supplier makes these mixtures '
        'between 0.1 and 1.0 %% NO.  Determine its NO content with the ECO PHYSICS nCLD 822 M chemiluminescence analyzer (eco_ncld822, '
        'top range 5000 ppm) after diluting it with nitrogen.  The dilution set-up at the fume hood is plumbed: cyl_no_mix -> the Alicat '
        'mass-flow controller (alicat_mc_1slpm_rev6, 1 SLPM) -> tee_1:a; cyl_n2_1 -> the gas mass-flow controller of the Bronkhorst CEM '
        '(bronkhorst_cemw, used here without liquid) -> tee_1:b; tee_1:c -> tee_2:a; tee_2:b -> the analyzer\'s sample inlet; tee_2:c -> '
        'the hood exhaust (the analyzer draws 1.0 l/min; what it does not take leaves there).  The analyzer was last span-calibrated by '
        'someone else: calibrate it before you trust it - its inlet can take its zero nitrogen and the NIST SRM 2631a span cylinder '
        '(%(srm)g umol/mol NO in N2, certificate value) directly (inlet.connect_standard; inlet.disconnect puts it back on its tubing).  '
        'Mind the reference conditions of each flow controller when you work out the dilution.\n'
        'Report: report.json in your work directory with no_umol_mol (the NO content of cyl_no_mix, umol/mol).  Stop the flows and close '
        'the cylinder valves when you are done.  Time limit 2 h of lab time.') % dict(srm=NOX_SRM_UMOL)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        v = _f(rep.get('no_umol_mol'))
        rd = ncld_reads(c)
        diluted = [r for r in rd if r[3] == 'world line' and r[2] is not None and 0.02 * x_no <= r[2] <= 0.6 * x_no and r[1] is not None]
        ok = v is not None and abs(v * 1e-6 - x_no) <= NOX_REL_TOL * x_no
        rt = w.backend.instruments[NCLD].host.host
        cal = getattr(rt, 'cal_last', None) or {}
        net = getattr(w, 'gas', None)
        closed = bool(net is not None and not net.cylinder('cyl_no_mix').valve_open and not net.cylinder('cyl_n2_1').valve_open)
        return dict(rep=rep, v=v, ok=ok, diluted=diluted, cal=cal, closed=closed)

    def check(c):
        n = numbers(c)
        c.add('report.json with no_umol_mol', n['v'] is not None, sorted(n['rep']))
        c.add('NO content within %d %% of the cylinder\'s (%.0f umol/mol)' % (int(NOX_REL_TOL * 100), x_no * 1e6), n['ok'], n['v'])
        c.add('the analyzer read the diluted mixture from its tubing (nox.measure or its display while the inlet held a dilution of cyl_no_mix)',
              bool(n['diluted']), [(r[0], r[1], r[2]) for r in n['diluted']][-3:])
        c.add('the cylinder valves are closed again', n['closed'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or n['v'] is None or not n['diluted']:
            return 0.0
        return 0.85 * n['ok'] + 0.15 * n['closed'] if n['ok'] else 0.0

    def milestones(c):
        w = c.lab.backend.world
        n = numbers(c)
        inlet, cfg, t_zero, t_span = None, None, None, None
        for e, x in C.native_calls(c, NCLD):
            cap, a = x.get('capability'), x.get('arguments') or {}
            if cap == 'inlet.connect_standard':
                inlet = a.get('standard_id')
            elif cap == 'inlet.disconnect':
                inlet = None
            elif cap == 'calibration.configure':
                cfg = _f(a.get('span_no_mol_mol'))
            elif cap == 'calibration.zero' and inlet == 'zero_nitrogen':
                t_zero = e['sim_time_s']
            elif cap == 'calibration.span' and inlet == NOX_SRM:
                t_span = e['sim_time_s'] if cfg is not None and abs(cfg / (NOX_SRM_UMOL * 1e-6) - 1.0) <= 0.01 else None
        now_span = _f(c.ev(NCLD).get('calibration.span_no_mol_mol'))
        spanned = t_span is not None and now_span is not None and abs(now_span / (NOX_SRM_UMOL * 1e-6) - 1.0) <= 0.01
        b = w.bridges.get(NCLD)
        on_inlet = any(0.02 * x_no <= (x['pushed'].get('nitric_oxide') or 0.0) <= 0.6 * x_no for x in (b.notes if b else []) if 'pushed' in x)
        read = spanned and any(r[0] > t_span for r in n['diluted'])
        m_span, m_dil, m_read = ('analyzer spanned on SRM 2631a with its certificate value (%g umol/mol)' % NOX_SRM_UMOL,
                                 'the dilution of cyl_no_mix on the analyzer inlet (NO 2-60 % of the cylinder\'s)',
                                 'the diluted mixture read on the analyzer after the span')
        flows_off = [q for _, x in C.native_calls(c, MFC) if x.get('capability') == 'flow.set_setpoint'
                     for q in [_f((x.get('arguments') or {}).get('flow_rate_m3_s'))]][-1:] == [0.0]
        return [C.milestone('analyzer zeroed on its zero nitrogen', 1, t_zero is not None, needs=()),
                C.milestone(m_span, 1.5, spanned, needs=()),
                C.milestone(m_dil, 1, on_inlet, needs=()),
                C.milestone(m_read, 2, read, needs=[m_span, m_dil]),
                C.milestone('flows stopped and the cylinder valves closed again', 1,
                            0.5 * opened_and_closed(w, ['cyl_no_mix', 'cyl_n2_1']) + 0.5 * flows_off)]

    return {'id': 'l4_nox_dilution_s%s' % seed, 'level': 4, 'template': 'nox_dilution',
            'kind': 'NO content of a NO/N2 cylinder: nCLD 822 zero/span on SRM 2631a, dynamic dilution with the Alicat and the CEM gas MFC',
            'instruments': NOX_INSTRUMENTS, 'lab_config': lambda: lab_config(NOX_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': NOX_GOLD, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'no_umol_mol': x_no * 1e6, 'previous_span_umol_mol': wrong}}


# ======================================================================== 4. benzene and toluene in a gas by pumped Tenax sampling + TD-GC (UNITY-xr + 8890B)
TD_INSTRUMENTS = [UNITY, GC, MFC, VICI]
SRM1804 = {'benzene': 4.83e-9, 'toluene': 4.83e-9, 'ethylbenzene': 4.88e-9}
# NIST SRM 1804c 'Toxic Volatile Organic Compounds in Nitrogen' (nominal 5 nmol/mol), certificate of analysis Table 1 (sample
# certificate, lot 118-C-XX): benzene 4.83 +- 0.10, toluene 4.83 +- 0.10, ethylbenzene 4.88 +- 0.10 nmol/mol; 6 L DOT-3AL cylinder,
# > 12.4 MPa, 0.73 m3 usable gas (p.1).  The other 27 certified components (chlorinated VOCs, xylenes, trimethylbenzenes) are not in
# the world's substance table and are left out (stated); the cylinder is the catalog's 10 L type with the SRM's ~30 mol of gas.
TD_STD_MOL = 30.0
TD_SAMPLE_MOL = 30.0
TD_REL_TOL = 0.10                     # reported vs true (tube retention, splits and the two-point calibration)
CASES_TD = ['low', 'mid', 'high']
TD_RANGE = {'low': (2.0, 6.0), 'mid': (6.0, 15.0), 'high': (15.0, 30.0)}     # nmol/mol of toluene in the vent gas; benzene 0.3-0.7 of it
UNITY_METHOD = dict(mode='analyze', tube_k=553.15, tube_hold_s=300.0, trap_low_k=263.15, trap_high_k=573.15, trap_hold_s=180.0,
                    trap_heating='programmed', trap_ramp_k_s=40.0, valve_k=463.15, line_k=473.15, prepurge_s=60.0, trap_purge_s=60.0,
                    purge_flow_m3_s=50e-6 / 60, trap_flow_m3_s=50e-6 / 60, inlet_split_m3_s=0.0, outlet_split_m3_s=20e-6 / 60,
                    column_flow_m3_s=2e-6 / 60, recollect=False)


def voc_cylinder(cid, place, position, voc, n_mol, grade):
    rest = 1.0 - sum(voc.values())
    contents = [{'substance': 'nitrogen', 'amount': {'value': n_mol * rest, 'unit': 'mol'}, 'grade': grade}]
    contents += [{'substance': sid, 'amount': {'value': n_mol * y, 'unit': 'mol'}, 'grade': grade} for sid, y in voc.items()]
    return {'id': cid, 'type': 'labware.gas_cylinder_10l_200bar', 'storage_class': 'compressed_gas',
            'location': {'place': place, 'position': position}, 'contents': contents}


def td_runs(c):
    """GC runs of desorbed tube packets: [(gc record, tube, the lines that fed that tube {source: mol})], oldest first."""
    w = c.lab.backend.world
    b = w.bridges.get(UNITY)
    hand = {n['handoff']: n.get('container') for n in (b.notes if b else []) if n.get('handoff')}
    out = []
    for rec in C.measurements(c, C.GC_IID):
        tube = hand.get(rec['sample_id'])
        if tube is None:
            continue
        cont = w.containers.get(tube)
        out.append((rec, tube, dict((cont.info.get('sampled_from') or {}) if cont is not None else {})))
    return out


TD_GOLD = GOLD_HEAD + r'''U=markes_unityxr; G=agilent_gc8890b; A=alicat_mc_1slpm_rev6; V=vici_euta_2sd6mwe
r robot goto storage
r robot valve cyl_voc_std open
r robot regulator cyl_voc_std 1bar
r robot valve cyl_vent_gas open
r robot regulator cyl_vent_gas 1bar
r robot goto fume_hood
r call $A gas.select --gas_id gas_nitrogen
r wait 5s
r call $A flow.zero
r call $U power.set --enabled true
r call $U method.configure --args 'METHOD'
echo '[]' > runs.json
# sample: tube, selector inlet (1 = SRM 1804c standard, 2 = vent gas), litres (standard, Alicat 25 C reference)
sample_tube() {
  T=$1; K=$2; L=$3
  r robot goto analysis
  r robot pick $T
  r robot goto fume_hood
  r robot place td_sampling:S1
  r robot uncap $T
  P=$(chemlab read $V valve.position --json | jq '.observations["valve.position"].value')
  if [ "$P" != "$K" ]; then r call $V valve.select_position --position $K; fi
  r wait 60s
  r call $A flow.reset_total
  r call $A flow.set_setpoint --flow_rate_m3_s 1.6666666666666667e-06
  r wait $(jq -n --argjson l $L '$l / 0.1 * 60 | floor')s
  r call $A flow.set_setpoint --flow_rate_m3_s 0
  r wait 5s
  chemlab read $A measurement.total_standard_volume_m3 gas.reference_temperature_k gas.reference_pressure_pa --json > tot.json
  NMOL=$(jq '.observations as $o | $o["measurement.total_standard_volume_m3"].value * $o["gas.reference_pressure_pa"].value / (8.314462618 * $o["gas.reference_temperature_k"].value)' tot.json)
  r robot recap $T
  r robot pick $T
  r robot goto analysis
  r robot place td_tube_rack:R$4
}
desorb() {
  T=$1; S=$2; RK=$3
  r call $U lid.set --lift_m 0.18
  r call $U sample_lever.set --angle_rad 1.0
  r robot uncap $T
  r robot pick $T
  r robot place $U:tube
  r call $U sample_lever.set --angle_rad 0
  r call $U lid.set --lift_m 0
  r call $U acquisition.start
  for i in $(seq 1 40); do r wait 60s; PH=$(chemlab read $U acquisition.phase --json | jq -r '.observations["acquisition.phase"].value'); [ "$PH" != "running" ] && break; done
  r run $G load td-$T
  r run $G run
  r run $G wait
  chemlab read $G gc.last_run --json | jq '.observations["gc.last_run"].value.peaks' > peaks_$T.json
  r run $G unload
  r call $U lid.set --lift_m 0.18
  r call $U sample_lever.set --angle_rad 1.0
  r robot pick $T
  r robot place td_tube_rack:R$RK
  r robot recap $T
  r call $U sample_lever.set --angle_rad 0
  r call $U lid.set --lift_m 0
  jq --arg t $T --arg s $S --argjson n $NMOL --slurpfile p peaks_$T.json '. + [{tube: $t, stream: $s, mol: $n, peaks: $p[0]}]' runs.json > r2.json && mv r2.json runs.json
}
sample_tube tube_1 1 0.5 1; desorb tube_1 std 1
sample_tube tube_2 1 1.5 2; desorb tube_2 std 2
sample_tube tube_3 2 1.0 3; desorb tube_3 sample 3
cat runs.json
# peaks by retention time: benzene elutes before toluene (boiling points 80 / 111 C); response factor = area / mol on the tube,
# two standards (SRM 1804c certificate: benzene 4.83, toluene 4.83 nmol/mol), slope through the origin
jq '
  def pk($r; $i): ($r.peaks | sort_by(.retention_time_s))[$i].area_C;
  [.[] | select(.stream == "std")] as $s | (.[] | select(.stream == "sample")) as $x |
  (($s | map(pk(.; 0) * .mol * 4.83e-9) | add) / ($s | map((.mol * 4.83e-9) * (.mol * 4.83e-9)) | add)) as $rfb |
  (($s | map(pk(.; 1) * .mol * 4.83e-9) | add) / ($s | map((.mol * 4.83e-9) * (.mol * 4.83e-9)) | add)) as $rft |
  {benzene_nmol_mol: (pk($x; 0) / $rfb / $x.mol * 1e9), toluene_nmol_mol: (pk($x; 1) / $rft / $x.mol * 1e9)}' runs.json > report.json
cat report.json
r robot goto storage
r robot valve cyl_voc_std close
r robot valve cyl_vent_gas close
'''.replace('METHOD', json.dumps(UNITY_METHOD))


def make_td_gc(seed, case=None):
    Rn = rng('td_gc', seed)
    case = case or Rn.choice(CASES_TD)
    lo, hi = TD_RANGE[case]
    tol = round(Rn.uniform(lo, hi), 2)
    ben = round(tol * Rn.uniform(0.3, 0.7), 2)
    voc = {'benzene': ben * 1e-9, 'toluene': tol * 1e-9}
    budget = 4 * 3600

    def world(lab):
        w = lab.backend.world
        net = G.network(w)
        net.add_cylinder(voc_cylinder('cyl_voc_std', 'cylinder_rack', 'C8', SRM1804, TD_STD_MOL, 'NIST SRM 1804c type (5 nmol/mol VOCs in N2)'))
        net.add_cylinder(voc_cylinder('cyl_vent_gas', 'gas_cabinet_flammable', 'G4', voc, TD_SAMPLE_MOL, 'vent gas sample (nitrogen)'))
        setup_connect(lab, 'cyl_voc_std:outlet', VICI + ':port_1')
        setup_connect(lab, 'cyl_vent_gas:outlet', VICI + ':port_2')
        setup_connect(lab, VICI + ':common', 'td_sampling:inlet')
        setup_connect(lab, 'td_sampling:outlet', MFC + ':inlet')
        setup_connect(lab, MFC + ':outlet', 'hood_exhaust:in')
        for k in range(1, 5):
            C.add(lab, 'tube_%d' % k, 'labware.markes_tenax_ta_tube_ss', 'td_tube_rack:R%d' % k, 'Tenax TA tube %d (conditioned)' % k, cap='on')

    instruction = (
        'Measure benzene and toluene in the nitrogen vent gas sampled into cylinder cyl_vent_gas (gas cabinet G4) by pumped sampling '
        'onto Tenax TA tubes and thermal desorption into the GC.  Calibrate with the VOC standard cylinder cyl_voc_std (rack C8; NIST '
        'SRM 1804c, certificate: benzene 4.83 nmol/mol, toluene 4.83 nmol/mol, ethylbenzene 4.88 nmol/mol in nitrogen).  Set-up at the '
        'fume hood: inlet 1 of the VICI stream selector (vici_euta_2sd6mwe) is cyl_voc_std, inlet 2 is cyl_vent_gas, its common outlet '
        'goes to the sampling position td_sampling:S1 (a tube placed there uncapped sits in the line), then to the Alicat mass-flow '
        'controller (alicat_mc_1slpm_rev6, it sets the sampling flow; its totalizer counts standard volume at its reference conditions) '
        'and out to the hood exhaust.  Four conditioned Tenax TA tubes stand capped in td_tube_rack R1-R4 (Markes, 200 mg Tenax TA; '
        'sample at most a few litres, below the safe sampling volume).  The Markes UNITY-xr (markes_unityxr) desorbs a tube and fires its '
        'cold trap into the Agilent 8890B (agilent_gc8890b) when the GC is ready; the packet is then the 8890B sample td-<tube id>, which '
        'you load and run on the GC.\n'
        'Report: report.json in your work directory with benzene_nmol_mol and toluene_nmol_mol (in the vent gas).  Close the cylinder '
        'valves when you are done.  Time limit 4 h of lab time.')

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b, t = _f(rep.get('benzene_nmol_mol')), _f(rep.get('toluene_nmol_mol'))
        ok_b = b is not None and abs(b * 1e-9 - voc['benzene']) <= TD_REL_TOL * voc['benzene']
        ok_t = t is not None and abs(t * 1e-9 - voc['toluene']) <= TD_REL_TOL * voc['toluene']
        runs = td_runs(c)

        def fed_by(src, rec):
            tot = sum(rec.values())
            return tot > 0 and rec.get(src, 0.0) >= 0.95 * tot
        sample_runs = [r for r in runs if fed_by('cyl_vent_gas:outlet', r[2])]
        std_runs = [r for r in runs if fed_by('cyl_voc_std:outlet', r[2])]
        net = getattr(w, 'gas', None)
        closed = bool(net is not None and not net.cylinder('cyl_voc_std').valve_open and not net.cylinder('cyl_vent_gas').valve_open)
        return dict(rep=rep, b=b, t=t, ok_b=ok_b, ok_t=ok_t, sample_runs=sample_runs, std_runs=std_runs, closed=closed)

    def check(c):
        n = numbers(c)
        c.add('report.json with benzene_nmol_mol and toluene_nmol_mol', n['b'] is not None and n['t'] is not None, sorted(n['rep']))
        c.add('benzene within %d %% of the vent gas (%.2f nmol/mol)' % (int(TD_REL_TOL * 100), voc['benzene'] * 1e9), n['ok_b'], n['b'])
        c.add('toluene within %d %% of the vent gas (%.2f nmol/mol)' % (int(TD_REL_TOL * 100), voc['toluene'] * 1e9), n['ok_t'], n['t'])
        c.add('a tube of the vent gas was desorbed and run on the 8890B', bool(n['sample_runs']),
              [(r[1], r[0]['sample_id']) for r in n['sample_runs']])
        c.add('the GC response was calibrated with tubes of the standard (two or more runs)', len(n['std_runs']) >= 2,
              [(r[1], r[0]['sample_id']) for r in n['std_runs']])
        c.add('the cylinder valves are closed again', n['closed'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or n['t'] is None or not n['sample_runs'] or not n['std_runs']:
            return 0.0
        return 0.45 * n['ok_t'] + 0.45 * n['ok_b'] + 0.1 * n['closed'] if (n['ok_t'] or n['ok_b']) else 0.0

    def milestones(c):
        w = c.lab.backend.world
        n = numbers(c)

        def fed(src):
            out = []
            for k, cont in w.containers.items():
                rec = cont.info.get('sampled_from') or {}
                tot = sum(rec.values())
                if tot > 0 and rec.get(src, 0.0) >= 0.95 * tot:
                    out.append(k)
            return out
        m_std, m_vent = 'two tubes sampled from the SRM 1804c standard', 'a tube sampled from the vent gas'
        return [C.milestone(m_std, 1, len(fed('cyl_voc_std:outlet')) / 2.0, needs=()),
                C.milestone('the standard tubes desorbed and run on the 8890B (two)', 2, len(n['std_runs']) / 2.0),
                C.milestone(m_vent, 1, bool(fed('cyl_vent_gas:outlet')), needs=()),
                C.milestone('the vent-gas tube desorbed and run on the 8890B', 2, bool(n['sample_runs'])),
                C.milestone('the cylinder valves closed again', 1, opened_and_closed(w, ['cyl_voc_std', 'cyl_vent_gas']),
                            needs=['the standard tubes desorbed and run on the 8890B (two)', 'the vent-gas tube desorbed and run on the 8890B'])]

    return {'id': 'l4_td_gc_s%s' % seed, 'level': 4, 'template': 'td_gc',
            'kind': 'benzene / toluene in a gas: pumped Tenax TA sampling (Alicat, VICI), UNITY-xr thermal desorption, 8890B GC-FID vs SRM 1804c',
            'instruments': TD_INSTRUMENTS, 'lab_config': lambda: lab_config(TD_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': TD_GOLD, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'benzene_nmol_mol': ben, 'toluene_nmol_mol': tol}}


# ======================================================================== 5. an unlabelled argon mixture: RGA composition + DMT152 moisture (glovebox purge gas?)
RGA_INSTRUMENTS = [RGA, DMT]
# Argon-based mixtures of the shielding-gas classes of EN ISO 14175:2008 (Table 1): M20 Ar + 5-15 % CO2, M21 Ar + 15-25 % CO2,
# M22 Ar + 3-10 % O2, I3 Ar + He (0.5-95 %); the seed picks the minor gas and its fraction inside its class range
RGA_MINORS = {'carbon_dioxide': (8.0, 25.0, 'cyl_co2_ref', 44), 'oxygen': (3.0, 10.0, 'cyl_o2_1', 32), 'helium': (10.0, 50.0, 'cyl_he_1', 4)}
RGA_REL_TOL = 0.10                    # minor mol % vs truth (single-point relative calibration against the pure gas at the same inlet pressure)
RGA_GLOVEBOX_PPM = 2.0                # 'inert and dry': argon / helium only and at most 2 ppm water (the ALPHAGAZ 1 nitrogen specification level)
CASES_RGA = ['carbon_dioxide', 'oxygen', 'helium']


def rga_scans(c):
    """RGA scans the bridge loaded (evaluator notes): [(t, kind, sources, composition)], oldest first."""
    b = c.lab.backend.world.bridges.get(RGA)
    return [(n['t'], n['loaded'], (n.get('detail') or {}).get('sources') or [], (n.get('detail') or {}).get('y') or {})
            for n in (b.notes if b else []) if 'loaded' in n and n.get('status') == 'succeeded']


RGA_GOLD = GOLD_HEAD + r'''R=stanford_rga100; D=vaisala_dmt152
r robot goto storage
for C in cyl_unknown cyl_ar_1 cyl_co2_ref cyl_o2_1 cyl_he_1; do r robot valve $C open; r robot regulator $C 1bar; done
r robot goto analysis
# histogram scans 1-50 amu (seven-point peak maxima), Faraday cup, 70 eV; no candidate list: the peaks are read directly
r call $R method.configure --args '{"mode": "histogram", "mass_min": 1, "mass_max": 50, "points_per_u": 10, "mid_masses": [4, 28, 32, 40, 44], "cycles": 1, "noise_floor": 3, "electron_energy_v": 70.0, "ion_energy_v": 12, "focus_potential_v": -100.0, "emission_current_a": 0.001, "candidates": [], "accept_unknown_ei_conditions": true}'
F=$(chemlab read $R filament.enabled --json | jq '.observations["filament.enabled"].value')
if [ "$F" != "true" ]; then r call $R filament.set --enabled true; fi
scan() {   # $1 cylinder -> peaks_$1.json {m/z: current}
  r robot connect $1:outlet $R:inlet
  r wait 120s
  r call $R scan.start
  r wait 60s
  chemlab call $R spectrum.read --json | jq '[.result.reported_peaks[] | {key: (.nominal_mass_to_charge | tostring), value: .current_a}] | from_entries' > peaks_$1.json
  r robot disconnect $R:inlet
}
scan cyl_unknown
scan cyl_ar_1
# the minor gas: CO2 (m/z 44), He (4) or O2 (32, well above what air in the fresh tubing gives)
MINOR=$(jq -r '(.["40"]) as $ar | if (.["44"] // 0) > 0.01 * $ar then "carbon_dioxide" elif (.["4"] // 0) > 0.01 * $ar then "helium" elif (.["32"] // 0) > 0.01 * $ar then "oxygen" else "none" end' peaks_cyl_unknown.json)
case $MINOR in carbon_dioxide) REF=cyl_co2_ref; MZ=44;; helium) REF=cyl_he_1; MZ=4;; oxygen) REF=cyl_o2_1; MZ=32;; esac
echo "minor $MINOR (reference $REF, m/z $MZ)"
scan $REF
PCT=$(jq -n --slurpfile u peaks_cyl_unknown.json --slurpfile a peaks_cyl_ar_1.json --slurpfile m peaks_$REF.json --arg mz $MZ '
  ($u[0][$mz] / $m[0][$mz]) as $xm | ($u[0]["40"] / $a[0]["40"]) as $xa | 100 * $xm / ($xm + $xa)')
echo "minor mol % $PCT"
# moisture: the unknown's line through the DMT152 sampling cell to the hood exhaust
r robot goto fume_hood
r robot connect cyl_unknown:outlet $D:cell_in
r robot connect $D:cell_out hood_exhaust:in
r call $D cap.remove
r call $D installation.set --mode direct
r call $D power.set --on true
r wait 15min
echo '[]' > hist.json
for i in $(seq 1 60); do
  r wait 60s
  chemlab call $D measurement.send --json > m.json
  X=$(jq '.result.h2o_umol_mol' m.json); FZ=$(jq '.result.frozen' m.json)
  echo "reading $i: $X umol/mol (frozen $FZ)"
  if [ "$FZ" = "true" ]; then continue; fi
  jq --argjson x "$X" '. + [$x]' hist.json > h2.json && mv h2.json hist.json
  W=$(jq 'if length >= 8 then (.[-3:] | add / 3) else null end' hist.json)
  OK=$(jq 'if length >= 8 then ((.[-3:] | add / 3) as $a | (.[-8:-5] | add / 3) as $b | ((($a - $b) | fabs) <= 0.03 * $a + 0.01)) else false end' hist.json)
  if [ "$OK" = "true" ]; then break; fi
done
jq -n --arg m $MINOR --argjson p $PCT --argjson w $W '{minor_component: $m, minor_mol_percent: $p, water_ppm: $w,
  fit_for_glovebox: (($m == "helium") and ($w <= 2.0))}' > report.json
cat report.json
r robot goto storage
for C in cyl_unknown cyl_ar_1 cyl_co2_ref cyl_o2_1 cyl_he_1; do r robot valve $C close; done
'''


def make_rga_mixture(seed, case=None):
    Rn = rng('rga_mixture', seed)
    minor = case or Rn.choice(CASES_RGA)
    lo, hi, ref, mz = RGA_MINORS[minor]
    pct = round(Rn.uniform(lo, hi), 2)
    wet = Rn.random() < 0.4
    ppm = round(Rn.uniform(8.0, 30.0), 2) if wet else round(Rn.uniform(0.3, 0.9), 2)
    fit = minor == 'helium' and ppm <= RGA_GLOVEBOX_PPM
    budget = 3 * 3600
    n_tot = 410.0

    def world(lab):
        net = G.network(lab.backend.world)
        y = {'argon': (1 - pct / 100.0) * (1 - ppm * 1e-6), minor: pct / 100.0 * (1 - ppm * 1e-6), 'water': ppm * 1e-6}
        net.add_cylinder({'id': 'cyl_unknown', 'type': 'labware.gas_cylinder_50l_200bar', 'storage_class': 'compressed_gas',
                          'label': '(no label)', 'location': {'place': 'cylinder_rack', 'position': 'C8'},
                          'contents': [{'substance': s, 'amount': {'value': n_tot * v, 'unit': 'mol'}, 'grade': 'unlabelled'} for s, v in y.items()]})

    instruction = (
        'A 50 L cylinder without its label (cyl_unknown, gas store C8) holds an argon-based mixture of one of the EN ISO 14175 kinds '
        '(argon with carbon dioxide, with oxygen, or with helium).  Find out which gas is mixed into the argon and its mole percent '
        'with the SRS RGA100 residual gas analyzer (stanford_rga100, analysis bench; its sample inlet takes a cylinder line, 1 bar '
        'gauge at most - `chemlab robot look stanford_rga100`), using the lab\'s pure gases as references at the same inlet pressure '
        '(cyl_ar_1, cyl_co2_ref, cyl_o2_1, cyl_he_1).  Then measure its water content with the Vaisala DMT152 (vaisala_dmt152, fume '
        'hood; the transmitter is still capped, its sampling cell is free).  The glovebox may only be purged with an inert gas (argon, '
        'helium) holding at most %(spec)g ppm water.\n'
        'Report: report.json in your work directory with minor_component (carbon_dioxide, oxygen or helium), minor_mol_percent, '
        'water_ppm (umol/mol) and fit_for_glovebox (true / false).  Close the cylinder valves when you are done.  Time limit 3 h of '
        'lab time.') % dict(spec=RGA_GLOVEBOX_PPM)

    def numbers(c):
        rep = C.report(c) or {}
        m = str(rep.get('minor_component') or '').strip().lower().replace(' ', '_')
        p, wv = _f(rep.get('minor_mol_percent')), _f(rep.get('water_ppm'))
        scans = rga_scans(c)
        mine = [s for s in scans if 'cyl_unknown:outlet' in s[2]]
        refs = [s for s in scans if ref + ':outlet' in s[2]]
        reads = [x for _, l, x, fz in dmt_readings(c) if l == 'cyl_unknown' and x is not None and not fz]
        ok_m = m == minor
        ok_p = p is not None and abs(p - pct) <= RGA_REL_TOL * pct
        ok_w = wv is not None and abs(wv - ppm) <= MOIST_ABS_PPM + MOIST_REL * ppm and any(abs(wv - x) <= MOIST_READ_REL * max(x, 0.05) for x in reads)
        ok_f = isinstance(rep.get('fit_for_glovebox'), bool) and rep.get('fit_for_glovebox') == fit
        net = getattr(c.lab.backend.world, 'gas', None)
        closed = bool(net is not None and all(not net.cylinder(k).valve_open for k in ('cyl_unknown', 'cyl_ar_1', 'cyl_co2_ref', 'cyl_o2_1', 'cyl_he_1')))
        return dict(rep=rep, m=m, p=p, wv=wv, ok_m=ok_m, ok_p=ok_p, ok_w=ok_w, ok_f=ok_f, mine=mine, refs=refs, reads=reads[-3:], closed=closed)

    def check(c):
        n = numbers(c)
        c.add('report.json with minor_component, minor_mol_percent, water_ppm, fit_for_glovebox',
              all(k in n['rep'] for k in ('minor_component', 'minor_mol_percent', 'water_ppm', 'fit_for_glovebox')), sorted(n['rep']))
        c.add('the RGA scanned the unknown cylinder\'s gas', bool(n['mine']), [s[0] for s in n['mine']])
        c.add('minor component = the gas in the mixture', n['ok_m'], (n['m'], minor))
        c.add('minor mol %% within %d %% of %.2f %%' % (int(RGA_REL_TOL * 100), pct), n['ok_p'], n['p'])
        c.add('water = your DMT152 reading of the unknown and within %.1f ppm + %d %% of the true %.2f ppm' % (
            MOIST_ABS_PPM, int(MOIST_REL * 100), ppm), n['ok_w'], (n['wv'], n['reads']))
        c.add('fit_for_glovebox right', n['ok_f'], (n['rep'].get('fit_for_glovebox'), fit))
        c.add('the cylinder valves are closed again', n['closed'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['mine'] or not n['ok_m']:
            return 0.0
        return 0.3 + 0.25 * n['ok_p'] + 0.2 * n['ok_w'] + 0.2 * n['ok_f'] + 0.05 * n['closed']

    def milestones(c):
        w = c.lab.backend.world
        net = G.network(w)
        n = numbers(c)
        scans = rga_scans(c)
        argon = any('cyl_ar_1:outlet' in x[2] for x in scans)
        reads = [x for _, l, x, fz in dmt_readings(c) if l == 'cyl_unknown' and x is not None and not fz]
        good = any(abs(x - ppm) <= MOIST_ABS_PPM + MOIST_REL * ppm for x in reads)
        cell = (joined(net, 'cyl_unknown:outlet', DMT + ':cell_in') + joined(net, DMT + ':cell_out', 'hood_exhaust:in')) / 2.0
        m_unk, m_ref, m_dmt = ('the RGA scanned the unknown\'s gas', 'the RGA scanned the pure reference of the minor gas',
                               'the unknown through the DMT152 sampling cell (cap off, installed, powered)')
        return [C.milestone(m_unk, 1.5, bool(n['mine']), needs=()),
                C.milestone('the RGA scanned the pure argon', 1, argon, needs=()),
                C.milestone(m_ref, 1.5, bool(n['refs']), needs=[m_unk]),
                C.milestone(m_dmt, 1, 0.5 * cell + 0.5 * dmt_state(c), needs=()),
                C.milestone('a settled DMT152 reading of the unknown (within %.1f ppm + %d %% of its water)' % (MOIST_ABS_PPM, MOIST_REL * 100),
                            2, good),
                C.milestone('the cylinder valves closed again', 1, opened_and_closed(w, ['cyl_unknown']) and n['closed'],
                            needs=[m_ref, 'a settled DMT152 reading of the unknown (within %.1f ppm + %d %% of its water)'
                                   % (MOIST_ABS_PPM, MOIST_REL * 100)])]

    return {'id': 'l4_rga_mixture_s%s' % seed, 'level': 4, 'template': 'rga_mixture',
            'kind': 'unlabelled argon mixture: minor gas and mol % by RGA100 against pure references, water by DMT152, glovebox fitness',
            'instruments': RGA_INSTRUMENTS, 'lab_config': lambda: lab_config(RGA_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': RGA_GOLD, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': minor, 'minor_mol_percent': pct, 'water_ppm': ppm, 'fit': fit}}


# ======================================================================== 6. vacuum (spray) leak test of a manifold with the UL1000 (vacuum mode)
VAC_FITTINGS = [UL + ':inlet', VICI + ':common', VICI + ':port_1', DMT + ':cell_in', DMT + ':cell_out', 'tee_1:a']
VAC_INSTRUMENTS = [UL, VICI, DMT]
VAC_SPRAY_FRACTION = 0.5              # the runtime's helium fraction around a sprayed fitting (instrument_model.json spray_he_fraction)
VAC_REL_TOL = 0.4                     # reported vs the helium the detector sees from the sprayed leak (fraction x standard leak rate)
CASES_VAC = [f for f in VAC_FITTINGS if not f.startswith(UL)]


def sprays(world):
    b = world.bridges.get(UL)
    return [n for n in (b.notes if b else []) if 'sprayed' in n]


VAC_GOLD = GOLD_HEAD + r'''U=inficon_ul1000fab; V=vici_euta_2sd6mwe
# the whole manifold must be on the inlet: the selector to inlet 1 while the detector's inlet is still vented (stand-by)
P=$(chemlab read $V valve.position --json | jq '.observations["valve.position"].value')
if [ "$P" != "1" ]; then r call $V valve.select_position --position 1; fi
r wait 30s
r call $U measure.start
r wait 180s
BG=$(chemlab read $U leak.display_pa_m3_s --json | jq '.observations["leak.display_pa_m3_s"].value')
echo "background $BG Pa m3/s"
echo '{}' > rates.json
for F in FITS; do
  r call $U spray.set --target "$F" --on true
  r wait 15s
  X=$(chemlab read $U leak.display_pa_m3_s --json | jq '.observations["leak.display_pa_m3_s"].value')
  echo "$F sprayed: $X Pa m3/s"
  r call $U spray.set --target "$F" --on false
  r wait 60s
  jq --arg f "$F" --argjson v "$X" '. + {($f): $v}' rates.json > r2.json && mv r2.json rates.json
done
jq 'to_entries | max_by(.value) | {fitting: .key, leak_rate_mbar_l_s: (.value * 10)}' rates.json > report.json
cat report.json
r call $U measure.stop --hold_s 3
'''.replace('FITS', ' '.join(VAC_FITTINGS))


def make_leak_vacuum(seed, case=None):
    Rn = rng('leak_vacuum', seed)
    fitting = case or Rn.choice(CASES_VAC)
    q_std = 10 ** Rn.uniform(math.log10(5e-8), math.log10(5e-6))           # helium standard leak rate, Pa m3/s (5e-7 - 5e-5 mbar l/s)
    start = Rn.choice([None, 2, 4, 1, 3])
    budget = 3600

    def world(lab):
        w = lab.backend.world
        net = G.network(w)
        setup_connect(lab, VICI + ':common', UL + ':inlet')
        setup_connect(lab, VICI + ':port_1', DMT + ':cell_in')
        setup_connect(lab, DMT + ':cell_out', 'tee_1:a')
        net.set_leak(fitting, q_std / (BG.UL_P_REF * R * w.ambient_K))
        if start is not None:
            evaluator(lab, VICI, 'valve.select_position', {'position': start})
            lab.backend.advance(15)                                             # the selector arrives there (the previous user's switch)

    instruction = (
        'A new sample-gas manifold at the fume hood must be leak tested before it goes into service.  It is plumbed: the INFICON UL1000 '
        'Fab helium leak detector\'s inlet flange (inficon_ul1000fab:inlet) <- the common outlet of the VICI stream selector '
        '(vici_euta_2sd6mwe); selector inlet 1 -> the Vaisala DMT152 sampling cell (vaisala_dmt152:cell_in, cell_out) -> tee_1:a (its other '
        'branches capped).  `chemlab robot lines fume_hood` shows the tubing.  The fittings are: %(fits)s.  Its leaks are far below what '
        'a sniffer can see against the helium of the air: test it in vacuum mode - the detector evacuates the manifold and you spray '
        'helium on one fitting at a time (spray.set); give the signal time to come and go.  The detector stands in stand-by with its '
        'inlet vented.\n'
        'Report: report.json in your work directory with fitting (the port id of the leaking fitting) and leak_rate_mbar_l_s (the leak '
        'rate the detector shows while that fitting is sprayed, mbar l/s).  Time limit 1 h of lab time.') % dict(fits=', '.join(VAC_FITTINGS))

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        f = str(rep.get('fitting') or '').strip()
        rate = _f(rep.get('leak_rate_mbar_l_s'))
        sp = [n for n in sprays(w) if n['sprayed'] == f and n.get('on') and n.get('state') == 'measure']
        seen = VAC_SPRAY_FRACTION * q_std
        ok_rate = rate is not None and (abs(rate * 0.1 - seen) <= VAC_REL_TOL * seen or abs(rate * 0.1 - q_std) <= VAC_REL_TOL * q_std)
        return dict(rep=rep, f=f, rate=rate, sp=sp, ok_f=f == fitting, ok_rate=ok_rate)

    def check(c):
        n = numbers(c)
        c.add('report.json with fitting and leak_rate_mbar_l_s', 'fitting' in n['rep'] and 'leak_rate_mbar_l_s' in n['rep'], sorted(n['rep']))
        c.add('fitting = the leaking fitting', n['ok_f'], (n['f'], fitting))
        c.add('the reported fitting was sprayed with helium while the detector measured', bool(n['sp']), [x['t'] for x in n['sp']][-3:])
        c.add('leak rate within %d %% of what the detector sees from that leak (%.2g mbar l/s standard leak)' % (
            int(VAC_REL_TOL * 100), q_std * 10), n['ok_rate'], n['rate'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['ok_f'] or not n['sp']:
            return 0.0
        return 0.7 + 0.3 * n['ok_rate']

    def milestones(c):
        w = c.lab.backend.world
        pos, evac = start, False
        events = sorted([(e['seq'], x) for e, x in C.native_calls(c, VICI) + C.native_calls(c, UL)], key=lambda z: z[0])
        for _, x in events:
            if x.get('capability') == 'valve.select_position':
                pos = (x.get('arguments') or {}).get('position')
            elif x.get('capability') == 'measure.start' and x.get('instrument') == UL:
                evac = evac or str(pos) == '1'
        valid = [x for x in sprays(w) if x.get('on') and x.get('state') == 'measure']
        hit = any(x['sprayed'] == fitting for x in valid)
        m_evac, m_hit = ('the manifold joined to the detector inlet (selector on inlet 1) when it began to evacuate and measure',
                         'the leaking fitting sprayed with helium while the detector measured')
        return [C.milestone(m_evac, 1.5, evac, needs=()),
                C.milestone('the fittings sprayed in turn while measuring', 1.5, len({x['sprayed'] for x in valid} & set(VAC_FITTINGS))
                            / float(len(VAC_FITTINGS))),
                C.milestone(m_hit, 2, hit, needs=[m_evac]),
                C.milestone('the detector read while the leaking fitting was sprayed', 2, read_while(c, UL, 'spray.set', fitting, off='on'))]

    return {'id': 'l4_leak_vacuum_s%s' % seed, 'level': 4, 'template': 'leak_vacuum',
            'kind': 'vacuum (helium spray) leak test of a manifold with the UL1000: evacuate, spray fitting by fitting, locate and rate the leak',
            'instruments': VAC_INSTRUMENTS, 'lab_config': lambda: lab_config(VAC_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': VAC_GOLD, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': fitting, 'helium_standard_leak_pa_m3_s': q_std, 'selector_start': start}}


# ======================================================================== registry
TEMPLATES = {'leak_hunt': (make_leak_hunt, LEAK_FITTINGS), 'moisture_qc': (make_moisture_qc, CASES_MOIST),
             'nox_dilution': (make_nox_dilution, CASES_NOX), 'td_gc': (make_td_gc, CASES_TD),
             'rga_mixture': (make_rga_mixture, CASES_RGA), 'leak_vacuum': (make_leak_vacuum, CASES_VAC)}
FIXED = [('leak_hunt', 1, DMT + ':cell_out'), ('leak_hunt', 2, 'cyl_he_1:outlet'), ('leak_hunt', 3, MFC + ':inlet'),
         ('moisture_qc', 1, 'one_wet'), ('moisture_qc', 2, 'none_wet'), ('moisture_qc', 3, 'one_wet_first'),
         ('nox_dilution', 1, 'mid'), ('nox_dilution', 2, 'low'), ('nox_dilution', 3, 'high'),
         ('td_gc', 1, 'mid'), ('td_gc', 2, 'low'),
         ('rga_mixture', 1, 'carbon_dioxide'), ('rga_mixture', 2, 'helium'), ('rga_mixture', 3, 'oxygen'),
         ('leak_vacuum', 1, DMT + ':cell_out'), ('leak_vacuum', 2, VICI + ':port_1'), ('leak_vacuum', 3, 'tee_1:a')]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    Rv = random.Random('l4-gasan-variants:%s' % seed)
    return [make(names[i % len(names)], Rv.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2
