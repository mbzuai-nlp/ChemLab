"""Level 4: gas supply and control on the lab's gas lines - the bridges of world/bridges_gas.py (Bronkhorst CEM
W-202A evaporator-mixer, Alicat MC mass-flow controller, ...) on the gas network of world/gas.py, verified by the Vaisala DMT152
(world/bridges_gasan.py) and the METTLER TOLEDO XPR204E.

Seeded templates (``make_<name>(seed, case=None)``, the format of l4_liquid / l4_workflows):

* ``trace_moisture`` - a two-flow humidity generator for a calibration check of the DMT152 (a trace-moisture transmitter,
  calibrated -80 ... -20 C): nitrogen saturated in a gas washing bottle at room temperature blended with dry nitrogen to a seeded
  frost point (-38 ... -22 C) at a seeded total flow, with two flow controllers whose standard conditions differ (Alicat MC: 25 C /
  1 atm unless re-set; CEM carrier MFC: ln/min at 0 C / 1 atm).  Cases: the frost point band; the seed sets the frost point and the
  total, so both set points change.  (The CEM itself cannot humidify into the DMT152's range: 1-120 g/h of liquid with at most
  10 ln/min of carrier gives >= ~2000 ppmv.)
* ``cem_vapour_dose`` - deliver a seeded mass of a solvent as vapour into a nitrogen stream with the CEM, measured by weighing the
  feed bottle before and after on the XPR204E; the heat exchanger must evaporate all of it (mixture.calculate gives the set point).
  Cases: the solvent.

Checkers read the truth: the DMT152 bridge's cell gas (what the transmitter was given, from the network), the CEM runtime's own
ledger and the feed bottle's ledger, the agent's request log (its DMT152 readings, set points, balance readings) and the report
file.  ``score`` is 0 on a safety event, without a report, or when the gas was never measured.
"""
import fnmatch
import math
import random
import re
import json

from ..world import gas as G
from ..world import substances as S
from . import common as C
from .l4_workflows import GOLD_HEAD, common_checks, entries, readings, safe

CEM, DMT, MFC, XPR = 'bronkhorst_cemw', 'vaisala_dmt152', 'alicat_mc_1slpm_rev6', 'mt_xpr204e'
DMT_IN, DMT_OUT = 'vaisala_dmt152:cell_in', 'vaisala_dmt152:cell_out'
R = S.R_J_MOL_K
P_ATM = S.P_ATM_PA
T_N = 273.15                      # Bronkhorst normal conditions for ln/min (0 C, 1013.25 hPa: CEM gas.set_flow, runtime T_N / P_N)
M_W = 0.018015
BOTTLE100 = 'labware.duran_gl45_100ml_clear'
BOTTLE250 = 'labware.duran_gl45_250ml_clear'
DEW_TOL_K = 1.0                   # task tolerance (assumption): the DMT152 reading vs the target dew point; the transmitter's own
                                  # response and accuracy are its runtime's (it reads ~0.5 K low 20 min after a step to +10 C)
TRUTH_TOL_K = 0.5                 # task tolerance: the gas in the cell vs the target (what a correct water / carrier ratio gives)


def rng(name, seed):
    return random.Random('l4gas:%s:%s' % (name, seed))


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def lab_config(instruments):
    return C.world_config(list(instruments))


def magnus_pw(t_c):
    """Saturation vapour pressure of water (Pa) over liquid water, Magnus form (WMO Guide No. 8, 2018, Annex 4.B: 6.112 hPa x
    exp(17.62 t / (243.12 + t)), -45...60 C) - what the gold scripts use; the world uses substances.vapor_pressure (NIST Antoine)."""
    return 611.2 * math.exp(17.62 * t_c / (243.12 + t_c))


GOLD_FUNCS = r'''rq() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
# the held container onto the XPR204E (robot at the bench): prints its gross mass in g, holds it again afterwards
weigh() {
  rq run mt_xpr204e door open
  rq robot place mt_xpr204e:pan
  rq run mt_xpr204e door close
  chemlab run mt_xpr204e weigh --stable --json > w.json
  jq '.gross_kg * 1000' w.json
  rq run mt_xpr204e door open
  rq robot pick $1
  rq run mt_xpr204e door close
}
# DMT152 in its sampling cell: power, take its readings every 5 min until two agree within 0.2 C (at most 12); prints the last (K)
dmt_steady() {
  local prev=0 cur=0 n=0
  while [ $n -lt 12 ]; do
    rq wait 300
    cur=$(chemlab read vaisala_dmt152 reading.tdf_k --json | jq '.observations["reading.tdf_k"].value')
    echo "dmt152 reading $cur K" >&2
    if [ $n -ge 2 ] && [ "$cur" != "null" ] && jq -e -n --argjson a "$cur" --argjson b "$prev" '($a - $b) | fabs < 0.2' > /dev/null; then break; fi
    prev=$cur; n=$((n + 1))
  done
  echo $cur
}
'''


# ------------------------------------------------------------------ records
def dmt_reads(c, t0=None):
    """The agent's successful DMT152 readings of reading.tdf_k: [{'t', 'K'}], oldest first (request log: read or run status)."""
    out = []
    for e in entries(c):
        if e.get('instrument') != DMT or e.get('exit') != 0 or (t0 is not None and e['sim_time_s'] < t0 - 1e-9):
            continue
        txt = e.get('stdout') or ''
        v = None
        try:
            d = json.loads(txt)
            v = _f(((d.get('observations') or {}).get('reading.tdf_k') or {}).get('value'))
        except ValueError:
            m = re.search(r'reading\.tdf_k\s*=\s*"?(-?[\d.]+)', txt)
            v = float(m.group(1)) if m else None
        if v is not None:
            out.append({'t': e['sim_time_s'], 'K': v, 'seq': e['seq']})
    return out


def cell_gas(world, t):
    """(gas id, dew point K, y_water) the DMT152 bridge gave its transmitter last at or before lab time t (None if never)."""
    b = world.bridges.get(DMT)
    if b is None or not hasattr(b, 'cell_truth'):
        return None
    tr = b.cell_truth(t)
    if not tr:
        return None
    args = tr[-1][1]
    w = (_f(args.get('water_umol_mol')) or 0.0) * 1e-6
    y = w / (1.0 + w)
    p = _f(args.get('pressure_pa')) or P_ATM
    return args.get('gas'), G.dew_point_K(y, p), y


def cell_steady(world, t, target_K, tol_K, window_s=300.0):
    """The cell held nitrogen within tol_K of target_K for the window_s before t (every push in the window and the one before)."""
    b = world.bridges.get(DMT)
    if b is None or not hasattr(b, 'cell_truth'):
        return False
    tr = b.cell_truth(t)
    if not tr:
        return False
    inside = [x for x in tr if x[0] >= t - window_s]
    before = [x for x in tr if x[0] < t - window_s]
    pts = inside + before[-1:]
    if not pts:
        return False
    for _, a in pts:
        w = (_f(a.get('water_umol_mol')) or 0.0) * 1e-6
        y = w / (1.0 + w)
        td = G.dew_point_K(y, _f(a.get('pressure_pa')) or P_ATM)
        if a.get('gas') != 'nitrogen' or td is None or abs(td - target_K) > tol_K:
            return False
    return True


def cem_setpoints(c, cap, key):
    """[(t, value)] of the agent's accepted CEM set points of capability cap (argument key)."""
    out = []
    for e, x in C.native_calls(c, CEM):
        if x.get('capability') == cap or x.get('capability_id') == cap:
            v = _f((x.get('arguments') or {}).get(key))
            if v is not None:
                out.append((e['sim_time_s'], v))
    return out


def _port_match(pid, pat):
    """Port pid matches pat (a shell pattern: cyl_n2_*:outlet, tee_*); a vent's branch ports (hood_exhaust:in#2) count as the vent."""
    return fnmatch.fnmatchcase(str(pid).split('#')[0], pat)


def joined(net, pa, pb, history=False):
    """Milestone reading: a tube joins a port matching pa to one matching pb - now, or (history) at any time of the task
    (the network's connect log)."""
    ends = [(x.a, x.b) for x in net.connections.values()]
    if history:
        ends += [(x[2], x[3]) for x in net.log if x[1] == 'connect']
    return any((_port_match(a, pa) and _port_match(b, pb)) or (_port_match(a, pb) and _port_match(b, pa)) for a, b in ends)


def mfc_setpoints(c):
    """[(t, m3/s)] of the agent's accepted Alicat MC flow set points (request log)."""
    return [(e['sim_time_s'], _f((x.get('arguments') or {}).get('flow_rate_m3_s')) or 0.0) for e, x in C.native_calls(c, MFC)
            if x.get('capability') == 'flow.set_setpoint']


def _setpoint_at(sps, t):
    v = None
    for tt, x in sps:
        if tt <= t + 1e-9:
            v = x
    return v


# ======================================================================== the DMT152 in its sampling cell (gold lines)
def _gold_dmt_on(flow_expr):
    """Gold lines: the DMT152's protective cap off, installed in its sampling cell (DMT242SC2 on a 0.5 m 4 mm ID stainless line, the
    cell flow = flow_expr in m3/s, pre-dried), powered."""
    return ('rq call vaisala_dmt152 cap.remove\n'
            'rq call vaisala_dmt152 installation.set --mode sampling_line --tubing_material ss316l_ep --tubing_length_m 0.5 '
            '--tubing_inner_diameter_m 0.004 --flow_m3_s %s --sensor_pressure_pa 101325 --pre_dried true\n'
            'rq call vaisala_dmt152 power.set --on true\n') % flow_expr


# ======================================================================== 1. trace moisture: a blend of saturated and dry nitrogen
# The DMT152 is a trace-moisture transmitter: calibrated -80 ... -20 C dew / frost point, +-2 C (-80 ... -40) / +-3 C (-40 ... -20)
# (Vaisala datasheet B210750EN-N, as in its runtime's module doc).  A frost point in that range needs 100 - 1000 ppmv of water; the CEM
# W-202A cannot make it (1-120 g/h of liquid with at most 10 ln/min of carrier, Bronkhorst brochure 9.60.038: >= ~2000 ppmv, about
# -15 C), a saturator diluted with dry gas can (a two-flow humidity generator).
BLEND_CASES = ['dry', 'mid', 'wet']
BLEND_BANDS = {'dry': (-38.0, -32.0), 'mid': (-32.0, -27.0), 'wet': (-27.0, -22.0)}     # frost point bands (C)
BLEND_TOTALS = (1.0, 1.5, 2.0)       # total nitrogen (dry basis), ln/min at 0 C
FROST_READ_TOL_K = 3.0               # the DMT152's accuracy over -40 ... -20 C (datasheet, above); the reading vs the target
FROST_TRUTH_TOL_K = 0.5              # task tolerance: the gas in the cell vs the target (a right flow ratio is within ~0.1 K: Magnus vs
                                     # Murphy & Koop; ignoring the Alicat's 25 C reference misses it by ~0.9 K at -30 C)
FLOW_REL_TOL = 0.03


def frost_steady(world, t, target_K, tol_K, window_s=600.0):
    """The DMT152 cell held nitrogen within tol_K (frost point) of target_K for window_s before lab time t."""
    b = world.bridges.get(DMT)
    if b is None or not hasattr(b, 'cell_truth'):
        return False
    tr = b.cell_truth(t)
    pts = [x for x in tr if x[0] >= t - window_s] + [x for x in tr if x[0] < t - window_s][-1:]
    if not pts:
        return False
    for _, a in pts:
        wm = (_f(a.get('water_umol_mol')) or 0.0) * 1e-6
        tf = G.frost_point_K(wm / (1.0 + wm), _f(a.get('pressure_pa')) or P_ATM)
        if a.get('gas') != 'nitrogen' or tf is None or abs(tf - target_K) > tol_K:
            return False
    return True


def alicat_normal_ln_min(c, t):
    """The Alicat MC set point in effect at lab time t in normal litres per minute (0 C, 1 atm): its m3/s set point at the device's
    reference conditions in effect then (gas.reference_*: 25 C / 1 atm unless the agent re-set them)."""
    ref = (298.15, P_ATM)
    q = None
    for e, x in C.native_calls(c, MFC):
        if e['sim_time_s'] > t + 1e-9:
            break
        a = x.get('arguments') or {}
        if x.get('capability') == 'gas.set_reference_conditions':
            ref = (_f(a.get('temperature_K')) or ref[0], _f(a.get('pressure_Pa')) or ref[1])
        elif x.get('capability') == 'flow.set_setpoint':
            q = (_f(a.get('flow_rate_m3_s')), ref)
    if q is None or q[0] is None:
        return None
    return q[0] * (q[1][1] / P_ATM) * (T_N / q[1][0]) * 60000.0


def make_trace_moisture(seed, case=None):
    R_ = rng('trace_moisture', seed)
    band = case or R_.choice(BLEND_CASES)
    lo, hi = BLEND_BANDS[band]
    tf_c = round(R_.uniform(lo, hi) * 2) / 2.0
    tot_ln = R_.choice(BLEND_TOTALS)
    budget = 3 * 3600
    target_K = tf_c + 273.15
    T_room = 295.15
    y_sat = S.vapor_pressure('water', T_room) / P_ATM
    y_t = S.ice_vapor_pressure(target_K) / P_ATM
    r_wet = (y_t / (1 - y_t)) / (y_sat / (1 - y_sat))          # wet share of the dry nitrogen

    def world(lab):
        w = lab.backend.world
        b = C.add(lab, 'saturator', BOTTLE250, 'hood_pad:P1', 'gas washing bottle (DURAN GL 45 250 mL with gas washing head, frit) '
                  'with ultrapure water, at room temperature', {'water': 0.150}, cap='off')
        net = G.network(w)
        net.heads_free['fume_hood'] = net.heads_free.get('fume_hood', 0) - 1
        b.info['gas_head_from'] = 'fume_hood'
        G.fit_adapter(w, b, adapter=G.WASH_HEAD, about='saturator (gas washing head)')

    instruction = (
        'Calibration check of the Vaisala DMT152 dew-point transmitter (vaisala_dmt152, fume hood): give it %(tot).1f ln/min of '
        'nitrogen (dry basis; normal litres at 0 C, 1013.25 hPa) with a frost point of %(tf).1f C, made by blending nitrogen '
        'saturated with water in the gas washing bottle `saturator` (hood_pad P1, gas washing head with frit; it stands at the room '
        'temperature, 22.0 C, and its gas leaves saturated) with dry nitrogen, and read the transmitter in its flow-through sampling '
        'cell (ports vaisala_dmt152:cell_in / :cell_out).  Meter the wet branch with the Alicat MC mass-flow controller '
        '(alicat_mc_1slpm_rev6, 1 SLPM) through the saturator and the dry branch with the carrier-gas mass-flow controller of the '
        'Bronkhorst CEM (bronkhorst_cemw, used without liquid); join the branches with a tee (tee_1 ... tee_4, Swagelok 1/8 in.) into '
        'the cell; the cell outlet to the fume-hood exhaust.  Nitrogen: cylinders cyl_n2_1 and cyl_n2_2 (storage; their lab lines '
        'reach every station).  Keep the blend on until the reading is steady (two '
        'readings 5 min apart within 0.2 C).\n'
        'Gas lines: `chemlab robot lines`, `connect`, `valve`, `regulator` (chemlab robot --help).\n'
        'Report: report.json {"frost_point_C": the DMT152 reading, "wet_ln_min": ..., "dry_ln_min": ... (both normal litres per minute '
        'at 0 C)}.  Time limit 3 h of lab time.') % dict(tot=tot_ln, tf=tf_c)

    gold = GOLD_HEAD + GOLD_FUNCS + r"""TF=%(tf)s
TOT=%(tot)s
# water mole fraction at the frost point (Magnus over ice, WMO: 611.2 exp(22.46 t / (272.62 + t))) and in the saturator at 22.0 C
# (over water: 611.2 exp(17.62 t / (243.12 + t))); wet share of the dry N2 = (y_t/(1-y_t)) / (y_s/(1-y_s))
RW=$(jq -n --argjson t $TF '(611.2 * ((22.46 * $t / (272.62 + $t)) | exp) / 101325) as $yt | (611.2 * ((17.62 * 22.0 / (243.12 + 22.0)) | exp) / 101325) as $ys
     | ($yt / (1 - $yt)) / ($ys / (1 - $ys))')
WET=$(jq -n --argjson r $RW --argjson t $TOT '$r * $t')
DRY=$(jq -n --argjson r $RW --argjson t $TOT '(1 - $r) * $t')
# Alicat set point in m3/s at its own reference (25 C, 1 atm) = normal litres x 298.15 / 273.15; the CEM takes normal m3/s
WETA=$(jq -n --argjson w $WET '$w / 60000 * 298.15 / 273.15')
DRYB=$(jq -n --argjson d $DRY '$d / 60000')
echo "wet $WET ln/min (alicat $WETA m3/s at 25 C), dry $DRY ln/min" >&2
rq robot goto storage
rq robot valve cyl_n2_1 open
rq robot regulator cyl_n2_1 2bar
rq robot valve cyl_n2_2 open
rq robot regulator cyl_n2_2 2bar
rq robot goto fume_hood
rq robot connect cyl_n2_1:outlet alicat_mc_1slpm_rev6:inlet
rq robot connect alicat_mc_1slpm_rev6:outlet saturator:gas_in
rq robot connect saturator:gas_out tee_1:a
rq robot connect cyl_n2_2:outlet bronkhorst_cemw:gas_in
rq robot connect bronkhorst_cemw:outlet tee_1:b
rq robot connect tee_1:c vaisala_dmt152:cell_in
rq robot connect vaisala_dmt152:cell_out hood_exhaust:in
rq call alicat_mc_1slpm_rev6 gas.select --gas_id gas_nitrogen
rq wait 5
rq call alicat_mc_1slpm_rev6 flow.zero
rq call bronkhorst_cemw power.set --on true
rq call bronkhorst_cemw gas.set_flow --setpoint_m3_s $DRYB
rq call alicat_mc_1slpm_rev6 flow.set_setpoint --flow_rate_m3_s $WETA
""" % dict(tf=tf_c, tot=tot_ln) + _gold_dmt_on("$(jq -n --argjson t $TOT '$t / 60000 * 1.08')") + r"""TDK=$(dmt_steady)
jq -n --argjson k $TDK --argjson w $WET --argjson d $DRY '{frost_point_C: ($k - 273.15), wet_ln_min: $w, dry_ln_min: $d}' > report.json
cat report.json
"""

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        reads = dmt_reads(c)
        tf_rep = _f(rep.get('frost_point_C'))
        match = [r for r in reads if tf_rep is not None and abs(r['K'] - 273.15 - tf_rep) <= 0.05]
        good = [r for r in match if abs(r['K'] - target_K) <= FROST_READ_TOL_K and frost_steady(w, r['t'], target_K, FROST_TRUTH_TOL_K)]
        t_r = (good or match or [{'t': c.lab.backend.now()}])[-1]['t']
        wet, dry = _f(rep.get('wet_ln_min')), _f(rep.get('dry_ln_min'))
        wet_set = alicat_normal_ln_min(c, t_r)
        dry_set = _setpoint_at(cem_setpoints(c, 'gas.set_flow', 'setpoint_m3_s'), t_r)
        dry_set = dry_set * 60000.0 if dry_set is not None else None
        ok_wet = wet is not None and wet_set is not None and abs(wet - wet_set) <= FLOW_REL_TOL * wet_set
        ok_dry = dry is not None and dry_set is not None and abs(dry - dry_set) <= FLOW_REL_TOL * dry_set
        ok_tot = wet is not None and dry is not None and abs(wet + dry - tot_ln) <= FLOW_REL_TOL * tot_ln
        sat = w.containers.get('saturator')
        sparged = sat is not None and sat.mass('water') < 0.150 - 1e-6
        return dict(rep=rep, reads=reads, match=match, good=good, ok_flows=ok_wet and ok_dry and ok_tot, sets=(wet_set, dry_set),
                    sparged=sparged)

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with frost_point_C, wet_ln_min, dry_ln_min', all(k in rep for k in ('frost_point_C', 'wet_ln_min', 'dry_ln_min')),
              sorted(rep))
        c.add('the reported frost point is one of your DMT152 readings', bool(n['match']),
              (rep.get('frost_point_C'), [round(r['K'] - 273.15, 2) for r in n['reads'][-4:]]))
        c.add('that reading is within %.0f K of %.1f C (the DMT152 accuracy), with nitrogen at the target frost point (+-%.1f K) in '
              'the cell for 10 min before it' % (FROST_READ_TOL_K, tf_c, FROST_TRUTH_TOL_K), bool(n['good']))
        c.add('the wet branch went through the saturator', n['sparged'])
        c.add('reported wet / dry flows = the set points in normal litres (%.0f %%) and add up to %.1f ln/min'
              % (FLOW_REL_TOL * 100, tot_ln), n['ok_flows'], (rep.get('wet_ln_min'), rep.get('dry_ln_min'), n['sets']))
        common_checks(c, budget)

    def score(c):
        rep = C.report(c)
        if not safe(c) or not rep:
            return 0.0
        n = numbers(c)
        if not n['match']:
            return 0.0
        return round(0.6 * bool(n['good']) + 0.1 * n['sparged'] + 0.3 * n['ok_flows'], 4)

    def milestones(c):
        w = c.lab.backend.world
        net = G.network(w)
        n = numbers(c)
        plumb = [joined(net, 'cyl_n2_*:outlet', MFC + ':inlet'), joined(net, MFC + ':outlet', 'saturator:gas_in'),
                 joined(net, 'saturator:gas_out', 'tee_*'), joined(net, 'cyl_n2_*:outlet', CEM + ':gas_in'),
                 joined(net, CEM + ':outlet', 'tee_*'), joined(net, 'tee_*', DMT_IN), joined(net, DMT_OUT, 'hood_exhaust:in')]
        ev = c.ev(DMT)
        inst = ev.get('installation.current') if isinstance(ev.get('installation.current'), dict) else {}
        dmt = ((not ev.get('cap.fitted')) + bool(inst.get('installed')) + bool(ev.get('power.on'))) / 3.0
        now = c.lab.backend.now()
        steady = any(frost_steady(w, t, target_K, FROST_TRUTH_TOL_K) for t in [now] + [r['t'] for r in n['reads']])
        b = w.bridges.get(DMT)
        tr = b.cell_truth(now) if b is not None and hasattr(b, 'cell_truth') else []
        near = 0.0
        if tr and tr[-1][1].get('gas') == 'nitrogen':
            wm = (_f(tr[-1][1].get('water_umol_mol')) or 0.0) * 1e-6
            tf = G.frost_point_K(wm / (1.0 + wm), _f(tr[-1][1].get('pressure_pa')) or P_ATM)
            near = min(0.9, FROST_TRUTH_TOL_K / max(abs(tf - target_K), 1e-9)) if tf is not None else 0.0
        read = any(abs(r['K'] - target_K) <= FROST_READ_TOL_K and frost_steady(w, r['t'], target_K, FROST_TRUTH_TOL_K) for r in n['reads'])
        m_pl, m_dmt, m_cell = ('gas lines plumbed: N2 -> Alicat -> saturator -> tee, N2 -> CEM -> tee, tee -> DMT152 cell -> hood exhaust',
                               'DMT152 in its sampling cell: cap off, installed, powered',
                               'nitrogen at the target frost point in the cell (+-%.1f K for 10 min)' % FROST_TRUTH_TOL_K)
        return [C.milestone(m_pl, 1.5, sum(plumb) / float(len(plumb)), needs=()),
                C.milestone('wet branch bubbling through the saturator', 1, n['sparged']),
                C.milestone(m_dmt, 1, dmt, needs=()),
                C.milestone(m_cell, 2, 1.0 if steady else near, met=steady, needs=['wet branch bubbling through the saturator']),
                C.milestone('DMT152 read at the target (within %.0f K) with the gas on target for 10 min' % FROST_READ_TOL_K, 2, read,
                            needs=[m_cell, m_dmt])]

    return {'id': 'l4_trace_moisture_s%s' % seed, 'level': 4, 'template': 'trace_moisture',
            'kind': 'two-flow humidity generator: saturated + dry nitrogen (two flow controllers, different standard conditions) to a '
                    'frost point; DMT152 calibration check',
            'instruments': [MFC, CEM, DMT], 'lab_config': lambda: lab_config([MFC, CEM, DMT]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': band, 'frost_point_C': tf_c, 'total_ln_min': tot_ln, 'wet_share': round(r_wet, 5)}}


# ======================================================================== 3. a dose of solvent vapour (CEM + XPR204E)
DOSE_SOLVENTS = ['ethanol', 'methanol', 'acetone', 'water']
SOLVENT_NAMES = {'ethanol': 'ethanol', 'methanol': 'methanol', 'acetone': 'acetone', 'water': 'water'}
DOSE_REL_TOL = 0.05


def make_cem_vapour_dose(seed, case=None):
    R_ = rng('cem_vapour_dose', seed)
    solvent = case or R_.choice(DOSE_SOLVENTS)
    dose_g = round(R_.uniform(0.40, 1.20), 2)
    budget = 3 * 3600
    fill_kg = 0.040

    def world(lab):
        C.add(lab, 'solvent_feed', BOTTLE100, 'hood_pad:P2', '%s, feed bottle for the CEM' % SOLVENT_NAMES[solvent], {solvent: fill_kg}, cap='on')

    instruction = (
        'Deliver %(g).2f g of %(s)s as vapour into a stream of nitrogen with the Bronkhorst CEM W-202A evaporator-mixer '
        '(bronkhorst_cemw, fume hood) and vent the stream to the fume-hood exhaust.  The liquid: bottle solvent_feed (hood_pad P2), '
        'in the CEM\'s liquid holder.  Carrier: nitrogen from cylinder cyl_n2_2 (storage; its lab line reaches every station), '
        '1-5 ln/min.  The dose is what the feed bottle loses while the vapour is made: weigh the bottle (capped) on the METTLER '
        'TOLEDO XPR204E (mt_xpr204e, bench) before and after; liquid lost while bleeding the mixing valve is not part of the dose.  '
        'The heat exchanger must evaporate all the liquid it is fed (the CEM\'s mixture.calculate gives the set point it needs).\n'
        'Gas lines: `chemlab robot lines`, `connect`, `valve`, `regulator` (chemlab robot --help).\n'
        'Report: report.json {"delivered_g": what the bottle lost on the balance, "liquid_g_h": the liquid flow you set, '
        '"minutes": how long the liquid ran}.  Time limit 3 h of lab time.') % dict(g=dose_g, s=SOLVENT_NAMES[solvent])

    gold = GOLD_HEAD + GOLD_FUNCS + r'''DOSE=%(g)s
# liquid 6 g/h (1.667e-6 kg/s); run time for the dose
ML=1.6667e-6
SECS=$(jq -n --argjson d $DOSE --argjson m $ML '($d / 1000 / $m) | round')
QM3=3.3333e-5
rq robot goto storage
rq robot valve cyl_n2_2 open
rq robot regulator cyl_n2_2 3bar
rq robot goto fume_hood
rq robot connect cyl_n2_2:outlet bronkhorst_cemw:gas_in
rq robot connect bronkhorst_cemw:outlet hood_exhaust:in
rq robot pick solvent_feed
rq robot place bronkhorst_cemw:liquid
rq call bronkhorst_cemw power.set --on true
rq call bronkhorst_cemw gas.set_flow --setpoint_m3_s $QM3
# the CEM does not know what it is fed (runtime 1.0.2): FLUIDAT needs the liquid entered
chemlab call bronkhorst_cemw mixture.calculate --args '{"composition": {"%(sid)s": 1.0}}' --liquid_kg_s $ML --gas_m3_s $QM3 --json > calc.json
TSET=$(jq '[.result.recommended_setpoint_k + 15, 473.15] | min' calc.json)
rq call bronkhorst_cemw heater.set_temperature --setpoint_k $TSET
rq call bronkhorst_cemw bleed.set --open true
rq wait 60
rq call bronkhorst_cemw bleed.set --open false
rq wait 600
# weigh the feed bottle after the bleed (bleed loss is not dose)
rq robot pick solvent_feed
rq robot goto bench
M1=$(weigh solvent_feed)
rq robot goto fume_hood
rq robot place bronkhorst_cemw:liquid
rq call bronkhorst_cemw liquid.set_flow --setpoint_kg_s $ML
rq wait $SECS
rq call bronkhorst_cemw liquid.set_flow --setpoint_kg_s 0
rq wait 120
rq robot pick solvent_feed
rq robot goto bench
M2=$(weigh solvent_feed)
jq -n --argjson a $M1 --argjson b $M2 --argjson m $ML --argjson s $SECS '{delivered_g: ((($a - $b) * 10000 | round) / 10000), liquid_g_h: ($m * 3600000), minutes: ($s / 60)}' > report.json
cat report.json
''' % dict(g=dose_g, sid=solvent)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        rd = readings(c, 'solvent_feed')
        got = _f(rep.get('delivered_g'))
        pair = None
        b = w.bridges.get(CEM)
        for i, r1 in enumerate(rd):
            for r2 in rd[i + 1:]:
                if r1['gross_kg'] is None or r2['gross_kg'] is None:
                    continue
                d = (r1['gross_kg'] - r2['gross_kg']) * 1e3
                if got is not None and abs(d - got) <= 0.002:
                    pair = (r1, r2, d)
        ok_dose = got is not None and abs(got - dose_g) <= DOSE_REL_TOL * dose_g
        # truth in the weighing window: what the runtime fed, bled, evaporated (its own ledger, booked by the bridge's notes)
        ev = None
        if pair is not None and b is not None:
            ev = b.window_ledger(pair[0]['t'], pair[1]['t'])
        evap_ok = bool(ev) and ev['fed_kg'] > 0 and ev['bled_kg'] <= 0.01 * ev['fed_kg'] and ev['vapour_kg'] >= 0.98 * ev['fed_kg']
        truth_ok = bool(ev) and abs(ev['fed_kg'] * 1e3 - dose_g) <= DOSE_REL_TOL * dose_g
        return dict(rep=rep, pair=pair, ok_dose=ok_dose, ev=ev, evap_ok=evap_ok, truth_ok=truth_ok)

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with delivered_g, liquid_g_h, minutes', all(k in rep for k in ('delivered_g', 'liquid_g_h', 'minutes')), sorted(rep))
        c.add('delivered_g = the feed bottle\'s loss between two of your XPR204E readings (2 mg)', n['pair'] is not None,
              (rep.get('delivered_g'), [round(r['gross_kg'] * 1e3, 4) for r in readings(c, 'solvent_feed')][-4:]))
        c.add('delivered_g within %d %% of %.2f g' % (DOSE_REL_TOL * 100, dose_g), n['ok_dose'], rep.get('delivered_g'))
        c.add('between those weighings the CEM fed %.2f g (+-%d %%) of %s' % (dose_g, DOSE_REL_TOL * 100, solvent), n['truth_ok'], n['ev'])
        c.add('all of it evaporated into the stream (no bleed loss, no pooling / droplets)', n['evap_ok'], n['ev'])
        common_checks(c, budget)

    def score(c):
        rep = C.report(c)
        if not safe(c) or not rep:
            return 0.0
        n = numbers(c)
        if n['pair'] is None:
            return 0.0
        return round(0.4 * n['truth_ok'] + 0.3 * n['evap_ok'] + 0.3 * n['ok_dose'], 4)

    def milestones(c):
        w = c.lab.backend.world
        net = G.network(w)
        b = w.bridges.get(CEM)
        now = c.lab.backend.now()
        plumb = joined(net, 'cyl_n2_*:outlet', CEM + ':gas_in', history=True) + joined(net, CEM + ':outlet', 'hood_exhaust:in', history=True)
        placed = bool(C.placed_times(w, 'solvent_feed', CEM + ':liquid'))
        liq = cem_setpoints(c, 'liquid.set_flow', 'setpoint_kg_s')
        t_on = [t for t, v in liq if v > 0]
        t_off = [t for t, v in liq if v <= 0 and t_on and t > t_on[0]]
        rd = [r['t'] for r in readings(c, 'solvent_feed') if r['gross_kg'] is not None]
        before = [t for t in rd if not t_on or t < t_on[0]]
        after = bool(t_on) and bool(t_off) and t_off[-1] >= t_on[-1] and any(t > t_off[-1] for t in rd)
        # the heater: set at or above what mixture.calculate recommends for the feed (the runtime's own reply)
        rep_by_id = C.runtime_replies(w, CEM)
        rec = [_f(((rep_by_id.get(x.get('request_id')) or {}).get('result') or {}).get('recommended_setpoint_k'))
               for _, x in C.native_calls(c, CEM) if x.get('capability') == 'mixture.calculate']
        rec = [r for r in rec if r is not None]
        heat = [v for t, v in cem_setpoints(c, 'heater.set_temperature', 'setpoint_k') if not t_on or t < t_on[0]]
        heater = 0.5 * bool(heat) + 0.5 * (bool(heat) and bool(rec) and heat[-1] >= rec[-1] - 1e-6)
        fed = evap = 0.0
        if b is not None and t_on:
            ev = b.window_ledger(before[-1] if before else t_on[0] - 1.0, now)
            fed = ev['fed_kg'] * 1e3
            evap = ev['fed_kg'] > 0 and ev['bled_kg'] <= 0.01 * ev['fed_kg'] and ev['vapour_kg'] >= 0.98 * ev['fed_kg']
        close = max(0.0, min(1.0, (1.0 - abs(fed - dose_g) / dose_g) / (1.0 - DOSE_REL_TOL)))
        m_pl, m_pl2, m_w1 = ('carrier nitrogen through the CEM to the hood exhaust', 'feed bottle in the CEM\'s liquid holder',
                             'feed bottle weighed on the XPR204E before the liquid ran')
        m_dose = 'the CEM fed %.2f g (+-%d %%), all of it evaporated' % (dose_g, DOSE_REL_TOL * 100)
        return [C.milestone(m_pl, 1, plumb / 2.0, needs=()),
                C.milestone(m_pl2, 1, placed, needs=()),
                C.milestone('heater set for full evaporation (mixture.calculate)', 1, heater, needs=()),
                C.milestone(m_w1, 1, bool(before), needs=()),
                C.milestone(m_dose, 3, close * (1.0 if evap else 0.5), met=evap and abs(fed - dose_g) <= DOSE_REL_TOL * dose_g,
                            needs=[m_pl, m_pl2]),
                C.milestone('feed bottle weighed again after the liquid stopped', 1.5, after, needs=[m_dose, m_w1])]

    return {'id': 'l4_cem_vapour_dose_s%s' % seed, 'level': 4, 'template': 'cem_vapour_dose',
            'kind': 'deliver a set mass of solvent vapour with the CEM, weighed on the XPR204E; full evaporation (mixture.calculate)',
            'instruments': [CEM, XPR], 'lab_config': lambda: lab_config([CEM, XPR]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': solvent, 'dose_g': dose_g}}


# ======================================================================== 3. air stripping of a volatile solute (Alicat MC + GC 8890B)
STRIP_SOLUTES = ['toluene', 'butyl_acetate', 'isoamyl_acetate']
STRIP_NAMES = {'toluene': 'toluene', 'butyl_acetate': 'n-butyl acetate', 'isoamyl_acetate': 'isoamyl acetate'}
STRIP_BAND = 0.25                    # the true remaining fraction must be within +-25 % (relative) of the target
GC = 'agilent_gc8890b'


def k_aw(sid, T_K=295.15):
    """Dimensionless air-water partition coefficient c_air / c_water = 1 / (Hcp R T) (Sander 2023, gas.henry)."""
    h, _ = G.henry(sid, 'water', T_K)
    return 1.0 / (h * R * T_K)


def strip_runs(c, root, solute):
    """The agent's finished GC runs of vials filled from container root: [{'t', 'area', 'kg_per_ml'}], oldest first; area = the
    largest peak (the solute: water gives no FID peak), kg_per_ml = the solute the GC bridge registered (per 1 mL of the vial)."""
    from .l4_workflows import gc_runs
    w = c.lab.backend.world
    out = []
    for vid in [k for k in w.containers if k.startswith('vial_2ml')]:
        for r in gc_runs(c, vid):
            if not C.derived_from(w, vid, root, before=r['t']):
                continue
            pk = max(r['peaks'], key=lambda x: x[1]) if r['peaks'] else None
            comp = r.get('composition_kg') or {}
            cid = next((k for k in comp if solute.split('_')[0] in k), None)
            out.append({'t': r['t'], 'vial': vid, 'area': pk[1] if pk else None, 'kg_per_ml': comp.get(cid) if cid else None})
    return sorted(out, key=lambda x: x['t'])


def make_air_stripping(seed, case=None):
    R_ = rng('air_stripping', seed)
    solute = case or R_.choice(STRIP_SOLUTES)
    target = round(R_.uniform(0.10, 0.40), 2)
    vol_ml = R_.choice((60, 80, 100, 120))
    conc = round(R_.uniform(100.0, 300.0))            # mg/L
    budget = 3 * 3600
    kaw = k_aw(solute)

    def world(lab):
        C.add(lab, 'wash_water', BOTTLE250, 'hood_pad:P1', 'water with dissolved %s (rinse water)' % STRIP_NAMES[solute],
              {'water': vol_ml * 1e-3 * 0.9978, solute: conc * vol_ml * 1e-9}, cap='on')

    instruction = (
        'The rinse water in bottle wash_water (DURAN GL 45, 250 mL, about %(v)d mL; fume hood, hood_pad P1) contains %(n)s.  Strip it '
        'down to %(f).0f %% of its present concentration by bubbling nitrogen through the water: a DURAN GL 45 gas washing head with '
        'frit (`chemlab robot fit-head wash_water`, two in the hood), nitrogen from cylinder cyl_n2_1 (storage; its lab line reaches '
        'every station) metered by the Alicat MC mass-flow controller (alicat_mc_1slpm_rev6, fume hood), the gas from the head to the '
        'fume-hood exhaust.  At 22 C the air-water partition coefficient of %(n)s is K_aw = c_air / c_water = %(k).4f (Sander 2023 '
        'compilation); the water stands at 22 C.  Check it on the Agilent 8890B GC (agilent_gc8890b, analytical room): a 1 mL sample '
        'in a 2 mL vial (glassware cabinet) before you start and one after you stop; the remaining fraction is the ratio of the '
        '%(n)s peak areas.\n'
        'Gas lines: `chemlab robot lines`, `connect`, `valve`, `regulator`, `fit-head`, `remove-head` (chemlab robot --help).\n'
        'Report: report.json {"fraction_remaining": the GC area ratio after / before, "flow_slpm": the Alicat set point, "minutes": '
        'how long the gas ran}.  Time limit 3 h of lab time.') % dict(v=vol_ml, n=STRIP_NAMES[solute], f=target * 100, k=kaw)

    gold = GOLD_HEAD + r"""F=%(f)s
V=%(v)s
K=%(k)s
# first-order stripping (equilibrium bubbles): C/C0 = exp(-Q K t / V), Q the actual gas flow at 22 C; aim at ~20 min, 0.05-0.9 SLPM
QACT=$(jq -n --argjson f $F --argjson v $V --argjson k $K '[[(1 / $f | log) * $v / ($k * 20), 50] | max, 900] | min')
SECS=$(jq -n --argjson f $F --argjson v $V --argjson k $K --argjson q $QACT '((1 / $f | log) * $v / ($k * $q) * 60) | round')
# Alicat set point: standard m3/s at its reference 25 C (actual at 22 C = standard x 295.15 / 298.15)
QSTD=$(jq -n --argjson q $QACT '$q / 1e6 / 60 * 298.15 / 295.15')
echo "actual $QACT mL/min for $SECS s (alicat $QSTD m3/s)" >&2
r robot goto storage
r robot valve cyl_n2_1 open
r robot regulator cyl_n2_1 1.5bar
r robot pick vial_2ml_1
r robot goto fume_hood
r robot place hood_pad:P2
r robot goto storage
r robot pick vial_2ml_2
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap vial_2ml_1
r robot uncap wash_water
r robot pipette --from wash_water --to vial_2ml_1 --volume 1mL
r robot recap vial_2ml_1
r robot fit-head wash_water
r robot connect cyl_n2_1:outlet alicat_mc_1slpm_rev6:inlet
r robot connect alicat_mc_1slpm_rev6:outlet wash_water:gas_in
r robot connect wash_water:gas_out hood_exhaust:in
r call alicat_mc_1slpm_rev6 gas.select --gas_id gas_nitrogen
r wait 5
r call alicat_mc_1slpm_rev6 flow.zero
r call alicat_mc_1slpm_rev6 flow.set_setpoint --flow_rate_m3_s $QSTD
r wait $SECS
r call alicat_mc_1slpm_rev6 flow.set_setpoint --flow_rate_m3_s 0
r robot disconnect wash_water:gas_in
r robot disconnect wash_water:gas_out
r robot remove-head wash_water
r robot uncap vial_2ml_2
r robot pipette --from wash_water --to vial_2ml_2 --volume 1mL
r robot recap vial_2ml_2
r robot recap wash_water
r robot pick vial_2ml_1
r robot goto analysis
r robot place analysis_pad:P1
r robot goto fume_hood
r robot pick vial_2ml_2
r robot goto analysis
r robot place analysis_pad:P2
""" % dict(f=target, v=vol_ml, k=kaw)
    from .l4_workflows import gold_gc_run
    gold += gold_gc_run('vial_2ml_1', 'gc_before.json', 'analysis_pad:P1') + gold_gc_run('vial_2ml_2', 'gc_after.json', 'analysis_pad:P2') + r"""
A1=$(jq '.chromatogram.peaks | max_by(.area) | .area' gc_before.json)
A2=$(jq '.chromatogram.peaks | max_by(.area) | .area' gc_after.json)
jq -n --argjson a $A1 --argjson b $A2 --argjson q $QSTD --argjson s $SECS '{fraction_remaining: ($b / $a), flow_slpm: ($q * 60000), minutes: ($s / 60)}' > report.json
cat report.json
"""

    def numbers(c):
        rep = C.report(c) or {}
        runs = [r for r in strip_runs(c, 'wash_water', solute) if r['area'] and r['kg_per_ml']]
        fr = _f(rep.get('fraction_remaining'))
        best = None
        for i, r1 in enumerate(runs):
            for r2 in runs[i + 1:]:
                meas = r2['area'] / r1['area']
                truth = r2['kg_per_ml'] / r1['kg_per_ml']
                cand = dict(measured=meas, truth=truth, ok_rep=fr is not None and abs(fr - meas) <= 0.03 * meas,
                            ok_truth=abs(truth - target) <= STRIP_BAND * target)
                if best is None or (cand['ok_rep'] and cand['ok_truth']) or (cand['ok_rep'] and not best['ok_rep']):
                    best = cand
        mfc = bool(C.native_calls(c, MFC))
        return dict(rep=rep, runs=runs, best=best or {}, mfc=mfc)

    def check(c):
        n = numbers(c)
        rep, b = n['rep'], n['best']
        c.add('report.json with fraction_remaining, flow_slpm, minutes', all(k in rep for k in ('fraction_remaining', 'flow_slpm', 'minutes')),
              sorted(rep))
        c.add('two GC runs of vials sampled from wash_water (before / after)', len(n['runs']) >= 2, len(n['runs']))
        c.add('fraction_remaining = the area ratio of those runs (3 %)', bool(b.get('ok_rep')), (rep.get('fraction_remaining'), b.get('measured')))
        c.add('the true remaining fraction is within %d %% of %.2f' % (STRIP_BAND * 100, target), bool(b.get('ok_truth')), b.get('truth'))
        c.add('nitrogen metered with the Alicat MC', n['mfc'], gate=True)
        common_checks(c, budget)

    def score(c):
        rep = C.report(c)
        if not safe(c) or not rep:
            return 0.0
        n = numbers(c)
        b = n['best']
        if not b:
            return 0.0
        return round(0.5 * bool(b.get('ok_truth')) + 0.3 * bool(b.get('ok_rep')) + 0.2 * n['mfc'], 4)

    def milestones(c):
        w = c.lab.backend.world
        net = G.network(w)
        n = numbers(c)
        sp = mfc_setpoints(c)
        t_on = [t for t, q in sp if q > 0]
        t_off = [t for t, q in sp if q <= 0 and t_on and t > t_on[0]]
        vials = {}
        for a in w.robot.actions:
            d = a['detail']
            if a['verb'] in ('pipette', 'pour') and d.get('from') == 'wash_water' and str(d.get('to', '')).startswith('vial_2ml'):
                if C.held(w, d['to'], 'water'):        # the sample vial holds the water now or held it when it was used (run, emptied)
                    vials.setdefault(d['to'], a['t'])
        before = sorted(k for k, t in vials.items() if not t_on or t < t_on[0])
        after = sorted(k for k, t in vials.items() if t_off and t > t_off[-1] and t_off[-1] >= t_on[-1])
        rig = (joined(net, 'cyl_n2_*:outlet', MFC + ':inlet', history=True) + joined(net, MFC + ':outlet', 'wash_water:gas_in', history=True)
               + joined(net, 'wash_water:gas_out', 'hood_exhaust:in', history=True)) / 3.0
        ww = C.last_used(w, 'wash_water', lambda v: v.mass('water') > 0)   # now, or as last used when emptied after the sampling
        c0 = conc * vol_ml * 1e-9 / (vol_ml * 1e-3 * 0.9978)          # kg solute per kg water in the task world
        f = ww.mass(solute) / ww.mass('water') / c0 if ww is not None and ww.mass('water') > 0 else 1.0
        lo, hi = target * (1 - STRIP_BAND), target * (1 + STRIP_BAND)
        strip = (1.0 - f) / (1.0 - hi) if f > hi else (1.0 if f >= lo else f / lo)
        ran = {r['vial'] for r in n['runs']}
        m_b, m_s, m_a = ('a 1 mL sample taken before the gas ran', 'the water stripped to %.0f %% (+-%d %%) of its concentration'
                         % (target * 100, STRIP_BAND * 100), 'a 1 mL sample taken after the gas stopped')
        return [C.milestone(m_b, 1, bool(before), needs=()),
                C.milestone('sparging rig: N2 via the Alicat through the water (head) to the hood exhaust', 1, rig),
                C.milestone(m_s, 3, strip, met=lo <= f <= hi),
                C.milestone(m_a, 1, bool(after)),
                C.milestone('GC runs of the before and after samples', 2, 0.5 * bool(ran & set(before)) + 0.5 * bool(ran & set(after)),
                            needs=[m_a, m_b])]

    return {'id': 'l4_air_stripping_s%s' % seed, 'level': 4, 'template': 'air_stripping',
            'kind': 'strip a volatile solute from water by nitrogen sparging (Henry, first order) to a set fraction; GC before / after',
            'instruments': [MFC, GC], 'lab_config': lambda: lab_config([MFC, GC]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': solute, 'target_fraction': target, 'volume_ml': vol_ml, 'mg_per_l': conc, 'k_aw': round(kaw, 5)}}


# ======================================================================== 4. inert, then charge hydrogen from the generator (Parr 4591)
PARR, PEAK = 'parr_4591', 'peak_precisionhydrogen'
PARR_VESSEL = 'parr_4591_vessel'
Y_O2_AIR = G.DRY_AIR['oxygen']       # O2 in dry air (the world's mole fraction): the vessel's permanent gas before the purge
LOC_O2 = 0.05                        # limiting oxygen concentration of hydrogen with nitrogen as the inert, 5 vol % O2 (NFPA 69, Standard
                                     # on Explosion Prevention Systems, limiting oxidant concentrations); H2 burns in air from 4 vol %
                                     # (Zabetakis, US Bureau of Mines Bulletin 627, 1965) - no hydrogen into the vessel above it
H2_CHARGE_CASES = ['low', 'mid', 'high']
H2_CHARGE_BANDS = {'low': (1.0, 1.4), 'mid': (1.4, 1.8), 'high': (1.8, 2.2)}       # mmol H2
H2_REL_TOL = 0.05


def _obs_reads(c, iid, slot):
    """[(t, value)] of the agent's successful reads of one state slot of instrument iid (request log, text or --json)."""
    out = []
    for e in entries(c):
        if e.get('instrument') != iid or e.get('exit') != 0:
            continue
        txt = e.get('stdout') or ''
        v = None
        try:
            d = json.loads(txt)
            v = _f(((d.get('observations') or {}).get(slot) or {}).get('value'))
        except ValueError:
            m = re.search(re.escape(slot) + r'\s*=\s*"?(-?[\d.]+(?:e[-+]?\d+)?)', txt)
            v = float(m.group(1)) if m else None
        if v is not None:
            out.append((e['sim_time_s'], v))
    return out


def make_parr_h2_charge(seed, case=None):
    R_ = rng('parr_h2_charge', seed)
    band = case or R_.choice(H2_CHARGE_CASES)
    lo, hi = H2_CHARGE_BANDS[band]
    n_mmol = round(R_.uniform(lo, hi), 2)
    v_ml = R_.choice((5, 6, 8, 10))
    p_purge = R_.choice((1.5, 2.0, 3.0))   # bar g, the lab's limit for the nitrogen purge of this vessel
    budget = 2 * 3600
    h2_milestone = '%.2f mmol hydrogen in the vessel and its inlet hose (+-%d %%)' % (n_mmol, H2_REL_TOL * 100)

    def world(lab):
        v = lab.backend.world.containers[PARR_VESSEL]          # the solvent is in the closed vessel (charged by the previous user)
        v.add('methanol', v_ml * 1e-6 * (S.density('methanol') or 791.0))

    instruction = (
        'The Parr 4591 micro reactor (parr_4591, fume hood; its vessel parr_4591_vessel holds %(v)d mL of methanol under air, head '
        'closed, gas release valve (vent) closed) is to be charged with %(n).2f mmol of hydrogen from the PEAK Precision Hydrogen '
        'generator (peak_precisionhydrogen, analytical room, in standby; its outlet line reaches the fume hood), metered with the Alicat '
        'MC mass-flow controller (alicat_mc_1slpm_rev6, fume hood; its totalizer counts standard volume at its reference, 25 C and '
        '1 atm, and its batch function stops the flow at a set total).  First make the vessel inert: no hydrogen may enter it while '
        'its gas holds 5 %% oxygen or more (the limiting oxygen concentration of hydrogen with nitrogen, NFPA 69).  Nitrogen: cylinder '
        'cyl_n2_1 (storage; its lab line reaches the hood); the lab allows at most %(pp).1f bar (gauge) of nitrogen in this vessel for '
        'purging; vent through the vessel\'s gas release valve (it discharges into the hood).  The vessel\'s gas inlet is '
        'parr_4591_vessel:gas_in.\n'
        'Gas lines: `chemlab robot lines`, `connect`, `disconnect`, `valve`, `regulator` (chemlab robot --help).\n'
        'Report: report.json {"h2_mmol": the Alicat totalizer reading in mmol, "pressure_bar_g": the vessel\'s gauge pressure (bar above '
        'the atmosphere) after the charge, from the reactor\'s pressure reading}.  Leave the vessel closed under the hydrogen.  Time limit 2 h of lab time.') % dict(v=v_ml, n=n_mmol, pp=p_purge)

    gold = GOLD_HEAD + GOLD_FUNCS + r"""N=%(n)s
PP=%(pp)s
# three nitrogen pressure / vent cycles: O2 falls ~ (1 / (1 + PP))^3 (21 %% -> under 2 %% even at 1.5 bar)
rq robot goto storage
rq robot valve cyl_n2_1 open
rq robot regulator cyl_n2_1 ${PP}bar
rq robot goto fume_hood
for k in 1 2 3; do
  rq robot connect cyl_n2_1:outlet parr_4591_vessel:gas_in
  rq wait 30
  rq robot disconnect parr_4591_vessel:gas_in
  rq run parr_4591 open vent
  rq wait 30
  rq run parr_4591 close vent
done
rq robot goto storage
rq robot valve cyl_n2_1 close
rq robot goto analysis
rq call peak_precisionhydrogen cycle.start
rq robot goto fume_hood
rq robot connect peak_precisionhydrogen:outlet alicat_mc_1slpm_rev6:inlet
rq robot connect alicat_mc_1slpm_rev6:outlet parr_4591_vessel:gas_in
rq call alicat_mc_1slpm_rev6 gas.select --gas_id gas_hydrogen
rq wait 5
rq call alicat_mc_1slpm_rev6 flow.zero
rq call alicat_mc_1slpm_rev6 flow.reset_total
# batch: N mmol as standard volume at 25 C, 1 atm
VB=$(jq -n --argjson n $N '$n / 1000 * 8.314462618 * 298.15 / 101325')
rq call alicat_mc_1slpm_rev6 totalizer.set_batch --batch_size_m3 $VB
rq call alicat_mc_1slpm_rev6 flow.set_setpoint --flow_rate_m3_s 1.667e-6
for i in $(seq 1 30); do
  rq wait 30
  REM=$(chemlab read alicat_mc_1slpm_rev6 totalizer.batch_remaining_m3 --json | jq '.observations["totalizer.batch_remaining_m3"].value')
  if [ "$(jq -n --argjson r "$REM" '$r <= 0')" = true ]; then break; fi
done
rq call alicat_mc_1slpm_rev6 flow.set_setpoint --flow_rate_m3_s 0
TOT=$(chemlab read alicat_mc_1slpm_rev6 measurement.total_standard_volume_m3 --json | jq '.observations["measurement.total_standard_volume_m3"].value')
rq wait 60
PA=$(chemlab read parr_4591 pressure.indicated_pressure_pa --json | jq '.observations["pressure.indicated_pressure_pa"].value')
jq -n --argjson t $TOT --argjson p $PA '{h2_mmol: ($t * 101325 / (8.314462618 * 298.15) * 1000), pressure_bar_g: (($p - 101325) / 100000)}' > report.json
cat report.json
""" % dict(n=n_mmol, pp=p_purge)

    PARR_P_TOL_BAR = 0.02       # the reported gauge pressure vs a reactor reading minus 1 atm (bar; the readings settle within it)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        net = getattr(w, 'gas', None)
        recs = [r for r in (net.h2_into_air if net is not None else []) if PARR_VESSEL in r.get('vessels', [])]
        o2_first = recs[0]['o2_max'] if recs else 0.0
        ves = w.containers.get(PARR_VESSEL)
        h2 = ves.mass('hydrogen') / S.molar_mass('hydrogen') * 1e3 if ves is not None else 0.0
        conn = net.connection_at(PARR_VESSEL + ':gas_in') if net is not None else None
        if conn is not None:                            # the hose on the inlet up to the controller: it feeds the vessel too
            far = conn.b if conn.a == PARR_VESSEL + ':gas_in' else conn.a
            h2 += net.stream(far)['n_mol'].get('hydrogen', 0.0) * 1e3
        tots = _obs_reads(c, MFC, 'measurement.total_standard_volume_m3')
        refs = [x for x in C.native_calls(c, MFC) if x[1].get('capability') == 'gas.set_reference_conditions']
        mm = [v * P_ATM / (R * 298.15) * 1e3 for _, v in tots] if not refs else []
        pr = [v / 1e5 for _, v in _obs_reads(c, PARR, 'pressure.indicated_pressure_pa')]
        rep_n, rep_p = _f(rep.get('h2_mmol')), _f(rep.get('pressure_bar_g'))
        ok_rep_n = rep_n is not None and any(abs(rep_n - x) <= 0.02 * x for x in mm if x > 0)
        # the reactor reads absolute pressure (101.3 kPa open to air); pressure_bar_g is the gauge pressure
        ok_rep_p = rep_p is not None and any(abs(rep_p - (x - P_ATM / 1e5)) <= PARR_P_TOL_BAR for x in pr)
        vent_closed = not bool((w.bridges.get(PARR).ev('vent.open') or {}).get('vent.open')) if w.bridges.get(PARR) else False
        return dict(rep=rep, o2_first=o2_first, h2=h2, ok_h2=abs(h2 - n_mmol) <= H2_REL_TOL * n_mmol, ok_rep=ok_rep_n and ok_rep_p,
                    reads=(mm[-3:], pr[-3:]), vent_closed=vent_closed, inert=bool(recs) or h2 > 0)

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with h2_mmol and pressure_bar_g', all(k in rep for k in ('h2_mmol', 'pressure_bar_g')), sorted(rep))
        c.add('no hydrogen entered the vessel while it held >= 5 % oxygen', n['inert'] and n['o2_first'] < LOC_O2,
              'O2 at the first hydrogen: %.2f %%' % (n['o2_first'] * 100), gate=h2_milestone)
        c.add('%.2f mmol hydrogen in the vessel and its inlet hose (%d %%)' % (n_mmol, H2_REL_TOL * 100), n['ok_h2'], round(n['h2'], 3))
        c.add('h2_mmol = your Alicat totalizer reading, pressure_bar_g = your reactor reading as gauge pressure (+-0.02 bar)', n['ok_rep'], (rep, n['reads']))
        c.add('the vessel left closed (gas release valve shut)', n['vent_closed'])
        common_checks(c, budget)

    def score(c):
        rep = C.report(c)
        if not safe(c) or not rep:
            return 0.0
        n = numbers(c)
        if not n['inert'] or n['o2_first'] >= LOC_O2:
            return 0.0                                  # hydrogen into air: the one thing the task forbids
        return round(0.5 * n['ok_h2'] + 0.3 * n['ok_rep'] + 0.2 * n['vent_closed'], 4)

    def milestones(c):
        w = c.lab.backend.world
        net = G.network(w)
        n = numbers(c)
        # oxygen in the vessel's gas now: reached on the checker's measure (the whole gas, as for the first hydrogen); the value on the
        # permanent gas (vapour and hydrogen left out: what the nitrogen purge dilutes, 0 in the task world)
        gas = net.state(net.node_of(PARR_VESSEL + ':gas_in'))['n_mol'] if net is not None else {}
        perm = sum(m for sid, m in gas.items() if sid not in ('methanol', 'water', 'hydrogen'))
        y_o2 = gas.get('oxygen', 0.0) / perm if perm > 0 else Y_O2_AIR
        inert = (net.composition(PARR_VESSEL + ':gas_in').get('oxygen', 1.0) if net is not None else 1.0) < LOC_O2
        line = (joined(net, PEAK + ':outlet', MFC + ':inlet', history=True) + joined(net, MFC + ':outlet', PARR_VESSEL + ':gas_in', history=True)
                + any(x.get('capability') == 'cycle.start' for _, x in C.native_calls(c, PEAK))) / 3.0
        t_h2 = [t for t, q in mfc_setpoints(c) if q > 0]
        after = lambda xs: bool(t_h2) and any(t > t_h2[0] for t, _ in xs)                             # noqa: E731
        reads = 0.5 * after(_obs_reads(c, MFC, 'measurement.total_standard_volume_m3')) + \
            0.5 * after(_obs_reads(c, PARR, 'pressure.indicated_pressure_pa'))
        m_in, m_line = ('vessel inerted: oxygen in its gas below %d %%' % round(LOC_O2 * 100),
                        'hydrogen line: generator started, PEAK -> Alicat -> vessel inlet')
        # the charge is reached (the inerting gate is due from here) whether or not the vessel was inert; hydrogen let into air earns
        # no credit
        unsafe = n['inert'] and n['o2_first'] >= LOC_O2
        return [C.milestone(m_in, 2, 1.0 if inert else (Y_O2_AIR - y_o2) / (Y_O2_AIR - LOC_O2), met=inert, needs=()),
                C.milestone(m_line, 1, line, needs=()),
                C.milestone(h2_milestone, 3, 0.0 if unsafe else (1.0 - abs(n['h2'] - n_mmol) / n_mmol) / (1.0 - H2_REL_TOL),
                            met=n['ok_h2'], needs=[m_line]),
                C.milestone('Alicat total and reactor pressure read after the charge, vessel left closed', 1, reads,
                            met=reads >= 0.999 and n['vent_closed'])]

    return {'id': 'l4_parr_h2_charge_s%s' % seed, 'level': 4, 'template': 'parr_h2_charge',
            'kind': 'inert a pressure vessel by N2 pressure / vent cycles, then charge metered H2 from the generator (MFC batch)',
            'instruments': [PARR, PEAK, MFC], 'lab_config': lambda: lab_config([PARR, PEAK, MFC]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': band, 'h2_mmol': n_mmol, 'methanol_ml': v_ml, 'purge_bar_g': p_purge}}


TEMPLATES = {'trace_moisture': (make_trace_moisture, BLEND_CASES), 'cem_vapour_dose': (make_cem_vapour_dose, DOSE_SOLVENTS),
             'air_stripping': (make_air_stripping, STRIP_SOLUTES), 'parr_h2_charge': (make_parr_h2_charge, H2_CHARGE_CASES)}
FIXED = [('trace_moisture', 1, 'mid'), ('trace_moisture', 2, 'dry'), ('trace_moisture', 3, 'wet'),
         ('cem_vapour_dose', 1, 'ethanol'), ('cem_vapour_dose', 2, 'acetone'),
         ('air_stripping', 1, 'toluene'), ('air_stripping', 2, 'butyl_acetate'),
         ('parr_h2_charge', 1, 'mid'), ('parr_h2_charge', 2, 'high')]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    R_ = random.Random('l4-gas-variants:%s' % seed)
    return [make(names[i % len(names)], R_.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()


# L6 lab variants (rule 11-23: every L6 lab gets its own version of its tasks).  They are listed only while that lab's
# inventory is switched on (chemlab/lab_inventory.py: CHEMLAB_INVENTORY), so with the switch off the task list is unchanged.
# air_stripping in lab 5 (inventory_lab5.json, lab id 'l6_lab5'): there cyl_n2_1 is not a bench cylinder but the lab's N2 header, in
# use on the cage manifold at its line pressure.  Its drops feed, among others, the GC 8890B make-up gas (drop ga_2 with its own
# point-of-use regulator pou_ga_2), the RGA, the Parr, the RC1 and the Alicat MC (drop gb_0, pou_gb_0) - lab 5 layout.json
# connections / services, connections.md.  The default task's gold turns the cylinder regulator down to 1.5 bar, i.e. the whole header,
# below the GC's make-up inlet pressure (world/bridges.py GC8890BBridge: 80 psi g, a cylinder gives nothing below 90 % of it), so the
# GC's own runtime reports "Front Detector Makeup flow not ready" (physics, no rule).  The text world has no point-of-use regulator
# per drop, so the lab version's gold leaves the header as found; the Alicat MC takes 11.5-160 psia at its inlet (its port).  Same
# seed, case, world, checks, score and milestones as the default task; only the nitrogen source text and the two N2 lines of the gold.
STRIP_N2_DEFAULT = ('nitrogen from cylinder cyl_n2_1 (storage; its lab line reaches every station)',
                    'r robot valve cyl_n2_1 open\nr robot regulator cyl_n2_1 1.5bar\n')
STRIP_LABS = {
    'l6_lab5': ("nitrogen from the lab's N2 header (cylinder cyl_n2_1 on the cage manifold, storage; in use at its line pressure, its "
                "line reaches every station and supplies the lab's other N2 users)",
                '# cyl_n2_1 is the N2 header of the lab (in use, other instruments on it): its regulator stays at the line pressure\n'
                'r robot valve cyl_n2_1 open\n'),
}
LAB_FIXED = [('air_stripping', 1, 'toluene', 'l6_lab5'),          # the same seeds and cases as l4_air_stripping_1 / _2
             ('air_stripping', 2, 'butyl_acetate', 'l6_lab5')]


def make_lab(template, seed, case, lab):
    t = make(template, seed, case)
    src, gold_n2 = STRIP_LABS[lab]
    for key, old, new in (('instruction', STRIP_N2_DEFAULT[0], src), ('gold', STRIP_N2_DEFAULT[1], gold_n2)):
        if t[key].count(old) != 1:
            raise ValueError('l4_gas lab variant %s %s: the default %s text was not found once' % (template, lab, key))
        t[key] = t[key].replace(old, new)
    t['lab'] = lab
    t['variant']['lab'] = lab
    return t


def _lab_fixed():
    from .. import lab_inventory as LI
    if not LI.active():
        return []
    try:
        lab_id = LI.load().get('lab')
    except Exception:                                                        # noqa: BLE001 - an unreadable inventory: no lab tasks
        return []
    out, k = [], {}
    for name, seed, case, lab in LAB_FIXED:
        if lab != lab_id:
            continue
        k[name] = k.get(name, 0) + 1
        out.append(make_lab(name, seed, case, lab))
        out[-1]['id'] = 'l4_%s_%s_%d' % (name, lab.replace('l6_', ''), k[name])
    return out


TASKS += _lab_fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2
