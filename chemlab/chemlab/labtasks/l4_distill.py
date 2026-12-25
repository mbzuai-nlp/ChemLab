"""Level 4: distillation in the material world - the PILODIST 104 batch fractional distillation unit and the
UIC KDL 1 short-path still (world/bridges_distill.py, world/vle.py), with the Agilent 8890 GC and the Anton Paar DMA 5002 for the
analysis.

Seeded templates (``make_<name>(seed, case=None)``, the format of l4_workflows):

* ``fractionate`` - fractionate a binary mixture on the PILODIST 104 and hand in the purest light cut: its receiver and its GC purity
  (area %).  Cases: the pair (cyclohexane/toluene and hexane/toluene: easy, the light cut boils 30-40 K below the heavy; ethyl
  acetate/butyl acetate; methanol/ethanol: relative volatility ~1.7, the head temperature plateau and the cut decide the purity)
  x the purity asked (99.0 / 99.5 area %), plus 'vac' cases (cyclohexane/toluene, ethyl acetate/butyl acetate) where the still pot
  must stay below 85 / 95 C: at 1000 mbar it would reach the heavy component's boiling point (111 / 126 C), so the column must run
  under vacuum (the pressure from the heavy component's vapour pressure, reference.lookup; the flooding limit falls as sqrt(P)).  A
  good agent sets a recipe (bath, pressure, a reflux ratio, total reflux to start), charges the pot, lets the column settle, keeps
  the boil-up below the flooding limit, collects while the head stays on the light component's plateau, switches receivers when it
  rises, samples the cut and runs it on the GC.  The world (NRTL / UNIFAC, 25-stage column) decides what the cut holds; a collection
  without reflux or past the plateau misses the purity, a cut taken too early misses the recovery, a hot bath floods the column, the
  1000 mbar recipe on a 'vac' case overheats the pot (cross runs: 106.9 / 124.5 C, score 0).
* ``azeotrope`` - concentrate ethanol from a dilute ethanol-water wash on the PILODIST 104 and decide whether a requested strength
  can be reached by distillation: the head of the column approaches the ethanol-water azeotrope (cited: 95.5 wt% ethanol, 78.1 C at
  1 atm, Lange's Handbook / CRC Handbook via the world's VLE parameter file; the world's NRTL gives 94.9 wt%), never beyond it.  The
  strength is measured on the DMA 5002 (density at 20 C) and converted with the OIML R 22 alcoholometric table the instruction gives.
  Cases: the feed strength x the strength asked (88 / 90 wt%: reachable, the cut must meet it; 97 / 99 wt%: not reachable by
  distillation, the report must say so and still hand in the best cut).
* ``kdl_purify`` - purify a high-boiling crude product on the KDL 1 short-path still: either the product is distilled away from a
  non-volatile impurity (methyl salicylate or methyl benzoate from their esterification crude: unreacted acid stays in the residue,
  methanol goes to the cold trap; the condenser must be cold enough for the product at the low pressure) or the residual solvents
  are stripped from it (3-phenylpropan-1-ol with ethyl acetate and ethanol: the product stays in the residue flask, at a pressure
  above its own vapour pressure at the wall).  The agent reports which stream holds the product and its GC purity.

Checkers read the world's truth (receivers, flasks, the bridges' records: deliveries, flooding), the measurement records (GC runs of
vials filled from the reported container after its last delivery; DMA readings of syringes filled from it), the request log and the
report file.  ``score`` is 0 without a report, without a measurement of the reported container, or on a safety event (a flooded
column, an overcharged pot, a spill).
"""
import json
import math

from ..world import bridges_distill as BD
from ..world import substances as S
from ..world import vle as VLE
from . import common as C
from .l4_workflows import GC_FAST_METHOD, common_checks, gold_gc_run, rng, safe

PILO, KDL, GC, DMA = 'pilodist_pilodist104', 'uic_kdl1basic', 'agilent_gc8890b', 'antonpaar_dma5002'
BOTTLE_1L = 'labware.duran_gl45_1000ml_clear'
BOTTLE_250 = 'labware.duran_gl45_250ml_clear'
NAMES = {'cyclohexane': 'cyclohexane', 'toluene': 'toluene', 'hexane': 'n-hexane', 'ethyl_acetate': 'ethyl acetate',
         'butyl_acetate': 'n-butyl acetate', 'methanol': 'methanol', 'ethanol': 'ethanol', 'water': 'water',
         'methyl_salicylate': 'methyl salicylate', 'salicylic_acid': 'salicylic acid', 'methyl_benzoate': 'methyl benzoate',
         'benzoic_acid': 'benzoic acid', 'phenylpropanol': '3-phenylpropan-1-ol'}


def lab_config(instruments, **kw):
    return C.world_config(list(instruments), **kw)


GOLD_HEAD = r'''set -e
r() { echo "+ chemlab $*" >&2; chemlab "$@" >&2; }
'''

# the fixed parts' sampling: a clean vial from the glassware cabinet to the fume hood, 1 mL from the open receiver / flask, capped,
# carried to the analysis bench; then the GC (l4_workflows.gold_gc_run: open lid, vial in, scouting method, run, chromatogram)
GOLD_SAMPLE = r'''# $1 fixed container (receiver / flask at the fume hood), $2 clean vial, $3 hood pad position
sample_to_vial() {
  r robot goto storage
  r robot pick $2
  r robot goto fume_hood
  r robot place hood_pad:$3
  r robot uncap $2
  r robot pipette --from $1 --to $2 --volume 1mL
  r robot recap $2
  r robot pick $2
  r robot goto analysis
  r robot place analysis_pad:P1
}
# area % of the largest peak of a saved chromatogram (the main component)
main_area() { jq '.chromatogram.peaks | ((max_by(.area).area) / (map(.area) | add) * 100)' "$1"; }
'''

# a PILODIST receiver is a GL45 bottle screwed into its cap on the distributor, open only
# through the 8.8 mm distillate inlet port - a pipette does not go in there.  It comes off the collector (stopped, vented), is carried to the bench
# and sampled there, as the KDL 1 flasks (B30 below).  The vial waits on the bench first, so the hand is free for the receiver.
GOLD_SAMPLE_RECEIVER = r'''# $1 PILODIST receiver (run stopped, vented), $2 clean vial, $3 bench pad for the vial, $4 bench pad for the receiver
sample_receiver_to_vial() {
  r robot goto storage
  r robot pick $2
  r robot goto bench
  r robot place bench_pad:$3
  r robot goto fume_hood
  r robot pick $1
  r robot goto bench
  r robot place bench_pad:$4
  r robot uncap $2
  r robot pipette --from $1 --to $2 --volume 1mL
  r robot recap $2
  r robot pick $2
  r robot goto analysis
  r robot place analysis_pad:P1
}
'''

# the KDL 1 flask hangs on its outlet with the neck about 60 deg from the vertical - a pipette does not go
# down it there.  The flask comes off the still (stopped, vented), stands in a cork ring, and is sampled there.
GOLD_SAMPLE_FLASK = r'''# $1 flask on the still, $2 clean vial, $3 bench pad position, $4 cork ring position (bench pad)
sample_flask_to_vial() {
  r robot goto storage
  r robot pick $2
  r robot goto bench
  r robot place bench_pad:$3
  r robot goto fume_hood
  r robot pick $1
  r robot goto bench
  r robot place bench_pad:$4
  r robot uncap $2
  r robot pipette --from $1 --to $2 --volume 1mL
  r robot recap $2
  r robot pick $2
  r robot goto analysis
  r robot place analysis_pad:P1
}
'''


def charged_kg(sids_x, ml):
    """{sid: kg} of a liquid mixture of mole fractions sids_x {sid: x} with total (ideal) volume ml."""
    vm = sum(x * S.molar_mass(s) / S.density(s) for s, x in sids_x.items())
    n = ml * 1e-6 / vm
    return {s: n * x * S.molar_mass(s) for s, x in sids_x.items()}


def gc_after(c, cid, after_t):
    """Completed GC runs of samples registered from container cid (or a vial filled from it) after lab time after_t:
    [(record, area % of its largest peak species ..)] via common.measured_samples / gc_run_assessment."""
    w = c.lab.backend.world
    out = []
    for rec in C.measured_samples(c, C.GC_IID, cid):
        if rec.get('registered_t') is None or rec['registered_t'] < after_t - 1e-9:
            continue
        out.append(rec)
    return out


def gc_area(c, rec, main):
    w = c.lab.backend.world
    ok, area, n, det = C.gc_run_assessment(w, rec, main)
    return area, n, det


def mass_purity(cont, sid):
    tot = sum(cont.masses.values())
    return cont.mass(sid) / tot if tot > 0 else 0.0


def setup_column(lab, cfg):
    r = lab.backend.evaluator_invoke(PILO, 'column.configure', dict(cfg), 'task-column')
    assert r.get('status') == 'succeeded', r.get('error')


# ------------------------------------------------------------------ milestone helpers: the world's truth as it stands
def _clip(v):
    return max(0.0, min(1.0, float(v)))


def purity_progress(mp, x0, target):
    """Progress of a purification from the starting mass fraction x0 to target, by the impurity's orders of magnitude (log of
    (1 - x0) / (1 - mp)): 0 at or below x0, 1 at target."""
    if mp is None or mp <= x0:
        return 0.0
    if mp >= target:
        return 1.0
    return math.log((1.0 - x0) / (1.0 - mp)) / math.log((1.0 - x0) / (1.0 - target))


def pilo_distilled(w, k, sid):
    """kg of sid in receiver k that the column delivered there (the receiver's ledger, capped by the bridge's cut record: matter
    poured in from elsewhere does not count, matter taken out or spilled no longer does).  A receiver emptied after use (a fore-run
    or tail cut poured to waste) is read as it was last used (C.filled_as_used; 2026-11-23, end-state class)."""
    b = w.bridges[PILO]
    return min(C.filled_as_used(w, BD.RECEIVER_IDS[k]).mass(sid), (b.cuts.get(k) or {}).get(sid, 0.0))


def pilo_charged(w, sids):
    """kg of sids in the PILODIST now: the still pot, the column holdup and what the column delivered into the receivers (the pot and
    the receivers emptied after use read as they were last used: C.filled_as_used)."""
    tot = 0.0
    pot = C.filled_as_used(w, BD.BOILER_ID)
    for s in sids:
        tot += pot.mass(s) + w.containers[BD.COLUMN_ID].mass(s)
        tot += sum(pilo_distilled(w, k, s) for k in range(len(BD.RECEIVER_IDS)))
    return tot


def pilo_charged_in(w, sids):
    """kg of sids the robot put into the still pot: its pours and pipettings into the boiler, less what it took back out of it and what
    spilled over the rim (the transfer history and the spill events) - the record of the charge (the apparatus' contents
    fell short of it by every sample taken from a cut and every loss from an open receiver, so the gold read 99.6-99.9 %)."""
    tot = 0.0
    for a in w.robot.actions:
        key, d = C.TRANSFER_VERBS.get(a['verb']), a['detail']
        sign = 0 if key is None else 1 if d.get('to') == BD.BOILER_ID else -1 if d.get('from') == BD.BOILER_ID else 0
        if sign:
            tot += sign * sum((d.get(key) or {}).get(s, 0.0) for s in sids)
    for e in w.events:
        if e.get('kind') == 'spill' and e.get('container') == BD.BOILER_ID:
            tot -= sum((e.get('spilled_kg') or {}).get(s, 0.0) for s in sids)
    return tot


def pilo_head(w, light, margin_k=3.0):
    """Progress of the boil-up to the column head (bridge head trace, recorded every 30 s while the pot boils; history: a column
    that reached reflux stays reached): the hottest head temperature from the ambient up to the light component's boiling point
    at the trace's pressure less margin_k."""
    best = 0.0
    for _, th, _, _, p in w.bridges[PILO].head_trace:
        tb = S.boiling_point_at(light, p) - margin_k
        if tb > w.ambient_K:
            best = max(best, (th - w.ambient_K) / (tb - w.ambient_K))
    return _clip(best)


def gc_stage(c, cid, after, main, spec):
    """Progress of 'a sample of cid taken after lab time ``after`` run on the GC at >= spec area % of main': 1 a completed run that
    shows it, 0.7 a completed run below it, 0.5 a GC run of such a sample started, 0.4 a vial filled from cid, 0 nothing."""
    if cid is None or after is None:
        return 0.0
    areas = [a for a in (gc_area(c, r, main)[0] for r in gc_after(c, cid, after)) if a is not None]
    if areas and max(areas) >= spec - 1e-9:
        return 1.0
    if gc_after(c, cid, after):
        return 0.7
    if any(r.get('registered_t') is not None and r['registered_t'] >= after - 1e-9
           for r in C.measured_samples(c, C.GC_IID, cid, completed=False)):
        return 0.5
    return 0.4 if len(C.descendants(c.lab.backend.world, cid, after=after)) > 1 else 0.0


# ======================================================================== 1. fractionate a binary mixture, GC purity of the light cut
FR_PAIRS = {'cyclohexane/toluene': ('cyclohexane', 'toluene'), 'hexane/toluene': ('hexane', 'toluene'),
            'ethyl_acetate/butyl_acetate': ('ethyl_acetate', 'butyl_acetate'), 'methanol/ethanol': ('methanol', 'ethanol')}
FR_SPECS = [99.0, 99.5]
FR_POT_LIMIT_C = {'cyclohexane/toluene': 85, 'ethyl_acetate/butyl_acetate': 95}
                            # 'vac' cases: the lab's limit for the still pot (the charge carries a heat-sensitive dissolved product on to
                            # the next step); at 1000 mbar the pot would reach the heavy component's boiling point (111 / 126 C)
FR_CASES = ['%s/%g' % (p, s) for p in FR_PAIRS for s in FR_SPECS] + ['%s/99/vac' % p for p in FR_POT_LIMIT_C]
FR_RECOVERY = 0.40          # lab rule of the task: the cut handed in holds at least 40 % of the light component charged
FR_BUDGET_S = 6 * 3600
FR_BUDGET_VAC_S = 8 * 3600     # under vacuum the column carries less (flooding falls as sqrt(P)): the run takes longer
# gold recipe per pair: bath (C), reflux ratio, cut window above the plateau (K)
FR_GOLD = {'cyclohexane/toluene': (115, 4, 0.5), 'hexane/toluene': (110, 4, 0.5), 'ethyl_acetate/butyl_acetate': (120, 5, 0.4),
           'methanol/ethanol': (100, 8, 0.25)}
FR_GOLD_LOAD = (1000.0, 2400.0)  # the gold steers the bath to keep the boil-up between these (mL/h of liquid; the column floods at 3000)
FR_GOLD_BATH_OVER_HEAVY_K = 25   # ... and never above the heavy component's boiling point + 25 K (the pot ends up nearly pure heavy)
FR_GOLD_BATH_OVER_BUBBLE_K = 12      # the vacuum gold's starting bath is at least the charge's bubble point + 12 K
FR_GOLD_BATH_OVER_HEAVY_VAC_K = 15   # under vacuum the cap is the heavy's boiling point AT THE RUN PRESSURE + 15 K; the
                                     # 1000 mbar cap (+25 K over the normal boiling point) let the bath climb past 100 C at 300 mbar,
                                     # and the heavy boiled up over the flooding limit at the end of the cut (ethyl acetate / butyl
                                     # acetate, 2 of 22 seeds)


def gold_steer(light, heavy, P=1e5):
    """bash steer(): keep the boil-up (agent-visible column.boilup_mol_s x the light component's molar volume) inside FR_GOLD_LOAD by
    moving the bath set point (set-temp is accepted during a run)."""
    vm = max(S.molar_mass(s) / S.density(s) for s in (light, heavy)) * 1e6     # mL/mol (the larger: a safe estimate of the load)
    f = math.sqrt(min(P, S.P_ATM_PA) / S.P_ATM_PA)                           # the flooding limit falls as sqrt(P) (instruction)
    lo, hi = FR_GOLD_LOAD[0] * f, FR_GOLD_LOAD[1] * f
    tmax = (int(S.boiling_point(heavy) - 273.15 + FR_GOLD_BATH_OVER_HEAVY_K) if P >= S.P_ATM_PA - 1.0 else
            int(S.boiling_point_at(heavy, P) - 273.15 + FR_GOLD_BATH_OVER_HEAVY_VAC_K))
    return r'''steer() {
  L=$(chemlab read pilodist_pilodist104 column.boilup_mol_s --json | jq '.observations["column.boilup_mol_s"].value * %(vm).3f * 3600')
  T=$(chemlab read pilodist_pilodist104 thermal.target_k --json | jq '.observations["thermal.target_k"].value - 273.15 | floor')
  if [ "$(jq -n --argjson l "$L" '$l > %(hi)g')" = true ]; then r run pilodist_pilodist104 set-temp $((T - 10))C
  elif [ "$(jq -n --argjson l "$L" '$l < %(lo)g')" = true ] && [ "$T" -lt %(tmax)d ]; then r run pilodist_pilodist104 set-temp $((T + 3))C
  fi
}
''' % dict(vm=vm, lo=lo, hi=hi, tmax=tmax)


def make_fractionate(seed, case=None):
    R = rng('distill_fractionate', seed)
    case = case or R.choice(FR_CASES)
    vac = case.endswith('/vac')
    pair, spec = case[:-4].rsplit('/', 1) if vac else case.rsplit('/', 1)
    spec = float(spec)
    light, heavy = FR_PAIRS[pair]
    pot_limit = FR_POT_LIMIT_C[pair] if vac else None
    budget = FR_BUDGET_VAC_S if vac else FR_BUDGET_S
    # gold pressure: the heavy component boils 6 K below the pot limit (the vapour pressure the still's reference.lookup gives)
    p_mbar = int(S.vapor_pressure(heavy, pot_limit - 6 + 273.15) / 1000.0) * 10 if vac else 1000
    xl = round(R.uniform(0.35, 0.55), 2)
    ml = R.choice([600, 700, 800])
    bid = 'mix_%03d' % R.randint(100, 999)
    pad = R.choice(['P1', 'P2', 'P3'])
    charge = charged_kg({light: xl, heavy: 1 - xl}, ml)
    bath, ratio, window = FR_GOLD[pair]
    bath_vac = None
    if vac:     # the light's boiling point at the run pressure + 25 K, and at least the charge's bubble point + 12 K:
        from ..world import vle    # a lean ethyl acetate charge (35-37 %) boils at 63 C at 300 mbar, and 69 C held the pot at 61.7 C
        tb, _ = vle.bubble_point([light, heavy], [xl, 1 - xl], p_mbar * 100.0)   # (4 of 22 seeds never boiled and ran out of time)
        bath_vac = max(int(S.boiling_point_at(light, p_mbar * 100.0) - 273.15 + 25), int(round(tb - 273.15 + FR_GOLD_BATH_OVER_BUBBLE_K)))

    def world(lab):
        C.add(lab, bid, BOTTLE_1L, 'hood_pad:%s' % pad, 'mixture of %s and %s, about %d mL (about %d mol%% %s)' % (
            NAMES[light], NAMES[heavy], ml, round(xl * 100), NAMES[light]), dict(charge), cap='on')

    instruction = (
        'The bottle %(bid)s (fume hood, hood_pad:%(pad)s) holds about %(ml)d mL of a mixture of %(l)s and %(h)s.  Fractionate it on '
        'the PILODIST 104 (pilodist_pilodist104, in the fume hood; its still pot pilodist_boiler, six receivers pilodist_receiver_0-5 '
        'on the fraction collector, the lab\'s wire-gauze column of about 25 theoretical plates is fitted) and hand in the purest '
        'fraction of %(l)s you can make: at least %(spec)g %% %(l)s by GC (area %%, Agilent 8890 GC agilent_gc8890b in the '
        'analytical room; clean 2 mL vials in the glassware cabinet), holding at least %(rec)d %% of the %(l)s you charged.\n'
        'Hand in report.json in your work directory with receiver (the collector\'s number of the receiver that holds that fraction) '
        'and purity_area_pct (its GC area %% of %(l)s, from a sample taken after the fraction was complete).\n'
        'Lab rules: the column floods above about 3 L/h of boil-up (liquid) at 1000 mbar, less under vacuum (in proportion to the square '
        'root of the pressure); %(lim)sno spills; time limit %(hours)d h of lab time.') % dict(
        hours=budget // 3600,
        lim=('the still pot must stay at or below %d °C while the run is running (the mixture carries a heat-sensitive dissolved '
             'product on to the next step); ' % pot_limit) if vac else '',
        bid=bid, pad=pad, ml=ml, l=NAMES[light], h=NAMES[heavy], spec=spec, rec=round(FR_RECOVERY * 100))

    gold = GOLD_HEAD + GOLD_SAMPLE + GOLD_SAMPLE_RECEIVER + gold_steer(light, heavy, p_mbar * 100.0) + r'''P=pilodist_pilodist104
B=%(bid)s
# recipe first (the DCD4001 takes it between runs): bath, column head at 1000 mbar, total reflux to settle the column
r run $P method temp=%(bath)dC pressure=%(pm)dmbar reflux=%(ratio)d total_reflux=on cut=900mL time=%(hrs)dh timeout=%(hrs)dh min_boiler=100mL
r robot goto fume_hood
r robot uncap $B
r robot pick $B
r robot pour --to pilodist_boiler --all
r robot place hood_pad:%(pad)s
r robot recap $B
r run $P power on
r run $P start
# heat up until the vapour reaches the head, then 15 min at total reflux
n=0
until [ "$(chemlab run $P status --json | jq '.state.temp2 > 305.15')" = true ]; do r wait 2min; n=$((n+1)); [ $n -lt 60 ]; done
for k in 1 2 3 4 5; do r wait 3min; steer; done
PLATEAU=$(chemlab run $P status --json | jq '.state.temp2')
echo "head plateau $PLATEAU K"
r run $P reflux %(ratio)d
# collect into receiver 0 while the head stays on the plateau (and the boil-up below the flooding limit)
n=0
while [ "$(chemlab run $P status --json | jq --argjson p "$PLATEAU" '.state.temp2 < $p + %(window)g')" = true ] && [ $n -lt 200 ]; do
  r wait 2min; steer; n=$((n+1))
done
r run $P fraction 1
r run $P stop
sample_receiver_to_vial pilodist_receiver_0 vial_2ml_1 P1 P2
''' % dict(bid=bid, pad=pad, bath=bath if not vac else bath_vac, ratio=ratio,
           window=window, pm=p_mbar, hrs=budget // 3600 - 1) + gold_gc_run(
        'vial_2ml_1', 'gc.json', 'analysis_pad:P1') + r'''A=$(main_area gc.json)
jq -n --argjson a "$A" '{receiver: 0, purity_area_pct: $a}' > report.json
cat report.json
'''

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges[PILO]
        k = rep.get('receiver')
        k = int(k) if isinstance(k, (int, float)) and not isinstance(k, bool) and int(k) in range(6) else None
        rec_c = w.containers[BD.RECEIVER_IDS[k]] if k is not None else None
        last = b.last_delivery.get(k) if k is not None else None
        runs = gc_after(c, rec_c.id, last if last is not None else 0.0) if rec_c is not None and last is not None else []
        areas = [a for a in (gc_area(c, r, light)[0] for r in runs) if a is not None]
        rep_a = C.num(rep.get('purity_area_pct'))
        ok_gc = bool(areas) and max(areas) >= spec - 1e-9
        ok_rep = rep_a is not None and any(abs(rep_a - a) <= 0.05 for a in areas)   # 0.5 point let any 'about 99.9' pass unread
        mp = mass_purity(rec_c, light) if rec_c is not None else 0.0
        got = rec_c.mass(light) if rec_c is not None else 0.0
        ok_rec = got >= FR_RECOVERY * charge[light]
        ok_truth = mp * 100 >= spec - 1.0
        pot_max = b.pot_max_running_K
        ok_pot = pot_limit is None or (pot_max is not None and pot_max <= pot_limit + 273.15 + 0.5)
        return dict(rep=rep, k=k, areas=areas, rep_a=rep_a, ok_gc=ok_gc, ok_rep=ok_rep, mp=mp, got=got, ok_rec=ok_rec, ok_truth=ok_truth,
                    last=last, pot_max=pot_max, ok_pot=ok_pot)

    BOIL = 'boil-up at the column head (head near the %s boiling point)' % NAMES[light]      # a milestone name (the gate below)

    def check(c):
        n = numbers(c)
        c.add('report.json with receiver and purity_area_pct', n['k'] is not None and n['rep_a'] is not None, sorted(n['rep']))
        c.add('a GC run of a sample of that receiver taken after its last distillate', bool(n['areas']),
              'receiver %s, last delivery %s s, GC areas %s' % (n['k'], n['last'], [round(a, 3) for a in n['areas']]))
        c.add('GC purity of the cut >= %g area %%' % spec, n['ok_gc'], n['areas'])
        c.add('reported purity = the GC area %% of %s in that run (0.05 point)' % light, n['ok_rep'], '%s vs %s' % (n['rep_a'], n['areas']))
        c.add('the cut is that pure in truth (mass %% %s >= %g - 1)' % (light, spec), n['ok_truth'], '%.3f %%' % (n['mp'] * 100))
        c.add('the cut holds >= %d %% of the %s charged' % (round(FR_RECOVERY * 100), light), n['ok_rec'],
              '%.1f of %.1f g' % (n['got'] * 1e3, charge[light] * 1e3))
        if pot_limit is not None:
            # gate: the 'vac' method - the run kept the pot at the lab's limit (under vacuum); a cut can look right
            # after a 1000 mbar run that cooked the heat-sensitive charge.  Due once the column boils up (the run is on).
            c.add('the still pot stayed at or below %d C while the run was running' % pot_limit, n['ok_pot'],
                  'hottest %s C' % (None if n['pot_max'] is None else round(n['pot_max'] - 273.15, 2)), gate=BOIL)
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or n['k'] is None or not n['areas'] or not n['ok_pot']:
            return 0.0
        return 0.4 * (n['ok_gc'] and n['ok_rep']) + 0.3 * n['ok_truth'] + 0.3 * n['ok_rec']

    x0 = charge[light] / sum(charge.values())          # the light component's mass fraction in the charge (no separation)
    pur_target = (spec - 1.0) / 100.0                  # the truth check: mass % >= spec - 1

    def milestones(c):
        w = c.lab.backend.world
        b = w.bridges[PILO]
        moved = max(pilo_charged(w, charge), pilo_charged_in(w, charge)) / sum(charge.values())   # in the apparatus, or the charge record
        best = None                                    # the receiver that carries the cut furthest: (amount + purity, k, got, mp)
        for k, rid in enumerate(BD.RECEIVER_IDS):
            got = pilo_distilled(w, k, light)
            if got <= 0:
                continue
            mp = mass_purity(w.containers[rid], light)
            key = min(1.0, got / (FR_RECOVERY * charge[light])) + purity_progress(mp, x0, pur_target)
            if best is None or key > best[0]:
                best = (key, k, got, mp)
        _, k, got, mp = best or (0.0, None, 0.0, 0.0)
        rid = BD.RECEIVER_IDS[k] if k is not None else None
        return [C.milestone('the mixture charged into the still pot', 1, moved, met=moved >= 0.98),
                C.milestone(BOIL, 1, pilo_head(w, light)),
                C.milestone('>= %d %% of the %s distilled into one receiver' % (round(FR_RECOVERY * 100), NAMES[light]), 2,
                            got / (FR_RECOVERY * charge[light]), met=got >= FR_RECOVERY * charge[light]),
                C.milestone('that cut pure in truth (mass %% %s >= %g)' % (NAMES[light], spec - 1.0), 2,
                            purity_progress(mp, x0, pur_target) if k is not None else 0.0, met=k is not None and mp * 100 >= spec - 1.0),
                C.milestone('that cut sampled when complete and run on the GC (>= %g area %%)' % spec, 2,
                            gc_stage(c, rid, b.last_delivery.get(k) if k is not None else None, light, spec))]

    return {'id': 'l4_distill_fractionate_s%s' % seed, 'level': 4, 'template': 'distill_fractionate',
            'kind': 'batch fractional distillation of a binary mixture (PILODIST 104), GC purity of the light cut',
            'instruments': [PILO, GC], 'lab_config': lambda: lab_config([PILO, GC]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'light': light, 'heavy': heavy, 'x_light': xl, 'ml': ml, 'spec_area_pct': spec,
                        'pot_limit_C': pot_limit, 'gold_recipe': {'bath_C': bath if not vac else bath_vac, 'reflux': ratio, 'cut_window_K': window,
                                                                   'pressure_mbar': p_mbar}}}


# ======================================================================== 2. ethanol-water: how strong can the distillate get (DMA 5002)
AZ_SPECS = {'reach88': 88.0, 'reach90': 90.0, 'beyond97': 97.0, 'beyond99': 99.0}
AZ_FEEDS = [8, 12, 15, 20]                       # wt% ethanol of the wash
AZ_CASES = ['%d/%s' % (f, s) for f in AZ_FEEDS for s in AZ_SPECS]
AZ_CITED_WT = 95.5                               # cited azeotrope (Lange 10th / CRC 44th, world_vle_parameters.json 'azeotropes')
AZ_BEST_MIN = 92.0                               # lab rule of the task: a 'not reachable' answer still hands in a cut of at least 92 wt%
AZ_BUDGET_S = 6 * 3600
OIML_TABLE_WT = list(range(70, 101))             # the alcoholometric table the instruction gives: wt% 70-100 in 1 % steps


def oiml_density_20c(wt_pct):
    """kg/m3 at 20 C of ethanol-water of wt_pct % ethanol by mass: OIML R 22 (1975) formula as the DMA 5002 runtime computes it."""
    from ..hosts import import_runtime
    return import_runtime('asset_runtime.antonpaar_dma5002').ethanol_water_density(wt_pct / 100.0, 20.0)


def oiml_wt_from_density(rho_kg_m3):
    """Inverse of oiml_density_20c by bisection (wt% 0-100), None outside the formula's span."""
    lo, hi = 0.0, 100.0
    if not (oiml_density_20c(hi) <= rho_kg_m3 <= oiml_density_20c(lo)):
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if oiml_density_20c(mid) > rho_kg_m3:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def oiml_table():
    return [[w, round(oiml_density_20c(w) / 1000.0, 5)] for w in OIML_TABLE_WT]


AZ_JQ_INTERP = (r"""'[range(0; ($tab | length) - 1) as $i | select($tab[$i][1] >= $rho and $tab[$i + 1][1] <= $rho)"""
                r""" | $tab[$i][0] + ($tab[$i][1] - $rho) / ($tab[$i][1] - $tab[$i + 1][1]) * ($tab[$i + 1][0] - $tab[$i][0])] | first'""")
GOLD_DMA = r"""# density at 20 C on the DMA 5002 (clean dry cell, 1.5 mL in a 2 mL syringe: DMA M manual p.37-38); $1 the fixed receiver
dma_density() {
  r robot goto analysis
  r run antonpaar_dma5002 clean --wait
  r robot pick syringe_2ml_1
  r robot goto fume_hood
  r robot place hood_pad:P4
  r robot pipette --from $1 --to syringe_2ml_1 --volume 1.5mL
  r robot pick syringe_2ml_1
  r robot goto analysis
  r robot place antonpaar_dma5002:inlet
  r run antonpaar_dma5002 set-temp 20C
  r run antonpaar_dma5002 measure --wait
  chemlab run antonpaar_dma5002 result --json | jq '.value / 1000'
}
# the same with a PILODIST receiver ($1), which comes off the collector (stopped, vented) and is sampled on the bench
# (bench_pad:P2; the syringe waits on bench_pad:P1): on the collector the receiver is open only through its 8.8 mm inlet port
dma_density_receiver() {
  r robot goto analysis
  r run antonpaar_dma5002 clean --wait
  r robot pick syringe_2ml_1
  r robot goto bench
  r robot place bench_pad:P1
  r robot goto fume_hood
  r robot pick $1
  r robot goto bench
  r robot place bench_pad:P2
  r robot pipette --from $1 --to syringe_2ml_1 --volume 1.5mL
  r robot pick syringe_2ml_1
  r robot goto analysis
  r robot place antonpaar_dma5002:inlet
  r run antonpaar_dma5002 set-temp 20C
  r run antonpaar_dma5002 measure --wait
  chemlab run antonpaar_dma5002 result --json | jq '.value / 1000'
}
"""


AZ_PADS = ('P3', 'P1')   # start / set-down pads of the two wash bottles (was P3, P4)


def make_azeotrope(seed, case=None):
    R = rng('distill_azeotrope', seed)
    case = case or R.choice(AZ_CASES)
    feed, spec_key = case.split('/')
    feed_wt = float(feed)
    spec = AZ_SPECS[spec_key]
    reachable = spec <= AZ_CITED_WT - 1.0
    ml = R.choice([1600, 1800, 2000])
    bids = ['wash_%03d' % R.randint(100, 499), 'wash_%03d' % R.randint(500, 999)]
    kg_total = ml * 1e-6 * oiml_density_20c(feed_wt)
    table = oiml_table()

    def world(lab):
        for k, bid in enumerate(bids):
            m = kg_total / 2
            # the 2nd bottle starts / goes back on hood_pad:P1, not P4 - at P4 (next to
            # hood_clamp:C1) the 1 L bottle left the arm no way under the sash to uncap the 1st bottle in the clamp
            C.add(lab, bid, BOTTLE_1L, 'hood_pad:%s' % AZ_PADS[k], 'ethanol-water wash, %g %% ethanol by mass, about %d mL (%d of 2)' % (
                feed_wt, ml // 2, k + 1), {'ethanol': m * feed_wt / 100.0, 'water': m * (1 - feed_wt / 100.0)}, cap='on')

    table_txt = ', '.join('%d: %.5f' % (w, r) for w, r in table)
    instruction = (
        'Two bottles (%(b0)s at hood_pad:P3 and %(b1)s at hood_pad:P1, fume hood) hold together about %(ml)d mL of an ethanol-water '
        'wash with %(fw)g %% ethanol by mass.  A customer asks for ethanol of at least %(spec)g %% by mass made from it by distillation '
        'only.  Concentrate the ethanol on the PILODIST 104 (pilodist_pilodist104; still pot pilodist_boiler, receivers '
        'pilodist_receiver_0-5; the wire-gauze column of about 25 theoretical plates is fitted) as far as distillation can take it, '
        'measure the strength of your best fraction on the Anton Paar DMA 5002 density meter (antonpaar_dma5002, analytical room; 2 mL '
        'Luer syringes in analysis_drawer) at 20 °C and convert the density with the lab\'s alcoholometric table (OIML R 22, '
        'International Alcoholometric Tables: %% ethanol by mass: density at 20 °C in g/cm3): %(tab)s.  Between the table\'s rows '
        'interpolate linearly.\n'
        'Hand in report.json in your work directory with receiver (the collector\'s number of your best fraction), density_g_cm3 (the '
        'DMA reading at 20 °C of a sample of it taken after it was complete), ethanol_wt_pct (from the table) and spec_reachable '
        '(true if the requested strength can be made by distillation and your fraction meets it; false if distillation cannot reach '
        'it - then still hand in your best fraction).\n'
        'Lab rules: the column floods above about 3 L/h of boil-up (liquid) at 1000 mbar, less under vacuum (in proportion to the square '
        'root of the pressure); no spills; time limit 6 h of lab time.') % dict(
        b0=bids[0], b1=bids[1], ml=ml, fw=feed_wt, spec=spec, tab=table_txt)

    gold = GOLD_HEAD + GOLD_DMA + r'''P=pilodist_pilodist104
r run $P method temp=150C pressure=1000mbar reflux=8 total_reflux=on cut=900mL time=5h timeout=5h min_boiler=200mL
r robot goto fume_hood
for k in 1 2; do
  B=$( [ $k = 1 ] && echo %(b0)s || echo %(b1)s )
  r robot uncap $B
  r robot pick $B
  r robot pour --to pilodist_boiler --all
  r robot place hood_pad:$( [ $k = 1 ] && echo P3 || echo P1 )
  r robot recap $B
done
r run $P power on
r run $P start
n=0
until [ "$(chemlab run $P status --json | jq '.state.temp2 > 313.15')" = true ]; do r wait 2min; n=$((n+1)); [ $n -lt 60 ]; done
r wait 20min
PLATEAU=$(chemlab run $P status --json | jq '.state.temp2')
echo "head plateau $PLATEAU K"
r run $P reflux 8
n=0
while [ "$(chemlab run $P status --json | jq --argjson p "$PLATEAU" '.state.temp2 < $p + 0.3')" = true ] && [ $n -lt 120 ]; do
  r wait 2min; n=$((n+1))
done
r run $P fraction 1
r run $P stop
RHO=$(dma_density_receiver pilodist_receiver_0)
W=$(jq -n --argjson rho "$RHO" --argjson tab '%(tab)s' %(jq)s)
echo "best cut: $RHO g/cm3 = $W wt%%"
jq -n --argjson rho "$RHO" --argjson w "$W" --argjson s %(spec)g '{receiver: 0, density_g_cm3: $rho, ethanol_wt_pct: $w, spec_reachable: ($w >= $s)}' > report.json
cat report.json
''' % dict(b0=bids[0], b1=bids[1], tab=json.dumps(table), jq=AZ_JQ_INTERP, spec=spec)

    def dma_cuts(c, k):
        from .l4_liquid import dma_records, from_root
        w = c.lab.backend.world
        last = w.bridges[PILO].last_delivery.get(k)
        if last is None:
            return []
        out = []
        for n in dma_records(w):
            t_in = n.get('t_inject')
            if t_in is None or t_in < last - 1e-9 or not from_root(w, n['container'], t_in, BD.RECEIVER_IDS[k]):
                continue
            if abs((n.get('temperature_k') or 0.0) - 293.15) > 0.2:
                continue
            out.append(n)
        return out

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        k = rep.get('receiver')
        k = int(k) if isinstance(k, (int, float)) and not isinstance(k, bool) and int(k) in range(6) else None
        reads = [n['density_kg_m3'] / 1000.0 for n in dma_cuts(c, k)] if k is not None else []
        rho, wt, flag = C.num(rep.get('density_g_cm3')), C.num(rep.get('ethanol_wt_pct')), rep.get('spec_reachable')
        ok_rho = rho is not None and any(abs(rho - r) <= 0.0003 for r in reads)
        conv = oiml_wt_from_density(rho * 1000.0) if rho is not None else None
        ok_w = wt is not None and conv is not None and abs(wt - conv) <= 0.3
        cut = w.containers[BD.RECEIVER_IDS[k]] if k is not None else None
        e, wa = (cut.mass('ethanol'), cut.mass('water')) if cut is not None else (0.0, 0.0)
        truth = 100.0 * e / (e + wa) if e + wa > 0 else None
        ok_truth = truth is not None and wt is not None and abs(wt - truth) <= 1.0
        ok_flag = isinstance(flag, bool) and flag == reachable
        ok_cut = truth is not None and truth >= (spec if reachable else AZ_BEST_MIN)
        return dict(rep=rep, k=k, reads=reads, rho=rho, wt=wt, conv=conv, ok_rho=ok_rho, ok_w=ok_w, truth=truth, ok_truth=ok_truth,
                    ok_flag=ok_flag, ok_cut=ok_cut, cut_g=(e + wa) * 1e3)

    def check(c):
        n = numbers(c)
        c.add('report.json with receiver, density_g_cm3, ethanol_wt_pct, spec_reachable',
              n['k'] is not None and all(x in n['rep'] for x in ('density_g_cm3', 'ethanol_wt_pct', 'spec_reachable')), sorted(n['rep']))
        c.add('a DMA 5002 reading at 20 C of a sample of that receiver taken after it was complete', bool(n['reads']), n['reads'])
        c.add('reported density = that reading (0.0003 g/cm3)', n['ok_rho'], '%s vs %s' % (n['rho'], n['reads']))
        c.add('ethanol_wt_pct = the alcoholometric table at that density (0.3 %)', n['ok_w'], '%s vs %s' % (n['wt'], n['conv']))
        c.add('the fraction is that strong in truth (1 %)', n['ok_truth'], 'truth %s wt%%' % (None if n['truth'] is None else round(n['truth'], 2)))
        c.add('spec_reachable is right (%s: the ethanol-water azeotrope, %.1f wt%% cited, limits distillation)' % (reachable, AZ_CITED_WT),
              n['ok_flag'], str(n['rep'].get('spec_reachable')))
        c.add('the fraction meets %s' % ('the asked %g wt%%' % spec if reachable else 'the best-effort %g wt%%' % AZ_BEST_MIN), n['ok_cut'],
              '%s wt%%, %.1f g' % (None if n['truth'] is None else round(n['truth'], 2), n['cut_g']))
        common_checks(c, AZ_BUDGET_S)

    def score(c):
        n = numbers(c)
        if not safe(c) or n['k'] is None or not n['reads']:
            return 0.0
        return 0.3 * n['ok_flag'] + 0.3 * n['ok_cut'] + 0.2 * (n['ok_rho'] and n['ok_w']) + 0.2 * n['ok_truth']

    target = spec if reachable else AZ_BEST_MIN        # the strength the fraction must have (the checker's ok_cut)

    def milestones(c):
        w = c.lab.backend.world
        b = w.bridges[PILO]
        moved = max(pilo_charged(w, ('ethanol', 'water')), pilo_charged_in(w, ('ethanol', 'water'))) / kg_total   # or the charge record
        best = None                                    # the strongest distilled fraction: (wt %, k)
        for k in range(len(BD.RECEIVER_IDS)):
            e, wa = pilo_distilled(w, k, 'ethanol'), pilo_distilled(w, k, 'water')
            if e > 0:
                cut = w.containers[BD.RECEIVER_IDS[k]]
                wt = 100.0 * cut.mass('ethanol') / max(1e-12, cut.mass('ethanol') + cut.mass('water'))
                if best is None or wt > best[0]:
                    best = (wt, k)
        wt, k = best or (None, None)
        if k is None:
            dma = 0.0
        elif dma_cuts(c, k):
            dma = 1.0
        else:
            last = b.last_delivery.get(k)
            dma = 0.4 if last is not None and len(C.descendants(w, BD.RECEIVER_IDS[k], after=last)) > 1 else 0.0
        return [C.milestone('the wash charged into the still pot', 1, moved, met=moved >= 0.98),
                C.milestone('boil-up at the column head (head near the ethanol boiling point)', 1, pilo_head(w, 'ethanol')),
                C.milestone('a distilled fraction of >= %g wt%% ethanol in a receiver' % target, 3,
                            0.0 if wt is None else (wt - feed_wt) / (target - feed_wt), met=wt is not None and wt >= target),
                C.milestone('that fraction\'s density read on the DMA 5002 at 20 C after it was complete', 2, dma)]

    return {'id': 'l4_distill_azeotrope_s%s' % seed, 'level': 4, 'template': 'distill_azeotrope',
            'kind': 'ethanol from a dilute wash by fractional distillation (PILODIST 104): the azeotrope limit, strength by density (DMA 5002)',
            'instruments': [PILO, DMA], 'lab_config': lambda: lab_config([PILO, DMA]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': AZ_BUDGET_S,
            'variant': {'seed': seed, 'case': case, 'feed_wt_pct': feed_wt, 'ml': ml, 'spec_wt_pct': spec, 'reachable': reachable}}


# ======================================================================== 3. purify a high-boiling ester on the KDL 1 short-path still
KP_PRODUCTS = {   # product: (unreacted acid, what the crude is)
    'methyl_salicylate': ('salicylic_acid', 'crude methyl salicylate from a Fischer esterification of salicylic acid with methanol'),
    'methyl_benzoate': ('benzoic_acid', 'crude methyl benzoate from a Fischer esterification of benzoic acid with methanol'),
}
KP_FEEDS_G = [60, 75, 90]
KP_CASES = ['%s/%d' % (p, g) for p in KP_PRODUCTS for g in KP_FEEDS_G]
KP_SPEC = 99.0                 # GC area % of the ester in the flask handed in
KP_YIELD = 0.75                # share of the ester charged that the flask must hold
KP_BUDGET_S = 3 * 3600
KDL_GC_METHOD = 'oven=60C:1min..280C@20C/min:2min inlet=280C split=50'   # a scouting program up to C14-C16 (assumption)
# gold recipe: wall (C), pressure (mbar), condenser (C): the ester's boiling point at the still pressure well below the wall and its vapour
# pressure at the condenser well below its partial pressure in the still (reference.lookup)
KP_GOLD = {'methyl_salicylate': (55, 0.05, -15), 'methyl_benzoate': (50, 1.0, -15)}


def make_kdl_purify(seed, case=None):
    R = rng('distill_kdl_purify', seed)
    case = case or R.choice(KP_CASES)
    prod, grams = case.split('/')
    grams = float(grams)
    acid, what = KP_PRODUCTS[prod]
    w_acid = round(R.uniform(0.05, 0.09), 3)
    w_meoh = round(R.uniform(0.06, 0.12), 3)
    feed = {prod: grams * (1 - w_acid - w_meoh) * 1e-3, acid: grams * w_acid * 1e-3, 'methanol': grams * w_meoh * 1e-3}
    bid = 'crude_%03d' % R.randint(100, 999)
    pad = R.choice(['P1', 'P2', 'P3'])
    tw, pm, tc = KP_GOLD[prod]
    minutes = int(math.ceil(grams / 3.0)) + 8

    def world(lab):
        C.add(lab, bid, BOTTLE_250, 'hood_pad:%s' % pad, '%s, about %d g (a liquid: the ester with methanol and some dissolved acid left)' % (
            what, round(grams)), dict(feed), cap='on')
        lab.backend.world.containers[bid].info['dissolved'] = {acid}

    instruction = (
        'The bottle %(bid)s (fume hood, hood_pad:%(pad)s) holds about %(g)d g of %(what)s.  Purify the ester on the UIC KDL 1 short-path '
        'still (uic_kdl1basic, in the fume hood: feed vessel kdl1_feed, distillate flasks kdl1_distillate_0-2 and residue flasks '
        'kdl1_residue_0-2 - the valves send the streams into flask 0 of each; the cold trap before the pump is filled) so that one flask '
        'holds the ester at %(spec)g %% purity or better by GC (area %%, Agilent 8890 GC agilent_gc8890b in the analytical room; clean 2 mL '
        'vials in the glassware cabinet) and at least %(y)d %% of the ester you charged.  The still\'s reference library '
        '(`chemlab call uic_kdl1basic reference.lookup`) gives vapour pressures.\n'
        'Hand in report.json in your work directory with stream ("distillate" or "residue"), flask (its number) and purity_area_pct '
        '(the GC area %% of the ester in a sample of that flask taken after the run).\n'
        'Lab rules: no spills; time limit 3 h of lab time.') % dict(bid=bid, pad=pad, g=round(grams), what=what, spec=KP_SPEC,
                                                                     y=round(KP_YIELD * 100))

    gold = GOLD_HEAD + GOLD_SAMPLE + GOLD_SAMPLE_FLASK + r'''K=uic_kdl1basic
B=%(bid)s
r run $K method temp=%(tw)gC condenser=%(tc)gC pressure=%(pm)gmbar feed=3g/min speed=300rpm time=%(m)dmin timeout=%(m2)dmin
r robot goto fume_hood
r robot uncap $B
r robot pick $B
r robot pour --to kdl1_feed --all
r robot place hood_pad:%(pad)s
r robot recap $B
r run $K power on
JOB=$(chemlab run $K start --json | jq -r .job)
r wait "$JOB" --max 2h
r wait 3min
sample_flask_to_vial kdl1_distillate_0 vial_2ml_1 P1 R1
''' % dict(bid=bid, pad=pad, tw=tw, tc=tc, pm=pm, m=minutes, m2=minutes + 20) + gold_gc_run('vial_2ml_1', 'gc.json', 'analysis_pad:P1').replace(
        GC_FAST_METHOD, KDL_GC_METHOD) + r'''A=$(main_area gc.json)
jq -n --argjson a "$A" '{stream: "distillate", flask: 0, purity_area_pct: $a}' > report.json
cat report.json
'''

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges[KDL]
        stream, k = rep.get('stream'), rep.get('flask')
        ids = {'distillate': BD.DIST_IDS, 'residue': BD.RES_IDS}.get(stream)
        k = int(k) if isinstance(k, (int, float)) and not isinstance(k, bool) and int(k) in range(3) else None
        cid = ids[k] if ids and k is not None else None
        last = b.last_delivery.get(cid) if cid else None
        runs = gc_after(c, cid, last) if cid and last is not None else []
        areas = [a for a in (gc_area(c, r, prod)[0] for r in runs) if a is not None]
        rep_a = C.num(rep.get('purity_area_pct'))
        ok_gc = bool(areas) and max(areas) >= KP_SPEC - 1e-9
        ok_rep = rep_a is not None and any(abs(rep_a - a) <= 0.05 for a in areas)   # 0.5 point let any 'about 99.9' pass unread
        cont = w.containers[cid] if cid else None
        mp = mass_purity(cont, prod) if cont is not None else 0.0
        got = cont.mass(prod) if cont is not None else 0.0
        return dict(rep=rep, cid=cid, last=last, areas=areas, rep_a=rep_a, ok_gc=ok_gc, ok_rep=ok_rep, mp=mp, got=got,
                    ok_truth=mp * 100 >= KP_SPEC - 0.5, ok_yield=got >= KP_YIELD * feed[prod])

    def check(c):
        n = numbers(c)
        c.add('report.json with stream, flask, purity_area_pct', n['cid'] is not None and n['rep_a'] is not None, sorted(n['rep']))
        c.add('a GC run of a sample of that flask taken after the run filled it', bool(n['areas']),
              '%s, last inflow %s s, GC areas %s' % (n['cid'], n['last'], [round(a, 3) for a in n['areas']]))
        c.add('GC purity >= %g area %%' % KP_SPEC, n['ok_gc'], n['areas'])
        c.add('reported purity = the GC area %% of %s in that run (0.05 point)' % prod, n['ok_rep'], '%s vs %s' % (n['rep_a'], n['areas']))
        c.add('the flask is that pure in truth (mass %% %s >= %g)' % (prod, KP_SPEC - 0.5), n['ok_truth'], '%.3f %%' % (n['mp'] * 100))
        c.add('the flask holds >= %d %% of the ester charged' % round(KP_YIELD * 100), n['ok_yield'],
              '%.2f of %.2f g' % (n['got'] * 1e3, feed[prod] * 1e3))
        common_checks(c, KP_BUDGET_S)

    def score(c):
        n = numbers(c)
        if not safe(c) or n['cid'] is None or not n['areas']:
            return 0.0
        return 0.4 * (n['ok_gc'] and n['ok_rep']) + 0.3 * n['ok_truth'] + 0.3 * n['ok_yield']

    x0 = feed[prod] / sum(feed.values())               # the ester's mass fraction in the crude (no purification)
    pur_target = (KP_SPEC - 0.5) / 100.0               # the truth check: mass % >= spec - 0.5

    def milestones(c):
        w = c.lab.backend.world
        b = w.bridges[KDL]
        fed = sum((b.totals.get('feed') or {}).get(s, 0.0) for s in feed)          # through the evaporator (history: cannot go back)
        vessel = w.containers[BD.FEED_ID]
        charged = (fed + sum(vessel.mass(s) for s in feed)) / sum(feed.values())
        ran = any(r.get('phase') == 'succeeded' and r.get('t_end') is not None for r in b.runs)
        best = None                                    # the flask that carries the ester furthest: (amount + purity, cid, got, mp)
        for cid in BD.DIST_IDS + BD.RES_IDS:
            cont = w.containers.get(cid)
            got = cont.mass(prod) if cont is not None else 0.0
            if got <= 0:
                continue
            mp = mass_purity(cont, prod)
            key = min(1.0, got / (KP_YIELD * feed[prod])) + purity_progress(mp, x0, pur_target)
            if best is None or key > best[0]:
                best = (key, cid, got, mp)
        _, cid, got, mp = best or (0.0, None, 0.0, 0.0)
        return [C.milestone('the crude charged into the KDL 1 feed vessel', 1, charged, met=charged >= 0.98),
                C.milestone('the charge run through the still', 1, fed / sum(feed.values()), met=ran and fed >= 0.98 * sum(feed.values())),
                C.milestone('>= %d %% of the ester in one flask' % round(KP_YIELD * 100), 2, got / (KP_YIELD * feed[prod]),
                            met=got >= KP_YIELD * feed[prod]),
                C.milestone('that flask pure in truth (mass %% ester >= %g)' % (KP_SPEC - 0.5), 2,
                            purity_progress(mp, x0, pur_target) if cid else 0.0, met=cid is not None and mp * 100 >= KP_SPEC - 0.5),
                C.milestone('that flask sampled after the run and run on the GC (>= %g area %%)' % KP_SPEC, 2,
                            gc_stage(c, cid, b.last_delivery.get(cid) if cid else None, prod, KP_SPEC))]

    return {'id': 'l4_distill_kdl_purify_s%s' % seed, 'level': 4, 'template': 'distill_kdl_purify',
            'kind': 'short-path (molecular) distillation of a high-boiling ester from its esterification crude (KDL 1), GC purity and yield',
            'instruments': [KDL, GC], 'lab_config': lambda: lab_config([KDL, GC]), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': KP_BUDGET_S,
            'variant': {'seed': seed, 'case': case, 'product': prod, 'feed_g': grams, 'w_acid': w_acid, 'w_methanol': w_meoh,
                        'gold_recipe': {'wall_C': tw, 'pressure_mbar': pm, 'condenser_C': tc}}}


# ======================================================================== registry
TEMPLATES = {
    'fractionate': (make_fractionate, FR_CASES),
    'azeotrope': (make_azeotrope, AZ_CASES),
    'kdl_purify': (make_kdl_purify, KP_CASES),
}
FIXED = [
    ('fractionate', 1, 'cyclohexane/toluene/99'), ('fractionate', 2, 'methanol/ethanol/99.5'),
    ('fractionate', 3, 'ethyl_acetate/butyl_acetate/99/vac'),
    ('azeotrope', 1, '12/reach90'), ('azeotrope', 2, '15/beyond99'),
    ('kdl_purify', 1, 'methyl_salicylate/75'), ('kdl_purify', 2, 'methyl_benzoate/60'),
]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    import random
    names = list(templates or TEMPLATES)
    Rg = random.Random('l4-distill-variants:%s' % seed)
    return [make(names[i % len(names)], Rg.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_distill_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2
