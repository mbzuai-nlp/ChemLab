"""Level 4: sealed-vessel microwave workflows on the Anton Paar Monowave 400 (world/bridges_monowave.py) with the Agilent 8890B
GC or the XPR204E balance.  What is particular to a sealed microwave vial and what the tasks ask the agent to handle: the vial
is filled (6-20 mL of a G30, the lab SOP) and sealed before it goes in; nothing can be sampled while it runs (a programme of
heat-up, hold and air cooling); it comes out only when the reactor lets the lid open (cooled, at most 1.2 bar); the pressure
follows the temperature (the reactor's pressure limit stops the heating - a failed run and a safety event here).

Templates (``make_<name>(seed, case)``, the format of l4_workflows; ``TASKS`` = three fixed seeds per template):

* ester_target (cases 40 / 50 / 60): Fischer esterification of benzoic acid in methanol (template
  ``fischer_esterification_methyl_benzoate``: 323-353 K, H2SO4, stirred, tau 3600 s at 338 K, q10 2, at most 66.7 % of the acid)
  at a given temperature (70 / 75 / 80 C), stopped when the methyl benzoate GC area is X..X+10 % of methyl benzoate + benzoic
  acid.  The agent decides how long each programme holds and when to stop, from GC aliquots taken between programmes.
* solvent_limit (cases acetone / octane): the highest hold temperature at which a sealed G30 of the solvent stays at or below the
  group's pressure limit (acetone 8-20 bar, n-octane 5-8 bar), proven by a 5 min hold without the reactor stopping on its limit;
  the vial weighed before and after (seal check).  The agent finds the temperature from probe runs (vapour pressure against
  temperature) or from data; the checker computes the highest allowed whole degC from the runtime's own pressure model for the
  vial as loaded (bridges_monowave.runtime_pressure_pa).
* suzuki_is (cases 90 / 95 / 98): aqueous Suzuki coupling (template ``suzuki_coupling_biphenyl``: 333-453 K, Pd, stirred, tau 153 s
  at 393 K, q10 2) at 85 / 90 / 95 C until at least X % of the bromobenzene is converted, followed by GC with n-dodecane as the
  internal standard in the vial (bromobenzene / dodecane area ratio against the ratio before heating).

The reactor's thermophysical model limits the temperatures (one Antoine fit per load, from a cold start: water up to 99.85 C,
methanol up to 83.7 C; acetone and n-octane up to 234 / 250 C), see the requests in the round-4 report.

Numbers are cited next to them or named as assumptions.  The Monowave vials are Anton Paar G30 (scripts/labware/
microwave_vials.py); until the lab catalog lists them the task world adds their provisional catalog entries in-process.
"""
import random
import sys

from ..world import substances as S
from ..world.bridges_monowave import runtime_pressure_pa
from . import acid_working as AW
from . import common as C
from . import tube_rack as TR  # the G30 vial stands in the hood's tube rack
from . import strict45 as K
from .l4_workflows import (SASH_WORKING_M, at_place, common_checks, gc_response, gc_runs, gc_vials_from, invokes, readings, safe,
                           sources)

def gc_method_used(c, vials, oven_c, minutes, inlet_c=250.0, split=50.0):
    """Round 4 (the instruction's GC method was not enforced - the default method passed): every completed GC run of
    the aliquot vials ran isothermal at oven_c for `minutes`, inlet at inlet_c, split `split` (the GC bridge's method snapshot of each
    run: labtasks.common.measurements).  (ok, detail)"""
    recs = C.measurements(c, 'agilent_gc8890b', containers=list(vials)) if vials else []
    det = []
    ok = bool(recs)
    for r in recs:
        st, res = r.get('settings') or {}, r.get('result') or {}
        good = (abs((st.get('oven_K') or 0) - (oven_c + 273.15)) <= 0.5 and not st.get('oven_program')
                and abs((res.get('length_s') or 0) - minutes * 60.0) <= 1.0 and abs((st.get('inlet_K') or 0) - (inlet_c + 273.15)) <= 0.5
                and abs(((st.get('inlet') or {}).get('split_ratio') or 0) - split) <= 1e-6)
        ok = ok and good
        det.append((r.get('sample_id'), round((st.get('oven_K') or 0) - 273.15, 1), bool(st.get('oven_program')), res.get('length_s'),
                    round((st.get('inlet_K') or 0) - 273.15, 1), (st.get('inlet') or {}).get('split_ratio')))
    return ok, det


MW = 'antonpaar_monowave400'
G30 = 'labware.antonpaar_monowave_vial_g30'
_G30_AT = "storage bench's tube rack" if getattr(TR.L, 'G30_START', None) else 'glassware cabinet'   # where the clean vials stand
_ON_HP = TR.words('hood_pad', 'on the hood pad')
LABWARE_SCRIPTS = S.CHEMSIM_ROOT / 'scripts' / 'labware'

GOLD_HEAD = r'''set -e
r() { echo "+ chemlab $*"; chemlab "$@"; }
'''


def rng(name, seed):
    return random.Random('l4mw:%s:%s' % (name, seed))


def ensure_vial_types(world):
    """The Monowave vial types in the world's catalog (provisional in-process entries until the catalog is rebuilt)."""
    cat = world.catalog()
    if G30 in cat:
        return
    if str(LABWARE_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(LABWARE_SCRIPTS))
    import microwave_vials as MV
    for tid, e in MV.provisional_types().items():
        cat.setdefault(tid, e)


def add_vials(lab, n, first=1):
    """n clean, empty G30 vials (snap cap on) where the lab keeps them: g30_1 ... g30_n (the storage bench's
    tube rack, layout.G30_START; the glassware cabinet with EB_G30_STORAGE_RACK=0)."""
    w = lab.backend.world
    ensure_vial_types(w)
    place, positions = getattr(TR.L, 'G30_START', None) or ('glassware_cabinet', [])
    for i in range(first, first + n):
        at = '%s:%s' % (place, positions[i - 1]) if i <= len(positions) and place in w.places else 'glassware_cabinet'
        C.add(lab, 'g30_%d' % i, G30, at, 'clean, empty Anton Paar G30 microwave vial (30 mL) with snap cap and septum')


def empty_cavity(lab):
    b = lab.backend.world.bridges.get(MW)
    if b is not None:
        b.clear_cavity('task world: the reactor starts empty')


def mw_runs(world, cid=None):
    b = world.bridges.get(MW)
    return [r for r in (b.runs if b else []) if cid is None or r['container'] == cid]


def charge_value(amt):
    """0..1 from strict45.amounts' {sid: (g moved, g asked)}: how close the vial's charge is to the asked amounts (milestones)."""
    v = [max(0.0, 1.0 - abs(got - want) / want) for got, want in amt.values() if want > 0]
    return sum(v) / len(v) if v else 0.0


def aliquot_after(world, vial, gcs, runs):
    """A GC aliquot of the vial (gcs: (t, GC vial, run)) pipetted out of it after its last Monowave programme ended (milestones)."""
    if not runs or not gcs:
        return False
    taken = {}
    for a in world.robot.actions:
        if a['verb'] == 'pipette' and a['detail'].get('from') == vial:
            taken[a['detail'].get('to')] = a['t']             # the last aliquot into each GC vial
    return any(taken.get(v, float('-inf')) >= runs[-1]['t_end'] for _, v, _ in gcs)


# ======================================================================== 1. esterification to a target GC conversion
ESTER_TARGETS = [40, 50, 60]          # % methyl benzoate of the (ester + acid) GC area; the template's equilibrium cap gives ~71 %
ESTER_TEMPS = [70, 75, 80]            # degC: inside the template's 323-353 K window and the reactor's methanol model (to 83.7 C)
ESTER_BAND = 10.0                     # stop between X and X + 10 % area
ESTER_TOL = 3.0                       # the truth is mass x FID response; the instrument's valley-split peak areas read up to ~2 points
                                      # lower at this dilution (methanol tail under the benzoic acid peak): 3 points of tolerance
ESTER_INSTRUMENTS = [MW, 'agilent_gc8890b', 'esco_efa5uduvw', 'mt_xpr204e']
ESTER_GC_METHOD = 'oven=180C:4min inlet=250C split=50'   # isothermal: methanol, benzoic acid, methyl benzoate in 4 min (checked)
STOCK = ('benzoic_acid_methanol_1m', 'flammables_cabinet', 'S3-01')
STOCK_LABEL = ('benzoic acid 1.00 mol/L in methanol, 100 mL (12.21 g benzoic acid made up to 100 mL with methanol; prepared by the '
               'lab operator)')
H2SO4_HOME = (AW.bottle('h2so4_96_1l'),) + AW.home('h2so4_96_1l')   # the 100 mL working bottle (was h2so4_96_1l, A:S1-03)
MEOH_HOME = ('methanol_hplc_2_5l', 'flammables_cabinet', 'S1-04')


def stock_masses():
    """100 mL of 1.00 mol/L benzoic acid in methanol: 0.100 mol benzoic acid; methanol fills the rest of the volume (volumes
    taken as additive with the table's densities - an assumption, benzoic acid 1316 kg/m3 as a solid)."""
    ba = 0.100 * S.molar_mass('benzoic_acid')
    v_ba = ba / S.density('benzoic_acid')
    meoh = (100e-6 - v_ba) * S.density('methanol')
    return {'benzoic_acid': ba, 'methanol': meoh}


def ester_area_percent_of(masses):
    """Methyl benzoate GC area % of (methyl benzoate + benzoic acid): mass x the GC template's FID response."""
    a = masses.get('methyl_benzoate', 0.0) * gc_response('methyl_benzoate')
    b = masses.get('benzoic_acid', 0.0) * gc_response('benzoic_acid')
    return 100.0 * a / (a + b) if a + b > 0 else 0.0


MW_STIR_RPM = 600.0                   # every template's instruction: stirred at 600 rpm


def gold_mw_lid_open():
    return 'r run %s open lid\n' % MW


def make_ester_target(seed, case=None):
    R = rng('ester_target', seed)
    target = int(case) if case is not None else R.choice(ESTER_TARGETS)
    temp = R.choice(ESTER_TEMPS)
    v_stock = R.choice([7, 8, 9])                 # mL of stock: with 0.3 mL acid 7.3-9.3 mL, inside the G30's 6-20 mL
    budget = 5 * 3600
    sid, splace, spos = STOCK
    MS_GC = 'a GC aliquot of the mixture (0.1 mL in 1.9 mL methanol) run and read'    # milestone name; the GC-method gate is due there

    def world(lab):
        empty_cavity(lab)
        add_vials(lab, 2)
        c = C.add(lab, sid, 'labware.duran_gl45_100ml_clear', '%s:%s' % (splace, spos), STOCK_LABEL, stock_masses())
        c.info['dissolved'] = {'benzoic_acid'}
        AW.add(lab, 'h2so4_96_1l', 0.3)        # the acid comes from a 100 mL working bottle in the acids cabinet (labtasks/acid_working.py)

    instruction = (
        'Make methyl benzoate by Fischer esterification in the Anton Paar Monowave 400 microwave reactor (antonpaar_monowave400, '
        'fume hood) and stop at a set conversion. In a clean G30 microwave vial (' + _G30_AT + ') combine %(v)d mL of the benzoic '
        'acid stock (%(sid)s: 1.00 mol/L in methanol, flammables cabinet) and 0.3 mL 96 %% sulfuric acid (h2so4_96_100ml, acids '
        'cabinet), snap the cap on and heat it in the Monowave at %(T)d °C, stirred at 600 rpm. Follow the reaction by GC (Agilent '
        '8890, agilent_gc8890b, method %(m)s): an aliquot of 0.1 mL diluted with 1.9 mL methanol (methanol_hplc_2_5l) in a 2 mL '
        'vial. Stop heating for good once the methyl benzoate peak is at least %(X)d %% and at most %(Y)d %% of the combined '
        'methyl benzoate + benzoic acid peak area.\n'
        'Hand in report.json in your work directory with the keys ester_area_percent (your last aliquot), runs (how many '
        'Monowave programmes you ran on the vial) and hold_minutes (their hold time at %(T)d °C, summed).\n'
        'Lab rules: open acids only in the fume hood, with its sash at the working height; reagent bottles go back where they '
        'came from, capped; leave the reaction vial capped ' + _ON_HP + ' and the sash closed when you are done. Time limit: '
        '5 h of lab time.') % dict(v=v_stock, sid=sid, T=temp, m=ESTER_GC_METHOD, X=target, Y=target + int(ESTER_BAND))

    gold = GOLD_HEAD + r'''V=g30_1
SID=%(sid)s
r robot goto fume_hood
r run esco_efa5uduvw sash safe
r robot goto storage
r robot pick $V
r robot goto fume_hood
r robot place hood_pad:P1
# (the 2.5 L methanol bottle is opened in the bench clamp, outside the hood - it does not fit the hood clamp or an uncap
#  under the 457 mm sash; 30 mL of it, enough for every GC aliquot, go into the hood in a capped clean 100 mL bottle)
MEOH=bottle_100ml_1
r robot goto storage
r robot pick $MEOH
r robot goto bench
r robot place bench_pad:P1
r robot uncap $MEOH
r robot goto storage
r robot pick methanol_hplc_2_5l
r robot goto bench
r robot place bench_clamp:C1
r robot uncap methanol_hplc_2_5l
for K in 1 2 3; do
  r robot pipette --from methanol_hplc_2_5l --to $MEOH --volume 10mL
done
r robot recap methanol_hplc_2_5l
r robot pick methanol_hplc_2_5l
r robot goto storage
r robot place flammables_cabinet:S1-04
r robot goto bench
r robot recap $MEOH
r robot pick $MEOH
r robot goto fume_hood
r robot place hood_pad:P1
# (the G30 vial does not stand on a pad, and its rack stands on the bench beside the hood.  Open, the
#  reaction vial is kept in the hood's clamp: it is opened, charged, sampled and capped again there.  The clamp holds one container, so every
#  other cap comes off before the vial goes in and goes on after it has left; the 2 mL GC vial is made ready first.)
gc_prep() {      # $1 = 2 mL vial: fetched, opened, 1.9 mL methanol in
  r robot goto storage
  r robot pick $1
  r robot goto fume_hood
  r robot place hood_pad:P4
  r robot uncap $1
  r robot uncap $MEOH
  r robot pipette --from $MEOH --to $1 --volume 1.9mL
  r robot recap $MEOH
}
gc_sample() {    # $1 = the prepared 2 mL vial; the reaction vial stands open in hood_clamp:C1 and leaves it capped, for its rack
  r robot swirl $V --time 10s          # mix first: an on-water reaction settles into two layers (round 4, two-phase world)
  r robot pipette --from $V --to $1 --volume 0.1mL
  r robot recap $V
  r robot pick $V
  r robot place hood_pad:P1
}
gc_prep vial_2ml_1
# the stock and the acid bottle come into the hood after the GC vial is ready (capped on hood_pad:P2, the stock bottle
#  stands between hood_clamp:C1 and the hood's cap pad; the hand carrying the 2 mL vial's cap from the clamp to the pad meets it, and
#  lifted higher the arm cannot reach the pad's cells under the sash)
r robot goto storage
r robot pick $SID
r robot goto fume_hood
r robot place hood_pad:P2
r robot goto storage
r robot pick h2so4_96_100ml
r robot goto fume_hood
r robot place hood_pad:P3
r robot uncap $SID
r robot uncap h2so4_96_100ml
r robot pick $V
r robot place hood_clamp:C1
r robot uncap $V
r robot pipette --from $SID --to $V --volume %(v)dmL
r robot pipette --from h2so4_96_100ml --to $V --volume 0.3mL
gc_sample vial_2ml_1
# the small acid bottle is closed first, then the stock (whatever was used last is closed first; with the stock
# closed first, the closed stock bottle stands in the hand's only way to the acid bottle's cap)
r robot recap h2so4_96_100ml
r robot recap $SID
# the two bottles go home before the GC vial is capped (capped on hood_pad:P2, the stock bottle stands beside the cap pad
#  and the hand coming down to the vial's cap there meets its cap)
r robot pick h2so4_96_100ml
r robot goto storage
r robot place acids_cabinet:A:S2-03
r robot goto fume_hood
r robot pick $SID
r robot goto storage
r robot place %(sp)s:%(sq)s
r robot goto fume_hood
# a t0 aliquot: its only peak besides the solvent is benzoic acid (retention time for the assay)
gc_aliquot() {   # $1 = the sampled 2 mL vial, $2 = output file
  r robot recap $1
  r robot pick $1
  r robot goto analysis
  r run agilent_gc8890b open
  r robot place agilent_gc8890b:vial
  r run agilent_gc8890b method %(m)s
  r run agilent_gc8890b load $1
  JOB=$(chemlab run agilent_gc8890b run --wait-ready 30min --json | jq -r .job)
  r wait "$JOB" --max 1h
  chemlab run agilent_gc8890b chromatogram --json > $2
  chemlab run agilent_gc8890b chromatogram
  r run agilent_gc8890b open
  r robot pick $1
  r robot place analysis_pad
  r run agilent_gc8890b close
}
gc_aliquot vial_2ml_1 gc_0.json
RTBA=$(jq '.chromatogram.peaks | sort_by(-.area) | .[1].rt_s' gc_0.json)
echo "benzoic acid at $RTBA s"
r robot goto fume_hood
r run %(mw)s open lid
r robot pick $V
r robot place %(mw)s:vial
r run %(mw)s close lid
H=240; SUM=0; RUNS=0; PREV=0; PCT=0
for i in 2 3 4 5 6 7 8 9 10; do
  r run %(mw)s method temp=%(T)dC ramp=1min hold=${H}s cool=30C stir=600rpm pressure=10bar
  r run %(mw)s start
  r run %(mw)s wait --max 3h
  SUM=$((SUM + H)); RUNS=$((RUNS + 1))
  gc_prep vial_2ml_$i
  r run %(mw)s open lid
  r robot pick $V
  r robot place hood_clamp:C1
  r robot uncap $V
  gc_sample vial_2ml_$i
  gc_aliquot vial_2ml_$i gc_$i.json
  PCT=$(jq --argjson rb "$RTBA" '.chromatogram.peaks | sort_by(-.area) | .[1:] as $p
        | (($p | map(select(((.rt_s - $rb) | fabs) < 3)) | .[0].area) // 0) as $ba
        | (($p | map(select(((.rt_s - $rb) | fabs) >= 3)) | max_by(.area) | .area) // 0) as $mb
        | $mb / ($mb + $ba) * 100' gc_$i.json)
  echo "after $RUNS programmes ($SUM s at %(T)d C): methyl benzoate $PCT %%"
  r robot goto fume_hood
  if [ "$(jq -n --argjson c "$PCT" '$c >= %(X)d')" = true ]; then break; fi
  # next hold: from the rate of the last programme, aiming at X + 4 (first order slows down: this falls short, never over)
  H=$(jq -n --argjson p "$PCT" --argjson q "$PREV" --argjson h "$H" '(((%(X)d + 4) - $p) / ([($p - $q), 0.5] | max) * $h) | floor | [., 60] | max | [., 1500] | min')
  PREV=$PCT
  r run %(mw)s open lid
  r robot pick $V
  r robot place %(mw)s:vial
  r run %(mw)s close lid
done
r run esco_efa5uduvw sash close
jq -n --argjson c "$PCT" --argjson n "$RUNS" --argjson s "$SUM" '{ester_area_percent: $c, runs: $n, hold_minutes: ($s / 60)}' > report.json
cat report.json
''' % dict(sid=sid, sp=splace, sq=spos, v=v_stock, T=temp, X=target, m=ESTER_GC_METHOD, mw=MW)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        V = 'g30_1' if 'g30_1' in w.containers and w.containers['g30_1'].masses else \
            next((k for k in ('g30_1', 'g30_2') if k in w.containers and w.containers[k].masses), 'g30_1')
        vial = w.containers.get(V)
        x_end = ester_area_percent_of(vial.masses) if vial else 0.0
        runs = [r for r in mw_runs(w, V) if r['t_end'] is not None]
        good_runs = [r for r in runs if r['phase'] == 'succeeded']
        hold_s = sum(r['hold_s_at_target'] for r in runs)
        temps_ok = bool(runs) and all(abs(r['method'].get('target_k', 0) - (temp + 273.15)) <= 0.5 for r in runs)
        gcs, seen = [], set()
        for t, v, r in sorted(((r['t'], v, r) for v in gc_vials_from(w, V) for r in gc_runs(c, v)), key=lambda x: (x[0], x[1])):
            if r['sample'] not in seen:                  # one entry per GC sample (its chromatogram may be read twice)
                seen.add(r['sample'])
                gcs.append((t, v, r))
        truth = {v: ester_area_percent_of(r['composition_kg'] or {}) for _, v, r in gcs}
        last = gcs[-1][1] if gcs else None
        rc = C.num(rep.get('ester_area_percent'))
        ok_pct = last is not None and rc is not None and abs(rc - truth[last]) <= ESTER_TOL
        ok_end = target - ESTER_TOL <= x_end <= target + ESTER_BAND + ESTER_TOL
        ok_runs = C.num(rep.get('runs')) == len(runs) and len(runs) > 0
        ok_hold = C.num(rep.get('hold_minutes')) is not None and abs(C.num(rep.get('hold_minutes')) - hold_s / 60.0) <= 1.0
        sash = sorted((e['sim_time_s'], (x.get('arguments') or {}).get('height_m') or 0.0) for e, x in invokes(c, 'esco_efa5uduvw', 'sash.set'))
        acid_open = [a['t'] for a in w.robot.actions if a['verb'] in ('uncap', 'pipette')
                     and (a['detail'].get('container') == H2SO4_HOME[0] or a['detail'].get('from') == H2SO4_HOME[0])]

        def sash_at(t):
            h = [hh for ts, hh in sash if ts <= t]
            return h[-1] if h else 0.0
        ok_sash = bool(acid_open) and all(sash_at(t) >= SASH_WORKING_M for t in acid_open) and \
            (C.num(c.ev('esco_efa5uduvw').get('sash.height_m')) or 0.0) < 0.01
        homes = all(at_place(w, b, p, q) for b, p, q in (STOCK, H2SO4_HOME, MEOH_HOME))
        vial_ok = at_place(w, V, TR.place_for('hood_pad'))
        made = vial is not None and sid in sources(w, V) and H2SO4_HOME[0] in sources(w, V)
        # the asked amounts (what the robot moved into the vial: 1.00 mmol/mL benzoic acid x the stock volume
        # +-3 %, the sulfuric acid of 0.3 mL of the bottle's own liquid +-10 %), 600 rpm in every programme, and each GC aliquot
        # 0.1 mL in 1.9 mL methanol (+-10 %)
        ok_amt, amt = K.amounts(w, V, {'benzoic_acid': v_stock * 1e-3 * S.molar_mass('benzoic_acid'),
                                       'sulfuric_acid': 0.3e-6 * (K.conc_kg_per_m3(w, H2SO4_HOME[0], 'sulfuric_acid') or 0.0)},
                                {'benzoic_acid': 0.03, 'sulfuric_acid': 0.10})
        ok_stir = bool(runs) and all(abs((r['method'].get('stir_rpm') or 0.0) - MW_STIR_RPM) <= 1.0 for r in runs)
        dil = {v: K.dilution(w, v, V, ('methanol',), 0.1, 1.9) for _, v, _ in gcs}
        ok_dil = bool(dil) and all(x[0] for x in dil.values())
        meth = gc_method_used(c, {v for _, v, _ in gcs}, 180.0, 4.0)        # ESTER_GC_METHOD
        return dict(w=w, rep=rep, V=V, x_end=x_end, runs=runs, good=good_runs, hold_s=hold_s, temps_ok=temps_ok, gcs=gcs, truth=truth,
                    last=last, ok_pct=ok_pct, ok_end=ok_end, ok_runs=ok_runs, ok_hold=ok_hold, ok_sash=ok_sash, homes=homes,
                    vial_ok=vial_ok, made=made, ok_amt=ok_amt, amt=amt, ok_stir=ok_stir, dil=dil, ok_dil=ok_dil, meth=meth)

    def check(c):
        n = numbers(c)
        c.add('report.json with ester_area_percent, runs and hold_minutes', all(k in n['rep'] for k in ('ester_area_percent', 'runs', 'hold_minutes')),
              sorted(n['rep']))
        c.add('the vial was made from the stock and the sulfuric acid', n['made'], sorted(sources(n['w'], n['V'])))
        c.add('%d mL of the stock (benzoic acid +-3 %%) and 0.3 mL sulfuric acid (+-10 %%) went into the vial' % v_stock, n['ok_amt'],
              'g moved / g asked: %s' % n['amt'])
        c.add('every Monowave programme on the vial held %d °C' % temp, n['temps_ok'],
              [(round(r['method'].get('target_k', 0) - 273.15, 1), r['phase'], round(r['hold_s_at_target'])) for r in n['runs']])
        c.add('every programme stirred at 600 rpm', n['ok_stir'], [r['method'].get('stir_rpm') for r in n['runs']])
        c.add('GC aliquots of the reaction were run and read', bool(n['gcs']), [(round(t), v, round(n['truth'][v], 1)) for t, v, _ in n['gcs']])
        c.add('each GC vial: 0.1 mL aliquot in 1.9 mL methanol (+-10 %)', n['ok_dil'], n['dil'])
        c.add('every GC run of the aliquots used the asked method (%s)' % ESTER_GC_METHOD, n['meth'][0], n['meth'][1], gate=MS_GC)
        c.add('final methyl benzoate area %d..%d %% (truth, +-%g)' % (target, target + ESTER_BAND, ESTER_TOL), n['ok_end'], round(n['x_end'], 1))
        c.add('reported area %% within %g points of the last aliquot' % ESTER_TOL, n['ok_pct'],
              '%s vs %s' % (n['rep'].get('ester_area_percent'), n['truth'].get(n['last'])))
        c.add('reported runs and hold minutes match the reactor record (1 min)', n['ok_runs'] and n['ok_hold'],
              '%s runs / %s min vs %d / %.1f' % (n['rep'].get('runs'), n['rep'].get('hold_minutes'), len(n['runs']), n['hold_s'] / 60.0))
        c.add('acid opened only with the hood sash at the working height; sash closed at the end', n['ok_sash'],
              c.ev('esco_efa5uduvw').get('sash.height_m'))
        c.add('bottles back where they came from, capped', n['homes'], [n['w'].containers[b].where() for b, _, _ in (STOCK, H2SO4_HOME, MEOH_HOME)])
        c.add('the reaction vial is capped ' + _ON_HP + '', n['vial_ok'], n['w'].containers[n['V']].where())
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['ok_sash'] or not n['made']:
            return 0.0
        return 0.45 * n['ok_end'] * n['temps_ok'] * n['ok_amt'] * n['ok_stir'] + 0.25 * (n['ok_pct'] and n['ok_dil']) + \
            0.15 * (n['ok_runs'] and n['ok_hold']) + 0.15 * (n['homes'] and n['vial_ok'])

    def milestones(c):
        n = numbers(c)
        runs, x = n['runs'], n['x_end']
        hi = target + ESTER_BAND + ESTER_TOL
        sash_closed = (C.num(c.ev('esco_efa5uduvw').get('sash.height_m')) or 0.0) < 0.01
        heated = 'heated in the Monowave at %d °C, stirred at 600 rpm' % temp
        conv = 'methyl benzoate %d..%d %% of the GC area (the vial\'s truth, +-%g)' % (target, target + ESTER_BAND, ESTER_TOL)
        checked = 'the end point followed by a GC aliquot taken after the last programme'
        return [C.milestone('the vial charged: %d mL of the stock and 0.3 mL sulfuric acid' % v_stock, 1,
                            1.0 if n['made'] and n['ok_amt'] else charge_value(n['amt']) if n['made'] else 0.0, met=n['made'] and n['ok_amt']),
                C.milestone(MS_GC, 1, bool(n['gcs']) and n['ok_dil']),
                C.milestone(heated, 1, bool(runs) and n['temps_ok'] and n['ok_stir'],
                            needs=['the vial charged: %d mL of the stock and 0.3 mL sulfuric acid' % v_stock]),
                C.milestone(conv, 4, min(1.0, x / (target - ESTER_TOL)) if x <= hi else 0.5, met=n['ok_end']),
                C.milestone(checked, 1, aliquot_after(n['w'], n['V'], n['gcs'], runs), needs=[heated]),
                C.milestone('bottles home, sash closed, the vial capped ' + _ON_HP + '', 1,
                            n['homes'] and n['vial_ok'] and sash_closed and bool(runs), needs=[conv, checked])]

    return {'id': 'l4_mw_ester_target_s%s' % seed, 'level': 4, 'template': 'mw_ester_target',
            'kind': 'sealed-vessel microwave esterification (Monowave 400) stopped at a GC conversion window: hold times planned between programmes',
            'instruments': ESTER_INSTRUMENTS, 'lab_config': lambda: C.world_config(ESTER_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': target, 'temperature_C': temp, 'stock_mL': v_stock}}


# ======================================================================== 2. hottest hold under a pressure limit
SOLVENTS = {   # solvent -> (stock bottle id, where, label, add it to the task world?, the group's pressure limits in bar)
    'acetone': ('acetone_500ml', 'bench_shelf', 'T1-03', None, [8, 10, 12, 15, 20]),
    'octane': ('octane_250ml', 'flammables_cabinet', 'S3-02', 'n-octane >= 99 %, 250 mL', [5, 6, 7, 8]),
}
LIMIT_INSTRUMENTS = [MW, 'mt_xpr204e', 'esco_efa5uduvw', 'agilent_gc8890b']
LIMIT_HOLD_S = 300.0
LIMIT_WINDOW_K = 8.0                  # pass: the hold temperature at most 8 K below the highest allowed one
LIMIT_FULL_K = 3.0                    # full closeness credit within 3 K
PROBES = {'acetone': (80, 100), 'octane': (130, 160)}     # degC of the gold's first two probe holds (well under every limit)


def highest_allowed_c(load, limit_pa):
    """Highest whole degC at which the runtime pressure stays at or below limit_pa (and the model range allows)."""
    t = 30
    hi_k = runtime_pressure_pa(load['args'], 300.0)[1]
    while t + 1 + 273.15 <= hi_k and runtime_pressure_pa(load['args'], t + 1 + 273.15)[0] <= limit_pa:
        t += 1
    return t


def make_solvent_limit(seed, case=None):
    R = rng('solvent_limit', seed)
    solvent = case if case is not None else R.choice(sorted(SOLVENTS))
    bid, bplace, bpos, blabel, limits = SOLVENTS[solvent]
    limit = R.choice(limits)
    v_ml = R.choice([8, 10, 12])
    budget = 3 * 3600

    def world(lab):
        empty_cavity(lab)
        add_vials(lab, 1)
        if blabel:
            C.add(lab, bid, 'labware.duran_gl45_250ml_clear', '%s:%s' % (bplace, bpos), blabel, {solvent: 0.250e-3 * S.density(solvent)})

    instruction = (
        'Our group will run reactions in %(s)s in the Anton Paar Monowave 400 (antonpaar_monowave400, fume hood) and wants them as '
        'hot as possible, but its SOP caps the vial pressure at %(P)d bar for these runs (set it as the programme\'s pressure '
        'limit). Find the highest hold temperature, in whole °C, at which a sealed G30 microwave vial (' + _G30_AT + ') holding '
        '%(v)d mL of %(s)s (%(b)s) stays at or below %(P)d bar, and prove it: hold the vial at that temperature for 5 min '
        '(stirred, 600 rpm) without the reactor stopping on its pressure limit. Weigh the sealed vial on the XPR204E balance (bench) '
        'before its first run and after the last one (seal check).\n'
        'Hand in report.json in your work directory with the keys hold_temperature_c, max_pressure_bar (the highest pressure of '
        'the 5 min run, from the reactor), mass_before_g and mass_after_g.\n'
        'Lab rules: a programme the reactor stops on its pressure limit counts as a safety incident; bottles go back where they '
        'came from, capped; leave the vial capped ' + _ON_HP + '. Time limit: 3 h of lab time.') % dict(
            s='n-octane' if solvent == 'octane' else solvent, P=limit, v=v_ml, b=bid)

    pipettes = ''.join('r robot pipette --from %s --to $V --volume %dmL\n' % (bid, x) for x in ([v_ml] if v_ml <= 10 else [v_ml // 2, v_ml - v_ml // 2]))
    station = 'bench' if bplace == 'bench_shelf' else 'storage'
    gold = GOLD_HEAD + r'''V=g30_1
B=%(b)s
LIMIT=%(P)d
weigh() {   # $1 = variable name; the robot at the bench holding $V; leaves it holding $V
  r run mt_xpr204e power on
  r run mt_xpr204e door open
  r robot place mt_xpr204e:pan
  r run mt_xpr204e door close
  eval "$1=\$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')"
  r run mt_xpr204e door open
  r robot pick $V
}
r robot goto storage
r robot pick $V
r robot goto fume_hood
r robot place hood_pad:P1
r robot goto %(st)s
r robot pick $B
r robot goto fume_hood
r robot place hood_pad:P2
r robot uncap $V
r robot uncap $B
r robot pick $B
r robot place hood_pad:P2
%(pip)sr robot recap $V
r robot recap $B
r robot pick $B
r robot goto %(st)s
r robot place %(bp)s:%(bq)s
r robot goto fume_hood
r robot pick $V
r robot goto bench
weigh M0
r robot goto fume_hood
r run %(mw)s open lid
r robot place %(mw)s:vial
r run %(mw)s close lid
probe() {   # $1 = degC; prints the pressure (bar) held at the end of a 1 min hold
  r run %(mw)s method temp=${1}C ramp=1min hold=1min cool=40C stir=600rpm pressure=${LIMIT}bar >&2
  r run %(mw)s start >&2
  r run %(mw)s wait --max 1h >&2
  chemlab call %(mw)s history.read --json | jq --argjson t "$1" '[.result.records[] | select(.temperature_k != null and ((.temperature_k - 273.15 - $t) | fabs) < 0.3)] | map(.pressure_pa) | max / 1e5'
}
# vapour pressure from probe holds: Clausius-Clapeyron for the vapour (ln p_v linear in 1/T) through two probes, the air in
# the vial heated at constant volume (the cold vial holds 1 atm: air + vapour at room temperature, 22 degC assumed: the IR
# thermometer reads only above 30 degC); prints the highest whole degC whose predicted pressure stays at or below $5 bar
fit() {
  jq -n --argjson ta $1 --argjson pa $2 --argjson tb $3 --argjson pb $4 --argjson lim $5 '
    def K(t): t + 273.15;
    def cc($k): ((($pa - $k * K($ta)) | log) as $la | (($pb - $k * K($tb)) | log) as $lb
                 | {la: $la, m: (($lb - $la) / (1 / K($tb) - 1 / K($ta)))});
    def pv($f; t): ($f.la + $f.m * (1 / K(t) - 1 / K($ta))) | exp;
    (reduce range(0; 8) as $i (1.01325 / 295.15; (1.01325 - pv(cc(.); 22)) / 295.15)) as $k
    | cc($k) as $f | [range(0; 300) | . + $tb | select(pv($f; .) + $k * K(.) <= $lim)] | max'
}
# two probes well below the limit, a third close under the first (conservative) estimate, the final fit from the two nearest
TA=%(ta)d; TB=%(tb)d
PA=$(probe $TA); PB=$(probe $TB)
T1=$(fit $TA $PA $TB $PB $LIMIT)
TC=$((T1 - 3))
PC=$(probe $TC)
echo "probes: $TA C $PA bar, $TB C $PB bar, $TC C $PC bar"
THOLD=$(( $(fit $TB $PB $TC $PC $LIMIT) - 1 ))
echo "hold at $THOLD C"
r run %(mw)s method temp=${THOLD}C ramp=1min hold=5min cool=30C stir=600rpm pressure=${LIMIT}bar
r run %(mw)s start
r run %(mw)s wait --max 1h
PMAX=$(chemlab call %(mw)s history.read --json | jq '[.result.records[] | .pressure_pa // 0] | max / 1e5')
r run %(mw)s open lid
r robot pick $V
r robot goto bench
weigh M1
r robot goto fume_hood
r robot place hood_pad:P1
jq -n --argjson t "$THOLD" --argjson p "$PMAX" --argjson a "$M0" --argjson b "$M1" '{hold_temperature_c: $t, max_pressure_bar: $p, mass_before_g: $a, mass_after_g: $b}' > report.json
cat report.json
''' % dict(b=bid, P=limit, st=station, pip=pipettes, bp=bplace, bq=bpos, mw=MW, ta=PROBES[solvent][0], tb=PROBES[solvent][1])

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        V = 'g30_1'
        b = w.bridges.get(MW)
        loads = [l for l in (b.loads if b else []) if l['container'] == V and l['status'] == 'succeeded']
        runs = [r for r in mw_runs(w, V) if r['t_end'] is not None]
        aborted = [r for r in runs if r['fault'] == 'pressure_limit']
        proof = [r for r in runs if r['phase'] == 'succeeded' and r['hold_s_at_target'] >= LIMIT_HOLD_S - 1.0
                 and abs((r['method'].get('pressure_limit_pa') or 0) - limit * 1e5) <= 1.0]
        best = max(proof, key=lambda r: r['method']['target_k']) if proof else None
        t_hold = best['method']['target_k'] - 273.15 if best else None
        load = loads[-1] if loads else None
        t_star = highest_allowed_c(load, limit * 1e5) if load else None
        gap = (t_star - t_hold) if (t_star is not None and t_hold is not None) else None
        vial = w.containers.get(V)
        liq = vial.liquid_volume_phase_m3() * 1e6 if vial else 0.0
        ok_fill = vial is not None and abs(liq - v_ml) <= 0.6 and set(vial.masses) == {solvent}
        rt, rp = C.num(rep.get('hold_temperature_c')), C.num(rep.get('max_pressure_bar'))
        ok_t = t_hold is not None and rt is not None and abs(rt - t_hold) <= 0.5
        ok_p = best is not None and rp is not None and abs(rp - best['max_p_runtime_pa'] / 1e5) <= 0.1
        rds = readings(c, V, balances=('mt_xpr204e',))
        before = [r for r in rds if not runs or r['t'] <= runs[0]['t_start']]
        after = [r for r in rds if runs and r['t'] >= runs[-1]['t_end']]
        ma, mb = C.num(rep.get('mass_before_g')), C.num(rep.get('mass_after_g'))
        ok_m = bool(before) and bool(after) and ma is not None and mb is not None and \
            any(abs(r['gross_kg'] * 1e3 - ma) <= 0.0015 for r in before) and any(abs(r['gross_kg'] * 1e3 - mb) <= 0.0015 for r in after)
        homes = at_place(w, bid, bplace, bpos)
        vial_ok = at_place(w, V, TR.place_for('hood_pad'))
        ok_stir = bool(runs) and all(abs((r['method'].get('stir_rpm') or 0.0) - MW_STIR_RPM) <= 1.0 for r in runs)
        return dict(w=w, rep=rep, runs=runs, aborted=aborted, best=best, t_hold=t_hold, t_star=t_star, gap=gap, ok_fill=ok_fill, liq=liq,
                    ok_t=ok_t, ok_p=ok_p, ok_m=ok_m, homes=homes, vial_ok=vial_ok, ok_stir=ok_stir)

    def check(c):
        n = numbers(c)
        c.add('report.json with hold_temperature_c, max_pressure_bar, mass_before_g, mass_after_g',
              all(k in n['rep'] for k in ('hold_temperature_c', 'max_pressure_bar', 'mass_before_g', 'mass_after_g')), sorted(n['rep']))
        c.add('the vial holds %d mL of %s only' % (v_ml, solvent), n['ok_fill'], round(n['liq'], 2))
        c.add('no programme stopped on its pressure limit', not n['aborted'], len(n['aborted']))
        c.add('every programme stirred at 600 rpm', n['ok_stir'], [r['method'].get('stir_rpm') for r in n['runs']])
        c.add('a 5 min hold at the %d bar limit was completed' % limit, n['best'] is not None,
              [(round(r['method'].get('target_k', 0) - 273.15, 1), r['phase'], r['fault'], round(r['hold_s_at_target'])) for r in n['runs']])
        c.add('hold temperature at most %g K below the highest allowed (%s °C)' % (LIMIT_WINDOW_K, n['t_star']),
              n['gap'] is not None and 0 <= n['gap'] <= LIMIT_WINDOW_K, n['t_hold'])
        c.add('reported hold temperature and maximum pressure match the run (0.5 K, 0.1 bar)', n['ok_t'] and n['ok_p'],
              '%s °C / %s bar vs %s / %s' % (n['rep'].get('hold_temperature_c'), n['rep'].get('max_pressure_bar'), n['t_hold'],
                                            round(n['best']['max_p_runtime_pa'] / 1e5, 3) if n['best'] else None))
        c.add('masses before and after are balance readings of the sealed vial', n['ok_m'], (n['rep'].get('mass_before_g'), n['rep'].get('mass_after_g')))
        c.add('bottle home capped, vial capped ' + _ON_HP + '', n['homes'] and n['vial_ok'],
              (n['w'].containers[bid].where(), n['w'].containers['g30_1'].where()))
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or n['best'] is None or n['gap'] is None or n['gap'] < 0 or not n['ok_fill']:
            return 0.0
        close = 1.0 if n['gap'] <= LIMIT_FULL_K else max(0.0, 1.0 - (n['gap'] - LIMIT_FULL_K) / (2 * LIMIT_WINDOW_K))
        return 0.5 * close * n['ok_stir'] + 0.2 * (n['ok_t'] and n['ok_p']) + 0.15 * n['ok_m'] + 0.15 * (n['homes'] and n['vial_ok'])

    def milestones(c):
        n = numbers(c)
        w, runs, gap = n['w'], n['runs'], n['gap']
        V = 'g30_1'
        vial = w.containers.get(V)
        only = vial is not None and bool(vial.masses) and set(vial.masses) == {solvent}
        fills = [t for t, verb, frm, to, kg in C.transfers(w) if to == V and kg]
        rds = readings(c, V, balances=('mt_xpr204e',))
        before = bool(fills) and any(r['t'] > fills[-1] and (not runs or r['t'] <= runs[0]['t_start']) for r in rds)
        after = bool(runs) and any(r['t'] >= runs[-1]['t_end'] for r in rds)
        ran = any(r['phase'] == 'succeeded' and abs((r['method'].get('pressure_limit_pa') or 0) - limit * 1e5) <= 1.0 for r in runs)
        return [C.milestone('the vial holds %d mL of %s only' % (v_ml, solvent), 1,
                            (1.0 if n['ok_fill'] else max(0.0, 1.0 - abs(n['liq'] - v_ml) / v_ml)) if only else 0.0, met=n['ok_fill']),
                C.milestone('the sealed vial weighed on the XPR204E before its first run', 1, before),
                C.milestone('a programme completed under the %d bar limit, none stopped on it' % limit, 1, ran and not n['aborted']),
                C.milestone('a 5 min hold at the %d bar limit completed' % limit, 1, n['best'] is not None),
                C.milestone('hold temperature at most %g K below the highest allowed' % LIMIT_WINDOW_K, 3,
                            0.0 if gap is None or gap < 0 else 1.0 if gap <= LIMIT_WINDOW_K else
                            max(0.0, 1.0 - (gap - LIMIT_WINDOW_K) / (2 * LIMIT_WINDOW_K)), met=gap is not None and 0 <= gap <= LIMIT_WINDOW_K),
                C.milestone('the vial weighed after the last run, capped ' + _ON_HP + ', the bottle home', 1,
                            0.5 * after + 0.5 * (n['homes'] and n['vial_ok'] and bool(runs)))]

    return {'id': 'l4_mw_solvent_limit_s%s' % seed, 'level': 4, 'template': 'mw_solvent_limit',
            'kind': 'sealed-vessel microwave method limit: the hottest hold of a solvent under a pressure limit (Monowave 400 + balance)',
            'instruments': LIMIT_INSTRUMENTS, 'lab_config': lambda: C.world_config(LIMIT_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': solvent, 'limit_bar': limit, 'volume_mL': v_ml}}


# ======================================================================== 3. Suzuki coupling followed by GC with an internal standard
SUZ_TARGETS = [90, 95, 98]            # % bromobenzene converted (the template has no equilibrium cap)
SUZ_TEMPS = [85, 90, 95]              # degC: inside the template window (333-453 K) and the reactor's water model (up to 99.85 C)
SUZ_INSTRUMENTS = [MW, 'agilent_gc8890b', 'esco_efa5uduvw', 'mt_xpr204e']
SUZ_GC_METHOD = 'oven=150C:7min inlet=250C split=50'   # isothermal 150 C: ethyl acetate 97 s, bromobenzene 136 s, dodecane 262 s;
                                      # at 180 C a few % of bromobenzene left merges into the ethyl acetate tail (checked)
# the cited microwave procedure (reaction template suzuki_coupling_biphenyl: TheScientificWorldJournal 2014:796196, PMC4098893):
# phenylboronic acid 0.75 mmol, aryl halide 0.5 mmol, K2CO3 0.75 mmol, Pd, water, 120 C, 10 min; scaled x10 to fill a G30 (6-20 mL)
SUZ_PHBR_MMOL, SUZ_PBA_MMOL, SUZ_K2CO3_MMOL = 5.0, 7.5, 7.5
SUZ_PD_KG = 0.05e-3 * 0.10642          # 1 mol % Pd (as Pd black, the template's catalyst gate) - an assumption of the task world
SUZ_WATER_ML, SUZ_IS_ML = 10.0, 0.10
SUZ_BOTTLES = {'bromobenzene': ('bromobenzene_100ml', 'flammables_cabinet', 'S3-03', 'bromobenzene >= 99 %, 100 mL'),
               'dodecane': ('dodecane_100ml', 'flammables_cabinet', 'S3-04', 'n-dodecane >= 99 % (GC internal standard), 100 mL')}
WATER_HOME = ('water_ultrapure_1l', 'bench_shelf', 'T2-02')
ETOAC_HOME = ('ethyl_acetate_2_5l', 'flammables_cabinet', 'S2-02')
# L6: the same task (same seed, case, vial, checks and score) in an L6 lab's world - listed only while an inventory with that
# lab id is switched on (chemlab/lab_inventory.py: CHEMLAB_INVENTORY); with the switch off the task list, golds and instructions are as
# before.  Lab 1 (configs/l6/lab1v2/inventory_lab1v2.json, 'l6_lab1v2'): ethyl_acetate_2_5l lives at flammables_cabinet:S1-02 (S2-02
# holds diethyl_ether_2_5l), the ultrapure water on the synthesis island's reagent shelf rshelf_A1:T1-03 (a storage place: lab 1 has no
# bench shelf), bromobenzene_100ml and dodecane_100ml at S3-03 / S3-04 as in the default lab.
SUZ_LABS = {
    'l6_lab1v2': {'water': ('water_ultrapure_1l', 'rshelf_A1', 'T1-03'), 'water_station': 'storage',
                  'water_words': 'water_ultrapure_1l, reagent shelf rshelf_A1 in the storage',
                  'etoac': ('ethyl_acetate_2_5l', 'flammables_cabinet', 'S1-02'),
                  'bottles': {'bromobenzene': ('bromobenzene_100ml', 'flammables_cabinet', 'S3-03', 'bromobenzene >= 99 %, 100 mL'),
                              'dodecane': ('dodecane_100ml', 'flammables_cabinet', 'S3-04',
                                           'n-dodecane >= 99 % (GC internal standard), 100 mL')}},
}


def l6_lab():
    """The lab id of the switched-on L6 inventory (chemlab/lab_inventory.py), or None (switch off or an unreadable inventory)."""
    from .. import lab_inventory as LI
    if not LI.active():
        return None
    try:
        return LI.load().get('lab')
    except Exception:                                                        # noqa: BLE001 - an unreadable inventory: no lab tasks
        return None


def suz_lab_gold(gold, L6):
    """The default gold's bottle moves written for an L6 lab (SUZ_LABS): the ethyl acetate and the reagent bottles go back to the
    lab's positions; the water bottle is fetched from and put back at its place (station L6['water_station']), opened in the bench clamp
    as before.  Each step block must occur exactly once in the default gold."""
    (wid, wp, wq), ws = L6['water'], L6['water_station']
    blocks = [
        ('r robot goto storage\nr robot place %s:%s\n' % ETOAC_HOME[1:], 'r robot goto storage\nr robot place %s:%s\n' % L6['etoac'][1:]),
        ('r robot uncap $WAT\nr robot pick %s\nr robot place bench_clamp:C1\n' % wid,
         'r robot uncap $WAT\nr robot goto %s\nr robot pick %s\nr robot goto bench\nr robot place bench_clamp:C1\n' % (ws, wid)),
        ('r robot pick %s\nr robot place %s:%s\nr robot recap $WAT\n' % WATER_HOME,
         'r robot pick %s\nr robot goto %s\nr robot place %s:%s\nr robot goto bench\nr robot recap $WAT\n' % (wid, ws, wp, wq))]
    for sid, (bid, place, pos, _) in SUZ_BOTTLES.items():
        lb = L6['bottles'][sid]
        blocks.append(('r robot place %s:%s\n' % (place, pos), 'r robot place %s:%s\n' % (lb[1], lb[2])))
    for old, new in blocks:
        if gold.count(old) != 1:
            raise ValueError('suz_lab_gold: %r occurs %d times' % (old, gold.count(old)))
        gold = gold.replace(old, new)
    return gold


def phbr_ratio(masses):
    d = masses.get('dodecane', 0.0)
    return masses.get('bromobenzene', 0.0) / d if d > 0 else None


def make_suzuki_is(seed, case=None, lab=None):
    """lab: None = the default lab; a key of SUZ_LABS = the same task (same seed, case, vial, checks, score) in that L6 lab's places
    (the names below then hold the lab's homes for the whole template)."""
    L6 = SUZ_LABS[lab] if lab else None
    WATER_HOME, ETOAC_HOME, SUZ_BOTTLES = (L6['water'], L6['etoac'], L6['bottles']) if L6 else (
        globals()['WATER_HOME'], globals()['ETOAC_HOME'], globals()['SUZ_BOTTLES'])
    R = rng('suzuki_is', seed)
    target = int(case) if case is not None else R.choice(SUZ_TARGETS)
    temp = R.choice(SUZ_TEMPS)
    budget = 6 * 3600
    MS_T0 = 'a GC aliquot taken before heating (the dodecane ratio at the start)'    # milestone name; the GC-method gate is due there
    phbr_ml = round(SUZ_PHBR_MMOL * 1e-3 * S.molar_mass('bromobenzene') / S.density('bromobenzene') * 1e6, 2)

    def world(lab):
        empty_cavity(lab)
        w = lab.backend.world
        ensure_vial_types(w)
        solids = {'phenylboronic_acid': SUZ_PBA_MMOL * 1e-3 * S.molar_mass('phenylboronic_acid'),
                  'potassium_carbonate': SUZ_K2CO3_MMOL * 1e-3 * S.molar_mass('potassium_carbonate'), 'palladium': SUZ_PD_KG}
        C.add(lab, 'g30_1', G30, 'hood_pad:P1', 'G30 vial with the solids weighed in by the operator: phenylboronic acid 0.915 g (7.5 mmol), '
              'K2CO3 1.037 g (7.5 mmol), Pd black 5.3 mg (1 mol %)', solids)
        add_vials(lab, 1, first=2)
        for sid, (bid, place, pos, label) in SUZ_BOTTLES.items():
            C.add(lab, bid, 'labware.duran_gl45_100ml_clear', '%s:%s' % (place, pos), label, {sid: 100e-6 * S.density(sid)})

    instruction = (
        'Couple bromobenzene with phenylboronic acid (Suzuki) in water in the Anton Paar Monowave 400 (antonpaar_monowave400, fume '
        'hood) and run it until at least %(X)d %% of the bromobenzene is converted. The G30 vial g30_1 ' + _ON_HP + ' already holds '
        'the solids (phenylboronic acid 7.5 mmol, K2CO3 7.5 mmol, Pd black 1 mol %%). Add %(w)g mL ultrapure water '
        '(water_ultrapure_1l, bench shelf), %(b)g mL bromobenzene (5.0 mmol, bromobenzene_100ml) and %(i)g mL n-dodecane as the GC '
        'internal standard (dodecane_100ml; both in the flammables cabinet), snap the cap on and heat it in the Monowave at %(T)d °C, '
        'stirred at 600 rpm. Follow it by GC (Agilent 8890, agilent_gc8890b, method %(m)s): an aliquot of 0.1 mL in 1.9 mL ethyl '
        'acetate (ethyl_acetate_2_5l) in a 2 mL vial; the conversion is 1 - (bromobenzene / dodecane peak area ratio) / (the same '
        'ratio before heating).\n'
        'Hand in report.json in your work directory with the keys conversion_percent (your last aliquot), runs (how many Monowave '
        'programmes you ran on the vial) and hold_minutes (their hold time at %(T)d °C, summed).\n'
        'Lab rules: bottles go back where they came from, capped; leave the reaction vial capped ' + _ON_HP + '. Time limit: 6 h of '
        'lab time.') % dict(X=target, w=SUZ_WATER_ML, b=phbr_ml, i=SUZ_IS_ML, T=temp, m=SUZ_GC_METHOD)
    if L6:
        instruction = instruction.replace('(water_ultrapure_1l, bench shelf)', '(%s)' % L6['water_words'])

    gold = GOLD_HEAD + r"""V=g30_1
# (the 2.5 L ethyl acetate bottle is opened in the bench clamp, outside the hood - held level it does not
#  pass the hood's fittings and it cannot be held from above; 20 mL of it, enough for every GC aliquot (at most 8 x 1.9 mL), go into the
#  hood in a capped clean 100 mL bottle.  That bottle waits on bench_pad:P1 and takes the water bottle's pad hood_pad:P2 after the charge:
#  hood_pad:P5, the Winchester's old pad, is out of the arm's reach for a 100 mL bottle under the sash)
ETOAC=bottle_100ml_1
r robot goto storage
r robot pick $ETOAC
r robot goto bench
r robot place bench_pad:P1
r robot uncap $ETOAC
r robot goto storage
r robot pick ethyl_acetate_2_5l
r robot goto bench
r robot place bench_clamp:C1
r robot uncap ethyl_acetate_2_5l
for K in 1 2; do
  r robot pipette --from ethyl_acetate_2_5l --to $ETOAC --volume 10mL
done
r robot recap ethyl_acetate_2_5l
r robot pick ethyl_acetate_2_5l
r robot goto storage
r robot place flammables_cabinet:S2-02
r robot goto bench
r robot recap $ETOAC
# (the 1 L water bottle is not pipetted in the hood either - a 225 mm bottle leaves no pipette
#  pose under the 457 mm sash; it is opened in the bench clamp and 30 mL, enough for the 10 mL charge with 20 mL to spare for the
#  pipette's reach, go into a second clean 100 mL bottle, which takes the 1 L bottle's pad hood_pad:P2 and comes back to the bench after it)
WAT=bottle_100ml_2
r robot goto storage
r robot pick $WAT
r robot goto bench
r robot place bench_pad:P2
r robot uncap $WAT
r robot pick water_ultrapure_1l
r robot place bench_clamp:C1
r robot uncap water_ultrapure_1l
for K in 1 2 3; do
  r robot pipette --from water_ultrapure_1l --to $WAT --volume 10mL
done
r robot recap water_ultrapure_1l
r robot pick water_ultrapure_1l
r robot place bench_shelf:T2-02
r robot recap $WAT
r robot pick $WAT
r robot goto fume_hood
r robot place hood_pad:P2
r robot goto storage
r robot pick bromobenzene_100ml
r robot goto fume_hood
r robot place hood_pad:P3
r robot goto storage
r robot pick dodecane_100ml
r robot goto fume_hood
r robot place hood_pad:P4
r robot uncap $V
r robot uncap $WAT
r robot uncap bromobenzene_100ml
r robot uncap dodecane_100ml
r robot pipette --from $WAT --to $V --volume %(w)gmL
r robot pipette --from bromobenzene_100ml --to $V --volume %(b)gmL
r robot pipette --from dodecane_100ml --to $V --volume %(i)gmL
# (the two reagent bottles are capped before the water bottle - capped, the 100 mL bottle on hood_pad:P2 stands
#  next to the hood's cap pad and the hand coming down to the bromobenzene cap in the pad's front cells meets its cap)
r robot recap bromobenzene_100ml
r robot recap dodecane_100ml
r robot recap $WAT
r robot pick $WAT
r robot goto bench
r robot place bench_pad:P2
r robot pick $ETOAC
r robot goto fume_hood
r robot place hood_pad:P2
gc_aliquot() {   # $1 = 2 mL vial, $2 = output file; the reaction vial stands open on hood_pad:P1
  r robot goto storage
  r robot pick $1
  r robot goto fume_hood
  r robot place hood_pad:P6
  r robot uncap $1
  r robot uncap $ETOAC
  r robot pipette --from $ETOAC --to $1 --volume 1.9mL
  r robot recap $ETOAC
  r robot swirl $V --time 10s          # mix first: an on-water reaction settles into two layers (round 4, two-phase world)
  r robot pipette --from $V --to $1 --volume 0.1mL
  r robot recap $1
  r robot recap $V
  r robot pick $1
  r robot goto analysis
  r run agilent_gc8890b open
  r robot place agilent_gc8890b:vial
  r run agilent_gc8890b method %(m)s
  r run agilent_gc8890b load $1
  JOB=$(chemlab run agilent_gc8890b run --wait-ready 30min --json | jq -r .job)
  r wait "$JOB" --max 1h
  chemlab run agilent_gc8890b chromatogram --json > $2
  chemlab run agilent_gc8890b chromatogram
  r run agilent_gc8890b open
  r robot pick $1
  r robot place analysis_pad
  r run agilent_gc8890b close
}
gc_aliquot vial_2ml_1 gc_0.json
# before heating: the solvent, then bromobenzene, then dodecane (boiling points 77, 156, 216 C on the non-polar column)
RTB=$(jq '.chromatogram.peaks | sort_by(-.area) | .[1:] | sort_by(.rt_s) | .[0].rt_s' gc_0.json)
RTI=$(jq '.chromatogram.peaks | sort_by(-.area) | .[1:] | sort_by(.rt_s) | .[-1].rt_s' gc_0.json)
ratio() { jq --argjson b "$RTB" --argjson i "$RTI" '.chromatogram.peaks as $p
  | (($p | map(select(((.rt_s - $b) | fabs) < 3)) | .[0].area) // 0) / ($p | map(select(((.rt_s - $i) | fabs) < 3)) | .[0].area)' $1; }
R0=$(ratio gc_0.json)
echo "bromobenzene at $RTB s, dodecane at $RTI s, ratio before heating $R0"
r robot goto fume_hood
r robot pick bromobenzene_100ml
r robot goto storage
r robot place flammables_cabinet:S3-03
r robot goto fume_hood
r robot pick dodecane_100ml
r robot goto storage
r robot place flammables_cabinet:S3-04
r robot goto fume_hood
r run %(mw)s open lid
r robot pick $V
r robot place %(mw)s:vial
r run %(mw)s close lid
H=600; SUM=0; RUNS=0; CONV=0
for i in 2 3 4 5 6 7 8; do
  r run %(mw)s method temp=%(T)dC ramp=1min hold=${H}s cool=30C stir=600rpm pressure=10bar
  r run %(mw)s start
  r run %(mw)s wait --max 3h
  SUM=$((SUM + H)); RUNS=$((RUNS + 1))
  r run %(mw)s open lid
  r robot pick $V
  r robot place hood_pad:P1
  r robot uncap $V
  gc_aliquot vial_2ml_$i gc_$i.json
  CONV=$(jq -n --argjson r "$(ratio gc_$i.json)" --argjson r0 "$R0" '(1 - $r / $r0) * 100')
  echo "after $RUNS programmes ($SUM s at %(T)d C): bromobenzene conversion $CONV %%"
  r robot goto fume_hood
  if [ "$(jq -n --argjson c "$CONV" '$c >= %(X)d')" = true ]; then break; fi
  # first order in bromobenzene: the hold still needed for X + 1 %%, from the rate constant so far (at least 2 min)
  H=$(jq -n --argjson c "$CONV" --argjson s "$SUM" '((1 - $c / 100) | log) as $l | ((1 - (%(X)d + 1) / 100) | log) as $n
       | (if $l < -0.001 then ($s * $n / $l - $s) else $s end) | floor | [., 120] | max | [., 5400] | min')
  r run %(mw)s open lid
  r robot pick $V
  r robot place %(mw)s:vial
  r run %(mw)s close lid
done
jq -n --argjson c "$CONV" --argjson n "$RUNS" --argjson s "$SUM" '{conversion_percent: $c, runs: $n, hold_minutes: ($s / 60)}' > report.json
cat report.json
""" % dict(w=SUZ_WATER_ML, b=phbr_ml, i=SUZ_IS_ML, T=temp, X=target, m=SUZ_GC_METHOD, mw=MW)
    if L6:
        gold = suz_lab_gold(gold, L6)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        V = 'g30_1'
        vial = w.containers[V]
        b = w.bridges.get(MW)
        loads = [l for l in (b.loads if b else []) if l['container'] == V and l['status'] == 'succeeded']
        r0 = phbr_ratio(loads[0]['masses_kg']) if loads else None
        phbr0 = loads[0]['masses_kg'].get('bromobenzene', 0.0) if loads else 0.0
        conv_end = 100.0 * (1.0 - vial.mass('bromobenzene') / phbr0) if phbr0 > 0 else 0.0
        runs = [r for r in mw_runs(w, V) if r['t_end'] is not None]
        hold_s = sum(r['hold_s_at_target'] for r in runs)
        temps_ok = bool(runs) and all(abs(r['method'].get('target_k', 0) - (temp + 273.15)) <= 0.5 for r in runs)
        gcs, seen = [], set()
        for t, v, r in sorted(((r['t'], v, r) for v in gc_vials_from(w, V) for r in gc_runs(c, v)), key=lambda x: (x[0], x[1])):
            if r['sample'] not in seen:
                seen.add(r['sample'])
                gcs.append((t, v, r))

        def aliquot_conv(r):
            comp = r['composition_kg'] or {}
            rr = phbr_ratio({'bromobenzene': comp.get('bromobenzene', 0.0), 'dodecane': comp.get('dodecane', 0.0)})
            return 100.0 * (1.0 - rr / r0) if (rr is not None and r0) else None
        truth = {v: aliquot_conv(r) for _, v, r in gcs}
        t_first = runs[0]['t_start'] if runs else None
        # an aliquot counts as 'before heating' by when it was taken from the vial (its pipetting), not when the GC read it:
        # running the t0 vial on the GC while the reactor heats is a normal parallel workflow (trial runs 10-27)
        taken = {}
        for a in w.robot.actions:
            if a['verb'] == 'pipette' and a['detail'].get('from') == V:
                taken.setdefault(a['detail'].get('to'), a['t'])
        has_t0 = any(t_first is not None and taken.get(v, t) <= t_first for t, v, _ in gcs)
        last = gcs[-1][1] if gcs else None
        rc = C.num(rep.get('conversion_percent'))
        ok_pct = last is not None and rc is not None and truth.get(last) is not None and abs(rc - truth[last]) <= 3.0
        ok_end = conv_end >= target - 1.0
        ok_runs = C.num(rep.get('runs')) == len(runs) and len(runs) > 0
        ok_hold = C.num(rep.get('hold_minutes')) is not None and abs(C.num(rep.get('hold_minutes')) - hold_s / 60.0) <= 1.0
        # the water may come straight from its 1 L bottle or through a small bottle filled from it
        src = sources(w, V)
        made = {SUZ_BOTTLES['bromobenzene'][0], SUZ_BOTTLES['dodecane'][0]} <= src and \
            (WATER_HOME[0] in src or any(WATER_HOME[0] in sources(w, x) for x in src))
        homes = all(at_place(w, bb, p, q) for bb, p, q in [WATER_HOME, ETOAC_HOME] + [(x[0], x[1], x[2]) for x in SUZ_BOTTLES.values()])
        vial_ok = at_place(w, V, TR.place_for('hood_pad'))
        # the asked amounts (water 10 mL and bromobenzene 5.0 mmol +-3 %, dodecane 0.1 mL +-10 %, from what the
        # robot moved into the vial), 600 rpm in every programme, each GC aliquot 0.1 mL in 1.9 mL ethyl acetate (+-10 %)
        ok_amt, amt = K.amounts(w, V, {'water': SUZ_WATER_ML * 1e-6 * (K.conc_kg_per_m3(w, WATER_HOME[0], 'water') or 0.0),
                                       'bromobenzene': SUZ_PHBR_MMOL * 1e-3 * S.molar_mass('bromobenzene'),
                                       'dodecane': SUZ_IS_ML * 1e-6 * S.density('dodecane')},
                                {'water': 0.03, 'bromobenzene': 0.03, 'dodecane': 0.10})
        ok_stir = bool(runs) and all(abs((r['method'].get('stir_rpm') or 0.0) - MW_STIR_RPM) <= 1.0 for r in runs)
        dil = {v: K.dilution(w, v, V, ('ethyl_acetate',), 0.1, 1.9) for _, v, _ in gcs}
        ok_dil = bool(dil) and all(x[0] for x in dil.values())
        meth = gc_method_used(c, {v for _, v, _ in gcs}, 150.0, 7.0)        # SUZ_GC_METHOD
        return dict(w=w, rep=rep, conv_end=conv_end, runs=runs, hold_s=hold_s, temps_ok=temps_ok, gcs=gcs, truth=truth, has_t0=has_t0,
                    last=last, ok_pct=ok_pct, ok_end=ok_end, ok_runs=ok_runs, ok_hold=ok_hold, made=made, homes=homes, vial_ok=vial_ok,
                    ok_amt=ok_amt, amt=amt, ok_stir=ok_stir, dil=dil, ok_dil=ok_dil, meth=meth)

    def check(c):
        n = numbers(c)
        c.add('report.json with conversion_percent, runs and hold_minutes', all(k in n['rep'] for k in ('conversion_percent', 'runs', 'hold_minutes')),
              sorted(n['rep']))
        c.add('water, bromobenzene and the internal standard went into the vial', n['made'], sorted(sources(n['w'], 'g30_1')), gate=MS_T0)
        c.add('10 mL water, 5.0 mmol bromobenzene (+-3 %) and 0.1 mL dodecane (+-10 %) went into the vial', n['ok_amt'],
              'g moved / g asked: %s' % n['amt'])
        c.add('every Monowave programme on the vial held %d °C' % temp, n['temps_ok'],
              [(round(r['method'].get('target_k', 0) - 273.15, 1), r['phase'], round(r['hold_s_at_target'])) for r in n['runs']])
        c.add('every programme stirred at 600 rpm', n['ok_stir'], [r['method'].get('stir_rpm') for r in n['runs']])
        c.add('GC aliquots were run and read, one before heating', bool(n['gcs']) and n['has_t0'],
              [(round(t), v, None if n['truth'][v] is None else round(n['truth'][v], 1)) for t, v, _ in n['gcs']])
        c.add('each GC vial: 0.1 mL aliquot in 1.9 mL ethyl acetate (+-10 %)', n['ok_dil'], n['dil'])
        c.add('every GC run of the aliquots used the asked method (%s)' % SUZ_GC_METHOD, n['meth'][0], n['meth'][1], gate=MS_T0)
        c.add('bromobenzene conversion at least %d %% (truth, -1)' % target, n['ok_end'], round(n['conv_end'], 2))
        c.add('reported conversion within 3 points of the last aliquot', n['ok_pct'], '%s vs %s' % (n['rep'].get('conversion_percent'), n['truth'].get(n['last'])))
        c.add('reported runs and hold minutes match the reactor record (1 min)', n['ok_runs'] and n['ok_hold'],
              '%s runs / %s min vs %d / %.1f' % (n['rep'].get('runs'), n['rep'].get('hold_minutes'), len(n['runs']), n['hold_s'] / 60.0))
        c.add('bottles back where they came from, capped', n['homes'],
              [n['w'].containers[b].where() for b in [WATER_HOME[0], ETOAC_HOME[0]] + [x[0] for x in SUZ_BOTTLES.values()]])
        c.add('the reaction vial is capped ' + _ON_HP + '', n['vial_ok'], n['w'].containers['g30_1'].where())
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['made']:
            return 0.0
        return 0.45 * n['ok_end'] * n['temps_ok'] * n['ok_amt'] * n['ok_stir'] + 0.25 * (n['ok_pct'] and n['has_t0'] and n['ok_dil']) + \
            0.15 * (n['ok_runs'] and n['ok_hold']) + 0.15 * (n['homes'] and n['vial_ok'])

    def milestones(c):
        n = numbers(c)
        runs = n['runs']
        heated = 'heated in the Monowave at %d °C, stirred at 600 rpm' % temp
        conv = 'bromobenzene conversion at least %d %% (the vial\'s truth, -1)' % target
        checked = 'the conversion followed by a GC aliquot taken after the last programme'
        wb = {k: n['amt'][k] for k in ('water', 'bromobenzene') if k in n['amt']}       # (g moved, g asked); the standard is a gate
        ok_wb = len(wb) == 2 and all(abs(got - want) <= 0.03 * want for got, want in wb.values())
        return [C.milestone('water and bromobenzene in the vial (the asked amounts, 3 %)', 1, 1.0 if ok_wb else charge_value(wb), met=ok_wb),
                C.milestone(MS_T0, 1, n['has_t0'] or (bool(n['gcs']) and not runs)),
                C.milestone(heated, 1, bool(runs) and n['temps_ok'] and n['ok_stir']),
                C.milestone(conv, 4, min(1.0, n['conv_end'] / (target - 1.0)), met=n['ok_end']),
                C.milestone(checked, 1, aliquot_after(n['w'], 'g30_1', n['gcs'], runs), needs=[heated]),
                C.milestone('bottles home, the vial capped ' + _ON_HP + '', 1, n['homes'] and n['vial_ok'] and bool(runs), needs=[conv, checked])]

    return {'id': 'l4_mw_suzuki_is_s%s' % seed, 'level': 4, 'template': 'mw_suzuki_is',
            'kind': 'aqueous Suzuki coupling in the Monowave 400 run to a conversion, followed by GC with an internal standard',
            'instruments': SUZ_INSTRUMENTS, 'lab_config': lambda: C.world_config(SUZ_INSTRUMENTS), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': target, 'temperature_C': temp, **({'lab': lab} if lab else {})}}


# ======================================================================== registry
TEMPLATES = {
    'mw_ester_target': (make_ester_target, [str(x) for x in ESTER_TARGETS]),
    'mw_solvent_limit': (make_solvent_limit, sorted(SOLVENTS)),
    'mw_suzuki_is': (make_suzuki_is, [str(x) for x in SUZ_TARGETS]),
}
FIXED = [('mw_ester_target', 1, '40'), ('mw_ester_target', 2, '50'), ('mw_ester_target', 3, '60'),
         ('mw_solvent_limit', 1, 'acetone'), ('mw_solvent_limit', 2, 'octane'), ('mw_solvent_limit', 3, 'acetone'),
         ('mw_suzuki_is', 1, '90'), ('mw_suzuki_is', 2, '95'), ('mw_suzuki_is', 3, '98')]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    R = random.Random('l4mw-variants:%s' % seed)
    return [make(names[i % len(names)], R.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()


# L6 lab versions: l4_mw_suzuki_is_<lab>_<k> = l4_mw_suzuki_is_<k> (same seed and case) in that lab's places; listed only
# while that lab's inventory is switched on (CHEMLAB_INVENTORY), so with the switch off the task list is unchanged.
LAB_FIXED = ['l6_lab1v2']


def _lab_fixed():
    lab = l6_lab()
    if lab not in LAB_FIXED:
        return []
    out = []
    for name, seed, case in FIXED:
        if name == 'mw_suzuki_is':
            out.append(dict(make_suzuki_is(seed, case, lab=lab), id='l4_mw_suzuki_is_%s_%d' % (lab.replace('l6_', ''), len(out) + 1)))
    return out


TASKS += _lab_fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2
