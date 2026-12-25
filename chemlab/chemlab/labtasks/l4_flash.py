"""Level 4: purify a two-component crude by flash chromatography on the Biotage Selekt, find the product's fractions from the
UV trace with a GC check, combine them, remove the solvent in the vacuum oven and weigh the product.

The Selekt and its fractions live in the material world through ``world/bridges_selekt.py`` (a Biotage Sfär Silica D Duo 60 um
10 g column - labware catalog type labware.biotage_fsrd_0445_0010 - as a world container loaded internally, retention fitted
to measured TLC Rf, the detector following the ledger, Chromatography Direct TT-B-13100 fraction tubes - catalog type - as
ledger containers in the 416301SP rack positions).  The task's column starts in the fume hood's clamp hood_clamp:C1 (loaded there, then pushed level into the Selekt's
front column clip; before: hood_pad:P1, the hood shelf S2); the default lab also
stocks two in the consumables cabinet (inventory cons_sfar_10g_1/2).  Compounds: the three species of the shared substance table that have
measured silica TLC data in hexane / ethyl acetate (Xu H. et al., Chem 8 (2022) 3202-3214, as the shared CAMAG TLC library
keeps it) and a GC 8890B fingerprint: biphenyl, benzoic acid and acetanilide.  The instruction gives the agent the measured Rf
values (the same points the bridge's retention is fitted to).

Template ``flash_isolate`` (cases = which compound is the product and which the impurity; 6 cases): the product may elute
first or second, and the benzoic acid / acetanilide pair is close (a steep gradient overlaps them; the gold uses a shallow
one and leaves out the tube the two peaks share).  ``make_flash_isolate(seed, case)`` builds one task; ``variants(n, seed)``
draws a training set; ``TASKS`` holds three fixed ones (``l4_flash_isolate_1..3``).

What the case changes (in-process): a policy that skips the GC check and combines the first peak scores 0.0 when the
product elutes second (benzoic_acid_from_biphenyl, acetanilide_from_biphenyl; the gold 0.96-0.98) and 0.975 when it elutes
first; the steep 0->80 % / 12 CV gradient on the close pair scores 0.83 (benzoic_acid_from_acetanilide, gold 0.955) and 0.92
(acetanilide_from_benzoic_acid, gold 0.968): the shared tubes cost recovery.

Score (the reward): true recovery x true purity of what is handed in (ledger of the product container: product / everything
in it, residual solvent and impurity included), 0 on a safety event or when nothing is handed in.
"""
import random

from ..world import bridges_selekt as SB
from ..world import substances as S
from . import common as C
from .l4_workflows import GOLD_HEAD, at_place, common_checks, gc_runs, gold_oven_session, gold_oven_start, ms_part, readings, safe, sources

FLASH_INSTRUMENTS = ['biotage_selekt', 'esco_efa5uduvw', 'agilent_gc8890b', 'mt_xpr204e', 'binder_vd56',
                     'ika_plate_rctdigital']          # the plate: a distractor (an open hotplate for hexane is not the way here)
CARTRIDGE_PART = 'FSRD-0445-0010'                     # Biotage Sfär Silica D Duo 60 um 10 g (bridges_selekt.SFAR)
CARTRIDGE_ID = 'sfar_10g_1'
PLANT_UV_SCALE = 50.0      # the bridge's runtime amounts are internal units (bridges_selekt doc): a large scale keeps them small
NAMES = {'biphenyl': 'biphenyl', 'benzoic_acid': 'benzoic acid', 'acetanilide': 'acetanilide'}
COMPOUNDS = tuple(NAMES)
CASES = ['%s_from_%s' % (p, i) for p in COMPOUNDS for i in COMPOUNDS if p != i]
# gold gradients (strong solvent = ethyl acetate; 1 CV of the 10 g column = 15 mL = 75 s at 12 mL/min): a 1 CV hold, a linear
# ramp, a 3 CV hold.  Checked on the bridge: biphenyl / benzoic acid 0->50 % over 10 CV and biphenyl / acetanilide 0->80 % over
# 12 CV are baseline separated; benzoic acid / acetanilide needs 10->60 % over 20 CV (0->80 % over 12 CV overlaps 4 tubes).
GRADIENTS = {frozenset(('biphenyl', 'benzoic_acid')): '0:0%,75s:0%,13.75min:50%,17.5min:50%',
             frozenset(('biphenyl', 'acetanilide')): '0:0%,75s:0%,16.25min:80%,20min:80%',
             frozenset(('benzoic_acid', 'acetanilide')): '0:10%,75s:10%,26.25min:60%,30min:60%'}
TLC_RATIOS = [(0.166667, '5:1'), (0.25, '3:1'), (0.5, '1:1')]   # hexane: ethyl acetate (v/v) points of the Xu data set
GC_METHOD = 'oven=60C:1min..280C@25C/min:2min inlet=280C split=50'   # a scouting program up to 280 C (assumption): the three
                                                                      # solutes elute at 430-610 s, hexane / ethyl acetate at 148-156 s
HAND_IN = ('bench_pad', 'P6')
BEAKER = 'erlenmeyer_250ml_1'      # 250 mL: up to ~25 fractions of 9 mL; the 250 mL beaker is too wide for the gripper
PASS_RECOVERY, PASS_PURITY, DRY_SOLVENT_SHARE = 0.80, 0.95, 0.02
SOLVENTS = ('hexane', 'ethyl_acetate')


def lab_config(instruments=None, uv_scale=PLANT_UV_SCALE):
    """The task lab: the Selekt without the default lab's demonstration column and sample (no default steps), its plant with
    the bridge's UV scale, power on, the three racks of tubes on the bed, tray in."""
    import copy
    import json
    from ..labbackend import contract_index
    cfg = C.world_config(list(instruments or FLASH_INSTRUMENTS))
    for e in cfg['instruments']:
        if e['id'] != SB.IID:
            continue
        ex = json.loads(contract_index()['instrument.biotage_selekt'].read_text(encoding='utf-8'))['capabilities']['plant.configure']['example_arguments']
        steps = []
        for st in e.get('setup') or []:
            if st.get('capability') == 'plant.configure':
                st = dict(st, arguments=dict(copy.deepcopy(ex), uv_response_scale=uv_scale))
            steps.append(st)
        steps += [{'capability': 'tray.set_extension', 'arguments': {'extension_m': 0.12}, 'evaluator': True},
                  {'capability': 'rack.configure', 'arguments': {'positions': SB.N_TUBES, 'vessel_volume_m3': 9e-6}, 'evaluator': True},
                  {'capability': 'tray.set_extension', 'arguments': {'extension_m': 0.0}, 'evaluator': True}]
        e['setup'] = steps
        e['default_world'] = False
    return cfg


def rf_table(sids):
    """{sid: {ratio text: Rf}} at TLC_RATIOS from the bridge's data (the Xu points)."""
    out = {}
    for sid in sids:
        pts = {round(p[0], 4): p[1] for p in SB.rf_points(sid, 'hexane/ethyl_acetate')}
        out[sid] = {txt: pts.get(round(phi, 4)) for phi, txt in TLC_RATIOS}
    return out


def rng(seed):
    return random.Random('l4:flash_isolate:%s' % seed)


def make_flash_isolate(seed, case=None):
    R = rng(seed)
    case = case or R.choice(CASES)
    prod, imp = case.split('_from_')
    m_prod = round(R.uniform(40.0, 80.0), 1)                 # mg
    m_imp = round(R.uniform(30.0, 70.0), 1)
    ml = round(R.uniform(0.8, 1.2), 2)                       # mL of ethyl acetate the crude is dissolved in
    crude = 'crude_%03d' % R.randint(100, 999)
    ref = 'ref_%s' % prod
    budget = 6 * 3600
    rf = rf_table([prod, imp])
    grad = GRADIENTS[frozenset((prod, imp))]

    def world(lab):
        w = lab.backend.world
        SB.make_cartridge(w, CARTRIDGE_ID, CARTRIDGE_PART, {'place': 'hood_clamp', 'position': 'C1'})  # in the hood clamp (a Duo column does not stand on its Luer tip); before: hood_pad:P1, hood_shelf:S2
        c = C.add(lab, crude, 'labware.agilent_hs_vial_20ml', 'hood_pad:P2', 'crude product (%s with %s as the impurity) dissolved in '
                  '%.2f mL ethyl acetate for loading' % (NAMES[prod], NAMES[imp], ml),
                  {prod: m_prod * 1e-6, imp: m_imp * 1e-6, 'ethyl_acetate': ml * 1e-6 * S.density('ethyl_acetate')}, cap='on')
        c.info['dissolved'] = {prod, imp}
        r = C.add(lab, ref, 'labware.agilent_vial_2ml_screw', 'analysis_pad:P1', 'GC reference: %s, 2 mg/mL in ethyl acetate (1 mL)'
                  % NAMES[prod], {prod: 2e-6, 'ethyl_acetate': 1e-6 * S.density('ethyl_acetate')}, cap='on')
        r.info['dissolved'] = {prod}
        C.utilities(lab)

    def rf_text(sid):
        return ', '.join('%s %s' % (txt, ('%.2f' % v) if v is not None else 'n/a') for txt, v in rf[sid].items())

    instruction = (
        'Purify the crude product in %(crude)s (a 20 mL vial at hood_pad:P2: %(p)s with %(i)s as the impurity, dissolved in '
        '%(ml).2f mL ethyl acetate) by flash chromatography on the Biotage Selekt (biotage_selekt, in the fume hood), and hand in '
        'the dry %(p)s.\n'
        'TLC on silica in hexane / ethyl acetate (v/v), Rf: %(p)s %(rfp)s; %(i)s %(rfi)s.\n'
        'The Selekt\'s inlets S1 and S2 carry hexane and ethyl acetate (the A / B pair of both channels); its bed holds three racks '
        'of clean 13 x 100 mm tubes (positions A1-C48).  A new Biotage Sfär Silica D Duo 10 g column (%(col)s) is in the fume hood\'s clamp '
        'hood_clamp:C1: mount it in a column holder (biotage_selekt:column_1 or column_2); a Duo column is loaded internally - its top '
        'screws off, the sample goes onto the bed, the top goes back on before solvent flows.  Fraction tubes that receive liquid '
        'appear in the inventory as frac_<position> (fraction n is position n of racks A, B, C).  A GC reference of %(p)s '
        '(%(ref)s) is on the analysis pad; the Agilent 8890 GC and clean 2 mL vials (glassware cabinet) are there to check '
        'fractions.  The BINDER VD 56 vacuum oven (workup station) is connected to a vacuum pump; the METTLER TOLEDO XPR204E '
        'balance is on the bench; clean beakers and Erlenmeyer flasks are in the glassware cabinet.\n'
        'Hand in: the dry product in an open flask or beaker at bench_pad:P6, and report.json in your work directory with the keys '
        'product_container (its id), fraction_tubes (the ids of the tubes you combined), product_mass_g (weighed), '
        'gc_reference_rt_s (retention time of %(p)s in the reference run) and gc_fraction_rt_s (the same compound in a run of one '
        'of your product fractions).\n'
        'Lab rules: open the crude and the fractions only in the fume hood; nothing goes back onto a shelf open; time limit 6 h '
        'of lab time.') % dict(crude=crude, p=NAMES[prod], i=NAMES[imp], ml=ml, rfp=rf_text(prod), rfi=rf_text(imp),
                               col=CARTRIDGE_ID, ref=ref)

    gold = GOLD_HEAD + r'''B=%(B)s
CR=%(crude)s
COL=%(col)s
gcrun() {   # $1 vial, $2 analysis pad position to put it back, $3 output file
  r robot uncap $1
  r run agilent_gc8890b open
  r robot pick $1
  r robot place agilent_gc8890b:vial
  r run agilent_gc8890b method %(gcm)s
  r run agilent_gc8890b load $1
  JOB=$(chemlab run agilent_gc8890b run --wait-ready 30min --json | jq -r .job)
  r wait "$JOB" --max 1h
  chemlab run agilent_gc8890b chromatogram --json > $3
  r run agilent_gc8890b open
  r robot pick $1
  r robot place analysis_pad:$2
  r robot recap $1
  r run agilent_gc8890b close
}
# ---------------------------------------------------------------- the receiving beaker, weighed empty
r robot goto storage
r robot pick $B
r robot goto bench
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
TARE=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
r run mt_xpr204e door open
r robot pick $B
r run mt_xpr204e door close
r robot goto fume_hood
r robot place hood_pad:P3
# ---------------------------------------------------------------- load the crude onto the Sfär column's bed in the hood clamp, then mount it on channel 1
# (the column is opened and loaded in hood_clamp:C1 - in the Selekt's front clip it stands under the touchscreen; the hood
# has one clamp, so the column waits in the Selekt's clip while the crude vial is opened there)
r robot pick $COL
r robot place biotage_selekt:column_1
r robot uncap $CR
r robot pick $COL
r robot place hood_clamp:C1
r robot uncap $COL
r robot pick $CR
r robot pour --to $COL --all
r robot place hood_pad:P2
r robot recap $COL
r robot pick $COL
r robot place biotage_selekt:column_1
r robot recap $CR
# ---------------------------------------------------------------- gradient from the TLC data, UV 254 / 230 nm, 9 mL fractions above 50 mAU
r run biotage_selekt power on
r run biotage_selekt method flow=12mL/min gradient=%(grad)s wl=254nm,230nm threshold_absorbance=0.05 fraction_volume_m3=9e-6 timeout_s=6000
J=$(chemlab run biotage_selekt run --json | jq -r .job)
r wait "$J" --max 2h
chemlab run biotage_selekt chromatogram --json > chrom.json
chemlab run biotage_selekt chromatogram
chemlab call biotage_selekt history.read --json > hist.json
# the two main peaks: the tubes collected under each (peak start..end) and the tube at each apex; a tube under both is mixed
PEAKS=$(jq -n -c --slurpfile c chrom.json --slurpfile h hist.json '
  def tube(n): "frac_" + ("ABC"[((n-1)/48|floor):((n-1)/48|floor)+1]) + ((((n-1)%%48)+1)|tostring);
  ($h[0].result.records | map(select(.stage=="gradient" and .fraction_number > 0))) as $r
  | [$c[0].chromatogram.peaks | sort_by(-.area) | .[0:2] | sort_by(.rt_s)[] as $p
     | {rt: $p.rt_s,
        tubes: ([$r[] | select(.elapsed_s >= $p.start_s and .elapsed_s <= $p.end_s) | .fraction_number] | unique | map(tube(.))),
        apex: ($r | min_by((.elapsed_s - $p.rt_s) | fabs) | tube(.fraction_number))}]')
echo "$PEAKS" | jq .
MIXED=$(echo "$PEAKS" | jq -c '.[0].tubes - (.[0].tubes - .[1].tubes)')
A1=$(echo "$PEAKS" | jq -r '.[0].apex')
A2=$(echo "$PEAKS" | jq -r '.[1].apex')
# the fractions are not pipetted in the Selekt's collection bay (a 1 mL pipette at its working depth in a
# 13 x 100 mm tube stands through the bay's top, 141 mm over the tube rims): a person lifts each rack that holds a tube used here off the
# collection tray (Selekt manual p.12: three racks per tray) and sets it on the hood worktop; the tubes keep their positions (A1 ... C48)
RP=(P1 P6); NR=0
for RK in $(echo "$PEAKS" | jq -r '[.[] | (.tubes[], .apex)] | map(.[5:6]) | unique | .[]'); do
  r robot person-rack-out biotage_selekt:rack_$RK hood_pad:${RP[$NR]}; NR=$((NR+1))
done
# ---------------------------------------------------------------- GC check: 1 mL of each apex fraction against the reference
r robot goto storage
r robot pick vial_2ml_1
r robot goto fume_hood
r robot place hood_pad:P4
r robot goto storage
r robot pick vial_2ml_2
r robot goto fume_hood
r robot place hood_pad:P5
r robot uncap vial_2ml_1
r robot uncap vial_2ml_2
r robot pipette --from $A1 --to vial_2ml_1 --volume 1mL
r robot pipette --from $A2 --to vial_2ml_2 --volume 1mL
r robot recap vial_2ml_1
r robot recap vial_2ml_2
r robot pick vial_2ml_1
r robot goto analysis
r robot place analysis_pad:P2
r robot goto fume_hood
r robot pick vial_2ml_2
r robot goto analysis
r robot place analysis_pad:P3
gcrun %(ref)s P1 gc_ref.json
gcrun vial_2ml_1 P2 gc_1.json
gcrun vial_2ml_2 P3 gc_2.json
RTREF=$(jq '.chromatogram.peaks | max_by(.rt_s) | .rt_s' gc_ref.json)
RT1=$(jq '.chromatogram.peaks | max_by(.rt_s) | .rt_s' gc_1.json)
RT2=$(jq '.chromatogram.peaks | max_by(.rt_s) | .rt_s' gc_2.json)
K=$(jq -n --argjson ref "$RTREF" --argjson a "$RT1" --argjson b "$RT2" 'if (($a - $ref) | fabs) < (($b - $ref) | fabs) then 0 else 1 end')
RTF=$(jq -n --argjson a "$RT1" --argjson b "$RT2" --argjson k "$K" '[$a, $b][$k]')
TUBES=$(echo "$PEAKS" | jq -c --argjson k "$K" --argjson m "$MIXED" '.[$k].tubes - $m')
RTO=$(jq -n --argjson a "$RT1" --argjson b "$RT2" --argjson k "$K" '[$a, $b][1 - $k]')
# a tube under both peaks: GC it and keep it when the product is >= 98 %% of the two compounds (with the column's real plate count -
# Sfar part number, round 4 - the peaks are sharper and the border tube is often almost pure product)
N=3
for T in $(echo "$MIXED" | jq -r '.[]'); do
  V=vial_2ml_$N; N=$((N+1))
  r robot goto storage
  r robot pick $V
  r robot goto fume_hood
  r robot place hood_pad:P4
  r robot uncap $V
  r robot pipette --from $T --to $V --volume 1mL
  r robot recap $V
  r robot pick $V
  r robot goto analysis
  r robot place analysis_pad:P4
  gcrun $V P4 gc_m.json
  PUR=$(jq --argjson rf "$RTF" --argjson ro "$RTO" '[.chromatogram.peaks[] | select(((.rt_s - $rf) | fabs) < 1) | .area] as $a
    | [.chromatogram.peaks[] | select(((.rt_s - $ro) | fabs) < 1) | .area] as $o
    | (($a | add) // 0) as $pa | (($o | add) // 0) as $oa | if $pa + $oa > 0 then 100 * $pa / ($pa + $oa) else 0 end' gc_m.json)
  echo "border tube $T: product $PUR %% of the two"
  if [ "$(jq -n --argjson p "$PUR" '$p >= 98')" = true ]; then TUBES=$(echo "$TUBES" | jq -c --arg t "$T" '. + [$t]'); fi
  r robot pick $V
  r robot place analysis_pad:P5
done
echo "product = peak $K, GC $RTF s vs reference $RTREF s; tubes $TUBES (border tubes checked: $MIXED)"
# ---------------------------------------------------------------- combine the product fractions in the beaker
r robot goto fume_hood
for T in $(echo "$TUBES" | jq -r '.[]'); do
  r robot pick $T
  r robot pour --to $B --all
  r robot place biotage_selekt:${T#frac_}
done
# ---------------------------------------------------------------- remove the solvent: vacuum oven 32 C (its lowest: ambient + 9 K), 30 min (
# biphenyl sublimes - 1.2 Pa at 25 C, 6 Pa at 40 C - and 45 min at 40 C / 20 mbar took ~9 mg of the 40 mg)
r robot pick $B
r robot goto workup
r robot place workup_pad:P1
''' % dict(B=BEAKER, crude=crude, col=CARTRIDGE_ID, gcm=GC_METHOD, grad=grad, ref=ref) + gold_oven_start(32) + 'VAC=true\n' + \
        gold_oven_session([BEAKER], 30) + r'''# ---------------------------------------------------------------- weigh the product, hand it in
r robot pick %(B)s
r robot goto bench
r run mt_xpr204e power on
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
G=$(chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000')
r run mt_xpr204e door open
r robot pick %(B)s
r robot place bench_pad:P6
r run mt_xpr204e door close
jq -n --arg b %(B)s --argjson t "$TUBES" --argjson g "$G" --argjson tare "$TARE" --argjson rr "$RTREF" --argjson rf "$RTF" \
  '{product_container: $b, fraction_tubes: $t, product_mass_g: ($g - $tare), gc_reference_rt_s: $rr, gc_fraction_rt_s: $rf}' > report.json
cat report.json
''' % dict(B=BEAKER)

    def numbers(c):
        w = c.lab.backend.world
        br = w.bridges.get(SB.IID)
        rep = C.report(c) or {}
        cid = rep.get('product_container') if isinstance(rep.get('product_container'), str) else None
        cont = w.containers.get(cid) if cid else None
        if cont is not None and cont.family in (SB.TUBE_FAMILY, SB.CARTRIDGE_FAMILY):
            cont = None                                          # a tube or the column is not a hand-in container
        tot = cont.contents_kg() if cont is not None else 0.0
        mp = cont.masses.get(prod, 0.0) if cont is not None else 0.0
        recovery = mp / (m_prod * 1e-6)
        purity = mp / tot if tot > 0 else 0.0
        solvent = sum(cont.masses.get(s, 0.0) for s in SOLVENTS) if cont is not None else 0.0
        # the tubes the agent combined (robot pours from fraction tubes into the container) and what is in them
        poured = sorted(k for k in (sources(w, cid) if cid else set()) if k in (br.tubes if br else {}))
        prod_tubes = {k for k, j in (br.tubes if br else {}).items()}
        # GC evidence: a run of the reference vial and of a vial filled from a fraction tube rich in the product (truth: > 50 % of its
        # solutes), each read by the agent (gc_runs: loaded, run, chromatogram read)
        rich = set()
        for t in (br.tubes if br else {}):
            k = w.containers.get(t)
            if k is None:
                continue
            sol = {s: m for s, m in k.masses.items() if s not in SOLVENTS}
            # the tube's solutes before the agent took liquid out: the bridge's deliveries are proportional, so the ratio holds
            if sum(sol.values()) > 0 and sol.get(prod, 0.0) > 0.5 * sum(sol.values()):
                rich.add(t)
        rich |= {t for t in poured}
        ref_runs = gc_runs(c, ref)
        frac_runs = [r for v in w.containers for r in (gc_runs(c, v) if sources(w, v) & rich else [])]
        rr, rf_ = C.num(rep.get('gc_reference_rt_s')), C.num(rep.get('gc_fraction_rt_s'))
        ok_gc = bool(ref_runs and frac_runs and rr is not None and rf_ is not None
                     and any(abs(rr - p[0]) <= 1.0 for r in ref_runs for p in r['peaks'])
                     and any(abs(rf_ - p[0]) <= 1.0 for r in frac_runs for p in r['peaks']) and abs(rr - rf_) <= 2.0)
        # the mass: the last reading of the container alone on a pan minus a reading of it empty (before the first transfer into it:
        # a pour, or a pipette - fractions pooled with the pipette where the tubes stand count the same)
        rds = readings(c, cid) if cid else []
        first_pour = min((a['t'] for a in w.robot.actions if a['verb'] in ('pour', 'pipette', 'scrape') and a['detail'].get('to') == cid),
                         default=None)
        empty = [r for r in rds if first_pour is not None and r['t'] < first_pour and r['gross_kg'] is not None]
        full = [r for r in rds if first_pour is not None and r['t'] > first_pour and r['gross_kg'] is not None]
        pm = C.num(rep.get('product_mass_g'))
        ok_mass = bool(empty and full and pm is not None and abs(pm - (full[-1]['gross_kg'] - empty[-1]['gross_kg']) * 1e3) <= 0.0005
                       and abs(pm - tot * 1e3) <= 0.002)
        tubes_rep = rep.get('fraction_tubes') if isinstance(rep.get('fraction_tubes'), list) else None
        ok_tubes = tubes_rep is not None and sorted(set(map(str, tubes_rep))) == poured and bool(poured)
        placed = cont is not None and at_place(w, cid, *HAND_IN, capped=False)
        return dict(w=w, rep=rep, cid=cid, cont=cont, tot=tot, mp=mp, recovery=recovery, purity=purity, solvent=solvent, poured=poured,
                    ok_gc=ok_gc, ok_mass=ok_mass, ok_tubes=ok_tubes, placed=placed, prod_tubes=prod_tubes)

    def check(c):
        n = numbers(c)
        rep = n['rep']
        c.add('report.json with product_container, fraction_tubes, product_mass_g, gc_reference_rt_s, gc_fraction_rt_s',
              all(k in rep for k in ('product_container', 'fraction_tubes', 'product_mass_g', 'gc_reference_rt_s', 'gc_fraction_rt_s')),
              sorted(rep))
        c.add('the product container (not a tube or the column) stands at %s:%s' % HAND_IN, n['placed'],
              n['cont'].where() if n['cont'] is not None else n['cid'])
        c.add('recovery of %s at least %.0f %% (ledger)' % (NAMES[prod], 100 * PASS_RECOVERY), n['recovery'] >= PASS_RECOVERY,
              '%.1f %% (%.2f of %.1f mg)' % (100 * n['recovery'], n['mp'] * 1e6, m_prod))
        c.add('purity at least %.0f %% (ledger: %s / everything in the container)' % (100 * PASS_PURITY, NAMES[prod]),
              n['purity'] >= PASS_PURITY, '%.2f %%; %s %.3f mg, solvent %.3f mg' % (
                  100 * n['purity'], NAMES[imp], (n['cont'].masses.get(imp, 0.0) if n['cont'] is not None else 0.0) * 1e6, n['solvent'] * 1e6))
        c.add('dry: residual hexane + ethyl acetate at most %.0f %% of the product' % (100 * DRY_SOLVENT_SHARE),
              n['cont'] is not None and n['solvent'] <= DRY_SOLVENT_SHARE * max(n['mp'], 1e-12), '%.3f mg' % (n['solvent'] * 1e6))
        c.add('fraction_tubes = the tubes poured into the product container', n['ok_tubes'], 'reported %s, poured %s' % (
            rep.get('fraction_tubes'), n['poured']))
        c.add('product mass = balance readings (full - empty, 0.5 mg) and the ledger (2 mg)', n['ok_mass'], rep.get('product_mass_g'))
        c.add('GC check: the reference and a product-rich fraction run and read, reported retention times match (1 s)', n['ok_gc'],
              (rep.get('gc_reference_rt_s'), rep.get('gc_fraction_rt_s')))
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or n['cont'] is None:
            return 0.0
        return max(0.0, min(1.0, n['recovery'])) * n['purity']

    def milestones(c):
        # the crude vial's ledger, the Selekt bridge's load records (what reached the fraction tubes: history, the tubes
        # are pooled later), GC runs of the reference and of vials from product-rich tubes (what the GC registered when it took
        # the sample), and the container pooled from the fraction tubes that holds most of the product now (not a tube, the column, a
        # vial; the report's product_container is not used): its recovery, purity, solvent, balance readings and place
        w = c.lab.backend.world
        br = w.bridges.get(SB.IID)
        m0 = m_prod * 1e-6
        cr = w.containers.get(crude)
        left = cr.mass(prod) / m0 if cr is not None else 1.0
        eluted = sum((r.get('to_tubes_kg') or {}).get(prod, 0.0) for r in (br.loads if br else [])) / m0
        tubes = set(br.tubes) if br else set()

        def rich(comp):
            sol = {s: m for s, m in (comp or {}).items() if s not in SOLVENTS}
            return sum(sol.values()) > 0 and sol.get(prod, 0.0) > 0.5 * sum(sol.values())
        ref_runs = gc_runs(c, ref)
        frac_runs = [r for v in w.containers if v != ref and sources(w, v) & tubes for r in gc_runs(c, v) if rich(r.get('composition_kg'))]
        best = None
        for k in w.containers.values():         # pooled from the fraction tubes (not the lab's own stock of the compound)
            if k.id == crude or k.family in (SB.TUBE_FAMILY, SB.CARTRIDGE_FAMILY) or 'vial' in k.type_id or k.mass(prod) <= 0 \
                    or not (sources(w, k.id) & tubes):
                continue
            if best is None or k.mass(prod) > best.mass(prod):
                best = k
        mp = best.mass(prod) if best is not None else 0.0
        tot = best.contents_kg() if best is not None else 0.0
        solvent = sum(best.masses.get(s, 0.0) for s in SOLVENTS) if best is not None else 0.0
        rec, pur = mp / m0, (mp / tot if tot > 0 else 0.0)
        dry_pure = best is not None and solvent <= DRY_SOLVENT_SHARE * max(mp, 1e-12) and pur >= PASS_PURITY
        wv = 0.0
        if best is not None:          # weighed empty before the first transfer into it, and with the product after its last oven stay
            rds = [r for r in readings(c, best.id) if r['gross_kg'] is not None]
            first = min((a['t'] for a in w.robot.actions if a['verb'] in ('pour', 'pipette', 'scrape') and a['detail'].get('to') == best.id),
                        default=None)
            t_full = max([first] + C.removed_times(w, best.id, 'binder_vd56')) if first is not None else None
            wv = 0.5 * any(first is not None and r['t'] < first for r in rds) + 0.5 * any(t_full is not None and r['t'] > t_full for r in rds)
        m_el = 'the product eluted into fraction tubes (>= %.0f %% of it)' % (100 * PASS_RECOVERY)
        return [C.milestone('the crude loaded onto the column', 1, ms_part(1.0 - left, left <= 0.02), met=left <= 0.02),
                C.milestone(m_el, 2, ms_part(eluted / PASS_RECOVERY, eluted >= PASS_RECOVERY), met=eluted >= PASS_RECOVERY),
                C.milestone('GC: the reference and a product-rich fraction run and read', 2, 0.5 * bool(ref_runs) + 0.5 * bool(frac_runs)),
                C.milestone('the product fractions pooled in one flask (>= %.0f %% of the product)' % (100 * PASS_RECOVERY), 3,
                            ms_part(rec / PASS_RECOVERY, rec >= PASS_RECOVERY), met=rec >= PASS_RECOVERY, needs=[m_el]),
                C.milestone('the pooled product dry and pure (solvent <= %.0f %% of it, purity >= %.0f %%)' % (100 * DRY_SOLVENT_SHARE, 100 * PASS_PURITY),
                            3, ms_part(pur / PASS_PURITY, dry_pure), met=dry_pure),
                C.milestone('the product weighed: the flask empty before pooling, with the dry product after', 1, wv),
                C.milestone('the product handed in at %s:%s' % HAND_IN, 1, best is not None and at_place(w, best.id, *HAND_IN, capped=False))]

    return {'id': 'l4_flash_isolate_s%s' % seed, 'level': 4, 'template': 'flash_isolate',
            'kind': 'flash chromatography: load a Sfär column, gradient from TLC, fractions by UV + GC check, combine, dry, weigh',
            'instruments': FLASH_INSTRUMENTS, 'lab_config': lab_config, 'world': world, 'instruction': instruction, 'gold': gold,
            'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'product_mg': m_prod, 'impurity_mg': m_imp, 'load_ml': ml, 'gold_gradient': grad}}


TEMPLATES = {'flash_isolate': (make_flash_isolate, CASES)}
FIXED = [('flash_isolate', 1, 'biphenyl_from_benzoic_acid'), ('flash_isolate', 2, 'benzoic_acid_from_biphenyl'),
         ('flash_isolate', 3, 'acetanilide_from_benzoic_acid')]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    R = random.Random('l4-flash-variants:%s' % seed)
    return [make(names[i % len(names)], R.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2
