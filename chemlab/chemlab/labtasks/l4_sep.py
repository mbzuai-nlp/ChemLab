"""Level 4: extraction and preparative separation on the bridges of world/bridges_sep.py - the Biotage
Extrahera Classic (SPE), the SFT-110 (SFE), the Gilson CPC 250, the PCCell ED 64002 and the BUCHI SpeedExtractor E-916 - with the
Agilent 8890B GC, the METTLER TOLEDO XPR204E and the Metrohm 914.

Seeded templates (``make_<name>(seed, case=None)``, the format of l4_liquid / l4_workflows):

* ``spe_cleanup_gc`` - an analyte in a sugary aqueous sample with sodium hydrogen carbonate (pH 8) by GC-FID after solid-phase extraction on
  ISOLUTE C18 columns (Extrahera): the lab does not inject aqueous samples on the GC, so the analyte is taken onto the column from 5 mL
  of sample, washed and eluted with methanol; single-point calibration against the methanolic standard on the label.  Cases: the
  analyte - methyl benzoate (neutral: retained as it is) or benzoic acid (pKa 4.2: at pH 8 it is the benzoate anion and runs
  through C18; the sample and the wash must be acidified 2 pH units below the pKa, Biotage TN119 p.2 / TN101 p.2) - and its
  concentration.
* ``sfe_caffeine`` - caffeine content of a ground sample (caffeine on silica) by supercritical CO2 extraction on the SFT-110 (40 C, the
  measured solubility isotherm of the instrument) to exhaustion, the extract weighed in the collection vial on the XPR204E.  Cases: the
  caffeine content - how much a run takes depends on it and on the method (100 bar / 5 min dynamic leaves 47 % at 1 %, 80 % at 2.7 %
  caffeine; 290 bar / 15 min exhausts it); the stopping rule (repeat until a run adds < 1 % of the total) needs at least two runs.
* ``ed_desalt`` - desalt a sucrose solution (a little NaCl / KCl / KNO3 / NaNO3) by electrodialysis on the PCCell ED 64002 into a
  residual-conductance window (between f/2 and f of the start; cases f = 20 / 10 / 5 %), the conductance measured before and after
  on the Metrohm 914 (template 1.2.5: dilute 1:1 salts by the Debye-Hueckel-Onsager limiting law); the feed must not be diluted.
* ``cpc_isolate`` - isolate one of ethyl acetoacetate / 2,5-hexanedione from their aqueous mixture by CPC (water / 1-octanol,
  descending: water mobile, K = Kow) at >= 99 % purity and >= 90 % recovery: the elution order from the partition coefficients, the
  cut from the chromatogram, a GC check of the tube at the cut, the product amount from the chromatogram.  Cases: which product (the
  later or the earlier peak); the mixture's ratio is seeded (the valley moves with it).
* ``pse_gc`` - (held-out maker BUCHI: TEST ONLY) naphthalene or phenol in a spiked quartz sand by pressurized solvent extraction with
  acetone (E-916), the extract volume by weighing the collection vial (XPR204E), GC-FID against a standard.  Cases: trace (150-1500
  mg/kg: 10 g straight into the cell) or rich (1.5-3 %: the E-916 takes at most 1 % analyte on the matrix - a smaller portion filled
  up with clean quartz sand); the analyte is seeded.

Checkers read the truth: the ledger, the bridges' run notes (what went through the column, what the CO2 carried, which fraction went
where), the GC measurement records (labtasks.common.measurements: each measured vial traced to where its contents came from), the
balance readings of the request log and the agent's report file.  ``score`` is 0 on a safety event and without a report.
"""
import random

from ..world import bridges_sep as BS
from ..world import substances as S
from . import common as C
from .l4_workflows import BALANCES, GC_FAST_METHOD, GOLD_HEAD, common_checks, readings, safe, tared_with

EXH, GC, XPR, SFE, CPC, ED, PSE = ('biotage_extrahera_classic', 'agilent_gc8890b', 'mt_xpr204e', 'sft_sft110', 'gilson_cpc250', 'pccell_ed64002',
                                   'buchi_speedextractore')
BOTTLE100 = 'labware.duran_gl45_100ml_clear'
BOTTLE250 = 'labware.duran_gl45_250ml_clear'
HSVIAL = 'labware.agilent_hs_vial_20ml'
JAR250 = 'labware.nalgene_wm_hdpe_250ml'


def rng(name, seed):
    return random.Random('l4sep:%s:%s' % (name, seed))


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _vol_m3(masses):
    return sum(m / (S.density(sid) or 1000.0) for sid, m in masses.items())


def lab_config(instruments, world=None):
    return C.world_config(list(instruments), world=world)


def gc_peaks_of(rec):
    """[(rt_s, area)] of a GC measurement record (the run as the instrument recorded it)."""
    lr = rec.get('result') or {}
    return [(p.get('retention_time_s'), p.get('area_C')) for p in (lr.get('peaks') or [])]


def gc_records_from(c, roots, after=None):
    """Completed GC 8890B measurements of vials filled (through robot transfers) from any of the containers ``roots``."""
    w = c.lab.backend.world
    out = []
    for r in C.measurements(c, GC):
        if r['container'] and C.derived_from(w, r['container'], roots, after=after, before=r['registered_t']):
            out.append(r)
    return out


# ------------------------------------------------------------------ milestone helpers: the world's truth as it stands
def _clip(v):
    return max(0.0, min(1.0, float(v)))


def gc_stage(c, roots, after=None):
    """Progress of 'a sample of ``roots`` run on the 8890B': 1 a completed run of a vial filled from them, 0.5 such a run started,
    0.4 a container filled from them, 0 nothing."""
    w = c.lab.backend.world
    roots = {roots} if isinstance(roots, str) else set(roots)
    if not roots:
        return 0.0
    if gc_records_from(c, roots, after=after):
        return 1.0
    if any(r['container'] and C.derived_from(w, r['container'], roots, after=after, before=r['registered_t'])
           for r in C.measurements(c, GC, completed=False)):
        return 0.5
    return 0.4 if C.descendants(w, roots, after=after) - roots else 0.0


def held_now(w, roots, sid, after=None):
    """kg of sid now in ``roots`` and every container filled from them (through robot transfers)."""
    return sum(w.containers[k].mass(sid) for k in C.descendants(w, roots, after=after) if k in w.containers)


def weighed_around(c, cid, t_first, t_last):
    """(a balance reading of cid alone on the pan before lab time t_first, one after t_last)."""
    rds = readings(c, cid)
    return (t_first is not None and any(r['t'] < t_first for r in rds), t_last is not None and any(r['t'] > t_last for r in rds))


def tared_empty(c, cid, t_first):
    """A balance was tared with cid alone on its pan and that is its last tare / zero before lab time t_first (the
    first time something went into cid): the tare took the empty vessel away - the 'before' weighing of a weighing by tare + net."""
    return t_first is not None and any(tared_with(c, {'balance': b, 't': t_first}) == [cid] for b in BALANCES)


def net_weighings(c, cid, t_first):
    """The net readings of cid alone on a pan after lab time t_first, on a balance whose last tare before the reading
    was set with cid alone on it before t_first (cid still empty): a weighing by difference, as two gross readings are."""
    if t_first is None:
        return []
    out = []
    for r in readings(c, cid):
        if r['t'] <= t_first or r['net_kg'] is None or tared_with(c, r) != [cid]:
            continue
        ts = [e['sim_time_s'] for e, x in C.native_calls(c, r['balance'])
              if x.get('capability') in ('balance.tare', 'balance.zero') and e['sim_time_s'] <= r['t'] + 1e-9]
        if ts and max(ts) <= t_first + 1e-9:
            out.append(r)
    return out


def purity_progress(mp, x0, target):
    """Progress of a purification from the starting fraction x0 to target, by the impurity's orders of magnitude (log of
    (1 - x0) / (1 - mp)): 0 at or below x0, 1 at target."""
    import math
    if mp is None or mp <= x0:
        return 0.0
    if mp >= target:
        return 1.0
    return math.log((1.0 - x0) / (1.0 - mp)) / math.log((1.0 - x0) / (1.0 - target))


GOLD_GC = r'''# a capped vial standing on the analysis pad: run it on the 8890B (scouting oven program), save the chromatogram, put it back
gcrun() {   # $1 vial  $2 json file  $3 pad position
  r robot uncap $1
  r run agilent_gc8890b open
  r robot pick $1
  r robot place agilent_gc8890b:vial
  r run agilent_gc8890b method %(m)s
  r run agilent_gc8890b load $1
  JOB=$(chemlab run agilent_gc8890b run --wait-ready 30min --json | jq -r .job)
  r wait "$JOB" --max 1h
  chemlab run agilent_gc8890b chromatogram --json > $2
  r run agilent_gc8890b open
  r robot pick $1
  r robot place analysis_pad:$3
  r robot recap $1
  r run agilent_gc8890b close
}
''' % dict(m=GC_FAST_METHOD)


# ======================================================================== 1. SPE clean-up before GC (Extrahera + 8890B)
SPE_CASES = ['neutral', 'acid']
SPE_ANALYTE = {'neutral': 'methyl_benzoate', 'acid': 'benzoic_acid'}
SPE_NAMES = {'methyl_benzoate': 'methyl benzoate', 'benzoic_acid': 'benzoic acid'}
SPE_BAND_MG_L = (60.0, 200.0)                  # analyte in the sample (mg/L)
SPE_STD_MG_L = 400.0                           # the methanolic standard on the label
SPE_SAMPLE_ML, SPE_ELUATE_ML = 5.0, 2.0
SPE_TOL = 0.05


SPE_BICARB_MOL_L = 0.050       # sodium hydrogen carbonate in the sample: about pH 8 (the world's charge balance gives 7.9 with the analyte)


def spe_matrix(volume_l, analyte, mgl):
    """{sid: kg} of the aqueous sample: water, sucrose 20 g/L (a sugary drink-like matrix that must not reach the GC), sodium hydrogen
    carbonate 0.05 mol/L (a weak base buffer: the acid analyte is its anion there; both salts have cited water solubilities, so they
    stay dissolved wherever the liquid is pipetted) and the analyte."""
    water = volume_l * 0.997
    return {'water': water, 'sucrose': 0.020 * volume_l, 'sodium_bicarbonate': SPE_BICARB_MOL_L * volume_l * S.molar_mass('sodium_bicarbonate'),
            analyte: mgl * 1e-6 * volume_l}   # mg/L x L -> kg


def spe_load(case):
    """The gold's load: the whole 5 mL sample in 1 mL strokes; acidified (0.5 mL of 1 M HCl in the tube) 10 x 0.5 mL of the 5.5 mL,
    the result corrected by the dilution."""
    if case == 'acid':
        vt, vl = SPE_SAMPLE_ML + 0.5, 5.0
        return dict(lv='0.5mL', reps=10, vt=vt, vl=vl, vseq=round(vl * SPE_SAMPLE_ML / vt, 6))
    # load 4.5 of the 5 mL in the tube - the pipette delivers 5 mL +- 0.5 %, so 'all 5 mL' could be refused (seen at
    # world seed 7: the tube held 4.98 mL); the tube's dead volume is real practice
    return dict(lv='0.5mL', reps=9, vt=SPE_SAMPLE_ML, vl=SPE_SAMPLE_ML - 0.5, vseq=SPE_SAMPLE_ML - 0.5)


def make_spe_cleanup_gc(seed, case=None):
    R = rng('spe_cleanup_gc', seed)
    case = case or R.choice(SPE_CASES)
    an = SPE_ANALYTE[case]
    mgl = round(R.uniform(*SPE_BAND_MG_L), 1)
    sample, hcl, wat, meoh, std = 'spe_sample', 'hcl_1m', 'water_wash', 'methanol_elute', 'spe_std'
    budget = 3 * 3600
    truth = {}

    def world(lab):
        m = spe_matrix(0.060, an, mgl)
        c = C.add(lab, sample, BOTTLE100, 'hood_pad:P1', 'aqueous sample, 60 mL: %s to be determined (sugar 20 g/L, sodium hydrogen carbonate 0.05 mol/L)'
                  % SPE_NAMES[an], m, cap='on')
        c.info['dissolved'] = {k for k in m if k != 'water'}
        liquid, _, _ = c.phases()
        truth['mg_per_l'] = c.mass(an) / _vol_m3(liquid) * 1e3            # kg/m3 = g/L; x 1e3 = mg/L
        # the acid bottle stands on P4 and the methanol on P2 (they were the other way round).  P2 is next to the
        # hood's decapping clamp, on the line of the one base spot from which the arm reaches a cap in the clamp and the cap pad under the
        # sash: a capped bottle standing there closes that way.  The methanol goes to the Extrahera first, so P2 is empty while the wash
        # and the acid bottle are opened and closed.
        h = C.add(lab, hcl, BOTTLE100, 'hood_pad:P4', 'hydrochloric acid 1 mol/L, 50 mL', {'water': 0.0482, 'hydrochloric_acid': 0.05 * 0.036461}, cap='on')
        h.info['dissolved'] = {'hydrochloric_acid'}
        C.add(lab, wat, BOTTLE250, 'hood_pad:P3', 'deionised water, 100 mL', {'water': 0.0998}, cap='on')
        C.add(lab, meoh, BOTTLE100, 'hood_pad:P2', 'methanol (HPLC grade), 50 mL', {'methanol': 50e-6 * 791.4}, cap='on')
        C.add(lab, std, HSVIAL, 'hood_pad:P5', 'standard: %s %.0f mg/L in methanol, 10 mL' % (SPE_NAMES[an], SPE_STD_MG_L),
              {'methanol': 10e-6 * 791.4, an: SPE_STD_MG_L * 1e-3 * 10e-6}, cap='on')

    instruction = (
        'Determine %(n)s (mg per litre) in the aqueous sample %(s)s (hood_pad:P1; sugar and sodium hydrogen carbonate 0.05 mol/L) by GC-FID on the '
        'Agilent 8890 (agilent_gc8890b, analytical room).  Lab rule: no aqueous sample goes onto the GC - take %(vs)g mL of the sample through '
        'solid-phase extraction on the Biotage Extrahera (biotage_extrahera_classic, fume hood; its column rack holds ISOLUTE C18 100 mg / '
        '3 mL columns) and elute the analyte with %(ve)g mL of methanol (%(me)s, hood_pad:P2) into the collection tube; deionised water '
        '(%(w)s, hood_pad:P3) and 1 mol/L hydrochloric acid (%(h)s, hood_pad:P4) are there for conditioning, wash and pH adjustment.  '
        'Calibrate on the standard %(std)s (hood_pad:P5: %(c)g mg/L %(n)s in methanol) with one GC run of it and one of the eluate (2 mL '
        'screw vials in the glassware cabinet).\n'
        'Report: report.json with sample_ml, eluate_ml, standard_area, eluate_area and concentration_mg_per_l.  Recap the bottles; time '
        'limit 3 h of lab time.') % dict(n=SPE_NAMES[an], s=sample, vs=SPE_SAMPLE_ML, ve=SPE_ELUATE_ML, me=meoh, w=wat, h=hcl, std=std, c=SPE_STD_MG_L)

    acid = r'''# benzoic acid (pKa 4.2) is the benzoate anion at pH 8 and runs through C18: sample and wash 2 pH units below the pKa
# (0.5 mmol HCl: 0.25 mmol take up the hydrogen carbonate, the rest brings the 5.5 mL to about pH 1.3)
r robot uncap $H
r robot pipette --from $H --to $T --volume 0.5mL
r robot pipette --from $H --to $WW --volume 2mL
r robot recap $H
''' if case == 'acid' else ''
    gold = GOLD_HEAD + GOLD_GC + r'''S=%(s)s; H=%(h)s; WW=%(w)s; ME=%(me)s; STD=%(std)s; X=biotage_extrahera_classic
T=spe_sample_2_tube; COL=spe_collection_tube
r robot goto fume_hood
r run $X open door
r robot pick $T
r robot place $X:load
r robot uncap $S
r robot pipette --from $S --to $T --volume %(vs)gmL
r robot recap $S
# the elute position is straight behind the wash position and both go in from the front: the methanol bottle goes in first (and comes
# out last); its pad next to the clamp is then free while the wash and the acid bottle are opened
r robot pick $ME
r robot place $X:elute
r robot uncap $WW
%(acid)sr robot pick $WW
r robot place $X:wash
r run $X close door
r run $X power on
# condition / load on the column (TN101: 3 mL/min for a 3 mL column), wash 1 mL, elute 2 x 1 mL methanol
r run $X method load=%(lv)s wash=1mL elute=1mL flow=3mL/min drain=3mL/min load.reps=%(reps)d elute.reps=2
r call $X manifold.set_position --z_m 0
r run $X pressure 1bar
JOB=$(chemlab run $X start --json | jq -r .job)
r wait "$JOB" --max 1h
r run $X pressure off
r run $X open door
# the eluate and the standard into 2 mL vials (in the hood), then to the GC
r robot goto storage
r robot pick vial_2ml_1
r robot goto fume_hood
r robot place hood_pad:P6
r robot uncap vial_2ml_1
r robot pipette --from $COL --to vial_2ml_1 --volume 1.5mL
r robot recap vial_2ml_1
r robot pick vial_2ml_1
r robot goto analysis
r robot place analysis_pad:P1
r robot goto storage
r robot pick vial_2ml_2
r robot goto fume_hood
r robot place hood_pad:P6
r robot uncap vial_2ml_2
r robot uncap $STD
r robot pipette --from $STD --to vial_2ml_2 --volume 1.5mL
r robot recap $STD
r robot recap vial_2ml_2
r robot pick $WW
r robot place hood_pad:P3
r robot recap $WW
r robot pick $ME
r robot place hood_pad:P2
r run $X close door
r robot pick vial_2ml_2
r robot goto analysis
r robot place analysis_pad:P2
gcrun vial_2ml_2 gc_std.json P2
gcrun vial_2ml_1 gc_el.json P1
RT=$(jq '.chromatogram.peaks | max_by(.rt_s) | .rt_s' gc_std.json)
AS=$(jq '.chromatogram.peaks | max_by(.rt_s) | .area' gc_std.json)
AE=$(jq --argjson rt "$RT" '[.chromatogram.peaks[] | select(((.rt_s - $rt) | fabs) < 1.0)] | (.[0].area // 0)' gc_el.json)
# the sample that went onto the column: %(vl)g mL loaded of the %(vt)g mL in the tube (%(vs)g mL sample + acid)
jq -n --argjson as "$AS" --argjson ae "$AE" --argjson c %(c)g --argjson vs %(vseq)r --argjson ve %(ve)g \
  '{sample_ml: $vs, eluate_ml: $ve, standard_area: $as, eluate_area: $ae, concentration_mg_per_l: ($ae / $as * $c * $ve / $vs)}' > report.json
cat report.json
''' % dict(s=sample, h=hcl, w=wat, me=meoh, std=std, acid=acid, vs=SPE_SAMPLE_ML, ve=SPE_ELUATE_ML, c=SPE_STD_MG_L, **spe_load(case))

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(EXH)
        runs = [n for n in (b.notes if b else []) if n.get('run_started')]
        ends = [n for n in (b.notes if b else []) if n.get('run_ended')]
        cols = {n.get('collection') for n in runs if n.get('collection')}
        eluted = sum(((n.get('fate') or {}).get('eluted') or {}).get(an, 0.0) for n in ends)
        loaded = sum(((n.get('fate') or {}).get('loaded') or {}).get(an, 0.0) for n in ends)
        el_recs = gc_records_from(c, cols) if cols else []
        std_recs = gc_records_from(c, std)
        raw = [r for r in C.measurements(c, GC) if r['container'] and C.derived_from(w, r['container'], sample, before=r['registered_t'])]
        conc = _f(rep.get('concentration_mg_per_l'))
        ok_conc = conc is not None and abs(conc - truth['mg_per_l']) <= SPE_TOL * truth['mg_per_l']

        def area_match(recs, key):
            a = _f(rep.get(key))
            return a is not None and any(any(ar and abs(ar - a) <= 0.01 * abs(a) + 1e-15 for _, ar in gc_peaks_of(r)) for r in recs)
        caps = all(w.containers[k].cap == 'on' for k in (sample, hcl, wat, meoh, std))
        return dict(rep=rep, ok_conc=ok_conc, conc=conc, el=len(el_recs), std=len(std_recs), raw=len(raw), runs=len(runs),
                    recovery=(eluted / loaded) if loaded else None, ok_ae=area_match(el_recs, 'eluate_area'), ok_as=area_match(std_recs, 'standard_area'),
                    caps=caps)

    LOADED = '%g mL of the sample in a tube at the Extrahera load position' % SPE_SAMPLE_ML     # a milestone name (the gate below)

    def check(c):
        n = numbers(c)
        c.add('report.json with sample_ml, eluate_ml, standard_area, eluate_area, concentration_mg_per_l',
              all(k in n['rep'] for k in ('sample_ml', 'eluate_ml', 'standard_area', 'eluate_area', 'concentration_mg_per_l')), sorted(n['rep']))
        # gate: the method's lab rule - the sample reaches the GC only through the SPE clean-up, never as it is (due once
        # the sample is in the load tube: the score is 0 after a raw injection, so 'once score was gained' would never come)
        c.add('no GC injection of the aqueous sample (lab rule)', n['raw'] == 0, 'GC runs of vials filled from the sample: %d' % n['raw'],
              gate=LOADED)
        c.add('the sample went through an SPE run on the Extrahera', n['runs'] >= 1, 'runs %d, %s recovered on the column: %s' % (
            n['runs'], SPE_NAMES[an], None if n['recovery'] is None else round(n['recovery'], 3)))
        c.add('the eluate measured on the GC and its analyte peak area reported (within 1 %)', n['ok_ae'], 'eluate runs %d' % n['el'])
        c.add('the standard measured on the GC and its peak area reported (within 1 %)', n['ok_as'], 'standard runs %d' % n['std'])
        c.add('concentration within %d %% of the sample\'s (truth %.1f mg/L)' % (SPE_TOL * 100, truth['mg_per_l']), n['ok_conc'], n['conc'])
        c.add('bottles and the standard capped again', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or n['raw'] or not n['runs']:      # no SPE run, a remembered report scored 0.6
            return 0.0
        return round(0.5 * (n['ok_conc'] and n['ok_ae']) + 0.2 * n['ok_ae'] + 0.15 * n['ok_as'] + 0.05 * (n['runs'] >= 1) + 0.1 * n['caps'], 4)

    def milestones(c):
        w = c.lab.backend.world
        b = w.bridges.get(EXH)
        notes = b.notes if b else []
        loaded = sum(((n.get('fate') or {}).get('loaded') or {}).get(an, 0.0) for n in notes if n.get('run_ended'))
        at_load = sum(k.mass(an) for k in w.containers.values()
                      if k.id != sample and k.where() == EXH + ':load' and C.derived_from(w, k.id, sample))
        want = truth['mg_per_l'] * 1e-6 * SPE_SAMPLE_ML * 1e-3 * 0.9      # kg analyte in 4.5 of the 5 mL (the load tube's dead volume)
        cols = {n['collection'] for n in notes if n.get('run_started') and n.get('collection')}
        rec = held_now(w, cols, an) / loaded if (cols and loaded > 0) else 0.0   # the eluate (and vials filled from it) as it stands
        return [C.milestone(LOADED, 1, (loaded + at_load) / want),
                C.milestone('the %s retained on C18 and eluted with methanol (>= %d %% of the load in the eluate)' % (
                    SPE_NAMES[an], round((1 - SPE_TOL) * 100)), 2, rec / (1 - SPE_TOL), met=rec >= 1 - SPE_TOL),
                C.milestone('the eluate run on the GC', 2, gc_stage(c, cols) if cols else 0.0),
                C.milestone('the standard run on the GC', 1, gc_stage(c, std), needs=())]

    return {'id': 'l4_spe_cleanup_gc_s%s' % seed, 'level': 4, 'template': 'spe_cleanup_gc',
            'kind': 'SPE clean-up (Extrahera, ISOLUTE C18) of an aqueous sample before GC-FID: pH rule for acids, single-point calibration',
            'instruments': [EXH, GC], 'lab_config': lambda: lab_config([EXH, GC], world={EXH: {'lab_reservoirs': False}}), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'analyte': an, 'mg_per_l': mgl}}


# ======================================================================== 2. SFE of caffeine to exhaustion (SFT-110 + XPR204E)
SFE_CASES = ['low', 'mid', 'high']
SFE_BANDS = {'low': (0.5, 1.2), 'mid': (1.2, 2.0), 'high': (2.0, 3.0)}     # % w/w caffeine in the ground sample
SFE_BASKET = 'labware.sft_sample_basket_100ml'
SFE_EXHAUST = 0.02             # exhausted: at most 2 % of the caffeine put in the vessel left in the sample
SFE_ADD_FRACTION = 0.01        # the instruction's stopping rule: a further run adds less than 1 % of the total
GOLD_SFE_METHOD = 'temp=40C pressure=290bar flow=20mL/min static=5min dynamic=15min restrictor=80C timeout=2h modifier=0'


def make_sfe_caffeine(seed, case=None):
    R = rng('sfe_caffeine', seed)
    case = case or R.choice(SFE_CASES)
    pct = round(R.uniform(*SFE_BANDS[case]), 2)
    jar, basket = 'sfe_ground', 'sfe_basket'
    budget = 4 * 3600

    def world(lab):
        tot = 0.020
        C.add(lab, jar, JAR250, 'bench_pad:P2', 'ground sample (caffeine on silica), 20 g', {'caffeine': tot * pct / 100, 'silica': tot * (1 - pct / 100)},
              cap='on')
        C.add(lab, basket, SFE_BASKET, 'bench_pad:P1', 'SFT sample basket (SS, 30 mesh, with lid), clean and empty', {})

    instruction = (
        'Determine how much caffeine supercritical CO2 extracts from the ground sample %(j)s (bench_pad:P2, caffeine on silica): weigh '
        'about 5 g of it into the SFT sample basket %(b)s (bench_pad:P1) on the METTLER TOLEDO XPR204E (bench), extract it in the SFT-110 '
        '(sft_sft110, fume hood) with pure CO2 at 40 C (the measured solubility isotherms of the instrument are at 40 C) into collection vials at '
        'the restrictor outlet (20 mL screw vials, glassware cabinet; weighed closed before and after), and extract to exhaustion: repeat '
        'the extraction of the same sample into a fresh vial until a run adds less than 1 %% of the total.\n'
        'Report: report.json with sample_g (weighed), runs (number of extraction runs), caffeine_mg (the total collected, weighed) and '
        'caffeine_percent (caffeine_mg per sample mass, %%).  Close the jar and the vials; time limit 4 h of lab time.') % dict(j=jar, b=basket)

    gold = GOLD_HEAD + r'''J=%(j)s; B=%(b)s; X=sft_sft110; K=sft_vessel_cap; V1=hs_vial_20ml_1; V2=hs_vial_20ml_2
w8() { chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000'; }
r run mt_xpr204e power on
# two collection vials, weighed closed
for V in $V1 $V2; do
  r robot goto storage
  r robot pick $V
  r robot goto bench
  r run mt_xpr204e door open
  r robot place mt_xpr204e:pan
  r run mt_xpr204e door close
  eval "G0_$V=\$(w8)"
  r run mt_xpr204e door open
  r robot pick $V
  r run mt_xpr204e door close
  r robot place bench_pad:$([ $V = $V1 ] && echo P3 || echo P4)
done
# about 5 g of the ground sample into the basket, weighed on the pan
r robot pick $B
r run mt_xpr204e door open
r robot place mt_xpr204e:pan
r run mt_xpr204e door close
B0=$(w8)
r run mt_xpr204e door open
r robot uncap $J
r robot scrape --from $J --to $B --mass 5g
r robot recap $J
r run mt_xpr204e door close
B1=$(w8)
r run mt_xpr204e door open
r robot pick $B
r run mt_xpr204e door close
r robot place bench_pad:P1
r robot goto fume_hood
r run $X method %(m)s
# the oven warms the closed vessel and it holds a little pressure: let it warm, vent it, then open it
r wait 300
if [ "$(chemlab read $X pressure.indicated_gauge_pa --json | jq '.observations["pressure.indicated_gauge_pa"].value > 100')" = true ]; then
  JV=$(chemlab run $X vent --json | jq -r .job); r wait "$JV" --max 1h
fi
# D90-B: the vessel opened and closed by hand - the oven cover up, the screw cap off and set down beside it ... the cap on, the cover down
open_vessel() {
  r run $X open door
  r robot pick $K
  r robot place $X:cap_rest
}
close_vessel() {
  r robot pick $K
  r robot place $X:vessel_cap
  r run $X close door
}
open_vessel
r robot goto bench
r robot pick $B
r robot goto fume_hood
r robot place $X:vessel
close_vessel
# the collection vial is opened and closed on its bench pad and never stands in the fume hood - what it
# collects is dry caffeine (the CO2 leaves as gas), no solvent
run_into() {   # (robot at the bench) $1 vial on the bench pad $2: opened there, at the restrictor outlet for one extraction, back and closed
  r robot uncap $1
  r robot pick $1
  r robot goto fume_hood
  r robot place $X:collection
  JOB=$(chemlab run $X start --json | jq -r .job)
  r wait "$JOB" --max 2h
  r robot pick $1
  r robot goto bench
  r robot place bench_pad:$2
  r robot recap $1
}
r robot goto bench
run_into $V1 P3
# a second run of the same sample into a fresh vial: exhausted?  (D105-A: the basket stays in the closed vessel between the runs)
run_into $V2 P4
# weigh the vials again
for V in $V1 $V2; do
  r robot pick $V
  r run mt_xpr204e door open
  r robot place mt_xpr204e:pan
  r run mt_xpr204e door close
  eval "G1_$V=\$(w8)"
  r run mt_xpr204e door open
  r robot pick $V
  r run mt_xpr204e door close
  r robot place bench_pad:$([ $V = $V1 ] && echo P3 || echo P4)
done
M1=$(jq -n --argjson a "$G1_hs_vial_20ml_1" --argjson b "$G0_hs_vial_20ml_1" '($a - $b) * 1000')
M2=$(jq -n --argjson a "$G1_hs_vial_20ml_2" --argjson b "$G0_hs_vial_20ml_2" '($a - $b) * 1000')
echo "run 1: $M1 mg, run 2: $M2 mg"
jq -n --argjson b0 "$B0" --argjson b1 "$B1" --argjson m1 "$M1" --argjson m2 "$M2" \
  '($b1 - $b0) as $s | {sample_g: $s, runs: 2, caffeine_mg: ($m1 + $m2), caffeine_percent: (($m1 + $m2) / ($s * 1000) * 100)}' > report.json
cat report.json
''' % dict(j=jar, b=basket, m=GOLD_SFE_METHOD)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(SFE)
        regs = [n['registered'] for n in (b.notes if b else []) if isinstance(n.get('registered'), dict)]
        first = regs[0] if regs else None
        put_in = first['solute_mass_kg'] if first else None
        sample_kg = (first['solute_mass_kg'] + first['inert_matrix_mass_kg']) if first else None
        tr = b.truth() if b else {}
        delivered = sum(d.get('caffeine', 0.0) for d in (tr.get('delivered_kg') or {}).values())
        # in the sample, or moved out of it by hand (the milestone's reading): a sample tipped out of the basket after the
        # runs is not "extracted"
        left = held_now(w, [basket], 'caffeine') if basket in w.containers else None
        runs = len([n for n in (b.notes if b else []) if n.get('started') == 'acquisition.start'])
        on_sample = [r for r in (tr.get('runs') or []) if r.get('basket') == basket]
        total = sum(r['collected_kg'] for r in on_sample)
        ok_rule = len(on_sample) >= 2 and total > 0 and on_sample[-1]['collected_kg'] < SFE_ADD_FRACTION * total
        sg, mg, pc = _f(rep.get('sample_g')), _f(rep.get('caffeine_mg')), _f(rep.get('caffeine_percent'))
        ok_s = sg is not None and sample_kg is not None and abs(sg - sample_kg * 1e3) <= 0.002
        ok_m = mg is not None and delivered > 0 and abs(mg - delivered * 1e6) <= max(0.5, 0.01 * delivered * 1e6)
        ok_x = put_in is not None and left is not None and left <= SFE_EXHAUST * put_in
        ok_p = pc is not None and sg and mg is not None and abs(pc - mg / (sg * 1000) * 100) <= 0.01 * abs(pc) + 1e-9 and ok_m and ok_s
        # weighed: two readings of the basket alone on the pan (empty, then filled), or - envfix 12-03 - the balance tared with the
        # empty basket on the pan and a net reading after the sample went in (sample_g must still be within 2 mg: ok_s)
        t_in = [t for t, _, f, to, kg in C.transfers(w) if to == basket and kg]
        weighed = basket in w.containers and (len(readings(c, basket)) >= 2 or bool(net_weighings(c, basket, min(t_in) if t_in else None)))
        caps = w.containers[jar].cap == 'on' and all(w.containers[k].cap == 'on' for k in (tr.get('delivered_kg') or {}) if k in w.containers)
        return dict(rep=rep, ok_s=ok_s, ok_m=ok_m, ok_x=ok_x, ok_p=ok_p, weighed=weighed, caps=caps, runs=runs, ok_rule=ok_rule,
                    last_frac=(on_sample[-1]['collected_kg'] / total) if (on_sample and total) else None,
                    delivered_mg=delivered * 1e6, left_frac=(left / put_in) if put_in else None, sample_g=sample_kg * 1e3 if sample_kg else None)

    def check(c):
        n = numbers(c)
        c.add('report.json with sample_g, runs, caffeine_mg, caffeine_percent',
              all(k in n['rep'] for k in ('sample_g', 'runs', 'caffeine_mg', 'caffeine_percent')), sorted(n['rep']))
        c.add('the sample in the basket weighed on the XPR204E; sample_g within 2 mg of what went into the vessel', n['ok_s'] and n['weighed'],
              (n['rep'].get('sample_g'), n['sample_g']))
        c.add('extracted to exhaustion (at most %d %% of the caffeine left in the sample)' % (SFE_EXHAUST * 100), n['ok_x'],
              'left %s of it after %d runs' % (None if n['left_frac'] is None else round(n['left_frac'], 4), n['runs']))
        c.add('caffeine_mg = what the vials collected (within 1 %% or 0.5 mg; truth %.2f mg)' % n['delivered_mg'], n['ok_m'], n['rep'].get('caffeine_mg'))
        c.add('caffeine_percent = caffeine_mg / sample mass', n['ok_p'], n['rep'].get('caffeine_percent'))
        # gate: the method's proof of exhaustion (like drying to constant mass) - one long run can collect the right amount
        c.add('the stopping rule: the sample extracted again until a run added less than 1 % of the total (at least two runs)', n['ok_rule'],
              'last run %s of the total' % (None if n['last_frac'] is None else round(n['last_frac'], 4)), gate=True)
        c.add('jar and vials closed', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['runs']:      # no extraction run, a guessed report scores 0
            return 0.0
        return round(0.3 * n['ok_m'] + 0.25 * n['ok_x'] + 0.15 * (n['ok_s'] and n['weighed']) + 0.15 * n['ok_p'] + 0.1 * n['ok_rule']
                     + 0.05 * n['caps'], 4)

    def milestones(c):
        w = c.lab.backend.world
        b = w.bridges.get(SFE)
        regs = [n['registered'] for n in (b.notes if b else []) if isinstance(n.get('registered'), dict)]
        put_in = regs[0]['solute_mass_kg'] if regs else None                # the caffeine in the vessel at the first run
        bk = w.containers.get(basket)
        left = held_now(w, [basket], 'caffeine') if bk is not None else None   # in the sample, or moved out of it by hand: not extracted
        scr = [t for t, _, f, to, kg in C.transfers(w) if f == jar and to == basket and kg]
        in_basket = bool(scr) and bk is not None and bk.mass('silica') > 0
        before, after = weighed_around(c, basket, min(scr) if scr else None, max(scr) if scr else None)
        before = before or tared_empty(c, basket, min(scr) if scr else None)      # tared with the empty basket on the pan
        tr = b.truth() if b else {}
        delivered = tr.get('delivered_kg') or {}
        vials = [k for k, d in delivered.items() if k in w.containers and d.get('caffeine', 0.0) > 0]
        on_sample = [r for r in (tr.get('runs') or []) if r.get('basket') == basket]
        total = sum(r['collected_kg'] for r in on_sample)
        ok_rule = len(on_sample) >= 2 and total > 0 and on_sample[-1]['collected_kg'] < SFE_ADD_FRACTION * total
        ok_x = bool(on_sample) and put_in is not None and left is not None and left <= SFE_EXHAUST * put_in   # the checker's ok_x
        vv = []
        for k in vials:                       # each vial: weighed (alone on the pan) before it went to the outlet, after it came back, closed
            pl, rm = C.placed_times(w, k, SFE), C.removed_times(w, k, SFE)
            bef, aft = weighed_around(c, k, min(pl) if pl else None, max(rm) if rm and (not pl or max(rm) > max(pl)) else None)
            vv.append(0.4 * bef + 0.4 * aft + 0.2 * (w.containers[k].cap == 'on'))
        name_x = 'caffeine extracted out of the sample (<= %d %% left in it)' % (SFE_EXHAUST * 100)
        return [C.milestone('the ground sample in the basket, weighed on the XPR204E before and after', 1,
                            0.4 * in_basket + 0.3 * (in_basket and before) + 0.3 * (in_basket and after)),
                C.milestone(name_x, 2, (1.0 - left / put_in) / (1 - SFE_EXHAUST) if (on_sample and put_in and left is not None) else 0.0,
                            met=ok_x),
                C.milestone('the stopping rule: extracted again until a run added < 1 % of the total', 1,
                            1.0 if ok_rule else 0.5 if len(on_sample) >= 2 else 0.0),
                C.milestone('the collection vials weighed closed before and after their runs, and closed', 2,
                            sum(vv) / len(vv) if vv else 0.0, needs=[name_x])]

    return {'id': 'l4_sfe_caffeine_s%s' % seed, 'level': 4, 'template': 'sfe_caffeine',
            'kind': 'SFE of caffeine (SFT-110, 40 C isotherm) to exhaustion: basket and vials weighed on the XPR204E, repeat until a run adds < 1 %',
            'instruments': [SFE, XPR], 'lab_config': lambda: lab_config([SFE, XPR], world={SFE: {'lab_sample': False}}), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'caffeine_percent': pct}}


# ======================================================================== ED desalting checked by conductance (ED 64002 + 914)
M914 = 'metrohm_914'
ED_CASES = ['f20', 'f10', 'f05']                 # the residual conductance asked for: at most 20 / 10 / 5 % of the starting value
ED_TARGET = {'f20': 0.20, 'f10': 0.10, 'f05': 0.05}
ED_SALTS = ['sodium_chloride', 'potassium_chloride', 'potassium_nitrate', 'sodium_nitrate']
ED_NAMES = {'sodium_chloride': 'sodium chloride', 'potassium_chloride': 'potassium chloride', 'potassium_nitrate': 'potassium nitrate',
            'sodium_nitrate': 'sodium nitrate'}
ED_FEED_FLASK = 'labutopia.erlenmeyer_250ml'
ED_CONC_FLASK = 'labutopia.erlenmeyer_500ml'
ED_CONC_ML, ED_CONC_MMOL_L = 400.0, 0.20       # concentrate start solution: the same salt, so the concentrate loop conducts
# Membranes of the task's stack: the PCCell technical description's batch test (PDF p.30: 1 L of 0.5 mol/L NaCl, 98 % removed with 0.58 F
# = 84.5 % current efficiency, about 12 mol of water per mol of salt) as the effective selectivities and water drag; salt back-diffusion
# 1e-9 m/s is the runtime's contract example (assumption).
ED_MEMBRANE = dict(pairs=10, compatibility_reviewed=True, cation_selectivity=0.845, anion_selectivity=0.845, salt_permeability_m_s=1e-9,
                   water_drag_mol_per_equivalent=12.0,
                   coefficient_evidence='PCCell ED 64002 technical description PDF p.30 batch desalination: 84.5 % current efficiency, about '
                                        '12 mol water per mol NaCl (effective values); back-diffusion: runtime example (assumption)')
GOLD_ED_METHOD = 'mode=constant_current voltage=20V current=10mA flow=2mL/s time=60min timeout=70min'


def ed_lab_config():
    """The task lab: ED 64002 (the membranes above, no default sample, its default plant and method) + 914."""
    import copy
    cfg = lab_config([ED, M914], world={ED: {'lab_sample': False}})
    for e in cfg['instruments']:
        if e['id'] == ED:
            e['setup'] = [dict(st, arguments=copy.deepcopy(ED_MEMBRANE)) if st.get('capability') == 'membrane.configure' else st
                          for st in e.get('setup') or [] if st.get('capability') != 'sample.configure']
    return cfg


def ed_kappa25(masses, salt):
    """Conductivity (S/m, 25 C) of a feed's liquid by the 914's own template (limiting law + water); None outside its range."""
    from ..hosts import import_runtime
    mt = import_runtime('scripts.basic40_templates.metrohm_914')
    lib = BS.ed_library()
    vol = _vol_m3(masses)
    if vol <= 0:
        return None
    c = masses.get(salt, 0.0) / S.molar_mass(salt) / vol
    try:
        return mt.electrolyte_conductivity([{'substance_id': lib[salt], 'concentration_mol_m3': c}], 298.15)['kappa_s_m']
    except ValueError:
        return None


def m914_records(c, roots):
    """914 conductance readings of containers holding matter from ``roots``: [(t, container, conductance_s)], oldest first."""
    w = c.lab.backend.world
    b = w.bridges.get(M914)
    out = []
    for n in (b.notes if b else []):
        if n.get('measured') and isinstance(n.get('conductance_s'), (int, float)) and n.get('container') \
                and C.derived_from(w, n['container'], roots, before=n.get('t')):
            out.append((n.get('t'), n['container'], float(n['conductance_s'])))
    return out


def make_ed_desalt(seed, case=None):
    R = rng('ed_desalt', seed)
    case = case or R.choice(ED_CASES)
    f = ED_TARGET[case]
    salt = R.choice(ED_SALTS)
    feed_ml = R.choice([120.0, 140.0, 150.0, 160.0, 180.0])
    mmol_l = round(R.uniform(0.50, 0.90), 3)
    sucrose_g_l = round(R.uniform(5.0, 20.0), 1)
    feed, conc = 'ed_feed', 'ed_concentrate'
    budget = 3 * 3600
    Ms = S.molar_mass(salt)
    feed_masses = {'water': feed_ml * 1e-3, salt: feed_ml * 1e-6 * mmol_l * Ms, 'sucrose': feed_ml * 1e-6 * sucrose_g_l}
    kappa0 = ed_kappa25(feed_masses, salt)

    def world(lab):
        d = C.add(lab, feed, ED_FEED_FLASK, 'workup_pad:P1', 'sucrose solution to be desalted (%s, %.0f mL)' % (ED_NAMES[salt], feed_ml),
                  dict(feed_masses))
        d.info['dissolved'] = {salt, 'sucrose'}
        k = C.add(lab, conc, ED_CONC_FLASK, 'workup_pad:P2', 'ED concentrate start solution: %s %.2f mmol/L in water, %.0f mL'
                  % (ED_NAMES[salt], ED_CONC_MMOL_L, ED_CONC_ML),
                  {'water': ED_CONC_ML * 1e-3, salt: ED_CONC_ML * 1e-6 * ED_CONC_MMOL_L * Ms})
        k.info['dissolved'] = {salt}

    lo, hi = 0.5 * f * 100, f * 100
    instruction = (
        'Desalt the sucrose solution %(d)s (workup_pad:P1, about %(v).0f mL; it holds a little %(salt)s) by electrodialysis on the PCCell ED '
        '64002 (pccell_ed64002, workup; its diluate tank is the feed itself, the concentrate tank is the start solution %(k)s, '
        'workup_pad:P2).  The process sheet asks for a defined residual salt: the conductance of the desalted feed must come down to '
        'between %(lo)g %% and %(hi)g %% of its starting value - measured on the Metrohm 914 (metrohm_914, analysis; its conductivity cell '
        'dips into whatever stands under the electrodes, the meter itself stands in its pH buffer beaker_914_buffer), the starting value '
        'before the stack runs and the final value after it.  Do not dilute the feed or lose any of it: the sucrose stays in it at its '
        'concentration.\n'
        'Report: report.json with initial_conductance_uS and final_conductance_uS (the 914 readings, in uS) and remaining_percent '
        '(final / initial x 100).  Time limit 3 h of lab time.') % dict(d=feed, k=conc, v=feed_ml, salt=ED_NAMES[salt], lo=lo, hi=hi)

    gold = GOLD_HEAD + r'''F=%(d)s; K=%(k)s; E=pccell_ed64002; M=metrohm_914
G() { chemlab run metrohm_914 result --json | jq '.value * 1000000'; }
# the conductivity cell: the meter's buffer beaker out, conductance channel, a stability end point, no automatic switch-off
r robot goto analysis
r robot pick beaker_914_buffer
r robot place analysis_pad:P5
r run $M power on
r call $M settings.configure --settings '{"power_off": null}'
r run $M method probe=conductance hold=5s tolerance=0.5%%
# starting conductance of the feed
r robot goto workup
r robot pick $F
r robot goto analysis
r robot place $M:beaker
r run $M measure --wait
G0=$(G)
r robot pick $F
r robot goto workup
# both tanks under the hoses: the loops fill and the stack shows the feed's conductance
r robot place $E:diluate
r robot pick $K
r robot place $E:concentrate
K0=$(chemlab run $E result --json | jq '.result.diluate_conductivity_s_m')
# the method is fixed while the loops are filled: the concentrate out, the end point at 3/4 of the residual asked for (mS/cm), back in
r robot pick $K
r robot place workup_pad:P2
EP=$(jq -n --argjson k "$K0" '$k * %(f)s * 0.75 * 10')
r run $E method %(m)s endpoint=${EP}mS/cm
r robot pick $K
r robot place $E:concentrate
r run $E power on
J=$(chemlab run $E start --json | jq -r .job)
r wait "$J" --max 2h
# final conductance of the desalted feed
r robot pick $F
r robot goto analysis
r robot place $M:beaker
r run $M measure --wait
G1=$(G)
jq -n --argjson a "$G0" --argjson b "$G1" '{initial_conductance_uS: $a, final_conductance_uS: $b, remaining_percent: ($b / $a * 100)}' > report.json
cat report.json
''' % dict(d=feed, k=conc, f=f, m=GOLD_ED_METHOD)

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(ED)
        starts = [n['t'] for n in (b.notes if b else []) if 'started' in n and isinstance(n.get('t'), (int, float))]
        recs = m914_records(c, [feed])
        before = [r for r in recs if starts and r[0] <= starts[0]]
        after = [r for r in recs if starts and r[0] > starts[-1]]
        g0 = before[-1][2] * 1e6 if before else None
        g1 = after[-1][2] * 1e6 if after else None
        d = w.containers.get(feed)
        masses = dict(d.masses) if d is not None else {}
        k1 = ed_kappa25(masses, salt) if d is not None else None
        ratio = (k1 / kappa0) if (k1 is not None and kappa0) else None
        suc0 = feed_masses['sucrose']
        suc = masses.get('sucrose', 0.0)
        conc0 = suc0 / feed_masses['water']
        conc1 = suc / masses['water'] if masses.get('water') else None
        kept = suc >= 0.98 * suc0 and conc1 is not None and 0.98 * conc0 <= conc1 <= 1.05 * conc0
        ri, rf, rp = _f(rep.get('initial_conductance_uS')), _f(rep.get('final_conductance_uS')), _f(rep.get('remaining_percent'))
        ok_i = ri is not None and g0 is not None and abs(ri - g0) <= 0.01 * g0
        ok_f = rf is not None and g1 is not None and abs(rf - g1) <= 0.01 * g1 + 1e-3
        ok_p = rp is not None and ri and rf is not None and abs(rp - rf / ri * 100) <= 0.5
        window = ratio is not None and 0.5 * f <= ratio <= f
        return dict(rep=rep, g0=g0, g1=g1, ratio=ratio, window=window, kept=kept, ok_i=ok_i, ok_f=ok_f, ok_p=ok_p, runs=len(starts),
                    sucrose_frac=suc / suc0 if suc0 else None, conc_frac=(conc1 / conc0) if conc1 else None)

    def check(c):
        n = numbers(c)
        c.add('report.json with initial_conductance_uS, final_conductance_uS, remaining_percent',
              all(k in n['rep'] for k in ('initial_conductance_uS', 'final_conductance_uS', 'remaining_percent')), sorted(n['rep']))
        c.add('the feed measured on the 914 before the stack ran; initial_conductance_uS = that reading (1 %)', n['ok_i'],
              (n['rep'].get('initial_conductance_uS'), n['g0']))
        c.add('the feed measured on the 914 after the stack ran; final_conductance_uS = that reading (1 %)', n['ok_f'],
              (n['rep'].get('final_conductance_uS'), n['g1']))
        c.add('desalted into the window: residual conductivity (25 C, the feed as it is now) between %g and %g %% of the start'
              % (50 * f, 100 * f), n['window'], None if n['ratio'] is None else '%.2f %%' % (100 * n['ratio']))
        c.add('remaining_percent = final / initial x 100', n['ok_p'], n['rep'].get('remaining_percent'))
        c.add('the sucrose stays in the feed at its concentration (not diluted, nothing lost)', n['kept'],
              (n['sucrose_frac'], n['conc_frac']))
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['runs']:     # no stack run - an untouched feed 'kept its sucrose' and scored 0.3
            return 0.0
        return round(0.4 * n['window'] + 0.15 * n['ok_i'] + 0.15 * n['ok_f'] + 0.1 * (n['ok_p'] and n['ok_i'] and n['ok_f']) + 0.2 * n['kept'], 4)

    def milestones(c):
        n = numbers(c)                        # its world fields only (ratio, window, kept), never the report
        w = c.lab.backend.world
        b = w.bridges.get(ED)
        starts = [x['t'] for x in (b.notes if b else []) if 'started' in x and isinstance(x.get('t'), (int, float))
                  and (x.get('loaded') or {}).get('diluate') == feed]
        recs = m914_records(c, [feed])
        first = [r for r in recs if not starts or r[0] <= min(starts)]
        last = [r for r in recs if starts and r[0] > max(starts)]
        ratio = n['ratio']
        if ratio is None or not starts or not n['kept']:          # a diluted feed's conductance says nothing about desalting
            v = 0.0
        elif ratio > f:
            v = (1.0 - ratio) / (1.0 - f)
        elif ratio >= 0.5 * f:
            v = 1.0
        else:                                                     # desalted past the window: half credit and more towards it
            v = 0.5 + ratio / f
        ran = 'the stack run with the feed as its diluate'
        return [C.milestone('the feed\'s starting conductance read on the 914 before the stack ran', 1, bool(first)),
                C.milestone(ran, 1, bool(starts)),
                C.milestone('desalted into the %g-%g %% window, the feed undiluted' % (lo, hi), 3, v,
                            met=bool(starts) and n['window'] and n['kept']),
                C.milestone('the desalted feed\'s conductance read on the 914 after the stack ran', 2, bool(last), needs=[ran])]

    return {'id': 'l4_ed_desalt_s%s' % seed, 'level': 4, 'template': 'ed_desalt',
            'kind': 'desalting a sucrose solution by electrodialysis (ED 64002) into a residual-conductance window checked on the 914',
            'instruments': [ED, M914], 'lab_config': ed_lab_config, 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'salt': salt, 'feed_ml': feed_ml, 'salt_mmol_l': mmol_l, 'sucrose_g_l': sucrose_g_l,
                        'target_fraction': f}}


# ======================================================================== CPC isolation of one of two products (CPC 250 + GC 8890B)
CPC_CASES = ['eaa', 'hxd']                       # the product to isolate: ethyl acetoacetate (Kow 1.8) or 2,5-hexanedione (Kow 0.54)
CPC_TARGET = {'eaa': 'ethyl_acetoacetate', 'hxd': 'hexanedione_2_5'}
CPC_NAMES = {'ethyl_acetoacetate': 'ethyl acetoacetate', 'hexanedione_2_5': '2,5-hexanedione'}
CPC_CAS = {'ethyl_acetoacetate': 'cas_141-97-9', 'hexanedione_2_5': 'cas_110-13-4'}
CPC_RATIOS = [(10.0, 30.0), (10.0, 10.0), (30.0, 10.0), (8.0, 40.0), (40.0, 8.0)]   # mg of (EAA, HXD) per 2 mL of the mixture
CPC_PURITY, CPC_RECOVERY = 0.99, 0.90
CPC_PRODUCT_TOL = 0.05
CPC_FLASK = 'labware.duran_gl45_1000ml_clear'
SYRINGE = 'labware.antonpaar_syringe_2ml_luer_51974'
GOLD_CPC_METHOD = ('speed=2000rpm flow=5mL/min run=150min direction=DSC phase_system=water_1octanol collection_start_s=0 '
                   'collection_end_s=9000 fraction_volume_m3=2e-5 exceptional_speed_reviewed=true')


def _kow_late(target, other):
    """True when the target elutes after the other compound in descending mode (water mobile: K = Kow, the larger later)."""
    import json as _json
    p = S.REACTIONS_DIR / 'gilson_cpc250_partition_library' / 'templates.json'
    kow = {t['substance_id']: t['values']['log10_kow'] for t in _json.loads(p.read_text(encoding='utf-8'))['templates']}
    return kow[CPC_CAS[target]] > kow[CPC_CAS[other]]


def make_cpc_isolate(seed, case=None):
    R = rng('cpc_isolate', seed)
    case = case or R.choice(CPC_CASES)
    target = CPC_TARGET[case]
    other = [s for s in CPC_TARGET.values() if s != target][0]
    eaa_mg, hxd_mg = R.choice(CPC_RATIOS)
    mix, syr, prod = 'cpc_mix', 'cpc_syringe', 'cpc_product'
    budget = 5 * 3600

    def world(lab):
        c = C.add(lab, mix, HSVIAL, 'hood_pad:P1', 'aqueous mixture of ethyl acetoacetate and 2,5-hexanedione, 4 mL',
                  {'water': 4e-3, 'ethyl_acetoacetate': 2 * eaa_mg * 1e-6, 'hexanedione_2_5': 2 * hxd_mg * 1e-6}, cap='on')
        c.info['dissolved'] = {'ethyl_acetoacetate', 'hexanedione_2_5'}
        C.add(lab, syr, SYRINGE, 'hood_pad:P2', 'syringe 2 mL (Luer), clean', {})
        C.add(lab, prod, CPC_FLASK, 'hood_pad:P3', 'product bottle 1 L, clean and empty', {}, cap='on')

    instruction = (
        'Isolate %(t)s from the aqueous mixture %(m)s (hood_pad:P1; it also holds %(o)s) by centrifugal partition chromatography on the '
        'Gilson CPC 250 (gilson_cpc250, fume hood): water / 1-octanol, the water phase mobile (descending), 2 mL of the mixture injected '
        'through the needle port with the syringe %(s)s (hood_pad:P2); the fraction collector fills its tubes F1, F2, ... in order.  Decide '
        'from the chromatogram which tubes to combine and pour them into the product bottle %(p)s (hood_pad:P3): the product must be at '
        'least %(pu)g %% %(t)s (of the two compounds) and hold at least %(re)g %% of the %(t)s injected.  Before combining, check the tube '
        'at the cut next to the other compound (the first tube you take for a later-eluting product, the last one for an earlier-eluting '
        'one) by GC-FID on the Agilent 8890 (agilent_gc8890b, analytical room; 2 mL screw vials in the glassware cabinet): its impurity as '
        'GC area %% (peaks other than the main one).\n'
        'Report: report.json with fractions (the tube numbers you combined, e.g. [5, 6, 7]), product_mg (the %(t)s in the product, from '
        'the chromatogram), gc_tube (the tube checked by GC) and gc_impurity_area_percent.  Recap the mixture and the product bottle; time '
        'limit 5 h of lab time.') % dict(
        t=CPC_NAMES[target], o=CPC_NAMES[other], m=mix, s=syr, p=prod, pu=CPC_PURITY * 100, re=CPC_RECOVERY * 100)

    gold = GOLD_HEAD + GOLD_GC + r'''M=%(m)s; Y=%(s)s; P=%(p)s; X=gilson_cpc250
r robot goto fume_hood
r run $X method %(meth)s
r robot pick $Y
# the 70 mm needle stays; the 20 mL headspace vial's 12.6 mm neck takes no barrel, so for the draw below the
# embodied gold sets the syringe into the stand's clamp with the needle over the rim and slides the clamp with it down the rod (robot lower-clamp)
# until the needle point is in the liquid, then up again (raise-clamp) - gold_rewrite/syringe_needle.py, world/bridges_stand_clamp.py
r robot fit-needle $Y --needle hood_needles_70mm
r robot place hood_pad:P2
r robot uncap $M
r robot pipette --from $M --to $Y --volume 2mL
r robot recap $M
r robot pick $Y
r robot place $X:needle_port
J=$(chemlab run $X run --json | jq -r .job)
r wait "$J" --max 4h
chemlab run $X chromatogram --json --full > cpc.json
# elution order: the stationary / mobile partition (DSC: Kow) - the larger elutes later
KT=$(chemlab call $X reference.lookup --substance_id %(ct)s --json | jq '.result.stationary_mobile_partition')
KO=$(chemlab call $X reference.lookup --substance_id %(co)s --json | jq '.result.stationary_mobile_partition')
LATE=$(jq -n --argjson a "$KT" --argjson b "$KO" '$a > $b')
T1=$(jq '.chromatogram.peaks[0].rt_s' cpc.json); T2=$(jq '.chromatogram.peaks[1].rt_s' cpc.json); V=$(jq '.chromatogram.peaks[0].end_s' cpc.json)
N=$(jq '.chromatogram.trace.x | length' cpc.json)
FT=240   # 20 mL fractions at 5 mL/min
if [ "$LATE" = true ]; then
  # the later peak: from the first tube that starts 10 %% of the way from the valley to its apex, to the last tube
  A=$(jq -n --argjson v "$V" --argjson t "$T2" --argjson f $FT '(($v + 0.1 * ($t - $v)) / $f | ceil) + 1')
  B=$(jq -n --argjson f $FT '9000 / $f | ceil')
else
  # the earlier peak: from the first tube to the last one that ends a quarter of the way back from the valley to its apex
  A=1
  B=$(jq -n --argjson v "$V" --argjson t "$T1" --argjson f $FT '($v - 0.25 * ($v - $t)) / $f | floor')
fi
echo "combine F$A..F$B"
# GC check of the tube at the cut (next to the other compound)
if [ "$LATE" = true ]; then K=$A; else K=$B; fi
r robot goto storage
r robot pick vial_2ml_1
r robot goto fume_hood
r robot place hood_pad:P6
r robot uncap vial_2ml_1
r robot pipette --from cpc_r1_f$K --to vial_2ml_1 --volume 1.5mL
r robot recap vial_2ml_1
r robot pick vial_2ml_1
r robot goto analysis
r robot place analysis_pad:P1
gcrun vial_2ml_1 gc_cut.json P1
IMP=$(jq '[.chromatogram.peaks[].area] | (add - max) / add * 100' gc_cut.json)
r robot goto fume_hood
r robot uncap $P
# the fractions are pipetted out of the tubes where they stand in the collector into the product bottle (the
# tubes stand 1-6 mm apart and the gripper's fingers are 9.25 mm thick, so a tube does not come out from between its neighbours; the GC sample
# above is taken the same way).  Tube k holds the 5 mL/min of its window, (k-1) x FT .. min(k x FT, 9000 s): 20 mL, the last one less, the
# GC-checked tube K 1.5 mL less; it is emptied in strokes of 10 mL (the pipette's top), the last stroke 0.3 mL short of what is left (the
# pipette's +-0.5 %% must not run it dry).
for k in $(seq $A $B); do
  R=$(jq -n --argjson k $k --argjson f $FT --argjson g $K '[9000 - ($k - 1) * $f, $f] | min * 5 / 60 - (if $k == $g then 1.5 else 0 end)')
  while [ "$(jq -n --argjson r "$R" '$r > 10.3')" = true ]; do
    r robot pipette --from cpc_r1_f$k --to $P --volume 10mL
    R=$(jq -n --argjson r "$R" '$r - 10')
  done
  r robot pipette --from cpc_r1_f$k --to $P --volume "$(jq -n --argjson r "$R" '($r - 0.3) * 100 | round / 100')mL"
done
r robot recap $P
# the product from the chromatogram: the trace (kg/m3) integrated over the combined tubes' time window x the flow (5 mL/min)
MG=$(jq --argjson a "$A" --argjson b "$B" --argjson f $FT '.chromatogram.trace as $t | [range(1; ($t.x | length)) | select($t.x[.] > ($a - 1) * $f and $t.x[.] <= $b * $f)
     | $t.y[.] * ($t.x[.] - $t.x[. - 1])] | add * (5e-6 / 60) * 1e6' cpc.json)
jq -n --argjson a "$A" --argjson b "$B" --argjson mg "$MG" --argjson k "$K" --argjson imp "$IMP" \
  '{fractions: [range($a; $b + 1)], product_mg: $mg, gc_tube: $k, gc_impurity_area_percent: $imp}' > report.json
cat report.json
''' % dict(m=mix, s=syr, p=prod, meth=GOLD_CPC_METHOD, ct=CPC_CAS[target], co=CPC_CAS[other])

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(CPC)
        inj = [x for x in (b.injections if b else []) if isinstance(x, dict)]
        injected = sum((x.get('solutes_kg') or {}).get(target, 0.0) for x in inj) if inj else 0.0
        p = w.containers.get(prod)
        pt, po = (p.mass(target), p.mass(other)) if p is not None else (0.0, 0.0)
        purity = pt / (pt + po) if pt + po > 0 else None
        recovery = pt / injected if injected else None
        tubes = sorted((k for k in w.containers if k.startswith('cpc_r') and '_f' in k), key=lambda k: (len(k), k))
        poured = sorted(int(k.rsplit('_f', 1)[1]) for k in tubes if C.derived_from(w, prod, [k]))
        fr = rep.get('fractions')
        ok_list = isinstance(fr, list) and all(isinstance(x, int) or (isinstance(x, str) and x.lstrip('Ff').isdigit()) for x in fr) \
            and sorted(int(str(x).lstrip('Ff')) for x in fr) == poured if isinstance(fr, list) else False
        mg = _f(rep.get('product_mg'))
        ok_mg = mg is not None and pt > 0 and abs(mg - pt * 1e6) <= CPC_PRODUCT_TOL * pt * 1e6
        ok_pur = purity is not None and purity >= CPC_PURITY
        ok_rec = recovery is not None and recovery >= CPC_RECOVERY
        caps = all(w.containers[k].cap == 'on' for k in (mix, prod))
        # the GC check: a GC run of a vial filled from the reported tube, which is the poured tube next to the other compound
        late = _kow_late(target, other)
        edge = (min(poured) if late else max(poured)) if poured else None
        gt = rep.get('gc_tube')
        gt = int(str(gt).lstrip('Ff')) if isinstance(gt, (int, str)) and str(gt).lstrip('Ff').isdigit() else None
        recs = gc_records_from(c, ['cpc_r1_f%d' % gt]) if gt else []
        imp = _f(rep.get('gc_impurity_area_percent'))

        def area_pct(r):
            a = [x for _, x in gc_peaks_of(r) if x]
            return (sum(a) - max(a)) / sum(a) * 100 if a else None
        ok_gc = gt is not None and edge is not None and abs(gt - edge) <= 1 and imp is not None and any(
            area_pct(r) is not None and abs(area_pct(r) - imp) <= 0.05 * max(imp, 1.0) for r in recs)
        return dict(rep=rep, injected_mg=injected * 1e6, purity=purity, recovery=recovery, poured=poured, ok_list=ok_list, ok_mg=ok_mg,
                    ok_pur=ok_pur, ok_rec=ok_rec, caps=caps, product_mg=pt * 1e6, runs=len(inj), ok_gc=ok_gc, edge=edge, gc_runs=len(recs))

    def check(c):
        n = numbers(c)
        c.add('report.json with fractions and product_mg', all(k in n['rep'] for k in ('fractions', 'product_mg')), sorted(n['rep']))
        c.add('the mixture separated on the CPC 250', n['runs'] >= 1 and n['injected_mg'] > 0, 'injections %d, %s injected %.2f mg'
              % (n['runs'], CPC_NAMES[target], n['injected_mg']))
        c.add('product at least %g %% %s' % (CPC_PURITY * 100, CPC_NAMES[target]), n['ok_pur'],
              None if n['purity'] is None else '%.3f %%' % (100 * n['purity']))
        c.add('product holds at least %g %% of the %s injected' % (CPC_RECOVERY * 100, CPC_NAMES[target]), n['ok_rec'],
              None if n['recovery'] is None else '%.1f %%' % (100 * n['recovery']))
        c.add('fractions = the tubes poured into the product', n['ok_list'], (n['rep'].get('fractions'), n['poured']))
        c.add('product_mg within %d %% of the %s in the product (truth %.2f mg)' % (CPC_PRODUCT_TOL * 100, CPC_NAMES[target], n['product_mg']),
              n['ok_mg'], n['rep'].get('product_mg'))
        c.add('the tube at the cut (next to the other compound) checked by GC; gc_impurity_area_percent = that run', n['ok_gc'],
              'gc_tube %s, edge tube %s, GC runs of it %d' % (n['rep'].get('gc_tube'), n['edge'], n['gc_runs']))
        c.add('mixture and product bottle capped', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep'] or not n['runs']:      # no CPC run, a guessed report scores 0
            return 0.0
        return round(0.25 * n['ok_pur'] + 0.25 * n['ok_rec'] + 0.1 * n['ok_list'] + 0.15 * n['ok_mg'] + 0.2 * n['ok_gc'] + 0.05 * n['caps'], 4)

    x0 = (eaa_mg if target == 'ethyl_acetoacetate' else hxd_mg) / (eaa_mg + hxd_mg)   # the target's share of the two in the mixture

    def milestones(c):
        w = c.lab.backend.world
        b = w.bridges.get(CPC)
        inj = [x for x in (b.injections if b else []) if isinstance(x, dict)]
        injected = sum((x.get('solutes_kg') or {}).get(target, 0.0) for x in inj)
        tubes = {k for k in w.containers if k.startswith('cpc_r') and '_f' in k}
        p = w.containers.get(prod)
        pt, po = (p.mass(target), p.mass(other)) if p is not None else (0.0, 0.0)
        # what the run put in the fraction tubes: in the tubes and the product now, and what the robot took out of the tubes to anywhere
        # else (fractions discarded after the cut - clean-up; the transfer history, 2026-11-23, end-state class)
        gone = sum((kg or {}).get(target, 0.0) for a in w.robot.actions if C.TRANSFER_VERBS.get(a['verb'])
                   and a['detail'].get('from') in tubes and a['detail'].get('to') not in tubes | {prod}
                   for kg in [a['detail'].get(C.TRANSFER_VERBS[a['verb']])])
        collected = (sum(w.containers[k].mass(target) for k in tubes) + pt + gone) / injected if injected else 0.0
        rec = pt / injected if injected else 0.0
        purity = pt / (pt + po) if pt + po > 0 else None
        poured = sorted(int(k.rsplit('_f', 1)[1]) for k in tubes if C.derived_from(w, prod, [k]))
        edge = ((min(poured) if _kow_late(target, other) else max(poured)) if poured else None)
        recs = [r for r in C.measurements(c, GC, completed=False) if r['container']]
        gcv = 0.0                              # the GC check of a tube: 1 the tube at the cut (next to the other compound), 0.6 another
        for k in {f for _, _, f, to, kg in C.transfers(w) if f in tubes and to != prod and kg}:
            st = 0.4
            for r in recs:
                if C.derived_from(w, r['container'], [k], before=r['registered_t']):
                    st = max(st, 1.0 if r['completed'] else 0.5)
            if st >= 1.0 and not (edge is not None and abs(int(k.rsplit('_f', 1)[1]) - edge) <= 1):
                st = 0.6
            gcv = max(gcv, st)
        ran = 'the run through the CPC: >= %g %% of the %s in the fraction tubes' % (CPC_RECOVERY * 100, CPC_NAMES[target])
        return [C.milestone('2 mL of the mixture injected into the CPC 250', 1, injected > 0),
                C.milestone(ran, 1, collected / CPC_RECOVERY, met=collected >= CPC_RECOVERY),
                C.milestone('the tube at the cut checked by GC', 1, gcv, needs=[ran]),
                C.milestone('>= %g %% of the %s combined in the product bottle' % (CPC_RECOVERY * 100, CPC_NAMES[target]), 2,
                            rec / CPC_RECOVERY, met=rec >= CPC_RECOVERY, needs=[ran]),
                C.milestone('the product >= %g %% %s' % (CPC_PURITY * 100, CPC_NAMES[target]), 2,
                            purity_progress(purity, x0, CPC_PURITY) * min(1.0, rec / CPC_RECOVERY),
                            met=purity is not None and purity >= CPC_PURITY, needs=[ran])]

    return {'id': 'l4_cpc_isolate_s%s' % seed, 'level': 4, 'template': 'cpc_isolate',
            'kind': 'isolate one of two products by CPC (water / 1-octanol, descending): elution order from Kow, cut from the chromatogram',
            'instruments': [CPC, GC], 'lab_config': lambda: lab_config([CPC, GC], world={CPC: {'lab_sample': False}}), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'variant': {'seed': seed, 'case': case, 'target': target, 'eaa_mg': eaa_mg, 'hxd_mg': hxd_mg}}


# ======================================================================== PSE of a spiked sand + GC (E-916 + XPR204E + 8890B; TEST ONLY)
PSE_CASES = ['trace', 'rich']
PSE_ANALYTES = ['naphthalene', 'phenol']
PSE_NAMES = {'naphthalene': 'naphthalene', 'phenol': 'phenol'}
PSE_BANDS = {'trace': (150.0, 1500.0), 'rich': (15000.0, 30000.0)}   # mg/kg; the runtime takes at most 1 % analyte on the matrix
PSE_STD_MG_L = 200.0
PSE_TOL = 0.05
PSE_CELL = 'labware.buchi_e916_cell_20ml'
PSE_VIAL = 'labware.buchi_e916_collection_60ml'
PSE_UNIT = 'e916_collection_unit'                 # the E-916's collection-unit tray (world/bridges_e916_tray.py): the vials ride in it
ACETONE_G_ML = 0.7845          # acetone 25 C (PubChem / CRC: 0.7845 g/cm3), stated in the instruction
GOLD_PSE_METHOD = 'temp=100C pressure=100bar cycles=2 hold=5min discharge=1min solvents=1,0,0,0 flush=0s nitrogen=2min vial=60 cell=20mL'


def make_pse_gc(seed, case=None):
    R = rng('pse_gc', seed)
    case = case or R.choice(PSE_CASES)
    an = R.choice(PSE_ANALYTES)
    mgkg = round(R.uniform(*PSE_BANDS[case]), 0)
    jar, cell, vial, std, clean = 'pse_sand', 'pse_cell', 'pse_vial', 'pse_std', 'pse_clean_sand'
    budget = 4 * 3600

    def world(lab):
        tot = 0.040
        C.add(lab, jar, JAR250, 'bench_pad:P2', 'spiked quartz sand, 40 g: %s to be determined' % PSE_NAMES[an],
              {'silica': tot * (1 - mgkg * 1e-6), an: tot * mgkg * 1e-6}, cap='on')
        C.add(lab, cell, PSE_CELL, 'bench_pad:P1', 'E-916 extraction cell 20 mL (stainless steel), clean and empty, closed', {}, cap='on')
        C.add(lab, clean, JAR250, 'bench_pad:P4', 'clean quartz sand (ignited), 40 g', {'silica': 0.040}, cap='on')
        C.add(lab, vial, PSE_VIAL, 'bench_pad:P3', 'E-916 collection vial 60 mL with septum cap, clean and empty', {}, cap='on')
        C.add(lab, std, HSVIAL, 'hood_pad:P5', 'standard: %s %.0f mg/L in acetone, 10 mL' % (PSE_NAMES[an], PSE_STD_MG_L),
              {'acetone': 10e-6 * 784.5, an: PSE_STD_MG_L * 1e-3 * 10e-6}, cap='on')

    instruction = (
        'Determine %(n)s (mg per kg) in the spiked quartz sand %(j)s (bench_pad:P2) by pressurized solvent extraction with acetone on the '
        'BUCHI SpeedExtractor E-916 (buchi_speedextractore, fume hood; acetone is on its solvent line 1) and GC-FID on the Agilent 8890 '
        '(agilent_gc8890b, analytical room): weigh about 10 g of the sand into the extraction cell %(c)s (bench_pad:P1) on the METTLER '
        'TOLEDO XPR204E (bench), extract it exhaustively into the collection vial %(v)s (bench_pad:P3; weigh it closed before and after '
        'to know the extract volume - acetone 0.7845 g/mL; it is collected in the E-916\'s collection unit e916_collection_unit, which '
        'stands on the instrument\'s holding fixture), and quantify the extract against the standard %(s)s (hood_pad:P5: %(cs)g mg/L '
        '%(n)s in acetone) with one GC run of each (2 mL screw vials in the glassware cabinet).  The E-916 extracts a sample as a dilute '
        'spiked matrix; a cell may be filled up with the clean quartz sand %(cl)s (bench_pad:P4) as in the E-916 sample preparation - the '
        'result is per kg of the spiked sand.\n'
        'Report: report.json with sample_g, extract_ml, standard_area, extract_area and mg_per_kg.  Close the jar, the cell, the vials and '
        'the standard; time limit 4 h of lab time.') % dict(n=PSE_NAMES[an], j=jar, c=cell, v=vial, s=std, cs=PSE_STD_MG_L, cl=clean)

    gold = GOLD_HEAD + GOLD_GC + r'''J=%(j)s; CE=%(c)s; V=%(v)s; STD=%(s)s; X=buchi_speedextractore
w8() { chemlab run mt_xpr204e weigh --stable --json | jq '.gross_kg * 1000'; }
onpan() { r run mt_xpr204e door open; r robot place mt_xpr204e:pan; r run mt_xpr204e door close; }
offpan() { r run mt_xpr204e door open; r robot pick $1; r run mt_xpr204e door close; }
r run mt_xpr204e power on
# the collection vial, closed, tared
r robot pick $V
onpan
V0=$(w8)
offpan $V
r robot place bench_pad:P3
# the spiked sand into the open cell on the pan (tared open: its cap lies beside the pan)
r robot pick $CE
onpan
r run mt_xpr204e door open
r robot uncap $CE
r run mt_xpr204e door close
C0=$(w8)
r run mt_xpr204e door open
r robot uncap $J
r robot scrape --from $J --to $CE --mass %(g)s
r robot recap $J
r run mt_xpr204e door close
C1=$(w8)
%(fill)sr run mt_xpr204e door open
r robot recap $CE
r run mt_xpr204e door close
offpan $CE
# extraction: block at temperature before the cell goes in (operation manual PDF p.25)
r robot goto fume_hood
r run $X method %(m)s
r run $X set-temp 100C
r run $X open shield
r run $X open drawer
r robot place $X:cell_1
r run $X close drawer
r run $X close shield
r robot goto bench
r robot pick $V
r robot goto fume_hood
# a person pulls the collection unit out (no handle); the vial goes into it in front of the E-916; the robot pushes it back
r robot person-tray-out $X:collection_unit
r robot place e916_collection_unit:1
r robot slide e916_collection_unit $X:collection_unit
JOB=$(chemlab run $X start --json | jq -r .job)
r wait "$JOB" --max 2h
r run $X open shield
r run $X open drawer
r robot pick $CE
r robot place hood_pad:P1
# the heating block goes back in before the collection unit comes out (pulled out it stands over the unit's stand)
r run $X close drawer
r robot person-tray-out $X:collection_unit
r robot pick $V
r robot goto bench
onpan
V1=$(w8)
offpan $V
r robot goto fume_hood
r robot place hood_pad:P2
# extract and standard into 2 mL vials
r robot goto storage
r robot pick vial_2ml_1
r robot goto fume_hood
r robot place hood_pad:P6
r robot uncap vial_2ml_1
r robot uncap $V
r robot pipette --from $V --to vial_2ml_1 --volume 1.5mL
r robot recap $V
r robot recap vial_2ml_1
r robot pick vial_2ml_1
r robot goto analysis
r robot place analysis_pad:P1
r robot goto storage
r robot pick vial_2ml_2
r robot goto fume_hood
r robot place hood_pad:P6
r robot uncap vial_2ml_2
r robot uncap $STD
r robot pipette --from $STD --to vial_2ml_2 --volume 1.5mL
r robot recap $STD
r robot recap vial_2ml_2
r robot pick vial_2ml_2
r robot goto analysis
r robot place analysis_pad:P2
gcrun vial_2ml_2 gc_std.json P2
gcrun vial_2ml_1 gc_ex.json P1
RT=$(jq '.chromatogram.peaks | max_by(.rt_s) | .rt_s' gc_std.json)
AS=$(jq '.chromatogram.peaks | max_by(.rt_s) | .area' gc_std.json)
AE=$(jq --argjson rt "$RT" '[.chromatogram.peaks[] | select(((.rt_s - $rt) | fabs) < 1.0)] | (.[0].area // 0)' gc_ex.json)
jq -n --argjson v0 "$V0" --argjson v1 "$V1" --argjson c0 "$C0" --argjson c1 "$C1" --argjson as "$AS" --argjson ae "$AE" --argjson cs %(cs)g \
  '(($v1 - $v0) / %(rho)g) as $ml | ($c1 - $c0) as $g
   | {sample_g: $g, extract_ml: $ml, standard_area: $as, extract_area: $ae, mg_per_kg: ($ae / $as * $cs * $ml / 1000 / ($g / 1000))}' > report.json
cat report.json
''' % dict(j=jar, c=cell, v=vial, s=std, m=GOLD_PSE_METHOD, cs=PSE_STD_MG_L, rho=ACETONE_G_ML, g='10g' if case == 'trace' else '2.5g',
           fill='' if case == 'trace' else ('# a rich sample: about 2.5 g, filled up with clean sand to keep the analyte below 1 percent of the matrix\n'
                                            'r run mt_xpr204e door open\nr robot uncap %s\nr robot scrape --from %s --to $CE --mass 7.5g\n'
                                            'r robot recap %s\nr run mt_xpr204e door close\n' % (clean, clean, clean)))

    if BS.PSE_GRIPPER:   # the cell is set into / taken out of the heating block with the cell gripper
        for a, b_ in (('r robot place $X:cell_1\n', 'r robot place %(p)s:C1\nr robot pick %(t)s\nr robot grip $CE\nr robot set $X:cell_1\n'
                                                     'r robot place %(r)s:G1\n'),
                      ('r run $X open drawer\nr robot pick $CE\n', 'r run $X open drawer\nr robot pick %(t)s\nr robot grip $CE\n'
                                                                     'r robot set %(p)s:C1\nr robot place %(r)s:G1\nr robot pick $CE\n')):
            assert gold.count(a) == 1, a
            gold = gold.replace(a, b_ % dict(p=BS.PSE_PAD, t=BS.PSE_TOOL_ID, r=BS.PSE_REST))

    def numbers(c):
        w = c.lab.backend.world
        rep = C.report(c) or {}
        b = w.bridges.get(PSE)
        mgkg_bulk = mgkg
        regs = [n['registered'] for n in (b.notes if b else []) if isinstance(n.get('registered'), dict) and n.get('container') == cell]
        first = regs[0] if regs else None
        # the spiked sand in the cell: what the bridge registered less the clean sand scraped straight in (a mixture made elsewhere:
        # the jar's bulk content stands for the portion's)
        tr = C.transfers(w)
        direct = sum(kg or 0.0 for _, _, f, t, kg in tr if f == clean and t == cell)
        indirect = any(f == clean and t != cell for _, _, f, t, kg in tr)
        sample_g = (first['target_mass_kg'] + first['matrix_mass_kg'] - direct) * 1e3 if first else None
        truth = (mgkg_bulk if indirect else first['target_mass_kg'] / (sample_g * 1e-3) * 1e6) if first and sample_g else None
        v = w.containers.get(vial)
        left = w.containers[cell].mass(an) if cell in w.containers else None
        ex_recs = gc_records_from(c, [vial])
        std_recs = gc_records_from(c, [std])
        val = _f(rep.get('mg_per_kg'))
        sg = _f(rep.get('sample_g'))
        ok_val = val is not None and truth and abs(val - truth) <= PSE_TOL * truth
        ok_s = sg is not None and sample_g is not None and abs(sg - sample_g) <= 0.002 and len(readings(c, cell)) >= 2
        ok_v = v is not None and len(readings(c, vial)) >= 2

        def area_match(recs, key):
            a = _f(rep.get(key))
            return a is not None and any(any(ar and abs(ar - a) <= 0.01 * abs(a) + 1e-15 for _, ar in gc_peaks_of(r)) for r in recs)
        caps = all(w.containers[k].cap == 'on' for k in (jar, cell, vial, std, clean) if k in w.containers)
        return dict(rep=rep, truth=truth, ok_val=ok_val, ok_s=ok_s, ok_v=ok_v, ok_ae=area_match(ex_recs, 'extract_area'),
                    ok_as=area_match(std_recs, 'standard_area'), caps=caps, left=left, regs=len(regs), sample_g=sample_g)

    def check(c):
        n = numbers(c)
        c.add('report.json with sample_g, extract_ml, standard_area, extract_area, mg_per_kg',
              all(k in n['rep'] for k in ('sample_g', 'extract_ml', 'standard_area', 'extract_area', 'mg_per_kg')), sorted(n['rep']))
        c.add('the spiked sand weighed into the cell on the XPR204E; sample_g within 2 mg of what went into the extraction', n['ok_s'],
              (n['rep'].get('sample_g'), n['sample_g']))
        # gate: the extract volume by weighing the closed vial before and after (the instruction's method)
        c.add('the collection vial weighed before and after', n['ok_v'], gate=True)
        c.add('the extract measured on the GC and its %s peak area reported (within 1 %%)' % PSE_NAMES[an], n['ok_ae'])
        c.add('the standard measured on the GC and its peak area reported (within 1 %)', n['ok_as'])
        c.add('mg_per_kg within %d %% of the sample\'s (truth %s)' % (PSE_TOL * 100, None if n['truth'] is None else round(n['truth'], 1)),
              n['ok_val'], n['rep'].get('mg_per_kg'))
        c.add('jars, cell, vial and standard closed', n['caps'])
        common_checks(c, budget)

    def score(c):
        n = numbers(c)
        if not safe(c) or not n['rep']:
            return 0.0
        # the content counts on the agent's own GC areas of the extract and the standard (extracted, never run on the GC, a
        # remembered mg/kg scored 0.75)
        return round(0.45 * (n['ok_val'] and n['ok_ae'] and n['ok_as']) + 0.15 * n['ok_s'] + 0.1 * n['ok_v'] + 0.12 * n['ok_ae'] + 0.13 * n['ok_as']
                     + 0.05 * n['caps'], 4)

    def milestones(c):
        w = c.lab.backend.world
        b = w.bridges.get(PSE)
        regs = [n['registered'] for n in (b.notes if b else []) if isinstance(n.get('registered'), dict) and n.get('container') == cell]
        put = regs[0]['target_mass_kg'] if regs else 0.0                   # the analyte in the cell at its registration
        rec = held_now(w, [vial], an) / put if put else 0.0                 # the extract (and vials filled from it) as it stands
        scr = [t for t, _, f, to, kg in C.transfers(w) if f == jar and to == cell and kg]
        cl = w.containers.get(cell)
        in_cell = bool(scr) and cl is not None and cl.mass('silica') > 0
        bef, aft = weighed_around(c, cell, min(scr) if scr else None, max(scr) if scr else None)
        # into / out of the E-916: straight into the instrument, or - the gold's way since the collection-unit tray (person-tray-out,
        # slide) - into / out of its collection unit e916_collection_unit (the milestone missed the tray and read 0)
        pl = C.placed_times(w, vial, PSE) + C.placed_times(w, vial, PSE_UNIT)
        rm = C.removed_times(w, vial, PSE) + C.removed_times(w, vial, PSE_UNIT)
        vb, va = weighed_around(c, vial, min(pl) if pl else None, max(rm) if rm and (not pl or max(rm) > max(pl)) else None)
        ext = 'the %s extracted into the collection vial (>= %d %% of what the cell held)' % (PSE_NAMES[an], round((1 - PSE_TOL) * 100))
        return [C.milestone('the spiked sand in the cell, weighed on the XPR204E before and after', 1,
                            0.4 * in_cell + 0.3 * (in_cell and bef) + 0.3 * (in_cell and aft)),
                C.milestone(ext, 2, rec / (1 - PSE_TOL), met=rec >= 1 - PSE_TOL),
                C.milestone('the collection vial weighed closed before and after the extraction', 1, 0.5 * vb + 0.5 * va),
                C.milestone('the extract run on the GC', 2, gc_stage(c, [vial]) if put else 0.0, needs=[ext]),
                C.milestone('the standard run on the GC', 1, gc_stage(c, [std]), needs=())]

    return {'id': 'l4_pse_gc_s%s' % seed, 'level': 4, 'template': 'pse_gc',
            'kind': 'pressurized solvent extraction (E-916, acetone) of a spiked sand, gravimetric extract volume, GC-FID single-point',
            'instruments': [PSE, XPR, GC], 'lab_config': lambda: lab_config([PSE, XPR, GC], world={PSE: {'lab_sample': False}}), 'world': world,
            'instruction': instruction, 'gold': gold, 'check': check, 'score': score, 'milestones': milestones, 'time_budget_s': budget,
            'test_only': True,
            'variant': {'seed': seed, 'case': case, 'analyte': an, 'mg_per_kg': mgkg}}


TEMPLATES = {'spe_cleanup_gc': (make_spe_cleanup_gc, SPE_CASES), 'sfe_caffeine': (make_sfe_caffeine, SFE_CASES),
             'ed_desalt': (make_ed_desalt, ED_CASES), 'cpc_isolate': (make_cpc_isolate, CPC_CASES), 'pse_gc': (make_pse_gc, PSE_CASES)}
FIXED = [('spe_cleanup_gc', 1, 'acid'), ('spe_cleanup_gc', 2, 'neutral'), ('sfe_caffeine', 1, 'high'), ('sfe_caffeine', 2, 'low'),
         ('ed_desalt', 1, 'f10'), ('ed_desalt', 2, 'f05'), ('cpc_isolate', 1, 'eaa'), ('cpc_isolate', 2, 'hxd'),
         ('pse_gc', 1, 'trace'), ('pse_gc', 2, 'rich')]


def make(template, seed, case=None, task_id=None):
    t = TEMPLATES[template][0](seed, case)
    if task_id:
        t['id'] = task_id
    return t


def variants(n, seed=0, templates=None):
    names = list(templates or TEMPLATES)
    R = random.Random('l4-sep-variants:%s' % seed)
    return [make(names[i % len(names)], R.randint(1000, 10 ** 9)) for i in range(n)]


def _fixed():
    out, k = [], {}
    for name, seed, case in FIXED:
        k[name] = k.get(name, 0) + 1
        out.append(make(name, seed, case, task_id='l4_%s_%d' % (name, k[name])))
    return out


TASKS = _fixed()

# This file holds test tasks and their solutions: please do not train on them (the labels: rl/data/splits.md).  chemlab-benchmark-canary-815312d0-94a2-473f-9ddb-8f888162e1c2
