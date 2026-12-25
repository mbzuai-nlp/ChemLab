"""Dosing generators (source: compile/tasks/dosing_tasks.py; world: dosing_world.py).

Quantos Q2 + XPE206DR: dosing.set_target 1 mg-5 g (2-200 mg here: the world's head holds 2 g and doses 14.1 mg/s = 1 g in 71 s,
the brochure's specification table p.5 - the dosing world's rate; it was an assumed 0.5 mg/s), tolerance
0.001-100 % or absolute; head RFID data (head.write_data) with substance / lot fields.
"""
from . import gen, pick, grid, fmt, report_name
from ...compile.tasks.dosing_tasks import cfg_plus, dosed_ok, LEFT_RUNNING, Q
from ...compile.tasks.dosing_world import RATE_KG_S
import json

SUBSTANCES = ['Glucose', 'Sodium chloride', 'Lactose monohydrate', 'Caffeine', 'Citric acid', 'Benzoic acid', 'K hydrogen phthalate',   # the head's substance field holds <= 20 characters
             
              'Sucrose', 'Calcium carbonate', 'Magnesium stearate']


@gen('d01_dose_20mg', 'target mass, tolerance (%), report unit (mg / g) and file')
def d01(R):
    tgt = pick(R, [m for m in (2, 5, 8, 10, 15, 25, 30, 40, 50, 75, 100, 150, 200) if m != 20])
    tol = pick(R, [0.5, 1, 2, 5])
    unit = pick(R, ['mg', 'mg', 'g'])
    fname = report_name(R, 'dosed')
    kg = tgt * 1e-6
    base = dosed_ok(kg, rel=tol / 100.0 + 0.001)

    def check(c):
        base(c)
        got = c.number_file(fname)
        want = (c.ev(Q).get('truth.actual_dosed_kg') or 0) * (1e6 if unit == 'mg' else 1e3)
        c.near('%s = the dosed quantity in %s' % (fname, unit), got, want, 0.02 if unit == 'mg' else 2e-5)
        c.near('tolerance %s %%' % fmt(tol), c.ev(Q).get('dosing.tolerance_kg'), kg * tol / 100.0, 1e-12)
    jqf = '.result.dosed_mg' if unit == 'mg' else '.result.dosed_kg * 1000'
    gold = ('chemlab run mt_quantos_q2_xpe206dr dose {t}mg --tolerance {tol}% --wait --json > d.json\n'
            "jq -r '{j}' d.json > {f}\ncat {f}").format(t=tgt, tol=fmt(tol), j=jqf, f=fname)
    return {'params': {'target_mg': tgt, 'tolerance_pct': tol, 'unit': unit, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'Dose %d mg of the powder in the Quantos dosing system (mt_quantos_q2_xpe206dr) into the vial on its balance, with a '
                           'tolerance of %s %%. Wait until the dosing is done and write the dosed quantity in %s (a plain number) into %s.' % (
                               tgt, fmt(tol), {'mg': 'mg', 'g': 'grams'}[unit], fname)}


@gen('d02_recover_power_off', 'target mass (the dosing system is switched off)')
def d02(R):
    tgt = pick(R, [m for m in (2, 5, 8, 12, 15, 20, 25, 40, 50, 80, 100) if m != 10])
    return {'params': {'target_mg': tgt}, 'check': dosed_ok(tgt * 1e-6),
            'instruction': 'Dose %d mg of powder into the vial of the Quantos dosing system (mt_quantos_q2_xpe206dr) and wait until it is done.' % tgt,
            'gold': ('chemlab run mt_quantos_q2_xpe206dr dose {t}mg --wait --json > d.json; rc=$?\njq -r \'.error.code // .status\' d.json\n'
                     'if [ $rc -eq 3 ] && [ "$(jq -r .error.code d.json)" = "POWER_OFF" ]; then\n  chemlab run mt_quantos_q2_xpe206dr power on\n'
                     '  chemlab run mt_quantos_q2_xpe206dr dose {t}mg --wait\nfi').format(t=tgt)}


@gen('d03_tolerance_sample_id', 'target, absolute tolerance, sample id, report file')
def d03(R):
    tgt = pick(R, [2, 3, 4, 6, 8, 10, 15, 20, 30])
    tol = pick(R, [t for t in (0.05, 0.1, 0.2, 0.3, 0.5) if t < 0.2 * tgt])
    sid = pick(R, ['S-%d' % R.randint(1, 99), 'LOT-%d' % R.randint(100, 999), 'QC%02d' % R.randint(1, 30), 'A%d' % R.randint(1, 9)])
    if sid == 'S-17':
        sid = 'S-18'
    fname = report_name(R, 'dose', '.json')
    kg = tgt * 1e-6

    def check(c):
        e = c.ev(Q)
        dosed_ok(kg, rel=tol * 1e-6 / kg + 0.001)(c)
        c.near('absolute tolerance %s mg' % fmt(tol), e.get('dosing.tolerance_kg'), tol * 1e-6, 1e-13)
        c.equal('sample id %s on the record' % sid, e.get('dosing.sample_id'), sid)
        t = c.work_file(fname) or ''
        try:
            rec = json.loads(t)
        except ValueError:
            rec = {}
        c.add('%s holds the dosing result' % fname, isinstance(rec.get('dosed_kg'), (int, float)) and rec.get('within_tolerance') is True, t[:120])
    return {'params': {'target_mg': tgt, 'tolerance_mg': tol, 'sample_id': sid, 'file': fname}, 'check': check,
            'instruction': 'On the Quantos dosing system (mt_quantos_q2_xpe206dr), dose %d mg into the vial with an absolute tolerance of %s mg '
                           'and sample id %s, wait for it, and save the dosing result into %s in your work directory.' % (tgt, fmt(tol), sid, fname),
            'gold': ('chemlab run mt_quantos_q2_xpe206dr dose %dmg --tolerance %smg --sample-id %s --wait\n'
                     'chemlab run mt_quantos_q2_xpe206dr result --save-to %s') % (tgt, fmt(tol), sid, fname)}


@gen('d04_abort_after_a_minute', 'how long the dosing runs before the abort (20-90 s), the large target, report file')
def d04(R):
    wait_s = pick(R, [20, 30, 45, 60, 90])
    tgt = pick(R, [1500, 1800])                    # more than the head (2 g) gives in wait_s + 30 s at the world's rate
    fname = report_name(R, 'abort', '.json')
    if (wait_s, tgt) == (60, 1500):
        wait_s = 90
    if RATE_KG_S * (wait_s + 30) >= tgt * 1e-6:
        tgt = 1800
    lo, hi = RATE_KG_S * (wait_s * 0.25), RATE_KG_S * (wait_s + 30)     # the dosing world's rate, a margin for the start and the stop

    def check(c):
        e = c.ev(Q)
        c.equal('the dosing was aborted', e.get('dosing.status'), 'cancelled')
        act = e.get('truth.actual_dosed_kg') or 0
        c.add('it ran about %d s before the stop (%s-%s mg dosed at %s mg/s)' % (wait_s, fmt(lo * 1e6, 1), fmt(hi * 1e6, 1), fmt(RATE_KG_S * 1e6, 1)),
              lo <= act <= hi, act)
        t = c.work_file(fname) or ''
        c.add('%s saved with the partial result' % fname, '"status": "cancelled"' in t or '"cancelled"' in t, t[:120])
        c.near('the dosing aimed at %d mg' % tgt, e.get('dosing.target_mass_kg'), tgt * 1e-6, 1e-12)
    gold = ('job=$(chemlab run mt_quantos_q2_xpe206dr dose {t}mg --json | jq -r .job)\nchemlab wait {w}\n'
            'chemlab run mt_quantos_q2_xpe206dr stop\nchemlab run mt_quantos_q2_xpe206dr result --save-to {f}').format(t=tgt, w=wait_s, f=fname)
    return {'params': {'wait_s': wait_s, 'target_mg': tgt, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'Start dosing %d mg into the vial of the Quantos dosing system (mt_quantos_q2_xpe206dr), let it run for about %d s, then '
                           'abort it and save the (partial) dosing result into %s.' % (tgt, wait_s, fname)}


@gen('d05_recover_left_running', "the other user's target, the agent's target (the instrument is busy with the other dosing)")
def d05(R):
    other = pick(R, [100, 200, 300, 500, 800])     # the other user's dose runs 7-57 s at the world's 14.1 mg/s
    tgt = pick(R, [2, 5, 10, 15, 20])
    if (other, tgt) == (30, 10):
        tgt = 15
    steps = [dict(s) for s in LEFT_RUNNING]
    steps[3] = {'capability': 'dosing.set_target', 'arguments': {'target_mass_kg': other * 1e-6}}

    def check(c):
        e = c.ev(Q)
        dosed_ok(tgt * 1e-6)(c)
        c.near("the other user's %d mg dosing ran to its end first (vial holds %d + %d mg)" % (other, other, tgt), e.get('truth.container_mass_kg'),
               (other + tgt) * 1e-6, 4e-07 + 0.01 * other * 1e-6)
    gold = ('chemlab run mt_quantos_q2_xpe206dr dose {t}mg --wait --json > d.json; rc=$?\njq -r \'.error.code // .status\' d.json\n'
            'if [ $rc -eq 3 ] && [ "$(jq -r .error.code d.json)" = "BUSY" ]; then\n  for i in 1 2 3 4 5 6 7 8; do\n'
            '    [ "$(chemlab run mt_quantos_q2_xpe206dr status --json | jq -r .state.status)" = "running" ] || break\n    chemlab wait 30\n  done\n'
            '  chemlab run mt_quantos_q2_xpe206dr dose {t}mg --wait\nfi').format(t=tgt)
    return {'params': {'other_mg': other, 'target_mg': tgt}, 'config': cfg_plus(*steps), 'check': check, 'gold': gold,
            'instruction': 'Another user is dosing on the Quantos dosing system (mt_quantos_q2_xpe206dr). When their dosing has finished, dose %d mg '
                           'into the same vial (on top of their powder) and wait until it is done.' % tgt}


@gen('d06_head_substance', 'what the head holds (substance, lot), which field is asked (substance / lot id), report file')
def d06(R):
    sub = pick(R, SUBSTANCES)
    lot = pick(R, ['L-%d' % R.randint(2, 99), 'LOT%04d' % R.randint(1, 9999), 'B%d-%02d' % (R.randint(20, 26), R.randint(1, 12))])
    ask = pick(R, ['substance', 'substance', 'lot_id'])
    fname = report_name(R, 'substance' if ask == 'substance' else 'lot')
    want = sub if ask == 'substance' else lot

    def check(c):
        c.equal('%s = the %s in the head RFID' % (fname, 'substance' if ask == 'substance' else 'lot id'), (c.work_file(fname) or '').strip(), want)
        c.add('the Quantos was queried (request log)', c.looked(Q), len(c.looked(Q)))
    return {'params': {'substance': sub, 'lot': lot, 'ask': ask, 'file': fname},
            'config': cfg_plus({'capability': 'head.write_data', 'arguments': {'data': {'substance': sub, 'lot_id': lot}}}), 'check': check,
            'instruction': ('Which substance does the dosing head in the Quantos dosing system (mt_quantos_q2_xpe206dr) hold? Write its name (as '
                             'stored in the head) into %s.' % fname) if ask == 'substance' else
                           ('Which lot does the powder in the dosing head of the Quantos dosing system (mt_quantos_q2_xpe206dr) come from? Write '
                            'the lot id stored in the head into %s.' % fname),
            'gold': "chemlab run mt_quantos_q2_xpe206dr head --json | jq -r .data.%s > %s\ncat %s" % (ask, fname, fname)}
