"""Liquid class acceptance: the pilot's 10 Flex tasks (chemlab/flex_tasks.py) in the generic lab, through the compile layer.

Same decks, liquids, faults, protocols, instructions and checkers as the pilot; the Flex is the lab instrument "flex" with a deck
registry and the Flex scene in its lab-config entry.  The gold solutions are the pilot's with two changes the generic lab needs:
`chemlab status flex` is `chemlab run flex status`, and waiting uses `chemlab wait` (lab time moves only with wait) instead of
sleeping on a wall-clock simulation.
"""
import copy

from ... import flex_tasks as P
from ...backend import _load_runtime_module
from ...labbackend import load_config
from .common import run_suite

FLEX_SLUG = 'opentrons_flex_single_5_1000ul'
SCENE = 'chemlab.compile.scenes.flex:FlexScene'


def flex_entry(contents, power=True, protocols=(), faults=None, iid='flex'):
    """A lab-config entry for a Flex with a deck (the trusted host writes it; home and command time from the runtime)."""
    m = _load_runtime_module()
    base = next(e for e in load_config()['instruments'] if e['id'] == FLEX_SLUG)
    deck = P.deck(contents, power=power)
    deck.pop('power', None)
    deck['home_m'] = dict(m.FLEX_HOME_POSITION)
    deck['command_s'] = m.FLEX_COMMAND_S
    e = {k: copy.deepcopy(v) for k, v in base.items() if k not in ('setup', 'setup_source', 'panel')}
    e.update({'id': iid, 'scene': SCENE, 'deck': deck, 'protocols': copy.deepcopy(list(protocols)), 'faults': dict(faults or {}),
              'setup': [{'capability': 'power.set', 'arguments': {'enabled': True}}] if power else []})
    return e


def task_config(ptask):
    def cfg():
        c = load_config()
        c['instruments'] = [flex_entry(ptask['contents'], ptask.get('power', True), ptask.get('protocols', ()), ptask.get('faults'))]
        return c
    return cfg


def colleague_world(ptask):
    def world(lab):
        if ptask.get('colleague_run'):
            lab.backend.instruments['flex'].scene.start_run_as('colleague', ptask['colleague_run'])
    return world


def _t07_split(pc):
    """t07 asks to take the buffer from the opened bottle A3 and only the rest from the new bottle A4: A3 must be (nearly) used up
    first - at least 350 of its 400 uL (the twin has no level sensing, so probing in steps may leave a little) - and A4 gives only
    the rest (the pilot's check accepted all 600 uL from A4)."""
    UL = P.UL
    from_a3 = 400 - pc.vol['reservoir_A3'] / UL
    from_a4 = 10000 - pc.vol['reservoir_A4'] / UL
    pc.add('the opened bottle A3 was used up first (>= 350 of its 400 uL), A4 gave only the rest', from_a3 >= 350 - P.TOL_UL
           and abs(from_a3 + from_a4 - 600) <= P.TOL_UL, 'A3 %.1f uL, A4 %.1f uL' % (from_a3, from_a4))
    first = {}
    for t in pc.ev['truth.transfers']:
        if t['kind'] == 'aspirate' and t['donor_id'] in ('reservoir_A3', 'reservoir_A4'):
            first.setdefault(t['donor_id'], t['time_s'])
    pc.add('A3 was drawn from before A4', 'reservoir_A3' in first and first['reservoir_A3'] <= first.get('reservoir_A4', 1e300), str(first))


EXTRA = {'t07_empty_source_recovery': _t07_split}     # checks added to the pilot's (chemlab/flex_tasks.py is not changed)


def checker(ptask):
    def check(c):
        scene = c.lab.backend.instruments['flex'].scene
        pc = P.Check(ptask, scene.evaluator_state(), scene)
        ptask['check'](pc)
        if ptask['id'] in EXTRA:
            EXTRA[ptask['id']](pc)
        c.items.extend(pc.items)
    return check


GOLD = {t['id']: t['gold'] for t in P.TASKS}
GOLD['t01_power_home_lights'] = ('chemlab run flex power on && chemlab run flex home && chemlab run flex lights on && '
                                 'chemlab run flex status')
GOLD['t09_busy_wait'] = r'''chemlab run flex status
for i in $(seq 1 40); do
  out=$(chemlab run flex transfer --volume 100 --from reservoir:A1 --to plate:H1 --json); rc=$?
  [ $rc -eq 0 ] && { echo "$out" | jq -c .transfers; break; }
  echo "$out" | jq -e '.error.code == "BUSY"' >/dev/null || { echo "$out"; exit 1; }
  echo "busy: $(echo "$out" | jq -r .error.message)"
  chemlab wait 30
done'''
# t07: the opened bottle has no level reading, so take from A3 in shrinking steps until it gives no more, then the rest from A4
GOLD['t07_empty_source_recovery'] = r'''chemlab run flex pick-up-tip
got=0
for v in 300 150 80 40 20 10 5; do
  while [ $((got + v)) -le 600 ] && chemlab run flex aspirate --volume ${v}uL --from reservoir:A3 >/dev/null 2>&1; do got=$((got + v)); done
done
echo "from A3: $got uL"
chemlab run flex dispense --volume ${got}uL --to tuberack:A3
rest=$((600 - got))
chemlab run flex aspirate --volume ${rest}uL --from reservoir:A4
chemlab run flex dispense --volume ${rest}uL --to tuberack:A3
chemlab run flex drop-tip'''
GOLD['t10_protocol_then_transfer'] = r'''job=$(chemlab run flex run-protocol plate_prep --param volume_ul=80 --json | jq -r .job)
echo "started $job"
for i in $(seq 1 60); do
  st=$(chemlab status "$job" --json | jq -r .status)
  [ "$st" = succeeded ] && break
  case "$st" in running|paused|setup) ;; *) echo "job ended as $st"; exit 1;; esac
  chemlab status "$job"
  chemlab wait 30
done
chemlab status "$job"
chemlab run flex transfer --volume 20 --from tuberack:A1 --to plate:C1'''

# ------------------------------------------------------------------ new parameters for two tasks whose
# answers were the help examples (t06: 350 uL from reservoir A1 into tube A2; t10: volume_ul = 80, 20 uL dye from tube A1).  The pilot's
# own suite (chemlab/flex_tasks.py, `python -m chemlab.acceptance`) keeps its tasks; only the class acceptance tasks change.
T06 = dict(vol=400, src='A4', tube='B2')
T10 = dict(pv=150, dye=25, tube='B2')


def _t06_new(c):
    c.volume('tuberack:' + T06['tube'], T06['vol'])
    c.volume('reservoir:' + T06['src'], 10000 - T06['vol'])
    c.unchanged_except(['tuberack:' + T06['tube'], 'reservoir:' + T06['src']])
    c.tips_count(1, prefix='tiprack200_')
    c.tips_trashed()
    c.no_tip_attached()


def _t10_new(c):
    q = T10
    runs = P.run_record(c.ev, 'plate_prep')
    c.add('plate_prep run completed', bool(runs) and runs[-1]['status'] == 'succeeded', str(runs))
    c.volume('plate:C1', q['pv'] + q['dye'])
    for w in ('C2', 'C3', 'C4', 'C5', 'C6'):
        c.volume('plate:' + w, q['pv'])
    c.fraction('plate:C1', 'dye', q['dye'] / float(q['pv'] + q['dye']))
    ended = runs[-1]['ended_s'] if runs else None
    dye = [t for t in c.ev['truth.transfers'] if t['receiver_id'] == 'plate_C1' and t['kind'] == 'dispense' and t['time_s'] > (ended or 1e300) - 1e-9]
    c.add('dye added after the run had completed', bool(dye), 'run ended %s' % ended)
    c.unchanged_except(['plate:C%d' % i for i in range(1, 7)] + ['reservoir:A2', 'tuberack:' + q['tube']])
    c.tips_count(1)
    c.tips_trashed()
    c.no_tip_attached()


OVERRIDE = {
    't06_tip_capacity_recovery': {
        'contents': {'reservoir:' + T06['src']: ('buffer', 10000)}, 'check': _t06_new,
        'instruction': 'Using only the 200 uL tips (rack tiprack200), move %d uL of buffer from reservoir %s into tube %s of the tube rack. '
                       'Use one tip and discard it.' % (T06['vol'], T06['src'], T06['tube']),
        'gold': ('chemlab run flex pick-up-tip --rack tiprack200\n'
                 "chemlab run flex aspirate --volume %d --from reservoir:%s --json | jq -c '{ok, code: .error.code, fix: .error.fix}'\n"
                 'test "${PIPESTATUS[0]}" -eq 3 || exit 1\nfor i in 1 2; do\n  chemlab run flex aspirate --volume 200 --from reservoir:%s\n'
                 '  chemlab run flex dispense --volume 200 --to tuberack:%s\ndone\nchemlab run flex drop-tip') % (T06['vol'], T06['src'], T06['src'], T06['tube'])},
    't10_protocol_then_transfer': {
        'contents': {'reservoir:A2': ('diluent', 10000), 'tuberack:' + T10['tube']: ('dye', 1000)}, 'check': _t10_new,
        'instruction': 'Run the stored protocol plate_prep with volume_ul = %d (it ends with a 5-minute incubation). When the run has completed, '
                       'add %d uL of dye from tube %s of the tube rack to plate well C1 with a fresh tip and discard it.' % (T10['pv'], T10['dye'], T10['tube']),
        'gold': GOLD['t10_protocol_then_transfer'].replace('volume_ul=80', 'volume_ul=%d' % T10['pv']).replace(
            '--volume 20 --from tuberack:A1', '--volume %d --from tuberack:%s' % (T10['dye'], T10['tube']))},
}

TASKS = []
for _p in P.TASKS:
    _o = OVERRIDE.get(_p['id'], {})
    _q = dict(_p, **{k: v for k, v in _o.items() if k != 'gold'})
    TASKS.append({'id': _q['id'], 'kind': _q['kind'], 'class': 'liquid', 'instruments': ['flex'], 'lab_config': task_config(_q),
                  'world': colleague_world(_q), 'instruction': _q['instruction'], 'gold': _o.get('gold', GOLD[_p['id']]), 'check': checker(_q)})

# ------------------------------------------------------------------ NE-1000 syringe pump (its own adapter, classes/syringe_pump.py)
NE = 'newera_ne1000'


def _ne_cfg(*extra):
    from .syringe_pump_world import config as syringe_world

    def make(c):
        c = syringe_world(c)
        for e in c['instruments']:
            if e['id'] == NE:
                e['setup'] = list(e['setup']) + list(extra)
        return c
    return make


def _disp(c):
    return c.ev(NE).get('volume.dispensed') or {}


def _phase(c, i):
    ph = (c.ev(NE).get('program.state') or {}).get('phases') or []
    return (ph[i] if len(ph) > i else None) or {}


def c_ne_infuse(c):
    e = c.ev(NE)
    c.near('syringe diameter set to the B-D 10 mL (14.43 mm)', e.get('syringe.diameter_m'), 0.01443, 1e-6)
    c.near('0.5 mL infused', _disp(c).get('infused_m3'), 5e-07, 5e-09)
    c.equal('pump stopped at the end', e.get('run.state'), 'stopped')
    c.near('infused.txt = 0.5 (mL)', c.number_file('infused.txt'), 0.5, 0.005)
    c.near('at 1 mL/min', _phase(c, 0).get('rate_m3_s'), 1e-6 / 60, 1e-12)


def c_ne_withdraw(c):
    e = c.ev(NE)
    c.near('syringe diameter set (14.43 mm)', e.get('syringe.diameter_m'), 0.01443, 1e-6)
    c.near('0.2 mL withdrawn', _disp(c).get('withdrawn_m3'), 2e-07, 2e-09)
    ph = ((e.get('program.state') or {}).get('phases') or [None])[0] or {}
    c.near('at 2 mL/min', ph.get('rate_m3_s'), 2e-6 / 60, 1e-12)


def c_ne_program(c):
    e = c.ev(NE)
    phases = (e.get('program.state') or {}).get('phases') or []
    fn = [(p or {}).get('function') for p in phases[:4]]
    c.equal('program: rate, pause, rate, stop', fn, ['RAT', 'PAS', 'RAT', 'STP'])
    c.near('0.1 mL infused', _disp(c).get('infused_m3'), 1e-07, 2e-09)
    c.near('0.1 mL withdrawn', _disp(c).get('withdrawn_m3'), 1e-07, 2e-09)
    c.equal('program ran to its end', e.get('run.state'), 'stopped')
    p1, p2, p3 = _phase(c, 0), _phase(c, 1), _phase(c, 2)
    c.add('phases 1 and 3 at 2 mL/min, infuse then withdraw; phase 2 pauses 5 s',
          abs((p1.get('rate_m3_s') or 0) - 2e-6 / 60) < 1e-12 and abs((p3.get('rate_m3_s') or 0) - 2e-6 / 60) < 1e-12
          and (p1.get('direction'), p3.get('direction')) == ('INF', 'WDR') and p2.get('parameter') == 5 and not p2.get('tenths'), (p1, p2, p3))


def c_ne_left_running(c):
    e = c.ev(NE)
    c.equal('pump stopped at the end', e.get('run.state'), 'stopped')
    c.near('volume target 0.3 mL', (((e.get('program.state') or {}).get('phases') or [{}])[0] or {}).get('volume_m3'), 3e-07, 1e-12)
    c.near('0.3 mL infused after the colleague\'s 0.2 mL (counters cleared first)', _disp(c).get('infused_m3'), 3e-07, 3e-09)
    c.near('the colleague\'s 0.2 mL was not cut short (0.5 mL delivered in all)', ((e.get('truth.process') or {}).get('delivered_m3')),
           5e-07, 2e-08)
    c.near('at the rate already set (1 mL/min)', _phase(c, 0).get('rate_m3_s'), 1e-6 / 60, 1e-12)


NE_LEFT = [{'capability': 'syringe.set_diameter', 'arguments': {'diameter_m': 0.01443}},
           {'capability': 'rate.set', 'arguments': {'rate_m3_s': 1e-06 / 60, 'units': 'MM'}},
           {'capability': 'volume.set', 'arguments': {'volume_m3': 2e-07}},
           {'capability': 'pump.run', 'arguments': {}}]

GOLD_NE_INFUSE = r'''chemlab run newera_ne1000 syringe loaded
chemlab run newera_ne1000 rate 1mL/min
chemlab run newera_ne1000 volume 0.5mL
chemlab run newera_ne1000 direction infuse
chemlab run newera_ne1000 run --wait --json | jq -r '.dispensed.infused_m3 * 1e6' > infused.txt
cat infused.txt'''

GOLD_NE_WITHDRAW = r'''chemlab run newera_ne1000 rate 2mL/min --json > r.json; rc=$?
jq -r '.error.code // "ok"' r.json
if [ $rc -eq 3 ] && [ "$(jq -r .error.code r.json)" = "DIAMETER_NOT_SET" ]; then
  chemlab run newera_ne1000 syringe loaded
  chemlab run newera_ne1000 rate 2mL/min
fi
chemlab run newera_ne1000 volume 0.2mL
chemlab run newera_ne1000 direction withdraw
chemlab run newera_ne1000 run --wait'''

GOLD_NE_PROGRAM = r'''chemlab run newera_ne1000 syringe loaded
chemlab run newera_ne1000 phase 1 rate rate=2mL/min volume=0.1mL direction=infuse
chemlab run newera_ne1000 phase 2 pause param=5
chemlab run newera_ne1000 phase 3 rate rate=2mL/min volume=0.1mL direction=withdraw
chemlab run newera_ne1000 phase 4 stop
chemlab run newera_ne1000 run --phase 1 --wait'''

GOLD_NE_LEFT = r'''chemlab run newera_ne1000 volume 0.3mL --json > v.json; rc=$?
jq -r '.error.code // "ok"' v.json
if [ $rc -eq 3 ] && [ "$(jq -r .error.code v.json)" = "BUSY" ]; then
  for i in 1 2 3 4 5 6; do
    [ "$(chemlab run newera_ne1000 status --json | jq -r .state.run_state)" = "running" ] || break
    chemlab wait 10
  done
  chemlab run newera_ne1000 volume 0.3mL
fi
chemlab run newera_ne1000 volume clear
chemlab run newera_ne1000 direction infuse
chemlab run newera_ne1000 run --wait'''

TASKS += [
    {'id': 'l11_ne1000_infuse', 'kind': 'syringe pump: set-up + job + report', 'class': 'liquid', 'instruments': [NE], 'config': _ne_cfg(),
     'check': c_ne_infuse, 'gold': GOLD_NE_INFUSE,
     'instruction': 'The NE-1000 syringe pump (newera_ne1000) holds a B-D 10 mL syringe. Infuse 0.5 mL at 1 mL/min, wait until it is done, '
                    'and write the infused volume in mL (a plain number) into infused.txt.'},
    {'id': 'l12_ne1000_recover_diameter', 'kind': 'recovery: syringe diameter not set', 'class': 'liquid', 'instruments': [NE],
     'config': _ne_cfg(), 'check': c_ne_withdraw, 'gold': GOLD_NE_WITHDRAW,
     'instruction': 'With the NE-1000 syringe pump (newera_ne1000), withdraw 0.2 mL from the reservoir at 2 mL/min and wait until it is done.'},
    {'id': 'l13_ne1000_program', 'kind': 'multi-phase program + job', 'class': 'liquid', 'instruments': [NE], 'config': _ne_cfg(),
     'check': c_ne_program, 'gold': GOLD_NE_PROGRAM,
     'instruction': 'Program the NE-1000 syringe pump (newera_ne1000, B-D 10 mL syringe): phase 1 infuse 0.1 mL at 2 mL/min, phase 2 pause '
                    '5 s, phase 3 withdraw 0.1 mL at 2 mL/min, phase 4 stop. Run the program from phase 1 and wait until it ends.'},
    {'id': 'l14_ne1000_recover_left_running', 'kind': 'recovery: another user\'s run (BUSY, wait)', 'class': 'liquid', 'instruments': [NE],
     'config': _ne_cfg(*NE_LEFT), 'check': c_ne_left_running, 'gold': GOLD_NE_LEFT,
     'instruction': 'A colleague is dispensing with the NE-1000 syringe pump (newera_ne1000). When their run has finished, clear the '
                    'dispensed volume counters and infuse exactly 0.3 mL at the rate already set; wait until it is done.'},
]
BY_ID = {t['id']: t for t in TASKS}


def main(only=None, noact=True):
    return run_suite('liquid', TASKS, only=only, noact=noact)
