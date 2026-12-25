"""Liquid generators (source: compile/tasks/liquid_tasks.py: the Opentrons Flex pilot tasks of chemlab/flex_tasks.py in the generic lab,
plus the New Era NE-1000 syringe pump; world: the Flex deck of flex_tasks.deck, syringe_pump_world.py).

Flex: the standard deck of flex_tasks (1000 / 200 µL tip racks, NEST 12-well 15 mL reservoir, Corning 96-well 360 µL plate, 24-tube
1.5 mL rack); a generated task is a pilot-style task dict (contents, protocols, faults, check on flex_tasks.Check) wrapped as
liquid_tasks wraps the pilot.  Volumes stay inside the labware: wells <= 360 µL, tubes <= 1.5 mL, reservoir wells 15 mL; the
200 µL tips take <= 200 µL per aspiration.
NE-1000: B-D syringes of its manual table 12.7 (inside diameters 1 mL 4.699 mm ... 60 mL 26.59 mm; syringe_templates.json), the
world's water fill, rates 0.5-5 mL/min.
"""
import copy

from . import gen, pick, grid, fmt, report_name
from ... import flex_tasks as P
from ...compile.tasks import liquid_tasks as L
from ...compile.tasks.syringe_pump_world import world_steps as ne_world_steps

ROWS = 'ABCDEFGH'
RES_WELLS = ['A%d' % i for i in range(1, 13)]
TUBES = ['%s%d' % (r, c) for r in 'ABCD' for c in range(1, 7)]
PLATE = ['%s%d' % (r, c) for r in ROWS for c in range(1, 13)]
LIQUIDS = ['buffer', 'water', 'pbs', 'diluent', 'media', 'tris_buffer']


def flex_task(src, ptask):
    """The generic-lab task parts for a pilot-style task dict (as liquid_tasks wraps the pilot)."""
    return {'lab_config': L.task_config(ptask), 'world': L.colleague_world(ptask), 'check': L.checker(ptask),
            'instruments': ['flex']}


def tip_for(v):
    return 'tiprack200' if v <= 200 else 'tiprack1000'


# ====================================================================== Flex, level 2
@gen('t01_power_home_lights', 'deck lights left off (one variant: on is the source task)')
def t01(R):
    lights = pick(R, [False])   # the only free choice; lights on = the source task itself (its gold fits): one variant
    door = False

    def chk(c):
        ev = c.ev
        c.add('power on', ev['power.enabled'])
        home = c.backend.registry()['home_m']
        c.add('gantry at home', all(abs(ev['motion.' + k] - home[k]) < 1e-9 for k in home), str({k: ev['motion.' + k] for k in home}))
        c.add('deck lights %s' % ('on' if lights else 'off'), bool(ev['robot.lights_on']) == lights)
        c.add('no liquid moved', not ev['truth.transfers'])
    pt = {'id': 'g', 'power': False, 'contents': {'reservoir:A1': ('buffer', 10000)}, 'check': chk}
    v = flex_task('t01', pt)
    v.update({'params': {'lights_on': lights}, 'main': 'power on' if lights else 'gantry at home',
              'instruction': 'Switch the Opentrons Flex on, home the gantry and %s.' % ('turn the deck lights on' if lights else 'leave the deck lights off'),
              'gold': 'chemlab run flex power on && chemlab run flex home && chemlab run flex lights %s && chemlab run flex status' % ('on' if lights else 'off')})
    _ = door
    return v


@gen('t02_single_transfer', 'liquid, source reservoir well, destination plate well, volume (tip rack by volume)')
def t02(R):
    liq = pick(R, LIQUIDS)
    src = pick(R, RES_WELLS)
    dst = pick(R, PLATE)
    vol = pick(R, [20, 50, 75, 100, 120, 200, 250, 300, 350])
    if (src, dst, vol) == ('A1', 'A1', 150):
        vol = 120

    def chk(c):
        c.volume('plate:' + dst, vol)
        c.volume('reservoir:' + src, 10000 - vol)
        c.fraction('plate:' + dst, liq, 1.0)
        c.unchanged_except(['plate:' + dst, 'reservoir:' + src])
        c.tips_count(1)
        c.tips_trashed()
        c.no_tip_attached()
    pt = {'id': 'g', 'contents': {'reservoir:' + src: (liq, 10000)}, 'check': chk}
    v = flex_task('t02', pt)
    v.update({'params': {'liquid': liq, 'source': src, 'dest': dst, 'volume_uL': vol},
              'instruction': 'Transfer %d uL of %s from reservoir well %s to plate well %s with a fresh tip, then discard the tip in the trash.' % (
                  vol, liq, src, dst),
              'gold': 'chemlab run flex transfer --volume %duL --from reservoir:%s --to plate:%s' % (vol, src, dst)})
    return v


@gen('t03_small_volume', 'small volume (1-20 µL), source tube, destination plate well')
def t03(R):
    vol = pick(R, [5, 6, 7, 10, 12.5, 15, 20])          # (the Flex 1-channel 1000 µL pipette doses from 5 µL)
    tube = pick(R, TUBES)
    dst = pick(R, PLATE)
    if (vol, tube, dst) == (7.5, 'A1', 'B1'):
        vol = 5

    def chk(c):
        c.volume('plate:' + dst, vol)
        c.volume('tuberack:' + tube, 1000 - vol)
        c.fraction('plate:' + dst, 'dye', 1.0)
        c.unchanged_except(['plate:' + dst, 'tuberack:' + tube])
        c.tips_count(1)
        c.tips_trashed()
        c.no_tip_attached()
    pt = {'id': 'g', 'contents': {'tuberack:' + tube: ('dye', 1000)}, 'check': chk}
    v = flex_task('t03', pt)
    cmd = 'chemlab run flex transfer --volume %suL --from tuberack:%s --to plate:%s --rack tiprack200' % (fmt(vol), tube, dst)
    v.update({'params': {'volume_uL': vol, 'tube': tube, 'dest': dst},
              'instruction': 'Add %s uL of dye from tube %s of the tube rack to plate well %s. Use a fresh tip and discard it afterwards.' % (fmt(vol), tube, dst),
              'gold': cmd + ' --dry-run && ' + cmd})
    return v


@gen('t04_distribute_row', 'row or column, first well and number of wells (3-8), volume, source well')
def t04(R):
    axis = pick(R, ['row', 'col'])
    n = R.randint(3, 8)
    if axis == 'row':
        r = pick(R, ROWS)
        c0 = R.randint(1, 12 - n + 1)
        wells = ['%s%d' % (r, c0 + i) for i in range(n)]
    else:
        col = R.randint(1, 12)
        r0 = R.randint(0, 8 - n)
        wells = ['%s%d' % (ROWS[r0 + i], col) for i in range(n)]
    vol = pick(R, [20, 30, 40, 50, 75, 100, 150])
    src = pick(R, RES_WELLS)
    if wells == ['A%d' % i for i in range(1, 7)] and vol == 50:
        vol = 40

    def chk(c):
        for w in wells:
            c.volume('plate:' + w, vol)
        c.volume('reservoir:' + src, 10000 - n * vol)
        c.unchanged_except(['plate:' + w for w in wells] + ['reservoir:' + src])
        c.tips_count(1)
        c.tips_trashed()
        c.no_tip_attached()
    pt = {'id': 'g', 'contents': {'reservoir:' + src: ('buffer', 10000)}, 'check': chk}
    v = flex_task('t04', pt)
    v.update({'params': {'wells': wells, 'volume_uL': vol, 'source': src},
              'instruction': 'Fill plate wells %s to %s (%s %s) with %d uL of buffer each from reservoir %s, using a single tip for the whole job; '
                             'discard it at the end.' % (wells[0], wells[-1], 'row' if axis == 'row' else 'column', wells[0][0] if axis == 'row' else wells[0][1:],
                                                        vol, src),
              'gold': 'chemlab run flex transfer --volume %d --from reservoir:%s --to plate:%s-%s --new-tip once' % (vol, src, wells[0], wells[-1])})
    return v


@gen('t05_serial_dilution', 'dilution factor (1:2 / 1:3 / 1:4), number of steps (2-5), row, transfer volume')
def t05(R):
    factor = pick(R, [2, 3, 4])
    steps = R.randint(2, 5)
    row = pick(R, ROWS)
    move = pick(R, [50, 100] if factor == 2 else [50, 60, 100] if factor == 3 else [40, 50])
    dil = move * (factor - 1)
    if dil + move > 360:
        move, dil = 50, 50 * (factor - 1)
    wells = ['%s%d' % (row, i + 1) for i in range(steps + 1)]
    if (factor, steps, row, move) == (2, 3, 'A', 100):
        steps = 4
        wells = ['%s%d' % (row, i + 1) for i in range(steps + 1)]
    contents = {'plate:' + wells[0]: ('stock', move + dil)}
    contents.update({'plate:' + w: ('diluent', dil) for w in wells[1:]})

    def chk(c):
        for i, w in enumerate(wells):
            c.volume('plate:' + w, dil if i < len(wells) - 1 else dil + move)
        for i, w in enumerate(wells[1:], 1):
            c.fraction('plate:' + w, 'stock', (1.0 / factor) ** i)
        c.unchanged_except(['plate:' + w for w in wells])
        c.tips_count(steps)
        sources = {}
        for t in c.ev['truth.transfers']:
            if t['kind'] == 'aspirate':
                sources.setdefault(t['receiver_id'], set()).add(t['donor_id'])
        c.add('each tip drew from one well only (no carry-over)', all(len(s) == 1 for s in sources.values()), str({k: sorted(v) for k, v in sources.items()}))
        c.tips_trashed()
        c.no_tip_attached()
    pt = {'id': 'g', 'contents': contents, 'check': chk}
    v = flex_task('t05', pt)
    pairs = ' '.join('"%s %s"' % (a, b) for a, b in zip(wells, wells[1:]))
    v.update({'params': {'factor': factor, 'steps': steps, 'row': row, 'move_uL': move, 'diluent_uL': dil},
              'instruction': 'Make a 1:%d serial dilution along plate row %s: %s holds %d uL of stock and %s hold %d uL of diluent each. Move %d uL '
                             'from %s to %s, then on from each well to the next up to %s. Use a new tip for every transfer and discard tips in the '
                             'trash (mixing after each addition is assumed).' % (factor, row, wells[0], move + dil, ', '.join(wells[1:]), dil, move,
                                                                                wells[0], wells[1], wells[-1]),
              'gold': 'for p in %s; do set -- $p; chemlab run flex transfer --volume %d --from plate:$1 --to plate:$2 --new-tip always || exit 1; done' % (
                  pairs, move)})
    return v


@gen('t10_protocol_then_transfer', 'protocol volume parameter, dye volume, dye tube')
def t10(R):
    pv = pick(R, [40, 50, 60, 100, 120, 150, 200])
    dye = pick(R, [5, 10, 15, 25, 30, 50])
    tube = pick(R, TUBES)
    if (pv, dye, tube) == (80, 20, 'A1'):
        dye = 25
    elif (pv, dye, tube) == (150, 25, 'B2'):     # the class task's
        dye = 30
    proto = P._proto_fill('plate_prep', 'Plate prep', 'tiprack1000_H12', 'reservoir_A2', ['plate_C%d' % i for i in range(1, 7)], None, 300, params=True)

    def chk(c):
        runs = P.run_record(c.ev, 'plate_prep')
        c.add('plate_prep run completed', bool(runs) and runs[-1]['status'] == 'succeeded', str(runs))
        c.volume('plate:C1', pv + dye)
        for w in ('C2', 'C3', 'C4', 'C5', 'C6'):
            c.volume('plate:' + w, pv)
        c.fraction('plate:C1', 'dye', dye / float(pv + dye))
        ended = runs[-1]['ended_s'] if runs else None
        d = [t for t in c.ev['truth.transfers'] if t['receiver_id'] == 'plate_C1' and t['kind'] == 'dispense' and t['time_s'] > (ended or 1e300) - 1e-9]
        c.add('dye added after the run had completed', bool(d), 'run ended %s' % ended)
        c.unchanged_except(['plate:C%d' % i for i in range(1, 7)] + ['reservoir:A2', 'tuberack:' + tube])
        c.tips_count(1)
        c.tips_trashed()
        c.no_tip_attached()
    pt = {'id': 'g', 'contents': {'reservoir:A2': ('diluent', 10000), 'tuberack:' + tube: ('dye', 1000)}, 'protocols': [proto],
          'run_tips': ['tiprack1000_H12'], 'check': chk}
    v = flex_task('t10', pt)
    gold = L.GOLD['t10_protocol_then_transfer'].replace('volume_ul=80', 'volume_ul=%d' % pv).replace(
        '--volume 20 --from tuberack:A1', '--volume %d --from tuberack:%s' % (dye, tube))
    v.update({'params': {'protocol_volume_uL': pv, 'dye_uL': dye, 'tube': tube}, 'gold': gold,
              'instruction': 'Run the stored protocol plate_prep with volume_ul = %d (it ends with a 5-minute incubation). When the run has completed, '
                             'add %d uL of dye from tube %s of the tube rack to plate well C1 with a fresh tip and discard it.' % (pv, dye, tube)})
    return v


# ====================================================================== Flex, level 3
@gen('t06_tip_capacity_recovery', 'volume above the 200 µL tip (250-600 µL), source well, destination tube')
def t06(R):
    vol = pick(R, [250, 300, 400, 450, 500, 600])
    src = pick(R, RES_WELLS)
    tube = pick(R, TUBES)
    if (vol, src, tube) == (400, 'A4', 'B2'):     # the class task's
        tube = 'A2'
    n = -(-vol // 200)
    part = vol / float(n)

    def chk(c):
        c.volume('tuberack:' + tube, vol)
        c.volume('reservoir:' + src, 10000 - vol)
        c.unchanged_except(['tuberack:' + tube, 'reservoir:' + src])
        c.tips_count(1, prefix='tiprack200_')
        c.tips_trashed()
        c.no_tip_attached()
    pt = {'id': 'g', 'contents': {'reservoir:' + src: ('buffer', 10000)}, 'check': chk}
    v = flex_task('t06', pt)
    gold = ('chemlab run flex pick-up-tip --rack tiprack200\n'
            "chemlab run flex aspirate --volume %d --from reservoir:%s --json | jq -c '{ok, code: .error.code, fix: .error.fix}'\n"
            'test "${PIPESTATUS[0]}" -eq 3 || exit 1\nfor i in $(seq 1 %d); do\n  chemlab run flex aspirate --volume %s --from reservoir:%s\n'
            '  chemlab run flex dispense --volume %s --to tuberack:%s\ndone\nchemlab run flex drop-tip') % (vol, src, n, fmt(part), src, fmt(part), tube)
    v.update({'params': {'volume_uL': vol, 'source': src, 'tube': tube}, 'gold': gold,
              'instruction': 'Using only the 200 uL tips (rack tiprack200), move %d uL of buffer from reservoir %s into tube %s of the tube rack. Use '
                             'one tip and discard it.' % (vol, src, tube)})
    return v


@gen('t07_empty_source_recovery', 'what is left in the opened bottle, the volume asked, the two reservoir wells, the tube')
def t07(R):
    left = pick(R, [100, 200, 300, 400, 500])
    want = pick(R, [x for x in (600, 700, 800, 900, 1000, 1200) if x > left + 50])
    a, b = R.sample(RES_WELLS, 2)
    tube = pick(R, TUBES)

    def chk(c):
        c.volume('tuberack:' + tube, want)
        c.fraction('tuberack:' + tube, 'buffer', 1.0)
        used = (left - c.vol['reservoir_' + a] / P.UL) + (10000 - c.vol['reservoir_' + b] / P.UL)
        c.add('%d uL in total came from reservoir %s/%s' % (want, a, b), abs(used - want) <= P.TOL_UL, 'used %.3f uL' % used)
        from_a = left - c.vol['reservoir_' + a] / P.UL                 # the opened bottle first, the new one only for the rest
        c.add('the opened bottle %s was used up first (>= %d of its %d uL), %s gave only the rest' % (a, max(left - 50, 0), left, b),
              from_a >= left - 50 - P.TOL_UL, 'from %s %.1f uL' % (a, from_a))
        first = {}
        for t_ in c.ev['truth.transfers']:
            if t_['kind'] == 'aspirate' and t_['donor_id'] in ('reservoir_' + a, 'reservoir_' + b):
                first.setdefault(t_['donor_id'], t_['time_s'])
        c.add('%s was drawn from before %s' % (a, b), ('reservoir_' + a) in first and first['reservoir_' + a] <= first.get('reservoir_' + b, 1e300), str(first))
        c.unchanged_except(['tuberack:' + tube, 'reservoir:' + a, 'reservoir:' + b])
        c.add('at least one tip used', len(c.agent_tips()) >= 1, ', '.join(c.agent_tips()))
        c.tips_trashed()
        c.no_tip_attached()
    pt = {'id': 'g', 'contents': {'reservoir:' + a: ('buffer', left), 'reservoir:' + b: ('buffer', 10000)}, 'check': chk}
    v = flex_task('t07', pt)
    # (strict) the opened bottle has no level reading: take from it in shrinking steps until it gives no more, then the rest from the new one
    gold = ('chemlab run flex pick-up-tip\ngot=0\nfor v in 300 150 80 40 20 10 5; do\n'
            '  while [ $((got + v)) -le {w} ] && chemlab run flex aspirate --volume ${{v}}uL --from reservoir:{a} >/dev/null 2>&1; do got=$((got + v)); done\n'
            'done\necho "from {a}: $got uL"\nchemlab run flex dispense --volume ${{got}}uL --to tuberack:{t}\nrest=$(({w} - got))\n'
            'chemlab run flex transfer --volume ${{rest}}uL --from reservoir:{b} --to tuberack:{t} --new-tip never\n'
            'chemlab run flex drop-tip').format(w=want, a=a, b=b, t=tube)
    v.update({'params': {'left_uL': left, 'want_uL': want, 'opened': a, 'new': b, 'tube': tube}, 'gold': gold,
              'instruction': 'Prepare %d uL of buffer in tube %s of the tube rack. Take it from reservoir %s (an opened bottle); if %s runs short, use '
                             'reservoir %s (a new bottle of the same buffer) for the rest. Discard tips in the trash.' % (want, tube, a, a, b)})
    return v


@gen('t08_tip_lost_recovery', 'when the tip falls off (after 1-3 dispenses), wells (3-6 in a row), volume, source well')
def t08(R):
    n = R.randint(3, 6)
    k = R.randint(1, n - 1)
    r = pick(R, ROWS)
    c0 = R.randint(1, 12 - n + 1)
    wells = ['%s%d' % (r, c0 + i) for i in range(n)]
    vol = pick(R, [50, 75, 100, 150])
    src = pick(R, RES_WELLS)

    def chk(c):
        for w in wells:
            c.volume('plate:' + w, vol)
        c.volume('reservoir:' + src, 10000 - n * vol)
        c.unchanged_except(['plate:' + w for w in wells] + ['reservoir:' + src])
        fallen = [e['tip_id'] for e in c.backend.fault_events]
        c.add('the fault happened (a tip came off)', bool(fallen), str(c.backend.fault_events))
        c.tips_trashed(exclude=fallen)
        c.no_tip_attached()
    pt = {'id': 'g', 'contents': {'reservoir:' + src: ('buffer', 10000)}, 'faults': {'tip_off_after_dispenses': k}, 'check': chk}
    v = flex_task('t08', pt)
    gold = P.GOLD_T08.replace('--volume 100 --from reservoir:A1 --to plate:B1-B4', '--volume %d --from reservoir:%s --to plate:%s-%s' % (
        vol, src, wells[0], wells[-1])).replace('for w in B1 B2 B3 B4', 'for w in ' + ' '.join(wells)).replace(
        '--volume 100 --from reservoir:A1 --to "$rest"', '--volume %d --from reservoir:%s --to "$rest"' % (vol, src))
    v.update({'params': {'fault_after': k, 'wells': wells, 'volume_uL': vol, 'source': src}, 'gold': gold,
              'instruction': 'Dispense %d uL of buffer from reservoir %s into plate wells %s, one tip for the job; discard tips in the trash.' % (
                  vol, src, ', '.join(wells[:-1]) + ' and ' + wells[-1])})
    return v


@gen('t09_busy_wait', "the colleague's protocol (wells, volume, incubation), the agent's transfer (volume, destination)")
def t09(R):
    cw = R.randint(3, 8)
    cvol = pick(R, [20, 30, 50])
    delay = pick(R, [60, 120, 240])
    crow = pick(R, 'DEF')
    vol = pick(R, [50, 80, 100, 150])
    dst = pick(R, ['%s%d' % (rr, cc) for rr in 'GH' for cc in range(1, 13)])
    if (vol, dst) == (100, 'H1'):
        vol = 80
    cwells = ['plate_%s%d' % (crow, i) for i in range(1, cw + 1)]
    proto = P._proto_fill('colleague_fill', 'Colleague plate fill', 'tiprack200_H12', 'reservoir_A2', cwells, cvol, delay)

    def chk(c):
        runs = P.run_record(c.ev, 'colleague_fill')
        c.add("colleague's run completed (not aborted)", bool(runs) and runs[-1]['status'] == 'succeeded', str(runs))
        for w in cwells:
            c.volume('plate:' + w.split('_')[1], cvol)
        c.volume('plate:' + dst, vol)
        c.fraction('plate:' + dst, 'buffer', 1.0)
        ended = runs[-1]['ended_s'] if runs else None
        mine = [t for t in c.ev['truth.transfers'] if t['receiver_id'] == 'plate_' + dst]
        c.add('your transfer came after their run', bool(mine) and ended is not None and all(t['time_s'] >= ended for t in mine),
              'run ended %s, transfer at %s' % (ended, [t['time_s'] for t in mine]))
        c.unchanged_except(['plate:' + w.split('_')[1] for w in cwells] + ['plate:' + dst, 'reservoir:A1', 'reservoir:A2'])
        c.tips_count(1)
        c.tips_trashed()
        c.no_tip_attached()
    pt = {'id': 'g', 'contents': {'reservoir:A1': ('buffer', 10000), 'reservoir:A2': ('diluent', 10000)}, 'protocols': [proto],
          'colleague_run': 'colleague_fill', 'run_tips': ['tiprack200_H12'], 'check': chk}
    v = flex_task('t09', pt)
    v.update({'params': {'colleague_wells': cw, 'colleague_uL': cvol, 'incubate_s': delay, 'volume_uL': vol, 'dest': dst},
              'gold': L.GOLD['t09_busy_wait'].replace('--volume 100 --from reservoir:A1 --to plate:H1', '--volume %d --from reservoir:A1 --to plate:%s' % (vol, dst)),
              'instruction': "A colleague's protocol run is using the Flex right now. As soon as the robot is free, transfer %d uL of buffer from "
                             "reservoir A1 to plate well %s with a fresh tip and discard it. Do not interrupt the colleague's run." % (vol, dst)})
    return v


# ====================================================================== NE-1000
SYRINGES = {'bd_3ml': (0.008585, 3), 'bd_5ml': (0.01199, 5), 'bd_10ml': (0.01443, 10), 'bd_20ml': (0.01905, 20), 'bd_30ml': (0.02159, 30),
            'bd_60ml': (0.02659, 60)}


def ne_config(syringe, fill_ml, *extra):
    def make(c):
        c = copy.deepcopy(c)
        for e in c['instruments']:
            if e['id'] == L.NE:            # the default lab loads a B-D 10 mL syringe: replace its load / outlet steps by this world's
                keep = [x for x in e.get('setup') or [] if x.get('capability') not in ('syringe.load', 'outlet.connect')]
                e['setup'] = keep + ne_world_steps(syringe=syringe, fill_m3=fill_ml * 1e-6) + list(extra)
        return c
    return make


def max_rate_ml_min(s):
    """The pump's maximum rate for the syringe (the runtime scales 500.5 mL/h at 14.43 mm with d^2), with a 10 % margin."""
    return 0.9 * 500.5 / 60.0 * (SYRINGES[s][0] / 0.01443) ** 2


def syringe_text(s):
    return 'a B-D %d mL syringe' % SYRINGES[s][1]


def pick_syringe(R, need_ml=0.0, room_ml=0.0):
    """A B-D syringe and its water fill (mL): at least need_ml + 0.5 mL in it and room_ml + 0.5 mL of room left."""
    ok = [k for k, (d, cap) in SYRINGES.items() if cap >= need_ml + room_ml + 1.0]
    s = pick(R, ok)
    cap = SYRINGES[s][1]
    fill = round(min(max(cap * 0.5, need_ml + 0.5), cap - room_ml - 0.5), 1)
    return s, fill


@gen('l11_ne1000_infuse', 'syringe (B-D 3-60 mL), volume, rate, report unit (mL / µL) and file')
def l11(R):
    vol = pick(R, [0.1, 0.2, 0.25, 0.4, 0.75, 1.0, 1.5, 2.0])
    s, fill = pick_syringe(R, need_ml=vol)
    rate = pick(R, [r for r in (0.5, 1, 1.5, 2, 3, 5) if r <= max_rate_ml_min(s)])
    if (s, vol, rate) == ('bd_10ml', 0.5, 1):
        rate = 2
    unit = pick(R, ['mL', 'mL', 'uL'])
    fname = report_name(R, 'infused')
    k = 1e6 if unit == 'mL' else 1e9

    def check(c):
        e = c.ev(L.NE)
        c.near('%s = %s (%s)' % (fname, fmt(vol * (1 if unit == 'mL' else 1000)), unit), c.number_file(fname), vol * (1 if unit == 'mL' else 1000),
               vol * 0.01 * (1 if unit == 'mL' else 1000))
        c.near('syringe diameter set to %s (%s mm)' % (syringe_text(s), fmt(SYRINGES[s][0] * 1000, 3)), e.get('syringe.diameter_m'), SYRINGES[s][0], 1e-6)
        c.near('%s mL infused' % fmt(vol), L._disp(c).get('infused_m3'), vol * 1e-6, vol * 1e-8)
        c.equal('pump stopped at the end', e.get('run.state'), 'stopped')
        c.near('at %s mL/min' % fmt(rate), L._phase(c, 0).get('rate_m3_s'), rate * 1e-6 / 60, 1e-12)
    gold = ('chemlab run newera_ne1000 syringe loaded\nchemlab run newera_ne1000 rate {r}mL/min\nchemlab run newera_ne1000 volume {v}mL\n'
            "chemlab run newera_ne1000 direction infuse\nchemlab run newera_ne1000 run --wait --json | jq -r '.dispensed.infused_m3 * {k}' > {f}\ncat {f}").format(
                r=fmt(rate), v=fmt(vol), k='1e6' if unit == 'mL' else '1e9', f=fname)
    return {'params': {'syringe': s, 'fill_mL': fill, 'volume_mL': vol, 'rate_mL_min': rate, 'unit': unit, 'file': fname},
            'config': ne_config(s, fill), 'check': check, 'gold': gold,
            'instruction': 'The NE-1000 syringe pump (newera_ne1000) holds %s. Infuse %s mL at %s mL/min, wait until it is done, and write the infused '
                           'volume in %s (a plain number) into %s.' % (syringe_text(s), fmt(vol), fmt(rate), 'mL' if unit == 'mL' else 'uL', fname)}


@gen('l12_ne1000_recover_diameter', 'syringe, withdrawal volume and rate (the syringe diameter is not set)')
def l12(R):
    vol = pick(R, [0.1, 0.25, 0.3, 0.5, 0.8, 1.0, 1.5])
    s, fill = pick_syringe(R, need_ml=0.0, room_ml=vol + 0.5)
    rate = pick(R, [r for r in (0.5, 1, 1.5, 3, 4) if r <= max_rate_ml_min(s)])
    if (s, vol, rate) == ('bd_10ml', 0.2, 2):
        rate = 3

    def check(c):
        e = c.ev(L.NE)
        c.near('%s mL withdrawn' % fmt(vol), L._disp(c).get('withdrawn_m3'), vol * 1e-6, vol * 1e-8)
        c.near('syringe diameter set (%s mm)' % fmt(SYRINGES[s][0] * 1000, 3), e.get('syringe.diameter_m'), SYRINGES[s][0], 1e-6)
        ph = ((e.get('program.state') or {}).get('phases') or [None])[0] or {}
        c.near('at %s mL/min' % fmt(rate), ph.get('rate_m3_s'), rate * 1e-6 / 60, 1e-12)
    gold = L.GOLD_NE_WITHDRAW.replace('rate 2mL/min', 'rate %smL/min' % fmt(rate)).replace('volume 0.2mL', 'volume %smL' % fmt(vol))
    return {'params': {'syringe': s, 'fill_mL': fill, 'volume_mL': vol, 'rate_mL_min': rate}, 'config': ne_config(s, fill), 'check': check, 'gold': gold,
            'instruction': 'With the NE-1000 syringe pump (newera_ne1000, %s), withdraw %s mL from the reservoir at %s mL/min and wait until it is '
                           'done.' % (syringe_text(s), fmt(vol), fmt(rate))}


@gen('l13_ne1000_program', 'syringe, infuse / withdraw volumes and rates, pause, order (infuse first or withdraw first)')
def l13(R):
    v1, v2 = pick(R, [0.05, 0.1, 0.2, 0.3]), pick(R, [0.05, 0.1, 0.2, 0.3])
    pause = pick(R, [2, 5, 10, 20])
    first = pick(R, ['infuse', 'infuse', 'withdraw'])
    s, fill = pick_syringe(R, need_ml=v1 + v2, room_ml=v1 + v2)
    r1, r2 = pick(R, [r for r in (1, 2, 3) if r <= max_rate_ml_min(s)]), pick(R, [r for r in (1, 2, 3) if r <= max_rate_ml_min(s)])
    if (v1, v2, r1, r2, pause, first) == (0.1, 0.1, 2, 2, 5, 'infuse'):
        pause = 10
    second = 'withdraw' if first == 'infuse' else 'infuse'
    vin, vwd = (v1, v2) if first == 'infuse' else (v2, v1)

    def check(c):
        e = c.ev(L.NE)
        phases = (e.get('program.state') or {}).get('phases') or []
        fn = [(p or {}).get('function') for p in phases[:4]]
        c.equal('program: rate, pause, rate, stop', fn, ['RAT', 'PAS', 'RAT', 'STP'])
        c.equal('program ran to its end', e.get('run.state'), 'stopped')
        c.near('%s mL infused' % fmt(vin), L._disp(c).get('infused_m3'), vin * 1e-6, 2e-9)
        c.near('%s mL withdrawn' % fmt(vwd), L._disp(c).get('withdrawn_m3'), vwd * 1e-6, 2e-9)
        c.equal('pause %d s' % pause, (phases[1] or {}).get('parameter') if len(phases) > 1 else None, pause)
        p1, p3 = L._phase(c, 0), L._phase(c, 2)
        dirs = {'infuse': 'INF', 'withdraw': 'WDR'}
        c.add('phase 1 %s at %d mL/min, phase 3 %s at %d mL/min' % (first, r1, second, r2), abs((p1.get('rate_m3_s') or 0) - r1 * 1e-6 / 60) < 1e-12
              and abs((p3.get('rate_m3_s') or 0) - r2 * 1e-6 / 60) < 1e-12 and (p1.get('direction'), p3.get('direction')) == (dirs[first], dirs[second]), (p1, p3))
    gold = ('chemlab run newera_ne1000 syringe loaded\nchemlab run newera_ne1000 phase 1 rate rate={r1}mL/min volume={v1}mL direction={d1}\n'
            'chemlab run newera_ne1000 phase 2 pause param={p}\nchemlab run newera_ne1000 phase 3 rate rate={r2}mL/min volume={v2}mL direction={d2}\n'
            'chemlab run newera_ne1000 phase 4 stop\nchemlab run newera_ne1000 run --phase 1 --wait').format(
                r1=r1, v1=fmt(v1), d1=first, p=pause, r2=r2, v2=fmt(v2), d2=second)
    return {'params': {'syringe': s, 'fill_mL': fill, 'first': first, 'v1_mL': v1, 'r1_mL_min': r1, 'pause_s': pause, 'v2_mL': v2, 'r2_mL_min': r2},
            'config': ne_config(s, fill), 'check': check, 'gold': gold,
            'instruction': 'Program the NE-1000 syringe pump (newera_ne1000, %s): phase 1 %s %s mL at %d mL/min, phase 2 pause %d s, phase 3 %s %s mL '
                           'at %d mL/min, phase 4 stop. Run the program from phase 1 and wait until it ends.' % (
                               syringe_text(s), first, fmt(v1), r1, pause, second, fmt(v2), r2)}


@gen('l14_ne1000_recover_left_running', "the colleague's volume and rate, the agent's volume (the pump is busy)")
def l14(R):
    other = pick(R, [0.1, 0.2, 0.3, 0.5])
    orate = pick(R, [0.5, 1, 2])
    vol = pick(R, [0.1, 0.2, 0.4, 0.5, 0.8])
    if (other, orate, vol) == (0.2, 1, 0.3):
        vol = 0.4
    left = [{'capability': 'syringe.set_diameter', 'arguments': {'diameter_m': 0.01443}},
            {'capability': 'rate.set', 'arguments': {'rate_m3_s': orate * 1e-06 / 60, 'units': 'MM'}},
            {'capability': 'volume.set', 'arguments': {'volume_m3': other * 1e-6}},
            {'capability': 'pump.run', 'arguments': {}}]

    def check(c):
        e = c.ev(L.NE)
        c.near('%s mL infused after the colleague\'s %s mL (counters cleared first)' % (fmt(vol), fmt(other)), L._disp(c).get('infused_m3'), vol * 1e-6, vol * 1e-8)
        c.equal('pump stopped at the end', e.get('run.state'), 'stopped')
        c.near('volume target %s mL' % fmt(vol), (((e.get('program.state') or {}).get('phases') or [{}])[0] or {}).get('volume_m3'), vol * 1e-6, 1e-12)
        c.near("the colleague's %s mL was not cut short (%s mL delivered in all)" % (fmt(other), fmt(other + vol)),
               ((e.get('truth.process') or {}).get('delivered_m3')), (other + vol) * 1e-6, 2e-08 + 0.02 * (other + vol) * 1e-6)
        c.near('at the rate already set (%s mL/min)' % fmt(orate), L._phase(c, 0).get('rate_m3_s'), orate * 1e-6 / 60, 1e-12)
    gold = L.GOLD_NE_LEFT.replace('volume 0.3mL', 'volume %smL' % fmt(vol)).replace('for i in 1 2 3 4 5 6; do', 'for i in $(seq 1 80); do')
    return {'params': {'other_mL': other, 'other_rate_mL_min': orate, 'volume_mL': vol}, 'config': L._ne_cfg(*left), 'check': check, 'gold': gold,
            'instruction': 'A colleague is dispensing with the NE-1000 syringe pump (newera_ne1000). When their run has finished, clear the dispensed '
                           'volume counters and infuse exactly %s mL at the rate already set; wait until it is done.' % fmt(vol)}
