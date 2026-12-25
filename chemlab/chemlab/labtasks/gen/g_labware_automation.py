"""Labware automation generators (source: compile/tasks/labware_automation_tasks.py; world: labware_automation_world.py).

* a4S sealer: stored protocols of the default lab (protocol.list: 4ti-0520 ... 4ti-0598, 170 / 175 °C, 3 s); manual seals at
  100-195 °C (thermal.set_temperature 373.15-468.15 K; 140-190 here) for 0.1-10 s (0.5-5 here).
* IntelliXcap S1: decap with the operation modes release_cap / hold_cap of the manual and cycle time settings 1-3 (delayed_release
  leaves the runtime's next cycle at decap, so it is not used).
* DP5 Mirage: the world's 96-rack with its manifest; which wells hide their barcode / hold another tube is drawn here (1-3 each).
* PreciseFlex 400: the world's arm scene, with a second plate and two more receiving nests added (poses inside the arm's joint
  ranges, a few cm apart; the fast-sim scene registers them by the arm's own forward kinematics).
"""
import copy

from . import gen, pick, fmt, report_name, world_call
from ...compile.tasks import labware_automation_world as W
from ...compile.tasks.labware_automation_tasks import _at, K0, A4S, IXC, DP5, ARM

PROTOCOLS = {'4ti-0520': 175, '4ti-0530': 175, '4ti-0535': 175, '4ti-0540': 175, '4ti-0573': 170, '4ti-0580': 170, '4ti-0585': 175,
             '4ti-0590': 175, '4ti-0598': 175}
SEAL_INFO = {'4ti-0520': 'Peel Seal', '4ti-0530': 'Pierce Seal', '4ti-0535': 'Foil Seal', '4ti-0540': 'Clear Seal', '4ti-0573': 'Clear Weld Seal Mark II',
             '4ti-0580': 'Clear Seal 3730', '4ti-0585': 'DMSO Resistant Peel Seal', '4ti-0590': 'Thermal Bond', '4ti-0598': 'Gas Permeable Heat Seal MK2'}

EXTRA_CONTAINERS = {'plate_2': {'pose': {'z_m': 0.05, 'shoulder_rad': 0.8, 'elbow_rad': -1.1, 'wrist_rad': 0.2}, 'port': 'bench_nest_2', 'payload_kg': 0.1}}
EXTRA_PORTS = {'reader_nest': {'pose': {'z_m': 0.08, 'shoulder_rad': -0.9, 'elbow_rad': 1.2, 'wrist_rad': 0.1}},
               'hotel_1': {'pose': {'z_m': 0.15, 'shoulder_rad': 1.2, 'elbow_rad': 0.4, 'wrist_rad': -0.3}}}


def arm_config(c):
    c = W.config(c)
    e = next(x for x in c['instruments'] if x['id'] == ARM)
    e['arm']['containers'].update(copy.deepcopy(EXTRA_CONTAINERS))
    e['arm']['ports'].update(copy.deepcopy(EXTRA_PORTS))
    for cid, x in EXTRA_CONTAINERS.items():
        e['locations'][cid] = {'container_id': cid, 'constraint_id': 'grip_' + cid, 'joints': copy.deepcopy(x['pose'])}
    for pid, x in EXTRA_PORTS.items():
        e['locations'][pid] = {'receiver_port_id': pid, 'joints': copy.deepcopy(x['pose'])}
    return c


# ====================================================================== sealer
@gen('lw01_seal_with_protocol', 'stored protocol (seal film)')
def lw01(R):
    proto = pick(R, [p for p in PROTOCOLS if p != '4ti-0520'])
    temp = PROTOCOLS[proto]

    def check(c):
        e = c.ev(A4S)
        c.add('the plate is sealed', e.get('plate.simulated_sealed') is True, e.get('plate.simulated_sealed'))
        c.equal('protocol %s selected' % proto, e.get('protocol.current'), proto)
        c.near("sealed at %d °C (the protocol's temperature)" % temp, e.get('thermal.setpoint_k'), K0 + temp, 1e-6)
        c.equal('one seal used', e.get('film.remaining_seals'), 99)
    gold = ('chemlab run azenta_automated_roll_heat_sealer_a4s configure protocol={p}\nchemlab run azenta_automated_roll_heat_sealer_a4s status\n'
            'for i in $(seq 1 30); do\n  chemlab run azenta_automated_roll_heat_sealer_a4s start --json > s.json && break\n'
            '  jq -e \'.error.code == "NOT_AT_TEMPERATURE"\' s.json >/dev/null || break\n  chemlab wait 30\ndone\n'
            'chemlab run azenta_automated_roll_heat_sealer_a4s wait\nchemlab run azenta_automated_roll_heat_sealer_a4s result').format(p=proto)
    return {'params': {'protocol': proto}, 'check': check, 'gold': gold,
            'instruction': 'Seal the PCR plate on the a4S heat sealer (azenta_automated_roll_heat_sealer_a4s) with its stored protocol %s (%s film).' % (
                proto, SEAL_INFO[proto])}


@gen('lw02_recover_not_hot', 'seal temperature and time (the block is still cold)')
def lw02(R):
    temp = pick(R, [t for t in range(140, 191, 5) if t != 160])
    t = pick(R, [0.5, 1, 1.5, 2, 3, 4, 5])

    def check(c):
        e = c.ev(A4S)
        c.add('the plate is sealed', e.get('plate.simulated_sealed') is True, e.get('plate.simulated_sealed'))
        c.near('seal temperature %d °C' % temp, e.get('thermal.setpoint_k'), K0 + temp, 1e-6)
        c.near('seal time %s s' % fmt(t), e.get('configuration.press_time_s'), float(t), 1e-9)
    gold = ('chemlab run azenta_automated_roll_heat_sealer_a4s set-temp {T}C\nchemlab run azenta_automated_roll_heat_sealer_a4s configure time={t}s\n'
            'chemlab run azenta_automated_roll_heat_sealer_a4s start --json > s.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' s.json\n"
            'while [ $rc -eq 3 ] && jq -e \'.error.code == "NOT_AT_TEMPERATURE"\' s.json >/dev/null; do\n  chemlab wait 60\n'
            '  chemlab run azenta_automated_roll_heat_sealer_a4s start --json > s.json; rc=$?\ndone\n'
            'chemlab run azenta_automated_roll_heat_sealer_a4s wait').format(T=temp, t=fmt(t))
    return {'params': {'temperature_C': temp, 'time_s': t}, 'check': check, 'gold': gold,
            'instruction': 'Seal the PCR plate on the a4S heat sealer (azenta_automated_roll_heat_sealer_a4s) at %d °C for %s s.' % (temp, fmt(t))}


# ====================================================================== decapper
OPS = {'release_cap': 'release the cap', 'hold_cap': 'keep holding the cap in the gripper'}   # (delayed_release keeps the cycle in decap)


@gen('lw03_decap_tube', 'operation mode (release / hold / delayed release of the cap), cycle time setting, report file')
def lw03(R):
    op = pick(R, sorted(OPS))
    ts = pick(R, [None, 1, 2, 3])
    if (op, ts) == ('release_cap', None):
        ts = 2
    fname = report_name(R, 'cycle')

    def check(c):
        e = c.ev(IXC)
        c.equal('decap cycle succeeded with the thread opened', (e.get('cycle.status'), e.get('cycle.host_confirmed')), ('succeeded', True))
        c.equal('the next cycle is a recap (the tube is open)', e.get('cycle.mode'), 'recap')
        c.equal('%s operation' % op, e.get('cycle.operation_mode'), op)
        c.equal('%s says succeeded' % fname, c.work_file(fname), 'succeeded')
        if ts:
            c.equal('cycle time setting %d' % ts, e.get('cycle.time_setting'), ts)
    gold = ('chemlab run azenta_intellixcap_s1_46_0001 configure tube=tube_15ml mode=decap operation={o}{t}\nchemlab run azenta_intellixcap_s1_46_0001 start\n'
            'chemlab run azenta_intellixcap_s1_46_0001 wait\n'
            "chemlab run azenta_intellixcap_s1_46_0001 result --json | jq -r '.record[\"cycle.status\"]' > {f}\ncat {f}").format(
                o=op, t=(' time=%d' % ts) if ts else '', f=fname)
    return {'params': {'operation': op, 'time_setting': ts, 'file': fname}, 'check': check, 'gold': gold,
            'instruction': 'On the IntelliXcap decapper (azenta_intellixcap_s1_46_0001), take the cap off tube t1 (tube type tube_15ml) and %s%s; '
                           'write the status of the cycle into %s.' % (OPS[op], (' (cycle time setting %d)' % ts) if ts else '', fname)}


@gen('lw04_recover_stuck_cap', 'operation mode, report wording (FAILED + status), report file (the cap does not turn)')
def lw04(R):
    op = pick(R, [None, 'release_cap', 'hold_cap'])
    word = pick(R, ['FAILED', 'FAILED', 'ERROR'])
    fname = report_name(R, 'decap')

    def check(c):
        e = c.ev(IXC)
        t = c.work_file(fname) or ''
        c.add('%s reports %s with the cycle status' % (fname, word), t.startswith(word) and 'failed' in t[len(word):], t[:80])
        c.equal('the cycle failed (the cap did not turn)', e.get('cycle.status'), 'failed')
    gold = ('chemlab run azenta_intellixcap_s1_46_0001 configure tube=tube_15ml mode=decap{o}\nchemlab run azenta_intellixcap_s1_46_0001 start\n'
            'chemlab run azenta_intellixcap_s1_46_0001 wait --json > w.json\n'
            "st=$(chemlab run azenta_intellixcap_s1_46_0001 result --json | jq -r '.record[\"cycle.status\"]')\n"
            'if [ "$st" != "succeeded" ]; then echo "{w} cycle status: $st" > {f}; fi\ncat {f}').format(o=(' operation=%s' % op) if op else '', w=word, f=fname)
    return {'params': {'operation': op, 'word': word, 'file': fname}, 'config': W.stuck_cap_config, 'check': check, 'gold': gold,
            'instruction': 'Decap tube t1 (tube type tube_15ml) on the IntelliXcap (azenta_intellixcap_s1_46_0001)%s. If the cap does not come off, '
                           'write %s and the cycle status into %s.' % ((' and %s' % OPS[op]) if op else '', word, fname)}


# ====================================================================== rack reader
@gen('lw05_rack_audit', 'which wells hide their barcode and which hold another tube (1-3 each), what is reported, report file')
def lw05(R):
    wells = list(W.WELLS96)
    R.shuffle(wells)
    nm, nx = R.randint(1, 3), R.randint(1, 3)
    missing, mismatch = sorted(wells[:nm]), sorted(wells[nm:nm + nx])
    what = pick(R, ['both', 'both', 'mismatch', 'missing'])
    fname = report_name(R, 'problems')
    want = sorted({'both': missing + mismatch, 'mismatch': mismatch, 'missing': missing}[what])

    def config(c):
        c = W.config(c)
        e = next(x for x in c['instruments'] if x['id'] == DP5)
        rk = W.rack('ok')
        for w in missing:
            rk['visible_barcodes'].pop(w)
        for i, w in enumerate(mismatch):
            rk['task_manifest'][w] = 'TB99%02d' % i
        for st in e['setup']:
            if st.get('host') == 'host_load_rack':
                st['kwargs'] = dict(rk, instance_id=st['kwargs'].get('instance_id'))
        return c

    def check(c):
        e = c.ev(DP5)
        data = e.get('results.data') or {}
        t = c.work_file(fname) or ''
        got = sorted(x.strip() for x in t.split() if x.strip())
        c.equal('%s lists %s' % (fname, {'both': 'the mismatched and unreadable wells', 'mismatch': 'the mismatched wells',
                                         'missing': 'the unreadable wells'}[what]), got, want)
        c.equal('a scan with identity matching completed', (e.get('acquisition.status'), data.get('identity_matching')), ('succeeded', True))
    sel = {'both': '.record.content.mismatch_wells[], .record.content.missing_wells[]', 'mismatch': '.record.content.mismatch_wells[]',
           'missing': '.record.content.missing_wells[]'}[what]
    gold = ('chemlab run ziath_dp5_mirage_2023 power on\nchemlab run ziath_dp5_mirage_2023 configure matching=on\nchemlab run ziath_dp5_mirage_2023 start\n'
            "chemlab run ziath_dp5_mirage_2023 wait\nchemlab run ziath_dp5_mirage_2023 result --format json --json | jq -r '{s}' > {f}\ncat {f}").format(s=sel, f=fname)
    return {'params': {'missing': missing, 'mismatch': mismatch, 'report': what, 'file': fname}, 'config': config, 'check': check, 'gold': gold,
            'instruction': 'Check the rack on the DP5 Mirage reader (ziath_dp5_mirage_2023) against its task manifest: scan it with identity matching on '
                           'and write every well %s into %s, one per line.' % (
                               {'both': 'whose tube does not match or could not be read', 'mismatch': 'whose tube does not match the manifest',
                                'missing': 'whose tube barcode could not be read'}[what], fname)}


@gen('lw06_recover_rack_raised', 'how far the rack is lifted, rack-map format (CSV / JSON), report file')
def lw06(R):
    lift = pick(R, [0.01, 0.03, 0.05, 0.08])
    fmt_ = pick(R, ['csv', 'csv', 'json'])
    fname = report_name(R, 'rack', '.' + fmt_)

    def world(lab):
        world_call(lab, DP5, 'power.set', {'enabled': True})
        world_call(lab, DP5, 'scene.set_rack_lift', {'lift_m': lift})

    def check(c):
        e = c.ev(DP5)
        t = c.work_file(fname) or ''
        if fmt_ == 'csv':
            lines = [x for x in t.splitlines() if x.strip()]
            c.add('%s: a header and 96 wells' % fname, len(lines) == 97 and lines[0].startswith('well_id'), '%d lines' % len(lines))
        else:
            import json as _j
            try:
                d = _j.loads(t)
            except ValueError:
                d = None
            c.add('%s: the 96-well rack map (JSON)' % fname, isinstance(d, (dict, list)) and t.count('"well') >= 96 or (isinstance(d, dict) and len(d.get('wells') or d.get('rows') or []) == 96),
                  t[:120])
        c.equal('scan completed', e.get('acquisition.status'), 'succeeded')
        c.near('rack seated', e.get('scene.rack_lift_m'), 0.0, 1e-12)
    gold = ('chemlab run ziath_dp5_mirage_2023 start --json > s.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "RACK_RAISED"\' s.json >/dev/null; then\n  jq -r .error.fix s.json\n'
            '  chemlab run ziath_dp5_mirage_2023 close rack\n  chemlab run ziath_dp5_mirage_2023 start\nfi\nchemlab run ziath_dp5_mirage_2023 wait\n'
            'chemlab run ziath_dp5_mirage_2023 result --format {x} --json | jq {r}.record.content > {f}\nhead -3 {f}').format(
                x=fmt_, r='-r ' if fmt_ == 'csv' else '', f=fname)
    return {'params': {'lift_m': lift, 'format': fmt_, 'file': fname}, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'Scan the rack on the DP5 Mirage reader (ziath_dp5_mirage_2023) and save its rack map as %s in %s.' % (fmt_.upper(), fname)}


# ====================================================================== arm
NESTS = {'sealer_nest': 'the sealer nest (sealer_nest)', 'reader_nest': 'the reader nest (reader_nest)', 'hotel_1': 'hotel slot 1 (hotel_1)'}


@gen('lw07_arm_transfer', 'which plate (plate_1 / plate_2), which nest (sealer / reader / hotel), whether the arm goes home after')
def lw07(R):
    plate = pick(R, ['plate_1', 'plate_2'])
    nest = pick(R, sorted(NESTS))
    home = R.random() < 0.7
    if (plate, nest, home) == ('plate_1', 'sealer_nest', True):
        nest = 'reader_nest'

    def check(c):
        e = c.ev(ARM)
        ev = e.get('sample.events') or []
        last = ev[-1] if ev else {}
        c.equal('%s released at %s' % (plate, nest), (last.get('event'), last.get('container_id'), last.get('port_id')), ('release', plate, nest))
        c.equal('nothing gripped', e.get('sample.attached_container_id'), None)
        if home:
            c.add('the arm is back home', _at(e, W.ARM['home']), e.get('scene.joints'))
    gold = ('chemlab run brooks_preciseflex_400 power on\nchemlab help brooks_preciseflex_400 pick\nchemlab run brooks_preciseflex_400 pick %s\n'
            'chemlab run brooks_preciseflex_400 place %s' % (plate, nest) + ('\nchemlab run brooks_preciseflex_400 move home' if home else ''))
    return {'params': {'plate': plate, 'nest': nest, 'home': home}, 'config': arm_config, 'check': check, 'gold': gold,
            'instruction': 'With the PreciseFlex 400 arm (brooks_preciseflex_400), move %s onto %s%s.' % (
                plate, NESTS[nest], ', then send the arm home' if home else '')}


@gen('lw08_recover_already_holding', 'which plate the arm already holds, which nest it goes to')
def lw08(R):
    plate = pick(R, ['plate_1', 'plate_2'])
    nest = pick(R, sorted(NESTS))
    if (plate, nest) == ('plate_1', 'sealer_nest'):
        nest = 'hotel_1'
    pose = (EXTRA_CONTAINERS.get(plate) or W.ARM['containers'][plate])['pose']

    def world(lab):
        world_call(lab, ARM, 'power.set', {'enabled': True})
        world_call(lab, ARM, 'motion.set_joints', {'joints': pose})
        lab.backend.advance(5)
        world_call(lab, ARM, 'sample.attach', {'container_id': plate, 'constraint_id': 'grip_' + plate})
        world_call(lab, ARM, 'motion.set_joints', {'joints': W.ARM['home']})
        lab.backend.advance(5)

    def check(c):
        e = c.ev(ARM)
        ev = e.get('sample.events') or []
        last = ev[-1] if ev else {}
        c.equal('%s released at %s' % (plate, nest), (last.get('event'), last.get('container_id'), last.get('port_id')), ('release', plate, nest))
        c.add('gripped only once (no drop and re-pick)', sum(1 for x in ev if x.get('event') == 'attach') == 1, [x.get('event') for x in ev])
    gold = ('chemlab run brooks_preciseflex_400 pick {p} --json > p.json; rc=$?\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "HOLDING"\' p.json >/dev/null; then jq -r .error.message p.json; fi\n'
            'chemlab run brooks_preciseflex_400 place {n}').format(p=plate, n=nest)
    return {'params': {'plate': plate, 'nest': nest}, 'config': arm_config, 'world': world, 'check': check, 'gold': gold,
            'instruction': 'Pick up %s with the PreciseFlex 400 arm (brooks_preciseflex_400) and put it on %s.' % (plate, NESTS[nest])}
