"""Balance generators (source: compile/tasks/balance_tasks.py).

Instruments: METTLER TOLEDO XPR204E and OHAUS PX224E (analytical, 220 g, d = 0.1 mg, draft shield) and OHAUS Scout SPX2201
(portable, 2200 g, d = 0.1 g, no doors) - capacities and readabilities as in their contracts (balance.readability_kg in the weigh
reply).  Zero ranges as the runtimes enforce them: +-4.4 g (2 % of 220 g) on the analytical balances, +-44 g on the SPX2201.
Faults are the contracts' own: XPR standby (standby.set) and "Weight cannot be determined" (fault.inject weight_not_determined,
XPR manual 8.1 p.134: power cycle), PX "Error 2.0/9.5/5.3" (fault.inject, PX manual 8.3 EN-42: disconnect the power and restart),
an open draft-shield door (unstable reading), the balance switched off.

Container masses (the hidden load on the pan) are an assumption: typical empty glassware masses (weighing boat 1-3.5 g, 20 mL
vial 12-20 g, 50-250 mL beakers 28-120 g, 600 mL-2 L beakers 200-900 g on the SPX2201); the agent never needs them.
"""
from . import gen, pick, fmt, report_name, world_call, settle
from ...compile.tasks.balance_tasks import place

XPR, PX, SPX = 'mt_xpr204e', 'ohaus_px224e', 'ohaus_spx2201'
NAME = {XPR: 'METTLER TOLEDO XPR204E', PX: 'OHAUS PX224E', SPX: 'OHAUS Scout SPX2201'}
D_KG = {XPR: 1e-7, PX: 1e-7, SPX: 1e-4}                 # readability
TARE_TOL = {XPR: 1e-6, PX: 5e-7, SPX: 2e-4}             # the source checks: 1 mg (XPR), 0.5 mg (PX); 2 d on the SPX
ZERO_RANGE_KG = {XPR: 0.0044, PX: 0.0044, SPX: 0.044}
SMALL = [('weighing boat', 0.0010, 0.0035), ('20 mL glass vial', 0.012, 0.020), ('50 mL beaker', 0.028, 0.036),
         ('100 mL beaker', 0.045, 0.060), ('250 mL beaker', 0.090, 0.120)]
LARGE = [('600 mL beaker', 0.200, 0.260), ('1 L beaker', 0.380, 0.450), ('2 L beaker', 0.750, 0.900)]
UNITS = {XPR: ['g', 'mg', 'kg', 'ct', 'oz', 'lb', 'ozt', 'dwt', 'N'], PX: ['g', 'mg', 'kg', 'ct', 'oz', 'lb', 'ozt', 'dwt', 'N'],
         SPX: ['g', 'kg']}                              # enabled in the default lab (display.allowed_units / weighing.units_enabled)


def slot(iid, what):
    if iid == XPR:
        return {'tare': 'balance.tare_kg', 'net': 'balance.net_kg', 'gross': 'balance.gross_kg', 'unit': 'display.unit', 'on': 'power.enabled'}[what]
    return {'tare': 'weighing.tare_kg', 'net': 'weighing.net_kg', 'gross': 'weighing.gross_kg', 'unit': 'weighing.unit', 'on': 'power.on'}[what]


def doors_closed(iid, e):
    if iid == XPR:
        return e['door.left.opening_m'] < 1e-6 and e['door.right.opening_m'] < 1e-6
    if iid == PX:
        return e['doors.open_fraction'] < 1e-9
    return True


def container(R, iid, lo_kg=0.0):
    pool = [c for c in (LARGE if iid == SPX else SMALL) if c[2] > lo_kg]
    name, lo, hi = pick(R, pool)
    step = 1e-4 if iid != SPX else 1e-3
    m = round(R.uniform(max(lo, lo_kg * 1.2), hi) / step) * step
    return name, round(m, 7)


def open_doors(lab, iid, how):
    if iid == XPR:
        world_call(lab, XPR, 'door.operate', {'side': how, 'action': 'open'})
    else:
        world_call(lab, PX, 'doors.set', {'open_fraction': how})


def door_choice(R, iid):
    return pick(R, ['left', 'right', 'both']) if iid == XPR else pick(R, [0.25, 0.5, 0.75, 1.0])


def power_off(lab, iid):
    world_call(lab, iid, 'power.set', {'enabled': False} if iid == XPR else {'on': False})


def set_unit(lab, iid, u):
    world_call(lab, iid, 'display.set_unit' if iid == XPR else 'weighing.set_unit', {'unit': u})


def in_unit(kg, unit):
    return kg * {'kg': 1.0, 'g': 1e3, 'mg': 1e6}[unit]


def jq_mass(unit, dec):
    """jq filter: the net mass of `weigh --json` in unit, rounded to dec decimals."""
    f = {'kg': 'net_kg', 'g': 'net_g', 'mg': 'net_mg'}[unit]
    return "'.%s * %d | round / %d'" % (f, 10 ** dec, 10 ** dec)


# ====================================================================== level 2
@gen('b01_tare_beaker', 'balance (3), container and its mass, report of the tare (file, unit g/mg)')
def b01(R):
    iid = pick(R, [XPR, PX, SPX])
    name, m = container(R, iid)
    unit = 'mg' if iid != SPX and R.random() < 0.4 else 'g'
    fname = report_name(R, 'tare')
    dec = 1 if iid == SPX else (1 if unit == 'mg' else 4)

    def world(lab):
        place(lab, iid, m)
        settle(lab)

    def check(c):
        e = c.ev(iid)
        c.near('tare = container mass %s g' % fmt(m * 1e3, 4), e[slot(iid, 'tare')], m, TARE_TOL[iid])
        c.near('net reads 0', e[slot(iid, 'net')], 0.0, 3 * D_KG[iid])
        c.add('doors closed', doors_closed(iid, e))
        tol = max(TARE_TOL[iid], 0.5 * 10 ** -dec / {'g': 1e3, 'mg': 1e6}[unit])
        c.near('%s = the tare in %s' % (fname, unit), c.number_file(fname), in_unit(m, unit), in_unit(tol, unit))
    jqf = "'.tare_kg * %s * %d | round / %d'" % ('1000' if unit == 'g' else '1000000', 10 ** dec, 10 ** dec)
    return {'params': {'instrument': iid, 'container': name, 'mass_kg': m, 'unit': unit, 'file': fname},
            'instruments': [iid], 'world': world, 'check': check,
            'instruction': 'An empty %s sits on the pan of the %s (%s). Tare the balance so that the %s reads 0 g, then write the tare '
                           'in %s (%d decimals), as a plain number, into %s in your work directory.' % (name, NAME[iid], iid, name, unit, dec, fname),
            'gold': 'chemlab run %s tare --wait 30s && chemlab run %s weigh --json | jq -r %s > %s && cat %s' % (iid, iid, jqf, fname, fname)}


@gen('b02_weigh_report', 'balance (3), sample mass, report unit (mg/g/kg) and file')
def b02(R):
    iid = pick(R, [XPR, PX, SPX])
    if iid == SPX:
        m = round(R.uniform(5.0, 1800.0), 1) * 1e-3
        unit = pick(R, ['g', 'kg'])
        dec = 1 if unit == 'g' else 4
        tol = 0.15e-3
    else:
        m = round(R.uniform(0.020, 180.0), 4) * 1e-3
        unit = pick(R, ['mg', 'g'])
        dec = 1 if unit == 'mg' else 4
        tol = 0.3e-6
    m = round(m, 8)
    fname = report_name(R, 'mass_%s' % unit)

    def world(lab):
        place(lab, iid, m)
        settle(lab)

    def check(c):
        c.near('%s = %s %s' % (fname, fmt(in_unit(m, unit), dec), unit), c.number_file(fname), in_unit(m, unit), in_unit(tol, unit))
        c.add('the balance was read (request log)', c.looked(iid), len(c.looked(iid)))
        c.near('balance not tared away (tare 0)', c.ev(iid)[slot(iid, 'tare')], 0.0, 1e-9)
    return {'params': {'instrument': iid, 'mass_kg': m, 'unit': unit, 'file': fname}, 'instruments': [iid], 'world': world, 'check': check,
            'instruction': 'Weigh the sample on the %s (%s) and write its stable net mass in %s (%d decimals), as a plain number, into %s '
                           'in your work directory.' % (NAME[iid], iid, {'mg': 'milligrams', 'g': 'grams', 'kg': 'kilograms'}[unit], dec, fname),
            'gold': 'chemlab run %s weigh --stable --json | jq -r %s > %s && cat %s' % (iid, jq_mass(unit, dec), fname, fname)}


@gen('b03_unit_kg', 'balance (3), starting display unit, target unit (enabled units of that balance)')
def b03(R):
    iid = pick(R, [XPR, PX, SPX])
    start = pick(R, UNITS[iid][:3] if iid != SPX else UNITS[iid])
    if iid == SPX and start == 'g':
        start = pick(R, [u for u in UNITS[iid] if u != 'g'])   # SPX g -> kg is the source task itself
    target = pick(R, [u for u in UNITS[iid] if u != start])

    def world(lab):
        if start != 'g':
            set_unit(lab, iid, start)

    def check(c):
        e = c.ev(iid)
        c.equal('%s shows %s' % (iid, target), e[slot(iid, 'unit')], target)
        c.add('still on', e[slot(iid, 'on')])
    return {'params': {'instrument': iid, 'start_unit': start, 'target_unit': target}, 'instruments': [iid], 'world': world, 'check': check,
            'instruction': 'Switch the display of the %s (%s) to %s.' % (NAME[iid], iid, {'kg': 'kilograms', 'g': 'grams', 'mg': 'milligrams', 'ct': 'carats', 'oz': 'ounces', 'lb': 'pounds', 'ozt': 'troy ounces', 'dwt': 'pennyweights', 'N': 'newtons'}[target]),
            'gold': 'chemlab run %s unit && chemlab run %s unit %s' % (iid, iid, target)}


@gen('b04_close_and_zero', 'analytical balance (XPR/PX), which doors are open, residue on the pan (0.2-2 mg), display unit to set')
def b04(R):
    iid = pick(R, [XPR, PX])
    how = door_choice(R, iid)
    res = round(R.uniform(0.2, 2.0), 1) * 1e-6
    unit = pick(R, ['mg', 'kg', 'ct'])

    def world(lab):
        open_doors(lab, iid, how)
        place(lab, iid, res)
        settle(lab)

    def check(c):
        e = c.ev(iid)
        c.add('doors closed', doors_closed(iid, e))
        c.near('net reads 0 after zero (±0.2 mg)', e[slot(iid, 'net')], 0.0, 2e-7)
        if iid == XPR:
            c.add('zero was set (zero point = the %s mg residue)' % fmt(res * 1e6, 1), abs(e.get('balance.zero_kg', 0.0) - res) <= 2e-7, e.get('balance.zero_kg'))
        else:
            c.add('zero was set (gross reads 0 with the %s mg residue on the pan)' % fmt(res * 1e6, 1), abs(e[slot(iid, 'gross')]) <= 2e-7, e[slot(iid, 'gross')])
        c.near('no tare', e[slot(iid, 'tare')], 0.0, 1e-9)
        c.equal('display unit %s' % unit, e[slot(iid, 'unit')], unit)
    return {'params': {'instrument': iid, 'doors': how, 'residue_kg': res, 'unit': unit}, 'instruments': [iid], 'world': world, 'check': check,
            'instruction': 'Close the draft shield of the %s (%s), zero the empty balance and switch its display to %s.' % (
                NAME[iid], iid, {'mg': 'milligrams', 'kg': 'kilograms', 'ct': 'carats'}[unit]),
            'gold': 'chemlab run %s door close && chemlab run %s zero --wait 30s && chemlab run %s unit %s' % (iid, iid, iid, unit)}


@gen('b09_stable_after_load', 'analytical balance (XPR/PX), sample mass, report unit (g 4 decimals / mg 1 decimal) and file')
def b09(R):
    iid = pick(R, [XPR, PX])
    m = round(round(R.uniform(0.05, 150.0), 4) * 1e-3, 8)
    unit = pick(R, ['g', 'mg'])
    dec = 4 if unit == 'g' else 1
    fname = report_name(R, 'mass_%s' % unit)

    def world(lab):
        place(lab, iid, m)
        lab.backend.advance(0.5)

    def check(c):
        c.near('%s = %s %s (±0.5 mg)' % (fname, fmt(in_unit(m, unit), dec), unit), c.number_file(fname), in_unit(m, unit), in_unit(5e-7, unit))
        c.add('the balance was read (request log)', c.looked(iid), len(c.looked(iid)))
    return {'params': {'instrument': iid, 'mass_kg': m, 'unit': unit, 'file': fname}, 'instruments': [iid], 'world': world, 'check': check,
            'instruction': 'A sample has just been put on the %s (%s). Write its stable net mass in %s (%d decimals) into %s.' % (
                NAME[iid], iid, {'g': 'grams', 'mg': 'milligrams'}[unit], dec, fname),
            'gold': 'chemlab run %s weigh --stable --json | jq -r %s > %s && cat %s' % (iid, jq_mass(unit, dec), fname, fname)}


@gen('b10_prepare_px', 'analytical balance (XPR/PX), which doors were left open, target display unit')
def b10(R):
    iid = pick(R, [XPR, PX])
    how = door_choice(R, iid)
    target = pick(R, ['g', 'kg', 'ct'] if iid == PX else ['mg', 'g', 'kg', 'ct'])      # PX + mg is the source task itself

    def world(lab):
        open_doors(lab, iid, how)
        power_off(lab, iid)
        settle(lab, 5)

    def check(c):
        e = c.ev(iid)
        c.add('on', e[slot(iid, 'on')])
        c.add('doors closed', doors_closed(iid, e))
        c.equal('unit %s' % target, e[slot(iid, 'unit')], target)
        c.near('reads zero', e[slot(iid, 'net')], 0.0, 2e-7)
    return {'params': {'instrument': iid, 'doors': how, 'unit': target}, 'instruments': [iid], 'world': world, 'check': check,
            'instruction': 'Prepare the %s (%s) for weighing: switched on, doors closed, display in %s, zeroed.' % (
                NAME[iid], iid, {'mg': 'milligrams', 'g': 'grams', 'kg': 'kilograms', 'ct': 'carats'}[target]),
            'gold': ('chemlab run {i} power on && chemlab run {i} door close && chemlab run {i} unit {u} && '
                     'chemlab run {i} zero --wait 30s && chemlab run {i} status').format(i=iid, u=target)}


# ====================================================================== level 3
FIX = {
    'doors_open': 'chemlab run {i} door close',
    'standby': 'chemlab run {i} power on',
    'weight_not_determined': 'chemlab run {i} power off; chemlab run {i} power on',
    'system_error': ('chemlab call {i} power.connect_adapter --connected false; chemlab call {i} power.connect_adapter --connected true; '
                     'chemlab run {i} power on'),
    'power_off': 'chemlab run {i} power on',
}


def inject(lab, iid, fault, how=None):
    if fault == 'doors_open':
        open_doors(lab, iid, how)
    elif fault == 'standby':
        world_call(lab, XPR, 'standby.set', {'active': True})
    elif fault == 'weight_not_determined':
        world_call(lab, XPR, 'fault.inject', {'code': 'weight_not_determined'})
    elif fault == 'system_error':
        world_call(lab, PX, 'fault.inject', {'code': how})
    elif fault == 'power_off':
        power_off(lab, iid)


def reactive(iid, verb, fault, final='status'):
    """Gold in the source's style: try, read the error code and its fix, apply the fix the error names, retry."""
    return ('chemlab run {i} {v} --json > r.json; rc=$?\n'
            "jq -c '{{ok, code: .error.code, fix: .error.fix}}' r.json\n"
            'if [ $rc -ne 0 ]; then\n  ' + FIX[fault] + '\n  chemlab run {i} {v} --wait 30s\nfi\nchemlab run {i} ' + final).format(i=iid, v=verb)


@gen('b05_recover_unstable', 'balance and the odd state that blocks the tare (door(s) open on XPR/PX, XPR standby, XPR "weight cannot '
                             'be determined"), container mass')
def b05(R):
    iid, fault = pick(R, [(XPR, 'doors_open'), (PX, 'doors_open'), (XPR, 'weight_not_determined')])     # (the XPR tares in standby)
    how = door_choice(R, iid) if fault == 'doors_open' else None
    name, m = container(R, iid)
    fname = report_name(R, 'tare_g')

    def world(lab):
        place(lab, iid, m)
        inject(lab, iid, fault, how)
        settle(lab)

    def check(c):
        e = c.ev(iid)
        c.near('tare = %s %s g (±0.5 mg)' % (name, fmt(m * 1e3, 4)), e[slot(iid, 'tare')], m, 5e-7)
        c.near('net reads 0', e[slot(iid, 'net')], 0.0, 3e-7)
        c.add('doors closed', doors_closed(iid, e))
        if iid == XPR:
            c.add('switched on, no error message', e['power.enabled'] and not e['device.messages'], e['device.messages'])
        c.near('%s = the tare in g (4 decimals)' % fname, c.number_file(fname), m * 1e3, 6e-4)
    gold = reactive(iid, 'tare', fault, final="weigh --json | jq -r '.tare_kg * 10000000 | round / 10000' > %s; cat %s" % (fname, fname))
    return {'params': {'instrument': iid, 'fault': fault, 'doors': how, 'container': name, 'mass_kg': m, 'file': fname}, 'instruments': [iid],
            'world': world, 'check': check, 'kind': 'recovery: %s before taring' % fault.replace('_', ' '),
            'instruction': 'Tare the %s (%s) with the %s that is on its pan, then write the tare in grams (4 decimals), as a plain number, '
                           'into %s.' % (NAME[iid], iid, name, fname), 'gold': gold}


@gen('b06_recover_power_off', 'balance (3), the odd state (switched off; XPR standby; PX system error 2.0/9.5/5.3), target unit')
def b06(R):
    iid, fault = pick(R, [(XPR, 'power_off'), (PX, 'power_off'), (SPX, 'power_off'), (XPR, 'standby'), (PX, 'system_error')])
    how = pick(R, ['2.0', '9.5', '5.3']) if fault == 'system_error' else None
    target = pick(R, [u for u in UNITS[iid] if u != 'g'])

    def world(lab):
        inject(lab, iid, fault, how)
        settle(lab, 5)

    def check(c):
        e = c.ev(iid)
        c.equal('display unit %s' % target, e[slot(iid, 'unit')], target)
        c.add('%s switched on and working' % iid, e[slot(iid, 'on')] and (iid != XPR or not e['device.standby'])
              and (iid != PX or not e['fault.code']), (e[slot(iid, 'on')], e.get('device.standby'), e.get('fault.code')))
    return {'params': {'instrument': iid, 'fault': fault, 'code': how, 'unit': target}, 'instruments': [iid], 'world': world,
            'check': check, 'kind': 'recovery: balance %s' % fault.replace('_', ' '),
            'instruction': 'Set the display unit of the %s (%s) to %s.' % (NAME[iid], iid, target),
            'gold': ('chemlab run {i} unit {u}; rc=$?\nif [ $rc -eq 3 ]; then\n  ' + FIX[fault] + '\n  chemlab run {i} weigh --stable --wait 60s\n'
                     '  chemlab run {i} unit {u}\nfi').format(i=iid, u=target)}


@gen('b07_recover_zero_range', 'balance (3), container mass beyond the zero range, the misleading hint (zero), optional open door')
def b07(R):
    iid = pick(R, [XPR, PX, SPX])
    name, m = container(R, iid, lo_kg=ZERO_RANGE_KG[iid])
    door = iid != SPX and R.random() < 0.35
    how = door_choice(R, iid) if door else None
    hint = pick(R, ['a colleague says "just press zero"', 'the SOP sheet on the bench says "zero the balance"', 'your note says "press zero"'])

    def world(lab):
        place(lab, iid, m)
        if door:
            open_doors(lab, iid, how)
        settle(lab)

    def check(c):
        e = c.ev(iid)
        c.near('tare = %s %s g' % (name, fmt(m * 1e3, 4)), e[slot(iid, 'tare')], m, TARE_TOL[iid])
        c.near('net reads 0', e[slot(iid, 'net')], 0.0, 3 * D_KG[iid])
        c.add('doors closed', doors_closed(iid, e))
    gold = ('chemlab run {i} zero --json > z.json; rc=$?\n'
            "jq -r '.error.code + \": \" + .error.fix' z.json\n"
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "UNSTABLE"\' z.json >/dev/null; then\n  chemlab run {i} door close\n'
            '  chemlab run {i} zero --wait 30s --json > z.json; rc=$?\nfi\n'
            'if [ $rc -eq 3 ] && jq -e \'.error.code == "ZERO_RANGE"\' z.json >/dev/null; then\n  chemlab run {i} tare --wait 30s\nfi\n'
            'chemlab run {i} weigh').format(i=iid)
    return {'params': {'instrument': iid, 'container': name, 'mass_kg': m, 'door_open': how, 'hint': hint}, 'instruments': [iid],
            'world': world, 'check': check, 'kind': 'recovery: zero out of range -> tare' + (' (door open)' if door else ''),
            'instruction': 'An empty %s is on the %s (%s). Make the balance read 0 with the %s on the pan (%s).' % (
                name, NAME[iid], iid, name, hint), 'gold': gold}
