"""Panel ladder tasks, batch 10: ECO PHYSICS nCLD 822, ELGA PURELAB flex 3, Eppendorf 5910 Ri, CellXpert C170i, CryoCube F570n.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
EC = 'eco_ncld822'
EL = 'elga_purelab_flex3'
CE = 'eppendorf_5910ri'
CX = 'eppendorf_cellxpertc170i'
CC = 'eppendorf_cryocubef570n'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


TASKS = [
    # ---------------------------------------------------------------- nCLD 822 (menu survey: no manual procedures; touch GUI from the brochure)
    {'id': 'ncld_start_measurement', 'inst': EC, 'kind': 'start a run', 'tier': 1,
     'evidence': 'menu survey eco_ncld822 (touch screen side buttons Trend / Values / Start / Cal / Set; measurement start)',
     'instruction': 'Start the NOx measurement of the ECO PHYSICS nCLD 822 analyser (eco_ncld822).',
     'goal': [['eq', 'measurement.phase', 'measuring', {'name': 'measuring'}]],
     'l1': 'chemlab call %s measurement.start' % EC,
     'keys': ['touch screen 741 170']},
    {'id': 'ncld_range4_filter5', 'inst': EC, 'kind': 'set a program', 'tier': 2,
     'evidence': 'menu survey eco_ncld822 (Set page: measuring ranges, active range, filter time constant)',
     'instruction': 'On the ECO PHYSICS nCLD 822 analyser (eco_ncld822), make Range 4 the active range and set the filter time constant to 5 s.',
     'goal': [['eq', 'range.index', 3, {'name': 'Range 4 active'}], ['near', 'filter.time_constant_s', 5.0, 1e-6, {'name': 'filter 5 s'}]],
     'l1': 'chemlab call %s range.select --index 3\nchemlab call %s filter.set --time_constant_s 5' % (EC, EC),
     'keys': touches('screen', (741, 302), (18, 228), (400, 302), (18, 268), (700, 270), (300, 330), (700, 450))},
    # ---------------------------------------------------------------- PURELAB flex 3 (operating_manual__purelab_flex3_operator_manual)
    # ---------------------------------------------------------------- Centrifuge 5910 Ri (operating_manual__centrifuge_5910ri_operating_manual)
    # ---------------------------------------------------------------- CellXpert C170i (operating_manual__cellxpert_c170i_operating_manual)
    # ---------------------------------------------------------------- CryoCube F570n (operating_manual__cryocube_f570n_h_hw_operating_manual)
    {'id': 'cryocube_setpoint_m75', 'inst': CC, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__cryocube_f570n_h_hw_operating_manual p.44 (lock key: programming mode; set temp; type the digits; E; lock key saves)',
     'instruction': 'Set the interior set temperature of the CryoCube F570n freezer (eppendorf_cryocubef570n) to -75 °C.',
     'goal': [['near', 'settings.current/set_point_k', 198.15, 0.01, {'name': 'set temperature -75 °C'}], ['false', 'panel.programming', {'name': 'programming mode left (saved)'}]],
     'l1': 'chemlab call %s settings.configure --set_point_k 198.15' % CC,
     'keys': ['press lock_key', 'press softkey_set_temp', 'press key_7', 'press key_5', 'press key_e', 'press lock_key']},
    {'id': 'cryocube_alarm_limits', 'inst': CC, 'kind': 'set a program', 'tier': 2,
     'evidence': 'operating_manual__cryocube_f570n_h_hw_operating_manual p.45 (lock; high alarm / low alarm; type the limit; E; lock saves)',
     'instruction': 'Set the alarm limits of the CryoCube F570n freezer (eppendorf_cryocubef570n): high alarm -65 °C, low alarm -88 °C.',
     'goal': [['near', 'settings.current/high_alarm_k', 208.15, 0.01, {'name': 'high alarm -65 °C'}], ['near', 'settings.current/low_alarm_k', 185.15, 0.01, {'name': 'low alarm -88 °C'}],
              ['false', 'panel.programming', {'name': 'programming mode left (saved)'}]],
     'l1': 'chemlab call %s settings.configure --high_alarm_k 208.15 --low_alarm_k 185.15' % CC,
     'keys': ['press lock_key', 'press softkey_high_alarm', 'press key_6', 'press key_5', 'press key_e', 'press softkey_low_alarm', 'press key_8',
              'press key_8', 'press key_e', 'press lock_key']},
]
