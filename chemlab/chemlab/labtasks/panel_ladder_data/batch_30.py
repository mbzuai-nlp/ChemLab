"""Panel ladder tasks, batch 30: Thermo Process 11 extruder, THINKY ARE-310, Tuttnauer 3870ELVD.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
P11 = 'thermo_process11'
TH = 'thinky_are310s'
TU = 'tuttnauer_3870elvd'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


_ZONES = '\n'.join('chemlab call %s thermal.set_zone --zone %d --temperature_k 448.15' % (P11, z) for z in range(7))
# the cup (80 g water + 20 g solid in a 40 g cup, the default sample) is in the holder, the balance dial is set to its
# 140 g gross mass and the lid is closed: the hand steps before the panel procedure (manual p.36-39)
_TH_READY = [{'agent_call': 'balance.set', 'args': {'gross_mass_kg': 0.14}}, {'agent_call': 'lid.set_open', 'args': {'open': False}},
             {'advance': 3}]
_TH_PROG = '[{"mode":"mix","duration_s":30,"revolution_rpm":2000},{"mode":"defoam","duration_s":30,"revolution_rpm":2200}]'

TASKS = [
    # ---------------------------------------------------------------- Process 11 (operating_manual__process11_operating_manual)
    {'id': 'process11_screw_50rpm', 'inst': P11, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__process11_operating_manual p.54, p.98 (touch Setpoint RPM and enter the speed, crawl at 50 rpm; touch Extruder Off so it turns On)',
     'instruction': 'On the Thermo Process 11 extruder (thermo_process11), set the screw speed setpoint to 50 rpm and start the screw rotation.',
     'goal': [['near', 'drive.target_rad_s', 5.235987755982988, 1e-3, {'name': 'setpoint 50 rpm'}], ['true', 'drive.enabled', {'name': 'extruder on'}]],
     'l1': 'chemlab call {0} drive.set_speed --speed_rad_s 5.235987755982988\nchemlab call {0} drive.set_enabled --enabled true'.format(P11),
     'keys': touches('hmi', (715, 420), (300, 412), (300, 562), (700, 562), (715, 472))},
    {'id': 'process11_all_zones_175c', 'inst': P11, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__process11_operating_manual p.92 (touch a zone setpoint, type the value in the Temperature Input Box, Apply to all temperature zones)',
     'instruction': 'On the Thermo Process 11 extruder (thermo_process11), set every barrel zone and the die to 175 °C.',
     'goal': [['near', 'thermal.targets_k/%d' % z, 448.15, 0.01, {'name': 'zone %d 175 °C' % z}] for z in range(7)]
             + [['near', 'die.target_k', 448.15, 0.01, {'name': 'die 175 °C'}]],
     'l1': _ZONES + '\nchemlab call %s die.set_temperature --temperature_k 448.15' % P11,
     'keys': touches('hmi', (288, 362), (190, 296), (606, 296), (606, 352), (233, 183), (468, 362), (190, 296), (398, 352), (606, 352),
                     (190, 239), (506, 239), (567, 183))},
    # ---------------------------------------------------------------- THINKY ARE-310 (operating_manual__are310_instruction_manual)
    {'id': 'thinky_std_times', 'inst': TH, 'kind': 'set a program', 'tier': 1,
     'evidence': 'operating_manual__are310_instruction_manual p.40-42 (STD mode: SETUP, mixing time with UP/DOWN, SETUP, de-foaming time with UP/DOWN)',
     'instruction': 'On the THINKY ARE-310 mixer (thinky_are310s), in STD mode set the mixing time to 45 s and the de-foaming time to 20 s.',
     'goal': [['near', 'conditions.current/mix_time_s', 45.0, 1e-6, {'name': 'mix 45 s'}],
              ['near', 'conditions.current/defoam_time_s', 20.0, 1e-6, {'name': 'de-foam 20 s'}], ['eq', 'conditions.mode', 'STD', {'name': 'STD mode'}]],
     'l1': 'chemlab call %s conditions.set_step --mix_time_s 45 --mix_rpm 2000 --defoam_time_s 20 --defoam_rpm 2200' % TH,
     'keys': ['press key_setup'] + ['press key_up'] * 15 + ['press key_setup'] + ['press key_down'] * 10 + ['press key_setup']},
    {'id': 'thinky_start_run', 'inst': TH, 'kind': 'start a run', 'tier': 1,
     'evidence': 'operating_manual__are310_instruction_manual p.46-47 (with the lid closed, press START/STOP; the time counts down, mixing then de-foaming)',
     'instruction': 'The cup is loaded, balanced and the lid of the THINKY ARE-310 mixer (thinky_are310s) is closed. Start the run with the '
                    'conditions that are set (STD mode, 30 s mixing at 2000 rpm, 30 s de-foaming at 2200 rpm).',
     'world': _TH_READY,
     'goal': [['eq', 'cycle.phase', 'running', {'name': 'run started'}], ['eq', 'cycle.mode', 'mix', {'name': 'mixing first'}]],
     'l1': "chemlab call %s method.configure --program '%s' --speed_envelope family_SCE_reference_not_UL_verified\n"
           "chemlab call %s acquisition.start" % (TH, _TH_PROG, TH),
     'keys': ['press key_start']},
    # ---------------------------------------------------------------- Tuttnauer 3870ELV-D (operating_manual__elv_d_3840_3850_3870_operation_maintenance_fr_rev_d)
]
