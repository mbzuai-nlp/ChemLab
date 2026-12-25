"""Panel ladder tasks, batch 01: JULABO CORIO CD-200F, Agilent 7890B, Agilent 8890B, Agilent 8697 headspace.
Manual page numbers are pages of the saved manual text (references/manuals/<id>/), as in the menu survey.  Format: panel_ladder.py."""
J = 'julabo_corio_cd200f'
G7 = 'agilent_7890b_ssl_fid'
G8 = 'agilent_gc8890b'
HS = 'agilent_hs8697'
UP21 = ['press key_up'] * 21

TASKS = [
    # ---------------------------------------------------------------- JULABO CORIO CD-200F (operating_manual__corio_cd_us)
    {'id': 'julabo_setpoint_25_5', 'inst': J, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__corio_cd_us p.58 (press an arrow: set point, integer digits flash; OK; decimal; OK twice)',
     'instruction': 'Set the set point of the JULABO CORIO circulator (julabo_corio_cd200f) to 25.5 °C. Do not start tempering.',
     'goal': [['near', 'thermal.target_k', 298.65, 0.02, {'name': 'set point 25.5 °C'}], ['false', 'circulation.running', {'name': 'tempering not started'}]],
     'l1': 'chemlab call %s interface.set_remote --enabled true\nchemlab call %s thermal.set_temperature --temperature_K 298.65\n'
           'chemlab call %s interface.set_remote --enabled false' % (J, J, J),
     'keys': ['press key_up'] * 6 + ['press key_ok'] + ['press key_up'] * 5 + ['press key_ok', 'press key_ok', 'wait 2']},
    {'id': 'julabo_temper_40', 'inst': J, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__corio_cd_us p.57-58 (set the set point with the arrows, hold OK until temperature control starts)',
     'instruction': 'Start tempering at 40.0 °C on the JULABO CORIO circulator (julabo_corio_cd200f).',
     'goal': [['true', 'circulation.running', {'name': 'tempering running'}], ['near', 'thermal.target_k', 313.15, 0.02, {'name': 'set point 40.0 °C'}]],
     'l1': 'chemlab call %s interface.set_remote --enabled true\nchemlab call %s thermal.set_temperature --temperature_K 313.15\n'
           'chemlab call %s circulation.set_running --running true' % (J, J, J),
     'keys': UP21 + ['press key_ok', 'press key_ok', 'press key_ok', 'wait 2', 'press key_ok --hold 2']},
    {'id': 'julabo_timer_60min', 'inst': J, 'kind': 'set a program', 'tier': 2,
     'evidence': 'operating_manual__corio_cd_us p.64 (Down + OK together: <t O>; set the minutes with the arrows; OK)',
     'instruction': 'Program the timer of the JULABO CORIO circulator (julabo_corio_cd200f) to 60 minutes.',
     'goal': [['eq', 'timer.duration_s', 3600.0, {'name': 'timer 60 min'}], ['in', 'timer.phase', ['waiting', 'running'], {'name': 'timer armed'}]],
     'l1': 'chemlab call %s interface.set_remote --enabled true\nchemlab call %s timer.set --duration_s 3600' % (J, J),
     'keys': ['press key_ok --with key_down', 'press key_up --hold 6.4', 'press key_ok', 'wait 2']},
    # ---------------------------------------------------------------- Agilent 7890B (operating_manual__7890b_operation_manual)
    {'id': 'gc7890_oven_150', 'inst': G7, 'kind': 'set a value', 'tier': 1,
     'evidence': 'operating_manual__7890b_operation_manual p.25 (press the component key [Oven], type the value, press [Enter])',
     'instruction': 'Change the oven temperature set point of the Agilent 7890B GC (agilent_7890b_ssl_fid) to 150 °C.',
     'goal': [['near', 'oven.setpoint_k', 423.15, 0.01, {'name': 'oven set point 150 °C'}]],
     'l1': 'chemlab call %s thermal.set_temperature --zone oven --temperature_k 423.15' % G7,
     'keys': ['press key_oven', 'press key_1', 'press key_5', 'press key_0', 'press key_enter']},
    {'id': 'gc7890_ignite_fid', 'inst': G7, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__7890b_operation_manual p.50 and p.25 ([Front Det], scroll to Flame, [On/Yes] lights the FID)',
     'instruction': 'Light the flame of the front FID of the Agilent 7890B GC (agilent_7890b_ssl_fid).',
     'goal': [['true', 'detector.flame_lit', {'name': 'FID flame lit'}]],
     'l1': 'chemlab call %s detector.set_flame --on true' % G7,
     'keys': ['press key_front_det', 'press key_down', 'press key_down', 'press key_down', 'press key_down', 'press key_on']},
    # ---------------------------------------------------------------- Agilent 8890B (operating_manual__8890_8850_gc_operation_manual)
    {'id': 'gc8890_oven_150', 'inst': G8, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__8890_8850_gc_operation_manual p.63, p.79 (Home > Flow path: select the oven set point, enter it on the keypad; applied at once)',
     'instruction': 'On the touch screen of the Agilent 8890B GC (agilent_gc8890b), change the oven temperature of the active method to 150 °C.',
     'goal': [['near', 'thermal.oven.setpoint_k', 423.15, 0.01, {'name': 'oven set point 150 °C'}], ['near', 'gc.method/oven/initial_K', 423.15, 0.01, {'name': 'active method oven 150 °C'}]],
     'l1': 'chemlab call %s thermal.set_temperature --zone oven --temperature_K 423.15' % G8,
     'keys': ['touch touch 464 200', 'touch touch 700 270', 'touch touch 100 390', 'touch touch 300 330', 'touch touch 300 450', 'touch touch 700 450']},
    {'id': 'gc8890_fid_gases_on', 'inst': G8, 'kind': 'switch a mode', 'tier': 2,
     # the default lab lights the FID since the runtime update of 2026-10-27: start from H2 and air off
     'world': [{'call': 'method.configure', 'args': {'component': 'detector', 'settings': {'h2_on': False, 'air_on': False}}}],
     'evidence': 'operating_manual__8890_8850_gc_operation_manual p.54 (start-up: detector gases on) and p.79 (method parameters edited on the touchscreen)',
     'instruction': 'On the touch screen of the Agilent 8890B GC (agilent_gc8890b), switch on the hydrogen flow and the air flow of the front FID in the active method.',
     'goal': [['true', 'gc.method/detector/h2_on', {'name': 'FID H2 on'}], ['true', 'gc.method/detector/air_on', {'name': 'FID air on'}]],
     'l1': 'chemlab call %s method.configure --component detector --settings \'{"h2_on": true, "air_on": true}\'' % G8,
     'keys': ['touch touch 686 92', 'touch touch 475 180', 'touch touch 400 214', 'touch touch 475 260', 'touch touch 400 214']},
    # ---------------------------------------------------------------- Agilent 8697 headspace (operating_manual__8697_headspace_operation_g4511_90004)
    {'id': 'hs8697_temperatures', 'inst': HS, 'kind': 'set a program', 'tier': 2,
     'evidence': 'operating_manual__8697_headspace_operation_g4511_90004 p.82 (Methods > Headspace: oven, loop and transfer line temperatures)',
     'instruction': 'On the GC touch screen of the Agilent 8697 headspace sampler (agilent_hs8697), set the method temperatures: oven 70 °C, '
                    'loop 80 °C, transfer line 95 °C.',
     'goal': [['near', 'thermal.oven.setpoint_k', 343.15, 0.01, {'name': 'HS oven 70 °C'}], ['near', 'thermal.loop_valve.setpoint_k', 353.15, 0.01, {'name': 'loop 80 °C'}],
              ['near', 'thermal.transfer_line.setpoint_k', 368.15, 0.01, {'name': 'transfer line 95 °C'}]],
     'l1': '\n'.join('chemlab call %s thermal.set_temperature --zone %s --temperature_K %s' % (HS, z, t)
                     for z, t in (('oven', 343.15), ('loop_valve', 353.15), ('transfer_line', 368.15))),
     'keys': ['touch gc_touch 114 20', 'touch gc_touch 164 180', 'touch gc_touch 700 270', 'touch gc_touch 100 270', 'touch gc_touch 300 450',
              'touch gc_touch 700 450', 'touch gc_touch 164 260', 'touch gc_touch 700 270', 'touch gc_touch 300 270', 'touch gc_touch 300 450',
              'touch gc_touch 700 450', 'touch gc_touch 164 340', 'touch gc_touch 700 270', 'touch gc_touch 500 270', 'touch gc_touch 300 330',
              'touch gc_touch 700 450', 'touch gc_touch 32 20']},
    {'id': 'hs8697_park_tray', 'inst': HS, 'kind': 'switch a mode', 'tier': 1,
     'evidence': 'operating_manual__8697_headspace_operation_g4511_90004 p.35, p.37 (press the Park button: the tray parks and the lamp lights)',
     'instruction': 'Park the vial tray of the Agilent 8697 headspace sampler (agilent_hs8697) so that vials can be loaded.',
     'goal': [['true', 'hs.tray/parked', {'name': 'tray parked'}]],
     'l1': 'chemlab call %s tray.park --parked true' % HS,
     'keys': ['press park_button']},
]
