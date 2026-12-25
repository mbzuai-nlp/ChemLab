"""Panel ladder HARD tasks, file 15: Nabertherm L 9 with the B510 controller, Quorum Q150T ES (train-split instruments).  Long multi-step
front-panel procedures from the manuals (menu survey key procedures, references/manuals/<id>/, PDF pages); format: panel_ladder.py (set
'hard')."""
NB = 'nabertherm_l9'
QU = 'quorum_q150tes'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


TASKS = [
    # ---------------------------------------------------------------- Nabertherm B510 (operating_manual__controller_b500_b510_c540_c550_p570_p580)
    {'id': 'h_nabertherm_program_bisque', 'inst': NB, 'kind': 'create a program', 'tier': 2,
     'evidence': 'controller manual p.25-27 (Programs > + New program; name; per segment the target temperature and the duration, or Rate in '
                 'K/h; extra functions; [+] adds a segment as a copy of the one before; the end segment; confirm saving when leaving), '
                 'p.37-43 (start segment holdback, end segment REPEAT), p.72 (entering programs needs SUPERVISOR)',
     'instruction': 'On the Nabertherm L 9 furnace (nabertherm_l9, B510 controller), log in as SUPERVISOR (password 000021) and enter a new '
                    'program "BISQUE": segment 1 heats to 600 °C in 2 h 00 min; segment 2 holds 600 °C for 30 min with extra function 1 on '
                    'and a holdback band of 5 K; segment 3 heats to 900 °C at a rate of 150 °C/h (extra function 1 still on).  Holdback '
                    'type MANUAL, end segment REPEAT.  Save the program.',
     'goal': [['eq', 'b510.programs/0/name', 'BISQUE', {'name': 'program BISQUE stored'}],
              ['has', 'b510.programs', {'name': 'BISQUE', 'segments': [{'target_C': 600.0, 'mode': 'time', 'time_min': 120.0},
                                                                     {'target_C': 600.0, 'time_min': 30.0, 'hb_K': 5.0, 'extras': [True, False]},
                                                                     {'target_C': 900.0, 'mode': 'rate', 'rate_K_h': 150.0, 'extras': [True, False]}]},
               {'name': 'the three segments'}],
              ['len_ge', 'b510.programs/0/segments', 3, {'name': 'three segments'}],
              ['eq', 'b510.programs/0/end', 'repeat', {'name': 'end REPEAT'}],
              ['eq', 'b510.programs/0/holdback', 'manual', {'name': 'holdback MANUAL'}]],
     'l1': 'chemlab call {i} access.login --user supervisor --password 000021\nchemlab call {i} program.edit --slot 0\n'
           'chemlab call {i} program.edit_set --name BISQUE --holdback manual --end repeat\n'
           'chemlab call {i} program.edit_segment --index 0 --target_C 600 --mode time --time_min 120\n'
           'chemlab call {i} program.edit_insert --index 1\n'
           'chemlab call {i} program.edit_segment --index 1 --target_C 600 --mode time --time_min 30 --hb_K 5 --extras \'[true, false]\'\n'
           'chemlab call {i} program.edit_insert --index 2\n'
           'chemlab call {i} program.edit_segment --index 2 --target_C 900 --mode rate --time_min 30 --rate_K_h 150 --extras \'[true, false]\'\n'
           'chemlab call {i} program.edit_save\nchemlab call {i} program.edit_discard'.format(i=NB),
     'keys': touches('screen', (55, 180), (259, 439), (419, 300), (672, 8), (419, 297), (640, 216), (640, 236), (640, 252), (480, 450), (480, 450),
                     (480, 450), (480, 450), (480, 390), (160, 390), (1120, 450), (861, 300), (259, 439), (365, 38), (1222, 242), (1216, 348),
                     (640, 400), (1216, 348), (1216, 348), (960, 295), (1216, 348), (1216, 348), (192, 348), (1216, 348), (1216, 348),
                     (64, 295), (1216, 348), (1216, 348), (832, 295), (1216, 348), (1216, 348), (320, 295), (1216, 348), (1209, 453),
                     (294, 161), (800, 330), (480, 450), (480, 450), (1120, 450), (294, 233), (640, 234), (480, 390), (1120, 450), (640, 270),
                     (480, 450), (1120, 450), (861, 318), (404, 228), (511, 233), (640, 234), (480, 450), (1120, 450), (640, 270), (800, 390),
                     (480, 450), (1120, 450), (861, 318), (511, 305), (640, 216), (640, 218), (640, 300), (622, 228), (729, 161), (800, 270),
                     (480, 450), (480, 450), (1120, 450), (729, 233), (640, 198), (640, 236), (640, 252), (160, 390), (480, 330), (480, 450),
                     (1120, 450), (861, 300), (1164, 161), (96, 161), (640, 252), (640, 254), (861, 300), (511, 377), (480, 330), (1120, 450),
                     (38, 38), (345, 275))},
]

TASKS += [
    # ---------------------------------------------------------------- Q150T ES (operating_manual__q150tes_missouri)
    {'id': 'h_q150_admin_rotation_off_run', 'inst': QU, 'kind': 'edit a method', 'tier': 2,
     'world': [{'agent_call': 'chamber.set', 'args': {'opened': False}}],
     'evidence': 'manual p.50 (Edit | User | Level: Administration, Access Code typed on the keyboard, OK), p.20 (Profile Editor: + beside the '
                 'profile, System; Yes = this profile only; Stage Rotate value, OK; altered values in blue; OK to exit), p.18-19 (start the '
                 'run with the selected profile)',
     'instruction': 'On the Quorum Q150T ES coater (quorum_q150tes; the chamber is closed), change to the Administration user level (access '
                    'code "admin"), switch stage rotation off for the profile "QT Time Chromium" only (not for all runs), and start a run '
                    'with that profile.',
     'goal': [['eq', 'cycle.phase', 'running', {'name': 'run started'}],
              ['eq', 'terminal.user_level', 'Administration', {'name': 'Administration level'}],
              ['has', 'terminal.profiles', {'name': 'QT Time Chromium', 'system': {'stage_rotate': False}},
               {'name': 'stage rotation off for QT Time Chromium'}],
              ['eq', 'terminal.run/profile', 'QT Time Chromium', {'name': 'run with QT Time Chromium'}]],
     'l1': 'chemlab call {i} user.set_level --group Administration --access_code admin\n'
           'chemlab call {i} profile.edit --name "QT Time Chromium" --parameters \'{{}}\' --system \'{{"stage_rotate": false}}\'\n'
           'chemlab call {i} profile.select --name "QT Time Chromium"\nchemlab call {i} profile.run\nchemlab wait 5'.format(i=QU),
     'keys': touches('touch', (50, 18), (320, 282), (320, 212), (320, 258), (320, 256), (87, 372), (204, 372), (369, 444), (436, 300), (319, 444),
                     (615, 444), (211, 312), (50, 18), (320, 150), (16, 61), (555, 209), (211, 279), (16, 226), (320, 214), (480, 456),
                     (555, 287), (120, 88)) + ['wait 5']},
]
