"""Panel ladder tasks, batch 20: METTLER TOLEDO HX204, MP70, Quantos Q2, RC1mx, XPR204E.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
HX = 'mt_hx204'
MP = 'mt_mp70'
QU = 'mt_quantos_q2_xpe206dr'
RC = 'mt_rc1mxhfcal'
XP = 'mt_xpr204e'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


TASKS = [
    # ---------------------------------------------------------------- HX204 (operating_manual__hx204_reference_manual)
    {'id': 'hx204_method_105', 'inst': HX, 'kind': 'set a program', 'tier': 2,
     'evidence': 'operating_manual__hx204_reference_manual p.31, p.35-36 (Method Definition > New... > define manually; name; Drying program > '
                 'Drying temperature 105; Save)',
     'instruction': 'On the METTLER TOLEDO HX204 moisture analyzer (mt_hx204), create a new method "My first method" with a drying temperature of 105 °C and save it.',
     'goal': [['eq', 'methods.list/0/name', 'My first method', {'name': 'method stored'}], ['eq', 'methods.list/0/params/temperature', 105, {'name': '105 °C'}]],
     'l1': 'chemlab call {0} method.create --name "My first method"\nchemlab call {0} method.draft_set --values \'{{"temperature": 105}}\'\n'
           'chemlab call {0} method.save'.format(HX),
     'keys': ['press key_home'] + touches('terminal', (664, 114), (300, 454), (400, 216), (400, 234), (36, 372), (462, 444), (36, 372), (400, 300),
                                          (676, 444), (327, 372), (545, 300), (254, 300), (181, 372), (327, 300), (676, 444), (462, 444), (181, 300),
                                          (327, 300), (472, 372), (618, 300), (254, 372), (769, 444), (537, 290), (400, 89), (14, 128), (100, 390),
                                          (300, 450), (300, 330), (700, 450), (400, 454), (600, 454))},
    {'id': 'hx204_soc5_method', 'inst': HX, 'kind': 'set a program', 'tier': 2,
     'evidence': 'operating_manual__hx204_reference_manual p.39 (Method Definition > method > Drying program: Switch-off criterion 5 (1 mg/140 s), Save)',
     'instruction': 'On the METTLER TOLEDO HX204 (mt_hx204), create a new method "Slow" whose switch-off criterion is 5 (1 mg / 140 s), and save it.',
     'goal': [['eq', 'methods.list/0/name', 'Slow', {'name': 'method Slow stored'}], ['eq', 'methods.list/0/params/soc', '5', {'name': 'switch-off criterion 5'}]],
     'l1': 'chemlab call {0} method.create --name Slow\nchemlab call {0} method.draft_set --values \'{{"soc": "5"}}\'\nchemlab call {0} method.save'.format(HX),
     'keys': ['press key_home'] + touches('terminal', (664, 114), (300, 454), (400, 216), (400, 234), (36, 372), (181, 372), (36, 372), (691, 372),
                                          (618, 300), (109, 300), (769, 444), (537, 290), (600, 454), (14, 88), (400, 89), (14, 168), (537, 170),
                                          (400, 454), (700, 454))},
    # ---------------------------------------------------------------- MP70 (operating_manual__mp70_mp80_mp90_user_manual)
    # ---------------------------------------------------------------- Quantos Q2 (operating_manual__quantos_operating_instructions)
    {'id': 'quantos_tolerance_mode', 'inst': QU, 'kind': 'switch a mode', 'tier': 1,
     'evidence': 'operating_manual__quantos_operating_instructions p.24, p.62 (Configuration key > Tolerance Mode > 0/+Tolerance, OK)',
     'instruction': 'Change the tolerance mode of the METTLER TOLEDO Quantos (mt_quantos_q2_xpe206dr) to "0/+Tolerance".',
     'goal': [['eq', 'settings.profile/tolerance_mode', '0/+Tolerance', {'name': 'tolerance mode 0/+'}]],
     'l1': 'chemlab call %s settings.set_profile --key tolerance_mode --value "0/+Tolerance"' % QU,
     'keys': ['press configuration', 'touch terminal 320 306', 'touch terminal 320 258']},
    {'id': 'quantos_user4', 'inst': QU, 'kind': 'switch a mode', 'tier': 1,
     'evidence': 'operating_manual__quantos_operating_instructions p.24 (press the User profile key, touch User 4)',
     'instruction': 'Switch the METTLER TOLEDO Quantos (mt_quantos_q2_xpe206dr) to the user profile "User 4".',
     'goal': [['eq', 'profile.active', 'User 4', {'name': 'profile User 4'}]],
     'l1': 'chemlab call %s profile.select --profile "User 4"' % QU,
     'keys': ['press user_profile', 'touch terminal 162 174']},
    # ---------------------------------------------------------------- RC1mx (operating_manual__rc1mx_user_manual)
    # ---------------------------------------------------------------- XPR204E (operating_manual__xpr_essential_analytical_reference_manual_en)
]
