"""Panel ladder tasks, batch 29: ThalesNano H-Cube Pro, Thermo Dionex Integrion HPIC, Thermo iBright FL1500.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
HC = 'thalesnano_hcube'
DX = 'thermo_dionexintegrion'
IB = 'thermo_ibrightfl1500'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


TASKS = [
    # ---------------------------------------------------------------- H-Cube Pro (menu survey: vendor touch screen)
    # ---------------------------------------------------------------- Integrion HPIC (operating_manual__integrion_hpic_operator_manual)
    # ---------------------------------------------------------------- iBright FL1500 (operating_manual__ibright_cl1500_fl1500_user_guide)
    {'id': 'ibright_diagnostics', 'inst': IB, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__ibright_cl1500_fl1500_user_guide p.36 (Settings icon > Service Tools > Instrument diagnostic > Start test)',
     'instruction': 'Start the instrument diagnostic test of the Thermo iBright FL1500 imager (thermo_ibrightfl1500).',
     'goal': [['eq', 'operation.kind', 'diagnostics', {'name': 'diagnostics running'}]],
     'l1': 'chemlab call %s diagnostics.run' % IB,
     'keys': touches('screen', (797, 28), (512, 546), (512, 106), (190, 166))},
    {'id': 'ibright_fluor_drawer', 'inst': IB, 'kind': 'switch a mode', 'tier': 2,
     'evidence': 'operating_manual__ibright_cl1500_fl1500_user_guide (survey: from the Welcome screen choose the Mode, then open the drawer)',
     'instruction': 'On the Thermo iBright FL1500 imager (thermo_ibrightfl1500), choose the mode "Fluorescent Blots" and open the sample drawer.',
     'goal': [['eq', 'mode', 'fluorescent_blots', {'name': 'mode Fluorescent Blots'}], ['in', 'drawer.state', ['opening', 'open'], {'name': 'drawer open'}]],
     'l1': 'chemlab call %s mode.select --mode fluorescent_blots\nchemlab call %s drawer.open\nchemlab wait 5' % (IB, IB),
     'keys': touches('screen', (290, 228), (512, 336), (290, 325)) + ['wait 5']},
]
