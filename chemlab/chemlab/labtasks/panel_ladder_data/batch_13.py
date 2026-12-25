"""Panel ladder tasks, batch 13: Hach TL2300 turbidimeter, HepatoChem PhotoRedOx Box, IKA C 6000 calorimeter.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
TL = 'hach_tl2300epa'
PR = 'hepatochem_photoredoxbox'
C6 = 'ika_c6000'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


TASKS = [
    # ---------------------------------------------------------------- TL2300 (operating_manual__tl2300_user_manual_doc342.53.80533)
    # ---------------------------------------------------------------- PhotoRedOx Box (survey: manual procedures from the vendor quick guide)
    # ---------------------------------------------------------------- C 6000 (operating_manual__c6000_operating_instructions_en)
    {'id': 'c6000_dynamic_mode', 'inst': C6, 'kind': 'switch a mode', 'tier': 1,
     'evidence': 'operating_manual__c6000_operating_instructions_en p.14 (Working mode: Isoperibol or Dynamic; save; the device runs a system test)',
     'instruction': 'Change the working mode of the IKA C 6000 calorimeter (ika_c6000) to "Dynamic 25 °C" and let the system test finish.',
     'goal': [['eq', 'mode.working', 'dynamic_25', {'name': 'working mode Dynamic 25 °C'}], ['eq', 'system.state', 'wait', {'name': 'system test finished'}]],
     'l1': 'chemlab call %s mode.set --mode dynamic_25\nchemlab wait 61' % C6,
     # the start-up system test notice of 2026-10-26 is gone again in the default lab: Working mode, Dynamic 25 C
     'keys': ['touch screen 400 452', 'touch screen 400 257', 'wait 61']},
    {'id': 'c6000_shutdown', 'inst': C6, 'kind': 'stop a run', 'tier': 1,
     'evidence': 'operating_manual__c6000_operating_instructions_en p.10 (in Wait mode carry out Shutdown from the menu: saves data, closes the cover)',
     'instruction': 'Carry out the software shutdown of the IKA C 6000 calorimeter (ika_c6000) from its menu (do not switch the mains off).',
     'goal': [['eq', 'system.state', 'shutdown', {'name': 'shut down'}]],
     'l1': 'chemlab call %s system.shutdown' % C6,
     'keys': ['touch screen 133 452', 'touch screen 537 276']},
]
