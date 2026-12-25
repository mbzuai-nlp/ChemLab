"""Panel ladder tasks, batch 16: JEOL JSM-IT200, KNAUER K-7400S osmometer, LABOAO CVD tube furnace.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
JS = 'jeol_jsmit200'
KN = 'knauer_k7400s'
CV = 'laboao_cvdltf12p50'

JS_EVACUATED = [{'call': 'vacuum.evacuate', 'args': {}}, {'advance': 240}]
CV_CLOSED = [{'call': 'flange.set', 'args': {'opened': False}}, {'call': 'furnace.set', 'args': {'opened': False}}]
CV_RUNNING = CV_CLOSED + [{'agent_call': 'acquisition.start', 'args': {'mode': 'cvd'}}, {'advance': 30}]

TASKS = [
    # ---------------------------------------------------------------- JSM-IT200 (operating_manual__iastate_jsmit200_operating_instructions)
    # ---------------------------------------------------------------- K-7400S (operating_manual__k7400s_instructions_v3700)
    # ---------------------------------------------------------------- CVD-LTF12P50 (menu survey: controller panel, no manual procedures saved)
    {'id': 'cvd_start_program', 'inst': CV, 'kind': 'start a run', 'tier': 1, 'world': CV_CLOSED,
     'evidence': 'menu survey laboao_cvdltf12p50 (temperature controller R/S key held starts the program; tube furnace closed, flange closed)',
     'instruction': 'The LABOAO CVD tube furnace (laboao_cvdltf12p50) is closed and sealed. Start its temperature program from the controller.',
     'goal': [['in', 'cycle.phase', ['running', 'succeeded'], {'name': 'program started'}]],
     'l1': 'chemlab call %s acquisition.start --mode cvd\nchemlab wait 12' % CV,
     'keys': ['press key_rs --hold 2.5', 'wait 12']},
    {'id': 'cvd_stop_program', 'inst': CV, 'kind': 'stop a run', 'tier': 1, 'world': CV_RUNNING,
     'evidence': 'menu survey laboao_cvdltf12p50 (the R/S key held again stops the running program)',
     'instruction': 'Stop the running temperature program of the LABOAO CVD tube furnace (laboao_cvdltf12p50) from the controller.',
     'goal': [['eq', 'cycle.phase', 'cancelled', {'name': 'program stopped'}]],
     'l1': 'chemlab call %s acquisition.stop' % CV,
     'keys': ['press key_rs --hold 2.5', 'wait 5']},
]
