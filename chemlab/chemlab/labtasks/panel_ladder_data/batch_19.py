"""Panel ladder tasks, batch 19: Miele PLW 6111 washer-disinfector, Milestone DMA-80 evo.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
MI = 'miele_plw6111'
DM = 'milestone_dma80'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


MI_RUNNING = [{'agent_call': 'programme.start', 'args': {}}, {'advance': 120}]
DM_OLD_ENTRY = [{'call': 'table.set_entry', 'args': {'slot_index': 0, 'name': 'old sample', 'amount_kg': 0.0001, 'in_statistics': False}}]

TASKS = [
    # ---------------------------------------------------------------- PLW 6111 (operating_manual__plw6011_plw6111_operating_instructions)
    {'id': 'plw6111_disin_93_10', 'inst': MI, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__plw6011_plw6111_operating_instructions p.30, p.39 (press P+ repeatedly to scroll the programmes, press START)',
     'instruction': 'Select the programme "Disin 93/10" on the Miele PLW 6111 washer-disinfector (miele_plw6111) and start it.',
     'goal': [['eq', 'programme.selected', 'disin_93_10', {'name': 'programme Disin 93/10'}], ['true', 'program.running', {'name': 'programme running'}]],
     'l1': 'chemlab call %s programme.select --programme_id disin_93_10\nchemlab call %s programme.start' % (MI, MI),
     'keys': ['press key_pplus'] * 8 + ['press key_start']},
    {'id': 'plw6111_cancel', 'inst': MI, 'kind': 'stop a run', 'tier': 2, 'world': MI_RUNNING,
     'evidence': 'operating_manual__plw6011_plw6111_operating_instructions p.29, p.32 (press STOP once: interrupted; STOP twice cancels and unlocks the door)',
     'instruction': 'Cancel the running programme of the Miele PLW 6111 washer-disinfector (miele_plw6111) so that the door unlocks.',
     'goal': [['false', 'program.running', {'name': 'programme stopped'}], ['false', 'door.locked', {'name': 'door unlocked'}]],
     'l1': 'chemlab call %s programme.cancel' % MI,
     'keys': ['press key_stop', 'press key_stop']},
    # ---------------------------------------------------------------- DMA-80 evo (application book / UBA guideline; terminal UI from the vendor)
]
