"""Panel ladder tasks, batch 23: Ossila Dip Coater V2, Doctor Blade Coater, Slot-Die Coater V2, Spin Coater V3.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
DC = 'ossila_dipcoater'
DB = 'ossila_doctorblade'
SD = 'ossila_slotdie'
SC = 'ossila_spincoater'

TASKS = [
    # ---------------------------------------------------------------- Dip Coater V2 (operating_manual__ossila_dip_coater_v2)
    {'id': 'dipcoater_length_40', 'inst': DC, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__ossila_dip_coater_v2 p.21 (press S; Coating Length OK; Left/Right picks a digit, Up/Down changes it; OK)',
     'instruction': 'Set the coating length of the Ossila Dip Coater (ossila_dipcoater) to 40 mm.',
     'goal': [['near', 'settings.state/coating_length_m', 0.04, 1e-9, {'name': 'coating length 40 mm'}]],
     'l1': 'chemlab call %s settings.configure --coating_length_m 0.04' % DC,
     'keys': ['press key_s', 'press ok', 'press right', 'press down', 'press right', 'press right', 'press right', 'press ok']},
    {'id': 'dipcoater_units_gap', 'inst': DC, 'kind': 'change a unit', 'tier': 2,
     'evidence': 'operating_manual__ossila_dip_coater_v2 p.23 (Advanced: Units mm/min with Left/Right; Drying Gap with Up/Down)',
     'instruction': 'In the advanced settings of the Ossila Dip Coater (ossila_dipcoater), change the speed unit to mm/min and the drying gap to 10 mm.',
     'goal': [['eq', 'settings.state/speed_unit', 'mm/min', {'name': 'speed unit mm/min'}], ['near', 'settings.state/drying_gap_m', 0.01, 1e-9, {'name': 'drying gap 10 mm'}]],
     'l1': 'chemlab call %s settings.configure --speed_unit mm/min --drying_gap_m 0.01' % DC,
     'keys': ['press key_s', 'press down', 'press down', 'press down', 'press ok', 'press down', 'press ok', 'press right', 'press ok', 'press up',
              'press ok', 'press up', 'press up', 'press up', 'press up', 'press up', 'press ok']},
    # ---------------------------------------------------------------- Doctor Blade Coater (operating_manual__ossila_automatic_film_applicator)
    {'id': 'doctorblade_stop_soft', 'inst': DB, 'kind': 'switch a mode', 'tier': 2,
     'evidence': 'operating_manual__ossila_automatic_film_applicator p.19-20 (Settings, Down to Stop mode, OK, Up/Down to SOFT, OK)',
     'instruction': 'Set the stop mode of the Ossila Doctor Blade Coater (ossila_doctorblade) to SOFT.',
     'goal': [['eq', 'settings.state/stop_mode', 'soft', {'name': 'stop mode SOFT'}]],
     'l1': 'chemlab call %s settings.configure --stop_mode soft' % DB,
     'keys': ['press key_s', 'press down', 'press down', 'press down', 'press ok', 'press up', 'press ok']},
    {'id': 'doctorblade_home_front', 'inst': DB, 'kind': 'switch a mode', 'tier': 2,
     'evidence': 'operating_manual__ossila_automatic_film_applicator p.19-20 (Settings: Home ref. BACK / FRONT)',
     'instruction': 'Set the home reference of the Ossila Doctor Blade Coater (ossila_doctorblade) to FRONT.',
     'goal': [['eq', 'settings.state/home_reference', 'front', {'name': 'home reference FRONT'}]],
     'l1': 'chemlab call %s settings.configure --home_reference front' % DB,
     'keys': ['press key_s', 'press down', 'press down', 'press ok', 'press up', 'press ok']},
    # ---------------------------------------------------------------- Slot-Die Coater V2 (operating_manual__ossila_slot_die_coater_v2)
    # ---------------------------------------------------------------- Spin Coater V3 (operating_manual__ossila_spin_coater)
]
