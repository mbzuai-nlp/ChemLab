"""Panel ladder tasks, batch 26: Supercritical Fluid Technologies SFT-110, Shimadzu AGS-10kNXD, Shimadzu TOC-L CSH.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
SF = 'sft_sft110'
AG = 'shimadzu_ags10knxd'
TO = 'shimadzu_tocl'

TASKS = [
    # ---------------------------------------------------------------- SFT-110 (vendor notes; menu survey)
    # ---------------------------------------------------------------- AGS-10kNXD (quick_guide__usp_ags_x_operating_mode_pt; brochure c224-e057c)
    {'id': 'ags_emergency_stop', 'inst': AG, 'kind': 'stop a run', 'tier': 1,
     'evidence': 'datasheet__ags_x_series_brochure_c224-e057c p.7 (press the emergency stop button: servo power cut, crosshead stops)',
     'instruction': 'Press the emergency stop of the Shimadzu AGS-10kNXD tester (shimadzu_ags10knxd).',
     'goal': [['true', 'emergency.engaged', {'name': 'emergency stop engaged'}]],
     'l1': 'chemlab call %s emergency.engage' % AG,
     'keys': ['press key_emergency']},
    {'id': 'ags_jog_and_zero_stroke', 'inst': AG, 'kind': 'set a value', 'tier': 2,
     'evidence': 'quick_guide__usp_ags_x_operating_mode_pt p.2 (jog keys move the crosshead; the zero reset key zeroes the stroke)',
     'instruction': 'On the Shimadzu AGS-10kNXD tester (shimadzu_ags10knxd), jog the crosshead up by about 5 mm and then zero the stroke display.',
     'goal': [['near', 'crosshead.position_m', 0.005, 0.0015, {'name': 'crosshead about 5 mm up'}],
              ['near', 'display.stroke_m', 0.0, 1e-5, {'name': 'stroke display zeroed'}], ['ge', 'display.stroke_zero_m', 0.0035, {'name': 'zeroed after the move'}]],
     'l1': 'chemlab call %s crosshead.move_to --position_m 0.005 --speed_m_s 0.001\nchemlab wait 10\nchemlab call %s display.zero_stroke' % (AG, AG),
     'keys': ['press key_up --hold 6.0', 'wait 6', 'press key_zero_stroke']},
    # ---------------------------------------------------------------- TOC-L CSH (service_manual__ssi_virtual_advisor_toc-lcsh_maintenance)
    {'id': 'tocl_syringe_washes_3', 'inst': TO, 'kind': 'set a value', 'tier': 2,
     'evidence': 'service_manual__ssi_virtual_advisor_toc-lcsh_maintenance ("Number of washes": F4 Conditions, F4 Meas. Cond., enter 0-9, Enter, F1 Return)',
     'instruction': 'Set the number of syringe washes of the Shimadzu TOC-L (shimadzu_tocl) to 3.',
     'goal': [['eq', 'settings.syringe_washes', 3, {'name': '3 syringe washes'}]],
     'l1': 'chemlab call %s settings.configure --catalyst regular --syringe_washes 3' % TO,
     'keys': ['press key_f4', 'press key_f4', 'press key_down', 'press key_down', 'press key_down', 'press key_down', 'press key_3', 'press key_enter', 'press key_f1']},
    {'id': 'tocl_regenerate_catalyst', 'inst': TO, 'kind': 'start a run', 'tier': 2,
     'evidence': 'service_manual__ssi_virtual_advisor_toc-lcsh_maintenance ("Regenerate TC catalyst": F5 Maintenance, cursor to Regenerate TC Catalyst, NEXT)',
     'instruction': 'Start the regeneration of the TC catalyst of the Shimadzu TOC-L (shimadzu_tocl).',
     'goal': [['eq', 'maintenance.item', 'catalyst_regeneration', {'name': 'catalyst regeneration'}], ['eq', 'maintenance.phase', 'running', {'name': 'running'}]],
     'l1': 'chemlab call %s maintenance.run --item catalyst_regeneration' % TO,
     'keys': ['press key_f5', 'press key_down', 'press key_next']},
]
