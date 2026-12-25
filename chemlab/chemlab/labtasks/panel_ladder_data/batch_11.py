"""Panel ladder tasks, batch 11: Esco Airstream AC2 biosafety cabinet, Esco Frontier Acela fume hood (Sentinel XL monitor), G.A.S. FlavourSpec25.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
AC = 'esco_ac24s8'
FA = 'esco_efa5uduvw'
FS = 'gas_flavourspec25gc'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


# the cabinet started by the agent itself: sash at the safe height, fan on after its warm-up
AC_RUNNING = [{'agent_call': 'sash.move', 'args': {'direction': 'up', 'hold_s': 8}}, {'advance': 10}, {'agent_call': 'fan.set', 'args': {'state': 'on'}},
              {'advance': 200}]
FA_OFF = [{'call': 'panel.switch', 'args': {'input_id': 'fan_switch', 'position': 'off'}},
          {'call': 'panel.switch', 'args': {'input_id': 'light_switch', 'position': 'off'}}, {'advance': 30}]
FA_LOW_FLOW = [{'call': 'blower.set_speed', 'args': {'speed': 0.3}}, {'advance': 30}]

TASKS = [
    # ---------------------------------------------------------------- Airstream AC2 (operating_manual__airstream_ac2_g3_bsc_user_manual)
    {'id': 'ac2_start_cabinet', 'inst': AC, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__airstream_ac2_g3_bsc_user_manual p.22 (raise the sash to the operating height, press FAN, wait for the warm-up)',
     'instruction': 'Start the Esco Airstream AC2 biosafety cabinet (esco_ac24s8) for work: bring the sash to its working height, switch the fan on and '
                    'wait until the warm-up is over.',
     'goal': [['eq', 'fan.state', 'on', {'name': 'fan on after warm-up'}], ['eq', 'sash.status', 'safe', {'name': 'sash at the safe working height'}]],
     'l1': 'chemlab call {0} sash.move --direction up --hold_s 8\nchemlab wait 10\nchemlab call {0} fan.set --state on\nchemlab wait 200'.format(AC),
     'keys': ['press up_button --hold 8.0', 'wait 10', 'press fan_button', 'wait 200']},
    {'id': 'ac2_shutdown_uv', 'inst': AC, 'kind': 'stop a run', 'tier': 2, 'world': AC_RUNNING,
     'evidence': 'operating_manual__airstream_ac2_g3_bsc_user_manual p.21-22 (press FAN: post-purge; hold DOWN to close the sash: UV MODE; after the '
                 'post-purge press UV/GAS)',
     'instruction': 'Shut the running Esco Airstream AC2 biosafety cabinet (esco_ac24s8) down and start the UV decontamination as its manual says.',
     'goal': [['true', 'uv.on', {'name': 'UV on'}], ['eq', 'sash.status', 'closed', {'name': 'sash closed'}], ['eq', 'fan.state', 'off', {'name': 'fan off'}]],
     'l1': 'chemlab call {0} fan.set --state off\nchemlab call {0} sash.move --direction down --hold_s 8\nchemlab wait 200\nchemlab call {0} uv.toggle'.format(AC),
     'keys': ['press fan_button', 'press down_button --hold 8.0', 'wait 200', 'press uv_button']},
    # ---------------------------------------------------------------- Frontier Acela + Sentinel XL (datasheet__sentinel_xl_fume_hood_monitor, brochure)
    # ---------------------------------------------------------------- FlavourSpec25 (operating_manual__flavourspec25_user_manual_4_80)
    {'id': 'flavourspec_cleaning_1h', 'inst': FS, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__flavourspec25_user_manual_4_80 p.81, p.83-84, p.202-203 (System > Modes, set the cleaning duration, Start)',
     'instruction': 'Start the cleaning mode of the FlavourSpec25 GC-IMS (gas_flavourspec25gc) for 1 hour.',
     'goal': [['eq', 'device.mode/mode', 'cleaning', {'name': 'cleaning mode running'}], ['le', 'device.mode/remaining_s', 3600.0, {'name': 'duration 1 h (remaining at most 1 h)'}],
              ['ge', 'device.mode/remaining_s', 3000.0, {'name': 'duration 1 h (remaining more than 50 min)'}]],
     'l1': 'chemlab call %s mode.set --mode cleaning --hours 1' % FS,
     'keys': touches('screen', (503, 16), (56, 232), (126, 157), (560, 270), (560, 270), (80, 390), (560, 450), (557, 156))},
    {'id': 'flavourspec_gc_gas_air', 'inst': FS, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__flavourspec25_user_manual_4_80 p.120-121 (System > Settings > EPC settings, Edit, select the EPC, gas type, Apply)',
     'instruction': 'Set the gas type of the GC carrier-gas EPC of the FlavourSpec25 GC-IMS (gas_flavourspec25gc) to air.',
     'goal': [['eq', 'device.settings/epc.gc_gas', 'air', {'name': 'GC carrier gas type air'}]],
     'l1': 'chemlab call %s settings.configure --settings \'{"epc.gc_gas": "air"}\'' % FS,
     'keys': touches('screen', (503, 16), (56, 144), (574, 432), (574, 432), (268, 343), (320, 215), (320, 255), (320, 253), (320, 141), (429, 303))},
]
