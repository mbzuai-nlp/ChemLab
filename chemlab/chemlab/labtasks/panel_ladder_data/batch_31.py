"""Panel ladder tasks, batch 31: VACUUBRAND PC 3001 VARIO select, VELP UDK 159, VICI EUTA-2SD6MWE.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
VB = 'vacuubrand_pc3001_vario_select'
UDK = 'velp_udk159'
VICI = 'vici_euta_2sd6mwe'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


# UDK numeric keypad (overlay at y 344-688, keys 120x86): C clears the entry, OK confirms
_UK = {'7': (60, 387), '8': (180, 387), '9': (300, 387), '4': (60, 473), '5': (180, 473), '6': (300, 473), '1': (60, 559), '2': (180, 559),
       '3': (300, 559), '0': (180, 645), '.': (300, 645)}


def _udk_type(text):
    return touches('screen', (420, 473), *[_UK[ch] for ch in text]) + touches('screen', (420, 645))


TASKS = [
    # ---------------------------------------------------------------- PC 3001 VARIO select (operating_manual__vacuu_select_controller_v1_13)
    {'id': 'vacuubrand_control_50mbar', 'inst': VB, 'kind': 'start a run', 'tier': 2,
     'evidence': 'operating_manual__vacuu_select_controller_v1_13 p.54-55 (tap the digital pressure value, type the value in the pop-up, '
                 'confirm) and p.53 (tap Start)',
     'instruction': 'On the VACUUBRAND PC 3001 VARIO select pumping unit (vacuubrand_pc3001_vario_select), set the pressure set-point of '
                    'the "Vacuum control" application to 50 mbar and start it.',
     'goal': [['near', 'app.library/6/steps/0/params/setpoint_pa', 5000.0, 0.5, {'name': 'set-point 50 mbar'}],
              ['true', 'app.run/running', {'name': 'application running'}], ['eq', 'app.run/app_id', 6, {'name': 'Vacuum control'}]],
     'l1': 'chemlab call {0} app.set_setpoint --pressure_pa 5000\nchemlab call {0} app.start'.format(VB),
     'keys': touches('screen', (240, 215), (420, 485), (420, 485), (420, 485), (180, 575), (180, 755), (420, 755), (60, 758))},
    {'id': 'vacuubrand_vent_atmosphere', 'inst': VB, 'kind': 'switch a mode', 'tier': 1,
     'evidence': 'operating_manual__vacuu_select_controller_v1_13 p.56, p.51 (hold VENT about 3 s to vent to atmosphere; the pump stops)',
     'instruction': 'Vacuum control is running on the VACUUBRAND PC 3001 VARIO select (vacuubrand_pc3001_vario_select). Vent the system '
                    'to atmosphere.',
     'world': [{'agent_call': 'app.start'}, {'advance': 60}],
     'goal': [['eq', 'vent.state/mode', 'atmosphere', {'name': 'venting to atmosphere'}], ['false', 'vacuum.running', {'name': 'pump stopped'}]],
     'l1': 'chemlab call %s vent.control --action atmosphere' % VB,
     'keys': ['touch screen 300 758 --hold 3.0']},
    # ---------------------------------------------------------------- VELP UDK 159 (other__udk_series_how_to_connect_velp_ermes)
    # ---------------------------------------------------------------- VICI EUTA-2SD6MWE (operating_manual__universal_electric_actuator_rev1_20)
    {'id': 'vici_baud_19200', 'inst': VICI, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__universal_electric_actuator_rev1_20 p.27 (hold HOME/SETUP 5 s, 2. Interface Setup, RS232, Set Baudrate, '
                 'scroll to the rate, HOME/SETUP)',
     'instruction': 'Set the RS-232 baud rate of the VICI universal electric actuator (vici_euta_2sd6mwe) to 19200.',
     'goal': [['eq', 'interface.baud_rate', 19200, {'name': 'baud 19200'}]],
     'l1': 'chemlab call %s interface.configure --key baud_rate --value 19200' % VICI,
     'keys': ['press home --hold 5.0', 'press down', 'press home', 'press home', 'press home', 'press down', 'press down', 'press home']},
    {'id': 'vici_clockwise', 'inst': VICI, 'kind': 'switch a mode', 'tier': 2,
     'evidence': 'operating_manual__universal_electric_actuator_rev1_20 p.26 (setup, Multiposition Menu, DOWN to Move Direction, HOME/SETUP, '
                 'DOWN to Clockwise, HOME/SETUP)',
     'instruction': 'Set the move direction of the VICI universal electric actuator (vici_euta_2sd6mwe) to clockwise.',
     'goal': [['eq', 'actuator.direction', 'clockwise', {'name': 'clockwise'}]],
     'l1': 'chemlab call %s actuator.configure --key direction --value clockwise' % VICI,
     'keys': ['press home --hold 5.0', 'press home', 'press down', 'press home', 'press down', 'press home', 'press down', 'press home']},
]
