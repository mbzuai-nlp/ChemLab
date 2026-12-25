"""Panel ladder tasks, batch 17: Lake Shore MeasureReady M91, Linari RT Advanced, Malvern Panalytical LeNeo.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
M9 = 'lakeshore_measurereadym91'
LI = 'linari_rtadvanced'
LN = 'malvern_leneo'


def touches(display, *xy):
    return ['touch %s %d %d' % (display, x, y) for x, y in xy]


M91_STATIC_IP = [(724, 22), (400, 123), (400, 122), (400, 122), (400, 150), (400, 78), (46, 70), (400, 261), (46, 110), (700, 330), (100, 390), (500, 270), (300, 390), (133, 450), (100, 390), (500, 330), (300, 270), (133, 450), (100, 390), (133, 450), (300, 330), (400, 450), (666, 450), (46, 150), (700, 330), (100, 390), (500, 270), (300, 390), (133, 450), (100, 390), (500, 330), (300, 270), (133, 450), (100, 390), (133, 450), (100, 390), (666, 450), (46, 190), (700, 330), (300, 390), (300, 330), (300, 330), (133, 450), (300, 390), (300, 330), (300, 330), (133, 450), (300, 390), (300, 330), (300, 330), (133, 450), (400, 450), (666, 450), (46, 230), (700, 330), (300, 270), (133, 450), (300, 270), (133, 450), (300, 270), (133, 450), (300, 270), (666, 450)]

TASKS = [
    # ---------------------------------------------------------------- M91 FastHall (operating_manual__m91_fasthall_users_manual)
    # ---------------------------------------------------------------- RT Advanced (menu survey: vendor tablet UI)
    # ---------------------------------------------------------------- LeNeo (datasheet; menu from the vendor brochure)
    {'id': 'leneo_preheat_timer', 'inst': LN, 'kind': 'set a program', 'tier': 2,
     'evidence': 'menu survey malvern_leneo (Settings: supervisor login, Timers: preheat timer, start delay, preheat temperature, heat shut-off)',
     'instruction': 'On the LeNeo fusion instrument (malvern_leneo), log in as supervisor (password 0000) and set the timers: preheat on, starting in '
                    '1 min, preheat temperature 300 °C, heat shut-off after 2 min; save.',
     'goal': [['near', 'timers.shutoff_after_s', 120.0, 0.01, {'name': 'heat shut-off after 2 min'}], ['near', 'timers.preheat_temperature_k', 573.15, 0.01, {'name': 'preheat 300 °C'}],
              ['ne', 'timers.preheat_at_s', None, {'name': 'preheat timer on'}]],
     'l1': 'chemlab call %s access.unlock --password 0000\nchemlab call %s timers.configure --preheat_delay_s 60 --preheat_temperature_K 573.15 '
           '--shutoff_after_s 120' % (LN, LN),
     'keys': touches('touchscreen', (729, 26), (400, 134), (400, 234), (31, 444), (691, 300), (691, 300), (691, 300), (691, 300), (766, 444), (547, 290),
                     (400, 82), (16, 116), (400, 258), (16, 156), (100, 390), (700, 450), (16, 196), (500, 390), (300, 450), (300, 450), (700, 450),
                     (16, 236), (300, 390), (700, 450), (600, 448), (476, 26))},
    {'id': 'leneo_close_door', 'inst': LN, 'kind': 'switch a mode', 'tier': 1,
     'evidence': 'datasheet LeNeo (door locks for the cycle; the touch screen has a Close door button)',
     'instruction': 'Close the door of the LeNeo fusion instrument (malvern_leneo) from its touch screen.',
     'goal': [['false', 'door.open_target', {'name': 'door closing / closed'}]],
     'l1': 'chemlab call %s door.set_open --open false' % LN,
     'keys': ['touch touchscreen 111 448']},
]
