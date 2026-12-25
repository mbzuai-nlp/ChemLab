"""Panel ladder tasks, batch 18: Metrohm 899 Coulometer, 909 UV Digester, 914 pH/DO/Conductometer.
Manual pages as in the menu survey (references/manuals/<id>/).  Format: panel_ladder.py."""
M899 = 'metrohm_899'
M909 = 'metrohm_909uv'
M914 = 'metrohm_914'

TASKS = [
    # ---------------------------------------------------------------- 899 Coulometer (operating_manual__899_coulometer_manual)
    {'id': 'kfc899_template_blank', 'inst': M899, 'kind': 'set a program', 'tier': 2,
     'evidence': 'operating_manual__899_coulometer_manual p.50-51 (main dialog: Method, OK; function bar New, OK; select KFC-Blank, OK)',
     'instruction': 'Load the method template "KFC-Blank" on the Metrohm 899 Coulometer (metrohm_899).',
     'goal': [['eq', 'device.method/template', 'KFC-Blank', {'name': 'KFC-Blank template loaded'}]],
     'l1': 'chemlab call %s method.load_template --template KFC-Blank' % M899,
     'keys': ['press back', 'press down', 'press ok', 'press right', 'press ok', 'press down', 'press ok']},
    {'id': 'kfc899_sample_table_on', 'inst': M899, 'kind': 'switch a mode', 'tier': 2,
     'evidence': 'operating_manual__899_coulometer_manual p.56 (Menu > Control > Sample table, OK; select on, OK; BACK)',
     'instruction': 'Activate the sample table of the Metrohm 899 Coulometer (metrohm_899).',
     'goal': [['true', 'device.settings/control.sample_table', {'name': 'sample table on'}]],
     'l1': 'chemlab call %s settings.configure --settings \'{"control.sample_table": true}\'' % M899,
     'keys': ['press back', 'press ok', 'press down', 'press down', 'press down', 'press down', 'press ok', 'press ok', 'press up', 'press ok', 'press back']},
    # ---------------------------------------------------------------- 909 UV Digester (operating_manual__909_uv_digester_manual)
    # ---------------------------------------------------------------- 914 pH/DO/Conductometer (operating_manual__914_ph_do_conductometer_manual)
    {'id': 'meter914_buffer_nist', 'inst': M914, 'kind': 'set a value', 'tier': 2,
     'evidence': 'operating_manual__914_ph_do_conductometer_manual p.43-44, p.55 (Menu > Parameters pH/U/T > Calibration param. > Buffer type: NIST)',
     'instruction': 'Change the pH calibration buffer type of the Metrohm 914 meter (metrohm_914) to NIST.',
     'goal': [['eq', 'device.parameters/ph/buffer_type', 'NIST', {'name': 'buffer type NIST'}]],
     'l1': 'chemlab call %s parameters.configure --channel ph --parameters \'{"buffer_type": "NIST"}\'' % M914,
     'keys': ['press ok', 'press ok', 'press down', 'press ok', 'press down', 'press down', 'press down', 'press ok', 'press down', 'press ok',
              'press back', 'press back', 'press back']},
    {'id': 'meter914_save_value', 'inst': M914, 'kind': 'store a reading', 'tier': 1,
     'evidence': 'operating_manual__914_ph_do_conductometer_manual p.43, p.74 (select the Print/save button with the arrows and press OK)',
     'instruction': 'Save the current pH measurement of the Metrohm 914 meter (metrohm_914) in its measured-value memory.',
     'goal': [['len_ge', 'device.values', 1, {'name': 'a measured value is saved'}]],
     'l1': 'chemlab call %s measured_values.record --channels selected' % M914,
     'keys': ['press down', 'press ok']},
]
