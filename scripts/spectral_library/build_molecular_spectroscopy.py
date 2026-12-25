"""Molecular-spectroscopy modalities of the shared spectral library (2026-10-28).

The chemlab material world (chemlab/chemlab/world/bridges_spectroscopy.py) turns what is in a cuvette, tube or on a slide into the
input of the instruments' runtimes.  The instruments' own libraries hold biological or mineral references (FLS1000: bio dyes; J-1500:
proteins; NRS-5500: minerals; ESR5000: spin adducts), so the lab's chemistry reagents needed cited records.  This script writes,
next to the other spectral_library files (assets/reactions/spectral_library/):

  fluorescence.json        world substance -> PhotochemCAD absorption/emission record of the FP-8350 library (pcad_*), its solvent,
                           quantum yield, fluorophores per formula unit and the fluorescence lifetime of IUPAC lifetime standards
                           (Boens et al., Anal. Chem. 2007, 79, 2137-2149, Table 1; open access PMC6816264)
  cd_small_molecules.json  CD of camphor-10-sulfonate (the CD scale standard): the manufacturer's spectrum of 0.06 % (w/v) ammonium
                           d-10-camphorsulfonate in a 10 mm cell (JASCO J-1100/1500 Hardware/Function Manual 0302-3800H, 4.3 'CD Scale
                           Check and Adjustment', manual p.34 = PDF p.47, Figure 4.7 and the text '190.4 +/- 2 mdeg (291.0 nm)'),
                           digitised from the vector graphics of the figure (2001 points, 250-350 nm) and turned into delta-epsilon
                           per mole of camphorsulfonate; the (1R)-(-) enantiomer is the mirror image (opposite sign)
  raman_solids.json        RRUFF 532 nm processed spectra of pharmaceutical solids (aspirin D120010, caffeine D120006, paracetamol
                           D120007, alpha-lactose monohydrate D120008, wheat starch D120009, magnesium stearate D120003), from the
                           cached RRUFF bulk file the NRS-5500 asset already uses (same transform as its library)
  esr_radicals.json        TEMPO isotropic 14N hyperfine coupling per solvent (Shenderovich, Molecules 2024, 29, 5032, Tables 2-3,
                           CC BY; PMC11548018), g from the Tempone tensor (Snipes et al., Biophys. J. 1974, 14, 20; PMC1334484) as a
                           stated assumption, linewidth / saturation as stated assumptions
  td_nmr_relaxation.json   1H T1/T2 at 20 MHz (0.47 T) of the lab's proton pools for the minispec mq20: water (oxygen-free, Simpson &
                           Carr, Phys. Rev. 1958, 111, 1201, Table I, 0-50 C; T2 = T1 in the extreme-narrowing limit, stated) and extra
                           virgin olive oil (Okay, Food Anal. Methods 2023, doi:10.1007/s12161-023-02520-6: minispec mq20, 25 C means
                           and the 22-38 C slopes of its Table 3), with the hydrogen mass fraction of each (signal per gram)

Every value carries its source and an evidence tag (measured_literature / manufacturer_figure_digitised / derived / assumption).
Run with the matterix python from Chemistry-Sim:  python scripts/spectral_library/build_molecular_spectroscopy.py
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'assets' / 'reactions' / 'spectral_library'
FP_LIB = ROOT / 'assets' / 'reactions' / 'jasco_fp8350_fluorescence_library' / 'templates.json'
J1500_MANUAL = ROOT / 'references' / 'manuals' / 'jasco_j1500' / 'operating_manual__j1100_1500_hardware_function_manual.pdf'
RRUFF_ZIP = ROOT / 'outputs' / 'expansion_batch04' / 't3_analytical' / 'jasco_nrs5500' / 'sources' / 'rruff_excellent_unoriented.zip'
BUILT = '2026-10-28'
BOENS = {'citation': 'Boens N, Qin W, Basaric N, Hofkens J, Ameloot M, Pouget J, Lefevre J-P, Valeur B, Gratton E, vandeVen M, Silva ND, '
                     'Engelborghs Y, Willaert K, Sillen A, Rumbles G, Phillips D, Visser AJWG, van Hoek A, Lakowicz JR, Malak H, Gryczynski I, '
                     'Szabo AG, Krajcarski DT, Tamai N, Miura A. Fluorescence Lifetime Standards for Time and Frequency Domain Fluorescence '
                     'Spectroscopy. Anal. Chem. 2007, 79, 2137-2149',
         'doi': '10.1021/ac062160k', 'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC6816264/',
         'locator': 'Table 1 (mean lifetimes of the lifetime reference dyes at 20 degC; footnote a: all solutions deoxygenated by '
                    'freeze-pump-thaw or N2/Ar bubbling); text: quinine sulfate not recommended (dual-exponential decay)'}
PCAD = {'citation': 'PhotochemCAD 2.1a spectra (Du H, Fuh RA, Li J, Corkan LA, Lindsey JS, Photochem. Photobiol. 1998, 68, 141; Dixon JM, '
                    'Taniguchi M, Lindsey JS, Photochem. Photobiol. 2005, 81, 212) via the OMLC mirror (S. Prahl), as stored in the FP-8350 '
                    'library',
        'url': 'https://omlc.org/spectra/PhotochemCAD/'}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name: str, obj) -> None:
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


# ================================================================================================ fluorescence
def fluorescence():
    lib = {r['substance_id']: r for r in json.loads(FP_LIB.read_text(encoding='utf-8'))['templates']}

    def life(solvent, ns, sd):
        return {'solvent': solvent, 'lifetime_s': ns * 1e-9, 'sd_s': sd * 1e-9, 'temperature_k': 293.15, 'deoxygenated': True,
                'source': BOENS['citation'], 'url': BOENS['url'], 'locator': BOENS['locator'], 'evidence': 'measured_literature'}
    rows = {
        # world id: (pcad id, fluorophores per formula unit, lifetimes, note)
        'quinine_sulfate_dihydrate': ('pcad_080', 2, [],
                                      'the fluorophore is the quinine dication in dilute sulfuric acid; the record\'s molar absorption '
                                      '(5632 M-1 cm-1 at 347.5 nm) is per mole of quinine, so one formula unit (C20H24N2O2)2.H2SO4.2H2O '
                                      'counts twice; no single lifetime: Boens et al. 2007 exclude quinine sulfate (dual-exponential decay)'),
        'anthracene': ('pcad_022', 1, [life('cyclohexane', 5.3, 0.1), life('methanol', 5.1, 0.3)], ''),
        'diphenylanthracene': ('pcad_021', 1, [life('cyclohexane', 7.5, 0.4), life('methanol', 8.7, 0.5)], ''),
        'diphenyloxazole': ('pcad_020', 1, [life('cyclohexane', 1.36, 0.04), life('methanol', 1.65, 0.05)], 'PPO'),
        'popop': ('pcad_077', 1, [life('cyclohexane', 1.12, 0.04)], ''),
        'p_terphenyl': ('pcad_003', 1, [life('cyclohexane', 0.98, 0.03), life('methanol', 1.17, 0.08)], ''),
        'naphthalene': ('pcad_001', 1, [], 'no lifetime standard value in Boens et al. 2007'),
        'biphenyl': ('pcad_043', 1, [], 'no lifetime standard value in Boens et al. 2007'),
        'toluene': ('pcad_090', 1, [], 'no lifetime standard value in Boens et al. 2007'),
        'phenol': ('pcad_072', 1, [], 'no lifetime standard value in Boens et al. 2007'),
    }
    # the PhotochemCAD solvent name -> the world's solvent condition (what the liquid must be for the record to apply)
    solvent_rule = {
        '0.05 M H2SO4': {'kind': 'aqueous_acid', 'solvent': 'water', 'acid': 'sulfuric_acid', 'acid_mol_per_L': [0.005, 0.5],
                         'note': 'dilute aqueous sulfuric acid: the record\'s 0.05 M; assumption: 0.005-0.5 M keeps quinine as the '
                                 'fluorescing dication (pKa of the quinoline N about 4.1, the solution pH < 2.3)'},
        'cyclohexane': {'kind': 'solvent', 'solvent': 'cyclohexane'},
        'hexane': {'kind': 'solvent', 'solvent': 'hexane'},
        'ethanol': {'kind': 'solvent', 'solvent': 'ethanol'},
        'methanol': {'kind': 'solvent', 'solvent': 'methanol'},
    }
    recs = {}
    for sid, (pid, n_fl, lifetimes, note) in rows.items():
        r = lib[pid]
        cond = r['conditions']
        recs[sid] = {
            'pcad_id': pid, 'name': r['name'], 'fluorophores_per_formula_unit': n_fl,
            'source_solvent': cond['solvent'], 'solvent_rule': solvent_rule.get(cond['solvent']),
            'quantum_yield': r['quantum_yield'], 'quantum_yield_reference': cond.get('quantum_yield_reference'),
            'epsilon_max_m2_mol': max(r['epsilon_m2_mol']),
            'abs_range_m': [min(r['abs_wavelength_m']), max(r['abs_wavelength_m'])],
            'emission_peak_m': r['derived']['emission_peak_m'], 'em_range_m': [min(r['em_wavelength_m']), max(r['em_wavelength_m'])],
            'lifetimes': lifetimes, 'note': note, 'source': PCAD['citation'] + '; record ' + r['source'],
            'evidence': 'measured_literature (spectra, quantum yield: PhotochemCAD); lifetimes: Boens et al. 2007 Table 1',
        }
    return {'schema_version': '1.0.0', 'built': BUILT, 'modality': 'fluorescence',
            'spectra_library': str(FP_LIB.relative_to(ROOT)), 'spectra_library_sha256': sha(FP_LIB),
            'conventions': {'epsilon': 'm2/mol (M-1 cm-1 x 0.1), per mole of fluorophore', 'lifetime': 's, deoxygenated solutions at 20 degC',
                            'fluorophores_per_formula_unit': 'moles of the PhotochemCAD species per mole of the world substance'},
            'sources': {'photochemcad': PCAD, 'boens2007': BOENS},
            'limitations': ['Lifetimes are for deoxygenated solutions (Boens et al. footnote a); air-saturated solutions decay faster '
                            '(oxygen quenching is not modelled by the world: stated).',
                            'One record per substance and solvent; no solvatochromism or temperature dependence beyond the records.',
                            'PhotochemCAD spectra were not measured on the FP-8350; their own bandwidth is retained.'],
            'substances': recs}


# ================================================================================================ CD: camphor-10-sulfonate
CSA_PAGE = 47                 # PDF page of the manual's 4.3 (printed page 34)
CSA_AXES = {'x0': 89.2, 'x1': 372.7, 'y0': 24.426, 'y1': 279.576, 'nm0': 250.0, 'nm1': 350.0, 'mdeg0': 0.0, 'mdeg1': 200.0}
ACS_PERCENT_WV = 0.06         # g per 100 mL (manual: 0.06 % (w/v) aqueous solution of ammonium d-10-camphor sulfonate)
ACS_MW = 249.33               # g/mol ammonium camphor-10-sulfonate C10H19NO4S (camphorsulfonate C10H15O4S- 231.29 + NH4+ 18.04)
PATH_CM = 1.0                 # 10 mm cell (manual)
DEG_PER_DELTA_EPS = 32.98     # theta (deg) = 32.98 x delta-epsilon (M-1 cm-1) x c (M) x l (cm) (ellipticity <-> CD conversion)
EPS285_M_CM = 0.1486 / (1.0 / 232.30)   # 0.1486 A for 1 mg/mL (1 g/L / 232.30 g/mol) CSA in 1 cm (accepted value) -> M-1 cm-1


def _trace_curve():
    """The 2001-point stroke path of Figure 4.7 in the manual's own coordinates (mutool trace)."""
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / 'trace.xml'
        with out.open('w') as f:
            subprocess.run(['mutool', 'trace', str(J1500_MANUAL), str(CSA_PAGE)], stdout=f, stderr=subprocess.DEVNULL, check=True)
        t = out.read_text(errors='replace')
    blocks = re.findall(r'<(stroke_path)([^>]*)>(.*?)</\1>', t, re.S)
    curve = [b for _, _, b in blocks if b.count('lineto') > 1000]
    assert len(curve) == 1, 'figure 4.7 curve not found'
    pts = np.array([(float(x), float(y)) for _, x, y in re.findall(r'<(moveto|lineto)[^/]*?x="([-\d.]+)" y="([-\d.]+)"', curve[0])])
    # axes check: the frame rectangle of the plot is (89.2, 24.426)-(372.7, 279.576) in the same path coordinates
    frame = [b for _, _, b in blocks if b.count('lineto') == 3 and 'x="89.2" y="24.426"' in b and 'x="372.7" y="279.576"' in b]
    assert frame, 'figure 4.7 frame not found'
    return pts


def cd_small_molecules():
    a = CSA_AXES
    pts = _trace_curve()
    nm = a['nm0'] + (pts[:, 0] - a['x0']) / (a['x1'] - a['x0']) * (a['nm1'] - a['nm0'])
    md = a['mdeg0'] + (pts[:, 1] - a['y0']) / (a['y1'] - a['y0']) * (a['mdeg1'] - a['mdeg0'])
    o = np.argsort(nm)
    nm, md = nm[o], md[o]
    grid = np.round(np.arange(250.0, 350.0001, 0.5), 3)
    mdg = np.interp(grid, nm, md)
    c_M = ACS_PERCENT_WV * 10.0 / ACS_MW                     # g/L / g/mol
    de = mdg / 1000.0 / (DEG_PER_DELTA_EPS * c_M * PATH_CM)  # M-1 cm-1
    de = np.where(np.abs(de) < 1e-6, 0.0, de)
    i = int(np.argmax(md))
    peak = {'wavelength_nm': round(float(nm[i]), 2), 'theta_mdeg': round(float(md[i]), 2),
            'delta_epsilon_M_cm': round(float(md[i]) / 1000.0 / (DEG_PER_DELTA_EPS * c_M * PATH_CM), 4)}
    half = md[i] / 2
    above = nm[md >= half]
    # absorption (mean epsilon) of the n-pi* band: the accepted 285 nm value; band shape = the CD band shape (assumption)
    shape = mdg / mdg.max()
    k285 = float(np.interp(285.0, grid, shape))
    eps = EPS285_M_CM * shape / k285
    rec_s = {
        'world_substances': ['camphorsulfonic_acid_1s'], 'species': 'camphor-10-sulfonate anion, (1S)-(+) (from d-10-camphorsulfonic acid '
                                                                     'or its ammonium salt)',
        'sign': 1, 'solvent': 'water', 'wavelength_m': [round(w * 1e-9, 13) for w in grid.tolist()],
        'delta_epsilon_m2_mol': [round(v * 0.1, 7) for v in de.tolist()], 'mean_epsilon_m2_mol': [round(v * 0.1, 6) for v in eps.tolist()],
        'peak': peak, 'fwhm_nm': round(float(above.max() - above.min()), 2), 'reference_temperature_k': None,
        'source': 'JASCO J-1100/1500 Hardware/Function Manual (document 0302-3800H; references/manuals/jasco_j1500, not included), '
                  '4.3 CD Scale Check and Adjustment, manual p.34 (PDF p.47): Note2 "Use a 0.06% (w/v) aqueous solution of ammonium d-10-camphor '
                  'sulfonate (10 mm cell)", step (5) "190.4+/-2 mdeg (291.0 nm)", Figure 4.7 "CD spectrum of 0.06% ammonium d-10-camphor '
                  'sulfonate" (250-350 nm, 0-200 mdeg)',
        'evidence': 'manufacturer_figure_digitised: the figure is vector graphics (2001-point stroke path, extracted with mutool trace); '
                    'axes from the plot frame (250/350 nm, 0/200 mdeg ticks); peak of the digitised curve %.2f mdeg at %.2f nm vs the text '
                    '190.4 +/- 2 mdeg at 291.0 nm' % (peak['theta_mdeg'], peak['wavelength_nm']),
        'conversion': 'delta_epsilon (M-1 cm-1) = theta (deg) / (32.98 x c (M) x l (cm)); c = 0.6 g/L / 249.33 g/mol = %.5g M (ammonium '
                      'camphor-10-sulfonate C10H19NO4S); l = 1 cm; SI m2/mol = M-1 cm-1 x 0.1. In water the acid and its ammonium salt are '
                      'the same fully dissociated anion (sulfonic acid), so delta-epsilon is per mole of camphorsulfonate.' % c_M,
        'mean_epsilon_source': 'epsilon(285 nm) = %.2f M-1 cm-1 from the accepted absorbance of 1 mg/mL camphor-10-sulfonic acid at 285 nm, '
                               '0.1486 (1 cm), as quoted in US patent 7808641 (interactive variable pathlength device) - the value that '
                               'Miles, Wien & Wallace, Anal. Biochem. 2004, 335, 338 (doi 10.1016/j.ab.2004.08.035) redetermined; '
                               'ASSUMPTION: the absorption band has the shape of the CD band (one n-pi* transition), scaled to that '
                               'value at 285 nm; used only for the instrument\'s absorbance / HT channel' % EPS285_M_CM,
    }
    rec_r = dict(rec_s, world_substances=['camphorsulfonic_acid_1r'],
                 species='camphor-10-sulfonate anion, (1R)-(-) (from l-10-camphorsulfonic acid)', sign=-1,
                 delta_epsilon_m2_mol=[-v for v in rec_s['delta_epsilon_m2_mol']],
                 peak=dict(peak, theta_mdeg=-peak['theta_mdeg'], delta_epsilon_M_cm=-peak['delta_epsilon_M_cm']),
                 evidence='derived: mirror image of the (1S) record (enantiomers have CD spectra of equal magnitude and opposite sign); '
                          + rec_s['evidence'])
    return {'schema_version': '1.0.0', 'built': BUILT, 'modality': 'circular_dichroism',
            'conventions': {'delta_epsilon': 'm2/mol per mole of the chiral species (epsilon_L - epsilon_R)', 'wavelength': 'm, 0.5 nm grid',
                            'theta_conversion': 'theta(deg) = 32.98 x delta-epsilon(M-1 cm-1) x c(M) x l(cm)'},
            'limitations': ['One band (the n-pi* transition, 250-350 nm); the 192.5 nm band of camphorsulfonate is not in the figure and not '
                            'modelled.', 'The temperature of the manufacturer measurement is not stated (room temperature assumed).',
                            'Mean absorption band shape is an assumption (see mean_epsilon_source).'],
            'records': {'camphorsulfonate_1s': rec_s, 'camphorsulfonate_1r': rec_r},
            'source_files': {'manual_pdf_sha256': sha(J1500_MANUAL), 'manual_pdf_page': CSA_PAGE}}


# ================================================================================================ Raman: pharmaceutical solids (RRUFF)
RAMAN = {   # world substance (or reference-only id) -> RRUFF member prefix (532 nm, processed)
    'aspirin': 'Aspirin__D120010__Raman__532',
    'caffeine': 'Caffeine__D120006__Raman__532',
    'paracetamol': 'Paracetamol__D120007__Raman__532',
    'alpha_lactose_monohydrate': 'Alpha-Dlactosemonohydrate__D120008__Raman__532',
    'wheat_starch': 'Wheatstarch__D120009__Raman__532',
    'magnesium_stearate': 'Magnesiumstearate__D120003__Raman__532',
}


def _parse_rruff(b: bytes):
    meta, data = {}, []
    for line in b.decode('utf-8-sig').splitlines():
        if line.startswith('##') and '=' in line:
            k, v = line[2:].split('=', 1)
            meta[k] = v
        elif ',' in line:
            try:
                row = [float(v) for v in line.split(',')]
            except ValueError:
                continue
            if len(row) == 2:
                data.append(row)
    a = np.asarray(data, dtype=float)
    assert a.ndim == 2 and a.shape[1] == 2 and len(a) > 100 and np.isfinite(a).all() and np.all(np.diff(a[:, 0]) > 0)
    assert meta.get('RAMAN WAVELENGTH') == '532'
    return meta, a


def raman_solids():
    z = zipfile.ZipFile(RRUFF_ZIP)
    names = z.namelist()
    recs = {}
    for sid, prefix in RAMAN.items():
        cands = sorted(n for n in names if n.startswith(prefix) and 'Raman_Data_Processed' in n)
        # the member with the widest coverage (the RRUFF sample holds one 532 nm processed file per spectral window)
        best = None
        for n in cands:
            m, a = _parse_rruff(z.read(n))
            if best is None or a[-1, 0] - a[0, 0] > best[2][-1, 0] - best[2][0, 0]:
                best = (n, m, a)
        n, m, a = best
        y = np.maximum(a[:, 1], 0.0)
        y = y / y.max()
        from scipy.signal import find_peaks
        p, _ = find_peaks(y, prominence=0.08)
        top = sorted(p, key=lambda k: -y[k])[:10]
        recs[sid] = {
            'substance_id': 'rruff_' + m['RRUFFID'].lower(), 'world_substance': sid if sid in ('aspirin', 'caffeine', 'paracetamol') else None,
            'name': m['NAMES'], 'phase': 'solid_organic', 'excitation_wavelength_m': 532e-9,
            'raman_shift_m_inv': (a[:, 0] * 100).tolist(), 'normalized_shape': [round(v, 6) for v in y.tolist()],
            'coverage_m_inv': [float(a[0, 0] * 100), float(a[-1, 0] * 100)],
            'strongest_bands_cm_inv': sorted(int(round(a[k, 0])) for k in top),
            'source': {'provider': 'RRUFF', 'sample_id': m['RRUFFID'], 'sample_url': m.get('URL'), 'zip': str(RRUFF_ZIP.relative_to(ROOT)),
                       'zip_member': n, 'member_sha256': hashlib.sha256(z.read(n)).hexdigest(),
                       'headers': {k: m[k] for k in m if k in ('NAMES', 'RRUFFID', 'LOCALITY', 'SOURCE', 'DESCRIPTION', 'STATUS', 'OWNER')},
                       'citation': 'Lafuente B, Downs RT, Yang H, Stone N (2015), The power of databases: the RRUFF project, Highlights in '
                                   'Mineralogical Crystallography, 1-30; sample contributor David Blake'},
            'evidence': 'measured_reference_spectrum (RRUFF processed, 532 nm); shape = max(processed, 0) / max (the NRS-5500 library\'s '
                        'transform)',
            'limitations': ['coverage %.0f-%.0f cm-1 only (the carbonyl / C=C region above 1303 cm-1 is not in the RRUFF file)'
                            % (a[0, 0], a[-1, 0]), 'RRUFF status: "The identification of this mineral is not yet confirmed" (organic '
                                                      'reference samples)', 'relative scattering strength between substances unknown'],
        }
    return {'schema_version': '1.0.0', 'built': BUILT, 'modality': 'raman_solids', 'zip_sha256': sha(RRUFF_ZIP),
            'conventions': {'raman_shift': 'm-1 (cm-1 x 100)', 'normalized_shape': 'processed counts clipped at 0 and divided by the maximum'},
            'missing': {'salicylic_acid': 'no open measured Raman spectrum found (RRUFF D-series, Raman Open Database, Flanagan & Glavin '
                                          '2025 Sci. Data API set checked 2026-10-28); SDBS holds one but forbids bulk retrieval'},
            'records': recs}


# ================================================================================================ ESR: TEMPO
SHENDEROVICH = {'citation': 'Shenderovich IG. Keep Your TEMPO Up: Nitroxide Radicals as Sensors of Intermolecular Interactions. Molecules '
                            '2024, 29, 5032 (CC BY 4.0)', 'doi': '10.3390/molecules29215032',
                'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC11548018/'}


def esr_radicals():
    def a(solvent, mT, ref, table):
        return {'solvent': solvent, 'a_iso_t': mT * 1e-3, 'source': SHENDEROVICH['citation'], 'url': SHENDEROVICH['url'],
                'locator': '%s, experimental Aiso(14N) %s mT (its reference [%s])' % (table, mT, ref), 'evidence': 'measured_literature'}
    rec = {
        'world_substances': ['tempo'], 'name': '(2,2,6,6-tetramethylpiperidin-1-yl)oxyl (TEMPO)', 'spin': 0.5,
        'nuclei': ['14N'], 'nuclear_spins': [1.0], 'equivalent_counts': [1],
        'hyperfine_by_solvent': {
            'toluene': a('toluene', 1.551, 52, 'Table 2 (aprotic solvents)'), 'benzene': a('benzene', 1.554, 76, 'Table 2'),
            'cyclohexane': a('cyclohexane', 1.540, 70, 'Table 2'), 'hexane': a('hexane', 1.520, 70, 'Table 2'),
            'dichloromethane': a('dichloromethane', 1.587, 78, 'Table 2'), 'tetrahydrofuran': a('tetrahydrofuran', 1.557, 77, 'Table 2'),
            'ethanol': a('ethanol', 1.632, 77, 'Table 3 (protic solvents)'), 'methanol': a('methanol', 1.63, 74, 'Table 3'),
            'water': a('water', 1.769, 44, 'Table 3 (also 1.732 [75])')},
        'g_iso': 2.00587,
        'g_source': 'ASSUMPTION: isotropic average of the g tensor of Tempone (2,2,6,6-tetramethyl-4-piperidone-N-oxyl), g1 2.0094, g2 2.0061, '
                    'g3 2.0021 (Snipes W, Cupp J, Cohn G, Keith A. Biophys. J. 1974, 14, 20-32; PMC1334484): the closest piperidine '
                    'nitroxide with a cited tensor; the CC BY source above prints g = 2.0023 for its toluene spectrum (the free-electron '
                    'value), not used',
        'linewidth_pp_t': 1.5e-4,
        'linewidth_source': 'ASSUMPTION: 0.15 mT peak-to-peak for each 14N line (unresolved methyl-proton couplings); no cited value '
                            'found; spin counting by double integration does not depend on it',
        'saturation_power_w': 0.02,
        'saturation_source': 'ASSUMPTION: half-saturation microwave power 20 mW for a nitroxide in fluid solution at X band; measure well '
                             'below it (the ESR5000 range is 1 uW-100 mW, brochure T177515 p.8)',
        'evidence': 'measured_literature (a_iso); g, linewidth and saturation are stated assumptions',
    }
    return {'schema_version': '1.0.0', 'built': BUILT, 'modality': 'esr_isotropic_solution',
            'conventions': {'a_iso_t': 'T (mT x 1e-3)', 'linewidth_pp_t': 'T, first-derivative peak-to-peak'},
            'limitations': ['Concentration broadening and oxygen broadening are not modelled (Shenderovich: Aiso falls with radical '
                            'concentration; refs 35/70).', 'Isotropic fast-motion spectrum only.'],
            'records': {'tempo': rec}}


SIMPSON_CARR = {'citation': 'Simpson JH, Carr HY. Diffusion and Nuclear Spin Relaxation in Water. Phys. Rev. 1958, 111, 1201-1202',
                'doi': '10.1103/PhysRev.111.1201', 'locator': 'Table I (oxygen-free water), T1 column, 0-50 C in 5 C steps'}
OKAY = {'citation': 'Okay C. Classification of Edible Oils by using Time Domain NMR (TD-NMR) Technique and Microwave (MW) Dielectric '
                    'Spectroscopy. Food Anal. Methods 2023', 'doi': '10.1007/s12161-023-02520-6',
        'locator': 'Bruker minispec mq20 (19.95 MHz), CPMG echo time 500 us / 1500 echoes, IR 50 steps (Table 2); extra virgin olive oils: '
                   'mean T1 110.68 ms, T2 96.28 ms at 25 C (Results, Fig. 1c); slopes 3.40 ms/C (T1) and 3.80 ms/C (T2), 22-38 C in 4 C steps '
                   '(Table 3, Fig. 3)'}
WATER_T1_S = [(0, 1.59), (5, 1.88), (10, 2.20), (15, 2.55), (20, 2.95), (25, 3.37), (30, 3.82), (35, 4.30), (40, 4.76), (45, 5.27), (50, 5.77)]
ATOMIC = {'H': 1.008, 'C': 12.011, 'O': 15.999}            # IUPAC conventional atomic weights


def td_nmr_relaxation():
    hw = 2 * ATOMIC['H'] / (2 * ATOMIC['H'] + ATOMIC['O'])
    m_tri = 57 * ATOMIC['C'] + 104 * ATOMIC['H'] + 6 * ATOMIC['O']
    ho = 104 * ATOMIC['H'] / m_tri
    water = {'world_substances': ['water'], 'name': 'water (oxygen-free)', 'h_mass_fraction': round(hw, 6),
             'h_source': 'H2O, IUPAC conventional atomic weights',
             'r1_s_inv': [[round(273.15 + c, 2), round(1.0 / t1, 6)] for c, t1 in WATER_T1_S],
             'r2_s_inv': [[round(273.15 + c, 2), round(1.0 / t1, 6)] for c, t1 in WATER_T1_S],
             'source': SIMPSON_CARR, 'evidence': 'measured_literature (T1); T2 = T1 is a stated assumption',
             'notes': ['T2 = T1: pure water is in the extreme-narrowing limit at 20 MHz (rotational correlation time of a few ps, '
                       'omega0 tau_c << 1: Bloembergen, Purcell & Pound, Phys. Rev. 1948, 73, 679) - ASSUMPTION for a CPMG with short echo '
                       'spacing (no diffusion loss in field gradients).',
                       'Oxygen-free values: dissolved air shortens T1 of water (paramagnetic O2); not modelled.']}
    oil = {'world_substances': ['olive_oil'], 'name': 'extra virgin olive oil', 'h_mass_fraction': round(ho, 6),
           'h_source': 'triolein C57H104O6 as the model of the triacylglycerols (oleic acid 55-83 % of the fatty acids, Codex CXS 33-1981); '
                       'IUPAC conventional atomic weights',
           'r1_s_inv': [[round(273.15 + c, 2), round(1.0 / ((110.68 + 3.40 * (c - 25)) * 1e-3), 6)] for c in (22, 25, 26, 30, 34, 38)],
           'r2_s_inv': [[round(273.15 + c, 2), round(1.0 / ((96.28 + 3.80 * (c - 25)) * 1e-3), 6)] for c in (22, 25, 26, 30, 34, 38)],
           'source': OKAY, 'evidence': 'measured_literature (minispec mq20): 25 C means and linear slopes over 22-38 C',
           'notes': ['One exponential per oil (the paper reports mono-exponential T1/T2 means; its bi-exponential T21/T22 split of the '
                     'oil decay is not used).', 'Valid 22-38 C only (the measured range); the T(C) lines are evaluated at the measured '
                     'temperatures (+25 C).']}
    return {'schema_version': '1.0.0', 'built': BUILT, 'modality': 'td_nmr_relaxation', 'field_t': 0.47, 'frequency_hz': 20e6,
            'conventions': {'r1_s_inv / r2_s_inv': '[[T_K, rate s^-1], ...] interpolated linearly in T inside the table',
                            'h_mass_fraction': 'kg of hydrogen per kg of the substance (signal per gram)'},
            'limitations': ['Solids (T2 of tens of us) give no CPMG echo signal and are not listed.',
                            'Species without a record do not contribute (the bridge notes them as left out).'],
            'records': {'water': water, 'olive_oil': oil}}


def readme(fl, cd, ra, es, td=None):
    lines = ['# 分子光谱模态（2026-10-28）', '',
             '本目录新增五个文件，供 chemlab 物料世界的光谱桥接（world/bridges_spectroscopy.py）把容器里真实的物质交给仪器运行层。'
             '重建：`python scripts/spectral_library/build_molecular_spectroscopy.py`（matterix 环境）。', '',
             '| 文件 | 内容 | 来源 |', '|---|---|---|',
             '| fluorescence.json | %d 种物质 → FP-8350 库的 PhotochemCAD 吸收/发射记录、量子产率、每分子荧光团数、荧光寿命 | PhotochemCAD 2.1a；寿命 Boens 等 2007 表 1（PMC6816264） |' % len(fl['substances']),
             '| cd_small_molecules.json | 樟脑-10-磺酸根 (1S)/(1R) 的 CD（Δε，250–350 nm）| JASCO J-1100/1500 硬件手册 4.3 p.34 图 4.7（矢量图数字化，峰 %.1f mdeg @ %.2f nm）|' % (cd['records']['camphorsulfonate_1s']['peak']['theta_mdeg'], cd['records']['camphorsulfonate_1s']['peak']['wavelength_nm']),
             '| raman_solids.json | %d 种药用固体的 532 nm 拉曼谱（阿司匹林、咖啡因、对乙酰氨基酚及辅料）| RRUFF D 系列（与 NRS-5500 库同一批量文件）|' % len(ra['records']),
             '| esr_radicals.json | TEMPO 各溶剂的 14N 超精细常数 | Shenderovich 2024（CC BY，PMC11548018）表 2/3；g、线宽、饱和功率为写明的假设 |',
             '| td_nmr_relaxation.json | 20 MHz 下水与特级初榨橄榄油的 1H T1/T2（随温度）及氢质量分数（minispec mq20 油/水测定）| 水：Simpson & Carr 1958 表 I（除氧，0–50 °C；T2=T1 为写明的假设）；橄榄油：Okay 2023（minispec mq20，25 °C 均值与 22–38 °C 斜率）|', '',
             '说明：寿命为除氧溶液、20 °C 的值；水杨酸没有找到公开实测拉曼谱（缺项写在 raman_solids.json 的 missing）。', '']
    (OUT / '说明_分子光谱模态.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    fl, cd, ra, es, td = fluorescence(), cd_small_molecules(), raman_solids(), esr_radicals(), td_nmr_relaxation()
    write('fluorescence.json', fl)
    write('cd_small_molecules.json', cd)
    write('raman_solids.json', ra)
    write('esr_radicals.json', es)
    write('td_nmr_relaxation.json', td)
    readme(fl, cd, ra, es, td)
    p = cd['records']['camphorsulfonate_1s']
    print(json.dumps({'fluorescence': sorted(fl['substances']), 'cd_peak': p['peak'], 'cd_fwhm_nm': p['fwhm_nm'],
                      'raman': {k: v['strongest_bands_cm_inv'] for k, v in ra['records'].items()}, 'esr': list(es['records']),
                      'td_nmr': {k: v['h_mass_fraction'] for k, v in td['records'].items()}}, indent=1))


if __name__ == '__main__':
    main()
