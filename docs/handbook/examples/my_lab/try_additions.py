"""A small lab with the additions of page 7, driven by a script of chemlab commands:

    cd <your clone>/chemlab
    export CHEMLAB_ADDITIONS=/path/to/my_lab
    PYTHONPATH=. python $CHEMLAB_ADDITIONS/try_additions.py $CHEMLAB_ADDITIONS/scripts/fizz.sh

On the bench: 'powder' (P1: citric acid and sodium bicarbonate, dry), 'water' (P2, 12 mL) and 'warm_water' (P3, 12 mL at 60 °C).
"""
import sys
import tempfile

from chemlab.glab import GenericLab                         # CHEMLAB_ADDITIONS names this folder: the lab knows what is in it
from chemlab.labtasks import common as C

VIAL = 'labware.agilent_hs_vial_20ml'
POWDER = {'citric_acid': 0.30e-3, 'sodium_bicarbonate': 0.45e-3}            # kg


def make_lab(folder):
    lab = GenericLab(folder, C.world_config(['mt_xpr204e', 'dip_thermometer']))
    C.add(lab, 'powder', VIAL, 'bench_pad:P1', 'fizzy powder', POWDER, cap='on')
    C.add(lab, 'water', VIAL, 'bench_pad:P2', 'water', {'water': 12e-3}, cap='on')
    warm = C.add(lab, 'warm_water', VIAL, 'bench_pad:P3', 'water, warm', {'water': 12e-3}, cap='on')
    warm.temperature_K = 333.15
    return lab


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with tempfile.TemporaryDirectory() as d:
        lab = make_lab(d).start()
        try:
            r = lab.sh(open(sys.argv[1], encoding='utf-8').read())
            print(r.out + r.err, end='')
            for e in C.safety_events(lab.backend.world):
                print('safety event:', e)
        finally:
            lab.stop()
    sys.exit(r.exit_code)
