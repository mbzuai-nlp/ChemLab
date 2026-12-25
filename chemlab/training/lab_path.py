"""Where the lab is: the folder that holds the package ``chemlab``."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def holds_lab(d):
    return os.path.isfile(os.path.join(d, 'chemlab', 'rl', 'env.py'))


def chemlab_root(given=None):
    """The folder from --chemlab-root, else the setting CHEMLAB_ROOT, else the folder above this one or ../chemlab.  Stops with
    a plain sentence when the lab or its data are not there."""
    named = given or os.environ.get('CHEMLAB_ROOT')
    places = [named] if named else [os.path.join(HERE, '..'), os.path.join(HERE, '..', 'chemlab')]
    for d in map(os.path.abspath, places):
        if holds_lab(d):
            data = os.path.join(os.path.dirname(d), 'assets')
            if not os.path.isfile(os.path.join(data, 'initial_state.json')):
                raise SystemExit("The instruments' data are missing (no %s): fetch them once with\n    python tools/download_assets.py "
                                 "--data-only\nin the folder %s." % (data, os.path.dirname(d)))
            return d
    raise SystemExit('No lab at %s: set CHEMLAB_ROOT to the folder that holds the package "chemlab" (chemlab/rl/env.py must be '
                     'below it).' % ' or '.join(map(os.path.abspath, places)))


def use(given=None):
    """Put the lab and this folder on the import path; returns the lab's folder."""
    root = chemlab_root(given)
    for p in (root, HERE):
        if p not in sys.path:
            sys.path.insert(0, p)
    return root
