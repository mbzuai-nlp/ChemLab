"""Where things are.  The harness runs in the matterix python with cwd Chemistry-Sim/chemlab (chemlab imported read-only)."""
import os
import sys

HARNESS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(HARNESS)
sys.path.insert(0, REPO) if REPO not in sys.path else None
from rua import where as WH  # noqa: E402

CHEMLAB_ROOT = os.environ.get('CHEMLAB_ROOT') or str(WH.CHEMLAB)
MATTERIX_PY = os.environ.get('MATTERIX_PY') or WH.SIM_PY
SCRATCH = os.environ.get('RH_SCRATCH') or str(WH.CACHE / 'text')


def setup_chemlab():
    """Make chemlab and robot_harness importable and cd to the chemlab root (chemlab resolves its data relative to it)."""
    for p in (CHEMLAB_ROOT, REPO):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(CHEMLAB_ROOT)
