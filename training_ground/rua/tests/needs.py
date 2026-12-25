"""What a test needs that is no part of the code.  Called where the need arises, before anything else happens there: the first line of a test, of a fixture, or for a whole file the line above
the import that needs it.  With the thing there the call does nothing; without it the test (or the file) says "skipped: needs ...".

    needs.lab()       the lab package: the lab the simulators run, the text world, the rooms.  With any one of them there nothing is skipped: what the package lacks then is a red test.
    needs.build(M)    the module M of the lab's own code (matterix_tasks.chemlab_embodied. ..), without a simulator.  pytest.importorskip never found one: the installed matterix_tasks has none.
    needs.model()     the folder of the model (RL_MODEL): the trainer reads its sizes when it is imported.  A folder that is named and is not there is a red test where the lab is.
    needs.noted(S)    True when the switch S stands in the project's own notes (rua/docs/switch_notes.json), or when these notes are not here: the public package has none.
"""
from rua import where as WH
import importlib
import json
import os
from pathlib import Path

import pytest

LAB = [f"{WH.SNAPSHOT}", f"{WH.TEXTWORLD}/Chemistry-Sim/chemlab"]
LAB += [os.environ[k] for k in ("RH_SNAP", "RUA_FROZEN_LAB", "CHEMLAB_ROOT", "CHEMLAB_L6_ROOT") if os.environ.get(k)]
HAVE_LAB = any(map(os.path.isdir, LAB))


def lab():
    if not HAVE_LAB:
        pytest.skip("needs the lab package", allow_module_level=True)


def build(module):
    lab()
    from rua.isaac import index

    index._ops()
    return importlib.import_module(module)


def noted(switch):
    notes = Path(__file__).resolve().parents[1] / "docs" / "switch_notes.json"
    return not notes.is_file() or switch in json.loads(notes.read_text())


def model():
    from rua.rl_lab import rl_model

    if not os.path.isfile(os.path.join(rl_model.MODEL, "config.json")) and not (HAVE_LAB and os.path.isabs(rl_model.MODEL)):
        pytest.skip("needs the model's folder (RL_MODEL)", allow_module_level=True)
