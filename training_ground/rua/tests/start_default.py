"""What a switch stands at in rl_lab/host_up.sh, for tests.  In the live repo a new switch is off (0).  A frozen version of the training
has SWITCHES.txt in its root, one VAR=value a line: there the start script has to say what that file says."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SWITCHES = Path(__file__).resolve().parent / "released/switches.txt"


def wanted(name: str, off: str = "0") -> str:
    f = SWITCHES
    m = re.search(rf"^{name}=(\S*)", f.read_text(), re.M) if f.is_file() else None
    return m[1] if m else off


def stands(name: str, off: str = "0") -> bool:
    """True: the start script has the switch, at the value it should have here."""
    return f"{name}=${{{name}:-{wanted(name, off)}}}" in (ROOT / "rua/rl_lab/host_up.sh").read_text()


def fitted(name: str) -> bool:
    """The start script of this version starts a simulator with the switch on."""
    return re.search(rf"{name}=\$\{{{name}:-(\w*)\}}", (ROOT / "rua/rl_lab/host_up.sh").read_text())[1] == "1"


OWN_LISTS = SWITCHES.is_file()      # a frozen version has compiled its verb lists again with its own settings (each one played to 1.0): numbers written down for the live repo's do not hold there
live_lists = pytest.mark.skipif(OWN_LISTS, reason="counts made on another version's lists and rooms; this version has its own")      # skip_own_lists
