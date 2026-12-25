"""Where everything lies that is not in the code: this file for Python, where.sh for the shell scripts.  Both read the same settings; none is needed when the
folders lie as in the release, lab/ beside code/.

  CHEMLAB_LAB   the folder of the labs (lab/ of the release)                                      [lab/ beside the folder of the code]
  RUA_CACHE     what the programs keep about this machine: the slots that are taken, start states  [$XDG_CACHE_HOME/rua, else ~/.cache/rua]
  RL_SIM_PY     the Python in which Isaac Sim is installed (requirements_sim.txt)                  [the Python that is running]
  RL_TRAIN_PY   the Python of the policy server and the trainer (requirements_train.txt)           [no default: only a training needs it]
  RL_MODEL      the folder of the model's weights                                                  [no default]
  RUA_RESULTS   where a single try keeps the calls of its model                                    [its --out folder, else RUA_CACHE/results]

One part of lab/ that lies elsewhere can be named by itself: RH_SNAP (lab/snapshot: the lab a simulator runs), RUA_FROZEN_LAB (lab/planner, or lab/snapshot when there is none: the
lab a driver plans with), CHEMLAB_ROOT (lab/textworld/Chemistry-Sim/chemlab), CHEMLAB_L6_ROOT (lab/rooms/l6), RH_TRACES (lab/traces); RUA_SLOTS_DIR for the folder of the taken slots.
A value that is set always wins.
"""
import json
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]


def _path(name, default) -> Path:
    v = os.environ.get(name)
    return Path(v).expanduser() if v else Path(default)


LAB = _path("CHEMLAB_LAB", os.path.realpath(CODE.parent / "lab")).absolute()      # a run's copy of the code has a link to it beside it
CACHE = _path("RUA_CACHE", _path("XDG_CACHE_HOME", Path.home() / ".cache") / "rua").absolute()
SNAPSHOT = _path("RH_SNAP", LAB / "snapshot")                              # the lab a simulator runs
PLANNER = _path("RUA_FROZEN_LAB", LAB / "planner" if (LAB / "planner").is_dir() else SNAPSHOT)      # the lab a driver plans with: the rules' own files, no meshes
CHEMSIM = next((p / "chemsim" for p in (PLANNER, SNAPSHOT) if (p / "chemsim").is_dir()), SNAPSHOT / "chemsim")      # instruments, vessels and their rules as files
TEXTWORLD = LAB / "textworld"                                             # chemlab as text, and the Matterix it reads
CHEMLAB = _path("CHEMLAB_ROOT", TEXTWORLD / "Chemistry-Sim" / "chemlab")
ROOMS = _path("CHEMLAB_L6_ROOT", LAB / "rooms" / "l6")                      # the five whole-lab rooms
TRACES = _path("RH_TRACES", LAB / "traces")
SLOTS = _path("RUA_SLOTS_DIR", CACHE / "slots")                            # one folder per machine: every simulator is written down in it
STATES = CACHE / "states"                                                 # kept start states of single steps
SIM_PY = os.environ.get("RL_SIM_PY") or sys.executable
TRAIN_PY = os.environ.get("RL_TRAIN_PY") or ""
MODEL = os.environ.get("RL_MODEL") or ""


def results() -> Path:
    return _path("RUA_RESULTS", CACHE / "results")


def fill(env=os.environ) -> None:
    """The names under which other programs (chemlab, a simulator that is started from here) look for the parts of lab/: set when they are not."""
    for k, v in (("RUA_FROZEN_LAB", PLANNER), ("CHEMLAB_ROOT", CHEMLAB), ("CHEMLAB_L6_ROOT", ROOMS), ("RH_TRACES", TRACES)):
        env.setdefault(k, str(v))
    # the text world reads Matterix as files and as packages: lab/'s own, behind everything that is asked for before (a simulator puts its lab's in front: run_frozen.py)
    for d in ("matterix", "matterix_assets", "matterix_sm", "matterix_tasks"):
        p = str(TEXTWORLD / "Matterix" / "source" / d)
        if p not in sys.path and os.path.isdir(p):
            sys.path.append(p)


def missing() -> str:
    """'' or one line: what of lab/ is not there and what to do"""
    for what, p in (("the lab of the simulators", SNAPSHOT / "matterix_root" / "source"), ("the lab of the drivers", PLANNER / "matterix_root" / "source"), ("the text world", CHEMLAB / "chemlab"), ("the rooms", ROOMS)):
        if not p.is_dir():
            return f"{what} is not there: {p}.  The labs are a download of their own (lab/, see README.md): put it beside the folder of the code, or name it: export CHEMLAB_LAB=/path/to/lab"
    for t in sorted(ROOMS.glob("*/layout.json")):          # a room whose things' files are not all there would open all the same, and be another room
        things = [i for i in json.loads(t.read_text())["items"] if i.get("usd")]
        gone = [i["name"] for i in things if not (t.parent / i["usd"]).exists()]
        if gone:
            return f"{len(gone)} of the {len(things)} things in the room {t.parent.name} have no model file (the first: {gone[0]}).  The labs' folder {LAB} is not whole: fetch it again"
    return ""


# ------------------------------------------------------------------------------------------------ the licence of NVIDIA Omniverse
ASK = ("Isaac Sim is NVIDIA's and has a licence of its own, which this project cannot accept for you:\n"
       "  https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html\n")


def licence(env=os.environ) -> bool:
    """Has whoever starts the simulator said yes to NVIDIA's licence?  A yes in the environment (OMNI_KIT_ACCEPT_EULA=YES) or one given here before counts; else the question is asked
    once at a terminal; without a terminal the answer is no, with a line that says what to set.  A yes is put into env."""
    kept = CACHE / "nvidia_licence_accepted"
    if (env.get("OMNI_KIT_ACCEPT_EULA") or "").strip().upper() in ("YES", "Y", "1", "TRUE") or kept.is_file():
        env["OMNI_KIT_ACCEPT_EULA"] = "YES"
        return True
    if sys.stdin is not None and sys.stdin.isatty():
        sys.stderr.write(ASK + "Do you accept it? [yes/no] ")
        sys.stderr.flush()
        if sys.stdin.readline().strip().lower() in ("yes", "y"):
            CACHE.mkdir(parents=True, exist_ok=True)
            kept.write_text("accepted at the question of rua/where.py; delete this file to be asked again\n")
            env["OMNI_KIT_ACCEPT_EULA"] = "YES"
            return True
        sys.stderr.write("not accepted: no simulator is started\n")
        return False
    sys.stderr.write(ASK + "Nothing is started.  If you accept it:  export OMNI_KIT_ACCEPT_EULA=YES\n")
    return False


if __name__ == "__main__":                          # python rua/where.py [licence | missing]: for the shell scripts and for a look
    a = sys.argv[1:] or ["show"]
    if a[0] == "licence":
        sys.exit(0 if licence() else 1)
    if a[0] == "missing":
        m = missing()
        print(m, file=sys.stderr, end="\n" if m else "")
        sys.exit(1 if m else 0)
    for k in ("CODE", "LAB", "SNAPSHOT", "PLANNER", "CHEMLAB", "ROOMS", "TRACES", "CACHE", "SLOTS", "SIM_PY", "TRAIN_PY", "MODEL"):
        print(f"{k:10s} {globals()[k] or '(not set)'}")
    print(missing() or "lab/ is there")
