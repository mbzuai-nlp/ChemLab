"""Runs a body's own primitives check (rua/bodies/<body>/checks/primitives_check.py; PRIM_BODY, default unitree_g1d_dex3) through the
guard-started launcher: the launcher passes host arguments (--port --out ...), the check wants its own; PRIM_SECTIONS picks sections
(PRIM_SECTIONS_FLAG names the check's own option for them: --sections for the G1-D, --tests for the H2 Plus), PRIM_OUT the result
file's name inside the body's checks folder (G1-D: --out; H2 Plus: its H2_CHECK_OUT), PRIM_ARGS further options as they are."""
import os
import runpy
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BODY = os.environ.get("PRIM_BODY", "unitree_g1d_dex3")
P = os.path.normpath(os.path.join(HERE, "..", "..", "bodies", BODY, "checks", "primitives_check.py"))
sys.argv = [P, "--headless", "--device", "cpu"]
if os.environ.get("PRIM_SECTIONS"):
    sys.argv += [os.environ.get("PRIM_SECTIONS_FLAG") or "--sections", os.environ["PRIM_SECTIONS"]]
if os.environ.get("PRIM_OUT"):
    if BODY == "unitree_h2plus":
        os.environ["H2_CHECK_OUT"] = os.environ["PRIM_OUT"]
    else:
        sys.argv += ["--out", os.environ["PRIM_OUT"]]
if os.environ.get("PRIM_ARGS"):
    sys.argv += shlex.split(os.environ["PRIM_ARGS"])
os.chdir(os.path.dirname(P))
runpy.run_path(P, run_name="__main__")
