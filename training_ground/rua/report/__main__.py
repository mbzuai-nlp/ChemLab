"""python -m rua.report [--results DIR] [--out DIR] [--no-viewers]   (stdlib only; any python with the repo on sys.path)"""
import argparse

from rua import RESULTS

from .summary import build

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--results", default=str(RESULTS))
ap.add_argument("--out", default=None, help="default <results>/report")
ap.add_argument("--no-viewers", action="store_true")
a = ap.parse_args()
s = build(a.results, a.out, viewers=not a.no_viewers)
c = s["counts"]
print("report: %d step rows (%d RUA, %d plumbing, %d infra), %d task rows; model calls non-cached %d/%d -> %s" % (
    c["step_rows"], c["rua_step_rows"], c["plumbing_step_rows"], c["infra_error_step_rows"], c["task_rows"],
    s["model_calls"]["non_cached"], s["model_calls"]["budget"], a.out or a.results + "/report"))
