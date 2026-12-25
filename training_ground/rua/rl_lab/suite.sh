#!/bin/bash
# suite.sh : the offline test suite of rua/ (no simulator, no card).  Works in the tree it lies in (the live repo or a copy).
#   suite.sh                     every test file; one that passed today and reads nothing that changed since is counted, not run again (whoever ran it)
#   suite.sh --mine FILE ...     while you work: only the tests that can reach these files (your own edits)
#   suite.sh --full              every test file runs: for the cut of a version
#   suite.sh TEST_FILE[::TEST] ...   these
#   more: --list (what would run), --jobs N (at most N at once), --whole (long files uncut), --verbose
# The tests run in a private picture of the tree, taken at the start: what others write meanwhile cannot fail them (the last lines say what was written).
# A failure is tried once more on the tree as it is then; what still fails is NEW, or known because it fails in the frozen running version too.
# All suites on the machine share 18 cores in equal parts; nice 15, one thread a library.  Exit 1 when anything failed.  How it works: suite.py.
cd "$(dirname "$(realpath "$0")")/../.." || exit 2
. rua/where.sh                         # lab/ and the caches, by their whole path (the tests run in a copy)
nvidia_licence || exit 1               # tests read USD files with the libraries of Isaac Sim, which ask the same question
[ -d "${RL_MODEL:-}" ] || echo "suite.sh: RL_MODEL is not set: the tests that count words with the model's tokenizer are skipped" >&2
source rua/rl_lab/nocard.sh            # no test opens the card driver
exec "${RL_SIM_PY:-python3}" -P -B rua/rl_lab/suite.py "$@"
