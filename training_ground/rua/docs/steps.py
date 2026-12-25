"""steps.py TASK [WORD] : the numbered steps of a job as this version runs it (the number is what --start-verb takes).  WORD: only the lines that hold it.  Run from code/ with the simulator's Python:
    $PY -B rua/docs/steps.py l6_lab1_gc_monitored_ester uncap"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from rua.rl_lab import fleet as F                                        # noqa: E402


def main(task, word=""):
    n = 0
    for v in F.verb_list(file=F.verbs_file(task, dict(os.environ))):
        line = f"{v['n']:4d}  {v['verb_class']:<10}  {v['key'].split('|', 1)[-1]}"
        if word.lower() in line.lower():
            print(line)
            n += 1
    print(f"{n} steps")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(*sys.argv[1:3])
