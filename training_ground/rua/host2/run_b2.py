"""bridges2 smokes of host2 (no model): run_b1's driver (borrowed: same commands, same log records), logging to
rua/host2/checks/<body>_b2_<tag>.jsonl.  The driver decides each next action from the last outcome, as a sensible agent would; nothing
about the scene, its rules, thresholds or judges is changed.  Extra commands:

    python -m rua.host2.run_b2 PORT BODY TAG cap NAME                  the cap rule's state of a container (truth 'cap_rule:<cid>')
"""
from __future__ import annotations

import json
import sys

from rua.host2 import run_b1 as B1


class Log(B1.Log):
    def __init__(self, port, body, tag):
        super().__init__(port, body, tag)
        self.path = B1.CHECKS / f"{body}_b2_{tag}.jsonl"
        self.ep = None
        if self.path.exists():
            for ln in self.path.read_text().splitlines():
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                if r.get("ep"):
                    self.ep = r["ep"]
                if r.get("what") in ("close", "reset_refused"):
                    self.ep = None


def main(argv):
    port, body, tag, cmd = argv[0], argv[1], argv[2], argv[3]
    if cmd == "cap":
        L = Log(port, body, tag)
        L.post("cap", "/rua/truth", {"queries": [f"cap_rule:{argv[4]}"]})
        return
    B1.Log = Log                 # the same commands, this round's log file
    B1.main(argv)


if __name__ == "__main__":
    main(sys.argv[1:])
