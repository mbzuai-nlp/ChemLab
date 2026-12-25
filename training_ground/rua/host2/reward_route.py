"""POST /rua/x/reward {ep} (rua/rl_lab/CONTRACT.md section 1): the open verb's training signal now - phi, stage, terms, the judge's
success / code, new harmful events.  Read only (no physics step; what the judge's read-out would change is put back), any turn, also
after done().  How it is made: rua/skills/_reward.py; one file per class: rua/skills/<class>/reward.py.  The model never sees it.

install() also gives the verb's session its two own moments (TwoHandSession.reward_hook): the start (the distances phi is measured
from) and the verdict (read while the body's bridges to the lab rules are still on)."""
from __future__ import annotations

import time


def install(G, AD, SC, log):
    from rua.host2.session import TwoHandSession

    def rw():
        from rua.skills import _reward as RW
        return RW

    def r_reward(req):
        s = G["_need_ep"](req)
        ep = req.get("ep")
        if not hasattr(s, "ad"):                          # between two verbs of a lab task
            return {"ep": ep, "n": None, "verb_class": None, "phi": None, "stage": None, "terms": {}, "success": None,
                    "code": "NO_VERB_OPEN", "events": []}
        t0 = time.perf_counter()
        out = s._main(lambda: rw().signal(s))
        out.update(ep=ep, ms=round(1e3 * (time.perf_counter() - t0), 1))
        if out.get("now") is not None:                    # HOST2_SHUT_PART: what the [target] line is worded from, and that alone (phi, events, the verdict as they are)
            from rua.host2 import shut_part as SP
            out["now"] = SP.told(out["now"])
        if getattr(s, "reward_error", None):              # the verb's start (or its end) could not be read: phi is measured from nothing
            out["lost"] = str(s.reward_error)[:300]
        return out

    def hook(what, sess, readout=None):
        rw().at(what, sess, readout)

    TwoHandSession.reward_hook = staticmethod(hook)
    G["ROUTES_POST"]["/rua/x/reward"] = r_reward
    log("reward: /rua/x/reward on")
    return True
