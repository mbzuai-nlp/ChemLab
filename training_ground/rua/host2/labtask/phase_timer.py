"""Per-verb phase timing of a lab-task verb's session (timing only: nothing here changes what a session does or says).

    timed(SessionClass) -> a subclass whose every main-thread job (EpisodeBase._main: the session's start, each primitive, the final
                           settle + read-out, the clean-up, state, facts) is timed by the job's name; the outermost job only (a job
                           that calls _main again on the main thread runs inline and is counted in its caller).

The sums are on the session as ``phase_s`` {job name: wall s} and ``phase_n`` {job name: calls}; the host's lab-task routes put them
into the verb's record (host_side.py, entry 'timing').  With HOST2_LABTASK_PROFILE=1 each job also runs under cProfile on the main
thread and the session writes the top functions (cumulative) to profile.txt in its folder when it is closed - for a one-verb live
check only (cProfile slows Python down)."""
from __future__ import annotations

import io
import os
import time

PROFILE_ENV = "HOST2_LABTASK_PROFILE"


def _name(fn) -> str:
    q = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None) or type(fn).__name__
    return q.replace(".<locals>.", ":")


def timed(base):
    class Timed(base):
        def _main(self, fn, *a, **k):
            d = self.__dict__
            if d.get("_ph_depth"):
                return super()._main(fn, *a, **k)
            ph = d.setdefault("phase_s", {})
            pn = d.setdefault("phase_n", {})
            name = _name(fn)
            prof = os.environ.get(PROFILE_ENV) == "1"

            def run(*aa, **kk):
                d["_ph_depth"] = 1
                pr = None
                if prof:
                    import cProfile
                    pr = cProfile.Profile()
                    pr.enable()
                try:
                    return fn(*aa, **kk)
                finally:
                    if pr is not None:
                        pr.disable()
                        d.setdefault("_ph_prof", []).append(pr)
                    d["_ph_depth"] = 0
            t0 = time.time()
            try:
                return super()._main(run, *a, **k)
            finally:
                ph[name] = round(ph.get(name, 0.0) + time.time() - t0, 4)
                pn[name] = pn.get(name, 0) + 1

        def _cleanup(self):
            try:
                super()._cleanup()
            finally:
                write_profile(self)

    Timed.__name__ = f"Timed{base.__name__}"
    Timed.__qualname__ = Timed.__name__
    return Timed


def write_profile(sess, top=60) -> str | None:
    profs = sess.__dict__.pop("_ph_prof", None)
    if not profs:
        return None
    import pstats
    buf = io.StringIO()
    st = pstats.Stats(profs[0], stream=buf)
    for p in profs[1:]:
        st.add(p)
    st.sort_stats("cumulative").print_stats(top)
    path = os.path.join(getattr(sess, "dir", "."), "profile.txt")
    try:
        with open(path, "w") as f:
            f.write(buf.getvalue())
    except OSError:
        return None
    return path
