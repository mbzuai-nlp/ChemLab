"""HOST2_HANGS_FACT: how a tube or vial hung in the fingers after this hand's own lifts, by shape, behind a pick's lowest heights."""
import os
import subprocess
import sys
import types

import pytest

from rua.bodies.unitree_g1d_dex3 import hangs as H
from rua.skills import _hangs as K

LINE = "tube_1 and the hand's shapes: tip and nip close on a thing 17 mm across any way round. fingers forward, palm down: nip 0.998 to 1.001, tip 1.006."


def lab(verb="pick", body="unitree_g1d_dex3"):
    return types.SimpleNamespace(step={"verb_class": verb}, ad=types.SimpleNamespace(name=body))


def thing(wide=17, tall=110, **k):
    return {**dict(r=wide / 2e3, h=tall / 1e3, tilt=0.0, held=False, spec={}), **k}


def test_a_tube_is_told_with_both_counts_and_no_order_no_advice():
    s = K.behind(lab(), "tube_1", thing(), LINE)
    assert s.startswith(LINE) and s[len(LINE):] == " 15 mL tubes hung 3 deg or more off upright in the fingers after earlier lifts of this hand: held in nip 79 of 105, held in tip 61 of 117."
    assert not any(w in s[len(LINE):] for w in ("should", "better", "best", "lost", "use ", "success"))


def test_where_there_is_nothing_to_compare_the_line_stays():
    for sess, d, s in ((lab("place"), thing(), LINE), (lab(), thing(held=True), LINE), (lab(), thing(tilt=30.0), LINE), (lab(), thing(wide=50), LINE), (lab(), thing(tall=60), LINE),
                       (lab(), thing(spec={"footprint_m": [0.0125, 0.0125]}), LINE), (lab(), thing(r=0.0), LINE), (lab(body="unitree_h2plus"), thing(), LINE),
                       (lab(), thing(), LINE.replace("tip", "pinch"))):
        assert K.behind(sess, "tube_1", d, s) == s
    assert K.behind(lab(), "tube_1", thing(), None) is None


def test_every_class_has_thirty_holds_and_more_in_each_shape_and_no_two_meet():
    for (a, b, c, d), (what, n) in H.HUNG.items():
        assert set(n) == {"nip", "tip"} and all(0 <= x <= y and y >= 30 for x, y in n.values()) and a < b and c < d
        assert H.of((a + b) / 2, (c + d) / 2)[0] == what
    assert H.of(40, 100) is None and H.of(28, 58) is None


def test_the_opening_asks_the_switch_before_the_file(monkeypatch):
    """At 0 not a line of _hangs.py runs."""
    code = ("import sys, types\nfrom rua.skills import _facts as F\nF._low_line = lambda *a: %r\nd = dict(r=.0085, h=.11, tilt=0.0, held=False, spec={}, n='t', cap=None)\n"
            "import rua.skills._low_now as L; L.keep = lambda *a: None\ns = F.low_line(types.SimpleNamespace(step={'verb_class': 'pick'}, ad=types.SimpleNamespace(name='unitree_g1d_dex3')), 't', d)\n"
            "print('rua.skills._hangs' in sys.modules, 'off upright' in (s or ''))") % LINE
    for v, want in (("0", "False False"), ("1", "True True")):
        env = {k: x for k, x in os.environ.items() if not k.startswith("HOST2_")}
        r = subprocess.run([sys.executable, "-c", code], env=dict(env, HOST2_HANGS_FACT=v), capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        assert r.stdout.strip().splitlines()[-1:] == [want], r.stdout[-500:] + r.stderr[-1500:]
