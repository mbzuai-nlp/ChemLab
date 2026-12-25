"""HOST2_TURN_SAID=1 (default 0): a stopped turn says "turned N deg in G grips" once, and the thread's count says that it is that of all turns."""
from rua.host2 import step_session as SST

A = {"control": "turn", "hand": "right", "axis": [0, 0, 1], "angle_deg": 540.0, "regrip": True}
O = {"control": "turn", "status": "stopped", "reason": "no_progress", "turned_deg": 184.0, "grips": 10, "message": "10 grips; turned 184 of 540 deg in 10 grips", "cap_count_deg": 27.0, "cap_needed_deg": 360.0,
     "cap_gripped": True, "cap_itself_turned_deg": 0.2, "cap_container_turned_deg": 0.3}


def test_off_word_for_word_as_before(monkeypatch):
    monkeypatch.delenv("HOST2_TURN_SAID", raising=False)
    s = SST.say(A, O)
    assert s.count("in 10 grips") == 2 and "; the cap itself turned 0 deg of it; cap turned 27 of 360 deg (gripped)" in s, s


def test_said_once(monkeypatch):
    monkeypatch.setenv("HOST2_TURN_SAID", "1")
    s = SST.say(A, O)
    assert s.count("in 10 grips") == 1 and "turned 184 deg in 10 grips; 10 grips" in s, s
    assert "; the cap itself turned 0 deg of it; cap turned 27 of 360 deg in all (gripped)" in s, s
    s = SST.say(A, dict(O, message="the arm's joints end there"))
    assert "; the arm's joints end there" in s
    s = SST.say(A, dict(O, message="turned 184 of 540 deg in 10 grips", grips=None))                          # nothing else says the grips: it stays
    assert s.count("in 10 grips") == 1
