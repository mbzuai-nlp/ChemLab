"""12-23 (found by an earlier check): a cap that a failed pick or a knock pulled off is on its vessel again after the helper has put things back (rua/host2/labtask/assist.py, HOST2_CAP_BACK_ON)."""
from types import SimpleNamespace as NS

import pytest

from rua.host2.labtask import assist as A


class _Inner:
    env_index = 0

    def __init__(self, on):
        self.caps = {f"obj_{c}": NS(on=[v]) for c, v in on.items()}
        self.scene = NS(containers={**{c: f"obj_{c}" for c in on}, "beaker": "obj_beaker"})
        self.env = NS(scene={f"obj_{c}_cap": 1 for c in on})

    def P(self, name):
        return self.caps.get(name.split("/")[0])


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(A.CAP_BACK, raising=False)
    assert A.caps_due(_Inner({"nmr_tube_1": False}), {"caps_on": {"nmr_tube_1": True}}, {}) == []


@pytest.mark.parametrize("before,now,named,due", [
    (True, False, {}, ["nmr_tube_1"]),                               # pulled off by the failed pick: on again
    (True, False, {"nmr_tube_1": "off"}, []),                        # the stretch uncaps it: as the plan has it
    (False, False, {}, []),                                          # was open before the verb: stays open
    (True, True, {}, []),
])
def test_what_is_due(monkeypatch, before, now, named, due):
    monkeypatch.setenv(A.CAP_BACK, "1")
    assert A.caps_due(_Inner({"nmr_tube_1": now}), {"caps_on": {"nmr_tube_1": before}}, named) == due


def test_the_state_is_read_of_every_vessel_with_a_cap_of_its_own(monkeypatch):
    monkeypatch.setenv(A.CAP_BACK, "1")
    assert A.caps_on(_Inner({"a": True, "b": False})) == {"a": True, "b": False}       # the beaker has none
    assert A.caps_due(_Inner({"a": False}), None, {}) == [] and A.caps_due(_Inner({"a": False}), {"poses": {}}, {}) == []       # no snapshot, or one taken with the switch at 0


def test_the_helper_takes_the_snapshot_of_the_failed_verb_only():
    """a verb that was done is not in the stretch: its snapshot is not used, so a cap the hand has unscrewed stays off (host_side.py)"""
    import inspect

    from rua.host2.labtask import host_side as HS

    assert 'lt["_snap_k"] == specs[0].get("k")' in inspect.getsource(HS)
