"""12-07: host pool helpers and step-start snapshot helpers, offline (no Isaac, no nvidia-smi, no guard)."""
from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest

from rua.isaac import pool as P
from rua.isaac import step_reset as SR


def test_core_slots_distinct_and_paired():
    seen = set()
    for i in range(48):
        cpus, node = P.core_slot(i, 2)
        cs = [int(x) for x in cpus.split(",")]
        assert len(cs) == 4
        phys = [c for c in cs if c < 96]
        assert all(c + 96 in cs for c in phys)                     # HT siblings with their cores
        assert node == (0 if max(phys) < 48 else 1) and min(phys) >= (0 if node == 0 else 48)
        assert not (seen & set(cs))
        seen |= set(cs)
    assert P.core_slot(0, 2)[1] != P.core_slot(1, 2)[1]            # alternating NUMA nodes
    with pytest.raises(ValueError):
        P.core_slot(48, 2)
    assert len({P.core_slot(i, 1)[0] for i in range(96)}) == 96


def test_pool_never_takes_slot_1(tmp_path):
    with pytest.raises(ValueError):
        P.Pool(2, out_dir=tmp_path, slots=[1, 2], cards=[4])
    pool = P.Pool(3, out_dir=tmp_path, cards=[4, 6])        # 12-08: cards 0-3 left the allow-list at 12-07 23:59:59 (amendment GP)
    assert [h.slot for h in pool.hosts] == [2, 3, 4]
    assert [h.port for h in pool.hosts] == [P.PORT_BASE + 2, P.PORT_BASE + 3, P.PORT_BASE + 4]
    assert [h.gpu for h in pool.hosts] == [4, 6, 4]
    assert pool.env["RUA_GUARD_OWNER"] == "POOL" and "RUA_GUARD_SLOT" not in pool.env


@pytest.mark.skipif(not (P.REPO / "rua/results").is_dir(), reason="the recorded runs that name these steps are not part of the package")
def test_test_steps_excluded():
    ex = P.test_exclusions()
    for sid in ("l4_evaporation_loss_1/24/press", "l5_photooxygenation_bleached/143/door", "l4_icp_wastewater_2/41/pick"):
        assert sid in ex or sid.split("/")[0] in ex
        with pytest.raises(ValueError):
            P.assert_train_step(sid, ex)
    P.assert_train_step("l4_acid_assay_ph_1/4/place", ex)


def test_foreign_gpu_process_detection(monkeypatch):
    me = os.getpid()
    monkeypatch.setattr(P, "own_roots", lambda: {me})
    monkeypatch.setattr(P, "allowed_cards", lambda: (4, 5, 6, 7))
    monkeypatch.setattr(P, "gpu_apps", lambda: [(me, 4, 600.0)])
    assert P.foreign_gpu_procs() == []
    monkeypatch.setattr(P, "own_roots", lambda: set())
    bad = P.foreign_gpu_procs()
    assert bad and bad[0]["pid"] == me
    # a card outside the allow-list is not ours to watch (12-08: another user's job on card 0 stopped a 4-7 pool)
    monkeypatch.setattr(P, "gpu_apps", lambda: [(me, 0, 600.0)])
    assert P.foreign_gpu_procs() == []
    assert P.foreign_gpu_procs(cards=(0,))[0]["card"] == 0
    # one of our own processes that is exiting (own uid, empty cmdline) is not a foreign process
    monkeypatch.setattr(P, "gpu_apps", lambda: [(me, 4, 600.0)])
    real = P.Path.read_bytes
    monkeypatch.setattr(P.Path, "read_bytes", lambda self: b"" if str(self).endswith("/cmdline") else real(self))
    assert P.foreign_gpu_procs() == []


class _FakeCK:
    """read_ckpt / write_ckpt of an in-memory store (the real ones are the frozen eb_checkpoint's)."""

    def __init__(self, doc):
        self.doc, self.writes = doc, 0

    def read_ckpt(self, f):
        return self.doc

    def write_ckpt(self, f, doc):
        self.doc, self.writes = doc, self.writes + 1
        return 1


def test_job_stack_left_out_of_a_snapshot():
    js = ("mod:matterix_tasks.chemlab_embodied.jobwait", ("a", "_CUR"))
    keep = ("mod:matterix_tasks.chemlab_embodied.skills", ("a", "_X"))
    doc = {"state": {"graph": [(js + (("i", 0), ("a", "nth")), ("v", 3)), (keep, ("v", 1))],
                     "lists": [(js, ['["x"]']), (keep, None)]}}
    ck = _FakeCK(doc)
    out = SR._drop_job_stack(ck, Path("/nonexistent"))
    assert out == {"graph": 1, "lists": 1} and ck.writes == 1
    assert [p for p, _ in ck.doc["state"]["graph"]] == [keep]
    assert [p for p, _ in ck.doc["state"]["lists"]] == [keep]
    ck2 = _FakeCK({"state": {"graph": [(keep, ("v", 1))], "lists": []}})
    assert SR._drop_job_stack(ck2, Path("/x")) == {"graph": 0, "lists": 0} and ck2.writes == 0


def test_snapshot_store_layout_and_quarantine(tmp_path, monkeypatch):
    monkeypatch.setenv("RUA_SNAPSHOT_DIR", str(tmp_path / "store"))
    d = SR.snapshot_dir("l4_x_1")
    d.mkdir(parents=True)
    for k in (3, 9, 20):
        (d / f"step_{k:04d}.ckpt").write_bytes(b"x")
    (d / "step_0009.next.json").write_text("{}")
    assert d == tmp_path / "store" / "ckpt" / "B" / "l4_x_1"
    assert SR.snapshot_steps("l4_x_1") == [20, 9, 3]
    assert SR.snapshot_steps("l4_x_1", max_step=10) == [9, 3]
    aside = SR.quarantine_snapshot(d / "step_0009.ckpt", "CKPT_REFUSED: test")
    assert aside and Path(aside).exists() and not (d / "step_0009.ckpt").exists()
    assert SR.snapshot_steps("l4_x_1", max_step=10) == [3]


def test_reset_default_path_unchanged():
    """snapshot=None is the old reset (no store, no save); an unknown mode is refused before anything runs."""
    with pytest.raises(SR.ResetError) as e:
        SR.reset_to_step({"task": "t", "n": 2, "call": "goto", "args": ["x"]}, out_dir="/tmp", snapshot="sometimes")
    assert e.value.code == "CONTRACT"
    g = SR.Gate()
    assert g.snap_mode is None and not g.run_real and isinstance(g.closed, threading.Event)
