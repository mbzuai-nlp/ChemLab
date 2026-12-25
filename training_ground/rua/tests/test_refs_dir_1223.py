"""RUA_REFS_DIR: one folder for the tasks' references, only for the code that filled it."""
from rua.host2.labtask.run import refs_dir


def test_refs_dir(tmp_path, monkeypatch):
    out, d, a, b, live = (tmp_path / x for x in ("ep", "refs", "a", "b", "live"))
    for t, i in ((a, "aaaa"), (b, "bbbb")):
        t.mkdir()
        (t / "CODE_ID").write_text(i + "\n")
    live.mkdir()
    own, said = str(out / "_refs"), []
    monkeypatch.delenv("RUA_REFS_DIR", raising=False)
    assert refs_dir(out, said.append, a) == own and not said
    monkeypatch.setenv("RUA_REFS_DIR", str(d))
    assert refs_dir(out, said.append, a) == str(d) and (d / "CODE_ID").read_text() == "aaaa"          # an empty folder becomes this code's
    assert refs_dir(out, said.append, a) == str(d) and not said
    assert refs_dir(out, said.append, b) == own and "filled by code aaaa, this is bbbb" in said[-1]
    assert refs_dir(out, said.append, live) == own and "no CODE_ID" in said[-1]                         # a tree that may still change
    (d / "CODE_ID").unlink()
    (d / "l6_x").mkdir()
    (d / "l6_x" / "gold_ref.json").write_text("{}")
    assert refs_dir(out, said.append, a) == own and "filled by code none" in said[-1]                   # filled, nobody knows by what
