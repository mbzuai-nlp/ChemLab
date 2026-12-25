"""HOST2_RACK_WELLS: the wells in the NMR rack's lower deck (host2/room/bore_guides.py)."""
from types import SimpleNamespace as NS

from rua.host2.room import bore_guides as BG

INV = {"uses": [["nmr_tube_1", "nmr_tube_rack:R1", "pads"], ["nmr_tube_2", "nmr_tube_rack:R2", "pads"], ["b", "hood_pad:P2", "pads"]]}


def _run(monkeypatch, inv):
    done, seat = {}, {"R1": (1.0, 2.0, 0.943), "R2": (1.0, 2.035, 0.943)}
    monkeypatch.setattr(BG, "author", lambda stage, path, parts: done.__setitem__(path, parts))
    inner = NS(scene=NS(target=lambda loc, cid: NS(rest_w=seat.get(loc["position"], (0.0, 0.0, 1.0)))))
    return BG.install(inner, inv, lambda _i, key: dict(zip(("place", "position"), key.split(":"))), stage=object()), done


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("HOST2_RACK_WELLS", raising=False)
    assert _run(monkeypatch, INV) == ({}, {})


def test_every_used_place_of_the_rack_gets_its_own_well(monkeypatch):
    monkeypatch.setenv("HOST2_RACK_WELLS", "1")
    out, done = _run(monkeypatch, INV)
    assert sorted(out) == ["nmr_tube_rack:R1", "nmr_tube_rack:R2"] and len(done) == 2                  # the pad gets none, no path is written twice
    for parts in done.values():
        assert len(parts) == 4 and all(abs(c[2] - s[2] / 2 - 0.943) < 1e-9 and s[2] < 0.01 for _n, c, s in parts)      # low walls on the rack's own deck, no floor of ours
    a, b = done["/World/rua_bores/nmr_tube_rack_R1"], done["/World/rua_bores/nmr_tube_rack_R2"]
    assert max(c[1] + s[1] / 2 for _n, c, s in a) < min(c[1] - s[1] / 2 for _n, c, s in b)            # neighbours do not run into each other


def test_an_inventory_s_own_guide_wins(monkeypatch):
    monkeypatch.setenv("HOST2_RACK_WELLS", "1")
    _out, done = _run(monkeypatch, dict(INV, bore_guides={"nmr_tube_rack:R1": {"half_width_m": 0.005, "height_m": 0.1}}))
    assert len(done["/World/rua_bores/nmr_tube_rack"]) == 5
