"""lab 4's fridge between the freezer and its own open door: where the automatic walk ends (stands.json row behind HOST2_FRIDGE_STAND)."""
from rua.host2.labtask import stands as ST

B, U, T = "unitree_g1d_dex3", "fridge_4c", "l6_lab4_sensitiser_qc_photoox"


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("HOST2_FRIDGE_STAND", raising=False)
    assert ST.walk(B, U, T) is None


def test_on_the_walk_ends_between_freezer_and_door(monkeypatch):
    monkeypatch.setenv("HOST2_FRIDGE_STAND", "1")
    assert ST.walk(B, U, T) == (-0.05, 0.06) and ST.walk(B, U, "l6_lab4_plga_np_size") == (-0.05, 0.06)
    assert ST.walk(B, U, "l6_lab5_parr_screening") is None                # the other labs' fridges stand elsewhere
    assert ST.find(B, "place", "rose_bengal_1mm", U + ":S2-01", T) is None     # a verb there begins as before
