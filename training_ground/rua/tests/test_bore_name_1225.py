"""the free-space lines name a wall piece of HOST2_TUBE_BORE by its tube (seen: "nmr_tube_4/tube_bore_00", k 186)."""


def test_a_piece_of_the_bore_goes_by_its_tube(monkeypatch):
    from rua.host2 import told_plain as TP
    from rua.isaac import clearance as CL

    monkeypatch.setattr(CL, "body_label", CL.body_label)          # put back afterwards
    TP.install()
    r = "/World/envs/env_0/RigidObjects_Labware_nmr_tube_4"
    assert CL.body_label(r, r + "/tube_bore_00") == "nmr_tube_4"
    assert CL.body_label(r, r) == "nmr_tube_4"
    c = "/World/envs/env_0/Articulations_Equipment_clamp_fume_hood/jaw_left"
    assert CL.body_label(c, c + "/geometry") == "clamp_fume_hood/jaw_left"          # every other part keeps its name
