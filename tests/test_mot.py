from lineguard.mot import load_gt, read_seqinfo, read_tracks, write_tracks


def test_load_gt_filters_flag_class_and_keeps_visibility(tmp_path):
    p = tmp_path / "gt.txt"
    p.write_text(
        "1,1,10,20,30,40,1,1,0.8\n"  # pedestrian, kept
        "1,2,10,20,30,40,0,1,1.0\n"  # flag 0 (ignore region), dropped
        "1,3,10,20,30,40,1,7,1.0\n"  # class 7 (static person), dropped
        "2,1,12,20,30,40,1,1,0.0\n",  # fully occluded pedestrian, kept
        encoding="utf-8",
    )
    gt = load_gt(p)
    assert gt[1] == [(1, (10.0, 20.0, 40.0, 60.0), 0.8)]
    assert gt[2][0][2] == 0.0  # visibility travels in the confidence slot
    assert load_gt(p, min_visibility=0.5) == {1: gt[1]}


def test_tracks_roundtrip(tmp_path):
    tracks = {1: [(5, (1.0, 2.0, 11.0, 22.0), 0.9)], 3: [(6, (0.0, 0.0, 5.0, 5.0), 0.5)]}
    p = tmp_path / "t" / "tracks.txt"
    write_tracks(p, tracks)
    assert read_tracks(p) == tracks


def test_read_seqinfo(tmp_path):
    (tmp_path / "seqinfo.ini").write_text(
        "[Sequence]\nname=S\nimDir=img1\nframeRate=30\nseqLength=600\nimWidth=1920\nimHeight=1080\n",
        encoding="utf-8",
    )
    assert read_seqinfo(tmp_path) == {"name": "S", "fps": 30.0, "length": 600, "width": 1920, "height": 1080}
