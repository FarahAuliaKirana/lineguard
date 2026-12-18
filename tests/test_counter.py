from lineguard.counter import LineCounter, ZoneMonitor

LINE = ((0.0, 100.0), (200.0, 100.0))  # positive side is below (y > 100)


def run_line(counter, ys, x=100.0, track_id=1, start=0):
    events = []
    for i, y in enumerate(ys):
        events += counter.update(start + i, [(track_id, (x, float(y)), "person", 0.9)])
    return events


def test_single_crossing_counts_once():
    c = LineCounter("door", *LINE)
    events = run_line(c, [40, 60, 80, 120, 140, 160])
    assert [e.event_type for e in events] == ["cross_in"]
    assert events[0].frame == 3
    assert c.counts == {"in": 1, "out": 0}


def test_jitter_without_debounce_double_counts_direction_pair():
    c = LineCounter("door", *LINE)  # debounce off
    ys = [60, 80, 103, 97, 104, 96, 103, 98, 102]
    run_line(c, ys)
    assert c.counts == {"in": 1, "out": 1}  # the jitter back across is counted as an exit


def test_jitter_with_debounce_counts_once():
    c = LineCounter("door", *LINE, min_distance=10, min_frames=3)
    ys = [60, 80, 103, 97, 104, 96, 103, 98, 112, 115, 118, 120, 125]
    run_line(c, ys)
    assert c.counts == {"in": 1, "out": 0}


def test_jitter_after_real_crossing_stays_one_with_debounce():
    c = LineCounter("door", *LINE, min_distance=10, min_frames=2)
    ys = [60, 70, 115, 120, 125, 104, 95, 104, 96, 103, 120]
    run_line(c, ys)
    assert c.counts == {"in": 1, "out": 0}


def test_reversal_counts_one_in_one_out():
    c = LineCounter("door", *LINE, min_distance=5, min_frames=2)
    ys = [60, 80, 120, 130, 140, 130, 80, 70, 60]
    events = run_line(c, ys)
    assert [e.event_type for e in events] == ["cross_in", "cross_out"]


def test_once_per_direction_limits_repeat_crossings():
    c = LineCounter("door", *LINE)
    run_line(c, [60, 140, 60, 140, 60, 140])
    assert c.counts == {"in": 1, "out": 1}
    c2 = LineCounter("door", *LINE, once_per_direction=False)
    run_line(c2, [60, 140, 60, 140, 60, 140])
    assert c2.counts == {"in": 3, "out": 2}


def test_crossing_outside_segment_is_ignored():
    c = LineCounter("door", *LINE)
    run_line(c, [60, 80, 120, 140], x=350)  # beyond endpoint B
    assert c.counts == {"in": 0, "out": 0}


def test_independent_tracks():
    c = LineCounter("door", *LINE)
    for f, (y1, y2) in enumerate([(60, 140), (140, 60)]):
        c.update(f, [(1, (50, y1), "person", 0.9), (2, (150, y2), "person", 0.9)])
    assert c.counts == {"in": 1, "out": 1}


def test_lost_track_state_is_pruned():
    c = LineCounter("door", *LINE, max_age=5)
    c.update(0, [(1, (50, 60), "person", 0.9)])
    c.update(10, [(2, (50, 60), "person", 0.9)])
    assert 1 not in c._tracks


SQUARE = [(0, 0), (100, 0), (100, 100), (0, 100)]


def test_zone_enter_exit_and_dwell():
    z = ZoneMonitor("machine", SQUARE, fps=10)
    xs = [-20, -10, 10, 20, 30, 40, 50, 120]  # inside at frames 2..6
    events = []
    for f, x in enumerate(xs):
        events += z.update(f, [(7, (x, 50), "person", 0.8)])
    assert [e.event_type for e in events] == ["zone_enter", "zone_exit"]
    assert events[0].frame == 2
    assert events[1].dwell_seconds == 0.5


def test_zone_alarm_fires_once_after_threshold():
    z = ZoneMonitor("machine", SQUARE, fps=10, alarm_after_s=1.0)
    events = []
    for f in range(30):
        events += z.update(f, [(1, (50, 50), "person", 0.8)])
    alarms = [e for e in events if e.event_type == "zone_alarm"]
    assert len(alarms) == 1
    assert alarms[0].frame == 11  # first frame with dwell > 1.0 s


def test_zone_debounce_ignores_flicker_on_the_edge():
    z = ZoneMonitor("machine", SQUARE, fps=10, min_frames=3)
    xs = [-5, 5, -5, 5, -5, 5, 20, 30, 40]
    events = []
    for f, x in enumerate(xs):
        events += z.update(f, [(1, (x, 50), "person", 0.8)])
    assert [e.event_type for e in events] == ["zone_enter"]
    assert events[0].frame == 5  # backdated to the first frame of the stable change


def test_zone_track_lost_inside_is_closed():
    z = ZoneMonitor("machine", SQUARE, fps=10, max_age=3)
    events = z.update(0, [(1, (50, 50), "person", 0.8)])
    for f in range(1, 6):
        events += z.update(f, [])
    assert [e.event_type for e in events] == ["zone_enter", "zone_exit"]
    assert events[1].frame == 0


def test_track_born_inside_zone_is_not_an_entry_but_can_alarm():
    z = ZoneMonitor("machine", SQUARE, fps=10, alarm_after_s=1.0, entry_requires_outside=True)
    events = []
    for f in range(15):
        events += z.update(f, [(5, (50, 50), "person", 0.8)])  # appears inside (e.g. after an ID switch)
    events += z.update(15, [(5, (150, 50), "person", 0.8)])  # walks out
    assert [e.event_type for e in events] == ["zone_alarm"]


def test_entry_from_outside_still_counts_with_option():
    z = ZoneMonitor("machine", SQUARE, fps=10, entry_requires_outside=True)
    events = []
    for f, x in enumerate([-10, 10, 20, 150]):
        events += z.update(f, [(5, (x, 50), "person", 0.8)])
    assert [e.event_type for e in events] == ["zone_enter", "zone_exit"]
