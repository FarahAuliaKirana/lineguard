from lineguard.counter import Event
from lineguard.evaluate import match_events, summarize


def ev(frame, kind="cross_in", name="door", tid=1):
    return Event(frame, tid, kind, name)


def test_perfect_match_within_window():
    m = match_events([ev(100), ev(200)], [ev(105), ev(195)], window=15)
    assert (m.tp, m.fp, m.fn) == (2, 0, 0)
    assert m.f1 == 1.0


def test_outside_window_is_fp_and_fn():
    m = match_events([ev(100)], [ev(130)], window=15)
    assert (m.tp, m.fp, m.fn) == (0, 1, 1)
    assert m.precision == 0.0 and m.recall == 0.0 and m.f1 == 0.0


def test_direction_and_name_must_match():
    m = match_events([ev(100, "cross_out"), ev(100, name="gate")], [ev(100)], window=15)
    assert (m.tp, m.fp, m.fn) == (0, 2, 1)


def test_one_to_one_greedy_takes_closest_pairs():
    # two predictions near one GT: only one may match; the closer one wins
    m = match_events([ev(98), ev(110)], [ev(100)], window=15)
    assert (m.tp, m.fp, m.fn) == (1, 1, 0)
    assert m.pairs[0][0].frame == 98
    assert m.false_positives[0].frame == 110


def test_greedy_keeps_both_when_possible():
    # pred 10 is close to gt 12; pred 20 is close to gt 12 and gt 25
    m = match_events([ev(10), ev(20)], [ev(12), ev(25)], window=10)
    assert m.tp == 2


def test_track_ids_are_ignored():
    m = match_events([ev(100, tid=7)], [ev(100, tid=3)], window=0)
    assert m.tp == 1


def test_empty_inputs():
    m = match_events([], [], window=15)
    assert (m.tp, m.fp, m.fn) == (0, 0, 0)
    assert m.precision == 1.0 and m.recall == 1.0


def test_summarize_counts_and_errors():
    pred = [ev(10), ev(50), ev(90, "cross_out")]
    gt = [ev(12), ev(91, "cross_out"), ev(300, "cross_out")]
    s = summarize(pred, gt, window=15, line_names=["door"])["lines"]["door"]
    assert (s["gt_in"], s["pred_in"], s["gt_out"], s["pred_out"]) == (1, 2, 2, 1)
    assert s["abs_err_total"] == 0  # 3 vs 3: equal totals can hide errors ...
    assert (s["tp"], s["fp"], s["fn"]) == (2, 1, 1)  # ... which event matching exposes


def vev(frame, vis, kind="cross_in"):
    return Event(frame, 1, kind, "door", confidence=vis)


def test_ignored_gt_is_never_fn():
    m = match_events([], [vev(100, 0.0), vev(200, 0.9)], window=15, ignore=lambda e: e.confidence < 0.25)
    assert (m.tp, m.fp, m.fn) == (0, 0, 1)


def test_prediction_on_ignored_gt_is_not_fp():
    m = match_events([vev(101, None)], [vev(100, 0.0)], window=15, ignore=lambda e: e.confidence < 0.25)
    assert (m.tp, m.fp, m.fn, m.ignored) == (0, 0, 0, 1)


def test_visible_gt_is_matched_before_ignored_gt():
    # pred at 100 is closest to the ignored GT at 101, but must be used for the visible GT at 110
    m = match_events([vev(100, None)], [vev(101, 0.0), vev(110, 0.8)], window=15, ignore=lambda e: e.confidence < 0.25)
    assert (m.tp, m.fp, m.fn, m.ignored) == (1, 0, 0, 0)


def test_summarize_reports_visible_metrics():
    s = summarize([vev(10, None)], [vev(12, 0.9), vev(50, 0.0)], 15, ["door"], min_gt_visibility=0.25)
    r = s["lines"]["door"]
    assert (r["tp"], r["fn"]) == (1, 1)  # strict: the occluded crossing is a miss
    assert (r["vis_gt"], r["vis_tp"], r["vis_fn"], r["vis_f1"]) == (1, 1, 0, 1.0)
