"""Event-level evaluation of predicted events against ground-truth events.

A predicted event matches a GT event when both have the same line/zone name and
event type and their frames differ by at most ``window`` frames. Matching is
one-to-one and greedy on the frame difference (smallest gaps first). Track ids
are ignored on purpose: an ID switch should not hide a correct count.

GT events can be marked as *ignored* (e.g. the person is fully occluded in the
annotation when crossing, so no camera could see it). Predictions are matched to
the non-ignored GT first; leftover predictions that fall on an ignored GT event
are neither TP nor FP, and ignored GT events are never FN. This mirrors how
MOTChallenge handles annotated-but-unobservable objects.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from lineguard.counter import Event


@dataclass(frozen=True)
class MatchResult:
    tp: int
    fp: int
    fn: int
    pairs: tuple[tuple[Event, Event], ...]  # (pred, gt)
    false_positives: tuple[Event, ...]
    false_negatives: tuple[Event, ...]
    ignored: int = 0  # predictions absorbed by ignored GT events

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def _greedy(P: list[Event], G: list[Event], window: int) -> list[tuple[int, int]]:
    candidates = sorted(
        (abs(p.frame - g.frame), i, j)
        for i, p in enumerate(P)
        for j, g in enumerate(G)
        if abs(p.frame - g.frame) <= window
    )
    used_p: set[int] = set()
    used_g: set[int] = set()
    out = []
    for _, i, j in candidates:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        out.append((i, j))
    return out


def match_events(
    pred: Iterable[Event],
    gt: Iterable[Event],
    window: int = 15,
    ignore: Callable[[Event], bool] | None = None,
) -> MatchResult:
    by_key_pred: dict[tuple[str, str], list[Event]] = defaultdict(list)
    by_key_gt: dict[tuple[str, str], list[Event]] = defaultdict(list)
    for e in pred:
        by_key_pred[(e.name, e.event_type)].append(e)
    for e in gt:
        by_key_gt[(e.name, e.event_type)].append(e)

    pairs: list[tuple[Event, Event]] = []
    fps: list[Event] = []
    fns: list[Event] = []
    ignored = 0
    for key in sorted(set(by_key_pred) | set(by_key_gt)):
        P, G = by_key_pred.get(key, []), by_key_gt.get(key, [])
        G_keep = [g for g in G if not (ignore and ignore(g))]
        G_ign = [g for g in G if ignore and ignore(g)]
        matched = _greedy(P, G_keep, window)
        pairs += [(P[i], G_keep[j]) for i, j in matched]
        left = [p for i, p in enumerate(P) if i not in {i for i, _ in matched}]
        absorbed = {i for i, _ in _greedy(left, G_ign, window)}
        ignored += len(absorbed)
        fps += [p for i, p in enumerate(left) if i not in absorbed]
        used_g = {j for _, j in matched}
        fns += [g for j, g in enumerate(G_keep) if j not in used_g]
    return MatchResult(len(pairs), len(fps), len(fns), tuple(pairs), tuple(fps), tuple(fns), ignored)


def count_by_type(events: Iterable[Event], name: str | None = None) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for e in events:
        if name is None or e.name == name:
            counts[e.event_type] += 1
    return dict(counts)


def summarize(
    pred: list[Event],
    gt: list[Event],
    window: int = 15,
    line_names: Iterable[str] = (),
    zone_names: Iterable[str] = (),
    min_gt_visibility: float | None = None,
) -> dict:
    """Per-line count error and event P/R/F1, plus zone_enter P/R/F1, as plain dicts.

    GT events carry the annotated visibility in ``confidence``. With
    ``min_gt_visibility`` set, a second set of metrics (``vis_*``) ignores GT
    events whose person was less visible than that when the event happened.
    """
    out: dict = {"window": window, "min_gt_visibility": min_gt_visibility, "lines": {}, "zones": {}}

    def ign(e: Event) -> bool:
        return e.confidence is not None and e.confidence < (min_gt_visibility or 0.0)

    def add_vis(row: dict, p: list[Event], g: list[Event]) -> None:
        if min_gt_visibility is None:
            return
        mv = match_events(p, g, window, ignore=ign)
        row.update(
            vis_gt=sum(not ign(e) for e in g),
            vis_tp=mv.tp,
            vis_fp=mv.fp,
            vis_fn=mv.fn,
            vis_ignored=mv.ignored,
            vis_precision=mv.precision,
            vis_recall=mv.recall,
            vis_f1=mv.f1,
        )

    for name in line_names:
        p = [e for e in pred if e.name == name and e.event_type.startswith("cross_")]
        g = [e for e in gt if e.name == name and e.event_type.startswith("cross_")]
        pc, gc = count_by_type(p), count_by_type(g)
        row: dict = {}
        for d in ("in", "out"):
            k = f"cross_{d}"
            row[f"gt_{d}"] = gc.get(k, 0)
            row[f"pred_{d}"] = pc.get(k, 0)
        row["gt_total"] = row["gt_in"] + row["gt_out"]
        row["pred_total"] = row["pred_in"] + row["pred_out"]
        for d in ("in", "out", "total"):
            row[f"abs_err_{d}"] = abs(row[f"pred_{d}"] - row[f"gt_{d}"])
        row["rel_err_total"] = row["abs_err_total"] / row["gt_total"] if row["gt_total"] else None
        m = match_events(p, g, window)
        row.update(tp=m.tp, fp=m.fp, fn=m.fn, precision=m.precision, recall=m.recall, f1=m.f1)
        add_vis(row, p, g)
        out["lines"][name] = row
    for name in zone_names:
        p = [e for e in pred if e.name == name and e.event_type == "zone_enter"]
        g = [e for e in gt if e.name == name and e.event_type == "zone_enter"]
        m = match_events(p, g, window)
        row = dict(
            gt_enter=len(g),
            pred_enter=len(p),
            tp=m.tp,
            fp=m.fp,
            fn=m.fn,
            precision=m.precision,
            recall=m.recall,
            f1=m.f1,
        )
        add_vis(row, p, g)
        out["zones"][name] = row
    return out
