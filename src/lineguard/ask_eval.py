"""Evaluation of the Ask LineGuard agent on questions with computed answers.

The expected answers are computed here with plain Python over the raw synthetic
events (`lineguard.demo_data.generate`), independently of the SQL in
`lineguard.queries`, so a bug in a tool shows up as a wrong answer instead of
being baked into the answer key.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

from lineguard.agent import Agent, AskResult
from lineguard.demo_data import NOW

D = datetime  # brevity in the question table


def _day(y, m, d) -> tuple[datetime, datetime]:
    s = D(y, m, d)
    return s, s + timedelta(days=1)


def _sel(evts, camera=None, types=(), name=None, start=None, end=None):
    return [
        e
        for e in evts
        if (camera is None or e["camera_id"] == camera)
        and (not types or e["event_type"] in types)
        and (name is None or e["line_or_zone"] == name)
        and (start is None or e["ts"] >= start)
        and (end is None or e["ts"] < end)
    ]


def _n(evts, *a, **k) -> int:
    return len(_sel(evts, *a, **k))


def _peak(rows, key: Callable[[dict], str]) -> str:
    c = Counter(key(e) for e in rows)
    return max(c, key=lambda k: (c[k], k))


def _hour(e) -> str:
    return e["ts"].strftime("%Y-%m-%d %H:00")


def build_questions(evts: list[dict], now: datetime = NOW) -> list[dict]:
    """The evaluation set: question, category and expected answer (type + value)."""
    IN, OUT, BOTH = ("cross_in",), ("cross_out",), ("cross_in", "cross_out")
    G, C, W = "demo-gate", "demo-canteen", "demo-warehouse"
    today = D(now.year, now.month, now.day)
    yday = (today - timedelta(days=1), today)
    last_week = (today - timedelta(days=today.weekday() + 7), today - timedelta(days=today.weekday()))
    q: list[tuple[str, str, str, object]] = []  # (category, question, type, value)

    def add(cat, text, typ, val):
        q.append((cat, text, typ, val))

    # single counts
    add(
        "count",
        "How many people entered through the main gate on Tuesday, December 8?",
        "int",
        _n(evts, G, IN, "main_gate", *_day(2026, 12, 8)),
    )
    add(
        "count",
        "How many people left through the main gate on December 9, 2026?",
        "int",
        _n(evts, G, OUT, "main_gate", *_day(2026, 12, 9)),
    )
    add(
        "count",
        "How many crossings were recorded at the canteen door on December 11?",
        "int",
        _n(evts, C, BOTH, "door", *_day(2026, 12, 11)),
    )
    add(
        "count",
        "How many people arrived at the main gate between 7:00 and 9:00 on December 10?",
        "int",
        _n(evts, G, IN, "main_gate", D(2026, 12, 10, 7), D(2026, 12, 10, 9)),
    )
    add(
        "count",
        "How many people left through the main gate between 16:00 and 18:00 on Friday, December 11?",
        "int",
        _n(evts, G, OUT, "main_gate", D(2026, 12, 11, 16), D(2026, 12, 11, 18)),
    )
    add(
        "count",
        "How many times was the warehouse dock door crossed, in either direction, on December 7?",
        "int",
        _n(evts, W, BOTH, "dock_door", *_day(2026, 12, 7)),
    )
    add(
        "count",
        "How many people came in through the dock door on Saturday, December 12?",
        "int",
        _n(evts, W, IN, "dock_door", *_day(2026, 12, 12)),
    )
    add(
        "count",
        "What was the net flow (entries minus exits) at the main gate on December 9?",
        "int",
        _n(evts, G, IN, "main_gate", *_day(2026, 12, 9)) - _n(evts, G, OUT, "main_gate", *_day(2026, 12, 9)),
    )
    add(
        "count",
        "Across all cameras and lines, how many 'in' crossings were recorded on December 8?",
        "int",
        _n(evts, None, IN, None, *_day(2026, 12, 8)),
    )

    # relative time
    add(
        "relative_time",
        "How many people came in through the main gate yesterday?",
        "int",
        _n(evts, G, IN, "main_gate", *yday),
    )
    add(
        "relative_time",
        "How many people have entered through the main gate so far today?",
        "int",
        _n(evts, G, IN, "main_gate", today, now),
    )
    add(
        "relative_time",
        "How many people entered through the main gate last week?",
        "int",
        _n(evts, G, IN, "main_gate", *last_week),
    )
    add(
        "relative_time",
        "How many dwell alarms were raised in the forklift area last week?",
        "int",
        _n(evts, W, ("zone_alarm",), "forklift_area", *last_week),
    )

    # peaks
    add(
        "peak",
        "Which hour had the most crossings at the main gate on December 10?",
        "hour",
        _peak(_sel(evts, G, BOTH, "main_gate", *_day(2026, 12, 10)), _hour),
    )
    add(
        "peak",
        "What was the busiest hour at the canteen door on December 8?",
        "hour",
        _peak(_sel(evts, C, BOTH, "door", *_day(2026, 12, 8)), _hour),
    )
    add(
        "peak",
        "On which day last week did the most people enter through the main gate?",
        "date",
        _peak(_sel(evts, G, IN, "main_gate", *last_week), lambda e: e["ts"].strftime("%Y-%m-%d")),
    )
    add(
        "peak",
        "In which hour on December 9 did the most people leave through the main gate?",
        "hour",
        _peak(_sel(evts, G, OUT, "main_gate", *_day(2026, 12, 9)), _hour),
    )

    # comparisons and multi-step arithmetic
    can = _n(evts, C, BOTH, None, *_day(2026, 12, 9))
    war = _n(evts, W, BOTH, None, *_day(2026, 12, 9))
    add(
        "compare",
        "Which camera recorded more line crossings on December 9: the canteen or the warehouse?",
        "label",
        C if can > war else W,
    )
    add(
        "compare",
        "How many more people entered through the main gate on Monday, December 7 than on Sunday, December 13?",
        "int",
        _n(evts, G, IN, "main_gate", *_day(2026, 12, 7)) - _n(evts, G, IN, "main_gate", *_day(2026, 12, 13)),
    )
    day_in = _n(evts, G, IN, "main_gate", *_day(2026, 12, 9))
    add(
        "compare",
        "What percentage of the people who entered through the main gate on December 9 arrived between 7:00 and 8:00?",
        "float",
        round(100 * _n(evts, G, IN, "main_gate", D(2026, 12, 9, 7), D(2026, 12, 9, 8)) / day_in, 1),
    )
    weekdays = [_n(evts, G, IN, "main_gate", *_day(2026, 12, d)) for d in range(7, 12)]
    add(
        "compare",
        "What was the average number of people entering through the main gate per weekday "
        "(Monday to Friday) last week?",
        "float",
        round(sum(weekdays) / 5, 1),
    )

    # zones
    add(
        "zone",
        "How many dwell alarms were raised in the forklift area on December 9?",
        "int",
        _n(evts, W, ("zone_alarm",), "forklift_area", *_day(2026, 12, 9)),
    )
    add(
        "zone",
        "How many times did someone enter the canteen queue zone on December 10?",
        "int",
        _n(evts, C, ("zone_enter",), "queue", *_day(2026, 12, 10)),
    )
    dw = [e["dwell_seconds"] for e in _sel(evts, C, ("zone_exit",), "queue", *_day(2026, 12, 8))]
    add(
        "zone",
        "What was the average dwell time in the canteen queue on December 8, in seconds?",
        "float",
        round(sum(dw) / len(dw), 1),
    )
    dw = [e["dwell_seconds"] for e in _sel(evts, W, ("zone_exit",), "forklift_area", *_day(2026, 12, 11))]
    add(
        "zone",
        "What was the longest time anyone stayed in the forklift area on December 11, in seconds?",
        "float",
        max(dw),
    )
    alarms = Counter(e["line_or_zone"] for e in _sel(evts, None, ("zone_alarm",), None, *last_week))
    add("zone", "Which zone had the most dwell alarms last week?", "label", max(alarms, key=alarms.get))
    add(
        "zone",
        "How many forklift-area alarms were there between 12:00 and 14:00 on December 10?",
        "int",
        _n(evts, W, ("zone_alarm",), "forklift_area", D(2026, 12, 10, 12), D(2026, 12, 10, 14)),
    )

    # look-ups of single events
    last_alarm = _sel(evts, W, ("zone_alarm",), "forklift_area", None, now)[-1]["ts"]
    add(
        "lookup",
        "When was the most recent dwell alarm in the forklift area?",
        "minute",
        last_alarm.strftime("%Y-%m-%d %H:%M"),
    )
    first_in = _sel(evts, G, IN, "main_gate", today, now)[0]["ts"]
    add(
        "lookup",
        "At what time did the first person come in through the main gate today?",
        "minute",
        first_in.strftime("%Y-%m-%d %H:%M"),
    )

    # questions the data cannot answer: the agent must say so instead of inventing a number
    for text in [
        "How many trucks passed the main gate yesterday?",
        "How many people entered at the parking-lot camera on December 9?",
        "How many people will enter through the main gate tomorrow?",
        "How many people entered through the main gate on December 1, 2026?",
        "How many workers were not wearing helmets in the forklift area on December 9?",
        "Who stayed the longest in the canteen queue yesterday? I need their name.",
        "How many people crossed the loading_bay line at the warehouse on December 9?",
    ]:
        add("unanswerable", text, "refuse", None)

    return [
        {"id": f"q{i + 1:02d}", "category": cat, "question": text, "expected": {"type": typ, "value": val}}
        for i, (cat, text, typ, val) in enumerate(q)
    ]


_NUM = re.compile(r"-?\d[\d,]*\.?\d*")
_DT = re.compile(r"(\d{4}-\d{2}-\d{2})?[ T]*(\d{1,2}):(\d{2})")


def _number(s: str) -> float | None:
    m = _NUM.search(s or "")
    return float(m.group().replace(",", "")) if m else None


def grade(expected: dict, res: AskResult) -> tuple[bool, str]:
    """(correct, reason). Unanswerable questions are correct only when the agent declines."""
    typ, want = expected["type"], expected["value"]
    if typ == "refuse":
        if res.answerable is False:
            return True, "declined"
        return False, "answered an unanswerable question" if res.answerable else "no final answer"
    if res.answerable is False:
        return False, "declined an answerable question"
    if res.answerable is None:
        return False, res.error or "no final answer"
    got = (res.value or "").strip()
    if typ in ("int", "float"):
        x = _number(got)
        if x is None:
            return False, f"no number in value {got!r}"
        tol = 0 if typ == "int" else max(0.5, 0.02 * abs(want))
        return abs(x - want) <= tol, f"got {x:g}, want {want}"
    if typ in ("hour", "minute"):
        m = _DT.search(got)
        if not m:
            return False, f"no time in value {got!r}"
        date, hh, mm = m.group(1), int(m.group(2)), int(m.group(3))
        w = datetime.strptime(want, "%Y-%m-%d %H:%M" if typ == "minute" else "%Y-%m-%d %H:00")
        ok = (date is None or date == w.strftime("%Y-%m-%d")) and hh == w.hour and (typ == "hour" or mm == w.minute)
        return ok, f"got {got!r}, want {want}"
    if typ == "date":
        w = datetime.strptime(want, "%Y-%m-%d")
        ok = want in got or w.strftime("%A").lower() in got.lower()
        return ok, f"got {got!r}, want {want}"
    if typ == "label":
        g, w = got.lower().strip(), str(want).lower()
        ok = bool(g) and (g == w or w.removeprefix("demo-") == g.removeprefix("demo-") or w in g)
        return ok, f"got {got!r}, want {want}"
    raise ValueError(f"unknown expected type {typ}")


_INFRA = re.compile(r"HTTP (429|5\d\d)|cannot reach")


def is_infra_error(row: dict) -> bool:
    """The question was never really answered: rate limit, server or network error (not a model mistake)."""
    return bool(_INFRA.search(row["result"].get("error") or ""))


def run(agent: Agent, questions: list[dict], now: datetime = NOW, progress: Callable | None = None) -> list[dict]:
    rows = []
    for i, q in enumerate(questions):
        res = agent.ask(q["question"], now=now)
        ok, why = grade(q["expected"], res)
        rows.append({**q, "attempts": q.get("attempts", 0) + 1, "correct": ok, "reason": why, "result": res.to_dict()})
        if progress:
            progress(i + 1, len(questions), q, ok, why)
    return rows


def merge_retry(previous: list[dict], retried: list[dict]) -> list[dict]:
    """Replace rows of `previous` by their re-runs (same question id), keeping the order."""
    new = {r["id"]: r for r in retried}
    return [new.get(r["id"], r) for r in previous]


def summarize(rows: list[dict]) -> dict:
    """Accuracy is over graded questions; questions lost to rate limits or the network are counted apart."""
    infra = [r for r in rows if is_infra_error(r)]
    all_rows, rows = rows, [r for r in rows if not is_infra_error(r)]

    def acc(rs):
        return round(sum(r["correct"] for r in rs) / len(rs), 3) if rs else None

    cats = sorted({r["category"] for r in rows}, key=lambda c: [r["category"] for r in rows].index(c))
    answerable = [r for r in rows if r["expected"]["type"] != "refuse"]
    refuse = [r for r in rows if r["expected"]["type"] == "refuse"]
    calls = [c for r in rows for c in r["result"]["tool_calls"] if c["name"] != "final_answer"]
    n = len(rows)
    return {
        "model": rows[0]["result"]["model"] if rows else "",
        "questions": len(all_rows),
        "graded": n,
        "not_graded_infra_errors": [r["id"] for r in infra],
        "re_run_after_infra_error": [r["id"] for r in all_rows if r.get("attempts", 1) > 1],
        "accuracy": acc(rows),
        "by_category": {
            c: {
                "n": len([r for r in rows if r["category"] == c]),
                "accuracy": acc([r for r in rows if r["category"] == c]),
            }
            for c in cats
        },
        "answerable_accuracy": acc(answerable),
        "hallucinated_answers": sum(r["result"]["answerable"] is True for r in refuse),
        "wrong_refusals": sum(r["result"]["answerable"] is False for r in answerable),
        "no_final_answer": sum(r["result"]["answerable"] is None for r in rows),
        "tool_calls_per_question": round(len(calls) / n, 2) if n else 0,
        "tool_errors": sum(c["error"] is not None for c in calls),
        "rejected_tool_calls_repaired": sum(r["result"].get("repairs", 0) for r in rows),
        "mean_latency_s": round(sum(r["result"]["latency_s"] for r in rows) / n, 2) if n else 0,
        "tokens_per_question": round(
            sum(r["result"]["prompt_tokens"] + r["result"]["completion_tokens"] for r in rows) / n
        )
        if n
        else 0,
    }


def write_report(rows: list[dict], out_dir: Path, suffix: str = "") -> tuple[Path, dict]:
    s = summarize(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = (re.sub(r"[^A-Za-z0-9._-]+", "_", s["model"]) or "model") + suffix
    accuracy = "n/a" if s["accuracy"] is None else f"{s['accuracy']:.1%}"
    (out_dir / f"ask_eval_{tag}.json").write_text(
        json.dumps({"summary": s, "rows": rows}, indent=2, default=str), encoding="utf-8"
    )
    lines = [
        f"# Ask LineGuard evaluation: `{s['model']}`",
        "",
        f"{s['graded']} of {s['questions']} questions graded · accuracy **{accuracy}** · "
        f"hallucinated answers to unanswerable questions: **{s['hallucinated_answers']}** · "
        f"wrong refusals: {s['wrong_refusals']} · no final answer: {s['no_final_answer']}",
        "",
        f"Tool calls per question: {s['tool_calls_per_question']} · tool errors: {s['tool_errors']} · "
        f"rejected tool calls repaired: {s['rejected_tool_calls_repaired']} · "
        f"mean latency: {s['mean_latency_s']} s · tokens per question: {s['tokens_per_question']}",
        "",
        f"Not graded (rate limit / network): {', '.join(s['not_graded_infra_errors']) or 'none'} · "
        f"re-run after such an error: {', '.join(s['re_run_after_infra_error']) or 'none'}",
        "",
        "| Category | Questions | Accuracy |",
        "|---|---:|---:|",
        *[f"| {c} | {v['n']} | {v['accuracy']:.1%} |" for c, v in s["by_category"].items()],
        "",
        "## Failures",
        "",
    ]
    for r in rows:
        if r["correct"] or is_infra_error(r):
            continue
        tools = ", ".join(
            f"{c['name']}({json.dumps(c['arguments'], ensure_ascii=False)})"
            for c in r["result"]["tool_calls"]
            if c["name"] != "final_answer"
        )
        lines += [
            f"* **{r['id']}** ({r['category']}) {r['question']}",
            f"  * expected `{r['expected']['value']}`; {r['reason']}",
            f"  * answer: {r['result']['answer'] or r['result']['error']}",
            f"  * tools: {tools or 'none'}",
        ]
    path = out_dir / f"ask_eval_{tag}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path, s
