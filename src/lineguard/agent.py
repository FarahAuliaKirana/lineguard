"""Ask LineGuard: answer natural-language questions about the event database with an LLM agent.

The model never writes SQL. It can only call a handful of read-only tools that
wrap `lineguard.queries` (validated parameters, bounded results), and it must
finish with a `final_answer` call that carries a machine-checkable value, so the
agent can be scored automatically (see `lineguard.ask_eval`).
"""

from __future__ import annotations

import difflib
import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy.engine import Engine

from lineguard import queries
from lineguard.llm import ChatModel, LLMError, LLMGenerationError

MAX_ROWS = 60  # rows of a list result sent back to the model

_TIME = {
    "type": "string",
    "description": "ISO date or datetime, e.g. '2026-12-10' or '2026-12-10 16:00'. start is inclusive, end exclusive.",
}
_CAMERA = {"type": "string", "description": "camera_id exactly as listed in the catalog; omit for all cameras"}


def _fn(name: str, description: str, properties: dict, required: list[str] | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required or []},
        },
    }


TOOLS: list[dict] = [
    _fn("list_cameras", "Cameras with their counting lines, zones and the time range covered by the data.", {}),
    _fn(
        "count_crossings",
        "Total number of people crossing a counting line: 'in' (entering), 'out' (leaving) and total.",
        {
            "camera": _CAMERA,
            "line": {"type": "string", "description": "line name; omit for all lines of the camera"},
            "start": _TIME,
            "end": _TIME,
        },
    ),
    _fn(
        "crossings_timeseries",
        "Crossings per time bucket (in / out per camera and line), plus the busiest bucket overall.",
        {
            "camera": _CAMERA,
            "line": {"type": "string"},
            "start": _TIME,
            "end": _TIME,
            "bucket": {"type": "string", "enum": list(queries.BUCKETS), "description": "default 'hour'"},
        },
    ),
    _fn(
        "zone_stats",
        "Per zone: number of entries, exits, dwell-time alarms, and average / maximum dwell time in seconds.",
        {"camera": _CAMERA, "zone": {"type": "string"}, "start": _TIME, "end": _TIME},
    ),
    _fn(
        "recent_events",
        "Individual events (at most 50), newest first by default. Use order='oldest' for the first "
        "events in a time range, e.g. the first arrival of a day.",
        {
            "camera": _CAMERA,
            "event_type": {"type": "string", "enum": list(queries.EVENT_TYPES)},
            "name": {"type": "string", "description": "line or zone name"},
            "start": _TIME,
            "end": _TIME,
            "limit": {"type": "integer", "description": "1-50, default 10"},
            "order": {"type": "string", "enum": list(queries.ORDERS), "description": "default 'newest'"},
        },
    ),
    _fn(
        "final_answer",
        "Give the final answer to the user. Call this exactly once, at the end.",
        {
            "answer": {"type": "string", "description": "one or two sentences for the user, citing the numbers used"},
            "value": {
                "type": "string",
                "description": "the single number or label asked for, as text: e.g. '42', '17.5', "
                "'2026-12-10 17:00', 'demo-gate'. Empty string if the question cannot be answered.",
            },
            "answerable": {
                "type": "boolean",
                "description": "false if the data cannot answer the question (unknown camera, not people, "
                "outside the recorded time range, or information the system does not record)",
            },
        },
        ["answer", "value", "answerable"],
    ),
]

SYSTEM_PROMPT = """You are Ask LineGuard, an assistant for site supervisors. LineGuard counts people \
crossing virtual lines and monitors virtual zones on CCTV cameras, and stores every event in a database.

Current local time: {now} ({weekday}). Relative dates, already resolved for you:
- today: {today} 00:00 to now; yesterday: {yesterday} 00:00 to {today} 00:00
- last week (weeks start on Monday): {lw_start} 00:00 to {lw_end} 00:00

Camera catalog:
{catalog}

Rules:
- Answer only from tool results. Never guess or estimate a number.
- Time ranges are [start, end): a whole day D is start=D 00:00, end=D+1 00:00; "between 16:00 and 18:00" \
is start 16:00, end 18:00.
- On a line, "in" = people entering / arriving, "out" = people leaving / exiting. "Crossings" or "passed" \
means in + out. "Net" means in - out.
- Hours are reported as the bucket start, e.g. '2026-12-10 17:00' for 17:00-18:00.
- LineGuard only detects people. It does not record vehicles, identities, faces, PPE or anything not in \
the catalog. If the question needs such data, a camera or zone that is not in the catalog, or a time \
outside the recorded range (including the future), call final_answer with answerable=false and explain why.
- Finish by calling final_answer exactly once."""


@dataclass
class ToolCall:
    name: str
    arguments: dict
    result: Any = None
    error: str | None = None


@dataclass
class AskResult:
    question: str
    answer: str = ""
    value: str = ""
    answerable: bool | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    steps: int = 0
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    repairs: int = 0  # tool calls the provider rejected and the model had to redo
    error: str | None = None
    model: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_time(value: Any, name: str) -> datetime | None:
    if value in (None, ""):
        return None
    try:
        return datetime.fromisoformat(str(value).strip().replace("T", " "))
    except ValueError as exc:
        raise queries.QueryError(f"{name}: expected an ISO date like 2026-12-10 or 2026-12-10 16:00") from exc


def _text(value: Any) -> str | None:
    return str(value).strip() if value not in (None, "") else None


def _truncate(rows: list[dict]) -> dict:
    out: dict = {"rows": rows[:MAX_ROWS], "row_count": len(rows)}
    if len(rows) > MAX_ROWS:
        out["note"] = f"only the first {MAX_ROWS} rows are shown; narrow the time range or use count_crossings"
    return out


def run_tool(engine: Engine, name: str, args: dict) -> Any:
    """Execute one read-only tool call; raises QueryError on bad arguments."""
    camera = _text(args.get("camera"))
    start, end = _parse_time(args.get("start"), "start"), _parse_time(args.get("end"), "end")
    if name == "list_cameras":
        return {"cameras": queries.list_cameras(engine)}
    if name == "count_crossings":
        return queries.count_crossings(engine, camera, _text(args.get("line")), start, end)
    if name == "crossings_timeseries":
        rows = queries.crossings_timeseries(
            engine, camera, _text(args.get("line")), start, end, _text(args.get("bucket")) or "hour"
        )
        totals: dict[str, int] = {}
        for r in rows:
            totals[r["bucket"]] = totals.get(r["bucket"], 0) + r["in"] + r["out"]
        out = _truncate(rows)
        if totals:
            peak = max(totals, key=lambda b: (totals[b], b))
            out["busiest_bucket"] = {"bucket": peak, "crossings": totals[peak]}
        return out
    if name == "zone_stats":
        return {"zones": queries.zone_stats(engine, camera, _text(args.get("zone")), start, end)}
    if name == "recent_events":
        limit = int(args.get("limit") or 10)
        if not 1 <= limit <= 50:
            raise queries.QueryError("limit must be between 1 and 50")
        rows = queries.recent_events(
            engine,
            limit,
            camera,
            _text(args.get("event_type")),
            _text(args.get("name")),
            start,
            end,
            (_text(args.get("order")) or "newest").lower(),
        )
        return {"events": rows}
    raise queries.QueryError(f"unknown tool {name!r}")


def _tool_calls_from(message: dict) -> list[dict]:
    """Native tool calls, or a single call written as JSON text (some small local models do that)."""
    calls = message.get("tool_calls") or []
    if calls:
        return calls
    content = (message.get("content") or "").strip().removeprefix("```json").removesuffix("```").strip()
    if content.startswith("{"):
        try:
            obj = json.loads(content)
        except json.JSONDecodeError:
            return []
        if isinstance(obj, dict) and "name" in obj:
            args = obj.get("arguments", obj.get("parameters", {}))
            args = args if isinstance(args, str) else json.dumps(args)
            return [{"id": "inline-0", "type": "function", "function": {"name": obj["name"], "arguments": args}}]
    return []


TOOL_NAMES = [t["function"]["name"] for t in TOOLS]


def normalize_tool_name(name: str) -> str:
    """Map near-miss tool names from models to real ones: 'functions.final_answer' (a prompt-format
    prefix leaking out of gpt-oss), 'Count Crossings', 'recent_event'. Unknown names are returned as is."""
    n = name.strip().rsplit(".", 1)[-1].lower().replace(" ", "_").replace("-", "_")
    if n in TOOL_NAMES:
        return n
    close = difflib.get_close_matches(n, TOOL_NAMES, n=1, cutoff=0.8)
    return close[0] if close else name


class Agent:
    def __init__(self, engine: Engine, model: ChatModel, max_steps: int = 8) -> None:
        self.engine = engine
        self.model = model
        self.max_steps = max_steps

    def system_prompt(self, now: datetime) -> str:
        catalog = "\n".join(
            f"- {c['camera_id']}: lines {c['lines'] or 'none'}, zones {c['zones'] or 'none'}, "
            f"data from {c['first_event']} to {c['last_event']}"
            for c in queries.list_cameras(self.engine)
        )
        today = now.replace(hour=0, minute=0, second=0)
        week = today - timedelta(days=today.weekday())
        return SYSTEM_PROMPT.format(
            now=now.strftime("%Y-%m-%d %H:%M"),
            weekday=now.strftime("%A"),
            today=f"{today:%Y-%m-%d}",
            yesterday=f"{today - timedelta(days=1):%Y-%m-%d}",
            lw_start=f"{week - timedelta(days=7):%Y-%m-%d}",
            lw_end=f"{week:%Y-%m-%d}",
            catalog=catalog or "- (no data yet)",
        )

    def ask(self, question: str, now: datetime | None = None) -> AskResult:
        now = (now or datetime.now()).replace(microsecond=0)
        res = AskResult(question=question, model=getattr(self.model, "name", ""))
        messages: list[dict] = [
            {"role": "system", "content": self.system_prompt(now)},
            {"role": "user", "content": question},
        ]
        t0 = time.perf_counter()
        nudges = repairs = 0
        try:
            for _ in range(self.max_steps):
                res.steps += 1
                try:
                    comp = self.model.complete(messages, TOOLS, "required" if nudges else "auto")
                except LLMGenerationError as exc:
                    # the provider rejected the model's tool call (bad name, bad JSON): tell the model, retry
                    if repairs == 2:
                        raise
                    repairs += 1
                    res.repairs += 1
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Your last tool call was rejected: {exc}. "
                            f"Call one of these tools with its exact name: {', '.join(TOOL_NAMES)}.",
                        }
                    )
                    continue
                res.prompt_tokens += int(comp.usage.get("prompt_tokens") or 0)
                res.completion_tokens += int(comp.usage.get("completion_tokens") or 0)
                calls = _tool_calls_from(comp.message)
                if not calls:
                    if nudges == 2:  # still plain text: accept it, but it carries no checkable value
                        res.answer = comp.message.get("content") or ""
                        break
                    nudges += 1
                    messages.append({"role": "assistant", "content": comp.message.get("content") or ""})
                    messages.append({"role": "user", "content": "Please call final_answer with your answer."})
                    continue
                messages.append({"role": "assistant", "content": comp.message.get("content"), "tool_calls": calls})
                done = False
                for i, call in enumerate(calls):
                    fn = call.get("function", {})
                    name = normalize_tool_name(fn.get("name", ""))
                    raw = fn.get("arguments") or {}
                    try:
                        args = json.loads(raw) if isinstance(raw, str) else dict(raw)
                    except json.JSONDecodeError:
                        args = {}
                    tc = ToolCall(name, args)
                    res.tool_calls.append(tc)
                    if name == "final_answer":
                        res.answer = str(args.get("answer", ""))
                        res.value = str(args.get("value", "") if args.get("value") is not None else "")
                        a = args.get("answerable", True)
                        res.answerable = a if isinstance(a, bool) else str(a).lower() != "false"
                        tc.result = "ok"
                        done = True
                        content = "ok"
                    else:
                        try:
                            tc.result = run_tool(self.engine, name, args)
                            content = json.dumps(tc.result, default=str)
                        except (queries.QueryError, ValueError, TypeError) as exc:
                            tc.error = str(exc)
                            content = json.dumps({"error": str(exc)})
                    messages.append({"role": "tool", "tool_call_id": call.get("id") or f"call-{i}", "content": content})
                if done:
                    break
            else:
                res.error = f"no final answer after {self.max_steps} steps"
        except LLMError as exc:
            res.error = str(exc)
        res.latency_s = round(time.perf_counter() - t0, 2)
        return res
