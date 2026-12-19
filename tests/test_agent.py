import json
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from lineguard import ask_eval
from lineguard.agent import Agent, AskResult, run_tool
from lineguard.demo_data import NOW, generate, seed
from lineguard.llm import Completion, LLMConfigError, OpenAICompatible, model_from_env
from lineguard.queries import QueryError


@pytest.fixture(scope="module")
def evts():
    return generate()


@pytest.fixture(scope="module")
def engine(evts):
    eng = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    seed(eng, evts)
    return eng


def call(name, **args):
    return {"id": f"c-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class Scripted:
    """A fake chat model that replays a fixed list of assistant messages and records what it was sent."""

    name = "scripted/test"

    def __init__(self, *messages):
        self.messages = list(messages)
        self.seen = []
        self.choices = []

    def complete(self, messages, tools, tool_choice="auto"):
        self.seen.append([dict(m) for m in messages])
        self.choices.append(tool_choice)
        return Completion(self.messages.pop(0), {"prompt_tokens": 10, "completion_tokens": 2})


def test_agent_runs_tools_and_returns_final_answer(engine):
    model = Scripted(
        {
            "content": None,
            "tool_calls": [call("count_crossings", camera="demo-gate", start="2026-12-08", end="2026-12-09")],
        },
        {
            "content": None,
            "tool_calls": [call("final_answer", answer="283 people entered.", value="283", answerable=True)],
        },
    )
    res = Agent(engine, model).ask("How many entered on Dec 8?", now=NOW)
    assert (res.value, res.answerable, res.steps, res.error) == ("283", True, 2, None)
    assert res.tool_calls[0].result["in"] == 283
    assert (res.prompt_tokens, res.completion_tokens) == (20, 4)
    tool_msg = model.seen[1][-1]
    assert tool_msg["role"] == "tool" and json.loads(tool_msg["content"])["in"] == 283


def test_tool_errors_go_back_to_the_model(engine):
    model = Scripted(
        {"tool_calls": [call("count_crossings", start="Dec 8")]},
        {"tool_calls": [call("final_answer", answer="no", value="", answerable=False)]},
    )
    res = Agent(engine, model).ask("q", now=NOW)
    assert res.tool_calls[0].error and "ISO date" in res.tool_calls[0].error
    assert "error" in json.loads(model.seen[1][-1]["content"])


def test_json_text_tool_call_is_accepted(engine):
    text = '```json\n{"name": "final_answer", "arguments": {"answer": "a", "value": "1", "answerable": true}}\n```'
    res = Agent(engine, Scripted({"content": text})).ask("q", now=NOW)
    assert (res.value, res.answerable) == ("1", True)


def test_plain_text_is_nudged_then_accepted_without_value(engine):
    model = Scripted({"content": ""}, {"content": "About 300."}, {"content": "About 300."})
    res = Agent(engine, model).ask("q", now=NOW)
    assert res.answerable is None and res.answer == "About 300."
    assert model.seen[1][-1]["content"].startswith("Please call final_answer")
    assert model.choices == ["auto", "required", "required"]


def test_step_limit(engine):
    loop = [{"tool_calls": [call("list_cameras")]} for _ in range(3)]
    res = Agent(engine, Scripted(*loop), max_steps=3).ask("q", now=NOW)
    assert res.error == "no final answer after 3 steps"


def test_system_prompt_resolves_relative_dates_and_lists_cameras(engine):
    p = Agent(engine, Scripted()).system_prompt(datetime(2026, 12, 14, 10, 0))
    assert "yesterday: 2026-12-13 00:00 to 2026-12-14 00:00" in p
    assert "last week (weeks start on Monday): 2026-12-07 00:00 to 2026-12-14 00:00" in p
    assert "demo-warehouse: lines ['dock_door'], zones ['forklift_area']" in p


def test_run_tool_validation(engine):
    with pytest.raises(QueryError):
        run_tool(engine, "drop_table", {})
    with pytest.raises(QueryError):
        run_tool(engine, "count_crossings", {"start": "2026-12-09", "end": "2026-12-08"})
    with pytest.raises(QueryError):
        run_tool(engine, "recent_events", {"limit": 500})
    with pytest.raises(QueryError):
        run_tool(engine, "recent_events", {"order": "random"})
    ts = run_tool(engine, "crossings_timeseries", {"camera": "demo-gate", "start": "2026-12-07", "end": "2026-12-14"})
    assert ts["row_count"] > 60 and len(ts["rows"]) == 60 and "note" in ts


def test_answer_key_agrees_with_sql_tools(engine, evts):
    """The answer key is computed in Python; the tools in SQL. They must agree."""
    q = {x["id"]: x for x in ask_eval.build_questions(evts)}
    c = run_tool(engine, "count_crossings", {"camera": "demo-gate", "start": "2026-12-08", "end": "2026-12-09"})
    assert c["in"] == q["q01"]["expected"]["value"]
    ts = run_tool(engine, "crossings_timeseries", {"camera": "demo-gate", "start": "2026-12-10", "end": "2026-12-11"})
    assert ts["busiest_bucket"]["bucket"].startswith(q["q14"]["expected"]["value"][:13])
    z = run_tool(engine, "zone_stats", {"zone": "queue", "start": "2026-12-08", "end": "2026-12-09"})["zones"][0]
    assert z["avg_dwell_s"] == q["q24"]["expected"]["value"]
    first = run_tool(
        engine,
        "recent_events",
        {"camera": "demo-gate", "event_type": "cross_in", "start": "2026-12-14", "limit": 1, "order": "Oldest"},
    )["events"][0]
    assert first["ts"].startswith(q["q29"]["expected"]["value"])
    newest = run_tool(engine, "recent_events", {"event_type": "zone_alarm", "name": "forklift_area", "limit": 1})
    assert newest["events"][0]["ts"].startswith(q["q28"]["expected"]["value"])
    assert len(q) == 36 and sum(x["category"] == "unanswerable" for x in q.values()) == 7


def _res(value="", answerable=True):
    return AskResult(question="q", value=value, answerable=answerable)


@pytest.mark.parametrize(
    "expected, res, ok",
    [
        ({"type": "int", "value": 283}, _res("283"), True),
        ({"type": "int", "value": 1426}, _res("1,426 people"), True),
        ({"type": "int", "value": 283}, _res("282"), False),
        ({"type": "float", "value": 190.5}, _res("191"), True),
        ({"type": "float", "value": 41.0}, _res("41.2%"), True),
        ({"type": "hour", "value": "2026-12-10 15:00"}, _res("2026-12-10 15:00"), True),
        ({"type": "hour", "value": "2026-12-10 15:00"}, _res("15:00-16:00"), True),
        ({"type": "hour", "value": "2026-12-10 15:00"}, _res("2026-12-10 16:00"), False),
        ({"type": "minute", "value": "2026-12-14 06:03"}, _res("06:03"), True),
        ({"type": "date", "value": "2026-12-08"}, _res("Tuesday"), True),
        ({"type": "label", "value": "demo-canteen"}, _res("canteen"), True),
        ({"type": "label", "value": "demo-canteen"}, _res("demo-warehouse"), False),
        ({"type": "refuse", "value": None}, _res("", answerable=False), True),
        ({"type": "refuse", "value": None}, _res("12"), False),
        ({"type": "int", "value": 5}, _res("", answerable=False), False),
        ({"type": "int", "value": 5}, _res("5", answerable=None), False),
    ],
)
def test_grade(expected, res, ok):
    assert ask_eval.grade(expected, res)[0] is ok


def test_eval_report(engine, evts, tmp_path):
    questions = [q for q in ask_eval.build_questions(evts) if q["id"] in ("q01", "q30")]
    model = Scripted(
        {"tool_calls": [call("final_answer", answer="x", value="283", answerable=True)]},
        {"tool_calls": [call("final_answer", answer="x", value="7", answerable=True)]},  # hallucination
    )
    rows = ask_eval.run(Agent(engine, model), questions)
    path, s = ask_eval.write_report(rows, tmp_path)
    assert s["accuracy"] == 0.5 and s["hallucinated_answers"] == 1 and s["wrong_refusals"] == 0
    assert "q30" in path.read_text(encoding="utf-8")


def test_model_from_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env here
    for var in ("LINEGUARD_LLM_PROVIDER", "LINEGUARD_LLM_MODEL", "LINEGUARD_LLM_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    assert model_from_env().name == "ollama/qwen2.5:7b-instruct"
    with pytest.raises(LLMConfigError, match="GROQ_API_KEY"):
        model_from_env("groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    m = model_from_env("groq", "some-model")
    assert (m.name, m.api_key) == ("groq/some-model", "test-key")
    with pytest.raises(LLMConfigError):
        model_from_env("nope")


def test_openai_compatible_client_retries_and_sends_tools():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers.get("Authorization"), body))
            if len(seen) == 1:
                self.send_response(429)
                self.send_header("Retry-After", "0")
                self.end_headers()
                return
            out = json.dumps({"choices": [{"message": {"content": "hi"}}], "usage": {"prompt_tokens": 3}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = OpenAICompatible(f"http://127.0.0.1:{server.server_port}/v1", "m", "k")
        comp = client.complete([{"role": "user", "content": "x"}], [{"type": "function"}])
    finally:
        server.shutdown()
    assert comp.message["content"] == "hi" and comp.usage["prompt_tokens"] == 3
    assert len(seen) == 2 and seen[1][0] == "/v1/chat/completions" and seen[1][1] == "Bearer k"
    assert seen[1][2]["tools"] == [{"type": "function"}] and seen[1][2]["temperature"] == 0.0


@pytest.mark.parametrize(
    "raw, name",
    [
        ("functions.final_answer", "final_answer"),
        ("count Crossings", "count_crossings"),
        ("recent_event", "recent_events"),
        ("drop_tables", "drop_tables"),
    ],
)
def test_normalize_tool_name(raw, name):
    from lineguard.agent import normalize_tool_name

    assert normalize_tool_name(raw) == name


def test_prefixed_final_answer_is_accepted(engine):
    res = Agent(
        engine, Scripted({"tool_calls": [call("functions.final_answer", answer="a", value="3", answerable=True)]})
    ).ask("q", now=NOW)
    assert (res.value, res.answerable) == ("3", True)


def test_rejected_tool_call_is_reported_back_and_retried(engine):
    from lineguard.llm import LLMGenerationError

    class Rejecting(Scripted):
        def complete(self, messages, tools, tool_choice="auto"):
            if not self.choices:
                self.choices.append(tool_choice)
                raise LLMGenerationError("attempted to call tool 'count Crossings' which was not in request.tools")
            return super().complete(messages, tools, tool_choice)

    model = Rejecting({"tool_calls": [call("final_answer", answer="a", value="1", answerable=True)]})
    res = Agent(engine, model).ask("q", now=NOW)
    assert res.value == "1" and res.repairs == 1
    assert "count Crossings" in model.seen[0][-1]["content"] and "count_crossings" in model.seen[0][-1]["content"]


def test_infra_errors_are_not_graded_and_can_be_merged(engine, evts, tmp_path):
    qs = [q for q in ask_eval.build_questions(evts) if q["id"] in ("q01", "q02")]
    ok = {"tool_calls": [call("final_answer", answer="x", value="283", answerable=True)]}

    class Flaky(Scripted):
        def complete(self, messages, tools, tool_choice="auto"):
            from lineguard.llm import LLMError

            if len(self.seen) == 1:
                self.seen.append(messages)
                raise LLMError("groq/m: HTTP 429: rate limit")
            return super().complete(messages, tools, tool_choice)

    rows = ask_eval.run(Agent(engine, Flaky(ok)), qs)
    s = ask_eval.summarize(rows)
    assert s["graded"] == 1 and s["not_graded_infra_errors"] == ["q02"] and s["accuracy"] == 1.0
    retry = ask_eval.run(
        Agent(engine, Scripted({"tool_calls": [call("final_answer", answer="x", value="0", answerable=True)]})),
        [rows[1]],
    )
    merged = ask_eval.merge_retry(rows, retry)
    s = ask_eval.summarize(merged)
    assert [r["id"] for r in merged] == ["q01", "q02"] and merged[1]["attempts"] == 2
    assert s["graded"] == 2 and s["re_run_after_infra_error"] == ["q02"] and s["accuracy"] == 0.5
    only_errors = ask_eval.run(Agent(engine, Flaky(ok)), qs)[1:]  # nothing graded: accuracy is None
    path, s = ask_eval.write_report(only_errors, tmp_path, suffix="_subset")
    assert s["accuracy"] is None and path.name.endswith("_subset.md") and "n/a" in path.read_text(encoding="utf-8")
