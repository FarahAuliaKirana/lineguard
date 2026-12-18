# Ask LineGuard evaluation: `groq/openai/gpt-oss-20b`

33 of 36 questions graded, accuracy **97.0%**, hallucinated answers to unanswerable questions: **0**, wrong refusals: 0, no final answer: 0

Tool calls per question: 0.91, tool errors: 0, rejected tool calls repaired: 8, mean latency: 19.65 s, tokens per question: 3879

Not graded (rate limit / network): q24, q25, q26, re-run after such an error: q12, q22, q24, q25, q26

| Category | Questions | Accuracy |
|---|---:|---:|
| count | 9 | 100.0% |
| relative_time | 4 | 100.0% |
| peak | 4 | 100.0% |
| compare | 4 | 100.0% |
| zone | 3 | 100.0% |
| lookup | 2 | 50.0% |
| unanswerable | 7 | 100.0% |

## Failures

* **q29** (lookup) At what time did the first person come in through the main gate today?
  * expected `2026-12-14 06:03`; got '2026-12-14 08:28:13', want 2026-12-14 06:03
  * answer: The first person entered through the main gate today at 2026-12-14 08:28:13.
  * tools: recent_events({"camera": "demo-gate", "end": "2026-12-14 10:00", "event_type": "cross_in", "limit": 50, "name": "main_gate", "start": "2026-12-14 00:00"})
