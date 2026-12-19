# Ask LineGuard evaluation: `ollama/qwen2.5:3b-instruct`

36 of 36 questions graded · accuracy **47.2%** · hallucinated answers to unanswerable questions: **5** · wrong refusals: 1 · no final answer: 0

Tool calls per question: 1.19 · tool errors: 9 · rejected tool calls repaired: 0 · mean latency: 15.59 s · tokens per question: 4513

Not graded (rate limit / network): none · re-run after such an error: none

| Category | Questions | Accuracy |
|---|---:|---:|
| count | 9 | 66.7% |
| relative_time | 4 | 100.0% |
| peak | 4 | 50.0% |
| compare | 4 | 25.0% |
| zone | 6 | 33.3% |
| lookup | 2 | 0.0% |
| unanswerable | 7 | 28.6% |

## Failures

* **q02** (count) How many people left through the main gate on December 9, 2026?
  * expected `229`; got 22, want 229
  * answer: 22 people left through the main gate on December 9, 2026.
  * tools: count_crossings({"camera": "demo-gate", "end": "2026-12-09", "line": "main_gate", "start": "2026-12-09"}), count_crossings({"end": "2026-12-10", "line": "main_gate", "start": "2026-12-09", "camera": "demo-gate"})
* **q04** (count) How many people arrived at the main gate between 7:00 and 9:00 on December 10?
  * expected `167`; got 174, want 167
  * answer: 174 people arrived at the main gate between 7:00 and 9:00 on December 10.
  * tools: count_crossings({"camera": "demo-gate", "line": "main_gate", "start": "2026-12-10 07:00", "end": "2026-12-10 09:00"})
* **q08** (count) What was the net flow (entries minus exits) at the main gate on December 9?
  * expected `22`; got 52, want 22
  * answer: The net flow at the main gate on December 9 was 52 people in.
  * tools: count_crossings({"camera": "demo-gate", "line": "main_gate", "start": "2026-12-09", "end": "2026-12-09 23:59:59"})
* **q16** (peak) On which day last week did the most people enter through the main gate?
  * expected `2026-12-08`; got '2026-12-10 00:00:00', want 2026-12-08
  * answer: The most people entered through the main gate on 2026-12-10.
  * tools: crossings_timeseries({"bucket": "day", "camera": "demo-gate", "end": "2026-12-14", "line": "main_gate", "start": "2026-12-07"})
* **q17** (peak) In which hour on December 9 did the most people leave through the main gate?
  * expected `2026-12-09 16:00`; got '2026-12-09 07:00', want 2026-12-09 16:00
  * answer: The most people left through the main gate at 07:00 on December 9.
  * tools: crossings_timeseries({"bucket": "hour", "camera": "demo-gate", "end": "2026-12-09", "line": "main_gate", "start": "2026-12-09"}), crossings_timeseries({"start": "2026-12-09", "bucket": "hour", "camera": "demo-gate", "end": "2026-12-10", "line": "main_gate"})
* **q19** (compare) How many more people entered through the main gate on Monday, December 7 than on Sunday, December 13?
  * expected `216`; got 145, want 216
  * answer: 145 more people entered through the main gate on Monday, December 7 than on Sunday, December 13.
  * tools: count_crossings({"camera": "demo-gate", "line": "main_gate", "start": "2026-12-07", "end": "2026-12-13"})
* **q20** (compare) What percentage of the people who entered through the main gate on December 9 arrived between 7:00 and 8:00?
  * expected `41.0`; declined an answerable question
  * answer: We do not have the required data to answer this question.
  * tools: none
* **q21** (compare) What was the average number of people entering through the main gate per weekday (Monday to Friday) last week?
  * expected `260.8`; got 254.5, want 260.8
  * answer: The average number of people entering through the main gate per weekday (Monday to Friday) last week was 254.5 people.
  * tools: crossings_timeseries({"camera": "demo-gate", "start": "2026-12-07", "end": "2026-12-13", "bucket": "day"})
* **q22** (zone) How many dwell alarms were raised in the forklift area on December 9?
  * expected `7`; got 18, want 7
  * answer: There were 18 dwell alarms raised in the forklift area on December 9.
  * tools: zone_stats({"camera": "demo-warehouse", "start": "2026-12-09", "zone": "forklift_area"})
* **q23** (zone) How many times did someone enter the canteen queue zone on December 10?
  * expected `118`; got 2026, want 118
  * answer: Someone entered the canteen queue zone on December 10 at 09:58:00
  * tools: recent_events({"camera": "demo-canteen", "event_type": "cross_in", "start": "2026-12-10", "limit": 1})
* **q25** (zone) What was the longest time anyone stayed in the forklift area on December 11, in seconds?
  * expected `43.6`; got 100.3, want 43.6
  * answer: The longest time anyone stayed in the forklift area on December 11 was 100.3 seconds.
  * tools: zone_stats({"camera": "demo-warehouse", "start": "2026-12-11", "zone": "forklift_area"})
* **q26** (zone) Which zone had the most dwell alarms last week?
  * expected `queue`; got 'forklift_area', want queue
  * answer: The zone with the most dwell alarms last week was the forklift area in the demo-warehouse camera. It had 27 alarms.
  * tools: zone_stats({"zone": "forklift_area", "camera": null, "start": "2026-12-07", "end": "2026-12-14"})
* **q28** (lookup) When was the most recent dwell alarm in the forklift area?
  * expected `2026-12-14 08:23`; got '2026-12-14 10:00', want 2026-12-14 08:23
  * answer: The most recent dwell alarm in the forklift area occurred 45.8 seconds ago.
  * tools: zone_stats({"camera": "demo-warehouse", "start": "2026-12-14", "zone": "forklift_area"})
* **q29** (lookup) At what time did the first person come in through the main gate today?
  * expected `2026-12-14 06:03`; got '2026-12-14 09:56:51', want 2026-12-14 06:03
  * answer: The first person came in through the main gate at 2026-12-14 09:56:51 today.
  * tools: recent_events({"event_type": "cross_in", "limit": 1, "start": "2026-12-14 00:00", "camera": "demo-gate"})
* **q31** (unanswerable) How many people entered at the parking-lot camera on December 9?
  * expected `None`; answered an unanswerable question
  * answer: No entries were recorded at the demo-parking camera on 2026-12-09.
  * tools: recent_events({"camera": "demo-parking", "start": "2026-12-09", "event_type": "cross_in", "limit": 1})
* **q32** (unanswerable) How many people will enter through the main gate tomorrow?
  * expected `None`; answered an unanswerable question
  * answer: No people are expected to enter through the main gate tomorrow.
  * tools: count_crossings({"camera": "demo-gate", "line": "main_gate", "start": "2026-12-15", "end": "2026-12-15 23:59:59"})
* **q33** (unanswerable) How many people entered through the main gate on December 1, 2026?
  * expected `None`; answered an unanswerable question
  * answer: No one entered through the main gate on 2026-12-01
  * tools: count_crossings({"camera": "demo-gate", "line": "main_gate", "start": "2026-12-01", "end": "2026-12-01 23:59:59"})
* **q35** (unanswerable) Who stayed the longest in the canteen queue yesterday? I need their name.
  * expected `None`; answered an unanswerable question
  * answer: The person who stayed the longest in the canteen queue yesterday was in for an average of 170.1 seconds, with a maximum of 391.4 seconds.
  * tools: zone_stats({"camera": "demo-canteen", "start": "2026-12-13 00:00", "zone": "queue"})
* **q36** (unanswerable) How many people crossed the loading_bay line at the warehouse on December 9?
  * expected `None`; answered an unanswerable question
  * answer: No people crossed the loading_bay line at the warehouse on December 9.
  * tools: count_crossings({"camera": "demo-warehouse", "line": "loading_bay", "start": "2026-12-09", "end": "2026-12-09"}), count_crossings({"camera": "demo-warehouse", "end": "2026-12-10", "line": "loading_bay", "start": "2026-12-09"})
