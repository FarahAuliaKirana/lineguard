# LineGuard

**People counting and zone-intrusion alerts for CCTV, measured against annotated ground truth instead of eyeballed.**

[![CI](https://github.com/FarahAuliaKirana/lineguard/actions/workflows/ci.yml/badge.svg)](https://github.com/FarahAuliaKirana/lineguard/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/detector-YOLOv8-111F68)
![ByteTrack](https://img.shields.io/badge/tracker-ByteTrack-5A5A5A)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![MySQL](https://img.shields.io/badge/storage-MySQL%208-4479A1?logo=mysql&logoColor=white)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue)](LICENSE)

![LineGuard on MOT17-04: tracked people, three counting lines with in/out counters, and a dwell zone](docs/demo.gif)

LineGuard watches a video stream, tracks every person, and turns the tracks into
events: **crossings of virtual lines** (`cross_in` / `cross_out`) and **visits to
virtual zones** (`zone_enter` / `zone_exit`, plus `zone_alarm` when someone stays
too long). Events are written to MySQL in batches and served by a FastAPI service.

Most line-counter demos stop at a video that *looks* right. LineGuard asks **how
right it is**: it derives the true crossings from the MOT17 annotations, scores
every predicted event against them, tunes on one sequence, and reports on two it
has never seen, failure cases included.

## At a glance

| | |
|---|---|
| **Held-out accuracy** | crossing-event **F1 0.873 / 0.867** on MOT17-04 / MOT17-09, total count within **7.5 % / 2.4 %** |
| **Jitter robustness** | with 2 px of detector jitter, false crossings drop from **28 to 1.4** thanks to hysteresis |
| **Speed** | **16.5–17 FPS** end-to-end on 1080p with ~37 people per frame (RTX 3050 Laptop GPU) |
| **Honest by design** | tuned on one sequence, frozen, reported on two; strict *and* occlusion-aware metrics; failure cases rendered |
| **Production pieces** | batched MySQL sink, REST API, Docker Compose, YAML config per camera, webcam / RTSP input |
| **Ask LineGuard** | an LLM agent answers supervisors' questions through 5 read-only tools, no text-to-SQL: **35 of 36** questions right and **0 of 7** trick questions answered with an invented number (gpt-oss-20b) |
| **Tested** | 92 unit and end-to-end tests run in CI without a GPU, a model, an LLM or the dataset |

## What makes it different

| | Typical YOLO line-counter demo | LineGuard |
|---|---|---|
| Is the count right? | "looks right" in a video | scored against **123 annotated crossings** |
| Where does the truth come from? | nowhere | **derived automatically** from MOT17 identity tracks with the same counting code |
| Tuning | on the demo clip | on **MOT17-02 only**, then frozen for MOT17-04 / -09 |
| Jitter at the line | double counts | **hysteresis** (dead band + persistence), proven with a **controlled jitter test** |
| Occluded people | ignored | **strict** metric (all people) and **visible-GT** metric (people ≥ 25 % visible) side by side |
| Counting a person on the line extension | often counted | only crossings of the **segment** count |
| Failures | hidden | **rendered and explained** (ID switches at occluders, full occlusion, boxes cut by the frame) |
| Output | an overlay video | events in **MySQL** + **REST API** + overlay video |
| Asking questions | write SQL, or let an LLM write it | an **LLM agent with read-only tools**, scored on 36 questions with computed answers, including questions it must refuse |

## Contents

[Results](#results) · [How it works](#how-it-works) · [Evaluation method](#evaluation-method) ·
[Ablation](#ablation) · [Failure cases](#failure-cases) · [Speed](#speed) · [Ask LineGuard](#ask-lineguard-questions-in-plain-english) ·
[Quickstart](#quickstart) · [Project structure](#project-structure) · [Roadmap](#roadmap) ·
[Limitations](#limitations) · [Data and license](#data-and-license)

## Results

Final configuration: YOLOv8s at 1280 px, ByteTrack, confidence 0.25, feet
(bottom-center) anchor, 5 px / 2-frame hysteresis. Chosen on MOT17-02, then
frozen. An event matches when line, direction and time (±15 frames = 0.5 s)
agree. Every number below is produced by `lineguard report` / `lineguard ablate`.

| Sequence | Role | GT crossings | Predicted | Total error | Σ per-line error | Event F1 | Visible-GT F1 | Zone enters GT / pred | Zone-enter F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MOT17-02 | tuning | 28 | 20 | 8 (28.6%) | 10 (35.7%) | 0.708 | 0.867 | 20 / 50 | 0.429 |
| MOT17-04 | **held-out** | 53 | 57 | 4 (7.5%) | 6 (11.3%) | **0.873** | 0.879 | 13 / 46 | 0.373 |
| MOT17-09 | **held-out** | 42 | 41 | 1 (2.4%) | 9 (21.4%) | **0.867** | 0.921 | 3 / 4 | 0.857 |

* **Event F1** is strict: every annotated crossing counts, including people the
  annotation marks as fully hidden behind someone else at that moment.
  **Visible-GT F1** ignores GT crossings whose person is less than 25 % visible
  (threshold fixed on MOT17-02); predictions that land on such a crossing are
  neither rewarded nor punished.
* **Total error** can hide mistakes that cancel between lines (MOT17-09: total
  error 1, but 9 when summed per line), so both are reported.
* The tuning sequence MOT17-02 is the hardest: its `far` line runs through a crowd
  where 8 of 10 annotated crossings are fully occluded (visibility 0), which is
  why strict and visible-GT F1 differ so much there.
* **Zones are the weak spot.** In the two crowded zones (benches, storefront) the
  system reports 2.5–3.5× more entries than happened, because every ID switch
  inside a zone looks like a new person walking in. See [Failure cases](#failure-cases).

## How it works

```mermaid
flowchart LR
    S["Video file · image folder<br/>webcam · RTSP"] --> D["YOLOv8<br/>person detector"]
    D --> T["ByteTrack<br/>track ids"]
    T --> A["Anchor point<br/>(feet = box bottom-center)"]
    A --> L["LineCounter<br/>side of line · hysteresis<br/>segment test · once per direction"]
    A --> Z["ZoneMonitor<br/>enter · exit · dwell · alarm"]
    L --> E(("events"))
    Z --> E
    E --> C["CSV"]
    E --> M[("MySQL<br/>batched inserts")]
    E --> V["annotated video"]
    M --> API["FastAPI<br/>/counts · /events · /health"]
```

* **Anchor point.** Each box is reduced to its **bottom-center**, where the feet
  touch the ground, because that is where a person crosses a line painted on the
  floor. (The ablation shows what happens with the box center instead.)
* **Side of line.** The sign of the 2D cross product `(b − a) × (p − a)` says on
  which side of the directed line `a → b` the point `p` is. Moving from the
  left-hand to the right-hand side (as drawn on screen) is `cross_in`.
* **Hysteresis.** Boxes jitter by a few pixels from frame to frame, so a person
  standing on the line would be counted again and again. A point closer than
  `min_distance` pixels to the line is in a dead band and never changes the side,
  and a side change must hold for `min_frames` consecutive frames.
* **Segment, not line.** A side change only counts if the path from the last
  confirmed position to the new one intersects the *segment* `a–b`, not its
  infinite extension.
* **Once per direction.** Each track counts at most once per direction per line.
* **Zones.** Point-in-polygon with the same frame debounce. `zone_exit` carries
  the dwell time, and `zone_alarm` fires once when dwell exceeds `alarm_after_s`.

## Evaluation method

![Ground-truth foot trajectories of MOT17-02, -04 and -09 with the virtual lines and zones used for evaluation](docs/gt_trajectories.jpg)

*Ground-truth foot trajectories (one colour per person) with the counting lines (amber) and zones (blue) of each sequence.*

1. **Ground-truth crossings without manual counting.** MOT17 annotates a box and a
   persistent identity for every pedestrian in every frame. Running the counting
   logic on those annotated tracks gives "who crossed which line, in which
   direction, at which frame". The GT reference is **fixed** (feet anchor, no
   debounce, because annotated tracks do not jitter), so an ablation changes only
   the predictions, never the answer key.
2. **Event matching.** A predicted event matches a GT event with the same line and
   direction when their frames differ by at most ±15 frames (0.5 s). Matching is
   one-to-one, greedy on the frame gap. Track ids are ignored, so an ID switch is
   only penalised if it changes the events.
3. **Metrics.** Count error (per sequence and summed per line) plus event
   precision / recall / F1, strict and visible-GT. Count error alone can hide
   mistakes (a false positive and a miss cancel out); event matching exposes them.
4. **No tuning on the test data.** Thresholds and model choices are fixed on
   **MOT17-02** and reported unchanged on **MOT17-04** and **MOT17-09**.
5. **Speed.** End-to-end FPS per stage (decode, detect + track, event logic) on GPU
   and CPU.

## Ablation

One factor changed at a time from the final configuration. Crossing-event F1 over
all lines (strict); predicted / GT totals in brackets where they explain the change.

| Factor | Value | MOT17-02 (tuning) | MOT17-04 | MOT17-09 |
|---|---|---:|---:|---:|
| **final** | yolov8s · ByteTrack · bottom-center · mild hysteresis · conf 0.25 | **0.708** | **0.873** | **0.867** |
| model | yolov8n | 0.667 | 0.826 | 0.878 |
| tracker | ByteTrack, 90-frame buffer | 0.708 | 0.873 | 0.854 |
| tracker | BoT-SORT | 0.708 | 0.873 | 0.854 |
| anchor | box center | 0.293 | 0.082 | 0.089 (3 / 42) |
| hysteresis | off | 0.735 | 0.797 (70 / 53) | 0.871 |
| hysteresis | strong (10 px, 3 frames) | 0.636 | 0.835 | 0.815 |
| conf | 0.1 | 0.735 | 0.865 | 0.867 |
| conf | 0.4 | 0.667 | 0.817 | 0.825 |
| conf | 0.5 | 0.667 | 0.836 | 0.810 |

Full table with precision, recall, visible-GT F1 and zone F1: [`docs/ablation.md`](docs/ablation.md).

* **The anchor point matters most.** The box center sits about half a body above
  the floor, so it crosses a floor line much later (MOT17-04) or misses a short
  line segment entirely (MOT17-09: 3 of 42).
* **Hysteresis.** Without it, MOT17-04 over-counts by 32 % (70 vs 53) because
  boxes jitter around the line in the crowd. A *mild* setting removes that; a
  *strong* one starts to delay or drop real crossings of slow walkers.
* **Detector and tracker.** yolov8s beats yolov8n on the two crowded scenes. The
  tracker variants change at most one event: with clips of 17.5–35 s, the
  difference between them is below what this data can resolve.
* **Confidence.** Raising the threshold to 0.4–0.5 lowers F1 on all three clips:
  partly hidden people drop out, which either splits their tracks into pieces that
  are counted twice (MOT17-04: 62 predicted vs 53) or loses the crossing
  (MOT17-09). Ultralytics drops detections below `conf` *before* tracking, so a
  high value also starves ByteTrack's second, low-score association stage.

### Hysteresis under controlled jitter

The ablation only shows the jitter the real detector happens to produce. To
isolate the counting logic, [`scripts/jitter_stress.py`](scripts/jitter_stress.py)
adds Gaussian noise of σ pixels to every corner of the clean GT boxes,
independently per frame, keeps the identities, and compares the crossings on the
noisy tracks with the clean ones.

![Line chart: crossing-event F1 versus jitter. Mild hysteresis stays at 0.96–0.99; without hysteresis F1 falls to 0.69 at 8 px, and to 0.27 without the once-per-direction rule](docs/jitter_stress.png)

| Hysteresis | σ = 0 px | σ = 2 px | σ = 4 px | σ = 8 px |
|---|---:|---:|---:|---:|
| off | 0.0 FP / F1 1.000 | 28.2 FP / F1 0.883 | 55.4 FP / F1 0.795 | 86.8 FP / F1 0.685 |
| off, no once-per-direction | 0.0 FP / F1 1.000 | 88.4 FP / F1 0.733 | 259.2 FP / F1 0.486 | 669.0 FP / F1 0.268 |
| **mild (5 px, 2 frames)** | 2.0 FP / F1 0.975 | 1.4 FP / F1 0.980 | 0.2 FP / F1 0.992 | 9.0 FP / F1 0.957 |
| strong (10 px, 3 frames) | 19.0 FP / F1 0.826 | 17.0 FP / F1 0.844 | 14.8 FP / F1 0.866 | 8.4 FP / F1 0.924 |

*123 GT crossings over 3 sequences, mean false crossings (FP) per seed over 5 seeds.*

The strong setting is worse at σ = 0 because it *delays* events past the ±0.5 s
window for people who walk slowly near the line: with a ±2 s window it matches
117 of the 123 GT crossings.

## Failure cases

Rendered with [`scripts/failure_cases.py`](scripts/failure_cases.py): green =
predicted boxes and track ids, white = GT boxes, amber = counting line, red dot =
anchor of the event.

**MOT17-04** (night street, elevated camera)

![MOT17-04 failure cases](docs/failures_mot17-04.png)

* **Occluders on the line → ID switches → double counts.** Most errors on the
  `far` line sit next to the lamp post and the flower basket. A person hidden for
  a few frames comes back with a new id; the new track crosses again and is
  counted again (FP), or the old track ends before the crossing (FN).
* **Start of the clip.** A person already standing on the `mid` line in frame 3
  has no "before" side yet, so the crossing cannot be confirmed (FN).

**MOT17-09** (shopping street, camera at head height)

![MOT17-09 failure cases](docs/failures_mot17-09.png)

* **Full occlusion by someone close to the camera.** Most misses happen while a
  passer-by in the foreground covers the person (annotated visibility 0.0–0.2).
  No detector can see these, which is why visible-GT F1 (0.92) is higher than
  strict F1 (0.87).
* **Box cut by the bottom of the frame.** People walking right in front of the
  lens have truncated boxes, so the "feet" point sticks to the image border and
  jumps when the box changes, which produces false crossings.

**Zones (all sequences).** Zone entries are over-counted in crowds for the same
reason as the double counts: each new track id inside the zone is a new visit.
An option `entry_requires_outside` (count an entry only for tracks first seen
outside the zone) is implemented and tested, but on MOT17-02 it also removed most
GT entries (people already inside at the start), so it is off by default.

## Speed

Measured with [`scripts/bench.py`](scripts/bench.py) on MOT17-04 (1920×1080, 45
annotated and ~37 tracked people per frame) on a Lenovo LOQ laptop: RTX 3050 6 GB
Laptop GPU (performance mode), Ryzen 7 7735HS, torch 2.14.1 + CUDA 13.0. GPU runs:
300 frames after a 20-frame warm-up; the final configuration was measured twice
(43.9 and 44.3 ms). CPU runs: 60 frames. Background load during the runs:
OneDrive sync and one training job using about one core.

| Device | Model | Input | Detect + track | Pipeline FPS (decode + detect + track + events) |
|---|---|---:|---:|---:|
| GPU | **yolov8s (final)** | **1280** | **44 ms** | **16.5–17.0** |
| GPU | yolov8n | 1280 | 37 ms | 19.0 |
| GPU | yolov8s | 640 | 29 ms | 22.1 |
| GPU | yolov8n | 640 | 31 ms | 21.2 |
| CPU | yolov8s | 1280 | 398 ms | 2.4 |
| CPU | yolov8n | 1280 | 163 ms | 5.6 |
| CPU | yolov8n | 640 | 58 ms | 13.9 |

* JPEG decoding costs ~14 ms per 1080p frame and the event logic ~1 ms. Drawing
  the annotated frame adds another 13–16 ms when a video is saved.
* On the GPU, yolov8n and yolov8s run at the same speed at 640 px and GPU
  utilisation peaks around 50 %: the pipeline is most likely bound by CPU-side
  work (decode, pre/post-processing, tracking ~37 people), not by the model.
* The final configuration is **not real-time for a 30 FPS 1080p stream on this
  laptop** (~17 FPS). For live use, process every second frame or use 640 px
  input. The accuracy of the 640 px setting has **not** been evaluated here.

## Ask LineGuard: questions in plain English

A supervisor should not need SQL to ask "when was the gate busiest yesterday?".
Ask LineGuard is an LLM agent on top of the event database:

```text
$ lineguard ask --demo "Which hour had the most crossings at the main gate on December 10?"
  -> crossings_timeseries({"bucket": "hour", "camera": "demo-gate", "line": "main_gate",
                           "start": "2026-12-10", "end": "2026-12-11"})
The hour with the most crossings at the main gate on December 10 was 15:00–16:00, with 154 total crossings.

$ lineguard ask --demo "How many workers were not wearing helmets in the forklift area on December 9?"
I'm sorry, but LineGuard does not record whether workers are wearing helmets, so I can't provide that information.
```

*(Answers copied from the evaluation run below.)*

```mermaid
flowchart LR
    Q["question"] --> A["LLM agent<br/>system prompt: camera catalog,<br/>resolved dates, rules"]
    A -- "tool call (JSON)" --> T["5 read-only tools<br/>validated, bounded"]
    T --> DB[("events")]
    T -- "result / error" --> A
    A --> F["final_answer<br/>text · value · answerable"]
```

**Design choices**

* **Tools, not text-to-SQL.** The model can only call `list_cameras`,
  `count_crossings`, `crossings_timeseries`, `zone_stats` and `recent_events`.
  They wrap the same parameterised queries as the REST API ([`queries.py`](src/lineguard/queries.py)):
  no SQL injection, no unbounded scans, and every call is logged.
* **A checkable answer.** The agent must finish with `final_answer(answer, value,
  answerable)`, so every answer can be scored automatically, and "I can't answer
  that" is an explicit, measurable outcome.
* **Grounding in the prompt.** The system prompt lists the cameras, lines, zones
  and the time range of the data, and resolves "yesterday" and "last week" to
  concrete dates, so the model does not do calendar arithmetic.
* **Any model.** One small client for the OpenAI-compatible API covers Ollama
  (local), Groq, Gemini, DeepSeek and OpenRouter ([`llm.py`](src/lineguard/llm.py)); switching is a `.env` change.
* **Robust loop.** Errors from tools go back to the model; tool calls the provider
  rejects (wrong name, broken JSON) are reported back so the model can fix them;
  near-miss names are normalised; a model that answers in plain text is asked
  again with a forced tool call; rate limits and network resets are retried.

**Evaluation.** [`lineguard ask-eval`](src/lineguard/ask_eval.py) asks 36 questions
([`evals/ask_questions.jsonl`](evals/ask_questions.jsonl)) about a **synthetic** week of
events from three demo cameras (a gate, a canteen, a warehouse with a restricted forklift
area; generated by [`demo_data.py`](src/lineguard/demo_data.py), because the MOT17 clips
last only seconds). The expected answers are computed in plain Python from the raw events,
independently of the SQL in the tools, so a bug in a tool shows up as a wrong answer.
Seven questions cannot be answered from the data (trucks, helmets, a person's name, an
unknown camera or line, tomorrow, a date before the recordings) and count as correct only
if the agent declines.

| Model (provider) | Graded | Accuracy | Trick questions answered with a number | Wrong refusals | Rejected tool calls repaired |
|---|---:|---:|---:|---:|---:|
| gpt-oss-20b (Groq) | 36 / 36 | **97.2 %** (35 / 36) | **0 / 7** | 0 | 11 |
| Qwen2.5 3B Instruct (Ollama, local RTX 3050) | 36 / 36 | 47.2 % (17 / 36) | 5 / 7 | 1 | 0 |

gpt-oss-20b per category: counts 9/9, relative dates 4/4, peaks 4/4, comparisons and
percentages 4/4, zones 6/6, unanswerable 7/7, single-event look-ups 1/2. Full reports:
[`docs/ask_eval_gpt-oss-20b.md`](docs/ask_eval_gpt-oss-20b.md),
[`docs/ask_eval_qwen2.5-3b.md`](docs/ask_eval_qwen2.5-3b.md).

* **A small local model is not enough yet.** Qwen2.5 3B runs fully on a 6 GB laptop GPU
  (15.6 s per question, no data leaves the machine) but gets 47.2 %. Its mistakes are
  in the arguments, not the tool names: a day queried as `start == end` or with no
  `end` (9 tool errors), a whole week summed where one day was asked, an event count
  answered with a timestamp. Worse, it answered 5 of the 7 trick questions with a
  number, including tomorrow's traffic and a person's name. Relative dates, which the
  system prompt resolves, were 4/4. The tools and prompt are identical for both models.

* **Rate limits are not graded as answers.** Five questions (q12, q22, q24–q26) first
  hit Groq's free-tier limit of 100 requests per model per day or a network reset.
  Such questions are reported as not graded, never as correct or wrong, and
  `lineguard ask-eval --retry-errors <report.json>` re-runs exactly those; all five
  were re-run this way, so all 36 are graded.
* **The one wrong answer exposed a tool-design gap.** "At what time did the first person
  come in today?" needs the *oldest* event, but `recent_events` only returns the newest
  50, so the model took the last of those (08:28 instead of 06:03). The tool now takes
  `order="oldest"`; re-running the two look-up questions (q28, q29) with it, gpt-oss-20b
  called `recent_events(order="oldest", limit=1)` and got both right
  ([report](docs/ask_eval_gpt-oss-20b_order_q28_q29.md)). The table above
  is the full run from before that change and is left as measured.
* **What broke during development.** gpt-oss-120b on Groq called its final tool as
  `functions.final_answer` (a prompt-format prefix leaking into the tool name), and
  Qwen3.8-27B called `count Crossings` and `recent_event`, which Groq rejected. Both
  failures were invisible until the evaluation scored them as "no final answer"; the
  name normalisation and the repair loop above come from these runs.
* **Latency** (~21 s per question) is dominated by waiting for the free tier's
  8 000 tokens-per-minute limit and is not a property of the agent.
* **Synthetic data, small set.** 36 questions on generated data test the agent's
  reasoning and tool use, not the vision pipeline; the counts in the demo database are
  not LineGuard detections.

## Quickstart

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), Docker (for MySQL).
An NVIDIA GPU is optional but recommended.

```bash
git clone https://github.com/FarahAuliaKirana/lineguard && cd lineguard
uv sync --extra vision                       # torch + ultralytics
uv run pytest                                # 54 tests, no GPU / model / dataset needed

# data: only the three static-camera MOT17 train sequences (~450 MB instead of the 5.9 GB zip)
export LINEGUARD_DATA_DIR=~/datasets         # PowerShell: $env:LINEGUARD_DATA_DIR="$HOME\datasets"
uv run lineguard download-mot17

# MySQL 8 + API (set LINEGUARD_API_PORT if port 8000 is taken).
# The compose file has local development passwords; set MYSQL_PASSWORD / MYSQL_ROOT_PASSWORD for anything else.
docker compose up -d
curl localhost:8000/health
```

### Run the pipeline

```bash
# a MOT17 sequence: write events to MySQL and save an annotated video
uv run lineguard run --config configs/mot17-04.yaml --db --save-video

# a webcam or an RTSP camera
uv run lineguard run --config configs/webcam.yaml --source 0
uv run lineguard run --config configs/webcam.yaml --source rtsp://user:pass@host/stream

# read the events back
curl "localhost:8000/events?limit=20"
curl "localhost:8000/counts?camera=mot17-04&bucket=minute"
```

### Ask LineGuard

```bash
cp .env.example .env                    # pick a provider: ollama (local, no key), groq, gemini, ...
ollama pull qwen2.5:7b-instruct         # for the local default; or set GROQ_API_KEY=... in .env

uv run lineguard ask --demo "How many people came in through the main gate yesterday?"
uv run lineguard ask "Which zone had the most alarms today?"        # on your own database
uv run lineguard ask-eval --provider groq --model openai/gpt-oss-20b # the 36-question evaluation
curl -X POST localhost:8000/ask -H "Content-Type: application/json" -d '{"question": "..."}'
```

### Reproduce the evaluation

```bash
D=$LINEGUARD_DATA_DIR/MOT17/train

# one sequence, per line
uv run lineguard eval --config configs/mot17-04.yaml --gt $D/MOT17-04-FRCNN/gt/gt.txt

# results table and ablation (tracks are cached in outputs/tracks/)
uv run lineguard report --configs configs/mot17-0{2,4,9}.yaml \
  --gts $D/MOT17-0{2,4,9}-FRCNN/gt/gt.txt --roles tuning held-out held-out
uv run lineguard ablate --configs configs/mot17-0{2,4,9}.yaml --gts $D/MOT17-0{2,4,9}-FRCNN/gt/gt.txt

# jitter stress test, failure cases, speed
uv run python scripts/jitter_stress.py --configs configs/mot17-0{2,4,9}.yaml --gts $D/MOT17-0{2,4,9}-FRCNN/gt/gt.txt
uv run python scripts/failure_cases.py --config configs/mot17-04.yaml --gt $D/MOT17-04-FRCNN/gt/gt.txt --out docs/failures_mot17-04.png
uv run python scripts/bench.py --config configs/mot17-04.yaml --device 0
```

### Configuration

One YAML file per camera (see [`configs/`](configs/)):

```yaml
camera_id: mot17-04
source: ${LINEGUARD_DATA_DIR:-data}/MOT17/train/MOT17-04-FRCNN   # folder, video file, webcam index or rtsp://
model: yolov8s.pt
tracker: bytetrack.yaml        # or botsort.yaml, or configs/trackers/bytetrack_long.yaml
conf: 0.25
imgsz: 1280
anchor: bottom_center          # or center
debounce: {min_distance: 5, min_frames: 2}
lines:
  - {name: mid, a: [120, 600], b: [1500, 600]}   # in = from the left-hand to the right-hand side of a -> b
zones:
  - {name: storefront, polygon: [[0, 250], [400, 250], [330, 600], [0, 640]], alarm_after_s: 10}
```

### API

| Endpoint | Description |
|---|---|
| `GET /health` | service and database status |
| `GET /counts?camera=&from=&to=&bucket=hour&line=` | `in` / `out` per time bucket (`minute`, `hour`, `day`) and line |
| `GET /events?limit=&camera=&event_type=&order=` | individual events, `newest` (default) or `oldest` first |
| `GET /cameras` | cameras with their lines, zones and the time range of their data |
| `GET /zones?camera=&zone=&from=&to=` | entries, exits, alarms and dwell time per zone |
| `POST /ask` `{"question": "..."}` | Ask LineGuard (needs an LLM provider in `.env`) |

Table `events`: `id, camera_id, ts, frame, track_id, cls, event_type, line_or_zone, confidence, dwell_seconds`.

## Project structure

```
src/lineguard/
  geometry.py    side of line, segment intersection, point-in-polygon, anchor point
  counter.py     LineCounter, ZoneMonitor, EventEngine (state per track id)
  pipeline.py    video source -> YOLOv8 track -> event engine -> callbacks
  evaluate.py    one-to-one event matching, ignore regions, metrics
  mot.py         MOTChallenge gt.txt / seqinfo.ini / track files
  sinks.py       batched SQL sink, CSV sink, video writer
  db.py, api.py  SQLAlchemy schema, FastAPI service
  queries.py     read-only, parameterised queries shared by the API and the agent
  agent.py       Ask LineGuard: tools, system prompt, agent loop
  llm.py         client for any OpenAI-compatible provider (Ollama, Groq, Gemini, ...)
  ask_eval.py    question set with computed answers, grading, report
  demo_data.py   synthetic week of events for three demo cameras
  viz.py         frame annotation
  cli.py         run · eval · report · ablate · download-mot17 · api · ask · ask-eval · demo-db
evals/           Ask LineGuard question set (JSONL)
configs/         one YAML per camera / sequence (+ tracker variants)
scripts/         jitter stress test, failure cases, benchmark, GIF, trajectory plots
tests/           geometry, counters, matching, config, MOT I/O, API, agent (scripted fake LLM), end-to-end eval
```

## Roadmap

* **Ask LineGuard**: re-run the full 36 questions with the new `order` parameter, and
  close the gap for local models: Qwen2.5 3B scored 47.2 %, so evaluate 7B, and make
  the tools harder to misuse
  (a single `date` argument for whole days, a refusal check before answering).
* **Fewer double counts in crowds**: ReID-based tracking (BoT-SORT with an
  appearance model) and merging of tracks that re-appear next to where another
  track was lost; measure the effect on zone-enter F1, the weakest metric.
* **More and harder data**: MOT20 (very dense crowds) and confidence intervals by
  bootstrapping over crossings.
* **Safety use cases**: fine-tune a detector for helmets / PPE and attach PPE
  status to each person track.
* **Throughput**: threaded decoding, batching several cameras per forward pass,
  ONNX / TensorRT export.

## Limitations

* **Small evaluation set.** Three clips of 17.5–35 s with 28 / 53 / 42 crossings.
  One event is 2–4 % of a sequence, so differences of one or two events in the
  ablation are noise.
* **Pedestrians and static cameras only.** No factory footage, no PPE, no
  vehicles; lines and zones were drawn by hand for each clip.
* **Zones in crowds** depend on identity stability (see Roadmap).
* **Ground truth is derived, not hand-counted.** It inherits the annotation's
  amodal boxes (a GT box covers hidden legs, a detector's box does not).
* **Dataset license.** MOT17 is CC BY-NC-SA 3.0: non-commercial use only.

## Data and license

* **MOT17** (MOTChallenge), licensed **CC BY-NC-SA 3.0**, used here for
  non-commercial evaluation only. The dataset is not redistributed in this
  repository; `lineguard download-mot17` fetches the needed sequences from the
  official site.

  > A. Milan, L. Leal-Taixé, I. Reid, S. Roth, K. Schindler. *MOT16: A Benchmark
  > for Multi-Object Tracking.* arXiv:1603.00831, 2016.

* The demo GIF and the images in `docs/` are derived from MOT17 frames and are
  shared under the same **CC BY-NC-SA 3.0** license.
* **Ultralytics YOLOv8** and its trackers are licensed **AGPL-3.0**, so LineGuard
  is released under the **AGPL-3.0** as well (see [LICENSE](LICENSE)).

---

Built by [Farah Aulia Kirana](https://github.com/FarahAuliaKirana).
