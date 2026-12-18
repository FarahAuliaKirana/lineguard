# LineGuard

**Real-time people counting and zone-intrusion alerts on CCTV footage, evaluated against annotated ground truth instead of eyeballed.**

[![CI](https://github.com/FarahAuliaKirana/lineguard/actions/workflows/ci.yml/badge.svg)](https://github.com/FarahAuliaKirana/lineguard/actions/workflows/ci.yml)

![LineGuard on MOT17-04: tracked people, three counting lines and a dwell zone](docs/demo.gif)

LineGuard detects people with YOLOv8, tracks them with ByteTrack, and turns the
tracks into events: crossings of virtual lines (`cross_in` / `cross_out`) and
visits to virtual zones (`zone_enter` / `zone_exit` / `zone_alarm` after a dwell
limit). Events go to MySQL in batches and are served by a FastAPI service.

Most line-counter demos stop at a video that *looks* right. LineGuard measures
how right it is: crossing events are derived automatically from the MOT17
annotations with the same logic, and the system is scored on count error and
event-level precision/recall/F1 on sequences it was **not** tuned on.

## Results

Final configuration (YOLOv8s at 1280 px, ByteTrack, conf 0.25, bottom-center anchor,
5 px / 2-frame hysteresis), chosen on MOT17-02 and then frozen. Matching window ±15 frames (0.5 s).
All numbers come from `lineguard report` / `lineguard ablate` (output in `outputs/`).

| Sequence | Role | GT crossings | Predicted | Total error | Σ per-line error | Event F1 | Visible-GT F1 | Zone enters GT / pred | Zone-enter F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mot17-02 | tuning | 28 | 20 | 8 (28.6%) | 10 (35.7%) | 0.708 | 0.867 | 20 / 50 | 0.429 |
| mot17-04 | held-out | 53 | 57 | 4 (7.5%) | 6 (11.3%) | 0.873 | 0.879 | 13 / 46 | 0.373 |
| mot17-09 | held-out | 42 | 41 | 1 (2.4%) | 9 (21.4%) | 0.867 | 0.921 | 3 / 4 | 0.857 |

* **Event F1** is strict: every annotated crossing counts, including people the
  annotation marks as fully hidden behind someone else at that moment.
  **Visible-GT F1** ignores GT crossings whose person is less than 25 % visible
  (threshold fixed on MOT17-02); predictions that land on such a crossing are
  neither rewarded nor punished.
* **Total error** is the per-sequence count error. It can hide mistakes that
  cancel between lines (MOT17-09: total error 1, but 9 when summed per line), so
  both are reported.
* On the held-out sequences the system is within **7.5 % / 2.4 %** of the true
  total and reaches **event F1 0.87** in both. The tuning sequence MOT17-02 is
  the hardest: its `far` line runs through a crowd where 8 of 10 annotated
  crossings are fully occluded (visibility 0), which is why strict and visible
  F1 differ so much there.
* **Zones are the weak spot.** In the two crowded zones (benches, storefront) the
  system reports 2.5–3.5× more entries than happened, because every ID switch
  inside the zone starts a "new" person. See the failure cases below.
## Speed

Measured with `scripts/bench.py` on MOT17-04 (1920×1080, 45 annotated and ~37 tracked people per frame),
on a Lenovo LOQ laptop: RTX 3050 6 GB Laptop GPU (performance mode) and
Ryzen 7 7735HS, torch 2.14.1 + CUDA 13.0. GPU runs: 300 frames after a 20-frame
warm-up; the final configuration was measured twice (43.9 and 44.3 ms). CPU
runs: 60 frames. Background load during the runs: OneDrive sync and one
training job using about one core.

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
  Decoding in a separate thread and batching several cameras per forward pass
  would be the next steps.
* The final configuration is **not real-time for a 30 FPS 1080p stream on this
  laptop** (~17 FPS). For live use, process every second frame or use 640 px
  input. The accuracy of the 640 px setting has **not** been evaluated here.

To reproduce:

```bash
uv run python scripts/bench.py --config configs/mot17-04.yaml --device 0
uv run python scripts/bench.py --config configs/mot17-04.yaml --device cpu --frames 60 --warmup 5
```

## How it works

```
video file / webcam / RTSP
        │
        ▼
  YOLOv8 (person)  ──►  ByteTrack (track ids)  ──►  anchor point per box
                                                         │
                         ┌───────────────────────────────┴──────────────┐
                         ▼                                              ▼
              LineCounter (per line)                         ZoneMonitor (per polygon)
     side of line + hysteresis + segment test          enter / exit / dwell / alarm
                         └───────────────┬──────────────────────────────┘
                                         ▼
                     events ──► CSV · MySQL (batched) ──► FastAPI  /counts  /events
```

* **Anchor point.** Each box is reduced to its **bottom-center** (where the feet
  touch the ground), which is where a person actually crosses a line painted on
  the floor. Box center is available as an option and is compared in the ablation.
* **Side of line.** The sign of the 2D cross product `(b − a) × (p − a)` says
  which side of the directed line `a → b` the point `p` is on. Moving from the
  left-hand to the right-hand side (as drawn on screen) is `cross_in`.
* **Hysteresis.** Detections jitter by a few pixels from frame to frame, so a
  person standing on the line would be counted again and again. A point closer
  than `min_distance` pixels to the line is in a dead band and never changes the
  side, and a side change must hold for `min_frames` consecutive frames.
* **Segment, not line.** A side change only counts if the path from the last
  confirmed position to the new one intersects the *segment* `a–b`, not its
  infinite extension.
* **Once per direction.** Each track counts at most once per direction per line.
* **Zones.** Point-in-polygon with the same frame debounce; `zone_exit` carries
  the dwell time, and `zone_alarm` fires once when dwell exceeds `alarm_after_s`.

## Evaluation method

1. **Ground-truth crossings without manual counting.** The MOT17 `gt.txt` files
   give a box and a persistent identity for every pedestrian in every frame
   (rows with `flag == 1` and `class == 1`). The *same* `LineCounter` /
   `ZoneMonitor` code runs on those GT tracks, which yields "who crossed which
   line, in which direction, at which frame".
2. **Event matching.** A predicted event matches a GT event with the same line
   and direction when their frames differ by at most ±15 frames (0.5 s).
   Matching is one-to-one, greedy on the frame gap. Track ids are ignored, so an
   ID switch is only penalised if it changes the events.
3. **Metrics.** Count error (absolute and relative) per direction and in total,
   plus event precision / recall / F1. Count error alone can hide mistakes (a
   false positive and a missed crossing cancel out); event matching exposes them.
4. **No tuning on the test data.** Thresholds and model choices are fixed on
   **MOT17-02** and then reported unchanged on **MOT17-04** and **MOT17-09**.
5. **Speed.** End-to-end FPS (decode + detection + tracking + event logic), on the
   GPU and on the CPU.

## Ablation

One factor changed at a time from the final configuration. Event F1 over all
lines (strict); predicted vs GT crossing totals in brackets where they explain
the change. The GT reference is fixed (feet anchor, no debounce), so a factor
only changes the predictions, never the answer key.

| Factor | Value | MOT17-02 (tuning) | MOT17-04 | MOT17-09 |
|---|---|---:|---:|---:|
| **final** | yolov8s · ByteTrack · bottom-center · mild debounce · conf 0.25 | **0.708** | **0.873** | **0.867** |
| model | yolov8n | 0.667 | 0.826 | 0.878 |
| tracker | ByteTrack, 90-frame buffer | 0.708 | 0.873 | 0.854 |
| tracker | BoT-SORT | 0.708 | 0.873 | 0.854 |
| anchor | box center | 0.293 | 0.082 | 0.089 (3 / 42) |
| debounce | off | 0.735 | 0.797 (70 / 53) | 0.871 |
| debounce | strong (10 px, 3 frames) | 0.636 | 0.835 | 0.815 |
| conf | 0.1 | 0.735 | 0.865 | 0.867 |
| conf | 0.4 | 0.667 | 0.817 | 0.825 |
| conf | 0.5 | 0.667 | 0.836 | 0.810 |

Full table with precision, recall, visible-GT F1 and zone F1: [`docs/ablation.md`](docs/ablation.md).

What it says:

* **Anchor point matters most.** With the box center, the counted point is about
  half a body above the floor, so it crosses a floor line much later (MOT17-04)
  or misses a short line segment entirely (MOT17-09: 3 of 42). Lines are
  drawn on the floor, so the feet are the right reference.
* **Hysteresis.** Without it, MOT17-04 over-counts by 32 % (70 vs 53) because
  boxes jitter around the line in the crowd. A *mild* setting removes that; a
  *strong* one starts to delay or drop real crossings of slow walkers.
* **Detector size / tracker.** yolov8s beats yolov8n on the two crowded
  scenes. The tracker variants change at most one event here: with clips of
  20–35 s, the difference between them is below what this data can resolve.
* **Confidence.** Raising the threshold to 0.4–0.5 lowers F1 on all three
  clips: partly hidden people drop out, which either breaks their tracks into
  pieces that are counted twice (MOT17-04: 62 predicted vs 53) or loses the
  crossing (MOT17-09). Ultralytics drops detections below `conf` *before*
  tracking, so a high value also starves ByteTrack's second, low-score
  association stage.

### Hysteresis under controlled jitter

The ablation can only show jitter that the real detector happens to produce. To
isolate the counting logic, `scripts/jitter_stress.py` adds Gaussian noise of σ
pixels to every corner of the (clean) GT boxes, independently per frame, and
counts crossings on the noisy tracks against the clean ones (identities kept,
5 seeds, 3 sequences):

Reference: 123 GT crossings over 3 sequences; 5 noise seeds per sigma. Cells: false crossings per seed / event F1.

| Debounce | σ = 0 px | σ = 2 px | σ = 4 px | σ = 8 px |
|---|---:|---:|---:|---:|
| off | 0.0 FP / F1 1.000 | 28.2 FP / F1 0.883 | 55.4 FP / F1 0.795 | 86.8 FP / F1 0.685 |
| off, no once-per-direction | 0.0 FP / F1 1.000 | 88.4 FP / F1 0.733 | 259.2 FP / F1 0.486 | 669.0 FP / F1 0.268 |
| mild (5 px, 2 frames) | 2.0 FP / F1 0.975 | 1.4 FP / F1 0.980 | 0.2 FP / F1 0.992 | 9.0 FP / F1 0.957 |
| strong (10 px, 3 frames) | 19.0 FP / F1 0.826 | 17.0 FP / F1 0.844 | 14.8 FP / F1 0.866 | 8.4 FP / F1 0.924 |

With 2 px of noise, plain side-of-line counting produces 28 false crossings
(88 without the once-per-direction rule); the mild hysteresis keeps it at 1–2.
The strong setting is worse at σ = 0 because it *delays* events past the
±0.5 s window for people who walk slowly near the line: with a ±2 s window
it matches 117 of the 123 GT crossings.

## Failure cases

Rendered with `scripts/failure_cases.py`: green = predicted boxes and track ids,
white = GT boxes, amber = counting line, red dot = anchor of the event.

**MOT17-04** (night street, elevated camera)

![MOT17-04 failure cases](docs/failures_mot17-04.png)

* **Occluders on the line → ID switches → double counts.** Most errors on the
  `far` line sit next to the lamp post and the flower basket. A person hidden
  for a few frames comes back with a new id; the new track crosses again and is
  counted again (FP), or the old track ends before the crossing (FN).
* **Start of the clip.** A person already standing on the `mid` line in frame 3
  has no "before" side yet, so the crossing cannot be confirmed (FN).

**MOT17-09** (shopping street, camera at head height)

![MOT17-09 failure cases](docs/failures_mot17-09.png)

* **Full occlusion by someone close to the camera.** Most misses happen while a
  passer-by in the foreground covers the person (annotated visibility 0.0–0.2).
  No detector sees these; they are why visible-GT F1 (0.92) is higher than
  strict F1 (0.87).
* **Box cut by the bottom of the frame.** People walking right in front of the
  lens have truncated boxes, so the "feet" point is stuck on the image border and
  jumps when the box changes, which produces false crossings.

**Zones (all sequences).** Zone entries are over-counted in crowds for the same
reason as the double counts: each new track id inside the zone is a new visit.
An option `entry_requires_outside` (count an entry only for tracks first seen
outside the zone) is implemented and tested, but on MOT17-02 it also removed most
GT entries (people already inside at the start), so it is off by default.

## Run it

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), Docker (for MySQL).
An NVIDIA GPU is optional but recommended.

```bash
# install (the "vision" extra pulls torch + ultralytics)
uv sync --extra vision

# download the three static-camera MOT17 train sequences (~450 MB, not the 5.9 GB zip)
export LINEGUARD_DATA_DIR=~/datasets          # PowerShell: $env:LINEGUARD_DATA_DIR="$HOME\datasets"
uv run lineguard download-mot17

# MySQL 8 + API (set LINEGUARD_API_PORT if port 8000 is taken)
docker compose up -d
curl localhost:8000/health

# run the pipeline, write events to MySQL and save an annotated video
uv run lineguard run --config configs/mot17-04.yaml --db --save-video

# a webcam or an RTSP camera
uv run lineguard run --config configs/webcam.yaml --source 0
uv run lineguard run --config configs/webcam.yaml --source rtsp://user:pass@host/stream

# read the events back
curl "localhost:8000/events?limit=20"
curl "localhost:8000/counts?camera=mot17-04&bucket=minute"

# evaluate one sequence against ground truth
uv run lineguard eval --config configs/mot17-04.yaml \
  --gt $LINEGUARD_DATA_DIR/MOT17/train/MOT17-04-FRCNN/gt/gt.txt

# full ablation table
uv run lineguard ablate --configs configs/mot17-02.yaml configs/mot17-04.yaml configs/mot17-09.yaml \
  --gts $LINEGUARD_DATA_DIR/MOT17/train/MOT17-0{2,4,9}-FRCNN/gt/gt.txt

# unit tests (no GPU, model or dataset needed)
uv run pytest
```

### Configuration

One YAML file per camera (see [`configs/`](configs/)):

```yaml
camera_id: mot17-04
source: ${LINEGUARD_DATA_DIR:-data}/MOT17/train/MOT17-04-FRCNN   # folder, video file, webcam index or rtsp://
model: yolov8s.pt
tracker: bytetrack.yaml        # or botsort.yaml
conf: 0.25
imgsz: 1280
anchor: bottom_center          # or center
debounce: {min_distance: 5, min_frames: 2}
lines:
  - {name: mid, a: [120, 600], b: [1500, 600]}
zones:
  - {name: storefront, polygon: [[0, 250], [400, 250], [330, 600], [0, 640]], alarm_after_s: 10}
```

### API

| Endpoint | Description |
|---|---|
| `GET /health` | service and database status |
| `GET /counts?camera=&from=&to=&bucket=hour&line=` | `in` / `out` per time bucket (`minute`, `hour`, `day`) and line |
| `GET /events?limit=&camera=&event_type=` | latest events |

## Limitations

* **Small evaluation set.** Three clips of 17.5–35 s with 28 / 53 / 42 crossings.
  One event is 2–4 % of a sequence, so differences of one or two events in the
  ablation are noise. A bootstrap confidence interval or more sequences
  (MOT20, own footage) would be the next step.
* **Pedestrians and static cameras only.** No factory footage, no PPE, no
  vehicles; the lines and zones were drawn by hand for each clip.
* **Zones in crowds** depend on identity stability; better re-identification
  (a ReID model in BoT-SORT) is the obvious lever and is not evaluated yet.
* **Ground truth is derived, not hand-counted.** It inherits the annotation's
  amodal boxes (the GT box covers hidden legs, a detector's box does not).
* **Dataset license.** MOT17 is CC BY-NC-SA 3.0: non-commercial use only.

## Data and license

* **MOT17** (MOTChallenge), licensed **CC BY-NC-SA 3.0**: used here for
  non-commercial evaluation only. The dataset is not redistributed in this
  repository; `lineguard download-mot17` fetches it from the official site.

  > A. Milan, L. Leal-Taixé, I. Reid, S. Roth, K. Schindler. *MOT16: A Benchmark
  > for Multi-Object Tracking.* arXiv:1603.00831, 2016.

* The demo GIF and failure-case images in `docs/` are derived from MOT17
  frames and are shared under the same **CC BY-NC-SA 3.0** license.
* **Ultralytics YOLOv8** and its trackers are licensed **AGPL-3.0**, so LineGuard
  is released under the **AGPL-3.0** as well (see [LICENSE](LICENSE)).
