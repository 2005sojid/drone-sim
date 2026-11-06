# Vision: classical CV vs. YOLO, and what runs on an ESP32

[Русская версия](vision.ru.md)

The drone can land on a plain helipad (white disc, black H), not only on the ArUco marker.
Four detectors look for it, two hand-written and two learned. They are compared on the
same frames and in the same landings, timed on the boards that would run them:

| Detector | What it is |
|---|---|
| `classic-threshold` | "Black and white": Otsu threshold (twice: dark and light ground), outer contours, round ones only, then the dark H inside. |
| `classic-edges` | "Edges": Canny with thresholds from the image's own gradients, contours of the edges, an ellipse they follow, then the same H check. |
| `yolo-pico` | YOLO11 shrunk to 0.8 M parameters (depth 0.33, width 0.125): the size Espressif's `espdet_pico` runs on an ESP32-S3. Trained from scratch. |
| `yolo-yolo11n` | The standard YOLO11 nano, 2.6 M parameters, fine-tuned from the COCO weights. |
| `aruco` | The ArUco marker (a different target), for reference. |

```powershell
drone-sim land esp32_mini --detector yolo-pico --cv-on esp32s3   # YOLO on an added ESP32-S3
drone-sim land quad5_pi5_hailo --detector classic-edges          # classical on the Pi 5
drone-sim land esp32_mini --detector my_model.onnx               # your own model
drone-sim cv-bench                                               # all detectors x all boards
```

`--cv-on` moves the vision: `profile` (as the profile has it), `ground` (the PC over the
link), or a vision board: `esp32`, `esp32s3`, `esp32p4`, `pizero2w`. The board takes the
camera and sends its result to the flight controller over UART: the two-board setup, one
chip for control and one for vision. Its mass and power go on the drone. It replaces the
profile's own computer if there is one (the Pi 5 of the 5", the Jetson of the 450); the
micro has none, so there it is added.

## Results

### Finding the pad

| Detector | Found, seen ground | Found, unseen ground | 0-1.5 m | 1.5-4 m | 4-9 m | Sand | Tiles | False alarms | Centre error |
|---|---|---|---|---|---|---|---|---|---|
| `classic-threshold` | 73 % | 33 % | 40 % | 75 % | 87 % | 22 % | 40 % | 0.2 % of frames | 2 % of r |
| `classic-edges` | 78 % | 29 % | 42 % | 80 % | 93 % | 33 % | 26 % | 0.4 % of frames | 2 % of r |
| `yolo-pico` | 95 % | 92 % | 76 % | 100 % | 100 % | 93 % | 92 % | 2.5 % | 3 % |
| `yolo-yolo11n` | 95 % | 93 % | 76 % | 100 % | 100 % | 93 % | 93 % | 2.2 % | 3 % |

600 test frames on the training grounds and 600 on the unseen ones; the height columns are
for the training grounds.

"Found" counts pads at least 60 % in view and at least 6 px in radius; "false alarms" are
detections that match no pad, and a second box on a pad already found (a detection on a
pad that is only partly in view is neither credited nor counted against). The YOLO
models are scored the way they fly: a cut-off pad's size comes from the height, and a box
that cannot tell where the centre is (the frame cuts the pad on both sides) is dropped.
(Test pads are 0.7-1.4x the usual size; the size given to the model is the real one, as
it would be in flight.) The centre error is the median distance from the true
centre in pad radii. The grounds "sand" and "tiles" never appear in training or tuning.
`drone-sim cv-bench` prints this table. The test frames (seeds 7000/7001) were rendered
after every detector was frozen.

What it shows:

- The learned detectors find the pad in every frame from 1.5 m up on the training
  grounds, and in 97-100 % on ground they have never seen. On a random patch of simulated
  ground with look-alikes (white discs, rings, squares, letters, cars) that is a large
  gap. Each of their misses below 1.5 m (13 of 55 pads) is a pad taller or wider than the
  frame: a box cannot tell its centre then. (`classic-threshold`, which fits the rim,
  still finds 7 of these 13.)
- Their false alarms are mostly boxes touching the frame edge (22 of 30 for pico, 20 of
  27 for yolo11n), e.g. a white disc whose H, if it has one, is outside the frame. The
  rest: a second box on a pad already found (4, 2), a pad boxed so far off its centre
  that it does not count as found (2, 1), and a look-alike wholly in view (2, 4), all but
  once on the unseen tiles. The classical detectors, which need the round rim and the H,
  almost never raise one.
- The classical detectors are good from 1.5 m up on the grounds they were tuned on, and
  weak in two places: close up (the pad no longer fits the frame, so the round rim the
  method relies on is cut) and on light ground (white pad on pale sand: ~10 grey levels
  of contrast).
- When the classical detectors find the pad, they place it more precisely (an ellipse
  fitted to the rim vs. a box).

### Landing on it

The micro (`esp32_mini`, downward camera 66° wide, 52° high, at 320x240), calm air. Each cell: landed
within 25 cm out of 10, and the median miss.

| Detector | Ground PC over Wi-Fi | + ESP32-S3 | + ESP32-P4 | + ESP32 (classic) |
|---|---|---|---|---|
| `aruco` (the marker) | 10/10, 4 cm | 10/10, 5 cm | 10/10, 4 cm | 10/10, 5 cm |
| `classic-threshold` | 10/10, 9 cm | 10/10, 11 cm | 10/10, 9 cm | 10/10, 13 cm |
| `classic-edges` | 10/10, 16 cm | 10/10, 13 cm | 8/10, 12 cm | 9/10, 13 cm |
| `yolo-pico` | 9/10, 12 cm | 10/10, 15 cm | 10/10, 11 cm | 7/10, 21 cm (0.7 fps, 43 s) |
| `yolo-yolo11n` | 8/10, 11 cm | 10/10, 12 cm | 10/10, 11 cm | does not fit (3.3 of 3 MB) |

The bigger drones with their own computers, and wind:

| Drone, detector | Calm | Wind 5 m/s |
|---|---|---|
| `quad5_pi5_hailo`, `aruco` | 10/10, 10 cm | 6/10, 22 cm |
| `quad5_pi5_hailo`, `classic-threshold` | 10/10, 11 cm | |
| `quad5_pi5_hailo`, `classic-edges` | 9/10, 16 cm | |
| `quad5_pi5_hailo`, `yolo-pico` | 10/10, 14 cm | 2/10, 30 cm |
| `quad5_pi5_hailo`, `yolo-yolo11n` | 10/10, 14 cm | |
| `quad450_jetson`, `aruco` | 9/10, 8 cm | |
| `quad450_jetson`, `classic-threshold` | 9/10, 11 cm | |
| `quad450_jetson`, `classic-edges` | 8/10, 10 cm | |
| `quad450_jetson`, `yolo-pico` | 10/10, 13 cm | |
| `quad450_jetson`, `yolo-yolo11n` | 10/10, 11 cm | |
| `esp32_mini` (PC), `aruco` | | 7/10, 17 cm |
| `esp32_mini` (PC), `classic-edges` | | 4/10, 29 cm |
| `esp32_mini` (PC), `yolo-pico` | | 5/10, 26 cm |

Ten landings per cell (seeds 10-19: GPS error of the pad's position, sensor errors, link
losses). Reproduce one with e.g. `drone-sim land esp32_mini --headless --runs 10 --seed 10
--detector yolo-pico --cv-on esp32s3`. With 10 landings, one landing more or less is noise.
A repeat usually gives the same numbers; the GPU's anti-aliasing can differ by one grey
level in a few pixels between runs, which was seen to move a YOLO landing by ~1 cm.

What it shows:

- **The detector is not the bottleneck: the target's size is.** Classical and learned
  detectors land equally well, although one finds the pad in ~75 % of the frames and the
  other in ~95 %. A landing needs a fix a few times a second, not every frame.
- **On the micro, ArUco lands 2-3 times more precisely** (4-5 cm against 9-16 cm, and
  21 cm for YOLO on the classic ESP32). On the GPS quads both land 8-16 cm off: their GPS
  velocity error dominates either way. Not
  because ArUco is a better detector: the 50 cm marker stays whole in the frame down to ~0.75 m, the 1.2 m
  pad only down to 1.3-1.5 m (with the 52° vertical view of the micro's and the 5"'s cameras). Below that the drone descends blind on
  its own position estimate, which drifts by a few cm/s. With ideal sensors in calm air
  (the micro, 10 landings each with `aruco`, `classic-edges`, `yolo-pico`) every one lands
  within 2 cm, which shows it is the estimate, not the vision.
- **Wind widens the gap.** Even with ideal sensors in 5 m/s wind (the 5", 10 landings each)
  the pad landings miss by 25 cm (`yolo-pico`) and 28 cm (`classic-threshold`) median,
  against 8 cm for the marker: the longer blind stretch is where the
  wind pushes the drone. The fix belongs to the target, not the detector: a small marker
  in the pad's centre (what real precision-landing pads do), or a detector for the H,
  which stays in view lower.
- **YOLO-pico on an ESP32-S3 works.** 4-5 frames per second is enough for a slow descent.
  On the classic ESP32 (no vector instructions, no ESP-DL) it is ~0.7 frames per second:
  it still lands, slowly (43 s instead of 26 s), losing the pad again and again. With ~15
  fixes per landing it is erratic: one fix more or less moves a landing by tens of cm
  (7/10 within 25 cm, median 21 cm).
- **Every added board costs flight time.** The micro weighs 34 g and hovers ~5.7 min;
  with an added ESP32-S3 it is 39 g, thrust-to-weight 1.8 (below the usual 2), ~4.7 min;
  with a P4 board 44 g, 1.6, ~3.9 min. Sending the video to a PC is free in mass.

### Time per frame on each board

| Board | `classic-threshold` | `classic-edges` | `yolo-pico` | `yolo-yolo11n` |
|---|---|---|---|---|
| ESP32 (classic, ESP32-CAM) | 218 ms (4.6 fps) | 310 ms (3.2 fps) | 1497 ms (0.7 fps) | does not fit |
| ESP32-S3 | 121 ms (8.3 fps) | 172 ms (5.8 fps) | 214 ms (4.7 fps) | 475 ms (2.1 fps) |
| ESP32-P4 | 54 ms (19 fps) | 77 ms (13 fps) | 87 ms (11.5 fps) | 154 ms (6.5 fps) |
| Raspberry Pi Zero 2 W | 16 ms | 22 ms | 112 ms (8.9 fps) | 269 ms (3.7 fps) |
| Pi 5 + Hailo-8L | 2.8 ms | 3.9 ms | 3.0 ms | 5.3 ms |
| Jetson Orin Nano Super | 3.5 ms | 4.9 ms | 2.1 ms | 2.7 ms |
| Ground PC | 0.7 ms | 1.0 ms | 1.7 ms | 2.0 ms |

QVGA (320x240, what the ESP32 cameras give). Where a model does not fit the memory, it
says so.

## How the timing is modelled

The detectors really run (on your PC). The simulator then says how long the *same* work
takes on the board that would run it, and delivers the result that much later; while the
board is busy, new frames are skipped (the "skipped (CPU busy)" count).

- **Classical code** reports the image operations it ran (gray, blur, Otsu, Sobel,
  Canny, contours, an ellipse fit per contour point...). Each has a cost per pixel on a
  classic ESP32 from the esp32-opencv port's benchmark table. Other boards are faster by
  a factor: ESP32-S3 1.8x (the same C code, TensorFlow Lite Micro without its vector
  kernels: 4084 vs 2300 ms), ESP32-P4 a further 2.25x (Espressif's motion_detect, 49.4 vs
  22 ms). Linux boards: from their measured ArUco time.
- **Neural networks**: milliseconds per GFLOP from Espressif's ESP-DL benchmarks (int8):
  espdet_pico 126.2 ms (S3) / 51.4 ms (P4) at 0.17 GFLOPs incl. pre/post-processing;
  yolo11n at 320 (1.63 GFLOPs) ~991 / ~322 ms. The classic ESP32 has no ESP-DL builds;
  TensorFlow Lite Micro person detection takes 7x as long there as on the S3 [E]. Pi Zero
  2 W: ncnn yolo11n 320 in 519 ms. Pi 5 + Hailo and Jetson: from the profile's yolo11n
  640 benchmark, scaled by GFLOPs (optimistic for tiny models: a fixed per-inference cost
  of the accelerator is modelled as 1.5 ms [E]).
- **Memory**: int8 weights + the largest activations (ESP-DL reports ~6 MB for yolo11n at
  640x640; scaled with input pixels and channel width), against the board's free RAM
  (PSRAM minus 1-2 MB for the camera driver, Wi-Fi and stacks). yolo11n needs 3.3 MB: it fits
  an ESP32-S3 (7 MB free), not a classic ESP32 (3 MB).
- **The detections are the float model's.** On an ESP the network would be quantised to
  int8 (ESP-PPQ). That costs some accuracy, which is not modelled: check your quantised
  model on `cv-bench`-style frames before you trust it.

Numbers marked [E] in [`companion/devices.py`](../src/drone_sim/companion/devices.py) are
estimates, not measurements. When you have the board, measure and replace them.

## The dataset

`drone-sim dataset` renders labelled frames through exactly the camera model the drone
flies with (motion blur, lens distortion, sensor noise, half of them through the Wi-Fi
link's JPEG). Scenes are randomised: five training grounds, light, 0-2 pads of 0.7-1.4x
the size, 2-6 look-alikes, height 0.5-9 m (log-uniform), tilt, motion. The labels come
from geometry: the pad's rim projected through the same intrinsics and distortion (a test
checks the label against the rendered disc to 2 px). Two more grounds (sand, tiles) are
held out for testing only.

```powershell
drone-sim dataset --out datasets/helipad --holdout      # 6000 train + 800 val + 800 test frames
```

## Training a model (your own too)

Training needs PyTorch and ultralytics, kept in a separate environment (the simulator
itself only needs OpenCV to run the exported model):

```powershell
py -3.12 -m venv .venv-train
.venv-train\Scripts\python -m pip install ultralytics onnx
# for an NVIDIA GPU: torch + torchvision for your CUDA, from download.pytorch.org
.venv-train\Scripts\python scripts/train_detector.py --model pico      # ~10 min on an RTX 5070 Ti
.venv-train\Scripts\python scripts/train_detector.py --model yolo11n   # ~6 min
```

It writes `models/helipad_<model>.onnx` and a `.json` that describes it. The shipped
models were trained this way (pico 10 min, yolo11n 6 min on an RTX 5070 Ti): mAP50
0.995 (val) / 0.992 (unseen ground) for pico, 0.995 / 0.994 for yolo11n.

**Your own model** (any ultralytics YOLOv8/YOLO11 detector, or anything with the same
output) needs:

- an ONNX export without NMS inside (`format="onnx", opset=12, dynamic=False`), output
  `(1, 4 + classes, anchors)`;
- a `.json` with the same name next to it:

```json
{"model": "my-pad-net", "input_hw": [192, 256], "parameters": 1200000, "gflops": 0.45,
 "family": "pico", "width_multiple": 0.25, "max_fill": 1.0, "classes": ["helipad"]}
```

`input_hw` is the export size, `parameters` and `gflops` what ultralytics prints for it
(at that size); they price it on the boards. Optional: `family` (`pico` or `yolo11n`,
which ESP-DL benchmark is closer), `width_multiple` (activation memory), `max_fill` (how
much of the frame height the pad may fill before your model stops finding it; default
0.9, at most 1: a taller pad is cut at the top and the bottom, and no box can tell its
centre). The model is checked when it loads: a wrong input size, output layout or value
in the `.json` is an error before take-off, not in the air.

## What the simulator taught us

1. **Measure the landing, not the detector.** 95 % vs. 75 % of frames became the same
   landing precision. What decided it was the height at which vision stops.
2. **A box is not a centre.** A network boxes what it sees, so a pad cut by the frame
   edge has its box centre shifted towards the image centre - by up to a radius, at the
   lowest heights. The centre now comes from the uncut side, and along an axis the frame
   cuts on both sides it is unknown, not "zero".
3. **Labels have edge cases.** A pad seen very close through a strong lens lost its label
   because part of its rim lay outside where the lens model is valid; ~1 % of the visible
   pads were missing. And a pad seen only at a corner of the frame got the whole pad's box
   clipped to the frame, for 3-4 % of the partly visible pads more than 1.5 times (up to
   several times) as wide or tall as the piece in view. The models were retrained after both fixes.
4. **A box's height is not the pad's size.** A tilted view shortens the pad along one
   axis. Taking the box height as the radius read the range ~4 % long, and 10 % or more
   for one fix in ten; half the box's longer side is right.
5. **A second board is not free.** On a 34 g drone, the 5-10 g of a vision board cost
   1-2 of its ~5.7 minutes of hover, and push thrust-to-weight below 2.

## Sources

- esp32-opencv benchmarks (classical operations on the classic ESP32): https://github.com/joachimBurket/esp32-opencv
- ESP-DL, YOLO11n deployment and its benchmarks: https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_deploy_yolo11n.html
- ESP-Detection (espdet_pico): https://github.com/espressif/esp-detection
- ESP-DL model READMEs (coco_detect, pedestrian_detect): https://github.com/espressif/esp-dl
- TensorFlow Lite Micro for Espressif (ESP32 vs S3 timings): https://github.com/espressif/esp-tflite-micro
- motion_detect component (ESP32-S3 vs P4): https://components.espressif.com/components/espressif/motion_detect
- ESP-IDF external RAM (S3) and himem (classic ESP32): https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/external-ram.html, https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-reference/system/himem.html
- Pi Zero 2 W, YOLO11n with ncnn: https://mjrovai.github.io/EdgeML_Made_Ease_ebook/raspi/object_detection/cv_yolo.html
- Pi Zero 2 W power: https://www.cnx-software.com/2021/12/09/raspberry-pi-zero-2-w-power-consumption/
- Ultralytics YOLO11: https://docs.ultralytics.com/
