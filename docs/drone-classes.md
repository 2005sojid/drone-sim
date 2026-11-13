# Drone classes for autonomous work, and the least computer each needs

[Русская версия](drone-classes.ru.md)

`drone-sim classes` answers: for a drone of this size doing this job **on its own**, which
computers can see what it must see, what each one costs in flight time, and which is the
cheapest that does it all. `drone-sim ai` shows the table under it: published timings of
vision, depth and language models on drone computers.

```text
drone-sim classes                 # all five classes
drone-sim classes arm heavy       # some of them
drone-sim ai --boards pi5 orin_nano --tasks detect llm
```

## The classes

| Class | Profile | What it is for | Must | Minimum on board | T/W, flight time with it |
|---|---|---|---|---|---|
| `micro` | `esp32_mini`, 34 g 1S | indoor patrol between charges | land on the dock | ESP32 (classic), $5 | 1.68, 4.2 min |
| `small` | `build:local_a2212_3s`, 0.8 kg 3S | yard / greenhouse rounds, a camera that docks itself | land; see people from 6 m; stop for an obstacle from 3 m/s | ESP32-S3, $8 | 2.74, 7.5 min |
| `mid` | `quad450_jetson`, 1.7 kg 4S + 0.3 kg | inspection, mapping, small loads | land; people from 10 m; stop from 5 m/s; a typed command | Raspberry Pi 5 (CPU), $80 | 2.36, 16.2 min |
| `arm` | `quad450_arm`, 1.9 kg 4S + 0.25 kg box | picking up small items in calm or light air ([manipulator.md](manipulator.md)) | land; a fresh grasp point; people from 8 m; a command | Raspberry Pi 5 (CPU), $80 | 2.06, 13.5 min |
| `heavy` | `hexa_heavy_6s`, 4.2 kg 6S + 2 kg | delivering 1–3 kg, lifting sensors; flies on if a motor stops | land; people from 15 m; stop from 8 m/s; a command | Rockchip RK3588, $130 | 2.22 (1.48 on four motors), 16.6 min |

<sub>Hover until 20 % charge is left, 25 °C. The minimum is the cheapest computer **on the
drone** that does every job and keeps the drone flying well (T/W ≥ 1.4; the hexa ≥ 1.3
on four motors). A ground PC over Wi-Fi does the micro's and the small drone's jobs too,
and the report shows it, but only while the link holds: once it drops the drone is blind,
so it is not counted as autonomous.</sub>

The minimum is a floor, not a recommendation. A Pi 5 without an accelerator does the mid
drone's jobs **one at a time**: YOLO11n at 93 ms leaves little CPU for anything else, and
its language model takes every core for 2.6 s (the report says "ask while hovering"). A
Hailo-8L ($150) or an Orin Nano ($249) leaves room.

## How each job is judged

Every number comes from a published timing (below) and the drone's own physics; nothing
here is flown except the sway for `grasp`.

| Job | Passes when | From |
|---|---|---|
| `land` | an ArUco result at least every 0.5 s | the precision landing counts the marker lost after 1 s without one, so two must fit ([precision-landing.md](precision-landing.md)); the landing now **refuses** a slower vision pipeline before take-off |
| `people` | a person (0.45 m across) is still 12 px wide at the network's input from the class's survey height, with a result at least once a second | 12 px is about where nano detectors begin to find people in drone footage [E] |
| `avoid` | from its cruise speed the drone stops 1 m short of a person first seen at the detection range | reaction = result period + latency + 20 ms command + half the 0.3 s tilt-up; braking at its max tilt |
| `grasp` | the newest grasp-point result is no older than (gripper tolerance / sway speed) | the sway is flown: the drone holding position in 2 m/s gusty wind, its real sensors (22 cm/s for `arm`) |
| `commands` | a 200-token prompt read and a 40-token plan written in under 5 s | the largest language model that makes it |

For each job the report picks the best model with a published number on that board
(the one that sees furthest, stops fastest, or answers freshest) and names it.

## The AI catalogue (`drone-sim ai`)

Milliseconds per frame at batch 1, as the drone runs it. Every number is tagged:

- **V**: the vendor's or framework maintainer's number (Ultralytics, NVIDIA, Hailo, Rockchip, Espressif, Luxonis);
- **I**: an independent measurement (papers, community benchmarks);
- **F**: our fit of a board's per-frame overhead (resize, decode, NMS) to independent measurements, where the vendor gives the network alone;
- **E**: an estimate, rare and explained (classical ArUco on each board: the simulator's
  own per-board estimates in `companion/devices.py`, the same the landing uses).

**A model with no published number on a board is not estimated**: the cell stays empty
and the class report says "not published". Where two sources disagree the slower one is
used. Sources are listed in `src/drone_sim/autonomy/catalog.py` (read 2026-11-13).

What is in it: object detection (YOLO11n/s, YOLOv8n/s, SSD-MobileNetV2, ESP-DL's
pedestrian model), segmentation, keypoints, depth from one camera (Depth Anything,
SC-DepthV3, FastDepth), detection by a text prompt (YOLO-World, Grounding DINO),
visual SLAM (ORB-SLAM3), ArUco, and language / vision-language models (Qwen2.5 0.5–1.5B,
Llama 3.2 1–3B, SmolVLM, Qwen2-VL 2B) as tokens per second, writing and reading.

Boards: ESP32, ESP32-S3, ESP32-P4, Pi Zero 2 W, Pi 5, Pi 5 + Hailo-8L / Hailo-8, RK3588,
Jetson Orin Nano Super, Orin NX, OAK-D Lite, and a ground PC.

## The heavy hexa and a stopped motor

`hexa_heavy_6s`: a 900 mm carbon hexa, six T-Motor MN4014 KV330 on 15×5 props, 6S
10 Ah, Pixhawk-class FC, 4.2 kg without payload. The motors and props are calibrated on
T-Motor's own test table (thrust and current within 3.3 %; vendor numbers, nobody
independent measured them, and the table's rpm does not fit, so climb and descent are
less sure).

A hexa can lose a motor and keep flying, if the flight controller notices. Modelled as
PX4 does it:

- **Detection** from the ESCs' current telemetry: a motor drawing under a fifth of the
  others' current while commanded well above idle, for 1 s (`fc.motor_failure_detect_s`;
  PX4's `FD_ACT_EN`). 0 turns it off, PX4's default.
- **Allocation without it**: the opposite motor is stopped too (PX4's
  `CA_FAILURE_MODE 1`), four symmetric ones remain. Thrust, roll and pitch hold; yaw is
  lost (two pairs spinning opposite ways cannot turn it without rolling), so the heading
  wanders. On a quad nothing is left: it falls.

Flown (`tests/test_motor_failure.py`), motor 1 stops in a 5 m hover:

| Payload | Detection | What happens |
|---|---|---|
| 2 kg | on (1 s) | stays above 4 m, heading wanders under 150°/s; the FC says "motor 1 failed: flying on 4, motor 4 opposite it stopped too (no yaw control): land" |
| 2 kg | off | the yaw loop fights a torque it cannot balance: it spins over 300°/s, as users report |
| 3 kg | off | comes down |
| 3 kg | on | stays above 3 m |

The `heavy` class therefore asks for T/W ≥ 1.3 **on four motors** (it held its height at
1.33): with 2 kg it has 1.48; with 5 kg it would still lift on six (T/W ≥ 1.4) but not on
four, and the report fails it.

## What it does not tell you

- **Jobs are judged one at a time.** Running the landing marker, a people detector and a
  language model at once on one board shares its CPU / accelerator; that is not summed
  (except the warning for a language model on the CPU).
- **Accuracy is not scored**, only speed and range: int8 quantisation and real images
  (the networks here never saw one) cost accuracy that no timing shows.
- **Thermal throttling** and a busy board's frame age are not modelled.
- `grasp` says whether the **computer** is fast enough. Whether the drone holds still
  enough is another matter: flown, the arm drone grasps 49 of 50 times calm, 34 in
  1 m/s and almost never from 2 m/s gusty wind, on any computer
  ([manipulator.md](manipulator.md)).
- The heavy hexa's frame mass and the dock it would land on are estimates; its delivery
  (a release hook, a winch) is not simulated.
