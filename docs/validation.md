# How real are the numbers? Checks against published measurements

[Русская версия](validation.ru.md)

Nothing on this page was used to tune the simulator: each check takes a real drone, board or
sensor that someone measured and published, puts it into the simulator, and compares. Where
the simulator was *calibrated* on data (the motor benches in
[propulsion-validation.md](propulsion-validation.md)), that is not a check, and it is not
counted here.

No hardware of our own was measured yet: these are other people's measurements. The last
section lists the cheapest real tests that would close the biggest gaps.

**Bottom line**

| Part | Checked against | Simulator vs. measured | Verdict |
|---|---|---|---|
| Micro quad (Crazyflie class): flight time | Bitcraze datasheet | ~7.6 vs 7 min (+9 %) | good (semi-independent: same motors as the calibration) |
| 2312 960 kV + 9.4" on 3S: max thrust | DJI E310 spec | 741 vs 800 g (−7 %) | good |
| F450, 920 kV, 10x3.8, 4S, 0.94 kg: hover | forum report | 7.2 vs 6–7 A (+3…20 %) | fair, pessimistic |
| F450, A2212 + 1045, 3S 5000, ~1.6 kg: flight time | forum report | 12 vs 7–10 min | **optimistic by 20–70 %** |
| Neural network time on ESP32-S3 / P4 | Espressif ESP-DL benchmarks (other models, sizes) | within ±8 % in a model family, +22 % across families | good |
| Neural network time on Pi Zero 2 W | two published runs | ±35 % | fair |
| Hailo-8L on a Pi 5 | Hailo model zoo + a measured app | 30 ms vs ~16–20 ms | conservative |
| int8 instead of float on the ESP | our models, simulated int8 | finds the pad as often; boxes a bit looser | small effect |
| ESP32-CAM frame rate | measured stream (arXiv 2505.24081) | 15 fps used vs 44 fps possible at QVGA | conservative |
| GPS velocity error | u-blox M8 / M10 datasheets | 0.06 vs ~0.05 m/s | good, slightly conservative |
| Optical flow (PMW3901) velocity error | BatDeck paper | 0.037–0.042 vs ~0.03 m/s on a textured floor; ~0.3 on a plain one | conservative on texture, **optimistic on a plain floor** |
| ToF rangefinder (VL53L1X) range | ST datasheet | 4 m vs 3.6 m dark, 1.7 m daylight, 0.7 m strong light | **optimistic outdoors** |
| Gusts near the ground | MIL-F-8785C (Dryden) | 25 % vs ~18 % of the 10 m wind | conservative (~1.4x stronger) |
| Landing accuracy | AprilTag landing on a charging pad (Brommer et al.) | see section 7 | same range |

So the simulator is conservative where it is uncertain about computers, cameras and wind,
and optimistic in three places: datasheet-only flight time of big cheap builds, optical flow
over plain floors, and a ToF rangefinder in daylight. Section 5 measures how much the last
two change a landing.

## 1. Whole vehicles

Each vehicle is rebuilt in the constructor (`drone-sim build`) from its published parts, with
extra mass to reach the reported weight, and analysed in hover. Script:
`tests/test_validation.py`.

| Vehicle | Reported | Simulator |
|---|---|---|
| Crazyflie 2.1: 27–29 g, 250 mAh 1S, 7x16 motors, 45 mm props ([datasheet](https://www.bitcraze.io/documentation/hardware/crazyflie_2_1/crazyflie_2_1-datasheet.pdf)) | 7 min | 6.1 min to 20 % reserve, ~7.6 min to empty; hover 7 W (Bitcraze's [bench](https://www.bitcraze.io/documentation/repository/crazyflie-firmware/master/functional-areas/pwm-to-thrust/): 7.7 W at 28.6 g) |
| DJI E310: 2312 960 kV, 9.4x5.0, 12 V ([spec](https://www-v1.dji.com/e310/spec.html)) | max 800 g per rotor | 741 g |
| F450, 920 kV, 10x3.8, 4S 2200, 0.94 kg ([forum](https://discuss.ardupilot.org/t/f450-battery-drain/50120)) | hover 6–7 A, 20+ min | 7.2 A, 14.8 min to reserve, ~18.5 to empty |
| F450, A2212 1000 kV, 1045, ~1.2 kg + 3S 5000 mAh ([forum](https://discuss.ardupilot.org/t/typical-flight-time-and-tips-to-extend-it/69659)) | 7–10 min | 12.0 min to reserve |

The Crazyflie row shares its motors with the bench data the micro was calibrated on, so it
mostly checks the battery and electronics model. The DJI row is a manufacturer's own number.
The two forum rows are single reports with rough weights, and they err in opposite directions;
they say a cheap build from datasheet numbers is good to about ±25 % in flight time, worse
than the ±15–20 % that [propulsion-validation.md](propulsion-validation.md) estimated. The
A2212 + 1045 case is optimistic again, as the only earlier independent A2212 test was (+24 %
thrust per watt): treat a cheap A2212 build's predicted flight time as 20–30 % too long until
it is weighed and timed.

No reputable thrust table for the A2212 1000 kV with 8045 or 1045 props was found (only
retailer claims): a kitchen-scale test of one motor (section 8) is the missing piece.

## 2. Vision computers

How long a network takes on a board is predicted from its size: milliseconds per GFLOP,
measured once per board and model family (`companion/devices.py`). The check: predict other
models and input sizes that Espressif and others measured, and compare.

| Predicted | From | Predicted | Measured | Error |
|---|---|---|---|---|
| espdet_pico 416 (0.60 GFLOPs), S3 | espdet_pico 224 | 445 ms | 418–423 ms + pre/post | +3…6 % |
| espdet_pico 416, P4 | espdet_pico 224 | 181 ms | 174–177 ms + pre/post | −4…+4 % |
| yolo11n 640, S3 | yolo11n 320 | 3964 ms | 4006 ms (51.5 + 3906.3 + 48.0) | −1 % |
| yolo11n 640, P4 | yolo11n 320 | 1288 ms | 1396 ms (15.3 + 1366.0 + 14.6) | −8 % |
| yolo11n 320, S3, with the *pico* rate | espdet_pico 224 | 1209 ms | 992 ms | +22 % |

Sources: ESP-DL [coco_detect](https://github.com/espressif/esp-dl/blob/master/models/coco_detect/README.md),
cat / dog / face detect READMEs, and [esp-detection](https://github.com/espressif/esp-detection)
for espdet_pico's GFLOPs. Within a family the scaling holds to ±8 %; across families it is
off by ~20 %. Our helipad models are YOLO11 variants, close to both families: expect ±20 %.

**Pi Zero 2 W.** Two published runs disagree per GFLOP: YOLOv8n at 320 (2.2 GFLOPs) in
519 ms, and YOLO11n at 640 (6.55 GFLOPs) in 2748 ms, both ncnn
([Rovai](https://mjrovai.github.io/EdgeML_Made_Ease_ebook/raspi/object_detection/cv_yolo.html)):
238 vs 420 ms per GFLOP (big inputs no longer fit its cache). The simulator uses 318, between
them: ±35 %.

**Hailo-8L on a Pi 5.** The model zoo gives 157 fps for yolo11n at 640 (6.4 ms), but that is
the bare chip on a PC; on a real Pi 5 a user measured yolov8n at 62 fps against the zoo's 201
([Hailo forum](https://community.hailo.ai/t/yolov8n-real-performance-didnt-expected-from-hailo-model-zoo-documentation/18904)).
Scaled the same way, yolo11n is ~16–20 ms on a Pi 5; the profile assumes 30 ms with pre- and
post-processing: conservative.

## 3. int8 on the ESP: does the model get worse?

The simulator runs the float model on the PC; an ESP32-S3 or P4 runs it in int8. Fake
quantization in PyTorch, scales from 256 training images, measured on the same validation and
unseen-ground sets as in [vision.md](vision.md):

| Model | Weights / activations | mAP50 val / unseen | mAP50-95 val / unseen |
|---|---|---|---|
| `pico` | float | 0.995 / 0.992 | 0.984 / 0.939 |
| `pico` | int8, per-channel scales | 0.994 / 0.992 | 0.968 / 0.917 |
| `pico` | int8, power-of-two per tensor (ESP-DL style) | 0.995 / 0.990 | 0.952 / 0.900 |
| `yolo11n` | float | 0.995 / 0.994 | 0.990 / 0.976 |
| `yolo11n` | int8, per-channel | 0.995 / 0.991 | 0.975 / 0.942 |
| `yolo11n` | int8, power-of-two | 0.995 / 0.993 | 0.984 / 0.962 |

It finds the pad as often (mAP50); only the boxes are a few percent looser (mAP50-95), i.e.
the centre moves by a fraction of a pixel to a pixel. The landing error is ~10 cm, set by
other things (vision.md), so the simulator does not model int8. Espressif's own quantizer
(esp-ppq) may do better or worse than this simple scheme; a real board (section 8) settles it.

## 4. Camera and link

* **Frame rate.** An ESP32-CAM streaming JPEG over HTTP delivered 44 fps at 320x240 and 14 fps
  at 640x480 ([arXiv 2505.24081](https://arxiv.org/html/2505.24081v1)). The micro's profile
  uses 15 fps: conservative.
* **Wi-Fi video latency** (90 ± 30 ms in the profile): no measured number was found, only a
  hobby project's claim of 90–110 ms with raw Wi-Fi injection
  ([hx-esp32-cam-fpv](https://github.com/RomanLut/hx-esp32-cam-fpv)). Unverified.

## 5. Position sensors

* **GPS.** u-blox NEO-M8: velocity 0.05 m/s, position 2.5 m CEP over 24 h static
  ([datasheet](https://www.rcscomponents.kiev.ua/datasheets/neo-m8_datasheet.pdf)); MAX-M10S:
  1.5 m CEP, 0.05 m/s ([datasheet](https://content.u-blox.com/sites/default/files/MAX-M10S_DataSheet_UBX-20035208.pdf)).
  The simulator: 0.06 m/s, and a slowly wandering position (0.7 m) plus a 1.5 m error in the
  pad's surveyed coordinate. Fine for a landing that lasts a minute.
* **Optical flow (PMW3901).** Fused with the IMU at 0.55 m, the paper's mean squared error
  of velocity was 0.001 over carpet and 0.082 over a plain table
  ([BatDeck, arXiv 2412.10048](https://arxiv.org/html/2412.10048), Table III; the unit is
  printed as m/s, read here as (m/s)²): ~0.03 and ~0.29 m/s. The simulator's error is
  0.02 m/s + `flow_noise_per_m` × height: 0.042 m/s at 0.55 m on the micro (0.04 per metre)
  and 0.037 on a build (0.03). A little pessimistic on a textured floor, ~7x optimistic on a
  plain one. One paper, one height, one drone: a real sensor over your floor settles it.
* **ToF rangefinder (VL53L1X).** Long mode, white target: 3.6 m in the dark, 1.66 m at
  moderate ambient light, 0.73 m in strong light; ±20–25 mm
  ([ST DS12385](https://www.makerguides.com/wp-content/uploads/2024/10/VL53L1X-Datasheet.pdf)).
  The profile has 4 m.

What this does to a landing (`drone-sim matrix --preset sensors`, 50 landings per cell):

Micro drone, standard camera; each cell: within 15 / within 25 cm (share of 50 landings) · median miss, cm (—: fewer than half landed at all).

| Sensors | Wind, m/s | ArUco, PC | ArUco, S3 | YOLO-pico, PC | YOLO-pico, S3 |
|---|---|---|---|---|---|
| profile (flow 0.02 + 0.04 m/s per m, ToF 4 m) | 0 | 92 / 100 % · 7 | 96 / 100 % · 6 | 80 / 100 % · 10 | 72 / 100 % · 9 |
| profile (flow 0.02 + 0.04 m/s per m, ToF 4 m) | 3 | 40 / 80 % · 16 | 62 / 94 % · 12 | 32 / 66 % · 18 | 32 / 86 % · 17 |
| flow as measured over carpet (0.02 + 0.022) | 0 | 96 / 100 % · 6 | 100 / 100 % · 5 | 92 / 100 % · 8 | 96 / 100 % · 9 |
| flow as measured over carpet (0.02 + 0.022) | 3 | 44 / 88 % · 16 | 64 / 96 % · 12 | 32 / 70 % · 19 | 42 / 70 % · 17 |
| flow over a plain floor (0.02 + 0.5) | 0 | 0 / 0 % · — | 0 / 0 % · — | 0 / 0 % · — | 0 / 0 % · — |
| flow over a plain floor (0.02 + 0.5) | 3 | 0 / 0 % · — | 0 / 0 % · — | 0 / 2 % · — | 0 / 0 % · — |
| ToF in daylight (1.6 m) | 0 | 94 / 100 % · 8 | 94 / 96 % · 6 | 82 / 98 % · 11 | 82 / 98 % · 10 |
| ToF in daylight (1.6 m) | 3 | 50 / 88 % · 15 | 50 / 90 % · 15 | 42 / 88 % · 16 | 44 / 80 % · 15 |
| ToF in strong light (0.7 m) | 0 | 6 / 8 % · — | 4 / 4 % · — | 6 / 8 % · 74 | 4 / 6 % · 90 |
| ToF in strong light (0.7 m) | 3 | 0 / 2 % · — | 2 / 4 % · — | 4 / 10 % · 79 | 0 / 4 % · 106 |

<sub>Measured 2026-11-13, after the 2026-11-12 audit ([status.md](status.md)).</sub>

* **The flow's measured noise** (carpet) lands a little closer than the profile in calm air
  (medians 5–9 instead of 6–10 cm) and the same in wind: the profile is the conservative one.
* **A plain floor** (no texture for the flow sensor) and **strong light** (the ToF gives out
  at 0.7 m, below the 2 m search height) end almost every landing: the drone drifts off, loses
  the pad, touches down far from it or crashes (145 of the 400 plain-floor runs). Above the rangefinder's range the simulator treats
  the flow as nearly unusable (0.5 m/s); a firmware that scales it with the barometer would
  do better, so the strong-light row is the pessimistic end. The conclusion stands either
  way: **a flow-only drone needs texture under it and shade (or indoors)**. A patterned mat
  around the dock gives the first.
* **ToF in daylight** (1.6 m) changes nothing the scatter can show: within 15 cm the
  shares move up to 12 points either way, within 25 cm up to 22 (YOLO on the PC at 3 m/s,
  and upward, which a shorter rangefinder cannot cause). Even the profile's own ArUco on the
  PC and on the S3 differ by 22 points at 3 m/s: that is how far 50 chaotic flights scatter.
  The vision steers the approach, and the rangefinder matters mostly for the last metre.

## 6. Wind

Gusts in the simulator: standard deviation 25 % of the mean wind at 10 m, correlated over
2 s. The military low-altitude Dryden model (MIL-F-8785C, as in
[MathWorks' block](https://www.mathworks.com/help/aeroblks/drydenwindturbulencemodelcontinuous.html)):
σw = 0.1·W20, σu = σw / (0.177 + 0.000823·h)^0.4 with h in feet, so ~0.19–0.20·W20 at 1–3 m
height, and W20 (at 6 m) is ~0.92 of the 10 m wind over grass: **~18 % of the 10 m wind**.
The simulator's gusts are ~1.4x stronger (a rougher site). The Dryden length scale at 1–3 m
(8–23 m) gives 1.6–4.6 s at 5 m/s, around the simulator's 2 s.

## 7. Landing accuracy against a real system

Brommer et al. ([arXiv 1908.06381](https://ar5iv.labs.arxiv.org/html/1908.06381)) landed a
quad on a 90x90 cm charging pad with AprilTags (one 48 cm and three 15 cm), approaching from
4 m. Touchdown error, 2σ: 0.11 / 0.08 m indoors (27 landings, Vicon), 0.37 / 0.28 m outdoors
(21 landings, RTK), 0.09 / 0.08 m in their own simulator with 30 km/h wind. Our micro with a
50 cm ArUco marker in calm air: 90 % within 13 cm (50 landings), the same range as their
indoor result. Their outdoor result is 3x worse than their simulator; expect a real outdoor
landing to be worse than any simulator says, ours included.

For docks: a conductive-tile pad ([Skycharge](https://skycharge.squarespace.com/case-studies/avy-vtol-drone-operations))
tolerates 400 mm. A commercial dock with a 50 cm landing board claims its drones land
within 3 cm ([Heisha D50, press](https://dronedj.com/2022/05/27/heisha-d50-drone-dock-dji-autel/)):
that is what the maker says its drone achieves, not what the dock requires. See
[hardware-matrix.md](hardware-matrix.md) for what each tolerance needs.

## 8. What is still unverified, and the cheapest real test for it

| Gap | Real test | Cost |
|---|---|---|
| Flight time of a cheap A2212 build (±25 %, likely optimistic) | one motor + prop + ESC + pack on a kitchen scale, an inline RC wattmeter (a multimeter's fused 10 A range is too little for 10–15 A): thrust and current at 4–5 throttle steps, see [build-safely.md](build-safely.md#6-the-bench-test-a-wattmeter-not-a-multimeter) | parts of the build + a ~10 USD scale + a ~10 USD wattmeter |
| Network time on our own model, int8 accuracy | an ESP32-S3 camera board (XIAO ESP32S3 Sense or ESP32-S3-CAM) running the model | 10–15 USD |
| Wi-Fi video latency | the same board streaming to the PC, a phone stopwatch filmed through it | 0 |
| Flow and ToF outdoors | the flow sensor on a stick over your real landing surface | ~10 USD |
| Detector on real images | a phone video over a printed pad (100 frames are enough for a test set) | paper |
