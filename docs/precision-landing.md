# Precision landing on an ArUco marker

[Русская версия](precision-landing.ru.md)

The drone takes off, flies to the pad's GPS coordinate, finds a 50 cm ArUco marker with
its downward camera and lands on it. The marker is real OpenCV, not a simulated detector:
it runs on the image a real camera would deliver, at the time the real hardware would
deliver it.

```powershell
drone-sim land                                    # 5" quad, onboard Pi 5 + Hailo, in a window
drone-sim land esp32_mini --wind 4                # ESP32 micro, CV on the PC over Wi-Fi
drone-sim land quad450_jetson --headless --runs 20 --wind 5   # statistics
drone-sim fly                                     # fly manually, press G for the autopilot
```

Any stick movement during the mission hands control back to you (`ALT_HOLD`).

![precision landing](media/precision_landing.gif)

## What is modelled, and why it matters

A clean simulation lands within a centimetre every time and teaches nothing. A real
landing fails for reasons that are all in this chain:

```text
 camera ──► image chain ──► computer ──► (link) ──► CV ──► landing logic ──► (link) ──► FC
 30 fps     blur, lens       benchmark    Wi-Fi       ArUco    odometry frame    UART / Wi-Fi
            distortion,      latency,     latency,    + PnP    state machine
            noise            busy = drop  loss, JPEG
```

| Stage | Model | Where |
|---|---|---|
| Camera | Rendered at the profile's resolution and fps. **Motion blur** from the drone's angular and linear speed over the exposure time; **barrel distortion** (`distortion_k1`); **sensor noise**. Intrinsics from the field of view, as a calibration would report them. | [`sensors/camera.py`](../src/drone_sim/sensors/camera.py) |
| Mount | Down camera under the frame. A main camera tilted to −90° (the ESP32 micro) also counts. When the drone tilts against the wind, the camera tilts with it. | [`physics/scene.py`](../src/drone_sim/physics/scene.py) |
| Computer | Each profile lists **benchmarks** (ms per 640×480 frame) for its board. Latency scales with pixel count. While the computer is busy, new frames are **skipped**. The load sets the power draw, which drains the battery. | [`companion/hardware.py`](../src/drone_sim/companion/hardware.py) |
| Link | With no onboard computer, video goes to the PC: **latency + jitter, frame loss, JPEG** at the profile's quality, fps cap. Commands come back with their own latency and loss. | [`companion/hardware.py`](../src/drone_sim/companion/hardware.py) |
| Detector | `cv2.aruco` + `solvePnP (IPPE_SQUARE)`, then camera → body → world using the **estimated** attitude at the moment of capture. | [`perception/aruco.py`](../src/drone_sim/perception/aruco.py) |
| Flight controller | The FC flies on its **estimate** (GPS or optical flow, barometer or rangefinder, attitude errors), not on the truth. `GUIDED` mode takes velocity setpoints, as PX4 `OFFBOARD` / ArduPilot `GUIDED` do. | [`sensors/estimator.py`](../src/drone_sim/sensors/estimator.py), [`fc/controller.py`](../src/drone_sim/fc/controller.py) |
| Wind | Mean wind with height shear and random gusts. It pushes on the body and the rotors through their airspeed. | [`physics/wind.py`](../src/drone_sim/physics/wind.py) |

## The landing logic

[`missions/precision_landing.py`](../src/drone_sim/missions/precision_landing.py)

```text
TAKEOFF ─► GOTO (GPS hint, ±1.5 m) ─► SEARCH (square spiral) ─► ALIGN ─► FINAL ─► LANDED
                                          ▲                       │  ▲
                                          └──── re-search ◄─ LOST ◄┘  └─ re-acquired
```

- **Search altitude comes from the camera.** It is the height at which the marker is still
  about 26 px wide in the image. That gives 7.6 m for the Pi camera (640×480) but only
  3.8 m for the ESP32's OV2640 (320×240).
- **Latency compensation.** Every detection becomes a target position in a local
  odometry frame (the integral of the FC's velocity estimate) using where the drone was
  *when the frame was exposed*. The pad does not move, so a 150 ms old fix is as good as a
  fresh one. Why not GPS position: it wanders by tens of centimetres within seconds, while
  velocity is smooth. PX4's landing-target estimator does the same.
- **Descent cone.** The drone descends only while it is within `0.15 m + 12 %` of its
  height from the target, otherwise it stops and corrects.
- **FINAL.** Below about 0.7 m the marker no longer fits the frame. The drone commits and
  descends blind on odometry, with sideways speed limited to almost zero.
- **LOST.** If the marker is lost for 1 s, the drone stops descending. After 2 s it climbs
  to see more, and after 10 s it searches again. After three failed re-searches it lands
  in place.

## What the simulator taught us (and what it will teach you)

All of these turned up as failures in the simulator first, and all of them happen on
real drones:

1. **Tip-over on touchdown.** A drone landing with 0.3 m/s of sideways speed catches its
   legs, pivots, and its tilted thrust pushes it over. The flight controller cannot hold
   it: pivoting around a leg has far more inertia than rotating in the air. The fixes are
   the ones ArduPilot and PX4 use: spool the motors down as soon as ground contact is
   suspected, level out, stop the position loop, and kill sideways speed before
   touchdown.
2. **GPS is not a ruler.** Tracking the marker in GPS coordinates gave 30 cm misses in
   calm air. Tracking it relative to the drone's own motion brought that down to a few cm.
3. **A fixed camera looks away in wind.** Holding position in 7 m/s of wind takes 10–18°
   of tilt. A downward camera tilts with the drone, and near the ground the marker slides
   out of the frame. Real fixes: a gimbal, a wider lens, or a nested marker (a small one
   inside the big one, for the last metre).
4. **A slow drone needs a gentle position loop.** The 450 with 10" props has a slow
   velocity loop. A position gain tuned for the nimble 5" made it ring around the pad.
   The gain is now derived from the FC's velocity gain (PX4 keeps a ratio of about 2).
5. **The baro is offset at arming.** Takeoff is complete when the FC says so, not when the
   estimated altitude crosses an absolute number.

## Results

| Profile | CV runs on | Wind | Landed within 25 cm | Median error | 90 % within | Mean time |
|---|---|---:|---:|---:|---:|---:|
| `esp32_mini` | PC over Wi-Fi (≈130–230 ms) | calm | 10/10 | 4 cm | 8 cm | 17 s |
| `esp32_mini` | PC over Wi-Fi | 5 m/s | 9/10 | 15 cm | 24 cm | 26 s |
| `quad5_pi5_hailo` | onboard Pi 5 (43 ms, 24 % load, +1.3 W) | calm | 10/10 | 11 cm | 15 cm | 21 s |
| `quad5_pi5_hailo` | onboard | 5 m/s | 7/10 | 19 cm | 33 cm | 27 s |
| `quad450_jetson` | onboard Jetson (50 ms, 29 % load) | calm | 9/10 | 12 cm | 25 cm | 20 s |
| `quad450_jetson` | onboard | 5 m/s | 7/10 | 18 cm | 29 cm | 41 s |

No crashes in 60 runs. Two things stand out:

- The tiny ESP32 lands *more* precisely in calm air than the GPS quads. Its velocity comes
  from optical flow, which gets better close to the ground, while GPS velocity keeps its
  ~6 cm/s error, and that error adds up in the blind last 0.7 m. This is why real
  precision-landing kits add a downward flow sensor and a rangefinder.
- In wind, the heavy 450 with slow 10" props takes twice as long: it has to wait for the
  gusts to let it settle inside the descent cone.

Each line is 10 landings with different random seeds (wind, gusts, sensor errors, link
loss, GPS error of the pad's coordinate). Gusts are 25 % of the mean wind. Error is the
true distance between the drone's centre and the marker's centre after touchdown.

## Plugging in your own detector

The landing logic only needs a `TargetObservation` (offset to the target in world axes
plus the capture time). To try something else, such as AprilTag, a learned detector or
an IR beacon, replace `ArucoDetector.observe` in
[`perception/aruco.py`](../src/drone_sim/perception/aruco.py). Then add your board's
timing for it in the profile under `compute.benchmarks`, and the pipeline schedules it
like the real thing.
