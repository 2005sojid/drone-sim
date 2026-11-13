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

Any stick movement during the mission hands control back to you (`LOITER`: the drone
brakes and holds its spot; `ALT_HOLD` on a drone without GPS or optical flow).

The same mission lands on a plain helipad with a classical or a learned detector
(`--detector classic-edges`, `--detector yolo-pico`, your own `.onnx`), and `--cv-on` moves
the vision onto another board (`ground`, `esp32`, `esp32s3`, `esp32p4`, `pizero2w`). That
comparison has its own page: [Vision: classical CV vs YOLO](vision.md).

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
| Link | With no onboard computer, video goes to the PC: **latency + jitter, JPEG** at the profile's quality, fps cap. **Losses come in bursts**, occasional **stalls** hold a frame up, and frames arrive **in order**. During a stall the sender is blocked, as over TCP: frames taken meanwhile are never sent, and the next one is fresh. Commands come back with their own latency and loss. | [`companion/hardware.py`](../src/drone_sim/companion/hardware.py) |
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
- **Centre, then commit.** On the last stretch above 0.7 m the drone descends at full
  rate only within the commit radius (`10 cm + 6 %` of height) and creeps down while it
  centres. Below 0.7 m it holds height until it is centred.
- **FINAL.** Below about 0.7 m the marker no longer fits the frame. Once the error is
  inside the commit radius and the drone is not drifting, it commits and descends blind on
  odometry, with sideways speed limited to almost zero.
- **LOST.** If the marker is lost for 1 s, the drone stops descending. After 2 s it climbs
  to see more, and after 10 s it searches again. After three failed re-searches it lands
  in place.
- **Limits, so a failed landing ends instead of flying on.**
  - **The search stays near the hint:** within 3 × the hint's error + 1 m of odometry
    drift (5.5 m for a ±1.5 m GPS hint; `search_radius_m`). The spiral used to grow to
    ~40 m at 8 m of height and fly into trees. When the area is covered without a
    sighting it is flown again from the hint, until the 90 s search timeout lands it in
    place.
  - **Flying to the hint:** no 0.5 m closer in 20 s (a headwind the drone cannot beat)
    → land in place (`progress_timeout_s`), instead of hanging there until the battery
    failsafe.
  - **Settling over the pad:** 60 s, then land in place (unchanged).
- **Too slow a vision pipeline is refused before take-off.** The mission counts the
  marker lost after 1 s without a result, so it needs one at least every 0.5 s; a
  detector and computer that cannot deliver that (YOLO on a classic ESP32: one result in
  7 s) raise an error naming both, instead of searching until something ends the flight.
  It refuses only what surely cannot work: a network's or ArUco's time per frame is
  fixed, but a classical detector is timed on an empty frame, a lower bound (a busy
  picture takes longer, and that shows in flight, not before it).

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
4. **A slow drone needs a gentle position loop.** The 450 with 9.5" props has a slow
   velocity loop. A position gain tuned for the nimble 5" made it ring around the pad.
   The gain is now derived from the FC's velocity gain (PX4 keeps a ratio of about 2).
5. **The baro is offset at arming.** Takeoff is complete when the FC says so, not when the
   estimated altitude crosses an absolute number.
6. **A landing detector can see the ground at 6 m.** "We ask to descend but do not move"
   is also true when the drone simply follows a slow descent: −0.1 m/s commanded, and the
   "not moving" threshold was 0.15 m/s. In wind the detector kept firing in mid-air, the
   FC cut thrust and stopped holding position. PX4 requires the commanded descent to be
   clearly above the threshold, and so does this FC now. A consequence for your own code:
   land at a normal landing speed (≥ 0.3 m/s). Creep down and the FC will not notice the
   ground.
7. **Landing gear geometry decides tip-overs.** With legs under the body (11 × 11 cm on a
   450 with 12 cm legs) the drone tipped at 20° and went over on a 0.4 m/s gusty
   touchdown. With legs under the arms (22 × 22 cm, like an F450) the same touchdowns
   are fine.
8. **Wind shear in the last half metre.** The wind is weaker near the ground. The velocity
   loop's integrator still holds the tilt it learned higher up, so during the blind final
   descent the drone accelerates *into* the wind and lands 10–30 cm upwind. A slow
   (9.5-inch) frame cannot correct it in time. Real fixes: see the marker all the way down
   (a nested marker or a gimbal), or a faster velocity loop.
9. **Commit only when centred.** If the descent cone is wider than the commit radius, the
   drone arrives at the commit height off centre, never commits, and keeps descending
   until it touches down with that error.

## Results

| Profile | CV runs on | Wind | Landed within 25 cm | Median error | 90 % within | Mean time |
|---|---|---:|---:|---:|---:|---:|
| `esp32_mini` | PC over Wi-Fi (≈130–230 ms, stalls up to 1–2 s) | calm | 10/10 | 8 cm | 15 cm | 18 s |
| `esp32_mini` | PC over Wi-Fi | 5 m/s | 7/10 | 16 cm | 31 cm | 26 s |
| `quad5_pi5_hailo` | onboard Pi 5 (43 ms, 23 % load, +1.3 W) | calm | 10/10 | 7 cm | 14 cm | 22 s |
| `quad5_pi5_hailo` | onboard | 5 m/s | 7/10 | 12 cm | 28 cm | 28 s |
| `quad450_jetson` | onboard Jetson (50 ms, 29 % load) | calm | 10/10 | 5 cm | 11 cm | 20 s |
| `quad450_jetson` | onboard | 5 m/s | 9/10 | 14 cm | 25 cm | 29 s |

<sub>Measured 2026-11-12 after the audit (FC failsafes, wind integrator, rate D term, the
micro's 72 ms motors, rangefinder ray, no compass on the micro).</sub>

Ten landings per row are few: the same `esp32_mini` with video to the PC (ArUco, stock 66° lens), flown 50 times in
[hardware-matrix.md](hardware-matrix.md), gives a median of 7 cm and 90 % within 13 cm in
calm air, and 40 of 50 within 25 cm, a median of 16 cm and 90 % within 29 cm at 5 m/s.

No crashes in 60 runs, and none gave up (could not settle over the marker within 60 s
and landed in place). The error statistics are for the landings on the pad. What stands
out:

- In calm air the three land within a few cm of each other (median 5–8 cm), which is
  within the noise of 10 landings. The micro used to land the most precisely (4 cm). No
  single change of the audit explains the 8 cm: rolled back one at a time (its motors'
  measured 72 ms lag, the compass it does not have, the rangefinder's offset and noise)
  the same 10 landings give 5–8 cm, and all three together 5 cm. The 50-landing matrix
  ([hardware-matrix.md](hardware-matrix.md)) is the number to trust.
- Wind costs every drone 5–9 cm of median error, mostly in the blind last 0.7 m through
  the wind shear (lesson 8).
- The heavy 450 with slow 9.5" props used to be the weakest in wind (4/10, four gave up,
  52 s). Two FC fixes changed that: the wind integrator was capped at 0.35 g and now goes
  up to the tilt limit, and its angle loop now reaches the gain real autopilots fly. Its
  fixed camera still tilts by 10–18° to hold position in wind, which is the case for a
  gimbal.

Each line is 10 landings with seeds 10–19 (wind, gusts, sensor errors, link
loss, GPS error of the pad's coordinate). Gusts are 25 % of the mean wind. Error is the
true distance between the drone's centre and the marker's centre after touchdown.
Reproduce a line with `drone-sim land quad450_jetson --headless --runs 10 --wind 5 --seed 10`.
With 10 landings per line, a change of one landing is noise: after the link-stall fix
(frames are fresh after a stall) the ESP32 in wind went from 8/10 to 7/10, faster but
with two landings 34 and 43 cm off.

The table was re-measured after the propulsion and battery models were calibrated on
bench data (docs/propulsion-validation.md). Precision did not change beyond that noise;
the energy per landing did (the 5" now uses ~70 mAh calm, ~100 mAh in wind, up from
45 / 58), because the old model under-estimated hover power.

Re-measured once more after the ESC startup current limit and the 0.5 s motor spool-up
were added (2026-11-05): again within the noise of 10 runs. The 5" in wind went from 7/10
to 6/10 (one landing at 26 cm instead of under 25), the ESP32's calm median from 3 to
4 cm; the 450 is where it was.

An earlier version of this page reported better numbers for wind (for example 7/10 for
the 450). An independent review found that they included two bugs: tip-overs were
counted as landings, and the landing detector fired in mid-air. Both are fixed, and the
table above is measured after the fixes.

## Plugging in your own detector

A trained YOLO model plugs in without code: `--detector path/to/model.onnx`
([how](vision.md#training-a-model-your-own-too)). For anything else (AprilTag, an IR
beacon...): the landing logic only needs a `TargetObservation` (offset to the target in
world axes plus the capture time). Add your detector to `Seeker` in
[`perception/target.py`](../src/drone_sim/perception/target.py), with a `cost_ms(device)`
that says how long a frame takes on a board, and the pipeline schedules it like the real
thing.
