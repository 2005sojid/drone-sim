# Project status

[Русская версия](status.ru.md)

*Last updated 2026-11-13: fixes from the audit's gap list, drone classes for autonomous
work, a heavy-lift hexa, a drone with an arm.*

## In one paragraph

**The goal:** a drone you build at home from shop parts ($50–200, an ESP32 instead of a
ready-made flight controller) that flies back to a board on the floor and lands on it so
that it charges. **Where it is:** everything needed to answer "will my parts fly, how
well, and will it land on the dock" exists **in the simulator**. That covers the physics
from the parts list, a flight controller modelled on ArduPilot / Betaflight / PX4, sensor
errors, the camera and the computer that runs the vision, the dock, and the constructor
that checks a parts list. **Nothing has flown on real hardware yet.** Every number below
is a simulator number. Some are anchored to measurements other people published (motor
and prop thrust stands, chip benchmarks), the rest are estimates. The first real
measurements are the next step.

## Where each part stands

How sure each part is: **[M]** checked against published measurements, **[DS]** from
datasheets, **[E]** an engineering estimate, **untested** not run on anything real.

| Part | State | How sure | Where |
|---|---|---|---|
| Motors, props, ESC losses, battery sag and heat | works; the shipped profiles are calibrated on thrust-stand data | [M] for the shipped motors and props (hover power within ~5 %); ±10–25 % for parts nobody measured | [propulsion-validation.md](propulsion-validation.md) |
| Flight controller (modes, failsafes, landing detector) | works; modelled on ArduPilot, Betaflight and PX4, **not their code** | the rules are from their documentation; the gains are derived, not tuned on a real drone | [how-it-works.md](how-it-works.md), section 6 |
| Sensors (flow, ToF, baro, GPS, IMU) | the errors of the fused estimate, not raw sensors through an EKF | [DS] / [E] | [how-it-works.md](how-it-works.md), section 7 |
| Precision landing on an ArUco marker | works | median 5–8 cm calm, 12–16 cm in 5 m/s (10 landings each); the micro over 50: 7 cm, 90 % within 13 cm | [precision-landing.md](precision-landing.md) |
| **Charging dock** (the goal) | works; recommended design: copper strips, drone turned 30°; a second landing when the first does not charge (the charger's CHRG pin) | charges in 50/50 flights in simulated rooms (49/50 at the first landing); untested in reality | [dock.md](dock.md) |
| Vision: classical CV vs YOLO | works; YOLO trained on simulator frames only; YOLO is too slow on a classic ESP32 (S3 and up work) | untested on real camera images | [vision.md](vision.md) |
| Compute timing (ESP32, S3, P4, Pi, Hailo, Jetson) | from published benchmarks | [DS] / [E]; int8 accuracy, thermal throttling not modelled | [validation.md](validation.md) |
| Constructor (`drone-sim build`) | works: checks, ranges, test flight, profile, pin map, wiring, safety | thrust ±10–25 % for unmeasured parts; one crude independent test (A2212: +24 %) | [constructor.md](constructor.md) |
| Hardware sourcing (Tashkent shops) | researched 2026-11-05 | prices and stock change | [hardware-sourcing.md](hardware-sourcing.md) |
| Worlds (house, apartment, rooms, yards) | works | rendering is MuJoCo's: no reflections, no lens glare | [worlds.md](worlds.md) |
| Your own room from a YAML + a floor photo | works | | [real-world.md](real-world.md) |
| Drone classes for autonomous work (`drone-sim classes`, `drone-sim ai`) | works: five classes, micro to heavy-lift, the cheapest onboard computer for each job | from published AI timings, each tagged by source; jobs judged one at a time; accuracy not scored | [drone-classes.md](drone-classes.md) |
| Heavy-lift hexa, a stopped motor | works: PX4-style detection from ESC current, flies on four with 2 kg | motor + prop on T-Motor's test table [DS]; frame mass [E] | [drone-classes.md](drone-classes.md#the-heavy-hexa-and-a-stopped-motor) |
| Drone with an arm (`drone-sim pick`) | picks up a 250 g box: 49/50 calm, 34/50 in 1 m/s, **2/50 in 2 m/s, 0/50 in 3 m/s**; does not put it down yet | servos from datasheets [DS], claw and links [E]; untested in reality | [manipulator.md](manipulator.md) |
| FS-i6 → USB dongle firmware | written, its decoding tested | **untested on a board** | [firmware/ibus_usb_dongle](../firmware/ibus_usb_dongle/README.md) |

## What the 2026-11-12 audit changed

Six independent reviews looked at what existed: constructor safety, the flight
controller, sensors and physics, vision and compute, the docs, and code quality. Each
finding was reproduced, fixed, given a test, and the test checked to fail on the old code
(mutation testing). The ones that change what you should expect:

| Found | Before | Now |
|---|---|---|
| The micro's motor lag | 25 ms (a guess) | 72 ms, the Crazyflie 2.1's from flight data; the rate loop got a D term, as every real FC has, so it still flies the angle gain real autopilots use (6) |
| RC signal lost, drone with an altitude sensor | Betaflight's DROP: throttle cut, then motors off (the micro fell from 1 m at 6.8 m/s) | lands where it is, as ArduPilot does; DROP only without an altitude sensor |
| Battery running out | nothing warned; past empty the pack held 2.5 V a cell for ever | ArduPilot's battery failsafe: warning at 3.5 V a cell, landing at 3.3 V; a dead pack collapses |
| Strong wind | the wind integrator capped at 20° of tilt: 14 m/s blew the 5" away; the landing detector fired at 8–20 m and cut the motors | learns up to the tilt limit; no landing detection while leaning |
| Landing from a companion computer | descended in `ALT_HOLD`: drifted 34 m in 5 m/s | descends in `LOITER`, holding position |
| Bad setpoints from the companion | a NaN stayed in the integrator for ever; any speed accepted | refused / clamped, as PX4 does |
| Rangefinder | saw only the floor | a ray into the scene: tables and the dock count, with ToF offset and noise |
| Micro on the dock | the flow estimate drifted metres while it sat charging | zero-velocity update on the ground |
| Micro heading | as if it had a compass | no compass (MPU6050): the heading drifts with the gyro |
| Compute | Hailo's fixed cost per frame missing; classic ESP32 4.8× too fast | fixed part per frame; the ESP32's measured TFLM rate |
| Constructor | trusted 100C LiPo labels; no motor-current check; test flight in still air with a perfect model | counts at most 30C; motor current and burn time checked; test flight in 2 m/s wind with the FC's model 15 % off; ESP32 pin map, divider, connectors, wire gauge, TP4056 setting, a safety checklist ([build-safely.md](build-safely.md)) |
| Precision landing scoring | motors stopping at 7.5 m were scored "landed" | a disarm in the air is a crash |
| An independent review of these fixes | GUIDED → LOITER flew back to an old altitude (down to the floor after a GUIDED takeoff); a re-arm after an auto-disarm disarmed at once; a stick held a little up cancelled the battery landing (it climbed to 67 m on a dead pack); a drone resting tilted on the ground never counted as landed; a "100C" label still lowered the pack's resistance | each fixed, with a test that fails without the fix |

Result tables were re-measured after these changes. The micro's calm landing median is
now 8 cm (it was 4). No single change explains that, and 10 landings are noise. The 450
in wind went from 4/10 to 9/10. The hardware matrix (13 500 landings, 50 per combination,
[hardware-matrix.md](hardware-matrix.md)) gives the micro a median of 7 cm and 90 % within
13 cm. Against the run before the audit, YOLO on a classic ESP32 went from 886 landings of
900 to 0; the rest moved at most 10 points on average, mostly up in wind, and the
recommendations stand (wide lens, ArUco, flow on the 3S build).

## What changed on 2026-11-13

| Gap (2026-11-12) | Now |
|---|---|
| No retry after a landing that does not charge | the drone reads the charger's CHRG pin; no charge current: takes off and lands again, up to twice. First landing → with the retry, same flights: strips_aligned 49 → 50 of 50, rigid feet 32 → 50, plates 30 → 45 ([dock.md](dock.md)) |
| A failed motor not handled | PX4's detection from the ESCs' current and its allocation without the motor (and the opposite one) on the new heavy hexa; a quad still cannot ([drone-classes.md](drone-classes.md)) |
| Flying to the marker had no time limit | no 0.5 m closer in 20 s: lands in place |
| The search spiral grew to ~40 m | stays within 3 × the hint's error + 1 m |
| A vision pipeline too slow to land was flown anyway | refused before take-off, naming the detector and the computer |

New: drone classes with the least onboard computer for each job, from a catalogue of
published AI timings (detection, segmentation, depth, SLAM, language models); a heavy
hexa; a quad with a servo arm that picks up a box, aiming its claw with the drone's tilt
and correcting the flight controller's velocity error with its camera (calm: 42 → 49 of 50
on fresh seeds). An independent code review raised eight points, each checked here: six were
bugs and are fixed (those a unit test can catch got one that fails on the code before);
one was half right (PX4 does stop the motor opposite a failed one, but ours idled instead
of stopping: fixed); one was a misreading (the slow-vision refusal is meant as a lower
bound: now said so).

## Known gaps, most important first

1. **No real measurement yet.** The whole chain is unvalidated against a real drone. The
   cheapest first checks: [validation.md](validation.md#8-what-is-still-unverified-and-the-cheapest-real-test-for-it).
2. **The flight controller is a model, not the firmware you will flash.** esp-fc or
   ESP-Drone in the loop, or ArduPilot SITL, is not done.
3. **The last ~0.7 m of a landing is blind** (the marker no longer fits the frame). The
   small dock marker helps, but wind still pushes the drone there.
4. **Raw IMU, vibration and a real EKF** are not simulated (the errors are modelled at
   the estimator's output).
5. **Vision models never saw a real image.** Int8 quantisation, rolling shutter and the
   age of a frame on a busy board are not modelled.
6. **The arm drone grasps only in calm or light air** (≤ 1 m/s): from 2 m/s gusts push
   the claw out of the 1.8 cm it must hold before reaching, faster than the flight
   controller brings it back, on any computer ([manipulator.md](manipulator.md)).
7. **A failed motor on a quad** cannot be handled (it falls); the hexa flies on.
8. **The micro overshoots the dock's hold height** with its slow (72 ms) motors, into
   the range where its flow sensor is out of focus: 1 crash in 50 flights (one room). A
   slow-down fixed that room, broke another and changed nothing over 200 fresh flights,
   so it was left out ([dock.md](dock.md)).
9. **The missions do not see obstacles.** The search now stays within 3 × the hint's
   error + 1 m (5.5 m for GPS), and too slow a vision pipeline is refused before take-off
   (YOLO on a classic ESP32 searched until it hit a tree: 80 of 900 matrix flights), but
   nothing stops it flying into something on the way.

## What to do next (suggested order)

1. **Measure** (≈$20–30, no drone needed): one motor + prop on a kitchen scale with a
   wattmeter, an ESP32-S3 camera board timing the detector, a phone video over a printed
   marker. Each number replaces an [E] in the simulator.
2. **Buy the micro's parts** ([hardware-sourcing.md](hardware-sourcing.md)), build it
   following [build-safely.md](build-safely.md), and log a first tethered hover.
3. **Firmware in the loop**: run the real ESP32 flight-controller code against the
   simulator.
4. Only then new features: tracking, mission logic, MAVLink.

## How to check it yourself

```text
python scripts/check.py                      # lint, ~670 tests, a smoke landing and build
drone-sim build micro_coreless_1s            # what the constructor says about a micro
drone-sim dock --dock strips_aligned --runs 20   # 20 dockings in drawn rooms
drone-sim land esp32_mini --headless --runs 10   # 10 precision landings
drone-sim fly --world house                   # fly it yourself (G: land on the dock)
```
