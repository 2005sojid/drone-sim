# How it works

[Русская версия](how-it-works.ru.md)

A tour of the simulator from the bottom up, written for someone who knows Python but has
never built a drone. Every section points to the file that implements it.

## Frames and units

- SI units everywhere (m, s, kg, N, V, A). Profiles use the units printed on parts (mm, g,
  inches, mAh, mΩ) and are converted on load.
- World frame: z up. Body frame: **FLU**, x forward, y left, z up (the ROS convention).
- With FLU, positive pitch is nose **down** and positive roll is right side **down**. The
  HUD shows pitch with the aviation sign (nose up positive).
- Motor order and spin directions follow PX4/ArduPilot quad-X: 1 front-right CCW,
  2 rear-left CCW, 3 front-left CW, 4 rear-right CW
  ([`physics/airframe.py`](../src/drone_sim/physics/airframe.py)).

## 1. Profile → numbers

[`config.py`](../src/drone_sim/config.py) parses the YAML into typed dataclasses and
validates it. Total mass is the sum of every listed part. Inertia is computed from the
geometry: motors and props are point masses at the arm tips, everything else is a solid
box the size of the central body.

## 2. Motor + propeller

[`physics/propulsion.py`](../src/drone_sim/physics/propulsion.py)

A brushless motor behaves, to first order, like a DC motor:

```
back-EMF  = ω / Kv                    (Kv in rad/s per volt)
current   = (u·V − ω/Kv) / R          (u = ESC throttle 0…1, V = battery voltage)
torque    = (current − I₀) / Kv
```

The propeller loads it with drag torque and produces thrust:

```
T = Ct · ρ · n² · D⁴        Q = Cp · ρ · n² · D⁵ / 2π       (n = ω / 2π, rev/s)
```

Setting motor torque = prop torque gives a quadratic in ω: the steady-state speed for a
throttle and a voltage. The rotor approaches it with a first-order lag (`time_constant_ms`):
this lag is the main thing that limits how fast a real quad can react, so it also sets the
controller gains (below).

`Ct` and `Cp` are estimated from diameter, pitch and blade count when not given. If you
have test-stand data, put the measured values in the profile.

Two more effects, both measured (details and error tables in
[propulsion-validation.md](propulsion-validation.md)):

- **ESC losses at partial throttle**, `P = loss_k · V²/R · 2·sqrt(d(1 − d))` per motor. Without
  them a 5" quad's hover power comes out 20–25 % too low, and its flight time too long.
- **ESC update rate.** `esc.update_hz` holds each command until the next update:
  400 Hz or DShot is effectively continuous, while a 50 Hz servo-PWM ESC holds every
  command for 20 ms. That delay is part of the loop, so slow ESCs wobble.
- **ESC current limit.** A brushless ESC ramps the duty while the motor is slow (BLHeli
  "rampup power", AM32 current limit), so a standing motor never sees its stall current:
  the phase current is held at `esc.current_limit_a` (default 1.25 x the burst rating).
  A brushed MOSFET driver just switches on, with no limit.
- **Inflow.** Air through the disc from above (climbing, or the axial part of the airflow
  in forward flight) lowers thrust and torque with the advance ratio `J = V/(nD)`. This
  is fitted to wind-tunnel data. Descending straight down near the hover induced velocity
  puts the rotors into the **vortex ring state**: up to 30 % less thrust, uneven between
  rotors (wobble). Moving sideways clears it.

The shipped profiles are calibrated on bench tests of their motors and props.

The same model, inverted, is used by the flight controller to turn "I want X newtons" into
a throttle value. This is what PX4/ArduPilot call thrust linearisation.

## 3. Battery

[`physics/battery.py`](../src/drone_sim/physics/battery.py)

```
V = cells · OCV(state of charge) − I · R0 − V_rc          (V_rc: slow sag, τ = 20 s)
```

`OCV` is a typical resting-voltage curve for the pack chemistry. A LiPo cell rests at 4.2 V
full and 3.3 V empty. Under load the HUD battery turns red below 3.5 V per cell and the
calculator ends the flight at 3.3 V. Li-ion 18650 / 21700 is lower and more sloped: 3.0 V
empty at rest, red below 3.3 V, the flight ends at 3.0 V. Current
draw is the sum of `u · I_motor + ESC loss / V` over the motors (an ESC is a buck
converter) plus the avionics: FC, receiver, camera and **the onboard computer**, from
their `power_w`.

Heavy throttle sags the voltage, which lowers the available thrust: you feel it in a
punch-out and near the end of a pack. Sustained load sags it further (the RC term), and
it recovers when you ease off. `R0` doubles towards empty and grows ~2.2× at 0 °C. Run
past empty, it climbs steeply and the voltage collapses towards 1 V per cell: a pack does
not hold a hover at 2.5 V a cell for ever (an earlier version let a micro hover on that
for 3000 s). The
pack warms with I²R, so a cold pack sags hard at first and then less, and it gives less
of its charge (85 % at 0 °C). Set the air temperature with `--temp`: it also sets the air
density, so cold air gives a little more thrust.

## 3b. Motor and ESC temperatures

[`physics/thermal.py`](../src/drone_sim/physics/thermal.py)

One lumped thermal node per motor and per ESC, heated by the same losses that the battery
pays for and cooled by the prop wash. A motor at its rated current settles ~75 K above
the air. At 180 °C a motor burns out; at 130 °C an ESC fails. Either way that rotor
stops, the flight controller reports it, and the drone usually goes down, as it would in
reality. The HUD shows pack, hottest motor and hottest ESC temperatures.

**Flight-controller brownout.** `fc.brownout_v` is the battery voltage under load at which
the flight controller's own supply drops out: for an ESP32 fed through a regulator,
2.43 V plus the regulator's dropout. Below it the FC resets: the motors stop and it stays
disarmed for `reboot_s` (0.6 s) while it boots, so the drone falls. A wrong regulator only
shows up when the pack sags, in a punch or late in the flight. The constructor sets this
value for you.

## 4. Aerodynamics

[`physics/world.py`](../src/drone_sim/physics/world.py)

- **Body drag:** `−½ ρ CdA v|v|` per body axis, with areas from the body box and the rotor
  discs.
- **Rotor drag:** horizontal force proportional to thrust × velocity. This "blade
  flapping" drag is why a real quad drifts to a stop instead of gliding forever.
- **Ground effect:** rotors close to the ground make more thrust
  (Cheeseman-Bennett, capped at +30 %). You can feel the cushion when landing. Over a
  table or a sofa too: every 20 ms a ray down from each rotor finds what is under it, and
  a surface more than 3 cm above the floor within four rotor radii adds its own cushion.
- **Drag uses airspeed, not ground speed.** That is how wind acts on the drone. The same
  airspeed, projected on the rotor axis, drives the inflow and vortex-ring effects above.

### Wind

[`physics/wind.py`](../src/drone_sim/physics/wind.py)

- The mean wind is given at 10 m height and gets weaker near the ground following a
  logarithmic profile (open grass, roughness 3 cm). At 2 m it is about 70 % of the 10 m
  value.
- Gusts are a random Gauss-Markov process with a configurable strength and a 2 s time
  scale. Vertical gusts are weaker.
- `--wind 5 --wind-dir 90 --gust 1.5` on `fly` and `land`. The direction is where the wind
  comes **from**, compass-style. The HUD shows the wind at the drone.

## 5. Rigid body, contacts and crashes

[MuJoCo](https://mujoco.org) integrates the 6-DoF body at 500 Hz and resolves contacts
with the ground, the gates, posts, trees and buildings. We apply the rotor thrusts and
torques as an external wrench every step.

A crash is one of:
- touching anything faster than 3.5 m/s;
- lying upside down for half a second;
- a **prop strike**: a spinning prop touches anything, a wall or a ceiling however slowly.
  The discs the blades sweep are part of the collision shape, so a prop cannot pass
  through a wall. With `frame.prop_guards: true` (a Tiny Whoop's ducts, a toy's guards)
  the ring bounces off instead, and only a hard impact counts.

The motors stop and the FC refuses to arm until you reset.

## 6. Flight controller

[`fc/controller.py`](../src/drone_sim/fc/controller.py),
[`fc/mixer.py`](../src/drone_sim/fc/mixer.py)

A cascade of simple loops, each faster than the one around it:

```
ALT_HOLD:  altitude ─P→ climb rate ─PI→ vertical accel ─→ total thrust ─┐
ANGLE:     throttle stick (centre = hover) ─────────────→ total thrust ─┤
ACRO:      throttle stick = motor power (straight line) → total thrust ─┤
sticks ─→ desired angle ─P→ desired rate ─PI→ angular accel ─→ torque ──┴→ mixer → N throttles
ACRO:     sticks ─→ desired rate (Betaflight Actual) ─┘
LOITER:   sticks ─→ speed (≤ 2.5 m/s² change) ─→ moving spot ─P→ + speed ─PI→ accel ─→ angle ─┘
```

- **Attitude loop.** The error between the current and desired orientation is computed
  with quaternions, so large angles behave. Yaw is commanded as a rate.
- **Rate loop.** Turns the desired angular acceleration into torque using the inertia from
  the profile: `τ = I·α + ω × Iω`.
- **Rate loop D term.** A D term on the measured angular acceleration (roll and pitch,
  low-passed at 80 Hz like Betaflight's D-term filter) damps the motor lag. That lets the
  P gain be stiffer than P alone allows.
- **Gains are derived** from the motor time constant τ. The rate loop is
  `τ s² + (1 + kd) s + kp = 0`. With P alone, `kp·τ = 0.35` gives a damping ratio of about
  0.85. The angle loop is 4.2× slower than the rate loop and should reach an angle gain of
  6/s: ArduPilot's default angle P is 4.5, PX4's 6.5, the Crazyflie's 6. Where P alone
  falls short of that, kp grows and the D term keeps the damping at 0.85. That is the
  micro: its motors lag 72 ms (Crazyflie 2.1, from flight data, Eschmann et al. 2024).
  With P alone its angle gain was 1.9 and a 10° attitude step took 0.66 s; it drifted into
  the furniture by the dock. With D it is 6, and the step takes 0.24 s. The 5" (15 ms
  motors) needs no D; the 450 (40 ms) a little. Any gain can be overridden in `fc.gains`
  in the profile.
- **Mixer.** Takes the pseudo-inverse of the allocation matrix: motor positions, spin
  directions, torque-to-thrust ratio, for any number of motors. Layouts: `quad_x` (PX4
  motor order), `quad_plus`, `hex_x/plus`, `octo_x/plus`, or `custom` motor coordinates.
  A layout is refused if it cannot control all four axes (rank < 4) or if some motor
  would have to push down to hover. When a request is impossible it keeps roll/pitch
  first, then total thrust, then yaw. This is why the drone stays level at full throttle.
- **Modes follow the sensors.** `ANGLE` always works. `ALT_HOLD`, auto takeoff and auto landing
  need a barometer or a rangefinder (`sensors.baro`, `sensors.rangefinder_max_m`).
  `LOITER` and `GUIDED` also need GPS or optical flow (`sensors.velocity_source`: gps /
  flow / none).
  With a rangefinder but no barometer, the height above the rangefinder's range comes from
  the accelerometer alone: its residual bias (0.08 m/s², 1 σ) integrates into a drift that
  grows with t², so the drone sinks or climbs until the rangefinder sees the ground again. A cheap ESP32
  build with only an IMU is flown in `ANGLE`, like the real thing.
- **Landing detector.** Works like ArduPilot's and PX4's. Either a clear descent
  (faster than 0.2 m/s) has been commanded for 0.5 s, yet we are not moving and the thrust
  is already below hover, or we need almost no thrust at all. The commanded descent has
  to be well above the "not moving" threshold: otherwise a drone that simply follows a
  slow descent in the air looks blocked by the ground (an early version had exactly this
  bug and saw "ground" at 6 m). With a rangefinder, nothing counts above 1 m. Nothing
  counts while the drone leans more than 20°: leaning into a strong wind it needs less
  than its weight and does not sink, and an earlier version called a 5" landed at 8–20 m
  in a 14 m/s wind and disarmed it. Within 1 m of the height it took off from the tilt
  is not checked: a drone resting tilted on a dock's lip or a slope must still count as
  landed (gated everywhere, it never did, never disarmed, and the tip-over cut below
  never ran). The timer
  leaks instead of resetting, so a bounce does not restart it. After 0.15 s comes the
  **ground contact** stage: the motors spool
  down fast, the drone levels out and stops fighting for position. Without that stage a
  drone landing with sideways speed or in wind trips over its legs. After 0.7 s it counts
  as landed and auto-land or `GUIDED` disarms. Tilting past 35° on the ground disarms at
  once.
- **Arming checks.** Not crashed, roughly level, throttle low in `ANGLE` and `ACRO` and
  not above centre in `ALT_HOLD` / `LOITER` (ArduPilot's "throttle too high"), the battery
  above its low level (3.5 V per cell for LiPo), not rebooting after a brownout, and (with
  the radio modelled) a signal with no failsafe pending.
- **Auto-disarm.** Landed in `ALT_HOLD` or `LOITER` with the throttle not raised, the FC
  disarms after 10 s, as ArduPilot's `DISARM_DELAY`. Arming starts the timer afresh.
- **Battery failsafe**, ArduPilot's. The voltage under load is compared with a low level
  (3.5 V per cell for LiPo, 3.1 V for Li-ion) and a critical one (3.3 / 2.9 V). It has to
  stay below the level for 10 s (`BATT_LOW_TIMER`), so a punch-out's sag does not count.
  Low: a warning. Critical: it lands where it is, in any mode that can. Hovered from a
  full pack, the low warning comes with 9–20 % left and the landing with 2–6 % left. As
  in ArduPilot, the throttle stick cannot cancel a failsafe's landing (battery or RC);
  only a mode change takes over. (A stick held a little up once cancelled it, and the
  drone climbed on to 67 m on a dead pack.)
- **Crash check**, ArduPilot's (`crash_check.cpp`): in `ANGLE`, `ALT_HOLD`, `LOITER` and
  `GUIDED`,
  leaning over 15° and over 30° away from the commanded attitude for 2 s, while
  accelerating under 3 m/s² and slower than 10 m/s, disarms. That is a drone wedged in a
  gap or caught on something; a hard manoeuvre is off by that much only briefly. Not in
  `ACRO`, as in ArduPilot.
- **`ACRO`** needs only the gyro. The sticks are the rate setpoint, by Betaflight's
  `applyActualRates`: `rate = s·centre + (max − centre)·|s|·(s⁵·expo + s·(1 − expo))`,
  with Betaflight's defaults centre 70 °/s, max 670 °/s, expo 0, per axis in
  `fc.acro_rates`; capped at 1998 °/s as Betaflight does. The throttle stick is the motors'
  power, a straight line from idle to full (Betaflight's default throttle curve), with no
  angle boost. Airmode turns on once the throttle has been above 25 % (Betaflight's
  `airmode_start_throttle_percent`); from then on the mixer keeps full control at zero
  throttle, so the drone can be flipped and caught. It latches in `ANGLE` too, and on a
  switch to `ACRO` in the air, as Betaflight's does in every mode. Below it the drone
  still counts as flying: a switch to `ALT_HOLD` or a landing catches it.
- **Model error and hover learning.** By default the FC's model of the drone (mass,
  inertia, thrust per rpm²) is the profile's, which the physics also uses: exact. With
  `--fc-model-error F` (or `Vehicle(model_error=...)`) each is off by up to F. The
  integrators carry the difference, and, as ArduPilot's `MOT_HOVER_LEARN`, the FC learns
  its hover thrust: a 10 s time constant, only in a level hover (|vz| < 0.6 m/s, within 5°)
  under automatic throttle, kept across a reset. With mass and thrust 15 % off each way
  (x1.35 or x0.74 on the hover thrust) and inertia 30 %, every profile still holds its
  height and levels out on the first flight; the 450 once tipped over on its first
  touchdown, and every second flight landed (`tests/test_model_error.py`).
- **Spool-up.** When the motors first leave idle, their output ramps to full authority
  over `fc.spool_up_s` (0.5 s, like ArduPilot's `MOT_SPOOL_TIME`). Without it a takeoff is
  a current punch that sags the pack far more than a real one does.
- **`GUIDED` mode** is for a companion computer, like PX4 `OFFBOARD` and ArduPilot
  `GUIDED`. It takes world-frame velocity setpoints. A setpoint with a NaN or an infinity is
  refused (one NaN in an integrator would never leave it). The rest are clamped to the
  drone's limits, as PX4 does: 12 m/s across (`MPC_XY_VEL_MAX`), the profile's climb and
  descent rates and yaw rate. Velocity error goes through a PI loop to acceleration, then
  to tilt. The integrator learns the wind up to what the tilt limit can hold against, and
  stops growing while the output is saturated (anti-windup). It used to be capped at
  0.35 g, about 20°: a 14 m/s wind then blew the 5" away at 23° of its 35°. If setpoints stop
  arriving for 0.5 s, the drone stops and holds its altitude (the PX4 / ArduPilot
  failsafe). An auto landing from `GUIDED` goes down in `LOITER`, holding the position
  (ArduPilot's `LAND`): in `ALT_HOLD`, as before, the 5" drifted 34 m in a 5 m/s wind.
  Switching between `ALT_HOLD`, `LOITER` and `GUIDED` keeps the altitude target and a
  takeoff or landing in progress: a takeoff to 6 m switched to `ALT_HOLD` still goes to
  6 m. It keeps the climb-rate integrator too, so the drone does not sag when a companion
  computer takes over.
- **`LOITER`** is the mode to learn on, as ArduPilot's Loiter, PX4's Position mode, a DJI
  or a Tello: the sticks set a speed over the ground (full stick = `fc.loiter_speed_mps`:
  5 m/s by default, 1.5 m/s on the indoor micro), the throttle stick climbs and descends as
  in `ALT_HOLD`, and let go, the drone brakes and holds its spot, in the wind too.
  - As in ArduPilot, the sticks move a target spot whose speed follows them at most
    `fc.loiter_accel_mps2` (2.5 m/s², its `LOIT_BRK_ACCEL`); the drone flies that speed
    plus a pull towards the spot (1/s, its `PSC_POSXY_P`), so it stops where the spot
    stops. Flown with ideal sensors and no wind, a stop from full speed overshoots 0.14 m
    (micro), 0.02 m (5") and 0.04 m (450).
  - The velocity loop is `GUIDED`'s, its integrator learning the wind (a steady wind leaves
    no offset), plus the rotor drag of the speed fed forward from the FC's model of the
    drone. Left to the integrator, the drag it learned at speed pushes on after a stop:
    the 5" and the 450 then overshoot 0.22 and 0.19 m (the micro 0.07 m: the feed-forward
    does not help it). Switching between `GUIDED` and `LOITER` carries the integrator over,
    the drag moved in or out of it: kept as it was, a handover from a mission at 4 m/s
    overshot 0.4 m.
  - A leash: the spot stays within 0.5 m of the drone, and while it is at the leash the
    speed asked for runs no further ahead than the speed made, as ArduPilot's position
    controller does at its limits. Held back there with the stick pushed (a wall, a
    branch), the integrator stops: held back 3 s at full stick, the drone moves 0.7 m when
    freed (3-6 m with the leash alone, 6-16 m without it). At the leash with the sticks
    centred it is wind the integrator has not learned yet, so it goes on learning. Frozen
    there too, a 5" switched to `LOITER` while blown along at 7 m/s in a 10 m/s wind kept
    drifting at 0.44 m/s.
  - The spot is held on the estimate: with GPS it wanders with the GPS (~0.3 m in 10 s
    here), with optical flow it drifts with the flow's dead reckoning, as on a real drone.
    Above the rangefinder's reach the flow cannot be scaled: the drone drops to `ALT_HOLD`
    and says so. Without GPS or flow there is no `LOITER`; `drone-sim fly` then starts in
    `ALT_HOLD`, and the RC switch's `LOITER` position gives `ALT_HOLD`.
- **The pilot's radio** ([`rc_link.py`](../src/drone_sim/rc_link.py)), in `drone-sim fly`.
  Packets at 130 Hz arrive 15 ms after the sticks moved on average (a FlySky FS-i6S
  measured by Hackaday, 2018: a rough figure), lost ones in bursts. When they stop, the
  failsafe. No valid packet for 100 ms is a loss, and the last sticks are held 300 ms more.
  Then, with an altitude sensor, the FC lands where it is (ArduPilot's
  `FS_THR_ENABLE = Land`), in `LOITER` when it has GPS or flow, with the sticks centred.
  Without one it is Betaflight 4.5's: the sticks centre and the throttle goes to zero,
  and 1.5 s after the last packet the motors stop (DROP). A drone already on the ground
  disarms then too. Cutting the throttle first, as before, dropped the micro from 1 m in
  `ANGLE` at 6.8 m/s before a landing could start. Arming again needs 0.5 s of signal. A receiver set
  to `hold` (an FS-iA6B with no failsafe set) repeats its last packet and the FC never
  knows. In `GUIDED` the radio does not matter.

The FC flies on its **estimate** of the state, never on the truth (next section).

## 7. Sensors and state estimate

[`sensors/estimator.py`](../src/drone_sim/sensors/estimator.py)

A flight controller does not know where it is: it fuses an IMU, a barometer, GPS or
optical flow in an EKF. We do not simulate raw sensors through an EKF. Instead we model
the **errors of the fused output**, because that is what the control loops and your code
actually see. Each error is a Gauss-Markov process (slowly wandering), sized from the
profile's `sensors` section:

| Quantity | Error model | Typical values |
|---|---|---|
| roll, pitch | wandering, from gravity | 0.3° |
| heading | with a magnetometer: wandering. Without one (`sensors.magnetometer: false`, as on the micro's MPU6050): the integral of the gyro's residual bias (0.05 °/s, wandering over 300 s), unbounded, held while standing still | 2°; without: a few ° a minute |
| gyro | white noise | 0.15 °/s |
| altitude | baro: ~0.15–0.3 m wandering. Rangefinder in range: the height above **what is under it**, from a ray along the body's −z axis in the MuJoCo scene at 50 Hz (a table, the dock), with a surface-dependent offset (1.5 cm, wandering over 60 s) and 8 mm of noise per sample | |
| velocity | GPS: ~6 cm/s in world axes; optical flow: 2 cm/s + 3 % of height, measured in body axes and turned by the estimated heading, unusable below 8 cm | |
| position | GPS: ~0.5–0.8 m wandering (30 s); flow: integral of velocity error, drifts | |

That is why the ESP32 micro (optical flow) drifts slowly and gets worse higher up, and why
a GPS quad cannot land on a marker with GPS alone. Over a table, a height hold on the
rangefinder climbs by the table's height, as real ToF-held drones do. Standing still on
the ground or the dock, the velocity is known to be zero (the zero-velocity update of PX4
and the Crazyflie), so the estimate does not drift while it charges. Before, it
integrated the noise of the out-of-focus flow sensor and wandered by metres.
`--sensors ideal` switches the errors off.

`Vehicle.state` is the truth (scoring, drawing). `Vehicle.estimate` is what the FC
believes (control, and your code).

## 8. Companion computer: camera, compute, link

[`sensors/camera.py`](../src/drone_sim/sensors/camera.py),
[`companion/`](../src/drone_sim/companion)

Everything a vision feature needs to be honest about:

- **Camera.** Rendered at the profile's resolution and fps, with motion blur over the
  exposure, lens distortion and noise. `fov_deg` in the profile is the horizontal field of
  view of the real, distorted image (as in a datasheet): the focal length is chosen so
  that the left and right image edges see exactly that angle. The ideal image is rendered
  with a margin, because barrel distortion pulls in light from outside the pinhole frame.
  A lens whose image corners would fall past the point where the distortion model folds
  back is rejected with an error instead of rendering a wrong image.
- **Compute.** Each profile lists benchmarks for its board (`compute.benchmarks`: ms per
  640×480 frame for ArUco, YOLO11n…). Latency scales with pixels. A network's time is a
  fixed part per frame plus a part per GFLOP. The fixed part covers the framework, the
  copies to and from an accelerator, and pre- and post-processing (`dl_fixed_ms`; 11 ms for
  a Hailo-8L on a Pi 5, where yolov8n measured 16 ms against the 5 ms quoted for the chip).
  The classic ESP32 runs TFLM at its measured rate: person detection (0.0153 GFLOPs) takes
  380 ms. While the computer is
  busy, new frames are skipped. Its load sets its power draw, and the battery feels it.
- **Link.** With no onboard computer, CV runs on the PC: video crosses Wi-Fi with latency,
  jitter and JPEG compression. Losses come in bursts (a two-state Gilbert model with the
  profile's average rate and `loss_burst` frames per burst), and now and then a stall
  (`stall_rate`, `stall_ms`) holds a frame up. Frames arrive in order, as over TCP or
  RTP. During a stall the sender is stuck in `send()`, as an MJPEG-over-TCP sender is:
  frames the camera takes meanwhile are never sent, and the next frame after the stall
  is fresh. The ground station buffers at most about two frames, then takes the newest.
  Commands come back over the same radio with their own latency, jitter and burst
  losses, but no stalls.

Details and results: [precision-landing.md](precision-landing.md).

## 9. Vehicle: the seam for everything else

[`vehicle.py`](../src/drone_sim/vehicle.py) wraps physics and FC behind the same verbs a
real link has: arm, disarm, set mode, takeoff, land, sticks, velocity setpoints, state.
The input devices, the window and the CV features use only this. Swapping the simulation for a MAVLink or
MSP connection later means writing one adapter, not rewriting the features.

## 10. Input and window

- [`input/`](../src/drone_sim/input) contains the keyboard, gamepad (SDL GameController),
  USB RC transmitter (raw joystick axes + a channel map) and scripted input.
  Self-centring sticks (keys, gamepads) integrate the throttle in `ANGLE` mode, so they
  behave like a real throttle stick.
- [`app/`](../src/drone_sim/app) renders the scene with MuJoCo's offscreen renderer and
  draws the HUD with pygame. `--headless` runs without a window as fast as possible, which
  is how the demo GIF is recorded.
- **Main view and small picture.** `C` cycles the main view (chase, FPV, pilot). `V` (or
  `--inset`) picks the small picture: `auto` shows the other view, and while a mission
  flies the CV input (the frame as the CV code received it, after the link and the
  compression, with its detection) for 3 s past its end; or always FPV, chase, pilot,
  the down camera (the landing camera before its blur, noise and JPEG; drones that have
  one), or nothing.
- **A world has a dock.** `fly --world` places the charging dock (`--dock`, `none` for an
  empty world) with its ArUco markers on the open floor and starts the drone 1.5 m or more
  away, as `drone-sim dock` does; `G` then flies that docking landing, and once the drone
  has settled the window says whether it would charge. The floor sets the optical flow's
  error and the sun the rangefinder's reach, as in the docking runs. The drone starts its
  own size (arm plus prop) clear of the open floor's edges, and a drone bigger than the
  micro searches further below the ceiling (0.8 m plus twice its size over 0.1 m [E]): a
  450 used to start propped on a chair and to hit the ceiling. A mission that cannot arm
  (not level, no radio) ends `CANCELLED` with the reason, not as a landing.
