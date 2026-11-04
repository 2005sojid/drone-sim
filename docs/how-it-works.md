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

The same model, inverted, is used by the flight controller to turn "I want X newtons" into
a throttle value. This is what PX4/ArduPilot call thrust linearisation.

## 3. Battery

[`physics/battery.py`](../src/drone_sim/physics/battery.py)

```
V = cells · OCV(state of charge) − I · R_internal
```

`OCV` is a typical LiPo resting-voltage curve (4.2 V full, 3.3 V empty per cell). Current
draw is the sum of `u · I_motor` over the motors (an ESC is a buck converter) plus the
avionics: FC, receiver, camera and **the onboard computer**, from their `power_w`. Heavy
throttle sags the voltage, which lowers the available thrust: you feel it in a punch-out
and near the end of a pack.

## 4. Aerodynamics

[`physics/world.py`](../src/drone_sim/physics/world.py)

- **Body drag:** `−½ ρ CdA v|v|` per body axis, with areas from the body box and the rotor
  discs.
- **Rotor drag:** horizontal force proportional to thrust × velocity. This "blade
  flapping" drag is why a real quad drifts to a stop instead of gliding forever.
- **Ground effect:** rotors close to the ground make more thrust
  (Cheeseman-Bennett, capped at +30 %). You can feel the cushion when landing.

## 5. Rigid body, contacts and crashes

[MuJoCo](https://mujoco.org) integrates the 6-DoF body at 500 Hz and resolves contacts
with the ground, the gates, posts, trees and buildings. We apply the rotor thrusts and
torques as an external wrench every step.

A crash is touching anything faster than 3.5 m/s, or lying upside down for half a second.
The motors stop and the FC refuses to arm until you reset.

## 6. Flight controller

[`fc/controller.py`](../src/drone_sim/fc/controller.py),
[`fc/mixer.py`](../src/drone_sim/fc/mixer.py)

A cascade of simple loops, each faster than the one around it:

```
ALT_HOLD:  altitude ─P→ climb rate ─PI→ vertical accel ─→ total thrust ─┐
ANGLE:     throttle stick (centre = hover) ─────────────→ total thrust ─┤
sticks ─→ desired angle ─P→ desired rate ─PI→ angular accel ─→ torque ──┴→ mixer → 4 throttles
```

- **Attitude loop.** The error between the current and desired orientation is computed
  with quaternions, so large angles behave. Yaw is commanded as a rate.
- **Rate loop.** Turns the desired angular acceleration into torque using the inertia from
  the profile: `τ = I·α + ω × Iω`.
- **Gains are derived** from the motor time constant τ: `rate_kp = 0.35/τ` gives a damping
  ratio of about 0.85 against the motor lag, and the angle loop is 2.5× slower. You can
  override any gain in `fc.gains` in the profile.
- **Mixer.** Inverts the allocation matrix (motor positions, spin directions,
  torque-to-thrust ratio). When a request is impossible it keeps roll/pitch first, then
  total thrust, then yaw. This is why the drone stays level at full throttle.
- **Landing detector.** Works like ArduPilot's: we ask to descend but are not moving, or we
  need almost no thrust. Auto-land then disarms by itself.
- **Arming checks.** Not crashed, roughly level, and throttle low in `ANGLE`.

The FC currently reads the true state from the simulator. A sensor model (IMU noise and
bias, barometer, GPS) and an estimator are on the roadmap.

## 7. Vehicle: the seam for everything else

[`vehicle.py`](../src/drone_sim/vehicle.py) wraps physics and FC behind the same verbs a
real link has: arm, disarm, set mode, takeoff, land, sticks, state. The input devices, the
window and the future CV features use only this. Swapping the simulation for a MAVLink or
MSP connection later means writing one adapter, not rewriting the features.

## 8. Input and window

- [`input/`](../src/drone_sim/input) contains the keyboard, gamepad (SDL GameController),
  USB RC transmitter (raw joystick axes + a channel map) and scripted input.
  Self-centring sticks (keys, gamepads) integrate the throttle in `ANGLE` mode, so they
  behave like a real throttle stick.
- [`app/`](../src/drone_sim/app) renders the scene with MuJoCo's offscreen renderer and
  draws the HUD with pygame. `--headless` runs without a window as fast as possible, which
  is how the demo GIF is recorded.
