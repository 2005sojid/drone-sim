<div align="center">

# drone-sim

**Describe your quadcopter in YAML. Fly it. Then build it.**

A hardware-agnostic quadcopter simulator: motors, propellers, battery and onboard computer
are parameters, not assumptions. The physics follows from the parts you pick.

[Русская версия](README.ru.md) · **[Project status](docs/status.md)** · [Drone constructor](docs/constructor.md) · [How it works](docs/how-it-works.md) · [Precision landing](docs/precision-landing.md) · [Vision: classical vs YOLO](docs/vision.md) · [Choosing hardware](docs/hardware.md) · [Hardware matrix](docs/hardware-matrix.md) · [Charging dock](docs/dock.md) · [Your own room](docs/real-world.md) · [Worlds for CV](docs/worlds.md) · [Buying the hardware](docs/hardware-sourcing.md) · [How real are the numbers](docs/validation.md) · [Performance & laptops](docs/performance.md) · [Other simulators, what is missing](docs/alternatives.md)

![demo flight](docs/media/demo.gif)

</div>

## Status

**Goal:** a drone built at home from shop parts ($50–200, an ESP32 as the flight
controller) that comes back to a board on the floor and lands on it to charge.
**Today:** the whole chain works in the simulator. That covers physics from the parts
list, a flight controller with ArduPilot-style failsafes, sensor errors, vision on the
drone's own computer, the dock (charges in 50 of 50 simulated flights, a second landing
when the first does not charge) and a constructor that checks a parts list and gives the
pin map. Beyond the home build: drone classes for autonomous work with the least
computer each needs ([docs/drone-classes.md](docs/drone-classes.md)), a heavy-lift hexa
that flies on after a motor stops, and a quad with a servo arm that picks up a box
([docs/manipulator.md](docs/manipulator.md)). **Nothing has flown on real hardware
yet:** every result is a simulator number, anchored to published bench tests where they
exist. The next step is the first real measurements. What is measured, what is
estimated, what changed in the last audit and the known gaps:
**[docs/status.md](docs/status.md)**.

## Why

Most drone simulators ship one airframe and one flight stack. This one starts from the
question you ask before buying parts: *will this combination fly, how does it handle, and
for how long?* Change the motor KV, the prop or the battery in a YAML file and the thrust,
the hover throttle, the voltage sag, the flight time and the handling all change with it.

It is built to show what the drone would **really** do: the flight controller flies on a
noisy estimate, the wind gusts, the camera blurs, the onboard computer has a finite speed
and the Wi-Fi drops frames. CV features (marker landing now, object tracking next) run
against one `Vehicle` interface, so the code does not care whether the drone is simulated,
a Pixhawk, an F405 board or an ESP32.

## Features

- **Physics from the parts list, checked against bench data.** DC motor model (KV,
  winding resistance, no-load current) with ESC losses at partial throttle, propeller
  thrust/power coefficients with inflow (climb, descent, vortex ring state), LiPo with
  dynamic sag and temperature, motor / ESC / pack heating with burn-outs, rotor and body
  drag, ground effect, motor spin-up lag. The shipped profiles are calibrated on bench
  tests of their motors and props: [how close they are](docs/propulsion-validation.md).
  Rigid body and contacts by [MuJoCo](https://mujoco.org).
- **Built-in flight controller** with the same cascade as Betaflight / PX4 / ArduPilot
  (angle → rate → torque → mixer). Modes `LOITER` (stick = speed, let go = brake and
  hold the spot, as ArduPilot's Loiter or a DJI), `ALT_HOLD`, `ANGLE`, `ACRO` (Betaflight
  "Actual" rates and airmode) and `GUIDED` (velocity setpoints from a companion computer).
  Auto takeoff and landing, PX4-style landing detector with a ground-contact stage,
  arming checks, crash detection, ArduPilot's battery failsafe (warn, then land) and
  auto-disarm. Companion-computer setpoints are checked and clamped as PX4 does. Gains
  are derived from the airframe (with a rate D term for slow motors), so any sensible
  profile flies without hand tuning; `--fc-model-error 0.15` puts its idea of the drone
  off by up to 15 %, and it learns its hover thrust in flight as ArduPilot does.
- **The radio between your sticks and the drone:** delay (a FlySky FS-i6 by default),
  lost packets, and a failsafe when the signal goes: with an altitude sensor it lands
  where it is (ArduPilot's), without one Betaflight's (sticks centred and throttle off,
  then the motors stop). `F` cuts the signal for 2 s to practise it;
  `--rc-receiver hold` shows the fly-away of a receiver with no failsafe set.
- **Realism you can switch off.** Wind with height shear and gusts. The FC flies on a
  state *estimate* with GPS / optical-flow / barometer / rangefinder errors.
  `--sensors ideal` and `--wind 0` give the clean version.
- **Precision landing on an ArUco marker** with real OpenCV on a degraded camera image
  (motion blur, lens distortion, noise, JPEG). Timing comes from the hardware: per-board
  compute benchmarks, frames skipped while busy, the compute power drawn from the battery,
  and Wi-Fi latency and loss for off-board CV. [Details and results](docs/precision-landing.md).
- **Vision compared: classical CV vs YOLO, on the boards that would run it.** A plain
  helipad found by Otsu thresholding, by Canny edges, or by YOLO models trained on the
  simulator's own randomised frames (a 0.8 M-parameter "pico" that fits an ESP32-S3, and
  YOLO11n). Accuracy on ground never seen in training, time per frame on an ESP32, S3, P4,
  Pi Zero 2 W, Pi 5 + Hailo or Jetson, memory fit, and the landings that result. Two-board
  setups (one ESP32 flies, one sees) and your own ONNX models plug in.
  [Details and results](docs/vision.md).
- **Landing on a charging dock.** Copper strips on a board, sprung feet through diode
  bridges, charging judged from MuJoCo's own contacts after the drone settles. Four dock
  designs flown in rooms and yards drawn from a seed, or in your own room from a YAML
  file and a photo of your floor. [Dock](docs/dock.md) · [Your room](docs/real-world.md).
- **Worlds for checking the CV:** a furnished house and a scanned apartment, rooms and
  yards with photographed floors, each under several lights (day, evening, night; noon,
  overcast, low sun, dusk), with the camera's auto exposure. The marker detection is scored
  in all of them. Flying there, a charging dock with its ArUco markers stands on the
  floor and `G` lands on it. [Worlds](docs/worlds.md).
- **Fly it** with the keyboard, any gamepad, or a **real RC transmitter over USB**
  (EdgeTX/OpenTX radios appear as joysticks; a FlySky FS-i6 through an ESP32-S3 dongle:
  [firmware/ibus_usb_dongle](firmware/ibus_usb_dongle/README.md)). Learn on the same radio
  you will fly.
- **Three views:** chase camera, the drone's own FPV camera (mount, tilt, FOV and
  resolution from the profile), and a line-of-sight pilot view from the ground (`C`).
  A small picture (`V`) shows another camera, the down camera, or during a mission the
  frame exactly as the CV code received it.
- **HUD** in the style of a glass cockpit: quiet dark cards around the edges, the 3D view
  free in the middle. It shows altitude, climb rate, speed, an attitude indicator with a
  bank scale and a heading tape, wind relative to the nose, battery (voltage, current,
  power, time left), sticks and per-motor throttle. During a mission it adds the CV
  pipeline: compute load, latency, the camera frame as the CV code sees it. Colours follow
  the avionics code: cyan = selected, green = normal, amber = caution, red = warning,
  magenta = the target. Fonts are anti-aliased (Inter, JetBrains Mono) and scale with the
  window. `Tab`: full, minimal, off.
- **Runs on a laptop.** Graphics presets `--quality auto|low|medium|high` pick themselves
  from the GPU and step down if the frame rate drops. A slow PC never changes the results,
  it only runs slower than real time (shown in the HUD).
  [Details](docs/performance.md).
- **Performance calculator:** `drone-sim info` prints mass breakdown, thrust-to-weight,
  hover throttle and current, ESC losses, compute share of the power budget, flight time
  (a hover flown with the battery model), motor / ESC / pack temperatures, and warnings
  when a motor, ESC or pack is over its rating. `--temp 0` for a winter day.
- **Drone constructor:** `drone-sim build` takes a drone described by shop-listing
  characteristics (motor size and rpm, prop diameter, battery cells / mAh / C, MOSFET or
  ESC, ESP32 board and regulator), estimates the rest with honest uncertainty, and tells
  you whether it will fly. It checks the electronics: a MOSFET that will not open from a
  3.3 V pin, an ESP32 that resets when the battery sags, a battery that cannot give the
  current, props that hit each other. It reports thrust-to-weight, hover current and flight
  time as a 10–90 % range, test-flies the drone in the simulator and writes a profile.
  [Details and accuracy](docs/constructor.md).
- **Any rotor layout:** quad, hexa, octo (X or +) or your own motor positions; the mixer
  is checked for controllability.
- Runs natively on **Windows**, Linux and macOS. 650+ tests.

<table>
<tr>
<td><img src="docs/media/chase.png" alt="chase view"></td>
<td><img src="docs/media/fpv.png" alt="FPV view"></td>
</tr>
<tr>
<td colspan="2"><img src="docs/media/precision_landing.png" alt="precision landing: CV panel and the camera image as the CV code receives it"></td>
</tr>
<tr>
<td colspan="2"><img src="docs/media/house_dock.gif" alt="G in the house: the micro lands on its charging dock by the ArUco markers"></td>
</tr>
</table>

## Quick start

```powershell
git clone https://github.com/2005sojid/drone-sim.git
cd drone-sim
python -m venv .venv
.\.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -e .
drone-sim fly                     # default: 5" quad with a Raspberry Pi 5 + Hailo
```

Press **T** to take off, fly with **W/A/S/D + arrows**, press **L** to land. Press **G**
and the drone finds the marker and lands on it by itself. It starts in `LOITER`: let go of
the arrows and it stops and hangs where it is.

```text
drone-sim fly esp32_mini              # another profile
drone-sim fly my_drone.yaml           # your own profile
drone-sim fly --mode althold          # holds height only: let go and it coasts on
drone-sim fly --mode angle            # self-levelling, manual throttle
drone-sim fly --mode acro             # rates, nothing levels the drone (Betaflight-like)
drone-sim fly --world house --light evening   # a furnished house, curtains drawn; G: dock
drone-sim fly --input rc              # USB RC transmitter
drone-sim fly --view fpv              # start in the onboard camera
drone-sim info quad450_jetson         # will it fly, for how long?
drone-sim build micro_coreless_1s     # from shop-listing characteristics to a verdict
drone-sim profiles                    # shipped profiles
drone-sim joystick                    # show live axes, to map a transmitter
drone-sim fly --wind 5 --gust 1.5             # gusty day
drone-sim land                                # autonomous precision landing, in a window
drone-sim land esp32_mini --runs 20 --wind 4  # statistics, headless
drone-sim classes                             # drone classes: the least computer for each job
drone-sim ai --tasks detect llm               # published AI timings on drone computers
drone-sim pick --runs 10                      # the arm drone picks up a box
drone-sim fly --quality low --size 1280x720   # weak laptop GPU
drone-sim fly --headless --script demo --record demo.gif
```

## Controls (Mode 2)

| Keyboard | Gamepad | Action |
|---|---|---|
| `W` / `S` | left stick ↕ | throttle: climb / descend |
| `A` / `D` | left stick ↔ | yaw |
| `↑ ↓ ← →` | right stick | pitch / roll: fly in that direction |
| `Shift` | | precision (half stick) |
| `Enter` | `A` | arm / disarm |
| `T` / `L` | `Y` / `B` | auto takeoff / auto land |
| `M`, `1`–`4` | `X`, left stick press | next mode (`ANGLE` → `ALT_HOLD` → `LOITER`), `ANGLE`, `ALT_HOLD`, `ACRO`, `LOITER` |
| `F` | | radio test: no signal for 2 s (failsafe) |
| `C` | `RB` | main view: chase → FPV → pilot |
| `V` | | small picture: auto → FPV → chase → pilot → down camera → off |
| `G` | `LB` | precision landing on the marker (any stick: take over) |
| `R` | `Back` | reset |
| `Tab` | | HUD: full, minimal, off |
| `F11` | | fullscreen |
| `P`, `H`, `Esc` | `Start` | pause, help, quit |

**RC transmitter:** the default map is AETR (CH1 roll, CH2 pitch, CH3 throttle, CH4 yaw),
CH5 arm switch, CH6 mode switch (low = `ANGLE`, middle = `ALT_HOLD`, high = `LOITER`, or
`ALT_HOLD` on a drone without GPS or flow; `modes:` in the map puts `ACRO` on a position). Different radio? Run `drone-sim joystick`, then pass a
map: `drone-sim fly --input rc --rc-map configs/rc_edgetx.yaml`.

**Modes:** in `LOITER` (the default when the drone has GPS or optical flow) the sticks set
the speed over the ground (5 m/s at full stick, 1.5 m/s on `esp32_mini`: `fc.loiter_speed_mps`),
let go and the drone brakes and holds its spot, in the wind too; with optical flow the
spot slowly drifts, as on a real drone. In `ALT_HOLD` the throttle stick sets climb rate
and the drone holds its height when the stick is centred, but nothing holds it in place:
let go of the arrows and it levels out and coasts on (a 34 g micro at full stick reaches
7 m/s in 2 s and coasts ~20 m). In `ANGLE` the throttle stick sets thrust (centre =
hover), as in ArduPilot's Stabilize: you manage height yourself. In `ACRO` the sticks set
rotation rates (70 °/s at the centre, 670 °/s at full stick: Betaflight's defaults, set
per profile in `fc.acro_rates`), nothing levels the drone, and the throttle stick sets the
motors' power directly, so where it hovers depends on the drone and the battery. Airmode:
once the throttle has been above 25 % the drone stays controllable at zero throttle. The
mode button never cycles into `ACRO`; it has its own key.

**The radio** (in `fly`; `land` and `dock` run without one, and in `GUIDED` the drone does not need it): `--rc-latency` (ms, 15 by
default: an FS-i6, measured), `--rc-loss` (fraction of packets), `--rc-receiver
preset|hold|no_pulses` (what the receiver does when the signal is lost), `--no-rc-link`.
With a real radio in the chain (the FS-i6 dongle) use `--no-rc-link`.

## Shipped profiles

| Profile | What it is | Mass | Thrust/weight | Hover | Flight time |
|---|---|---:|---:|---:|---:|
| `esp32_mini` | 1S brushed micro, ESP32-S3 FC + optical flow, CV on the PC over Wi-Fi | 34 g | 2.1 | 63 % | ~5.7 min |
| `quad5_pi5_hailo` | 5" 4S, Raspberry Pi 5 + Hailo-8L for onboard YOLO, GPS | 685 g | 7.2 | 31 % | ~8.4 min |
| `quad450_jetson` | 450 mm 4S, Jetson Orin Nano Super, GPS + lidar, room for a gimbal | 1596 g | 2.6 | 63 % | ~17.6 min |
| `quad450_arm` | the 450 with a 2-joint servo arm and a claw, GPS + optical flow | 1896 g | 2.2 | 69 % | ~14.1 min |
| `hexa_heavy_6s` | 900 mm 6S hexa for 1–3 kg, flies on four motors if one stops, Jetson Orin NX | 4177 g | 3.2 | 58 % | ~25.8 min (empty) |

<sub>Hover until 20 % charge is left (or a cell sags below 3.3 V), at 25 °C. Motors and props
are calibrated on bench data, hover power within ~5 % of it; your pack's real capacity
adds its own ±5–10 %. [Details](docs/propulsion-validation.md).</sub>

## Describe your own drone

Not sure of the motor resistance or the prop coefficients? Describe the parts the way the
shop lists them and let [the constructor](docs/constructor.md) estimate the rest:
`drone-sim build my_build.yaml` (examples in [`builds/`](builds)). It writes a full
profile to `drones/`.

If you know the parameters, copy a profile from [`drones/`](drones) and edit it. Every
field is a real part:

```yaml
frame:     { layout: quad_x, motor_spacing_mm: 225, mass_g: 130 }   # hex_x, octo_x, custom ...
motor:     { kv: 2430, resistance_mohm: 64, no_load_current_a: 1.0, time_constant_ms: 15, mass_g: 34 }
esc:       { name: 4-in-1 45A, current_a: 45, burst_a: 55 }   # loss_k: from a bench test, optional
propeller: { diameter_in: 5.1, pitch_in: 4.3, blades: 3, mass_g: 4.5 }   # ct/cp: from a bench test
battery:   { cells: 4, capacity_mah: 2200, internal_resistance_mohm: 20, c_rating: 75, mass_g: 235 }
compute:   { name: Raspberry Pi 5 + AI HAT+ (Hailo-8L), mass_g: 85, power_w: 9.0, idle_power_w: 3.5,
             benchmarks: { aruco_vga_ms: 8, yolo11n_640_ms: 30 } }
camera:    { name: Pi Camera Module 3 Wide, tilt_deg: 10, fov_deg: 102, resolution: [640, 360], mass_g: 5 }
down_camera: { name: Pi Camera Module 3, tilt_deg: -90, fov_deg: 66, resolution: [640, 480], fps: 30 }
sensors:   { velocity_source: gps, gps_pos_noise_m: 0.8, baro_noise_m: 0.2 }
link:      { type: wifi, video_latency_ms: 80, loss: 0.02, jpeg_quality: 60 }   # used when CV is off-board
```

```text
$ drone-sim info my_drone.yaml
  max thrust per motor         1231 g   (27,391 rpm)
  thrust-to-weight             7.19
  hover throttle                 31 %   (10,216 rpm)
  hover current / power        12.7 A  / 190 W   (3.6 g/W)
    of which ESC + iron        64.3 W   (partial-throttle losses)
  avionics + compute power     12.4 W   (7 % of hover power)
  full-throttle current         154 A   (38.3 A per motor)
  hover flight time             8.4 min   (until 20% reserve reached)

Temperatures
  long hover                motor 66 C, ESC 53 C, pack 31 C at landing
  sustained full throttle   settles at motor 174 C, ESC 77 C
```

Have motor test-stand data? Put measured `ct` / `cp` for your prop and `esc: loss_k` in the
profile and the estimates are replaced by your numbers:
[how to calibrate](docs/propulsion-validation.md#how-to-calibrate-your-own-parts).

## Architecture

```text
 missions/ (precision landing)  ◄── observations ──  perception/ (ArUco + PnP)
      │ velocity setpoints                                  ▲ frames, late and degraded
      ▼                                                     │
 companion/: command channel (UART / Wi-Fi)       companion/: compute + link timing
      │                                                     ▲
      │                 keyboard · gamepad · RC · script    │  sensors/camera.py
      ▼                            │ sticks + commands      │
 ┌──────── Vehicle  (arm, takeoff, land, modes, sticks, velocity, state / estimate) ────────┐
 │  FlightController: LOITER / ALT_HOLD / ANGLE / ACRO / GUIDED → attitude → rate → Mixer   │
 │  StateEstimator: GPS / flow / baro / rangefinder / attitude errors  (the FC sees this)   │
 │  DroneSim: motor + ESC + prop · battery · heat · inflow · airspeed drag · wind · crashes │
 │            MuJoCo rigid body + contacts + offscreen rendering                            │
 └───────────────────────────────────────────────────────────────────────────────────────────┘
            ▲
 drones/*.yaml  ← the only hardware-specific part
```

Details, equations and design choices: [docs/how-it-works.md](docs/how-it-works.md).

## Roadmap

- [x] **1. Manual flight**: physics from parts, built-in FC, keyboard/gamepad/RC, HUD, calculator
- [x] **2. Precision landing** on an ArUco marker with the downward camera, plus the realism
  under it: wind and gusts, estimator errors, camera degradation, compute and link timing
- [x] **Drone constructor**: shop-listing characteristics → checks, ranges, test flight, profile
- [x] **Vision compared**: helipad by classical CV and by YOLO (trained here), timed on ESP32 / S3 / P4 / Pi / Jetson
- [x] **Worlds for CV**: a house, an apartment, rooms and yards under several lights, auto exposure
- [x] **Pilot's control as on a real drone**: ACRO with Betaflight rates and airmode, the radio's delay, losses and failsafe, an FC model that is off and learns its hover thrust
- [x] **Drone classes for autonomous work**: micro to heavy-lift, the least onboard computer for each job from published AI timings; a heavy hexa with PX4-style motor-failure handling
- [x] **A drone with an arm**: servos and claw simulated from datasheets, picks up a box with an eye-in-hand camera and visual servoing (calm or light air; putting down: next)
- [ ] **3. Object tracking**: YOLO + tracker, keep the target in frame and follow it
  (the YOLO11n benchmarks are already in the profiles)
- [ ] **4. Real firmware in the loop**: ArduPilot SITL via its JSON physics interface, PX4
- [ ] **5. Gimbal and nested markers**: keep the marker in view in strong wind
- [ ] **6. GPS-denied navigation**: visual odometry and map matching

## Limitations (honest list)

- Sensor errors are modelled at the output of the estimator (what an EKF would deliver),
  not as raw IMU/GPS samples run through a real EKF. Vibration, magnetometer interference
  and GPS multipath are not modelled.
- Propulsion is calibrated on bench data for the shipped profiles only. Your own parts
  use estimated prop coefficients and a default ESC loss (±15–20 % hover power) until you
  add measured ones. Constant prop coefficients miss the low-rpm efficiency loss of tiny
  props; translational lift is not modelled. Battery: no ageing. Temperatures are lumped
  estimates (±20 K).
- Compute timing comes from published benchmarks, scaled by pixel count. Thermal
  throttling and CPU contention with other processes are not modelled.
- The constructor's estimates for parts nobody measured are ±10–25 % on thrust and power;
  the report shows the range. Its coreless-motor prop class is fitted to only three tests.
  Frame flex, ESC firmware quirks and bad connectors are not modelled.
  [Details](docs/constructor.md#how-close-it-is).
- Lighting: MuJoCo's renderer, shadows but no reflections or bounced light, no sun
  glare in the lens. Wind does not interact with obstacles. The ceiling effect (more thrust
  just under a ceiling) is not modelled; the ground effect is, over the floor and furniture.
- The arm drone picks up a box in calm or light air: 49 of 50 calm, 34 of 50 in 1 m/s,
  almost never from 2 m/s (gusts push the claw out of the 3 cm it forgives faster than
  the flight controller brings it back, on any computer). It does not put the box down
  yet. [Details](docs/manipulator.md).
- The ESP32-S3 dongle firmware for the FS-i6 is written and its iBUS decoding tested, but
  it has not run on a board yet.

## Development

```powershell
pip install -e ".[dev]"
git config core.hooksPath .githooks   # once: run the checks before every push
python scripts/check.py                # lint, format, 650+ tests, a smoke landing (~5 min)
python scripts/check.py --quick        # lint and format only
```

There is no hosted CI: the same checks run locally, and the pre-push hook refuses a push
that fails them.

## License

[MIT](LICENSE)
