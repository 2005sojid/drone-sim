<div align="center">

# drone-sim

**Describe your quadcopter in YAML. Fly it. Then build it.**

A hardware-agnostic quadcopter simulator: motors, propellers, battery and onboard computer
are parameters, not assumptions. The physics follows from the parts you pick.

[Русская версия](README.ru.md) · [How it works](docs/how-it-works.md) · [Precision landing](docs/precision-landing.md) · [Choosing hardware](docs/hardware.md) · [Performance & laptops](docs/performance.md)

![demo flight](docs/media/demo.gif)

</div>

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

- **Physics from the parts list.** DC motor model (KV, winding resistance, no-load
  current), propeller thrust/power coefficients, LiPo voltage curve with internal
  resistance, rotor and body drag, ground effect, motor spin-up lag. Rigid body and
  contacts by [MuJoCo](https://mujoco.org).
- **Built-in flight controller** with the same cascade as Betaflight / PX4 / ArduPilot
  (angle → rate → torque → mixer). Modes `ANGLE`, `ALT_HOLD` and `GUIDED` (velocity
  setpoints from a companion computer). Auto takeoff and landing, PX4-style landing
  detector with a ground-contact stage, arming checks, crash detection. Gains are derived
  from the airframe, so any sensible profile flies without hand tuning.
- **Realism you can switch off.** Wind with height shear and gusts. The FC flies on a
  state *estimate* with GPS / optical-flow / barometer / rangefinder errors.
  `--sensors ideal` and `--wind 0` give the clean version.
- **Precision landing on an ArUco marker** with real OpenCV on a degraded camera image
  (motion blur, lens distortion, noise, JPEG). Timing comes from the hardware: per-board
  compute benchmarks, frames skipped while busy, the compute power drawn from the battery,
  and Wi-Fi latency and loss for off-board CV. [Details and results](docs/precision-landing.md).
- **Fly it** with the keyboard, any gamepad, or a **real RC transmitter over USB**
  (EdgeTX/OpenTX radios appear as joysticks). Learn on the same radio you will fly.
- **Three views:** chase camera, the drone's own FPV camera (mount, tilt, FOV and
  resolution from the profile), and a line-of-sight pilot view from the ground.
- **HUD** in cards around the edges, with the 3D view free in the middle. It shows
  altitude, climb rate, speed and heading, an attitude indicator, wind relative to the nose,
  battery (voltage, current, power, time left), sticks and per-motor throttle. During a
  mission it adds the CV pipeline: compute load, latency, the camera frame as the CV code
  sees it. Fonts are anti-aliased (Inter, JetBrains Mono) and scale with the window.
  `Tab`: full, minimal, off.
- **Runs on a laptop.** Graphics presets `--quality auto|low|medium|high` pick themselves
  from the GPU and step down if the frame rate drops. A slow PC never changes the results,
  it only runs slower than real time (shown in the HUD).
  [Details](docs/performance.md).
- **Performance calculator:** `drone-sim info` prints mass breakdown, thrust-to-weight,
  hover throttle and current, compute share of the power budget, flight time and warnings.
- Runs natively on **Windows**, Linux and macOS. 140+ tests, CI on every push.

<table>
<tr>
<td><img src="docs/media/chase.png" alt="chase view"></td>
<td><img src="docs/media/fpv.png" alt="FPV view"></td>
</tr>
<tr>
<td colspan="2"><img src="docs/media/precision_landing.png" alt="precision landing: CV panel and the camera image as the CV code receives it"></td>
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
and the drone finds the marker and lands on it by itself.

```text
drone-sim fly esp32_mini              # another profile
drone-sim fly my_drone.yaml           # your own profile
drone-sim fly --mode angle            # self-levelling, manual throttle
drone-sim fly --input rc              # USB RC transmitter
drone-sim fly --view fpv              # start in the onboard camera
drone-sim info quad450_jetson         # will it fly, for how long?
drone-sim profiles                    # shipped profiles
drone-sim joystick                    # show live axes, to map a transmitter
drone-sim fly --wind 5 --gust 1.5             # gusty day
drone-sim land                                # autonomous precision landing, in a window
drone-sim land esp32_mini --runs 20 --wind 4  # statistics, headless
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
| `M`, `1`, `2` | `X` | next mode, `ANGLE`, `ALT_HOLD` |
| `C` | `RB` | chase → FPV → pilot view |
| `G` | `LB` | precision landing on the marker (any stick: take over) |
| `R` | `Back` | reset |
| `Tab` | | HUD: full, minimal, off |
| `F11` | | fullscreen |
| `P`, `H`, `Esc` | `Start` | pause, help, quit |

**RC transmitter:** the default map is AETR (CH1 roll, CH2 pitch, CH3 throttle, CH4 yaw),
CH5 arm switch, CH6 mode switch (low = `ANGLE`). Different radio? Run `drone-sim joystick`,
then pass a map: `drone-sim fly --input rc --rc-map configs/rc_edgetx.yaml`.

**Modes:** in `ALT_HOLD` (default) the throttle stick sets climb rate and the drone holds
its height when the stick is centred. In `ANGLE` the throttle stick sets thrust (centre =
hover), as in ArduPilot's Stabilize: you manage height yourself.

## Shipped profiles

| Profile | What it is | Mass | Thrust/weight | Hover | Flight time |
|---|---|---:|---:|---:|---:|
| `esp32_mini` | 1S brushed micro, ESP32-S3 FC + optical flow, CV on the PC over Wi-Fi | 41 g | 1.9 | 68 % | ~9 min |
| `quad5_pi5_hailo` | 5" 4S, Raspberry Pi 5 + Hailo-8L for onboard YOLO, GPS | 677 g | 7.2 | 30 % | ~12 min |
| `quad450_jetson` | 450 mm 4S, Jetson Orin Nano Super, GPS + lidar, room for a gimbal | 1664 g | 3.1 | 50 % | ~15 min |

<sub>Hover flight time using 80 % of the battery. Estimates: real numbers depend on the exact
parts and typically land within ±20 %.</sub>

## Describe your own drone

Copy a profile from [`drones/`](drones) and edit it. Every field is a real part:

```yaml
motor:     { kv: 2450, resistance_mohm: 70, no_load_current_a: 1.2, time_constant_ms: 15, mass_g: 32 }
propeller: { diameter_in: 5.1, pitch_in: 4.3, blades: 3, mass_g: 4.5 }   # ct/cp optional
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
  max thrust per motor         1211 g   (26,810 rpm)
  thrust-to-weight             7.20
  hover throttle                 30 %   (9,994 rpm)
  hover current / power         8.5 A  / 128 W
  avionics + compute power     11.6 W   (9 % of hover power)
  hover flight time            12.4 min
```

Have motor test-stand data? Put measured `ct` / `cp` for your prop in the profile and the
estimates are replaced by your numbers.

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
 │  FlightController: ANGLE / ALT_HOLD / GUIDED → attitude → rate → torque → Mixer          │
 │  StateEstimator: GPS / flow / baro / rangefinder / attitude errors  (the FC sees this)   │
 │  DroneSim: DC motor + prop · battery · drag on airspeed · wind · ground effect · crashes │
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
- [ ] **3. Object tracking**: YOLO + tracker, keep the target in frame and follow it
  (the YOLO11n benchmarks are already in the profiles)
- [ ] **4. Real firmware in the loop**: ArduPilot SITL via its JSON physics interface, PX4, Betaflight-style RC control
- [ ] **5. Gimbal and nested markers**: keep the marker in view in strong wind
- [ ] **6. GPS-denied navigation**: visual odometry and map matching

## Limitations (honest list)

- Sensor errors are modelled at the output of the estimator (what an EKF would deliver),
  not as raw IMU/GPS samples run through a real EKF. Vibration, magnetometer interference
  and GPS multipath are not modelled.
- Propeller coefficients are estimated from diameter, pitch and blade count unless you
  supply measured ones; motor model is first-order DC.
- Compute timing comes from published benchmarks, scaled by pixel count. Thermal
  throttling and CPU contention with other processes are not modelled.
- Lighting is fixed (no sun glare, no dusk); wind does not interact with obstacles; no
  battery temperature effects.

## Development

```powershell
pip install -e ".[dev]"
pytest              # 140+ tests: models, controller, sensors, CV, HUD, full landings per profile
ruff check src tests
```

## License

[MIT](LICENSE)
