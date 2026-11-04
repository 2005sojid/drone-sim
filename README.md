<div align="center">

# drone-sim

**Describe your quadcopter in YAML. Fly it. Then build it.**

A hardware-agnostic quadcopter simulator: motors, propellers, battery and onboard computer
are parameters, not assumptions. The physics follows from the parts you pick.

[Русская версия](README.ru.md) · [How it works](docs/how-it-works.md) · [Choosing hardware](docs/hardware.md)

![demo flight](docs/media/demo.gif)

</div>

## Why

Most drone simulators ship one airframe and one flight stack. This one starts from the
question you ask before buying parts: *will this combination fly, how does it handle, and
for how long?* Change the motor KV, the prop or the battery in a YAML file and the thrust,
the hover throttle, the voltage sag, the flight time and the handling all change with it.

The same project will grow into CV features (marker landing, object tracking) that run
against one `Vehicle` interface, so the code does not care whether the drone is simulated,
a Pixhawk, an F405 board or an ESP32.

## Features

- **Physics from the parts list.** DC motor model (KV, winding resistance, no-load
  current), propeller thrust/power coefficients, LiPo voltage curve with internal
  resistance, rotor and body drag, ground effect, motor spin-up lag. Rigid body and
  contacts by [MuJoCo](https://mujoco.org).
- **Built-in flight controller** with the same cascade as Betaflight / PX4 / ArduPilot
  (angle → rate → torque → mixer). Modes `ANGLE` and `ALT_HOLD`, auto takeoff and
  landing, landing detection, arming checks, crash detection. Gains are derived from the
  airframe, so any sensible profile flies without hand tuning.
- **Fly it** with the keyboard, any gamepad, or a **real RC transmitter over USB**
  (EdgeTX/OpenTX radios appear as joysticks). Learn on the same radio you will fly.
- **Three views:** chase camera, the drone's own FPV camera (mount, tilt, FOV and
  resolution from the profile), and a line-of-sight pilot view from the ground.
- **HUD:** altitude, climb rate, speed, attitude indicator, battery voltage/current/power,
  remaining time at current draw, stick positions, per-motor throttle.
- **Performance calculator:** `drone-sim info` prints mass breakdown, thrust-to-weight,
  hover throttle and current, compute share of the power budget, flight time and warnings.
- Runs natively on **Windows**, Linux and macOS. 80+ tests, CI on every push.

<table>
<tr>
<td><img src="docs/media/chase.png" alt="chase view"></td>
<td><img src="docs/media/fpv.png" alt="FPV view"></td>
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

Press **T** to take off, fly with **W/A/S/D + arrows**, press **L** to land.

```text
drone-sim fly esp32_mini              # another profile
drone-sim fly my_drone.yaml           # your own profile
drone-sim fly --mode angle            # self-levelling, manual throttle
drone-sim fly --input rc              # USB RC transmitter
drone-sim fly --view fpv              # start in the onboard camera
drone-sim info quad450_jetson         # will it fly, for how long?
drone-sim profiles                    # shipped profiles
drone-sim joystick                    # show live axes, to map a transmitter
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
| `R` | `Back` | reset |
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
| `esp32_mini` | 1S brushed micro, ESP32-S3 FC, CV on the PC over Wi-Fi | 39 g | 2.1 | 65 % | ~10 min |
| `quad5_pi5_hailo` | 5" 4S, Raspberry Pi 5 + Hailo-8L for onboard YOLO | 673 g | 7.2 | 30 % | ~12 min |
| `quad450_jetson` | 450 mm 4S, Jetson Orin Nano Super, room for a gimbal | 1653 g | 3.1 | 49 % | ~15 min |

<sub>Hover flight time using 80 % of the battery. Estimates: real numbers depend on the exact
parts and typically land within ±20 %.</sub>

## Describe your own drone

Copy a profile from [`drones/`](drones) and edit it. Every field is a real part:

```yaml
motor:     { kv: 2450, resistance_mohm: 70, no_load_current_a: 1.2, time_constant_ms: 15, mass_g: 32 }
propeller: { diameter_in: 5.1, pitch_in: 4.3, blades: 3, mass_g: 4.5 }   # ct/cp optional
battery:   { cells: 4, capacity_mah: 2200, internal_resistance_mohm: 20, c_rating: 75, mass_g: 235 }
compute:   { name: Raspberry Pi 5 + AI HAT+ (Hailo-8L), mass_g: 85, power_w: 9.0 }
camera:    { name: Pi Camera Module 3 Wide, tilt_deg: 10, fov_deg: 102, resolution: [640, 360], mass_g: 5 }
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
 your code / CV apps (later)            keyboard · gamepad · RC transmitter · script
            │                                          │ sticks + commands
            ▼                                          ▼
 ┌─────────────────────── Vehicle  (arm, takeoff, land, modes, sticks, state) ──────────┐
 │  FlightController: ALT_HOLD / ANGLE → attitude → rate → torque → Mixer → throttles  │
 │  DroneSim: propulsion (DC motor + prop) · battery · aero · ground effect · crashes  │
 │            MuJoCo rigid body + contacts                                              │
 └──────────────────────────────────────────────────────────────────────────────────────┘
            ▲
 drones/*.yaml  ← the only hardware-specific part
```

Details, equations and design choices: [docs/how-it-works.md](docs/how-it-works.md).

## Roadmap

- [x] **1. Manual flight**: physics from parts, built-in FC, keyboard/gamepad/RC, HUD, calculator
- [ ] **2. Precision landing** on an ArUco marker with the downward camera
- [ ] **3. Object tracking**: YOLO + tracker, keep the target in frame and follow it
- [ ] **4. Real firmware in the loop**: ArduPilot SITL via its JSON physics interface, PX4, Betaflight-style RC control
- [ ] **5. Link model**: Wi-Fi/radio latency and video compression for off-board CV (ESP32 class)
- [ ] **6. Sensor realism**: IMU noise and bias, barometer, GPS, wind and gusts

## Limitations (honest list)

- The flight controller reads the true state (no sensor noise or estimator yet).
- Propeller coefficients are estimated from diameter, pitch and blade count unless you
  supply measured ones; motor model is first-order DC.
- No wind, no battery temperature effects, no prop wash on obstacles.

## Development

```powershell
pip install -e ".[dev]"
pytest              # 80+ tests: models, controller, input devices, full flights per profile
ruff check src tests
```

## License

[MIT](LICENSE)
