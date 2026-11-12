# The drone constructor

[Русская версия](constructor.ru.md)

`drone-sim build` answers the question before you buy anything: **will these parts fly,
and how well?** You describe the drone by the *characteristics* a shop listing gives
(motor size and rpm, prop diameter, battery cells, mAh and C, how the motors are switched,
which board) — no part numbers needed. The constructor fills in what the listing does not
say, with an honest uncertainty, and then:

1. checks the electronics and the geometry (will the MOSFET open from a 3.3 V pin, will the
   ESP32 reset when the battery sags, can the battery give the current, do the props hit
   each other, is the layout controllable at all);
2. computes the expected numbers — mass, thrust-to-weight, hover throttle, current, flight
   time, motor temperature — as a **nominal value and a 10–90 % range**;
3. flies it in the simulator: takeoff, hover, roll / pitch / yaw moves and landing on a
   fresh pack, then a second takeoff and hover on a half-drained pack;
4. writes a simulator profile you can fly with the keyboard or a gamepad.

```text
drone-sim build micro_coreless_1s              # an example from builds/
drone-sim build my_drone.yaml --lang ru        # the report in Russian
drone-sim build my_drone.yaml --temp 0         # a winter day
drone-sim build my_drone.yaml --samples 100    # a smoother range (slower)
drone-sim fly drones/my_drone.yaml             # fly what it wrote
```

Exit code 2 means the verdict is "will not work". The profile goes to
`drones/NAME.yaml` only when the drone will work; `--out file.yaml` writes it anyway (to
fly the broken version and see why). `build` never replaces a profile it did not make
itself, or one it made that you have since edited (it carries a checksum), unless you add
`--force`. The file name comes from `name`, reduced to letters, digits, `-`, `_` and `.`.

## Describing a drone

```yaml
name: micro_coreless_1s
frame:
  layout: quad_x               # quad_x/plus, hex_x/plus, octo_x/plus, or custom
  motor_spacing_mm: 120        # diagonal, motor shaft to motor shaft
  material: pla                # carbon, glassfiber, pla, plywood, aluminium, pcb
  mass_g: 12                   # weigh it; estimated from size and material otherwise
motor:
  type: brushed                # coreless; or brushless (then give kv)
  size: "8520"                 # 8.5 x 20 mm can (brushless: stator "2212")
  voltage_v: 3.7               # from the listing ...
  no_load_rpm: 50000           # ... "3.7 V 50000 rpm"
propeller: { diameter_mm: 65, blades: 2 }       # or size: "1045", "3020", "5.1x4.3x3"
battery:   { chemistry: lipo, cells: 1, capacity_mah: 600, c_rating: 25 }
driver:    { preset: ao3400, flyback_diode: true }
controller:
  board: esp32_s3_mini         # esp32_devkit, esp32_s3_devkit, esp32_s3_mini, esp32_c3_mini
  regulator: me6211            # the 3.3 V regulator feeding the ESP32
  imu: mpu6050
  capacitor_uf: 100
  soft_mounted: true
```

Everything you know goes in; everything you leave out is estimated. Numbers may carry
their units as on the label (`c_rating: 25C`, `capacity_mah: 1500mAh`, `cells: 3S`), and
other units of the same quantity are converted: `mass_g: 1.1 kg` is 1100 g,
`motor_spacing_mm: 45 cm` is 450 mm, `capacity_mah: 1.5Ah` is 1500 mAh,
`internal_resistance_mohm: 0.02 ohm` is 20 mΩ. A unit that does not fit the field
(`mass_g: 12 mm`) is an error, not ignored. A comma is a decimal comma (`3,7`); `50,000` is
refused as ambiguous (`0,500` is a decimal). Every number is checked against a plausible
range (frame, motor and battery masses above zero, kv 50–100000, a prop 15–1500 mm, motors
within 1.5 m of the centre, …): a value outside it is almost always a typo or a wrong
unit. Russian spellings work too (`12 г`, `1,5 Ач`, `25С`, `22х12`). Preset names ignore case. Put codes with a leading zero in quotes (`size: "0716"`): YAML reads an
unquoted `0716` as an octal number, and the spec refuses the result rather than guess.
Prop codes: four digits are diameter + pitch, `1045` = 10 x 4.5 in, `3020` = 3.0 x 2.0 in
(10-19 in whole inches, otherwise in tenths); `5.1x4.3x3` adds the blade count. A code that
reads as no real propeller (pitch below 0.25 or above 1.6 of the diameter, like `1020` or
`2080`) is refused: write it as `5x4.5`, or give `diameter_mm` and `pitch_in`. A code is in inches
(`127x114` is not a 5" prop in millimetres: write `127mm`); a code and a `diameter_mm` or
`pitch_in` that disagree by more than 10 % are an error, not a silent choice. A custom
layout (`layout: custom`, and only that) lists the motors in millimetres from the centre:
`motors: [{x_mm: 60, y_mm: -50, spin: cw}, ...]` (4 or more; a tricopter needs a tilting
servo, which is not modelled). `body_size_mm` may be `[50, 30, 12]` or `"50x30x12"`.

**Driver by characteristics.** A preset is a shortcut; you can describe any part instead:

```yaml
driver: { type: mosfet, rds_on_mohm: 40, rds_at_v: 2.5, gate_threshold_max_v: 1.4,
          max_current_a: 5, flyback_diode: true }
driver: { type: h_bridge, drop_v: 1.8, max_current_a: 2, min_supply_v: 5 }   # L298N-like
driver: { type: esc, max_current_a: 30, cells: [2, 4], signal: pwm50, bec_v: 5, bec_a: 2 }
```

An ESC's `cells` is the range from its label: `[2, 4]`, `"2-4S"`, or a single `3S`.

`signal` is what the ESC takes: `pwm50` (servo PWM, a new command every 20 ms), `pwm400`,
`oneshot` or `dshot`. Left out, 400 Hz PWM is assumed and the report says so.

Presets: MOSFETs `ao3400`, `si2302`, `irlz44n`, `irf520_module`; H-bridges `l298n`,
`l9110s`, `tb6612`, `drv8833`, `mx1508`; ESCs `esc_30a`, `esc_20a`, `esc_blheli_s_30a`.
Regulators (with their maximum input): `ams1117` (15 V), `me6211` (6.5 V), `rt9080`
(6 V), `ht7333` (12 V), `xc6206` (6 V), `buck_boost` (TPS63020 class, 5.5 V),
`buck_boost_wide` (Pololu S7V8F3 class, 11.8 V).

Batteries: a LiPo is described as the label says (`3S 1500 mAh 100C`). Li-ion 18650s
are `chemistry: liion`, `cell_size: "18650"` or `"21700"`, `cells` in series, `parallel`,
and `cell_max_current_a` (Li-ion cells are rated in amps; a `c_rating` on a Li-ion pack is
an error). A capacity above what any real
cell of that size holds (3600 mAh for an 18650, 5100 for a 21700) is treated as a fake
label.

## How the estimates work

Each value the listing does not give is an estimate with a relative uncertainty and a
source tag:

| Tag | Meaning |
|---|---|
| [DS] | scaled from manufacturer datasheets |
| [M] | fitted to independent measurements (thrust stands) |
| [S] | typical of shop listings |
| [E] | engineering estimate |
| [B] | spread of the bench-fitted shipped profiles |

The main ones:

- **Motor.** kV comes from the listing (no-load rpm / volts for coreless motors). Winding
  resistance comes from the motor constant Km, which scales with the can or stator volume:
  bigger motors are more efficient. Coreless motors are anchored on the Racerstar 8520
  and Chaoli 615 datasheets. Brushless motors are anchored on a 2212 class; budget clones
  get 1.5× the resistance and 1.3× the no-load current of branded motors. Mass and
  no-load current also scale with volume.
- **Propeller.** Thrust and power coefficients per class:
  - micro (< 3 in), fitted to coreless 615 / 720 / 8520 tests on 55 mm props;
  - mini (3–7 in), from a GR2306 5.1 in bench test;
  - large (> 7 in), from UIUC data.
  
  Each class is adjusted for pitch / diameter and blade count.
- **Driver.** A MOSFET's on-resistance at a 3.3 V gate follows its threshold voltage, so
  an IRF520 module (threshold up to 4 V) comes out at ~6 Ω, while an AO3400 comes out at
  ~31 mΩ. A bipolar bridge (L298N, 1.8–3.2 V lost at 1 A by its datasheet) is modelled
  as the resistance that loses 2.5 V at 1 A.
- **Battery.** Mass from the energy (g/Wh), internal resistance from size and C rating.
  A LiPo without a C rating is treated as a gadget cell (~2 C).
- **Supply.** The ESP32 resets below 2.43 V on its 3.3 V rail. The battery voltage at which
  that happens is 2.43 V plus the regulator dropout (AMS1117: a constant 1.1 V; CMOS LDOs:
  resistive), plus 0.15 V of motor spikes when there is no ≥ 22 µF capacitor.

Then the constructor draws 40 variants of the uncertain values (log-normal, one factor
per estimate), runs the calculator on each and reports the 10th and 90th percentile.
Values you gave are not varied, except the kv from a listing: a real motor differs from its
label by a few percent (±5 %, ±8 % for kv derived from a coreless listing's rpm). **Weigh
the parts and add listing numbers: the ranges narrow.**

## The checks

`X` will not work, `!` works with a caveat, `i` information, `+` OK. Each problem comes
with a fix, in English or Russian.

| Area | What is checked |
|---|---|
| Layout | allocation rank 4 and every motor helps lift (else uncontrollable), prop tips overlapping, props over the body, uneven load when the centre of mass is off the middle |
| Driver | type matches the motor (ESC for brushless, MOSFET / bridge for brushed), MOSFET opens from 3.3 V, current vs rating, bridge minimum supply, battery cells vs ESC range, flyback diodes |
| Power | regulator input voltage (a 6 V LDO on 3S burns) and the heat of a linear one, 3.3 V rail current, ESP32 brownout mid-flight and on a full-throttle punch (with the battery at the `--temp` you give), bulk capacitor |
| Battery | hover and full-throttle current vs what the pack can give (a LiPo label above 30C is counted as 30C: real packs measure 15–30C), fake Li-ion labels, gadget LiPos, per-cell sag at full throttle (warned below 3.0 V, and below the empty level) |
| Motors | full-throttle current vs the motor's rated current (fails above 1.25×), how long it lasts at full throttle before the motor or driver overheats (fails under 30 s) |
| Wiring | an ESP32 pin map that keeps motors and I2C off the boot, flash, PSRAM, USB and UART0 pins and the battery voltage on ADC1 (ADC2 is dead with Wi-Fi on), the divider for it, connectors and wire gauge for the current, TP4056 R_PROG for the pack, MOSFET gate resistors and PWM frequency |
| Flight | thrust-to-weight: nominal < 1.0 will not lift off; nominal < 1.4 or 10th percentile < 1.2 has no margin (X); nominal < 2.0 or 10th percentile < 1.6 is sluggish (!). Motor temperature, coreless motors over their rated voltage |
| Sensors | an IMU at all, hard-mounted IMU, which modes the sensors allow (ANGLE always, ALT_HOLD with a barometer or rangefinder, GUIDED also needs GPS or optical flow); a rangefinder without a barometer holds height only within its range |
| Test flight | with the FC's model of the drone off by up to 15 % and a 2 m/s wind (a perfect model in still air passed builds that real ones would not): reaches 1 m, no crash, no brownout reset (also on a half-drained pack), hover wobble < 3°, mixer headroom |

The test flight is the simulator, not a lint: a brownout really resets the simulated flight
controller, which stays down while the supply is low and then needs 0.6 s to boot, and
the drone falls. A 50 Hz servo-PWM ESC really holds each command for 20 ms. A drone without
altitude sensing is flown by a test pilot with a quarter-second reaction time, a stick that
moves at most full travel per second, and a slowly learned hover trim.

## How close it is

Thrust at a given battery current, the estimate against measurements
(`tests/test_build.py` checks all six):

| Motor | Prop | Battery | Current | Measured | Estimate | |
|---|---|---|---:|---:|---:|---:|
| coreless 615, 55k rpm | 55 mm | 3.7 V | 1.02 A | 15.5 g | 15 g | −0 % |
| coreless 720, 44k rpm | 55 mm | 3.7 V | 1.64 A | 25.3 g | 26 g | +1 % |
| coreless 8520, 53.5k rpm | 55 mm | 3.7 V | 2.75 A | 40.3 g | 40 g | −2 % |
| A2212 1000KV (budget) | 1045 | 11.3 V | 12.75 A | 625 g | 775 g | **+24 %** |
| A2212 1000KV (budget) | 8045 | 11.3 V | 9.6 A | 510 g | 558 g | +9 % |
| Emax RS2205 2300KV | 5045 | 16.4 V | 21.6 A | 938 g | 889 g | −5 % |

Read this honestly:

- **The three coreless rows are the data the micro prop class was fitted to.** They show
  the fit and the motor scaling across sizes agree. They are not an independent test.
- The A2212 rows come from one crude spring-balance test, the only independent one found.
  Sellers claim 700–885 g for the 1045, so the truth is probably in between.
- The RS2205 row is out of sample and lands within 5 %.

Expect ±10–25 % on thrust and power for parts nobody has measured. That is what the ranges
in the report are for. A cheap kitchen-scale thrust test of one motor, entered as `ct` /
`cp`, removes most of it.

## Parts in a local shop (Tashkent, checked 2026-11-05)

electron.uz had everything for the brushless build `builds/local_a2212_3s.yaml`:

- A2212 1000 / 1400 KV motors;
- 30 A ESCs;
- 3S 1500 mAh LiPos;
- 8045 props;
- ESP32 DevKits and ESP32-C3 SuperMinis;
- MOSFETs and H-bridges, including AO3400, IRF520, L298N, TB6612 and MX1508.

It did **not** have:

- coreless 8520 / 720 motors;
- 55–65 mm props;
- DRV8833 boards;
- F450 frames.

The micro build `builds/micro_coreless_1s.yaml` needs an online order or a visit to
roboshop.uz, which could not be checked online. The third example,
`builds/first_try_mistakes.yaml`, is what a first try with Arduino-shop parts often looks
like: IRF520 modules, a DevKit with an AMS1117 on 1S, and a gadget LiPo. The constructor
rejects it with four X items (MOSFET not logic-level, a brownout in hover, a pack that cannot give the current, thrust-to-weight 0.15).

Results of the three examples (40 draws, 25 °C):

| Build | Verdict | Mass | Thrust/weight | Hover time | Test flight |
|---|---|---:|---:|---:|---|
| `micro_coreless_1s` | will fly, with a caveat (heavy sag at full throttle, 3.37 V a cell on a full pack) | 59 g (55–65) | 2.76 (1.97–4.00) | 9.4 min (6.2–13.8) | passed |
| `local_a2212_3s` | will fly | 764 g (671–1018) | 3.01 (1.90–3.48) | 7.7 min (4.6–8.6) | passed |
| `first_try_mistakes` | will not work | 113 g | 0.15 | — | — |

The A2212 range is wide mostly because the plywood frame's mass is a guess (±40 %); weigh
it. A hover is the best case: real flying with manoeuvres and wind takes 20–30 % more power.

## Not modelled

- **Servos.** Tricopters and tilt-rotors need them, so they are not supported.
- **Frame flex and resonance.** Vibration is a noise level on the IMU, set by soft or hard
  mounting, not a structural model.
- **Wi-Fi range and interference** of an ESP32 controlled from a phone.
- **ESC firmware quirks.** Desync and timing settings are not modelled. ESC losses are one
  coefficient.
- **Solder joints, connectors and thin wires.** The resistance of wires and connectors is a
  flat 30 mΩ per motor. A bad JST connector on a 1S micro can lose more than that.
