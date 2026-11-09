# Propulsion, battery and heat: how well do they match reality?

[Русская версия](propulsion-validation.ru.md)

The simulator is meant to answer "if I build this, will it fly, for how long, and will
anything burn?". This page shows how the motor, ESC, propeller, battery and thermal
models compare with measurements, and where they are known to be weak. The checks run
in [`tests/test_propulsion_validation.py`](../tests/test_propulsion_validation.py) on
the data in [`tests/data/bench`](../tests/data/bench): if someone edits a calibrated
profile without new data, the tests fail.

**Bottom line**

| Profile | Calibrated on | Hover power error | Confidence |
|---|---|---:|---|
| `quad5_pi5_hailo` | bench test of its exact motor + prop | ≈ −4 % | high |
| `quad450_jetson` | the motor maker's table (thrust, current) | ≈ ±1 % (rpm off ~35 %) | medium |
| `esp32_mini` | Crazyflie thrust stand (same motors and props) | −4…0 % | medium-high |
| your own profile with only datasheet numbers | default ESC loss, estimated Ct/Cp | ±15–20 % on thrust and current; flight time of a cheap build can be 20–70 % optimistic ([validation.md](validation.md)) | low-medium |

Flight time follows hover power, so the same percentages apply to it, plus the
uncertainty in your pack's real capacity and resistance (often 5–10 % below the label).

## Data used

| Data | What | Source |
|---|---|---|
| `mqtb_tmotor_f60pro_2280kv.csv` | T-Motor F60 Pro 2207, 10 props, 25–100 % throttle, 4S power supply | [MiniQuadTestBench](https://www.miniquadtestbench.com/t-motor-f60-pro-2207-2200kv.html) |
| `mqtb_geprc_gr2306_2430kv.csv` | GepRC GR2306 2450KV, 10 props, same rig | [MiniQuadTestBench](https://www.miniquadtestbench.com/geprc-speedx-gr2306-2450kv.html) |
| `tmotor_mn2212_v2.csv` | T-Motor MN2212 V2 KV920 (3S) and KV780 (4S) with a 9.5x4.5 prop | [T-Motor store page](https://store.tmotor.com/goods-388-MN2212-V20.html) |
| `bitcraze_crazyflie2.csv` | Crazyflie 2.x, 7x16 brushed motors, 45 mm props, whole quad | [Bitcraze](https://www.bitcraze.io/documentation/repository/crazyflie-firmware/master/functional-areas/pwm-to-thrust/) |
| `uiuc_5in_inflow.csv` | four 5" props in a wind tunnel (thrust and power vs advance ratio) | [UIUC Propeller Data Site, vol. 2](https://m-selig.ae.illinois.edu/props/propDB.html) |

## 1. Motor + ESC: the partial-throttle loss

The textbook model, a DC motor fed by an ideal ESC, matches the bench at 100 % throttle.
But at partial throttle, the band where a drone hovers, it **under-predicts the power by
20–25 % on average and up to 50 %**. Real ESCs lose power to PWM switching and current
ripple, and the motor's iron loses more at partial duty; all of that vanishes at 100 %.

We add one term per motor, zero at 0 % and 100 % duty:

```
P_loss = loss_k · V²/R · 2·sqrt(d·(1 − d))     (d = duty, V = battery voltage, R = motor resistance)
```

Why `V²/R`: current ripple scales as `V / L`, and a motor's inductance goes with its
resistance (both grow with the number of turns). So a 6S build with a motor wound for 6S
loses about what a 4S build does, as real ones do. A plain `V²` law would charge the 6S
build twice as much. The fitted `loss_k` values support this: in these units the brushless
rigs span 0.0023–0.0085 (3.7×), against 8× for a plain `V²` coefficient. All brushless data
here are 3S–4S, so the scaling to 6S follows the physics, not a measurement.

Taking the motor and prop from the full-throttle point only, as you would from a
datasheet, these are the power errors in the hover band (duty 0.3–0.7):

| Motor | Points | Ideal ESC: mean / worst | With default `loss_k = 0.0045`: mean / worst |
|---|---:|---:|---:|
| T-Motor F60 Pro | 12 | −25 % / 51 % | −12 % / 25 % |
| GepRC GR2306 | 19 | −20 % / 40 % | +1 % / 10 % |

The spread between rigs depends on the ESC firmware and settings, such as "damped light".
The F60 rig loses about twice the default. That spread is why an uncalibrated profile is
±15–20 %. The defaults are 0.0045 for brushless ESCs and 0.02 for brushed MOSFET drivers;
0 means an ideal ESC. Put a measured value in the profile's `esc: loss_k` if you have
bench data.

Half of this loss heats the ESC and half heats the motor (see section 5).

## 2. The shipped profiles

**`quad5_pi5_hailo`**: GR2306 2430 kv + T-Motor 5.1x4.3x3, fitted `Ct 0.174`,
`Cp 0.102`, `R 64 mΩ` (from the full-throttle point), `loss_k 0.0050`.

| Throttle | Bench | Model power | Model rpm |
|---:|---|---:|---:|
| 25 % (≈ hover) | 168 g, 47.8 W | −4.0 % | −6.9 % |
| 50 % | 535 g, 167 W | −0.5 % | −2.1 % |
| 75 % | 1013 g, 388 W | +4.1 % | −0.5 % |
| 100 % | 1549 g, 46.3 A | thrust −3.5 %, current −0.2 % | 0.0 % |
| idle | 42 g, 16 W | +18 % | −12 % |

**`quad450_jetson`**: MN2212 KV780 + T9545 at 14.8 V. Thrust and power fit within 1 %.
But T-Motor's table is internally inconsistent. Its rpm column would need ~3× the
datasheet winding resistance, and with the same prop its KV920 and KV780 rows imply
thrust coefficients 70 % apart. We fitted thrust and power and **ignored the rpm**. So in
the sim this motor spins ~35 % faster than the table says (10,000 vs 7,350 rpm at full
throttle). The fitted `Ct 0.080` / `Cp 0.028` are "effective" values: they give the right
thrust per watt (figure of merit 0.63, plausible), not the right rpm. Manufacturer tables
are often like this, which is why the 5" bench data are preferred. Because the rpm is too
high, the advance ratio is too low, so climb, descent and vortex-ring effects are probably
underestimated for this profile.

**`esp32_mini`**: Crazyflie motors and props, fitted `Ct 0.173`, `Cp 0.134`,
`R 1.24 Ω`, `loss_k 0.022`. Near this drone's hover point (8–9 g per motor, 60–70 % PWM)
the error is −4…0 %. Away from it the error bows: −17 % at 30 % PWM, +18 % at 94 %.
Tiny props lose efficiency at low rpm (low Reynolds number), and constant coefficients
cannot follow that.

The calibration also showed that the old micro profile (41 g) was too heavy for 7x16
motors: thrust-to-weight 1.46 and under a minute of hover. It now weighs 34 g, which is
Crazyflie-with-decks class.

## 3. Air through the rotor (climb, descent, forward flight)

When air flows through the disc from above (climbing, or the axial component of the
airflow in forward flight), the blades see less angle of attack and thrust falls. A fit to
the UIUC data of four 5" props (61 points) with `x = J / J0`, `J0 = 0.93 · pitch/diameter`:

```
Ct = Ct0 · (1 − 0.19 x − 0.81 x²)      Cp = Cp0 · (1 − 0.76 x²)
```

Error relative to the static value: rms 6.9 % for Ct (worst 17 %) and 8.3 % for Cp.
Ignoring inflow would be 43 % rms. Descending (x < 0) is extrapolated: thrust rises
slightly, capped at +9.5 %.

**Vortex ring state.** Descending straight down at about the hover induced velocity
(`v_h = sqrt(T / 2ρA)`, ~7 m/s for the 5", ~4 m/s for the micro) puts a rotor in its own
wake. Thrust drops by up to 30 % and flickers ±15 % per rotor, which shows up as wobble.
Horizontal speed clears it. This part follows helicopter literature qualitatively and is
**not fitted to multirotor data**. Normal landings (0.4–0.6 m/s) are far below it.

Coefficients are quoted for 25 °C air (the bench conditions and the default `--temp`).
Thrust, torque and drag scale with air density: cold air is denser (+18 % at −20 °C).

**Not modelled:** translational lift, the extra efficiency of edgewise flow at 5–10 m/s.
The model is therefore slightly pessimistic about fast forward flight, most for big,
slow props like the 450's.

## 4. Battery

```
V = OCV(SoC) − I · R0(SoC, T) − V_rc        dV_rc/dt = (I · R1 − V_rc) / 20 s,  R1 = 0.5 R0
R0(SoC, T) = R_charger · (1 + low²) · exp(2500 · (1/T − 1/298 K)),  low = max(0, 0.25 − SoC)/0.25
```

- `R0` is the instant sag, which is what a charger's "IR" reading measures. `R1` and `V_rc`
  are the slower sag under sustained load that recovers when the load drops.
- Resistance doubles towards empty and is ~2.2× at 0 °C. A cold pack sags more until its
  own I²R warms it.
- The pack heats with I²R and cools to the air (better in flight). Warnings at 60 and 75 °C.
- A cold pack gives less of its charge: 85 % at 0 °C and 70 % at −20 °C of the pack's own
  temperature (typical LiPo datasheet curves). In flight the pack warms itself, so the
  loss is smaller than the air temperature suggests.
- Past empty, the voltage collapses (over-discharge) instead of holding 3.3 V.
- `drone-sim info` integrates a full hover flight with this model. It stops at 20 %
  charge, or when a cell sags below 3.3 V under load, whichever comes first.

These are typical LiPo values, **not fitted to one specific pack**. The biggest
real-world error is usually the pack itself: capacity 5–10 % under the label, and
resistance doubling over its life. Measure your pack's IR with the charger and put it in
`internal_resistance_mohm`. **Not modelled:** ageing (capacity fade, rising resistance)
and the pack's state of health.

## 5. Motor and ESC heating

One lumped thermal node per motor and per ESC channel:

- **Motor heat:** copper loss `I² · 0.75 R` + iron loss `I0 · back-EMF` + half of the
  partial-throttle loss.
- **ESC heat:** `I² · 0.25 R` + the other half of the partial-throttle loss.
- **Calibration:** at the rated current at full rpm, a motor settles 75 K above ambient
  and an ESC 70 K above. The rating comes from `motor: max_current_a` and `esc: current_a`,
  or is estimated from motor mass and resistance.
- **Cooling:** proportional to prop-wash speed^0.6. A drone idling on the ground cools
  badly.
- **Failures:** a motor burns out at 180 °C and an ESC fails at 130 °C. That motor stops
  and the flight controller reports it. Warnings come earlier.

This answers "is this combination safe", e.g. an oversized prop on a small motor, or a
long full-throttle climb. Expect **±20 K**; it is not a CFD result. Copper resistance
rising with temperature is not fed back into the motor model.

## How to calibrate your own parts

1. Find a bench test of your motor + prop + voltage (MiniQuadTestBench, a review, or
   your own thrust stand), or measure with a scale and a power meter.
2. Set `kv` from the motor's measured rpm at a known voltage, and `resistance_mohm` from
   the full-throttle point: `R = (V − rpm/kv) / I`.
3. Fit `ct`, `cp` and `esc: loss_k` to the points around your hover thrust. The test file
   shows how to compare model and data. The sharpest check is power at your hover thrust.
4. Measure the pack's IR with your charger.

Logs from the real drone are the next step (planned): they calibrate the whole system,
including the parts that no bench sees.
