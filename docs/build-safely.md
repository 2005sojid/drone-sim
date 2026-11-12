# Building it safely

[Русская версия](build-safely.ru.md)

The constructor (`drone-sim build`) checks that the parts *can* work together: currents,
heat, voltages, pins, connectors. It cannot see a solder bridge, a reversed battery lead or
a prop on the wrong motor. This page is the short list of habits that keep a first build
from burning, cutting or flying away. The report's "Before the first power-up" block is
the same list, cut to your build.

## 1. Before anything is powered

- **Props off.** They stay off until the motor directions, the ESC calibration and the
  failsafe have all been checked (steps 3 and 4). Most first-build injuries happen at a
  bench, with a drone that "only spun up for a second".
- **Look for shorts.** A multimeter in continuity mode between the battery + and −
  pads: it must not beep. Then between 3.3 V and GND on the board.
- **Check the pin map** the report printed against your wiring. Motors on a strapping pin
  (GPIO 0, 2, 12, 15 on a classic ESP32) can stop the board from booting, or spin a motor
  at boot. The battery voltage goes to an ADC1 pin through the divider the report lists:
  ADC2 does not work while Wi-Fi is on.
- **Polarity.** Red to +, at every connector, before it is plugged in. A reversed 1S pack
  kills an ESP32 board in a moment. A reversed 3S/4S pack kills the ESCs.

## 2. The first power-up

- **Through a smoke stopper or a fuse.** That is a bulb or a resettable fuse in series
  with the battery, or a bench supply with its current limit set low (0.5 A is enough to
  boot a board). If something is shorted, the bulb glows instead of the wiring burning.
  Keep a hand on the plug.
- **USB or the battery, never both.** Many boards feed USB's 5 V back into the battery
  rail.
- **One BEC.** With several ESCs that each have a BEC, only one red wire goes to the
  board. Pull the red wire out of the other ESCs' signal plugs (or tape it back).
- **A low-ESR capacitor** across the battery leads at the ESCs (the report gives the size):
  long battery wires ring, and the spikes kill ESCs.

## 3. Motors, ESCs, directions (props still off)

- **Calibrate the ESCs** if they take PWM (old-style). DShot ESCs (BLHeli_S, BLHeli_32,
  AM32) need no calibration.
- **Check each motor's direction** against the layout in your firmware's configurator, at
  low throttle. Swap two motor wires (brushless) or the two leads (brushed) to reverse
  one. Then fit the props the right way round: the leading edge is the thick one.
- **Brushed micro:** the MOSFET gate resistor and the PWM frequency are in the report
  (16–32 kHz; below that the motors whine and run hotter).

## 4. The failsafe (props still off)

Arm, lift the throttle a little, then switch the radio **off**. The motors must stop
(Betaflight) or the drone must go into its landing failsafe (ArduPilot, PX4). If the
motors keep spinning, the receiver is repeating the last sticks. Set its failsafe so the
flight controller can tell. With a FlySky FS-i6 and an FS-iA6B on iBUS, set the throttle
channel's failsafe position below the FC's valid range in the transmitter's failsafe
menu. Then check in the configurator's receiver tab that switching the radio off shows a
failsafe. The simulator shows what happens otherwise: a receiver with no failsafe set
keeps the drone flying on the last sticks (`drone-sim fly --rc-receiver hold`).

## 5. The LiPo

- Charge on a **balance charger** at **1C or less** (a 1000 mAh pack: 1 A), in a LiPo bag
  on a non-flammable surface, and **never unattended**.
- A 1S micro charged from a TP4056 board: use the version with the DW01 protection chip,
  and set its current with R_PROG as the report says. The default 1 A is 3C for a
  300 mAh pack.
- **Land at 3.5 V per cell under load.** The simulator's FC warns there and lands on its own
  at 3.3 V (ArduPilot's battery failsafe). Never run a pack below 3.0 V per cell at rest.
- **Store at 3.8 V per cell** (the charger's storage mode) if it will sit for more than a
  few days.
- A **puffed, dented or punctured** pack is retired. Discharge it fully (the charger's
  discharge mode) and take it to battery recycling.
- C-ratings on the label are a sales figure: the constructor counts no more than 30C.

## 6. The bench test: a wattmeter, not a multimeter

The cheapest real check of the constructor's numbers is one motor, one prop, its ESC and
the pack, upside down on a kitchen scale (thrust pushes it down), with the current read at
4–5 throttle steps. Read the current with an **inline RC wattmeter** (100–150 A, about
10 USD), not a multimeter: the multimeter's 10 A range is fused, a 2212 motor with a 1045
prop draws 10–15 A, and its leads drop enough voltage to change the result. A micro's
2–3 A per motor is fine on a multimeter's 10 A range. Enter the measured thrust and power
as `ct` / `cp` in the build file. That removes most of the ±10–25 % the report quotes.

## 7. The first hover

- Practise the arm switch and the throttle-cut in the simulator first (`drone-sim fly`,
  with a gamepad or the FS-i6 dongle).
- Tethered (strings from the frame to weights), or in a net, outdoors or in a big room.
- Nobody in the plane of the props, safety glasses on, the transmitter in your hands with
  a thumb on the arm switch.
- Short hops first: up 30 cm, down, check the motor temperatures with a finger (warm is
  fine, too hot to touch is not).

## What the simulator does not know

Solder joints, a motor screw touching a winding, a bent shaft, ESC desyncs, a loose prop
nut, a cold joint on the battery lead. None of these are in the model. The habits above
are the protection against them.
