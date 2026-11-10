# FS-iA6B → USB joystick (ESP32-S3)

[Русская версия](README.ru.md)

The FlySky FS-i6 has no USB port. This dongle lets it fly the simulator anyway: the
transmitter talks to its own FS-iA6B receiver, as it would on the drone, and an ESP32-S3
turns the receiver's iBUS output into a USB joystick (8 axes, channels 1–8).

**Not tested on hardware yet.** The iBUS decoding is the same as
[`src/drone_sim/input/ibus.py`](../../src/drone_sim/input/ibus.py), which is tested against
the format Betaflight reads (32-byte frames at 115200 baud, a checksum of 0xFFFF minus the
byte sum, a new frame after a 500 µs pause). The USB side follows the ESP32 Arduino core's
own HID gamepad, with 16-bit axes instead of 8-bit.

## Parts

- ESP32-S3 board with native USB (SuperMini, 81 000 on uzum; a DevKitC-1 works too).
- The FS-i6's FS-iA6B receiver, bound to the transmitter.
- Three wires; two resistors (1 kΩ and 2 kΩ) if the iBUS signal is above 3.3 V.

## Wiring

| FS-iA6B | ESP32-S3 |
|---|---|
| iBUS servo port, `+` | `5V` |
| iBUS servo port, `−` | `GND` |
| iBUS servo port, signal | `GPIO4` (through the divider, if needed) |

Measure the signal pin against `−` with a multimeter while the receiver is powered and
bound: the idle level is the high level. The ESP32-S3 is not 5 V tolerant; if it reads
more than 3.3 V, put 1 kΩ in series and 2 kΩ from `GPIO4` to `GND`.

## Flashing

Arduino IDE with the ESP32 core (2.0.x or 3.x). Board: "ESP32S3 Dev Module" (or yours).
Tools → USB Mode: **USB-OTG (TinyUSB)**; USB CDC On Boot: Disabled. Open
`ibus_usb_dongle.ino`, upload. Once it runs, the board shows up in Windows as a game
controller ("joy.cpl" lists it). The LED is on while frames arrive and blinks when they
stop.

## The transmitter

1. FS-i6 → Setup → Aux. channels: Channel 5 = SwA, Channel 6 = SwC.
2. Setup → Failsafe: CH3 (throttle) to -100 %, the others off. Without it the receiver
   repeats the last sticks when the signal is gone (a fly-away on the real drone).
3. `drone-sim joystick`: move every stick and switch, check the axes move the right way.
4. `drone-sim fly --input rc --rc-map configs/rc_fsi6_dongle.yaml --no-rc-link`.

`--no-rc-link`: the real radio is in the chain now, with its real delay and failsafe; the
simulated one would come on top of it.

When frames stop for 100 ms the dongle reports what a receiver with failsafe set would:
sticks centred, throttle at the bottom, the switches where they were.
