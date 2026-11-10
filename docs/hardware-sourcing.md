# Buying the hardware: Tashkent, and what to order

[Русская версия](hardware-sourcing.ru.md)

Checked on 9 November 2026 in three places: electron.uz (a shop, with stock shown),
uzum.uz (a marketplace) and OLX (classified ads). Prices are in sum; 12 700 sum ≈ 1 USD.
Stock changes week to week, so check before you go. A ✓ in the table means the listing
was checked twice, once by the research agent and once by me.

## What each build needs, and where it comes from

### The micro (`drones/esp32_mini.yaml`): most of it has to be ordered

| Part | In the profile | In Tashkent | Order |
|---|---|---|---|
| Motors and props | 7×16 coreless, 45 mm props | **none** (no 716/720/8520 coreless, no 45–65 mm props) | 8520 coreless ×4 with 65 mm props, about $4–8 a set ([E]: 8520 lifts more than the 716 in the profile and is a little heavier) |
| Battery | 1S LiPo, 8 g | only pouch cells with no discharge rating (502535, 702035: 15 000–33 000); one OLX lot "for tinywhoop" 720 mAh, 90 000 | 1S 300 mAh drone packs (BetaFPV BT2.0, 8 for about €28) and a 1S charger |
| Flow sensor | PMW3901 | **none in any shop** | MicoAir MTF-01 (flow + ToF up to 8 m, $22.90) or PMW3901 / PAA5100 boards ($21–25) |
| Rangefinder | VL53L1X (4 m) | VL53L0X modules, 20 000–60 000 ✓; TOF400F (4–400 cm, I²C/Modbus), 150 000, in stock at the 10 November check: by its range and name a VL53L1X module, confirm the chip on the board | Pololu VL53L1X $22.95, or MTF-01 above |
| Board | ESP32-S3 + IMU | ESP32-S3 SuperMini 81 000 on uzum ✓, 70 000 on OLX; ESP32 DevKit 68 000 ✓ | — |
| IMU | on the board | MPU9250 25 000 ✓ (MPU-6050 and MPU-6500 out of stock ✓) | ICM-42688-P / BMI270 if wanted |
| Barometer | — | BMP280 10 000 | — |
| Camera to the PC | OV2640 | ESP32-CAM 125 000–187 000 on uzum; out of stock at electron.uz ✓ | XIAO ESP32S3 Sense $18.90 (camera + S3 on one thumb-sized board) |

**The micro cannot be built from what is sold here.** The motors, props, batteries and flow
sensor have to be ordered. One order of about $50–80 covers them and stays under the
duty-free limit (below). Everything else can be bought locally.

The sim checked the local rangefinder in place of the profile's: see
[dock.md](dock.md), "VL53L0X (local)".

### The 3S build (`builds/local_a2212_3s.yaml`): local, apart from the flow sensor

| Part | In Tashkent |
|---|---|
| Motors | A2212 1000/1400 KV, 85 000 each (electron.uz); a kit on uzum: A2212 + ESC 30A + props, 220 000 |
| ESCs | 30 A, 70 000; 20 A, 65 000 |
| Props | 8045, 15 000 a pair (1045 not confirmed) |
| Battery | 3S 1500 mAh 100C XT60, 250 000; 2S 2600 mAh, 275 000 |
| Charger | IMAX B6 out of stock at electron.uz; HTRC T240 1 750 000; OLX balance chargers from 250 000 |
| Flight controller | ESP32 DevKit 68 000; ready FCs: EMAX F3 Femto 400 000, Mamba F722 2 820 000 ✓ |
| GPS | u-blox NEO-6M, 50 000 |
| Flow sensor | **none**: order an MTF-01 |

The hardware matrix found that **near the ground, optical flow beats GPS** for this build
([hardware-matrix.md](hardware-matrix.md)). So the one part to order is the flow sensor.

### The dock

| Part | In Tashkent |
|---|---|
| Charger on the drone | TP4056 boards, 5 000 (USB-C) |
| Step-down for the dock supply | MP1584EN 10 000, mini 3 A 10 000 |
| Magnets (to hold the board) | neodymium, 2 000–5 000 |
| Copper tape, Schottky diodes, polyfuse | not checked: hardware and radio-parts markets, or the same order |
| Sprung feet | 0.3 mm brass (or steel) wire, solder for the domes: not checked, a radio-parts market ([dock.md](dock.md)) |
| Pogo pins | none found (a 34 g drone cannot press them anyway: [dock.md](dock.md)) |

### The toy-donor build: motors, props, battery and frame from a toy drone

Checked on 10 November 2026 (once, not twice). The motors, props and packs the micro needs
are not sold as parts, but they are inside the toy drones that are: OLX and uzum list toy
drones from 95 000 to 250 000. Buy one, keep its motors, props, battery and frame, and
replace its board with the ESP32-S3: the toy's own board is closed and cannot be
programmed ([hardware.md](hardware.md)).

| Part | From | Price |
|---|---|---|
| Motors, props, frame | the toy drone | 95 000–250 000 for the whole toy |
| Spare props | uzum, 55 mm, 4 pcs | 28 320 |
| Spare packs | uzum, E88-type packs: 500 mAh / 1800 mAh | 28 900 / 89 000 |
| Motor switches | electron.uz: AO3400 MOSFET 2 000 each, 1N5819 diode 525 each | ~10 000 for four |
| Board, IMU, rangefinder | ESP32-S3 SuperMini 81 000, MPU9250 25 000, TOF400F 150 000 (above) | |

[E] Toy drones of this size usually have 7×16 to 8×20 coreless motors; open one (or ask the
seller) before buying. Weigh the motors, measure the props, and read the pack's label: the
simulator's constructor (`drone-sim build`, [constructor.md](constructor.md)) then says
whether it will fly. The toy's packs often have no discharge rating; the constructor warns
when a pack sags too much.

Per channel, the AO3400 switches the motor's low side from a 3.3 V pin; the 1N5819 across
the motor takes the turn-off spike. That replaces the IRF520 modules sold here, which do
not turn on fully at 3.3 V.

### The pilot's radio: FlySky FS-i6

| Item | Where | Price |
|---|---|---|
| FlySky FS-i6 + FS-iA6B receiver (iBUS) | electron.uz; stock not shown on the page | 850 000 |
| FS-i6 + FS-iA6 | uzum (RoboDo), out of stock | 1 092 000 |
| Gamepad (to practise in the simulator) | uzum | 89 900 |

The FS-i6 has no USB port, so it cannot fly the simulator by itself. The ESP32-S3 dongle
([firmware/ibus_usb_dongle](../firmware/ibus_usb_dongle/README.md)) turns its receiver's
iBUS output into a USB joystick: the same transmitter, receiver and sticks you will fly
the drone with. **Set the failsafe in the FS-i6 before flying anything** (throttle to
-100 %): without it the FS-iA6B keeps sending the last sticks when the signal is lost,
and the drone flies on (`drone-sim fly --rc-receiver hold` shows what that looks like).

### Optical flow without a flow sensor

No flow sensor is sold here. What can stand in, from the parts that are:

- **The downward camera.** An OV2640 (on an ESP32-CAM or an S3 camera board) looking down
  and the flow computed from its frames, as a flow sensor does inside. [E] An ESP32-S3
  manages block matching on small (e.g. 64×64) greyscale frames at a few tens of frames
  per second; it needs texture and light, as a real flow sensor does. Not modelled yet:
  the simulator's flow sensor is the PMW3901 type.
- **A PC mouse sensor.** [E] Old optical mice (ADNS-3080 class) were used as flow sensors
  with a lens in front of them; modern mouse sensors are made to see 1–2 mm away and need
  a lens to focus far, and their interface is often undocumented. An experiment, not a
  plan.
- **No flow, by design.** Fly in ANGLE or ALT_HOLD (the rangefinder holds the height); the
  drone does not hold its position, the pilot does. The docking mission needs the flow
  (or GPS outdoors), so it waits for the ordered sensor.

## Not sold here at all

- Coreless motors and micro props as parts (they come inside toy drones: below).
- Rated 1S drone packs (toy-drone packs are sold: below).
- Optical flow sensors of any kind.
- F450-class frames.
- ICM-42688-P, BMI270, BMP388/390.
- Raspberry Pi Zero 2 W (only the older Zero / Zero W, 350 000–499 000).
- XIAO ESP32S3 Sense, ESP32-S3-EYE, ESP32-P4 boards.
- Wide-angle OV2640 lenses.
- Pogo pins.

## The popular global options, for reference

| Item | Price | Why |
|---|---|---|
| XIAO ESP32S3 Sense | $18.90 (Seeed) | camera + S3 + microSD on one thumb-sized board |
| Raspberry Pi Zero 2 W | $15 | the matrix's Linux board |
| MicoAir MTF-01 | $22.90 | optical flow + 8 m ToF on one board |
| Pimoroni PMW3901 / PAA5100 | ~$21–25 | the flow sensor the Crazyflie uses |
| Pololu VL53L1X | $22.95 | the profile's rangefinder |
| 8520 coreless + 65 mm props | $4–8 a set | the usual brushed-micro motors |
| BetaFPV 1S 300 mAh (8 pcs) | ~€28 | rated 1S packs |
| Crazyflie 2.1+ | $240 | a ready reference drone, if you want one that works first time |
| Crazyflie Flow deck v2 | ~$63 | flow + ToF for it |

## Customs

Goods sent to a person by post or courier are duty-free up to **$200 a month** (since
1 May 2025; reported by anhor.uz from the Customs Committee ✓). Above that, the single
customs payment is reported as 30 % (at least $3/kg), dropping to 20 % (at least $2/kg)
from 1 January 2027. That rate comes from gazeta.uz, read by the agent; I did not
re-check it. AliExpress ships to Uzbekistan and takes Uzcard / Humo. Delivery is quoted
from ~14 days (AliExpress's own claim) to 25–60 days (blogs).

## Sources

10 November 2026 (once): electron.uz search pages (FS-i6, AO3400, 1N5819, TOF400F); uzum.uz
listings (55 mm props, E88-type packs, FS-i6 + FS-iA6, gamepad); OLX and uzum toy drones.

9 November 2026: electron.uz search pages ("MPU", "VL53", "esp32", "оптический"); uzum.uz product
3102760 (ESP32-S3 SuperMini); OLX listings; anhor.uz (duty-free limit); gazeta.uz, 2 Sep
2026 (customs rate); seeedstudio.com, raspberrypi.com, store.micoair.com, pololu.com,
thepihut.com, robotshop.com, fpv24.com (global prices). Several electron.uz product pages
returned errors, and AliExpress and the Bitcraze store could not be read. Prices for those
are approximate.
