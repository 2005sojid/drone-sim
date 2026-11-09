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
| Rangefinder | VL53L1X (4 m) | VL53L0X modules, 20 000–60 000 ✓ (one listing says "L0/1X", which one it is was not confirmed) | Pololu VL53L1X $22.95, or MTF-01 above |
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

## Not sold here at all

- Coreless motors and micro props.
- Rated 1S drone packs.
- Optical flow sensors of any kind.
- A confirmed VL53L1X.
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

electron.uz search pages ("MPU", "VL53", "esp32", "оптический"); uzum.uz product
3102760 (ESP32-S3 SuperMini); OLX listings; anhor.uz (duty-free limit); gazeta.uz, 2 Sep
2026 (customs rate); seeedstudio.com, raspberrypi.com, store.micoair.com, pololu.com,
thepihut.com, robotshop.com, fpv24.com (global prices). Several electron.uz product pages
returned errors, and AliExpress and the Bitcraze store could not be read. Prices for those
are approximate.
