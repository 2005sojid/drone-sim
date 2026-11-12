# Hardware matrix: the least hardware that lands on a dock

[Русская версия](hardware-matrix.ru.md)

> **Measured before the 2026-11-12 audit, being re-run.** Since then the micro's motors
> got their measured lag, the FC a D term, the classic ESP32 its measured (4.8x slower)
> network speed, and a few failsafes changed ([status.md](status.md)). The YOLO rows on
> the classic ESP32 are certainly too good: it no longer lands with YOLO at all
> ([vision.md](vision.md)). How far the other rows move is known only after the re-run.

Which vision computer, detector, camera and position sensor does a home-built drone need to
land on a dock, and in how much wind? `drone-sim matrix` flies every combination 50 times
and counts the misses against dock tolerances of 3, 5, 10, 15 and 25 cm.

```
drone-sim matrix --preset micro,local --runs 50 --out results/matrix.csv   # ~2.5 h on 16 cores
drone-sim matrix --preset sensors --runs 50 --out results/sensors.csv      # validation.md, section 5
drone-sim matrix --preset micro,local --summary --out results/matrix.csv    # the table again, no flying
```

13 500 landings, 270 combinations:

| Factor | Choices |
|---|---|
| Airframe | `esp32_mini` (34 g, 1S, optical flow + ToF, video to the PC); the 400 mm 3S build `builds/local_a2212_3s.yaml` (A2212, ESP32 flight controller, ~780 g) |
| Vision runs on | the PC (video over Wi-Fi), ESP32, ESP32-S3, ESP32-P4, Pi Zero 2 W: with its mass, power and speed ([validation.md](validation.md), section 2) |
| Detector | ArUco (50 cm marker), classical threshold, YOLO-pico ([vision.md](vision.md)) |
| Down camera | OV2640 stock lens (66°), or a wide lens (110°, +1 g) |
| Position (3S only) | GPS (+10 g), or optical flow + ToF (+2 g) |
| Wind at 10 m | 0, 3, 5 m/s; gusts 25 % of it (~1.4x stronger than the Dryden model); direction from the seed |

Each combination flies the same 50 seeds (1000–1049). A combination **meets** a tolerance if
at least 48 of 50 land within it (95 %, and the 95 % Wilson interval's lower end at least
85 %). A run that did not land counts as a miss. With 10 runs this cannot be told:
10 of 10 is consistent with a true ~75 %.

## The answer

| Dock tolerance | Calm | 3 m/s | 5 m/s |
|---|---|---|---|
| **25 cm** (a conductive-tile pad; a 50 cm board with a funnel) | anything with ArUco; most other combinations too | **wide camera + ArUco**, any computer; the 3S build needs **flow** (GPS: 44–48 of 50, only the P4 and Pi Zero reach 48) | micro: wide + ArUco with video to the PC or on an S3 (48 of 50; ESP32, P4, Pi Zero 47). 3S: wide + ArUco + flow, any computer (49–50) |
| **15 cm** | **ArUco** on any computer (on a classic ESP32 with the wide lens); the 3S build needs **flow** | none (best 44 of 50) | none (best 40 of 50) |
| **10 cm** | none: best 45 of 50 (micro); on the 3S one combination reaches 49, the rest at most 46 | none (best 25 of 50) | none |
| **5 cm, 3 cm** | none: at best 19–23 of 50 within 5 cm, 10–11 within 3 cm | none | none |

**The least hardware**, by what the dock forgives:

* **≥ 25 cm**: the micro as it is (video to the PC, no board on it), with a 110° lens and
  an ArUco marker. In calm air even the stock lens and a classical detector do. For the 3S
  build: the cheapest vision board (a classic ESP32 with ArUco), a 110° lens, and optical
  flow + ToF rather than GPS.
* **15 cm, calm air only**: the same. ESP32-S3 / P4 / Pi Zero do not land closer with
  ArUco; they matter only for a neural detector (below).
* **≤ 10 cm**: no hardware in this list. The limit is the landing itself, not the
  computer: the camera loses the pad in the last ~0.7 m and the drone descends blind
  ([precision-landing.md](precision-landing.md), lesson 8), and wind adds 5–10 cm there.
  What would help: a marker the camera can see down to the ground (a small one nested in
  the big one), a dock that centres the drone mechanically (a cone or pushers), a faster
  velocity loop. That is the next thing to simulate, not a bigger board.

A dock with fixed charging contacts that must meet within a few centimetres needs
mechanical centring, whatever the drone carries.

**Simulated since:** a small marker at the landing point beside the big one, plus contacts that do not need
the drone to land within a few centimetres. Copper strips the drone lands turned 30° to
charge wherever it lands within ±10 cm, so the 3–7 cm the micro achieves is enough
([dock.md](dock.md)). Mechanical centring (a funnel) turned out worse for the micro: its
props sit too low for walls high enough to centre it.

## What each choice is worth

Averaged over the other factors (share of runs within 15 cm in calm air / within 25 cm at
3 m/s and at 5 m/s):

| Choice | Micro | 3S build |
|---|---|---|
| ArUco | 98 % / 93 % / 85 % | 88 % / 88 % / 76 % |
| classical threshold | 90 % / 78 % / 53 % | 77 % / 72 % / 51 % |
| YOLO-pico | 78 % / 79 % / 51 % | 68 % / 69 % / 49 % |
| stock camera (66°) | 83 % / 74 % / 47 % | 74 % / 66 % / 41 % |
| **wide camera (110°)** | 95 % / 93 % / 79 % | 82 % / 87 % / 76 % |
| GPS | — | 63 % / 71 % / 54 % |
| **optical flow + ToF** | (profile) | 93 % / 82 % / 63 % |

* **The wide lens is the cheapest real gain.** In wind the drone tilts, and a 66° camera
  loses the pad; 110° keeps it. At 5 m/s with ArUco, within 25 cm: the micro 47–48 of 50
  instead of 35–40; the 3S build 42–50 instead of 23–34.
* **In wind, the detector matters more than the computer.** ArUco gives a pose from one
  marker; the classical detector and YOLO give a box, and its centre wanders. (In calm air
  the two matter about as much: 78–98 % across detectors, 73–95 % across computers on the micro.)
* **The computer barely matters for ArUco**: in calm air the micro lands 47–50 of 50
  within 15 cm on every computer. It matters for YOLO: on a classic ESP32 (no ESP-DL,
  ~7x slower than the S3) YOLO-pico lands only 42 % within 15 cm in calm air; on the S3,
  P4 and Pi Zero 78–89 %, on the PC 94 % (means over the two cameras; with the stock
  camera the S3 gets 60 %).
* **Flow beats GPS close to the ground** on the 3S build: in calm air, with ArUco, 48–50
  of 50 within 15 cm with flow, 34–42 with GPS (over all detectors: 23–50 vs 10–42). GPS
  velocity keeps its ~6 cm/s error; flow gets better near the ground. The 3S build's flow
  uses the default 0.02 + 0.03 m/s per metre of height (0.037 m/s at 0.55 m, a little worse
  than the ~0.03 measured over carpet). But flow needs texture under it and shade (next
  section).
* **Weight**: a vision board costs the micro 5–11 g of 34 (thrust-to-weight 2.1 → 1.5–1.8),
  and that did not cost accuracy here. On the 3S build every option is within 15 g of 780.

## How far to trust it

* **Optical flow holds only over texture, ToF only out of strong light.** Over a textured
  floor the profiles' flow is a little worse than measured (with the measured noise the
  micro lands 100 % within 15 cm with ArUco in calm air). Over a plain floor or in strong
  light the micro fails almost every landing ([validation.md](validation.md), section 5).
  Every "flow" result above assumes a textured surface and indoor-like light: put a
  patterned mat around the dock.
* **Outdoors, expect worse.** A published AprilTag landing on a charging pad was 3x worse
  outdoors than in its own simulator ([validation.md](validation.md), section 7).
* **The one 10 cm result** (3S, PC, YOLO-pico, wide camera, flow: 49 of 50) sits among
  wide-camera + flow combinations at 14–46 of 50: probably luck of the seeds, not a recipe.
* **Repeatability**: ArUco and classical combinations repeat landing by landing. YOLO ones
  repeat as statistics only (MuJoCo's render is not always bit-exact; see
  `missions/matrix.py`): two runs of the same 50 seeds gave the same shares.
* **The 3S build's flight time** is optimistic (validation.md, section 1); it does not
  change a 20-second landing.

The CSVs are not in git (`results/` is ignored): rerun the commands above to get them.
