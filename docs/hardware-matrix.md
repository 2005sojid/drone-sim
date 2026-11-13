# Hardware matrix: the least hardware that lands on a dock

[Русская версия](hardware-matrix.ru.md)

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

<sub>Measured 2026-11-13, after the 2026-11-12 audit (the micro's measured 72 ms motors,
the FC's D term, the classic ESP32 at its measured neural-network speed, failsafes, the 30C cap
on battery labels; [status.md](status.md)). How it compares with the run before the audit:
[last section](#against-the-run-before-the-audit).</sub>

## The answer

| Dock tolerance | Calm | 3 m/s | 5 m/s |
|---|---|---|---|
| **25 cm** (a conductive-tile pad; a 50 cm board with a funnel) | anything except YOLO on a classic ESP32 (it never lands, below); on the 3S build with GPS 13 combinations fall short (42–47 of 50), mostly the classical detector and YOLO | **wide camera + ArUco**, any computer (micro 49–50 of 50); the 3S build needs **flow** (GPS: 44–48, only the P4 and Pi Zero reach 48) | wide + ArUco: the micro 46–50 of 50 depending on the computer (ESP32, P4, Pi Zero reach 48; the PC and S3 46: the line runs through the scatter); 3S with flow, any computer (49–50) |
| **15 cm** | **wide camera + ArUco** on any computer (micro 48–50); the stock lens 46–49; the 3S build needs **flow** (with GPS 25–47) | none (best 47 of 50) | none (best 43 of 50) |
| **10 cm** | micro: none (best 47 of 50). 3S with wide + ArUco + flow: on the P4, Pi Zero and PC (49–50), the S3 and ESP32 45 and 42: borderline (below) | none (best 32 of 50) | none (best 30) |
| **5 cm, 3 cm** | none: at best 26–28 of 50 within 5 cm, 15 within 3 cm | none | none |

**The least hardware**, by what the dock forgives:

* **≥ 25 cm**: the micro as it is (video to the PC, no board on it), with a 110° lens and
  an ArUco marker, up to 3 m/s (at 5 m/s it lands 46 of 50: just under the line). In calm air even the stock lens and a classical detector do. For the 3S
  build: the cheapest vision board (a classic ESP32 with ArUco), a 110° lens, and optical
  flow + ToF rather than GPS.
* **15 cm, calm air only**: the same. ESP32-S3 / P4 / Pi Zero do not land much closer with
  ArUco (median 5–6 cm on every computer; the P4 and Pi Zero have a slightly tighter tail:
  47 of 50 within 10 cm on the micro, the others 41–45); they matter for a neural detector
  (below). A classic ESP32 cannot run one.
* **≤ 10 cm**: nothing on the micro. On the 3S build in calm air, wide + ArUco + flow
  reaches it on three computers of five, the other two 42–45 of 50: a line this close is
  not something to build a dock on. The limit is mostly the landing itself, not the computer: the
  camera loses the pad in the last ~0.7 m and the drone descends blind
  ([precision-landing.md](precision-landing.md), lesson 8), and wind adds 5–10 cm there.
  What would help: a marker the camera can see down to the ground (a small one nested in
  the big one), a dock that centres the drone mechanically (a cone or pushers), a faster
  velocity loop.

A dock with fixed charging contacts that must meet within a few centimetres needs
mechanical centring, whatever the drone carries.

**Simulated since:** a small marker at the landing point beside the big one, plus contacts that do not need
the drone to land within a few centimetres. Copper strips the drone lands turned 30° to
charge wherever it lands within ±10 cm, so the 3–7 cm the micro achieves is enough
([dock.md](dock.md)). Mechanical centring (a funnel) turned out worse for the micro: its
props sit too low for walls high enough to centre it.

## What each choice is worth

Averaged over the other factors (share of runs within 15 cm in calm air / within 25 cm at
3 m/s and at 5 m/s). YOLO on a classic ESP32 is left out of every row: it never lands, and
would drag down whatever lens or sensor it was flown with.

| Choice | Micro | 3S build |
|---|---|---|
| ArUco | 97 % / 94 % / 87 % | 87 % / 89 % / 84 % |
| classical threshold | 91 % / 79 % / 57 % | 80 % / 78 % / 54 % |
| YOLO-pico (S3, P4, Pi Zero, PC) | 87 % / 81 % / 61 % | 76 % / 76 % / 50 % |
| stock camera (66°) | 86 % / 77 % / 55 % | 76 % / 73 % / 51 % |
| **wide camera (110°)** | 98 % / 92 % / 83 % | 87 % / 90 % / 75 % |
| GPS | — | 67 % / 73 % / 56 % |
| **optical flow + ToF** | (profile) | 96 % / 90 % / 70 % |

* **The wide lens is the cheapest real gain.** In wind the drone tilts, and a 66° camera
  loses the pad; 110° keeps it. At 5 m/s with ArUco, within 25 cm: the micro 46–50 of 50
  instead of 36–43; the 3S build 43–50 instead of 28–43.
* **In wind, the detector matters more than the computer.** ArUco gives a pose from one
  marker; the classical detector and YOLO give a box, and its centre wanders. (In calm air
  on the micro the detector moves the share within 15 cm between 87 and 97 %, the computer,
  with ArUco or the classical detector, between 92 and 96 %.)
* **The computer barely matters for ArUco**: in calm air the micro lands 46–50 of 50
  within 15 cm on every computer. **For YOLO it decides**: on a classic ESP32 (no ESP-DL,
  TFLM at its measured speed: 7 s a frame) YOLO-pico **never lands, 0 of 900** over both
  drones. It gets a detection 2–5 times a minute, each 7 s old, and loses the pad before the next
  one: 61 % were still searching at the 150 s limit, 30 % touched down 1–10 m off the pad,
  and 80 of the 900 flew into a tree while searching (the missions do not see obstacles).
  *Since 2026-11-13 the landing refuses this combination before take-off (one result in
  7 s, it needs one every 0.5 s), and the search stays within 5.5 m of the hint, so these
  cells now end as an error instead of a flight: the numbers here are from before.* On the S3, P4 and Pi Zero
  YOLO-pico lands the micro 82–89 % within 15 cm in calm air, on the PC 89 % (means over
  the two cameras; with the stock camera the S3 gets 72 %); the 3S build 71–77 %, on the
  PC 80 %.
* **Flow beats GPS close to the ground** on the 3S build: in calm air, with ArUco, 48–50
  of 50 within 15 cm with flow, 25–47 with GPS (over all detectors, YOLO on the classic ESP32 aside: 41–50 vs 23–47). GPS
  velocity keeps its ~6 cm/s error; flow gets better near the ground. The 3S build's flow
  uses the default 0.02 + 0.03 m/s per metre of height (0.037 m/s at 0.55 m, a little worse
  than the ~0.03 measured over carpet). But flow needs texture under it and shade (next
  section).
* **Weight**: a vision board costs the micro 5–11 g of 34 (thrust-to-weight 2.1 → 1.5–1.8),
  and that did not cost accuracy here. On the 3S build every option is within 15 g of 780
  (thrust-to-weight 2.7: its "100C" pack is modelled as the 30C a real one delivers).

## How far to trust it

* **Optical flow holds only over texture, ToF only out of strong light.** Over a plain
  floor or in strong light the micro fails almost every landing
  ([validation.md](validation.md), section 5). Every "flow" result above assumes a textured
  surface and indoor-like light: put a patterned mat around the dock.
* **Outdoors, expect worse.** A published AprilTag landing on a charging pad was 3x worse
  outdoors than in its own simulator ([validation.md](validation.md), section 7).
* **The 10 cm results** (3S, wide + ArUco + flow: 49–50 of 50 on three computers) sit beside
  the same hardware at 42 and 45 on the other two, and the same five gave 36–41 before the
  audit. Plan for 15 cm.
* **One room says little, and so does one cell.** The 50 seeds are shared by every cell, so
  neighbouring cells are not independent, and a whole flight is chaotic: a small change
  anywhere flips some landings each way ([dock.md](dock.md)). Read differences of a few
  landings out of 50 as noise.
* **Repeatability**: ArUco and classical combinations repeat landing by landing. YOLO ones
  repeat as statistics only (MuJoCo's render is not always bit-exact; see
  `missions/matrix.py`).
* **The 3S build's flight time** is optimistic (validation.md, section 1); it does not
  change a 20-second landing.

## Against the run before the audit

The same 13 500 landings flown before the 2026-11-12 audit:

* **YOLO on a classic ESP32**: 886 of 900 landed before (within 15 cm in calm air: 42 % on
  the micro), 0 now. The old run had the board's neural-network speed 4.8x too fast
  ([vision.md](vision.md)).
* **Everything else** moved by at most 10 points on any average in the table above, mostly
  up in wind (19 of 24; the 3S build with ArUco at 5 m/s: 77 → 84 % within 25 cm); which
  audit change did it was not separated. The recommendations did not change: the wide lens,
  ArUco, flow on the 3S build; nothing reliable at 10 cm on the micro.
* Single cells moved more, in both directions, as chaotic flights do: −9 to +12 of 50 on
  the measures above, up to +16 within 5 cm. Many combinations sit right at the line of 48
  of 50, so which of them "meet" a tolerance changed in 32 places: the 3S build's 10 cm in
  calm air (wide + ArUco + flow on the PC, P4, Pi Zero: 38–41 → 49–50), and the micro at
  5 m/s within 25 cm, which met on the PC and S3 before (48) and on the ESP32, P4 and Pi
  Zero now (the PC and S3 at 46).

The CSVs are not in git (`results/` is ignored): rerun the commands above to get them.
