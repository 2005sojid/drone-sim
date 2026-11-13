# A charging dock: what to build so the drone charges after landing

[Русская версия](dock.ru.md)

The goal: the drone flies back, lands on a board on the floor, and charges. It is not
enough to land close: a landing 1 cm off with a foot across a gap shorts the supply, and
one 4 cm off with a foot on each polarity charges. So every flight here is judged by
whether it would **charge**, after the drone has settled.

`drone-sim dock` flies one docking. `drone-sim dock --sweep` flies the setups below 50
times each. Each flight gets its own room (furniture, light and floor drawn from the seed),
dock position and heading, and a start ≥ 1.5 m away.

## The recommendation

**Copper strips, with the drone landing turned 30° to them** (`strips_aligned`). For the
micro (`esp32_mini`, feet on a 45.6 mm square):

| | |
|---|---|
| Board | 28 × 44.5 cm, 6 mm plywood or similar, flat to ~0.5 mm |
| Contacts | copper tape strips 39 mm wide with 3 mm gaps (a 42 mm pitch), alternating + and −: six strips 26 cm long (25 × 26 cm in all), the marker's hole cut from the middle two |
| Small marker | ArUco 4×4 id 2, black square 2.8 cm, in a 39 mm hole cut in the copper at the landing point |
| Big marker | ArUco 4×4 id 1, black square 12 cm, beside the contact area (finds the dock from ~0.85 m) |
| Feet | four domed tips (2 mm radius), each **sprung** with ≥ 0.5 mm travel, each to the charger through two diodes |
| Landing | the drone turns to 30° from the strips (any of the four headings 90° apart), aligns on the small marker, commits within 3 cm and 0.1 m/s |

`drone-sim dock --dock strips_aligned` builds it for the micro; `design()` in `dock.py`
redraws it for other feet (the 3S build's: a 72 × 113 cm board, 179 mm strips, a 12 cm small
and a 52 cm big marker).

Geometrically it charges **99 % of landings anywhere within ±10 cm** of the landing point
(Monte-Carlo, heading ±3°). The micro lands within 3 cm (median) and 7 cm (p90), so the dock
forgives about three times the error the drone makes.

## Results

50 flights each, 95 % Wilson intervals, laminate floor unless said. The micro at home,
the 3S build in a yard (its own dock, built by `design()` for its feet).

**A landing that does not charge is flown again.** The drone reads the charger's CHRG pin
(the TP4056 pulls it low while current flows). On the dock with no charge current it
takes off and lands again from where it sits (the dock right under it), up to twice, 60 s
each. Not after a prop strike or a crash. "First" is the first landing alone, "charging"
the end result.

| Setup | First | Charging | 95 % CI | Landings: 1 / 2 / 3 | Offset p50 / p90 | Why the misses |
|---|---|---|---|---|---|---|
| **strips_aligned** (recommended) | 49/50 | **50/50** | 93–100 % | 49 / 1 / 0 | 3.2 / 7.1 cm | |
| strips, any heading | 47/50 | 50/50 | 93–100 % | 47 / 3 / 0 | 3.6 / 6.9 cm | |
| plates | 30/50 | 45/50 | 79–96 % | 30 / 10 / 10 | 2.4 / 6.3 cm | one polarity only ×4, no foot on a contact ×1 |
| funnel | 17/50 | 31/50 | 48–74 % | 18 / 8 / 24 | 2.4 / 11.5 cm | no foot on a contact ×17, crashed ×1, tilted 11° ×1 |
| carpet | 49/50 | 50/50 | 93–100 % | 49 / 1 / 0 | 3.2 / 6.5 cm | |
| plain floor (smooth tiles) | 0/50 | 0/50 | 0–7 % | — | — | crashed ×50 (no texture for the flow sensor: drifts into a wall) |
| fan, 0.5 m/s | 49/50 | 50/50 | 93–100 % | 49 / 1 / 0 | 3.1 / 7.5 cm | |
| fan, 1 m/s | 45/50 | 50/50 | 93–100 % | 45 / 5 / 0 | 4.4 / 7.7 cm | |
| friction 0.3 / 0.5 | 50/50, 49/50 | 50/50, 50/50 | 93–100 % | 50 / 0 / 0, 49 / 1 / 0 | 3.4 / 8.3, 3.2 / 6.9 cm | |
| rigid feet | 32/50 | 50/50 | 93–100 % | 32 / 10 / 8 | 4.3 / 7.6 cm | |
| remembered dock position 0.6 m off | 50/50 | 50/50 | 93–100 % | 50 / 0 / 0 | 3.7 / 8.1 cm | |
| VL53L0X (sold locally) instead of VL53L1X | 49/50 | 50/50 | 93–100 % | 49 / 1 / 0 | 3.2 / 7.1 cm | |
| 3S, grass yard | 48/50 | 50/50 | 93–100 % | 48 / 2 / 0 | 2.5 / 4.6 cm | |
| 3S, grass yard, strips any heading | 49/50 | 50/50 | 93–100 % | 49 / 1 / 0 | 2.3 / 4.9 cm | |
| 3S, grass yard, wind 3 m/s | 44/50 | 50/50 | 93–100 % | 44 / 6 / 0 | 5.0 / 9.2 cm | |
| 3S, paving, sun on the rangefinder | 49/50 | 49/50 | 90–100 % | 50 / 0 / 0 | 3.2 / 5.7 cm | crashed ×1 |

<sub>Measured 2026-11-13 on fresh seeds (3000–3049), with the retry. The offset is the last
landing's. The first-landing column matches the run before the retry (2026-11-12, seeds
0–49) within the noise discussed below: strips_aligned 49, plates 31, funnel 18, rigid
feet 31.</sub>

The retry turns most "landed but not charging" into charging: a second landing is
independent of the first (another offset, another foot on another strip). It helps most
where the geometry is unforgiving (rigid feet 32 → 50, plates 30 → 45); on a funnel it
cannot help much, because a funnel's miss is a foot in no contact at all, and that recurs.
Each extra landing is a short hop from the dock it sits on (60 s at most).

No landing in these 850 runs shorted the supply (a foot across a gap).

**A crash in the run before (seeds 0–49), and how much a difference between runs
means.** There the five crashes outside the plain floor were all seed 27, the same room: with its 72 ms motors the micro
arrives at the hold height (just above the commit height) at the full 0.35 m/s and
overshoots it to 6 cm, where the flow sensor is out of focus; the estimate drifts 0.4 m,
it loses the dock and hits the furniture. Slowing down onto the hold height removed that
crash, but on 50 fresh seeds (100–149) it gave the same 143 charging of 200 over
strips_aligned, plates, funnel and fan 0.5 m/s as without it, no crash either way, and it
broke another room (seed 37 in a draft, which then missed the contacts). Over all 850
flights, 52 went from charging to not and 41 the other way. So a single room says little,
and a difference of ±5 on a row is noise. The slow-down was left out; the overshoot is a
known weakness of the micro's slow motors.

## Why these choices

**Strips, not two plates.** Two plates either side of a slit need the drone square to the
slit with its left feet on one plate and its right feet on the other: it forgives only
±2.1 cm across the slit. Flown: 30 of 50 at the first landing (45 with the retry). Strips repeat, so wherever the drone lands, some
foot is on each polarity.

**Turned 30°.** Square to the strips, both pairs of feet share one phase: when one foot
lands in a gap, its partner does too. In flight they ended in two gaps at once 8 % of the
time (a domed foot slides off a 0.1 mm copper edge into the groove). Turned 30°, each foot
has its own phase, and a 42 mm pitch puts feet on both polarities wherever it lands.
Strips with any heading (`strips`, a 44 mm pitch) are almost as good (47 of 50 at the
first landing, 50 with the retry) and need no heading control.

**A funnel does not work for the micro.** Sloped walls that slide the feet into a pocket
are the textbook answer. But the micro's props turn only 23.6 mm above its feet and reach
55 mm from its centre; tipping 15° on a wall brings a prop tip 14 mm lower. Walls must stay
under ~10 mm, and at 30° (steep enough to slide on at a friction of 0.4) they reach only
14 mm past the pocket: they centre a drone that lands within ~1.6 cm, which it does anyway.
Flown: 17 of 50 at the first landing, 31 with the retry: most misses leave no foot on a
contact, and a second landing in the same pocket does the same.

**Sprung feet.** A rigid four-legged frame stands on two diagonal feet over a 0.1 mm copper
step; the other two hang in the air and may be the only ones on a polarity. Flown with
rigid feet: 32 of 50 at the first landing (50 with the retry, often two of them). Feet
that give 0.5 mm all touch.

**A small marker in a hole.** The big marker leaves the camera's view in the last
~0.7 m. The small one stays in view almost to touchdown, so the drone aligns until ~10 cm
up instead of descending blind. It sits in a hole in the copper so the feet never stand
on its paper.

**Commit only when close and still.** Below ~10 cm the camera is too close to see the
small marker and the flow sensor is near its 8 cm minimum, so nothing can correct an error
after that. The drone commits to touch down only within 3 cm and below 0.1 m/s; otherwise
it holds its height (from the marker: this low the rangefinder is near its 4 cm minimum
and the estimate misses a slow sink) and keeps aligning, and if it loses the marker that low it rises just
above the commit height. How close is close enough (50 flights each, strips_aligned / strips / 3S in a
3 m/s wind):

| Commit within | Charging | Offset p50 (micro) |
|---|---|---|
| 1.5 cm, 0.05 m/s | 50 / 48 / 22 | 2.6 cm |
| **3 cm, 0.1 m/s** | **50 / 49 / 39** | 3.2 cm |
| 5 cm, 0.15 m/s | 50 / 49 / 39 | 3.9 cm |

1.5 cm is too strict: in wind the 3S rarely gets that still, and lands off the dock after
it gives up. 3 cm and 5 cm are the same within the noise; 3 cm lands closer, which leaves
more margin for what the sim does not model.

## The electrical side [E]

Not simulated; from datasheets, to check on the bench.

- **Each foot through two Schottky diodes** (foot → + of the charger, − of the charger →
  foot), so it does not matter which foot lands on which polarity. Two diodes are in the
  path, ~0.3–0.45 V each at 0.3 A.
- **Dock supply 5.5–6 V**, from an MP1584 step-down: after the diodes the TP4056 sees
  ~4.7–5.2 V. From 5 V it would see ~4.2 V and could not finish charging. The TP4056 takes
  4–8 V.
- **TP4056 current.** Most boards ship set to 1 A (R_PROG 1.2 kΩ), 3C for a 300 mAh pack.
  Swap R_PROG for ~4 kΩ (300 mA, 1C).
- **A polyfuse (~0.5 A hold) in the dock supply.** A foot across a gap shorts it; the sim
  had none in 850 landings, but on a real board it will happen.
- **Know that it charges.** TP4056's CHRG pin to a GPIO: if it is not charging a few
  seconds after landing, take off and try again. The sim flies that retry (Results).
- **The 3S build** charges a 3S pack, which needs a balance charger, not a TP4056. The sim
  checks its landing and contacts only.

**Sprung feet for a 34 g drone.** Each foot carries ~0.08 N. A pogo pin's spring is preloaded to
several times that (typically a few tenths of a newton), so they would act as rigid feet. A short wire cantilever does it: 10 mm of 0.3 mm brass wire
gives ~0.7 mm at 0.08 N (k = 3EI/L³), with a solder blob as the dome [E].

## What is modelled, and what is not

Modelled: the dock's copper as 0.1 mm boxes in MuJoCo (sunk into the board so a foot cannot
tunnel through), the feet as capsules, the drone's flight down to the touchdown with its
sensors' errors, the light, the floor's texture, a draft or wind, and the friction of the
feet on the copper (0.3–0.5 changes nothing). A foot charges from the copper MuJoCo has it
touching, or the copper it stands over within its spring travel. A tilt over 10° or a prop
on a wall is a failure.

Not modelled:

- **The OV2640's fixed focus.** At ~12 cm the small marker may be blurred. The sim renders
  it sharp. Check on the bench; the commit height can rise if it must.
- **Plain floors.** On a smooth floor the flow sensor sees nothing to track and the micro
  drifts: 0 of 50. Put the dock on a patterned mat.
- **The board's flatness.** A warped board leaves a foot higher than its 0.5 mm travel.
- **The charging itself**, contact resistance, sparks on touchdown.

## Reproduce

```
drone-sim dock --dock strips_aligned --runs 20      # one setup
drone-sim dock --sweep --jobs 14                    # the table above, ~7 min on 14 cores
drone-sim dock --room my_room.yaml --runs 20        # your room (docs/real-world.md)
```

Results: `results/docking.csv`. Tests: `tests/test_dock.py`.
