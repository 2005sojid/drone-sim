# A drone with an arm: picking up a box

[Русская версия](manipulator.ru.md)

`quad450_arm` is a 450 mm quad with a two-joint servo arm and a claw under it. `drone-sim
pick` flies it to a board on the ground, finds the box beside the board's marker, puts
the claw round it, grips it and lifts it. The arm, its servos and the grip are simulated
from datasheets, so a servo too weak for the load stalls and a box too heavy for the
claw slips out.

```text
drone-sim pick                        # one flight, with its log
drone-sim pick --runs 20 --wind 1     # statistics (light air: about two in three)
drone-sim pick --cargo-g 600          # refused: heavier than the claw can hold
drone-sim classes arm                 # the computers that can run it
```

## The drone

The `quad450_jetson`'s motors, props, battery and computer (bench-calibrated), with:

| Part | What | Mass |
|---|---|---|
| Shoulder, elbow | DS3218 servos: 19 kg·cm stall, 0.16 s/60° at 5 V [DS] | 2 × 60 g |
| Links | 150 mm + 150 mm, 16 mm carbon tube + brackets [E] | 2 × 20 g |
| Claw | aluminium, rubber pads, 130 mm opening, 55 mm fingers [E] + an MG996R (9.4 kg·cm at 4.8 V) | 60 + 55 g |
| Landing gear | 270 mm tall, so the stowed claw hangs above the feet | in the frame's 320 g |
| Optical flow | PMW3901 class, fused with GPS for velocity (PX4 EKF2) | 5 g |

1896 g in all, thrust/weight 2.18, ~14 min hover; 2.06 and 13.5 min with a 250 g box.
The 450 / X500 class is what aerial-grasping research flies.

**The down camera is on the claw** (eye in hand), looking down between the fingers. On
the frame it would see the claw's palm, not the box under it. Stowed, the upper link
points back and the claw hangs behind the body centre, its camera still looking down, so
the same camera lands the drone.

**Balance.** The frame's centre of mass is set so the whole drone balances with the arm
stowed (the battery slid forward on a real one). Swinging the arm out moves it, and the
flight controller holds the tilt that results, as on a real drone.

## What is simulated

[`physics/arm.py`](../src/drone_sim/physics/arm.py)

- **The arm is MuJoCo bodies hanging from the drone.** Its weight, swing and the
  reaction torque of moving it act on the frame. Deploying it at full servo speed tilts
  the hovering drone 6.9°; the mission ramps it at 90°/s (3.2°; 60°/s: 1.7°). The claw
  moving from behind the centre to under the arm's shoulder shifts the centre of mass,
  and until the flight controller's integrators have found the new balance a drone
  holding zero velocity drifts: 0.75 m over 10 s with perfect sensors. So the mission
  deploys the arm on the way to the pick-up point, not over the box.
- **Each servo** is its own position loop driving a DC motor through a gearbox: full
  torque from 3° off the command, the datasheet stall torque at most, falling linearly to
  zero at the no-load speed, nothing inside the deadband, gear friction 8 % of stall, a
  new command at 50 Hz (PWM). Datasheet values at the lowest rated voltage. Tested: a
  DS3218 holds the arm straight out; an MG90S (1.8 kg·cm) cannot and the arm sags; a
  servo never swings faster than its datasheet speed.
- **The claw**: two fingers on slides, squeezed by the claw servo's torque over the
  finger length (17 N at the tips). They stop on what they meet: a box 2.5 cm off centre
  is pushed to the middle by the first finger.
- **The grip**: once both fingers press the box from its sides it is held. It slips out
  when the force it needs (weight plus acceleration, 20 ms filtered) exceeds friction on
  both pads (2 × 0.5 × 17 N = 17 N) for 50 ms, and is not gripped again until the claw
  opens. The pads' friction rules their contacts in MuJoCo too, so a slipped box slides
  out rather than staying wedged. Tested with a box 1.3× too heavy: gripped on the
  ground, slips once lifted, falls.
- **Power**: the servos draw from the battery through a 90 %-efficient BEC, the claw its
  stall current while it squeezes.
- **What the mission knows** is what a real one would: whether the claw closed all the
  way (nothing between the fingers) or stopped on something. A hobby servo reports
  nothing else.

## The mission

[`missions/pickup.py`](../src/drone_sim/missions/pickup.py). The precision landing's
search and alignment, aiming the **claw** (not the drone) over the box:

```text
TAKEOFF ─► GOTO (arm deploys) ─► SEARCH ─► ALIGN ─► REACH ─► GRIP ─► LIFT ─► PICKED
                                             ▲         │        │
                                             └─ back off ┘        └ shut on nothing: open, rise, ALIGN (3 tries)
```

- **The pick-up point**: a board with a 30 cm marker, found from the search height, and
  the box (7 cm, 250 g) 40 cm from it with a 5 cm marker on its top. The box sits about
  2 cm (1 σ) from where the board says, placed by hand; the small marker shows where it
  really is. The big marker's offset is learned while both are in view.
- **ALIGN** holds the claw 30 cm above the box. It commits only when within 1.8 cm
  (0.6 × the 3 cm the claw forgives: (130 − 70) / 2 mm) and steady for 0.3 s.
- **REACH** is blind: below ~0.3 m the box is too close to see whole. The drone descends
  on its own motion estimate at ≥ 5 cm/s. Above the box, an estimate drifted past the
  tolerance stops the descent until it comes back; it backs off (rises, ALIGN again) past
  2.5× the tolerance or after 4 s. With the finger tips at the box's top it backs off when
  off by more than the capture, and when it stops descending for 1.5 s (a finger on the
  box).
- **GRIP** closes the claw; if it shuts all the way it missed: open, rise, try again (at
  most 3). **LIFT** climbs to 2 m and holds the box 3 s.
- At most 15 reaches, then it lands beside the box (each back-off starts the alignment
  again; without a limit a drone that never gets there hovers until the battery fails).
- A box heavier than the claw can hold, or wider than its opening, is refused before
  take-off.

Two things make it hold the claw still enough:

- **The claw is aimed with the drone's tilt.** It hangs ~0.4 m below the body, so a 6°
  lean into a 3 m/s wind puts it 4 cm off the body's vertical, more than the claw
  forgives. The mission aims with the estimated attitude (smoothed over 1 s, so a gust's
  quick tilt does not feed back into the position loop): flown in 3 m/s, the error of
  where it thinks the claw is fell from 2.6 cm (p90 4.1) to 1.1 cm (p90 1.8).
- **The flight controller's velocity error is read off the camera.** The FC holds the
  velocity it *estimates*, which GPS + flow get a few cm/s wrong, wandering over a second
  or so: the drone creeps while it thinks it hovers, and the position loop above only
  catches up a creep already made. Calm, the claw swung ±5–9 cm over the box, passing
  through the tolerance now and then; the commit came mid-swing and the reach was
  abandoned 5 cm off. But each camera fix puts the box at (odometry then + offset seen),
  and the box does not move, so those points drift exactly as the odometry does: at the
  FC's velocity error. Their slope over the last 0.6 s (a least-squares fit; a jump from a
  marker switch is left out; at most 0.15 m/s; fading over 1 s without a fix) is added to
  the command. The claw's sway over the box fell from 5.6 to 2.2 cm rms on the first seed
  it was tried on. This is visual servoing with the data a companion computer has: the
  detections, their timestamps and the FC's estimate.

## Results

50 flights each on fresh seeds (2000–2049, none used while developing), the realistic
sensors, a 250 g box, 150 s at most. "Grip error" is the true distance from the claw's
grasp point to the box when it closed. Without the velocity trim: the same flights with
it turned off.

| Setup | Picked | 95 % CI | Without the trim | Grip error p50 / p90 | Time p50 / p90 | How the others ended |
|---|---|---|---|---|---|---|
| **GPS + flow, calm** (the profile) | **49/50** | 90–100 % | 42/50 | 1.8 / 2.8 cm | 34 / 43 s | could not settle over it, landed beside ×1 |
| GPS only, calm | 49/50 | 90–100 % | 10/50 | 1.9 / 3.4 cm | 35 / 61 s | could not settle over it ×1 |
| GPS + flow, wind 1 m/s | 34/50 | 54–79 % | 15/50 | 1.9 / 3.1 cm | 84 / 128 s | still trying at 150 s ×14, could not settle ×1, 15 reaches ×1 |
| GPS + flow, wind 2 m/s | 2/50 | 1–13 % | | | | could not settle ×31, still trying at 150 s ×17 |
| GPS + flow, wind 3 m/s | 0/50 | 0–7 % | | | | could not settle ×49, still trying ×1 |

<sub>Measured 2026-11-14. Gusts are 30 % of the wind speed, from a direction drawn from
the seed. Calm, 47 of the 49 gripped at the first close, 21 at the first reach (at most
6 reaches). The development seeds (1000–1049) gave the same picture: calm 45 → 49, 1 m/s
17 → 37, GPS only 6 → 48 (before: the aim without the tilt and no trim).</sub>

What decides it:

- **Velocity, not position.** Over the box the claw goes where the FC's velocity takes
  it, and the last 30 cm are flown blind. Without the trim that is the estimate's error:
  GPS alone ~5 cm/s (10 of 50), with optical flow ~3 cm/s (42 of 50). With the trim the
  camera corrects either, and GPS alone does as well as GPS + flow. The profile keeps the
  flow sensor (5 g): it holds the drone low down without the camera too.
- **Wind.** At 1 m/s two thirds succeed, at 2 m/s almost none. Gusts push the drone
  faster than the FC's velocity loop pulls it back: at 3 m/s it swings ±15–20 cm 0.7 m
  above the box, the small marker leaves the claw camera's view (±0.3 m at that height)
  and it gives up. Its estimate follows all the way (it knows where it is); neither the
  computer nor the camera is the limit, the flight controller's gust rejection is.
- **Before this run** the finger pads had a friction of 1.0 in MuJoCo against 0.5 in
  the slip model, so a slipped box stayed in the claw (fixed; the 250 g box never comes
  near slipping, so the results did not change).

## The computer

The `arm` class in `drone-sim classes` ([drone-classes.md](drone-classes.md)) asks for a
grasp point no older than tolerance / sway: 3 cm / 22 cm/s (the drone's sway in 2 m/s
gusty wind, flown) = 137 ms. A Raspberry Pi 5 on its CPU (SSD-MobileNetV2, 24 ms) gets
97 ms: the minimum. The flown mission uses ArUco markers (8–10 ms), which any of these
computers runs.

## What it does not do yet

- **Put the box down**, or carry it anywhere but straight up.
- **Work in wind over ~1 m/s.** That needs a stiffer velocity loop (a lighter, more
  agile frame, or the FC tuned for it), a claw that forgives more (wider, funnel-shaped
  fingers), or landing beside the box and reaching from the ground.
- **Objects without markers.** The box carries an ArUco marker; a learned grasp-point
  detector (the `grasp` job in the class report) is timed, not flown.
- **The servos' own flaws**: backlash, a sagging plastic gear train, a brown-out when the
  claw stalls. A serial-bus servo (STS3215, XL430) would report its position; the
  profile's hobby servos do not.
- **Downwash on the box** and the box swinging on a compliant grip: the grip is rigid
  once held.
