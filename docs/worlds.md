# Worlds: checking the computer vision in real-looking places

[Русская версия](worlds.ru.md)

The training field is flat and evenly lit, which flatters a marker detector. These worlds
are textured places under several lights: a furnished house and an apartment (downloaded
3D scans and models), rooms and yards with photographed floors. The dock's marker detection
is scored in each of them, and you can fly and run the docking mission there.

Flying in a world (`drone-sim fly --world ...`), the charging dock stands on the open
floor with its two ArUco markers (a big one to find it from the search height, a small one
at the landing point), and the drone starts 1.5 m or more from it, both placed by
`--seed`. Press `G` and the drone flies the same docking landing as `drone-sim dock`:
it searches for the big marker, aligns with the contacts, lands on the small one, and the
window then says whether it would charge. `--dock strips|plates|funnel` picks another
design, `--dock none` leaves the floor empty (then `G` has nothing to find). The small
picture (`V`) shows the CV input during the landing: the frame as the CV code got it.

```
drone-sim world list                       # what there is, licences, downloaded or not
drone-sim world fetch house apartment      # download and convert (once; ~210 + 150 MB)
drone-sim world fetch room_wood yard_grass # the photo worlds: a texture each, a few MB
drone-sim world check                      # marker detection in every world and light
drone-sim fly esp32_mini --world house --light evening   # G: land on the dock
drone-sim dock --world yard_grass --light low_sun --runs 20
```

The mesh worlds need two extra packages: `pip install -e ".[worlds]"` (trimesh,
pycollada). Downloads go to `data/` (not in git; set `DRONE_SIM_DATA` to put them
elsewhere).

![The house in the evening](media/world_house.png)

![G in the house: the micro finds the dock's big marker, turns to the contacts, lands on the small one and charges; the small picture is the CV input](media/house_dock.gif)

## The worlds

| World | What | Licence |
|---|---|---|
| `house` | AWS RoboMaker small house: furnished, several rooms, laminate floors | MIT-0 (Amazon 2019; its package.xml says Apache 2.0) |
| `apartment` | ReplicaCAD `apt_0`: a scanned apartment with its furniture (Meta AI) | CC BY 4.0: credit ReplicaCAD when you share images |
| `room_wood`, `room_carpet` | the drawn room (walls, furniture) with a photographed floor | textures CC0 (ambientCG) |
| `yard_grass`, `yard_paving`, `yard_concrete` | the drawn yard (fence, trees) with a photographed ground | textures CC0 (ambientCG) |

Photo textures are laid at their real size (grass 1.4 m a tile, paving 0.9 m, concrete
1.1 × 0.55 m, wood 1.3 × 0.65 m, carpet 1.7 m), so the camera sees the grain it would.

**Lights.** Indoors: `day` (light through the windows), `evening` (curtains drawn, four
ceiling lamps), `night` (one lamp). Outdoors: `noon` (hard shadows), `overcast` (flat),
`low_sun` (long shadows, the drone's own across the dock), `dusk` (after sunset). There is
no light from the camera, and the sun also sets how much the rangefinder is blinded
outdoors.

**Where the dock goes.** On an open patch of floor, found from the world's collision
geometry: at least 1 m × 1 m, 0.35 m clear of furniture and walls, indoors only inside the
walls. `--seed` picks among the patches.

## Auto exposure

In the worlds the camera exposes as a real module does (the OV2640's AEC/AGC, simplified):
it aims at a mean brightness of 45 %, lengthens the exposure up to 40 ms first and then
raises the gain up to 16×, and catches up over a few frames rather than at once. Longer
exposure means more motion blur; more gain means more noise. That, not the darkness as
such, is what costs detections at night. On the training field the exposure stays fixed,
as before.

## How well the marker is found

`drone-sim world check --frames 150 --patches 3`: 450 frames per world and light, the
landing camera of `esp32_mini` (OV2640, 320×240) 0.15–1.5 m above the dock
(`strips_aligned`) at random spots and headings, tilted a few degrees and moving as a
hovering drone does, a quarter of the frames beside the dock. The image goes through the
same degradation as everywhere (exposure, gain noise, lens, motion blur) to the drone's
OpenCV ArUco detector. The poses are the same for every light of a world, so the lights
compare like for like.

| World | Light | Big marker found | Small marker, below 0.4 m | False | Position error p50 / p90 | Exposure | Gain |
|---|---|---:|---:|---:|---:|---:|---:|
| house | day | 100 % (225/226) | 96 % (48/50) | 0 | 0.32 / 1.25 cm | 14 ms | 1.0 |
| house | evening | 94 % | 58 % | 0 | 0.34 / 1.62 cm | 40 ms | 1.4 |
| house | night | 89 % | 42 % | 0 | 0.37 / 1.67 cm | 40 ms | 4.8 |
| apartment | day | 99 % | 90 % | 0 | 0.33 / 1.10 cm | 20 ms | 1.0 |
| apartment | evening | 89 % | 64 % | 0 | 0.37 / 1.66 cm | 38 ms | 1.0 |
| apartment | night | 82 % | 40 % | 0 | 0.42 / 1.99 cm | 40 ms | 3.0 |
| room_wood | day | 93 % | 82 % | 0 | 0.41 / 1.81 cm | 32 ms | 1.0 |
| room_wood | evening | 94 % | 92 % | 0 | 0.45 / 2.07 cm | 24 ms | 1.0 |
| room_wood | night | 88 % | 50 % | 0 | 0.42 / 1.84 cm | 40 ms | 2.8 |
| room_carpet | day | 100 % | 94 % | 0 | 0.32 / 1.20 cm | 15 ms | 1.0 |
| room_carpet | evening | 100 % | 98 % | 0 | 0.30 / 1.13 cm | 11 ms | 1.0 |
| room_carpet | night | 94 % | 52 % | 0 | 0.27 / 1.49 cm | 40 ms | 1.4 |
| yard_grass | noon | 95 % | 80 % | 0 | 0.45 / 1.62 cm | 18 ms | 1.0 |
| yard_grass | overcast | 98 % | 90 % | 0 | 0.39 / 1.52 cm | 23 ms | 1.0 |
| yard_grass | low_sun | 89 % | 76 % | 0 | 0.32 / 1.59 cm | 38 ms | 1.0 |
| yard_grass | dusk | 89 % | 42 % | 0 | 0.36 / 1.43 cm | 40 ms | 4.0 |
| yard_paving | noon | 95 % | 84 % | 0 | 0.35 / 1.33 cm | 14 ms | 1.0 |
| yard_paving | overcast | 100 % | 90 % | 0 | 0.32 / 1.08 cm | 18 ms | 1.0 |
| yard_paving | low_sun | 98 % | 74 % | 0 | 0.32 / 1.34 cm | 30 ms | 1.0 |
| yard_paving | dusk | 92 % | 44 % | 0 | 0.29 / 1.57 cm | 40 ms | 3.2 |
| yard_concrete | noon | 96 % | 84 % | 0 | 0.41 / 1.27 cm | 9 ms | 1.0 |
| yard_concrete | overcast | 100 % | 98 % | 0 | 0.33 / 1.17 cm | 11 ms | 1.0 |
| yard_concrete | low_sun | 99 % | 92 % | 0 | 0.33 / 1.31 cm | 19 ms | 1.0 |
| yard_concrete | dusk | 89 % | 40 % | 0 | 0.27 / 1.58 cm | 40 ms | 2.1 |

The big marker counts over all heights (226 frames with it fully in view); the small one
below 0.4 m (50 frames), where the final descent depends on it. "False" is a marker
reported where none was in view: none, in 10 800 frames. Exposure and gain are medians.

What it says:

- **In daylight the big marker is found 93–100 % of the time, with or without furniture
  and texture around it, and never falsely.** The position from it is within 0.3–0.5 cm
  half the time and 1–2 cm nine times in ten.
- **The small marker is the weak point in the dark.** At night, at dusk and in the
  evening house, 40–58 %: the exposure is at its 40 ms limit, and the small marker smears
  in the drone's drift. Indoors at night, a lamp over the dock matters more than a better
  detector.
- **A low sun costs the small marker 6–16 %** against an overcast sky (the big one: 9 % on
  grass, 1–2 % on paving and concrete): the drone's own shadow falls across it. The misses
  looked at frame by frame were that and motion blur, not the floor's texture.
- `room_wood` by day exposes longer (32 ms) than the carpet room: the dark wood pulls the
  mean down. Auto exposure is driven by the whole frame, not the marker, as on the
  real module.

`results/cv_worlds.csv` has every row; `results/cv_worlds.png` the sample frames.

![A yard at a low sun](media/world_yard.png)

## What the worlds do not do

- **Rendering is MuJoCo's**: shadows from the sun and lamps, no reflections or bounced
  light. A real room is lit more evenly from its walls; the scores above are, if
  anything, pessimistic for the dark lights.
- **Collision is boxes on a 4 cm grid** made from the meshes, so a chair leg is a little
  fatter than it is, and the drone cannot fly through gaps under 4 cm. The floor collides
  as a plane.
- **The ceiling effect** (more thrust just under a ceiling) is not modelled: its published
  formula could not be checked. The ground effect is, over the floor and over furniture.
- **Your own place**: not supported yet. A scan from a phone app (KIRI Engine, RealityScan)
  exported as glTF would go through the same converter; it needs a world entry in
  `worlds/catalog.py`.
