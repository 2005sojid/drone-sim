# Your own room in the simulator

[Русская версия](real-world.ru.md)

The docking runs fly in rooms drawn from a seed (`physics/room.py`): walls, furniture
along them, a floor of carpet, laminate or plain tiles, and a yard of grass, paving or
concrete. To fly in **your** room, describe it in a YAML file and give it a photo of your
floor.

## 1. Measure the room

Take the middle of the room as the origin, with x along the width and y along the depth.
Then write a YAML file:

```yaml
# my_room.yaml
width_m: 3.6
depth_m: 3.0
height_m: 2.6
surface: laminate          # carpet / laminate / plain: sets the optical-flow error
floor_photo: floor.png     # optional, from step 2
floor_tile_m: 1.0
furniture:                 # boxes: centre x, y; size w (along x), d (along y); height h
  - {name: sofa,     x: 0.0,  y: -1.1, w: 2.0, d: 0.8, h: 0.8}
  - {name: wardrobe, x: 1.45, y: 0.6,  w: 0.6, d: 1.2, h: 2.0}
open_area: [-1.3, 0.9, -0.4, 1.2]   # x0, x1, y0, y1: open floor where the drone flies low
window_light: 0.35
ambient: 0.45
```

The dock and the start point are placed inside `open_area`. The search also keeps 0.3 m
inside it, a margin for odometry drift. Without that margin, a drone searching at 0.9 m
drifted onto a 0.9 m high table, and the sim reproduced it.

## 2. Photograph the floor

```
drone-sim floor-photo --print-marker --marker-size 0.15 --out marker.png
```

1. Print `marker.png` at 100 % and measure its black square with a ruler. That measurement
   is your `--marker-size`.
2. Lay the sheet flat on the floor where the dock will go.
3. Photograph the floor around it from about a metre up. The angle does not matter; an
   ordinary iPhone is enough. iPhones save HEIC, which OpenCV cannot read: send the photo
   as JPEG (or set Settings > Camera > Formats to Most Compatible).

```
drone-sim floor-photo IMG_1234.jpg --marker-size 0.150 --size 1.0 --out floor.png
```

The marker's four corners give the transform from the photo to the floor plane. The
command turns the photo into a 1 × 1 m top-down tile (1 mm per pixel) and paints the marker
out of it, so it is not mistaken for a dock's marker. It warns if the photo did not cover
the whole tile. In the room, the tile is mirrored into 2 × 2 so it repeats without seams.

Checked on a synthetic photo: a known floor seen at a slant, with a printed marker on it.
The tile matches the true floor, with a correlation of 0.97. Shifting the comparison by
1 cm or 2 cm makes the match worse, so the tile is aligned rather than just similar. A
marker size 13 % wrong breaks the match (`tests/test_realworld.py`).

## 3. Fly

```
drone-sim dock --room my_room.yaml --runs 20
```

Each run picks a different dock position, dock heading and start point inside
`open_area`.

## What it does not capture

- **How well the flow sensor tracks your floor.** That comes from `surface`: measured for
  carpet and for a plain table, estimated for the others. The photo only changes what the
  camera sees. A plain floor makes the micro fail almost every landing ([dock.md](dock.md)),
  so put a patterned mat under the dock area if your floor is plain.
- **Furniture shapes.** Furniture is boxes. That is enough to keep the drone off it, not
  enough to show it in detail.
- **The ceiling, lamps and windows.** One light direction plus ambient light. Real indoor
  exposure (longer, so more motion blur) is not set per room.
- **A 3D scan.** An iPhone without lidar can still make a textured mesh by photogrammetry
  (for example in Polycam's photo mode or RealityScan). MuJoCo could show that mesh, but it
  collides with meshes as convex hulls, so the collision boxes would still come from this
  file. That is a possible next step. For docking, the floor and the free space matter
  more, and both are covered here.
- **OpenStreetMap.** Not useful at this scale: a yard in OSM is at best an outline. A yard
  is better described the same way, with `surface: grass` and the fence as `width_m` /
  `depth_m`.
