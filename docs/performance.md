# Performance, graphics settings and laptops

[Русская версия](performance.ru.md)

## The rule: a slow PC never changes the results

The simulator runs in **simulated time**. Physics runs at 500 Hz and the flight controller
at the same rate, whatever the PC. The CV pipeline's timing comes from the **target
board's** benchmarks in the profile (a Pi 5 takes 43 ms per frame even if your PC needs
2 ms). The CV camera renders the same image under every graphics setting.

So a slow PC gives the same flight, landing error and battery use; on the same machine
the run is bit-for-bit identical. It just gets there slower than real time. (Across
different GPUs or drivers the rendered CV image can differ in the last bit, so marker
corners and trajectories may differ very slightly, but not because the PC is slower.) When that happens the HUD shows an orange **`sim ×0.7`**
chip: 0.7 simulated seconds per real second. Headless runs (`--headless`, `--runs N`)
do not care at all: they run as fast as the PC allows.

## Graphics presets

`--quality auto|low|medium|high` (default `auto`). They change only how the **window** is
drawn:

| Preset | 3D resolution | Anti-aliasing | Shadow map | FPS cap | Picture-in-picture |
|---|---|---|---|---|---|
| `low` | 75 % of the window, smoothed up | 2× | 2048, ±4 m | 30 | every 3rd frame |
| `medium` | 100 % | 4× | 4096, ±5 m | 60 | every 2nd frame |
| `high` | 100 % | 8× | 8192, ±7 m | 60 | every frame |

The HUD is always drawn at the window's full resolution, so text stays sharp even on
`low`.

**`auto`** reads the GPU name from OpenGL and starts at `high` on a discrete NVIDIA / AMD /
Intel Arc card, `medium` on integrated graphics (Intel Iris Xe / UHD, AMD Radeon
Graphics), and `low` on a software renderer. If the window's typical (median) frame rate
over 3 s is below 80 % of the target, it steps down one preset and says so in the HUD.
Single hitches (dragging the window, a resize) do not count. It only ever steps down, so
it cannot flicker between presets.

The window opens at 85 % of the screen (16:9). It is DPI-aware, so on a laptop with
125–150 % display scaling it is not blurred by Windows. `F11` switches to fullscreen and
`Tab` cycles the HUD: full, minimal, off.

## Measured costs

On the development PC (i9-14900K, RTX 5070 Ti), per simulated second:

| | Host time | Share of one CPU core |
|---|---:|---:|
| physics + flight controller + sensor errors | 80 ms | 8 % |
| full precision landing (+ 30 fps CV camera, ArUco, image chain) | 125–235 ms | 13–24 % |

Peak memory in use is about 350 MB in every preset. The GL driver reserves another
1–2 GB of address space, more with `high`.

## Laptops: i5-1135G7 / Iris Xe / 24 GB and similar

**Not measured yet: I have no such laptop.** Here is the estimate and what protects it:

- **CPU.** One i5-1135G7 core is about 1.5–2× slower than the i9's. Physics plus a full
  landing then costs roughly 0.25–0.5 s per simulated second, so it stays real-time
  with room to spare.
- **GPU.** Iris Xe starts at `medium`. If it cannot hold 48 fps, `auto` drops to `low`
  (30 fps, 75 % resolution, 2× AA), which is several times cheaper.
- **Memory.** 24 GB is far more than needed.

If it still feels slow:

1. **Plug in the charger** and set Windows to *Best performance* (Settings → System →
   Power). On battery, laptops cut CPU and GPU clocks hard.
2. Laptops with **two GPUs** (Intel + NVIDIA) often run Python on the integrated one.
   Settings → System → Display → Graphics → add `python.exe` from `.venv\Scripts` →
   *High performance*. The console shows which GPU was picked:
   `graphics: NVIDIA GeForce ... -> quality high (auto)`.
3. `drone-sim fly --quality low --size 1280x720`.
4. `Tab` twice hides the HUD and its picture-in-picture view.

If you do try it, the numbers to report are the fps in the HUD's top-left card, whether
the orange `sim ×…` chip appears, and the `graphics:` line from the console.
