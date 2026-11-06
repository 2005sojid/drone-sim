# Choosing hardware for onboard CV

[Русская версия](hardware.ru.md)

The simulator does not care what you buy, but your wallet and your flight time do. This is
a short guide to what each class of drone can carry and what computer fits it. Every
option here can be described in a profile (`compute:` and `camera:` sections) so you can
see its effect on flight time before buying it.

## Onboard computers

| Option | Mass | Power | What it runs | Approx. price | Fits |
|---|---|---|---|---|---|
| ESP32-S3 | ~5 g | 0.5–1 W | flight control, classical vision (~6–8 fps at 320×240), a tiny YOLO at ~4.7 fps ([measured in the sim](vision.md)) | $5–10 | micro, or as a second, vision-only board |
| Sipeed MaixCAM2 (camera + NPU) | ~15–20 g* | ~2.5 W | YOLO11n 640×640 ~110 FPS (vendor claim) | ~$70 | 3"–5", lightest real CV |
| OAK-D Lite (camera + Myriad X + stereo) | 61 g | up to 4.5 W | detection on the camera + depth; needs a host | ~$150 | 5"–7" |
| Raspberry Pi 5 + AI HAT+ (Hailo-8L, 13 TOPS) | ~70–90 g | ~8–11 W total | YOLOv8n ~30 FPS at 1080p, limited by the Pi | ~$130 | 5"–7", **the sweet spot** |
| Jetson Orin Nano Super | ~150–250 g with cooling | 7–25 W | anything: TensorRT YOLO, segmentation, several cameras | ~$250 | 450 mm and up |

<sub>* MaixCAM2 mass not officially published; estimate. Figures collected November 2026
from vendor pages and reviews; check before buying.</sub>

## Mass matters more than power (on a big drone)

A 5" quad hovers on roughly 100–200 W. A 10 W computer is a rounding error there, but every
extra 100 g costs noticeable flight time. On a 35 g micro it is the other way round: hover
takes ~9 W, so 1.3 W of electronics is a seventh of the budget, and every gram counts:
7x16 motors lift ~35 g sensibly, at 40 g there is almost no margin left. Run
`drone-sim info <profile>` to see the split: the "avionics + compute power" line shows the
share of hover power.

## Drone classes

| Class | Typical setup | Can carry | CV |
|---|---|---|---|
| Micro, 1S brushed (`esp32_mini`) | Crazyflie-class 92 mm frame + ESP32-S3 + 7x16 motors | ~10 g | off-board: video to a PC over Wi-Fi, commands back |
| 5"–7" 4S/6S (`quad5_pi5_hailo`) | F405/H743 FC + 4-in-1 ESC + Pi 5 + Hailo | 150–300 g | onboard YOLO at 20–30 FPS |
| 450 mm 4S (`quad450_jetson`) | Pixhawk-class FC + Jetson + gimbal | 500 g+ | onboard, heavy models, stabilised camera |

## Flight controllers

The simulator's built-in FC is an idealised stand-in. Real options, all of which can be
added later as adapters behind the same `Vehicle` interface:

- **ArduPilot / PX4** (Pixhawk, Matek, many F405/H743 boards): full autonomy over
  MAVLink. The best fit for CV-driven flight.
- **INAV**: GPS and missions, partial companion-computer support.
- **Betaflight**: no position control of its own, but a companion computer can "move the
  sticks" over MSP/CRSF. That is enough for tracking and marker landing.
- **ESP-Drone / esp-fc** on ESP32: Wi-Fi control of micro drones.
- **Closed ready-to-fly drones** (most toy and camera drones): not programmable.
