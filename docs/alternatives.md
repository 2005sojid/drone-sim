# Other simulators, and what drone-sim lacks

[Русская версия](alternatives.ru.md)

Checked on 2026-11-11 from the projects' own pages (links at the end). Activity and
licences change; where a page did not say, the entry says "not checked".

## The field

| Simulator | Made for | Physics | Picture | Real flight firmware in the loop | ROS | Licence, price | State (Nov 2026) |
|---|---|---|---|---|---|---|---|
| AirSim (Microsoft) | CV research | own + Unreal | Unreal 4 | PX4, ArduPilot | ROS 1/2 | MIT | Microsoft stopped work on it in 2022 [1] |
| Colosseum | AirSim fork | same | Unreal 5 | PX4, ArduPilot | ROS 2 | MIT | archived Jul 2026 [2] |
| Cosys-AirSim | AirSim fork, more sensors | same | Unreal 5 | PX4, ArduPilot | ROS 2 | MIT | maintained, 2025 releases [3] |
| Project AirSim (IAMAI) | autonomy, CV | own | Unreal 5 | PX4 SITL/HITL, ArduPilot | ROS 2 | MIT | v1.0 released [4] |
| Gazebo + PX4 / ArduPilot | the reference SITL | DART | Ogre 2 | full SITL, real EKF | native ROS 2 | Apache 2 | Jetty LTS, 2025-2030 [5][6]; Linux first |
| ArduPilot SITL | firmware development | built-in or external (JSON) | none or external | real ArduPilot, EKF3, log replay | via MAVROS | GPL | active [7][8] |
| PX4 SIH | firmware development | inside PX4 | minimal | SITL, and HITL on a real FC | via uXRCE | BSD | maintained [9] |
| gym-pybullet-drones | reinforcement learning | PyBullet, downwash | basic | Betaflight SITL | — | MIT | active [10] |
| RotorPy | estimation, control, RL | Python, rotor drag, wind | basic camera | — | — | MIT | active [11] |
| Crazyflow | differentiable RL | JAX, MuJoCo for contacts | MuJoCo | — (models fitted to flights) | — | MIT | new, 2026 [12] |
| Aerial Gym | GPU RL | Isaac Gym | ray-cast depth, lidar | — | — | open (licence not checked) | v2.0, 2026 [13] |
| Isaac Sim + Pegasus | photoreal, RL, SITL | PhysX | RTX | PX4; ArduPilot experimental | ROS 2 | Apache 2 (parts closed) | active [14][15] |
| OmniDrones | GPU RL | Isaac Sim | RTX | — | — | MIT | dormant since 2024 [16] |
| Flightmare / FlightGoggles | RL, photoreal | own | Unity | ROS based | ROS 1 | MIT | dormant (Flightmare: 2023) [17] |
| Webots | teaching | ODE | own | ArduPilot SITL | ROS 2 (Crazyflie, Mavic) | Apache 2 | R2025a, nightlies [18] |
| CrazySim | Crazyflie swarms | Gazebo | Ogre 2 | real Crazyflie firmware | optional | MIT/GPL | active, flow deck added 2026 [19] |
| Parrot Sphinx | ANAFI apps | Unreal physics | Unreal | real Parrot firmware | — | free, ANAFI only | maintained [20] |
| RealFlight Evolution | RC pilot training | proprietary, detailed | own | ArduPilot through RealFlight Link | — | paid | active [21] |
| Liftoff, VelociDrone, Uncrashed | FPV pilot training | proprietary | Unity / Unreal | — | — | ~$10-25 | active [22] |
| DJI Flight Simulator | DJI pilot training | closed | | — | — | — | discontinued Jun 2024 [23] |

MuJoCo Menagerie has a Skydio X2 and a Crazyflie 2 model, but only as bodies: no motors,
props or flight controller [24].

## Where drone-sim is different

- **The physics comes from a parts list and is checked against bench tests.** Motor
  resistance and no-load current, ESC losses at part throttle, the pack's sag and
  temperature, heating and burn-outs. The research simulators use thrust = k·rpm² with a
  first-order motor lag. RealFlight and the FPV games model power systems, closed and not
  compared with published bench data.
- **The constructor**: shop-listing specs → ranges → electronics checks (a MOSFET that a
  3.3 V pin cannot open, an ESP32 that resets on sag) → a test flight. No simulator above
  does this; calculators like eCalc do part of it.
- **The CV runs on the time of the board that would run it** (ESP32 to Jetson and Hailo,
  with the power it draws from the pack), and classical CV is compared with YOLO on that
  budget. The others treat computing as free.
- **A charging dock** judged from MuJoCo's contacts, in your own room from a YAML file and a
  floor photo.
- **Native Windows, `pip install`, runs on a laptop.** Gazebo, Isaac and CrazySim are Linux
  first; the Unreal ones are large builds.

Where it is not ahead, said plainly:

- Its flight controller is a re-implementation; SITL simulators run the real firmware.
- Sensor errors are applied to the estimate, not raw IMU samples fed to a real EKF.
- The picture is MuJoCo's, far behind Unreal 5, RTX or Gaussian splats.
- The closed loop has not been checked against a real flight yet.

## What it lacks, by priority for this project

The goal: a $50-200 ESP32 drone that lands on its charging dock by CV, then tracks objects.
A cheap ESP32 drone will most likely run **esp-fc** (Betaflight-compatible) or Espressif's
**ESP-Drone** (from the Crazyflie firmware) [25][26]; ArduPilot on the ESP32-S3 is still
experimental [27]. That decides what "firmware in the loop" should mean here.

**First (P1)**

1. **The real ESP32 firmware in the loop.** Feed it raw IMU samples over UDP or serial, take
   its motor outputs (gym-pybullet-drones does it with Betaflight, CrazySim with the
   Crazyflie firmware, PX4 SIH as HITL). It tests the code that will actually fly.
2. **ArduPilot SITL over its JSON interface** (roadmap step 4). Real EKF3, MAVLink, Mission
   Planner / QGroundControl, `.bin` logs and replay come with it; the reference for the Pi
   and Jetson profiles.
3. **Raw IMU** (noise, bias drift, scale, clipping, rate, aliasing), **vibration** from the
   motors and an unbalanced prop, a **magnetometer** upset by motor current (ArduPilot's
   `SIM_VIB_FREQ`, Gazebo's IMU noise). Cheap MPU6050-class IMUs on a brushed micro fail
   this way, and item 1 needs it.
4. **A per-step flight log with replay and plots**, ideally in Betaflight's blackbox format,
   so Blackbox Explorer and PID Toolbox read it. Then the same plots for a real flight and
   a simulated one: the best realism check there is.
5. **Moving things**: people, pets, objects on paths (Gazebo actors, Isaac people). Object
   tracking (roadmap step 3) needs them.

**Then (P2)**

6. A MAVLink or MSP endpoint on `Vehicle`, so scripts move to the real drone unchanged.
7. Small range sensors by MuJoCo ray casts: VL53L1X, the VL53L5CX 8×8, a Crazyflie-style
   multi-ranger. The depth sensors an ESP32 drone can carry.
8. Domain randomisation as one switch (textures, lights, camera intrinsics, physics per
   flight). Partly there already: seeded worlds, randomised YOLO frames.
9. A Gymnasium wrapper for one drone. Massively parallel GPU training is not a fit for this
   CPU and electrics pipeline.
10. A more photoreal copy of your own room, such as a Gaussian splat; it matters for YOLO
    tracking more than for ArUco.
11. Scenario files with pass/fail checks (ArduPilot's autotest style); the batch runs and
    statistics are there already.
12. ESP32-CAM / OV2640 specifics: rolling shutter, low and uneven frame rate. Rolling shutter
    is not modelled.

**Later (P3)**

13. A ROS 2 bridge (awkward on Windows; only if ROS is planned).
14. Several drones at once.
15. More aerodynamics: translational lift, blade flapping beyond the linear rotor drag,
    the ceiling and wall effects near a dock.
16. Weather (rain, fog, drops on the lens), large terrain and maps.
17. Event cameras, radar, full lidar.
18. A web or remote UI.
19. FPV goggles' latency and an OSD (not needed for an autonomous docking drone).

## Sources

[1] https://microsoft.github.io/AirSim/ ·
[2] https://github.com/CodexLabsLLC/Colosseum ·
[3] https://github.com/Cosys-Lab/Cosys-AirSim ·
[4] https://github.com/iamaisim/ProjectAirSim ·
[5] https://discourse.openrobotics.org/t/gazebo-jetty-released/50349 ·
[6] https://docs.px4.io/main/en/sim_gazebo_gz/ ·
[7] https://ardupilot.org/dev/docs/simulation-2.html ·
[8] https://ardupilot.org/dev/docs/sitl-with-JSON.html ·
[9] https://docs.px4.io/main/en/sim_sih/ ·
[10] https://github.com/utiasDSL/gym-pybullet-drones ·
[11] https://github.com/spencerfolk/rotorpy ·
[12] https://github.com/learnsyslab/crazyflow ·
[13] https://github.com/ntnu-arl/aerial_gym_simulator ·
[14] https://docs.isaacsim.omniverse.nvidia.com/5.0.0/overview/release_notes.html ·
[15] https://pegasussimulator.github.io/PegasusSimulator ·
[16] https://github.com/btx0424/OmniDrones ·
[17] https://github.com/uzh-rpg/flightmare ·
[18] https://github.com/cyberbotics/webots/releases ·
[19] https://github.com/gtfactslab/CrazySim ·
[20] https://forum.developer.parrot.com/t/announcement-parrot-drones-sdk-sphinx-8-4-release/29061 ·
[21] https://ardupilot.org/dev/docs/sitl-with-realflight.html ·
[22] https://oscarliang.com/fpv-simulator/ ·
[23] https://www.dji.com/downloads/softwares/dji-flightsimulator-launcher ·
[24] https://github.com/google-deepmind/mujoco_menagerie ·
[25] https://github.com/rtlopez/esp-fc ·
[26] https://docs.espressif.com/projects/espressif-esp-drone/ ·
[27] https://ardupilot.org/dev/docs/esp32-autopilot.html
