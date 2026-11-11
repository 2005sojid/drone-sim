# Другие симуляторы и чего не хватает drone-sim

[English version](alternatives.md)

Проверено 11.11.2026 по страницам самих проектов (ссылки в конце). Активность и лицензии
меняются; где страница этого не говорила, написано «не проверено».

## Кто ещё есть

| Симулятор | Для чего | Физика | Картинка | Настоящая прошивка в контуре | ROS | Лицензия, цена | Состояние (ноябрь 2026) |
|---|---|---|---|---|---|---|---|
| AirSim (Microsoft) | исследования CV | своя + Unreal | Unreal 4 | PX4, ArduPilot | ROS 1/2 | MIT | Microsoft прекратила работу в 2022 [1] |
| Colosseum | форк AirSim | та же | Unreal 5 | PX4, ArduPilot | ROS 2 | MIT | в архиве с июля 2026 [2] |
| Cosys-AirSim | форк AirSim, больше датчиков | та же | Unreal 5 | PX4, ArduPilot | ROS 2 | MIT | поддерживается, релизы 2025 [3] |
| Project AirSim (IAMAI) | автономность, CV | своя | Unreal 5 | PX4 SITL/HITL, ArduPilot | ROS 2 | MIT | вышла v1.0 [4] |
| Gazebo + PX4 / ArduPilot | эталонный SITL | DART | Ogre 2 | полный SITL, настоящий EKF | родной ROS 2 | Apache 2 | Jetty LTS, 2025–2030 [5][6]; в первую очередь Linux |
| ArduPilot SITL | разработка прошивки | встроенная или внешняя (JSON) | нет или внешняя | настоящий ArduPilot, EKF3, повтор логов | через MAVROS | GPL | активен [7][8] |
| PX4 SIH | разработка прошивки | внутри PX4 | минимальная | SITL и HITL на настоящем контроллере | через uXRCE | BSD | поддерживается [9] |
| gym-pybullet-drones | обучение с подкреплением | PyBullet, downwash | простая | Betaflight SITL | — | MIT | активен [10] |
| RotorPy | оценка состояния, управление, RL | Python, сопротивление винтов, ветер | простая камера | — | — | MIT | активен [11] |
| Crazyflow | дифференцируемый RL | JAX, MuJoCo для контактов | MuJoCo | — (модели подогнаны под полёты) | — | MIT | новый, 2026 [12] |
| Aerial Gym | RL на GPU | Isaac Gym | глубина и лидар лучами | — | — | открытая (лицензия не проверена) | v2.0, 2026 [13] |
| Isaac Sim + Pegasus | фотореализм, RL, SITL | PhysX | RTX | PX4; ArduPilot экспериментально | ROS 2 | Apache 2 (часть закрыта) | активен [14][15] |
| OmniDrones | RL на GPU | Isaac Sim | RTX | — | — | MIT | заброшен с 2024 [16] |
| Flightmare / FlightGoggles | RL, фотореализм | своя | Unity | на ROS | ROS 1 | MIT | заброшены (Flightmare: 2023) [17] |
| Webots | обучение | ODE | своя | ArduPilot SITL | ROS 2 (Crazyflie, Mavic) | Apache 2 | R2025a, ночные сборки [18] |
| CrazySim | рои Crazyflie | Gazebo | Ogre 2 | настоящая прошивка Crazyflie | по желанию | MIT/GPL | активен, flow deck добавлен в 2026 [19] |
| Parrot Sphinx | приложения для ANAFI | физика Unreal | Unreal | настоящая прошивка Parrot | — | бесплатно, только ANAFI | поддерживается [20] |
| RealFlight Evolution | тренировка пилота | закрытая, подробная | своя | ArduPilot через RealFlight Link | — | платный | активен [21] |
| Liftoff, VelociDrone, Uncrashed | тренировка FPV | закрытая | Unity / Unreal | — | — | ~$10–25 | активны [22] |
| DJI Flight Simulator | тренировка пилота DJI | закрытая | | — | — | — | закрыт в июне 2024 [23] |

В MuJoCo Menagerie есть модели Skydio X2 и Crazyflie 2, но только корпуса: без моторов,
винтов и полётного контроллера [24].

## Чем drone-sim отличается

- **Физика берётся из списка деталей и сверена со стендовыми замерами.** Сопротивление
  обмотки и ток холостого хода мотора, потери ESC на частичном газе, просадка и температура
  батареи, нагрев и сгорание. В исследовательских симуляторах тяга = k·об², плюс
  запаздывание мотора первого порядка. RealFlight и FPV-игры моделируют силовую часть, но
  закрыто и без сверки с опубликованными стендовыми данными.
- **Конструктор**: характеристики из магазина → диапазоны → проверка электроники (MOSFET,
  который не открывается от пина 3,3 В; ESP32, который перезагружается при просадке) →
  пробный полёт. Ни один симулятор из таблицы так не делает; калькуляторы вроде eCalc
  делают часть этого.
- **CV работает со временем той платы, на которой будет работать** (от ESP32 до Jetson и
  Hailo, с потреблением от батареи), и классическое CV сравнено с YOLO в этих рамках.
  Остальные считают вычисления бесплатными.
- **Зарядный док**, который оценивается по контактам MuJoCo, в твоей комнате из YAML и
  фото пола.
- **Работает прямо в Windows, ставится через `pip install`, идёт на ноутбуке.** Gazebo,
  Isaac и CrazySim — в первую очередь Linux; симуляторы на Unreal — большие сборки.

Где он не впереди, честно:

- Полётный контроллер написан заново, а SITL-симуляторы гоняют настоящую прошивку.
- Ошибки датчиков накладываются на оценку состояния, а не на сырые отсчёты IMU, которые
  проходят через настоящий EKF.
- Картинка от MuJoCo, сильно отстаёт от Unreal 5, RTX и Gaussian splats.
- Замкнутый контур ещё не сверен с настоящим полётом.

## Чего не хватает, по важности для этого проекта

Цель: дрон на ESP32 за $50–200, который по CV садится на свой зарядный док, а потом следит
за объектами. Дешёвый дрон на ESP32, скорее всего, будет работать на **esp-fc**
(совместима с Betaflight) или на **ESP-Drone** от Espressif (из прошивки Crazyflie)
[25][26]; ArduPilot на ESP32-S3 пока экспериментальный [27]. От этого зависит, что значит
«прошивка в контуре» здесь.

**Сначала (P1)**

1. **Настоящая прошивка ESP32 в контуре.** Подавать ей сырые отсчёты IMU по UDP или
   последовательному порту и брать её команды моторам (так делает gym-pybullet-drones с
   Betaflight, CrazySim — с прошивкой Crazyflie, PX4 SIH — как HITL). Так проверяется код,
   который действительно полетит.
2. **ArduPilot SITL через его JSON-интерфейс** (шаг 4 в плане). Вместе с ним приходят
   настоящий EKF3, MAVLink, Mission Planner / QGroundControl, логи `.bin` и их повтор;
   эталон для профилей с Pi и Jetson.
3. **Сырой IMU** (шум, уход смещения, масштаб, насыщение, частота, наложение спектров),
   **вибрация** от моторов и разбалансированного винта, **магнитометр**, который сбивает ток
   моторов (`SIM_VIB_FREQ` в ArduPilot, шум IMU в Gazebo). Дешёвые IMU класса MPU6050 на
   коллекторном микро отказывают именно так, и пункту 1 это нужно.
4. **Лог каждого шага с повтором и графиками**, лучше в формате blackbox Betaflight, чтобы
   его читали Blackbox Explorer и PID Toolbox. Тогда одни и те же графики строятся для
   настоящего полёта и для симуляции — лучшая проверка реалистичности.
5. **Движущиеся объекты**: люди, животные, предметы на траекториях (actors в Gazebo, люди в
   Isaac). Они нужны для слежения за объектами (шаг 3 в плане).

**Потом (P2)**

6. MAVLink или MSP на `Vehicle`, чтобы скрипты переходили на настоящий дрон без изменений.
7. Маленькие датчики расстояния лучами MuJoCo: VL53L1X, VL53L5CX 8×8, multi-ranger как у
   Crazyflie. Это те датчики глубины, которые может нести дрон на ESP32.
8. Рандомизация домена одним переключателем (текстуры, свет, параметры камеры, физика на
   каждый полёт). Частично уже есть: миры по seed, рандомизированные кадры для YOLO.
9. Обёртка Gymnasium для одного дрона. Массово-параллельное обучение на GPU с этой
   CPU-физикой и электрикой не сочетается.
10. Более фотореалистичная копия твоей комнаты, например Gaussian splat; важнее для
    слежения на YOLO, чем для ArUco.
11. Файлы сценариев с проверками «прошёл / не прошёл» (как autotest в ArduPilot);
    пакетные прогоны и статистика уже есть.
12. Особенности ESP32-CAM / OV2640: rolling shutter, низкая и неровная частота кадров.
    Rolling shutter не моделируется.

**Позже (P3)**

13. Мост в ROS 2 (на Windows неудобно; только если ROS понадобится).
14. Несколько дронов сразу.
15. Больше аэродинамики: прирост подъёмной силы при движении (translational lift), взмах
    лопастей сверх линейного сопротивления винтов, эффект потолка и стен рядом с доком.
16. Погода (дождь, туман, капли на объективе), большая местность и карты.
17. Event-камеры, радар, полноценный лидар.
18. Веб- или удалённый интерфейс.
19. Задержка FPV-очков и OSD (автономному дрону с доком не нужны).

## Источники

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
