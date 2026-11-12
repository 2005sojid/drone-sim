"""How sure are we? Monte Carlo over the estimated parameters, and a test flight.

Each estimated number (motor resistance from its size, prop coefficients from their class,
battery resistance, frame mass...) is drawn from a log-normal distribution with its
uncertainty, the whole calculator runs on every draw, and the report quotes the 10th-90th
percentile range. Given (measured) values stay fixed. Parameters are drawn independently,
so the range is a plain, not a worst-case, spread.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from drone_sim.build.assemble import Assembly
from drone_sim.calc import Performance, analyze
from drone_sim.config import ConfigError


@dataclass(frozen=True)
class Spread:
    p10: float
    p50: float
    p90: float

    @classmethod
    def of(cls, values) -> Spread:
        a = np.asarray([v for v in values if math.isfinite(v)], dtype=float)
        if a.size == 0:
            return cls(math.inf, math.inf, math.inf)
        p10, p50, p90 = np.percentile(a, [10, 50, 90])
        return cls(float(p10), float(p50), float(p90))


def sample_factors(asm: Assembly, n: int, seed: int = 0) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    keys = asm.uncertain_keys()
    return [{k: float(math.exp(rng.normal(0.0, asm.est[k].rel))) for k in keys} for _ in range(n)]


def _one(args) -> Performance | None:
    asm, factors, ambient_c = args
    try:
        cfg = asm.profile(factors)
    except ConfigError:  # an extreme draw can make the profile invalid: counted as skipped
        return None
    return analyze(cfg, ambient_c)


def monte_carlo(
    asm: Assembly, n: int = 40, seed: int = 0, ambient_c: float = 25.0, workers: int | None = None
) -> list[Performance]:
    jobs = [(asm, f, ambient_c) for f in sample_factors(asm, n, seed)]
    workers = workers if workers is not None else min(8, os.cpu_count() or 1)
    if workers <= 1 or n < 8:
        results = [_one(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_one, jobs, chunksize=max(1, n // (workers * 2))))
    return [r for r in results if r is not None]


@dataclass(frozen=True)
class Spreads:
    thrust_to_weight: Spread
    hover_throttle: Spread
    hover_power_w: Spread
    hover_current_a: Spread
    flight_time_min: Spread
    max_current_a: Spread
    max_motor_current_a: Spread
    hover_motor_c: Spread
    mass_g: Spread
    samples: int

    @classmethod
    def of(cls, perfs: list[Performance]) -> Spreads:
        def s(attr, scale=1.0):
            return Spread.of([getattr(p, attr) * scale for p in perfs])

        return cls(
            thrust_to_weight=s("thrust_to_weight"),
            hover_throttle=s("hover_throttle"),
            hover_power_w=s("hover_power_w"),
            hover_current_a=s("hover_current_a"),
            flight_time_min=s("flight_time_min"),
            max_current_a=s("max_current_a"),
            max_motor_current_a=s("max_motor_current_a"),
            hover_motor_c=s("hover_motor_c"),
            mass_g=s("mass_kg", 1000.0),
            samples=len(perfs),
        )


# ---- test flight -------------------------------------------------------------------------


@dataclass
class FlightResult:
    passed: bool
    mode: str  # flight mode used
    reached_altitude: bool
    crashed: bool
    crash_reason: str
    brownouts: int
    hover_tilt_std_deg: float
    hover_alt_std_m: float
    saturated_share: float  # share of control steps with the mixer out of headroom
    min_voltage: float
    used_mah: float
    max_motor_c: float
    events: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


class _TestPilot:
    """A human-like pilot for drones without altitude hold: watches the height and moves
    the throttle stick, with a quarter-second reaction time."""

    def __init__(self, dt: float, delay_s: float = 0.25) -> None:
        self.buf: list[tuple[float, float]] = []
        self.delay = delay_s
        self.dt = dt
        self.trim = 0.0
        self.last = 0.0

    def throttle(self, now: float, altitude: float, climb: float, target: float) -> float:
        self.buf.append((altitude, climb))
        lag = int(self.delay / self.dt)
        alt, vz = self.buf[-lag - 1] if len(self.buf) > lag else self.buf[0]
        self.buf = self.buf[-(lag + 2) :]
        # Gentle, as a person with a reaction lag has to be. The trim is the pilot learning
        # where the stick really hovers (cold air, a heavy or a light build: the stick centre
        # is only the flight controller's guess); it is only learned near the target, so the
        # climb does not wind it up. The stick moves at most full travel per second, which
        # also makes a takeoff gentle rather than a punch.
        err = target - alt
        if abs(err) < 0.4 and abs(vz) < 0.25:
            self.trim = float(np.clip(self.trim + 0.03 * err * self.dt, -0.12, 0.12))
        want = float(np.clip(0.5 + self.trim + 0.06 * err - 0.10 * vz, 0.3, 0.7))
        step = 1.0 * self.dt
        self.last = float(np.clip(want, self.last - step, self.last + step))
        return self.last


HALF_PACK_SOC = 0.5  # the second test sortie starts here
# The test flight is not flown by a controller that knows the drone exactly, in still air:
# the real one is tuned from guessed mass, inertia and thrust, and flies in a draught.
TEST_MODEL_ERROR = 0.15  # each of mass, inertia, thrust off by up to +-15 %
TEST_WIND_MPS = 2.0  # a light breeze outdoors, a fan or a draught indoors


def flight_test(
    cfg,
    seed: int = 0,
    wind_mps: float = TEST_WIND_MPS,
    ambient_c: float = 25.0,
    model_error: float = TEST_MODEL_ERROR,
):
    """Take off, hover, do roll / pitch / yaw moves, land; then take off again on a
    half-drained pack and hover. Realistic sensors, a breeze, and a flight controller
    whose model of the drone is off by up to ``model_error``."""
    from drone_sim.fc.controller import FlightMode, ModelError, Sticks
    from drone_sim.physics.wind import WindConfig
    from drone_sim.vehicle import Vehicle

    err = ModelError.random(model_error, seed) if model_error else None
    v = Vehicle(
        cfg, wind=WindConfig(speed_mps=wind_mps), seed=seed, ambient_c=ambient_c, model_error=err
    )
    alt_hold = FlightMode.ALT_HOLD in v.fc.available_modes
    pilot = _TestPilot(v.dt)
    target = 1.0
    tilts, alts, sat, volts = [], [], [], []
    problems: list[str] = []

    def fly(seconds: float, roll=0.0, pitch=0.0, yaw=0.0, record=False, alt_target=None):
        nonlocal target
        if alt_target is not None:
            target = alt_target
        steps = max(1, round(seconds / v.dt))
        for _ in range(steps):
            st = v.state
            thr = 0.5 if alt_hold else pilot.throttle(st.time, st.altitude, st.velocity[2], target)
            v.set_sticks(Sticks(roll=roll, pitch=pitch, yaw=yaw, throttle=thr))
            v.step()
            st = v.state
            volts.append(st.battery_voltage)
            if record:
                tilts.append(math.degrees(max(abs(st.euler[0]), abs(st.euler[1]))))
                alts.append(st.altitude)
                sat.append(v.fc.telemetry.get("rp_scale", 1.0) < 0.999)
            if st.crashed or not v.fc.armed:
                return False
        return True

    def lift_off() -> bool:
        if alt_hold:
            v.set_sticks(Sticks(throttle=0.5))
            v.takeoff(target)
        else:
            v.set_mode(FlightMode.ANGLE)
            v.arm()
        return fly(6.0)

    ok = lift_off()
    reached = abs(v.state.altitude - target) < 0.3 and not v.state.crashed
    if ok and reached:
        ok = fly(6.0, record=True)
    if ok and reached:
        for roll, pitch, yaw in ((0.5, 0, 0), (-0.5, 0, 0), (0, 0.5, 0), (0, -0.5, 0), (0, 0, 0.6)):
            ok = fly(1.0, roll, pitch, yaw) and fly(1.5)
            if not ok:
                break
    if ok and reached:
        if alt_hold:
            v.land()
            for _ in range(int(12 / v.dt)):
                v.set_sticks(Sticks(throttle=0.5))
                v.step()
                if not v.fc.armed or v.state.crashed:
                    break
        else:
            fly(3.0, alt_target=0.0)
            v.disarm()
            fly(1.0)
    st = v.state
    events = [t for _, t in v.fc.messages]
    brownouts, crashed, crash_reason = v.sim.brownouts, st.crashed, st.crash_reason
    used_mah, max_motor_c = st.battery_used_mah, float(np.max(st.motor_temp_c))
    late_ok = True
    if reached and not crashed:
        # Second sortie: the same drone halfway through its pack. The battery sags more as it
        # drains, so a supply that is fine on a fresh pack can reset the controller here.
        v = Vehicle(
            cfg,
            wind=WindConfig(speed_mps=wind_mps),
            seed=seed + 1,
            ambient_c=ambient_c,
            model_error=err,
        )
        v.sim.battery.soc = HALF_PACK_SOC
        pilot, target = _TestPilot(v.dt), 1.0
        late_ok = lift_off() and fly(8.0)
        late = v.state
        late_ok = late_ok and abs(late.altitude - target) < 0.3
        brownouts += v.sim.brownouts
        events += [f"[half pack] {t}" for _, t in v.fc.messages]
        if late.crashed:
            crashed, crash_reason = True, f"{late.crash_reason} (half pack)"
        max_motor_c = max(max_motor_c, float(np.max(late.motor_temp_c)))
    tilt_std = float(np.std(tilts)) if tilts else math.inf
    alt_std = float(np.std(alts)) if alts else math.inf
    sat_share = float(np.mean(sat)) if sat else 1.0
    if not reached:
        problems.append("did not reach 1 m")
    if crashed:
        problems.append(f"crashed ({crash_reason})")
    if brownouts:
        problems.append(f"{brownouts} brownout reset(s) of the flight controller")
    elif not late_ok:
        problems.append("could not hover on a half-drained battery")
    if tilts and tilt_std > 3.0:
        problems.append(f"wobbly hover (tilt std {tilt_std:.1f} deg)")
    if sat and sat_share > 0.2:
        problems.append(f"motors out of headroom {sat_share:.0%} of the hover")
    return FlightResult(
        passed=not problems,
        mode=("ALT_HOLD (auto)" if alt_hold else "ANGLE (test pilot on the throttle)")
        + (f", {wind_mps:g} m/s wind" if wind_mps else "")
        + (f", FC model off by up to {model_error:.0%}" if model_error else ""),
        reached_altitude=reached,
        crashed=crashed,
        crash_reason=crash_reason,
        brownouts=brownouts,
        hover_tilt_std_deg=tilt_std,
        hover_alt_std_m=alt_std,
        saturated_share=sat_share,
        min_voltage=float(min(volts)) if volts else st.battery_voltage,
        used_mah=used_mah,
        max_motor_c=max_motor_c,
        events=events,
        problems=problems,
    )
