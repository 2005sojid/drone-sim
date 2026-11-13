"""What the flight controller believes, as opposed to what is true.

A real FC never knows its exact state: it fuses an IMU, a barometer, GPS or optical flow in
an EKF. Rather than simulating every raw sensor and a full EKF, we model the *errors of the
fused estimate*, which is what actually affects flight. Each error is a Gauss-Markov
process (random, but correlated in time, like a real drifting estimate):

* attitude: a fraction of a degree, slowly wandering (makes a drone in ANGLE mode drift);
* gyro: white noise on the measured rotation rate;
* altitude: barometer wander of ~0.1-0.3 m, or centimetres under a rangefinder;
* horizontal velocity: GPS (EKF-fused, a few cm/s) or optical flow (error grows with height);
* horizontal position: GPS wander of ~0.5-1 m, or dead-reckoning drift with optical flow.

``ideal=True`` turns all of this off (handy for testing control logic).
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from drone_sim.config import SensorsConfig
from drone_sim.physics.world import DroneState

# Residual vertical accelerometer bias after calibration (MPU6050 class), 1 sigma [E].
INERTIAL_BIAS_MPS2 = 0.08
# Gyro z bias left after the at-rest calibration (MPU6050 class), and how slowly it wanders
# with temperature [E]: integrated, it is the heading error of a drone with no compass.
GYRO_BIAS_DPS = 0.05
GYRO_BIAS_TAU_S = 300.0
# ToF rangefinder (VL53L1X class): mostly a surface-dependent offset (+-20-25 mm in the
# datasheet), plus a little noise per 20 ms sample [DS]+[E].
RANGE_BIAS_M = 0.015
RANGE_NOISE_M = 0.008
# On the ground the estimate stops moving (PX4 / the Crazyflie's EKF fuse zero velocity
# while landed): below this speed, touching something, the drift is held.
ZUPT_SPEED_MPS = 0.05


class _GaussMarkov:
    """Correlated noise with standard deviation ``sigma`` and correlation time ``tau``."""

    def __init__(self, sigma, tau: float, size: int, rng: np.random.Generator):
        """``sigma``: one value for all axes, or one per axis."""
        self.sigma = np.broadcast_to(np.asarray(sigma, dtype=float), (size,)).copy()
        self.tau, self.rng = tau, rng
        self.active = bool(np.any(self.sigma > 0))
        self.value = rng.standard_normal(size) * self.sigma if self.active else np.zeros(size)

    def step(self, dt: float) -> np.ndarray:
        if not self.active:
            return self.value
        a = math.exp(-dt / self.tau)
        self.value = a * self.value + math.sqrt(1 - a * a) * self.sigma * self.rng.standard_normal(
            self.value.shape
        )
        return self.value


def _small_rotation(rotvec: np.ndarray) -> np.ndarray:
    """Rotation matrix for a small rotation vector (Rodrigues)."""
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-12:
        return np.eye(3)
    k = rotvec / angle
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx


def _matrix_to_quat(r: np.ndarray) -> np.ndarray:
    tr = np.trace(r)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(r)))
        if i == 0:
            s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
            q = [
                (r[2, 1] - r[1, 2]) / s,
                0.25 * s,
                (r[0, 1] + r[1, 0]) / s,
                (r[0, 2] + r[2, 0]) / s,
            ]
        elif i == 1:
            s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
            q = [
                (r[0, 2] - r[2, 0]) / s,
                (r[0, 1] + r[1, 0]) / s,
                0.25 * s,
                (r[1, 2] + r[2, 1]) / s,
            ]
        else:
            s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
            q = [
                (r[1, 0] - r[0, 1]) / s,
                (r[0, 2] + r[2, 0]) / s,
                (r[1, 2] + r[2, 1]) / s,
                0.25 * s,
            ]
    q = np.array(q)
    return q / np.linalg.norm(q)


class StateEstimator:
    def __init__(
        self, cfg: SensorsConfig, seed: int = 0, ideal: bool = False, sensor_height_m: float = 0.0
    ) -> None:
        self.cfg = cfg
        self.ideal = ideal
        # The rangefinder and the flow sensor sit under the body, this far above the feet
        # (``altitude``): their range limits and focus distance apply to their own height.
        self.sensor_height = sensor_height_m
        self.rng = np.random.default_rng(seed)
        r = self.rng
        # Heading (magnetometer) is much worse than tilt (gravity), on every axis's own scale.
        tilt, heading = math.radians(cfg.attitude_noise_deg), math.radians(cfg.heading_noise_deg)
        self._att = _GaussMarkov([tilt, tilt, heading], 20.0, 3, r)
        self._baro = _GaussMarkov(cfg.baro_noise_m, 15.0, 1, r)
        self._vz = _GaussMarkov(0.04, 1.0, 1, r)
        self._gps_pos = _GaussMarkov(cfg.gps_pos_noise_m, 30.0, 2, r)
        self._gps_vel = _GaussMarkov(cfg.gps_vel_noise_mps, 1.5, 2, r)
        self._flow_vel = _GaussMarkov(1.0, 0.5, 2, r)  # scaled by height below
        self._flow_drift = np.zeros(2)
        self._range_bias = _GaussMarkov(RANGE_BIAS_M, 60.0, 1, r)
        self._range_noise = 0.0  # held with the 50 Hz sample
        self._range_seen = float("nan")
        self._gyro_bias = _GaussMarkov(math.radians(GYRO_BIAS_DPS), GYRO_BIAS_TAU_S, 1, r)
        self._heading_drift = 0.0  # rad, the integrated gyro bias (no magnetometer)
        # No barometer, above the rangefinder: height from the accelerometer alone.
        self._inertial = None  # [bias m/s^2, velocity error m/s, height error m]
        self._last_t: float | None = None

    @property
    def velocity_source(self) -> str:
        return self.cfg.velocity_source

    def _rangefinder_ok(self, altitude: float) -> bool:
        reach = altitude + self.sensor_height
        return self.cfg.rangefinder_max_m > 0.0 and reach < self.cfg.rangefinder_max_m

    def _height_below(self, truth: DroneState) -> float:
        """Height of the feet above whatever is under the drone (a table, the dock), as the
        rangefinder sees it; the floor's height where the ray found nothing."""
        rng = truth.range_down
        if not math.isfinite(rng):
            return truth.altitude
        rest = truth.position[2] - truth.altitude  # body origin above the feet
        return rng * max(truth.rotation[2, 2], 0.0) - rest

    def estimate(self, truth: DroneState) -> DroneState:
        if self.ideal:
            return truth
        t = truth.time
        dt = 0.0 if self._last_t is None else max(t - self._last_t, 0.0)
        self._last_t = t
        c = self.cfg

        # Attitude: true rotation perturbed by a small, slowly wandering error.
        att_err = self._att.step(dt) if dt else self._att.value
        resting = truth.in_contact and float(np.linalg.norm(truth.velocity)) < ZUPT_SPEED_MPS
        if not c.magnetometer:
            # No compass: the heading is the integral of the gyro's bias, unbounded. (The
            # gyro is recalibrated at rest, as FCs do at boot, so on the ground it holds.)
            bias = float(self._gyro_bias.step(dt)[0]) if dt else float(self._gyro_bias.value[0])
            if not resting:
                self._heading_drift += bias * dt
            att_err = att_err.copy()
            att_err[2] = self._heading_drift
        rot_err = _small_rotation(att_err)
        rot = rot_err @ truth.rotation
        quat = _matrix_to_quat(rot)
        w, x, y, z = quat
        euler = np.array(
            [
                math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
                math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
                math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
            ]
        )
        gyro = truth.angular_velocity + self.rng.standard_normal(3) * math.radians(c.gyro_noise_dps)

        # Vertical: rangefinder close to the ground, barometer above it.
        # (Random draws stay in their original order: baro, rangefinder, vz.)
        alt_err = float(self._baro.step(dt)[0]) if dt else float(self._baro.value[0])
        below = self._height_below(truth)
        in_range = self._rangefinder_ok(below)
        if in_range:
            # The rangefinder measures down to what is under it: over a table the height
            # reads 0.75 m less, and a height hold climbs (as real ToF-held drones do).
            if truth.range_down != self._range_seen:  # a new 50 Hz sample
                self._range_seen = truth.range_down
                self._range_noise = RANGE_NOISE_M * float(self.rng.standard_normal())
            bias = float(self._range_bias.step(dt)[0]) if dt else float(self._range_bias.value[0])
            alt_err = below - truth.altitude + bias + self._range_noise
            self._inertial = None
        vz_err = float(self._vz.step(dt)[0] if dt else self._vz.value[0])
        if not in_range and not c.baro and c.rangefinder_max_m > 0:
            # Nothing measures height up here: the accelerometer's residual bias (~0.08 m/s^2
            # after calibration, MPU6050 class) integrates twice, a drift that grows ~t^2.
            if self._inertial is None:
                self._inertial = [INERTIAL_BIAS_MPS2 * float(self.rng.standard_normal()), 0.0, 0.0]
            b = self._inertial
            b[1] += b[0] * dt
            b[2] += b[1] * dt
            alt_err, vz_err = b[2], vz_err + b[1]
        vz = truth.velocity[2] + vz_err

        # Horizontal velocity and position.
        if c.velocity_source == "gps":
            vel_xy, pos_xy = self._gps(truth, dt)
        elif c.velocity_source == "flow":
            vel_xy, pos_xy = self._flow(truth, rot_err, dt)
        elif c.velocity_source == "gps+flow":
            # The EKF weighs each velocity by its noise: flow wins low down, GPS up high.
            vel_g, pos_xy = self._gps(truth, dt)
            vel_f, sigma_f = self._flow_sample(truth, rot_err, dt)
            var_g = c.gps_vel_noise_mps**2
            w = var_g / (var_g + sigma_f**2)
            vel_xy = w * vel_f + (1.0 - w) * vel_g
        else:  # IMU only: no horizontal estimate; the FC does not use one (ANGLE / ALT_HOLD)
            vel_xy, pos_xy = truth.velocity[:2], truth.position[:2]
        if resting:  # zero-velocity update: standing still, the estimate knows it
            vel_xy = truth.velocity[:2]

        position = np.array([pos_xy[0], pos_xy[1], truth.position[2] + alt_err])
        velocity = np.array([vel_xy[0], vel_xy[1], vz])
        return dataclasses.replace(
            truth,
            position=position,
            velocity=velocity,
            velocity_body=rot.T @ velocity,
            quaternion=quat,
            rotation=rot,
            euler=euler,
            angular_velocity=gyro,
            altitude=truth.altitude + alt_err,
        )

    def _gps(self, truth: DroneState, dt: float) -> tuple[np.ndarray, np.ndarray]:
        # The EKF fuses delayed 10 Hz GPS fixes with the IMU, so its output is not late:
        # what is left is a slowly wandering position error and a small velocity error.
        pos_err = self._gps_pos.step(dt) if dt else self._gps_pos.value
        vel_err = self._gps_vel.step(dt) if dt else self._gps_vel.value
        return truth.velocity[:2] + vel_err, truth.position[:2] + pos_err

    def _flow(self, truth: DroneState, rot_err: np.ndarray, dt: float):
        if truth.in_contact and float(np.linalg.norm(truth.velocity)) < ZUPT_SPEED_MPS:
            # On the floor or the dock: the drift holds (it was integrating 0.15 m/s of
            # out-of-focus noise: metres while it sat charging).
            return truth.velocity[:2].copy(), truth.position[:2] + self._flow_drift
        vel_xy, _ = self._flow_sample(truth, rot_err, dt)
        self._flow_drift += (vel_xy - truth.velocity[:2]) * dt  # integrated: it drifts
        return vel_xy, truth.position[:2] + self._flow_drift

    def _flow_sample(self, truth: DroneState, rot_err: np.ndarray, dt: float):
        """The flow sensor's velocity (world x, y) and its error's size (m/s, 1 sigma)."""
        c = self.cfg
        below = self._height_below(truth)
        height = below + self.sensor_height  # of the sensor above what it looks at
        if not self._rangefinder_ok(below):
            sigma = 0.5  # above the rangefinder's range the flow cannot be scaled
        elif height < c.flow_min_m:
            sigma = 0.15  # closer than the lens can focus (PMW3901: ~8 cm)
        else:
            sigma = 0.02 + c.flow_noise_per_m * height
        # Flow measures velocity in the body frame; the FC turns it into world axes with
        # its *estimated* attitude, so the heading error rotates the velocity too.
        vel = (rot_err @ truth.velocity)[:2]
        vel_xy = vel + (self._flow_vel.step(dt) if dt else self._flow_vel.value) * sigma
        return vel_xy, sigma
