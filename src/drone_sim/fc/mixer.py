"""Mixer: turns "total thrust + three torques" into motor thrusts, then throttles.

When the request is impossible (a motor would need more than 100 % or less than idle),
priorities are the same as in PX4/Betaflight: keep roll/pitch first, then collective
thrust, and give yaw only what headroom is left. That is why a quad stays level even when
you slam the throttle.
"""

from __future__ import annotations

import numpy as np

from drone_sim.fastmath import clip
from drone_sim.physics.airframe import Airframe
from drone_sim.physics.propulsion import RotorModel


class UncontrollableLayoutError(ValueError):
    """The motors cannot produce thrust plus all three torques independently."""


def check_allocation(allocation: np.ndarray) -> np.ndarray:
    """Raise if a layout cannot be flown; returns the collective-thrust share per motor."""
    if np.linalg.matrix_rank(allocation, tol=1e-9 * float(np.abs(allocation).max())) < 4:
        axes = ("thrust", "roll", "pitch", "yaw")
        dead = [a for a, row in zip(axes, allocation, strict=True) if np.allclose(row, 0)]
        why = f"no {', '.join(dead)} control" if dead else "two axes are coupled"
        raise UncontrollableLayoutError(
            f"the motor layout cannot control all axes ({why}): e.g. all props spin the same "
            "way (no yaw), or all motors sit on one line (no roll or pitch)"
        )
    share = np.linalg.pinv(allocation)[:, 0]
    if np.any(share <= 1e-9):
        raise UncontrollableLayoutError(
            "the motor layout cannot hover level: some motors would need negative thrust "
            "(the centre of mass is outside the motors, or the layout is lopsided)"
        )
    return share


class Mixer:
    def __init__(self, airframe: Airframe, rotors: RotorModel, idle_throttle: float) -> None:
        self.rotors = rotors
        self.idle_throttle = idle_throttle
        self.allocation = airframe.allocation_matrix(rotors.torque_to_thrust)
        check_allocation(self.allocation)
        # Least-norm solution: for a quad it is the exact inverse; with more motors the
        # load is shared as evenly as the geometry allows.
        self.inverse = np.linalg.pinv(self.allocation)
        # How collective thrust splits between motors (1/n each on a symmetric frame).
        self.share = self.inverse[:, 0].copy()
        self.restore()

    def restore(self) -> None:
        """All motors in the allocation again (a rebooted FC has forgotten any failure)."""
        self.inverse = np.linalg.pinv(self.allocation)
        self.share = self.inverse[:, 0].copy()
        self.failed = np.zeros(self.allocation.shape[1], dtype=bool)
        self._ok: np.ndarray | None = None  # the motors still turning, once one has stopped

    def opposite(self, motor: int) -> int | None:
        """The motor diametrically opposite ``motor`` with the other spin, if there is one."""
        y, x = self.allocation[1], -self.allocation[2]
        spin = self.allocation[3]
        d = np.hypot(x + x[motor], y + y[motor])
        j = int(np.argmin(d))
        tol = 0.02 * float(np.hypot(x[motor], y[motor]))
        return j if j != motor and d[j] <= tol and spin[j] * spin[motor] < 0 else None

    def remove(self, motor: int) -> list[int]:
        """Fly on without ``motor`` (it has stopped), as PX4's CA_FAILURE_MODE 1: the motor
        opposite it is stopped too, so the rest stay symmetric with no yaw bias (on a hexa:
        four motors). A hexa with only the failed one gone cannot hold all axes (Du, Quan &
        Cai 2013). Returns the motors taken out; empty if the rest cannot fly (a quad)."""
        out = [motor]
        opp = self.opposite(motor)
        if opp is not None and not self.failed[opp]:
            out.append(opp)
        failed = self.failed.copy()
        failed[out] = True
        alloc = self.allocation.copy()
        alloc[:, failed] = 0.0
        tol = 1e-9 * float(np.abs(alloc).max())
        if np.linalg.matrix_rank(alloc[:3], tol=tol) < 3:
            return []  # thrust, roll and pitch are no longer independent
        if np.linalg.matrix_rank(alloc, tol=tol) == 4:
            inverse = np.linalg.pinv(alloc)
        else:
            # Yaw is lost (a hexa on four: opposite motors spin opposite ways, so turning
            # would roll it). Hold thrust, roll and pitch; the heading drifts, as PX4 warns.
            inverse = np.zeros_like(self.inverse)
            inverse[:, :3] = np.linalg.pinv(alloc[:3])
        share = inverse[:, 0]
        if np.any(share[~failed] <= 1e-9):
            return []
        self.failed, self.inverse = failed, inverse
        self.share = np.where(failed, 0.0, share)
        self._ok = ~failed
        return out

    def thrust_limits(self, voltage: float) -> tuple[float, float]:
        f_min = float(self.rotors.thrust(self.rotors.steady_omega(self.idle_throttle, voltage)))
        return f_min, self.rotors.max_thrust(voltage)

    def mix(self, collective: float, torque: np.ndarray, voltage: float) -> tuple[np.ndarray, dict]:
        """Returns ESC throttles (one per motor) and a dict describing saturation."""
        f_min, f_max = self.thrust_limits(voltage)
        ok = self._ok
        # With a stopped motor the limits below hold for the others only (it gets idle).
        inv = self.inverse if ok is None else self.inverse[ok]
        share = self.share if ok is None else self.share[ok]
        d_rp = inv @ np.array([0.0, torque[0], torque[1], 0.0])
        d_yaw = inv @ np.array([0.0, 0.0, 0.0, torque[2]])

        # The largest roll/pitch scale s <= 1 for which some collective c still fits every
        # motor: f_min <= c*share_i + s*d_i <= f_max. For every pair (i, j) that needs
        # f_max/share_j - f_min/share_i >= s * (d_j/share_j - d_i/share_i). Scaling keeps the
        # torque's direction (a lopsided frame with an uneven share included).
        r = d_rp / share
        k = r[None, :] - r[:, None]  # [i, j] = d_j/share_j - d_i/share_i
        room = f_max / share[None, :] - f_min / share[:, None]
        tight = k > 1e-12
        rp_scale = 1.0
        if np.any(tight):
            rp_scale = float(np.clip(np.min(room[tight] / k[tight]), 0.0, 1.0))
        d_rp = d_rp * rp_scale

        # Collective along the share vector, as large as fits between the limits.
        lo = float(np.max((f_min - d_rp) / share))
        hi = float(np.min((f_max - d_rp) / share))
        base_clamped = min(max(collective, lo), hi)
        f = base_clamped * share + d_rp

        yaw_scale = 1.0
        for fi, dy in zip(f, d_yaw, strict=True):
            if dy > 1e-12:
                yaw_scale = min(yaw_scale, (f_max - fi) / dy)
            elif dy < -1e-12:
                yaw_scale = min(yaw_scale, (f_min - fi) / dy)
        yaw_scale = max(yaw_scale, 0.0)
        f = clip(f + yaw_scale * d_yaw, f_min, f_max)
        if ok is not None:
            full = np.full(len(ok), f_min)
            full[ok] = f
            f = full

        throttle = self.rotors.throttle_for_thrust(f, voltage)
        throttle = clip(throttle, self.idle_throttle, 1.0)
        if ok is not None:
            # Out of the allocation: stopped, not idling (PX4 stops the opposite motor; an
            # idling one would push and twist the frame the allocation assumes it does not).
            throttle = np.where(ok, throttle, 0.0)
            f = np.where(ok, f, 0.0)
        info = {
            "thrusts": f,
            "rp_scale": rp_scale,
            "yaw_scale": yaw_scale,
            "collective_clipped": abs(base_clamped - collective) > 1e-9,
            "f_max": f_max,
        }
        return throttle, info
