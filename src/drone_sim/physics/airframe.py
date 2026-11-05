"""Rigid-body geometry of the airframe: motor positions, spin directions, inertia.

Body frame is FLU (x forward, y left, z up), the ROS convention. Any number of fixed rotors
is supported (see ``FrameConfig.motor_positions``). For a quad-X the motor order and spin
directions follow the PX4 / ArduPilot layout:

    3 (FL, CW)    1 (FR, CCW)
            \\  ^  /
             [ x ]
            /     \\
    2 (RL, CCW)   4 (RR, CW)

CCW means the rotor spins counter-clockwise seen from above, which pushes the body
clockwise (negative yaw torque).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from drone_sim.config import DroneConfig

SPIN_DIRS = np.array([1.0, 1.0, -1.0, -1.0])  # quad-X; +1 = CCW seen from above


@dataclass(frozen=True)
class Airframe:
    mass: float  # kg
    inertia: np.ndarray  # (3,) principal moments about body axes, kg*m^2
    motor_xy: np.ndarray  # (n, 2) motor positions in body frame, m
    spin_dirs: np.ndarray  # (n,)
    body_half: np.ndarray  # (3,) half-size of the central box, m
    leg_height: float  # m
    motor_radius: float  # m (visual)
    motor_height: float  # m (visual)

    @classmethod
    def from_config(cls, cfg: DroneConfig) -> Airframe:
        positions = np.array(cfg.frame.motor_positions(), dtype=float)
        motor_xy = positions[:, :2].copy()
        n = len(motor_xy)

        body_half = np.array(cfg.frame.body_size_mm, dtype=float) / 2000.0
        mass = cfg.mass_kg

        # Motors + props are point masses at the arm tips; everything else is a solid box.
        tip_mass = (cfg.motor.mass_g + cfg.propeller.mass_g) / 1000.0
        core_mass = max(mass - n * tip_mass, 1e-4)
        lx, ly, lz = 2 * body_half
        core = core_mass / 12.0 * np.array([ly**2 + lz**2, lx**2 + lz**2, lx**2 + ly**2])
        x2 = np.sum(motor_xy[:, 0] ** 2)
        y2 = np.sum(motor_xy[:, 1] ** 2)
        tips = tip_mass * np.array([y2, x2, x2 + y2])
        # Products of inertia are left out: the body axes are taken as principal axes, which
        # holds for any frame symmetric about its x or y axis.

        motor_d = cfg.motor.diameter_mm or cfg.propeller.diameter * 1000 * 0.2
        return cls(
            mass=mass,
            inertia=core + tips,
            motor_xy=motor_xy,
            spin_dirs=positions[:, 2].copy(),
            body_half=body_half,
            leg_height=cfg.frame.leg_height_mm / 1000.0,
            motor_radius=motor_d / 2000.0,
            motor_height=max(motor_d / 1000.0 * 0.7, 0.004),
        )

    @property
    def motor_count(self) -> int:
        return len(self.motor_xy)

    @property
    def arm_length(self) -> float:
        return float(np.max(np.hypot(self.motor_xy[:, 0], self.motor_xy[:, 1])))

    @property
    def rest_height(self) -> float:
        """Height of the body origin above the ground when the drone sits on its legs."""
        return self.body_half[2] + self.leg_height

    def allocation_matrix(self, torque_to_thrust: float) -> np.ndarray:
        """Maps per-motor thrusts to [total thrust, roll, pitch, yaw torque]."""
        x, y = self.motor_xy[:, 0], self.motor_xy[:, 1]
        return np.vstack(
            [
                np.ones(self.motor_count),
                y,  # roll torque  = sum(y_i * f_i)
                -x,  # pitch torque = sum(-x_i * f_i)
                -self.spin_dirs * torque_to_thrust,  # yaw: rotor reaction torques
            ]
        )
