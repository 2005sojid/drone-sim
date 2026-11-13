"""The vision pipeline and the command channel, with real-hardware timing.

``VisionPipeline`` turns the simulated camera into a stream of observations that arrive
*when they would arrive on the real drone*:

    onboard CV:  exposure -> camera pipeline -> computer (busy? frame dropped) -> result
    ground CV:   exposure -> camera pipeline -> Wi-Fi (lost? jitter, JPEG) -> PC -> result

``CommandChannel`` delivers the resulting velocity commands to the flight controller with the
latency of the wire (UART to the FC) or of the radio link (ground station).
"""

from __future__ import annotations

import heapq
import itertools
from collections import deque
from dataclasses import dataclass, field

from drone_sim.companion.devices import device_from_compute
from drone_sim.companion.hardware import ComputeUnit, Link
from drone_sim.config import ConfigError
from drone_sim.perception.aruco import TargetObservation
from drone_sim.perception.target import ARUCO, HELIPAD, Seeker, Target
from drone_sim.sensors.camera import CameraSensor, Frame
from drone_sim.vehicle import Vehicle


@dataclass
class PipelineStats:
    captured: int = 0
    lost_link: int = 0
    dropped_busy: int = 0
    processed: int = 0
    detections: int = 0
    last_latency: float = 0.0  # capture -> result available, s
    max_latency: float = 0.0
    last_blur_px: float = 0.0
    link_bytes: int = 0
    _done: deque = field(default_factory=lambda: deque(maxlen=64))

    def result_fps(self, now: float, window: float = 2.0) -> float:
        recent = [t for t in self._done if t > now - window]
        return len(recent) / window if recent else 0.0


@dataclass
class VisionResult:
    available_at: float
    frame: Frame
    observation: TargetObservation | None

    @property
    def latency(self) -> float:
        return self.available_at - self.frame.t_capture


class VisionPipeline:
    """``detector``: "aruco" (the ArUco marker), or a helipad detector: "classic-threshold",
    "classic-edges", "yolo-pico", "yolo-yolo11n" (perception.target.DETECTORS)."""

    def __init__(
        self,
        vehicle: Vehicle,
        seed: int = 0,
        detector: str = "aruco",
        target: Target | None = None,
    ) -> None:
        cfg = vehicle.cfg
        cam = cfg.landing_camera
        if cam is None:
            raise ValueError(
                f"profile '{cfg.name}' has no downward-looking camera: add a down_camera "
                "section, or tilt the main camera to -90 deg"
            )
        self.vehicle = vehicle
        self.cam_cfg = cam
        self.camera_name = "down" if cam is cfg.down_camera else "fpv"
        sim = vehicle.sim
        self.onboard = cfg.cv_onboard
        self.compute = ComputeUnit(cfg.cv_compute, self.onboard)
        self.target = target or (ARUCO if detector == "aruco" else HELIPAD)
        self.device = device_from_compute(self.compute.cfg, self.onboard)
        self.seeker = Seeker(detector, self.target, sim.airframe.rest_height)
        why = self.seeker.check_fits(self.device)
        if why:
            raise ConfigError(why)
        self.camera = CameraSensor(sim.model, sim.data, cam, self.camera_name, sim.body_id, seed)
        self.link = None if self.onboard else Link(cfg.link, seed + 7)
        self.fps = cam.fps if self.onboard else min(cam.fps, cfg.link.video_fps)
        self.stats = PipelineStats()
        self.last_result: VisionResult | None = None
        self._next_capture = 0.0
        self._last_arrival = 0.0
        self._sender_blocked_until = 0.0
        self._pending: list = []
        self._tie = itertools.count()

    def close(self) -> None:
        self.camera.close()

    def result_period_s(self) -> float:
        """How often a result can come at best, known before flying: the camera's frame
        period or the computer's time for one frame, whichever is longer."""
        ms = self.seeker.nominal_cost_ms(self.device, self.cam_cfg.resolution)
        return max(1.0 / self.fps, ms / 1000.0)

    @property
    def where(self) -> str:
        return "onboard" if self.onboard else f"ground via {self.vehicle.cfg.link.type}"

    def update(self) -> list[VisionResult]:
        """Call every physics step. Returns the results that became available now."""
        now = self.vehicle.state.time
        if now + 1e-9 >= self._next_capture:
            period = 1.0 / self.fps
            self._next_capture = max(self._next_capture + period, now + 0.5 * period)
            self._capture(now)
        out = []
        while self._pending and self._pending[0][0] <= now:
            _, _, result = heapq.heappop(self._pending)
            out.append(result)
            self.last_result = result
            self.stats.last_latency = result.latency
            self.stats.max_latency = max(self.stats.max_latency, result.latency)
            self.stats._done.append(result.available_at)
        if self.onboard:
            self.vehicle.compute_load = self.compute.utilization(now)
        return out

    def _capture(self, now: float) -> None:
        st = self.stats
        st.captured += 1
        ready = now + self.cam_cfg.pipeline_latency_ms / 1000
        if self.link is not None:
            if now < self._sender_blocked_until:
                # The sender is stuck in send() behind a stalled frame (TCP retries): this
                # frame is never sent. When it gets free it sends the camera's newest one.
                st.lost_link += 1
                return
            delay = self.link.video_delay()
            if delay is None:
                st.lost_link += 1
                return
            # The stream delivers frames in order (MJPEG over TCP, or RTP's jitter buffer):
            # a frame cannot overtake the one before it.
            ready = max(ready + delay, self._last_arrival)
            self._last_arrival = ready
            if self.link.last_stall_s > 0:
                self._sender_blocked_until = ready
        if self.onboard and not self.compute.free(ready):
            # The CV loop takes the newest camera frame when it is free: while it is still
            # on an older frame, this one is skipped.
            st.dropped_busy += 1
            return
        v = self.vehicle
        frame = self.camera.capture(v.sim.data, v.state, v.estimate)
        st.last_blur_px = frame.blur_px
        if self.link is not None:
            frame.image, nbytes = self.link.compress(frame.image)
            st.link_bytes += nbytes
        # A ground station reads the stream from a socket buffer, so frames queue, but only
        # a couple: a reader that falls further behind takes the newest frame instead.
        start = max(ready, self.compute.busy_until)
        if not self.onboard and start - ready > 2.0 / self.fps:
            st.dropped_busy += 1
            return
        obs = self.seeker.observe(frame)
        done = self.compute.start(start, self.seeker.cost_ms(self.device) / 1000.0)
        st.processed += 1
        st.detections += obs is not None
        heapq.heappush(self._pending, (done, next(self._tie), VisionResult(done, frame, obs)))


class CommandChannel:
    """Companion -> flight controller. Onboard: a UART (few ms). Ground: the radio link."""

    def __init__(self, vehicle: Vehicle, onboard: bool, seed: int = 0) -> None:
        self.vehicle = vehicle
        self.onboard = onboard
        self.link = None if onboard else Link(vehicle.cfg.link, seed + 11)
        self.lost = 0
        self._queue: list = []
        self._tie = itertools.count()

    def send(self, vx: float, vy: float, vz: float, yaw_rate: float = 0.0) -> None:
        now = self.vehicle.state.time
        if self.link is None:
            delay = self.vehicle.cfg.link.fc_latency_ms / 1000
        else:
            if self.link.lost():
                self.lost += 1
                return
            delay = self.link.command_delay()
        heapq.heappush(self._queue, (now + delay, next(self._tie), (vx, vy, vz, yaw_rate)))

    def update(self) -> None:
        now = self.vehicle.state.time
        while self._queue and self._queue[0][0] <= now:
            _, _, cmd = heapq.heappop(self._queue)
            self.vehicle.set_velocity(*cmd)
