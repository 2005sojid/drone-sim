"""Timing models of the hardware the CV code runs on: the computer and the radio link.

The CV code itself really runs (on your PC). What is simulated is *when* its result would
be available on the target hardware, and which frames it would never see:

* a slow computer finishes later and, while busy, misses the frames that arrive meanwhile;
* a Wi-Fi link adds latency and jitter, loses frames and JPEG-compresses the rest.
"""

from __future__ import annotations

import cv2
import numpy as np

from drone_sim.config import ComputeConfig, LinkConfig

VGA_PIXELS = 640 * 480


class ComputeUnit:
    def __init__(self, cfg: ComputeConfig, onboard: bool) -> None:
        self.cfg = cfg
        self.onboard = onboard
        self.busy_until = 0.0
        self._busy_log: list[tuple[float, float]] = []  # (start, end) of recent jobs

    def latency(self, workload: str, pixels: int) -> float:
        """Seconds to run ``workload`` on a frame with ``pixels`` pixels on this computer."""
        try:
            ms = self.cfg.benchmarks[workload]
        except KeyError:
            raise KeyError(
                f"{self.cfg.name} has no benchmark '{workload}' "
                f"(profile compute.benchmarks has: {sorted(self.cfg.benchmarks)})"
            ) from None
        return ms / 1000.0 * pixels / VGA_PIXELS

    def free(self, now: float) -> bool:
        return now >= self.busy_until

    def start(self, now: float, duration: float) -> float:
        self.busy_until = now + duration
        self._busy_log.append((now, self.busy_until))
        return self.busy_until

    def utilization(self, now: float, window: float = 1.0) -> float:
        """Fraction of the last ``window`` seconds this computer spent processing."""
        start = now - window
        self._busy_log = [(a, b) for a, b in self._busy_log if b > start]
        busy = sum(min(b, now) - max(a, start) for a, b in self._busy_log if a < now)
        return min(max(busy / window, 0.0), 1.0)


class Link:
    def __init__(self, cfg: LinkConfig, seed: int = 0) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)

    def video_delay(self) -> float | None:
        """Air + codec latency of one video frame, or None if the frame is lost."""
        if self.rng.random() < self.cfg.loss:
            return None
        jitter = abs(self.rng.normal(0.0, self.cfg.jitter_ms))
        return (self.cfg.video_latency_ms + jitter) / 1000.0

    def command_delay(self) -> float:
        jitter = abs(self.rng.normal(0.0, self.cfg.jitter_ms * 0.5))
        return (self.cfg.command_latency_ms + jitter) / 1000.0

    def compress(self, image: np.ndarray) -> tuple[np.ndarray, int]:
        """JPEG round trip, as the video stream does. Returns the image and its size."""
        ok, buf = cv2.imencode(
            ".jpg",
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, int(self.cfg.jpeg_quality)],
        )
        assert ok
        decoded = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return decoded, int(buf.size)
