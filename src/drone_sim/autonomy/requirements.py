"""What an autonomous drone needs from its vision, derived from how it flies.

Every requirement here comes from the drone's physics and its mission logic, not from a
rule of thumb, so it changes when the drone does:

* **Stopping for an obstacle.** The drone sees an obstacle only from the range at which the
  detector still finds it (its size in pixels at the network's input), and reacts one
  frame period + the pipeline latency + the command latency later; then it needs to tilt
  back (``TILT_TIME_S``) and brake at ``g * tan(max tilt)``. Solving
  ``v t + v^2 / (2 a) = range - margin`` for v gives the fastest it may fly.
* **Seeing a person before descending** (a landing spot, a payload drop): the highest it may
  survey from is where a person still covers the detector's minimum size.
* **Holding a grasp point** (an arm): while a result is on its way the drone keeps drifting
  at its hover sway speed; the error that piles up must stay inside the gripper's
  tolerance.
* **A language model in the loop** (mission commands, scene descriptions): not a control
  loop, but an operator waits for it; the time to read a prompt and write a short plan.

Numbers marked [E] are estimates and say so.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

G = 9.80665
# Time a multirotor needs to tilt from level to its braking angle: the attitude loop's step
# response, ~0.2-0.4 s on hobby frames [E]. Counted as half spent at full speed.
TILT_TIME_S = 0.3
CMD_LATENCY_S = 0.02  # companion -> FC over a UART [E]
# The smallest object, in pixels across at the network input, that a small detector still
# finds reliably. COCO calls < 32 px "small", where YOLO-n models score their worst; ~12 px
# is where nano detectors begin to find people at all in drone footage [E].
MIN_OBJECT_PX = 12.0
PERSON_WIDTH_M = 0.45  # shoulder width seen from above or the front
SAFETY_MARGIN_M = 1.0  # stop this far short of an obstacle


@dataclass(frozen=True)
class VisionTiming:
    """How a model's results arrive on the drone."""

    period_s: float  # one result every
    latency_s: float  # from the exposure to the result being usable

    @property
    def reaction_s(self) -> float:
        """Worst case: the object appears just after a capture."""
        return self.period_s + self.latency_s + CMD_LATENCY_S + TILT_TIME_S / 2


def focal_px(input_width_px: float, hfov_deg: float) -> float:
    return (input_width_px / 2) / math.tan(math.radians(hfov_deg) / 2)


def detection_range_m(
    object_m: float, input_width_px: float, hfov_deg: float, min_px: float = MIN_OBJECT_PX
) -> float:
    """Farthest an object ``object_m`` across is still ``min_px`` wide at the input (the
    camera frame is resized to the network's input width)."""
    return object_m * focal_px(input_width_px, hfov_deg) / min_px


def braking_decel(max_tilt_deg: float) -> float:
    return G * math.tan(math.radians(max_tilt_deg))


def stopping_distance_m(speed: float, timing: VisionTiming, max_tilt_deg: float) -> float:
    return speed * timing.reaction_s + speed**2 / (2 * braking_decel(max_tilt_deg))


def max_safe_speed(
    range_m: float, timing: VisionTiming, max_tilt_deg: float, margin_m: float = SAFETY_MARGIN_M
) -> float:
    """Fastest speed from which the drone stops ``margin_m`` short of an obstacle first seen
    at ``range_m``; 0 if even hovering is too close."""
    room = range_m - margin_m
    if room <= 0:
        return 0.0
    a, t = braking_decel(max_tilt_deg), timing.reaction_s
    return a * (-t + math.sqrt(t * t + 2 * room / a))


def max_survey_height_m(
    input_width_px: float, hfov_deg: float, min_px: float = MIN_OBJECT_PX
) -> float:
    """Highest a downward camera may look for people from (a person still ``min_px`` wide)."""
    return detection_range_m(PERSON_WIDTH_M, input_width_px, hfov_deg, min_px)


def grasp_latency_limit_s(tolerance_m: float, sway_mps: float) -> float:
    """Longest a grasp-point result may be late: the drone's sway carries it this far."""
    return math.inf if sway_mps <= 0 else tolerance_m / sway_mps


def llm_response_s(
    prompt_tokens: int, output_tokens: int, prefill_tps: float, generate_tps: float
) -> float:
    """Time to read a prompt and write an answer of this many tokens."""
    return prompt_tokens / prefill_tps + output_tokens / generate_tps
