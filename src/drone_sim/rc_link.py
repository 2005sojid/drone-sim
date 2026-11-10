"""The radio between the pilot's transmitter and the flight controller, and its failsafe.

Transmitter: sends the sticks in packets at a fixed rate. Air: each packet arrives a fixed
time later, or is lost (losses come in bursts, as interference does). Receiver: passes the
newest packet on to the flight controller. When packets stop, what the receiver does is
the dangerous part, and it depends on how it is set up:

``hold``      it keeps sending the last sticks as if nothing happened (a FlySky FS-iA6B
              with no failsafe set in the transmitter, over iBUS: pilots report their
              drone flying on at its last sticks, DROP set in Betaflight or not). The
              flight controller cannot tell; the drone flies away.
``preset``    it sends the values set in the transmitter's failsafe menu (on the FS-i6:
              throttle at -100 %); a throttle below rx_min_usec is invalid and the flight
              controller treats it as lost. Check it on the bench: transmitter off.
``no_pulses`` it stops sending (ExpressLRS, most serial receivers): lost, plainly.

Flight controller failsafe, Betaflight 4.5's defaults (betaflight.com, Failsafe guide):
no valid packet for 100 ms is a loss; the last sticks are held 300 ms more; then the sticks
go to centre and the throttle to zero; 1.5 s after the last valid packet, stage 2: DROP
(disarm, the motors stop). Arming again needs 0.5 s of good signal and a fresh arm.

The defaults are a FlySky FS-i6S measured from the stick to the receiver's output: an update
about every 7.7 ms (130 Hz), 15 ms delay on average (Hackaday, "Quantifying latency in cheap
RC transmitters", 2018; the set-up is not described, so take it as a rough figure).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from drone_sim.fc.controller import Sticks

RECEIVER_MODES = ("hold", "preset", "no_pulses")


@dataclass(frozen=True)
class RcLinkConfig:
    name: str = "FlySky FS-i6 + FS-iA6B (AFHDS 2A, iBUS)"
    rate_hz: float = 130.0  # packets per second
    latency_ms: float = 15.0  # stick to flight controller, on average
    loss: float = 0.0  # fraction of packets lost (0 at short range indoors)
    loss_burst: float = 4.0  # mean length of a run of lost packets
    receiver: str = "preset"  # what it outputs when the link is gone (see the module doc)
    # Flight controller failsafe (Betaflight 4.5 defaults)
    detect_s: float = 0.1
    hold_s: float = 0.3
    failsafe_delay_s: float = 1.5
    recovery_s: float = 0.5

    def __post_init__(self) -> None:
        if self.receiver not in RECEIVER_MODES:
            raise ValueError(f"receiver must be one of {', '.join(RECEIVER_MODES)}")
        if not (self.rate_hz > 0 and self.latency_ms >= 0 and 0 <= self.loss < 1):
            raise ValueError("rate_hz > 0, latency_ms >= 0 and loss in [0, 1) are needed")
        if self.loss_burst < 1:
            raise ValueError("loss_burst is a number of packets, >= 1")


# Stages, as the flight controller sees the link.
OK = "ok"
HOLD = "rx loss: holding"  # 100-400 ms without a valid packet
STAGE1 = "failsafe: sticks centred, throttle off"
STAGE2 = "failsafe: DROP"
REARM = "signal back: failsafe clears after a moment of it, then arm again"


class RcLink:
    def __init__(self, cfg: RcLinkConfig | None = None, seed: int = 0) -> None:
        self.cfg = cfg or RcLinkConfig()
        self._seed = seed
        self.reset()

    def reset(self) -> None:
        self._rng = np.random.default_rng(self._seed + 31)  # a reset run repeats a fresh one
        self._next_send = 0.0
        self._air: deque[tuple[float, Sticks]] = deque()  # (arrival time, sticks)
        self._received: Sticks | None = None  # newest packet at the receiver
        self._last_valid = 0.0  # when the FC last got a valid packet (boot: now)
        self._good_since: float | None = None  # signal back since (after stage 2)
        self._lost_run = False
        self._down_until = -1.0
        self.stage = OK
        self.dropped = False  # stage 2 happened: re-arm needed
        self.sent = self.lost = 0

    # ---- what happens to the radio -----------------------------------------------------
    def outage(self, now: float, seconds: float) -> None:
        """Out of range, or the transmitter switched off, for ``seconds`` from ``now``."""
        self._down_until = max(self._down_until, now + seconds)

    def _lose(self) -> bool:
        """Gilbert model: losses in runs of ``loss_burst`` packets on average."""
        c = self.cfg
        if c.loss <= 0:
            return False
        # Leaving a run with probability 1/burst and entering one with the probability
        # that makes the stationary loss fraction c.loss. Above burst/(burst + 1) that
        # would need entering more often than every packet, so the runs grow longer
        # instead: heavy loss is long outages.
        leave = min(1.0 / c.loss_burst, (1.0 - c.loss) / c.loss)
        enter = c.loss * leave / (1.0 - c.loss)
        self._lost_run = self._rng.random() < ((1 - leave) if self._lost_run else enter)
        return self._lost_run

    # ---- one flight-controller step ----------------------------------------------------
    def update(self, now: float, pilot: Sticks) -> tuple[Sticks, str]:
        """The sticks the flight controller acts on now, and the failsafe stage."""
        c = self.cfg
        period = 1.0 / c.rate_hz
        # The mean delay is the measured one: half a period of waiting for the next
        # packet, the rest in the air and the receiver.
        air_s = max(0.0, c.latency_ms / 1000.0 - period / 2)
        while self._next_send <= now:
            self.sent += 1
            if self._next_send < self._down_until or self._lose():
                self.lost += 1
            else:
                self._air.append((self._next_send + air_s, pilot))
            self._next_send += period
        valid_now = False
        while self._air and self._air[0][0] <= now:
            self._received = self._air.popleft()[1]
            valid_now = True
        if c.receiver == "hold" and self._received is not None:
            valid_now = True  # it keeps sending its last frame: the FC cannot tell
        if valid_now:
            self._last_valid = now
        age = now - self._last_valid
        if self.dropped:  # stage 2 clears after recovery_s of good signal
            if age < c.detect_s:
                self._good_since = now if self._good_since is None else self._good_since
                if now - self._good_since >= c.recovery_s:
                    self.dropped = False
                    self._good_since = None
            else:
                self._good_since = None
        sticks = self._received or Sticks()
        if age < c.detect_s:
            self.stage = OK
        elif age < c.detect_s + c.hold_s:
            self.stage = HOLD
        elif age < c.failsafe_delay_s:
            self.stage = STAGE1
            sticks = replace(Sticks(), throttle=0.0)
        else:
            self.stage = STAGE2
            self.dropped = True
            sticks = replace(Sticks(), throttle=0.0)
        if self.dropped and self.stage == OK:
            self.stage = REARM
        return sticks, self.stage

    @property
    def can_arm(self) -> bool:
        return not self.dropped and self.stage == OK
