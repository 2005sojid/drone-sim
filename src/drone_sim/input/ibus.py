"""FlySky iBUS (the FS-iA6B receiver's serial output), as Betaflight reads it.

A frame is 32 bytes at 115200 baud, 8N1, every ~7 ms: 0x20 (the length), 0x40 (a command),
14 channels as 16-bit little-endian words (12 bits used, 1000-2000 us), and a checksum:
0xFFFF minus the sum of the 30 bytes before it, little-endian. A pause of more than 500 us
between bytes starts a new frame (Betaflight's IBUS_FRAME_GAP). Sources: Betaflight
src/main/rx/ibus.c and telemetry/ibus_shared.c.

This is the reference for the USB dongle's firmware (firmware/ibus_usb_dongle), which does
the same in C++; the tests here pin the format down.
"""

from __future__ import annotations

FRAME_LEN = 32
COMMAND = 0x40
CHANNELS = 14
FRAME_GAP_US = 500


def checksum(frame_head: bytes) -> int:
    """Over the first 30 bytes of a frame."""
    return (0xFFFF - sum(frame_head)) & 0xFFFF


def encode(channels: list[int]) -> bytes:
    """A frame carrying ``channels`` (us, up to 14; the rest at 1500)."""
    if len(channels) > CHANNELS:
        raise ValueError(f"iBUS carries {CHANNELS} channels")
    ch = [*channels, *[1500] * (CHANNELS - len(channels))]
    if any(not 0 <= c <= 0x0FFF for c in ch):
        raise ValueError("channel values are 12-bit")
    body = bytearray([FRAME_LEN, COMMAND])
    for c in ch:
        body += bytes((c & 0xFF, c >> 8))
    s = checksum(bytes(body))
    return bytes(body + bytes((s & 0xFF, s >> 8)))


def decode(frame: bytes) -> list[int] | None:
    """The 14 channels of a frame, or None if it is not a valid channel frame."""
    if len(frame) != FRAME_LEN or frame[0] != FRAME_LEN or frame[1] != COMMAND:
        return None
    if checksum(frame[:30]) != frame[30] | (frame[31] << 8):
        return None
    return [frame[2 + 2 * i] | ((frame[3 + 2 * i] & 0x0F) << 8) for i in range(CHANNELS)]


class IbusParser:
    """Bytes in as they arrive (with their time), channel frames out."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._last_us: float | None = None
        self.good = self.bad = 0

    def feed(self, data: bytes, t_us: float) -> list[list[int]]:
        if self._last_us is not None and t_us - self._last_us > FRAME_GAP_US:
            self._buf.clear()  # a pause: whatever comes next starts a frame
        self._last_us = t_us
        out = []
        for b in data:
            if not self._buf and b != FRAME_LEN:
                continue  # not the start of a frame: wait for one
            self._buf.append(b)
            if len(self._buf) == FRAME_LEN:
                ch = decode(bytes(self._buf))
                self._buf.clear()
                if ch is None:
                    self.bad += 1
                else:
                    self.good += 1
                    out.append(ch)
        return out


def to_axis(us: int) -> int:
    """A channel (1000-2000 us) as the dongle's USB axis value (-1000..1000)."""
    return max(-1000, min(1000, 2 * (us - 1500)))
