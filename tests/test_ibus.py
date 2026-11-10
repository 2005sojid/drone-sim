"""iBUS frames as the FS-iA6B sends them and Betaflight reads them."""

import pytest

from drone_sim.input import ibus


def test_a_frame_by_hand():
    """Built byte by byte from the format, separately from encode()."""
    ch = [1000, 2000, 1500, 1234]
    body = [0x20, 0x40]
    for c in [*ch, *[1500] * 10]:
        body += [c % 256, c // 256]
    s = 0xFFFF - sum(body)
    frame = bytes([*body, s % 256, s // 256])
    assert ibus.encode(ch) == frame
    assert ibus.decode(frame)[:4] == ch
    assert len(frame) == 32


def test_a_corrupt_frame_is_dropped():
    frame = bytearray(ibus.encode([1100, 1900]))
    frame[5] ^= 0x01
    assert ibus.decode(bytes(frame)) is None


def test_the_parser_finds_frames_in_a_stream():
    p = ibus.IbusParser()
    a, b = ibus.encode([1000, 1100]), ibus.encode([2000, 1900])
    # Noise first, then the frames split at odd places, as a UART hands them over.
    stream = bytes([0x55, 0x01, 0x02]) + a + b
    frames = []
    t = 0.0
    for i in range(0, len(stream), 5):
        frames += p.feed(stream[i : i + 5], t)
        t += 5 * 87  # 87 us per byte at 115200 baud
    assert [f[:2] for f in frames] == [[1000, 1100], [2000, 1900]]
    assert p.good == 2


def test_a_pause_restarts_the_frame():
    """Half a frame, a gap, then a whole one: only the whole one counts."""
    p = ibus.IbusParser()
    f = ibus.encode([1300])
    assert p.feed(f[:16], 0.0) == []
    got = p.feed(f, 16 * 87 + 2000)  # 2 ms later: the receiver's next frame
    assert len(got) == 1 and got[0][0] == 1300 and p.bad == 0


def test_axis_values():
    assert ibus.to_axis(1000) == -1000 and ibus.to_axis(1500) == 0
    assert ibus.to_axis(2000) == 1000 and ibus.to_axis(2100) == 1000


@pytest.mark.parametrize("bad", [[5000], [1500] * 15])
def test_values_iBUS_cannot_carry(bad):
    with pytest.raises(ValueError):
        ibus.encode(bad)
