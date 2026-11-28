import ctypes as C
from unittest.mock import Mock

import pytest

from liquidcompanion.features import Activity, normalize
from liquidcompanion.sensors import Sampler
from liquidcompanion import windows


def test_normalization_and_clock():
    r = normalize(Activity(1400, 28, 301, 12, 5), 2, 6)
    assert r[:6] == [1.] * 6 and abs(r[6] - .5) < 1e-8
    assert normalize(Activity(), 1, 0) == pytest.approx(normalize(Activity(), 1, 24))


def test_aggregate_and_drain():
    system = Mock()
    system.foreground.side_effect = [10, None, 20]
    system.idle_seconds.return_value = 6
    s = Sampler(system)
    for point in [(0, 0), (3, 4), (6, 8)]:
        s.poll(*point)
    s.activity.keyboard_packets = 7
    assert s.take() == Activity(10, 7, 6, 0, 1)
    assert s.take() == Activity(idle_seconds=6)


def test_windows_filter_reads_only_packet_header():
    sampler = Sampler()
    fake = Mock(sampler=sampler)
    seen = []
    def read(handle, request, data, size, size_header):
        assert request == windows.RID_HEADER and size_header == C.sizeof(windows.RawHeader)
        header = C.cast(data, C.POINTER(windows.RawHeader)).contents
        header.kind = len(seen)  # mouse first, keyboard second
        seen.append(handle)
        return size_header
    fake.read_header = read
    msg = windows.W.MSG()
    msg.lParam = 72
    for tag in (0, windows.WM_INPUT, windows.WM_INPUT):
        msg.message = tag
        result = windows.WindowsActivity.nativeEventFilter(fake, b"windows_generic_MSG", C.addressof(msg))
        assert result == (False, 0)
    assert seen == [72, 72] and sampler.activity.keyboard_packets == 1


def test_win32_idle_wraparound():
    fake = Mock()
    def last_input(data):
        C.cast(data, C.POINTER(windows.LastInput)).contents.tick = 0xFFFFFF00
        return True
    fake.last_input = last_input
    fake.ticks.return_value = 0x100
    assert windows.WindowsActivity.idle_seconds(fake) == .512
