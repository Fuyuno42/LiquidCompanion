"""Windows Raw Input header-only keyboard activity and session-level idle time."""

import ctypes as C
import os
from ctypes import wintypes as W

from PySide6.QtCore import QAbstractNativeEventFilter

WM_INPUT = 0x00FF
RID_HEADER = 0x10000005
RIM_TYPEKEYBOARD = 1


class RawDevice(C.Structure):
    _fields_ = [("page", W.USHORT), ("usage", W.USHORT), ("flags", W.DWORD), ("target", W.HWND)]


class RawHeader(C.Structure):
    _fields_ = [("kind", W.DWORD), ("size", W.DWORD), ("device", W.HANDLE), ("param", W.WPARAM)]


class LastInput(C.Structure):
    _fields_ = [("size", W.UINT), ("tick", W.DWORD)]


def api(dll, name, result, *arguments):
    fn = getattr(dll, name)
    fn.argtypes, fn.restype = arguments, result
    return fn


class WindowsActivity(QAbstractNativeEventFilter):
    def __init__(self, hwnd, sampler):
        super().__init__()
        self.sampler = sampler
        user = C.WinDLL("user32", use_last_error=True)
        kernel = C.WinDLL("kernel32", use_last_error=True)
        self.foreground = api(user, "GetForegroundWindow", W.HWND)
        self.user32 = user
        self.window_pid = api(user, "GetWindowThreadProcessId", W.DWORD, W.HWND, C.POINTER(W.DWORD))
        self.last_input = api(user, "GetLastInputInfo", W.BOOL, C.POINTER(LastInput))
        self.ticks = api(kernel, "GetTickCount", W.DWORD)
        self.read_header = api(
            user, "GetRawInputData", W.UINT, W.HANDLE, W.UINT, C.c_void_p, C.POINTER(W.UINT), W.UINT
        )
        self.register = api(
            user, "RegisterRawInputDevices", W.BOOL, C.POINTER(RawDevice), W.UINT, W.UINT
        )
        self._register_device(0x100, hwnd)  # RIDEV_INPUTSINK

    def _register_device(self, flags, target):
        device = RawDevice(1, 6, flags, target)  # Generic Desktop / Keyboard
        if not self.register(C.byref(device), 1, C.sizeof(device)):
            raise C.WinError(C.get_last_error())

    def close(self):
        self._register_device(1, None)  # RIDEV_REMOVE

    def window_info(self):
        import psutil

        hwnd = self.foreground()
        if not hwnd:
            return None
        pid = W.DWORD()
        self.window_pid(hwnd, C.byref(pid))
        if pid.value == os.getpid():
            # A known foreground window; screen classification still works without an app hint.
            return hwnd, "liquidcompanion"
        try:
            return hwnd, psutil.Process(pid.value).name().lower()
        except (psutil.Error, OSError):
            return None

    def sensitive_visible(self, excluded):
        """Conservatively block the entire grab if a listed app has a visible normal window."""
        import psutil

        callback_type = C.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
        enumerate_windows = api(self.user32, "EnumWindows", W.BOOL, callback_type, W.LPARAM)
        visible = api(self.user32, "IsWindowVisible", W.BOOL, W.HWND)
        minimized = api(self.user32, "IsIconic", W.BOOL, W.HWND)
        found = False
        names = {}

        def visit(hwnd, _):
            nonlocal found
            if visible(hwnd) and not minimized(hwnd):
                pid = W.DWORD()
                self.window_pid(hwnd, C.byref(pid))
                if pid.value not in names:
                    try:
                        names[pid.value] = psutil.Process(pid.value).name().lower()
                    except (psutil.Error, OSError):
                        names[pid.value] = ""
                found = names[pid.value] in excluded
            return not found

        completed = enumerate_windows(callback_type(visit), 0)
        return found or not completed

    def idle_seconds(self):
        info = LastInput(C.sizeof(LastInput), 0)
        if self.last_input(C.byref(info)):
            return ((self.ticks() - info.tick) & 0xFFFFFFFF) / 1000
        return 0.0

    def nativeEventFilter(self, event_type, message):
        if bytes(event_type) == b"windows_generic_MSG":
            msg = W.MSG.from_address(int(message))
            if msg.message == WM_INPUT:
                header = RawHeader()
                size = W.UINT(C.sizeof(header))
                read = self.read_header(
                    msg.lParam, RID_HEADER, C.byref(header), C.byref(size), C.sizeof(header)
                )
                if read == C.sizeof(header) and header.kind == RIM_TYPEKEYBOARD:
                    self.sampler.activity.keyboard_packets += 1
        return False, 0  # PySide native filter returns (handled, result).
