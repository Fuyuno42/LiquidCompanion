"""Aggregate ephemeral desktop signals. The Qt event loop owns all counters."""
import math

from .features import Activity


class Sampler:
    def __init__(self, system=None):
        self.system = system
        self.activity = Activity()
        self.previous_position = None
        self.previous_window = None

    def poll(self, x, y):
        if self.previous_position is not None:
            self.activity.pointer_distance += math.dist((x, y), self.previous_position)
        self.previous_position = (x, y)
        if self.system is not None:
            window = self.system.foreground()
            if window:
                if self.previous_window is not None and window != self.previous_window:
                    self.activity.window_changes += 1
                self.previous_window = window

    def take(self):
        if self.system is not None:
            self.activity.idle_seconds = self.system.idle_seconds()
        result, self.activity = self.activity, Activity()
        return result
