"""Convert x/y into along-road and sideways coordinates.

Origin is the car at "now". Heading is the road direction (see
road_heading.py), not the car's own heading. +along is forward; +side
is the driver's left (DC y is flipped on load so this means the same
thing in both cities).
"""

import numpy as np

DT = 0.1  # seconds between readings


def circular_mean(dx, dy) -> float:
    """Average travel direction from many displacements, in radians."""
    angle = np.arctan2(np.asarray(dy), np.asarray(dx))
    return float(np.arctan2(np.mean(np.sin(angle)), np.mean(np.cos(angle))))


def to_road_frame(x, y, origin_x, origin_y, theta):
    """Rotate so +along is forward and +side is to the left of the heading.

    along = dx * cos(theta) + dy * sin(theta)
    side  = -dx * sin(theta) + dy * cos(theta)
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    def align(a):
        a = np.asarray(a, dtype=np.float64)
        # If x is (n_windows, n_steps) and a is (n_windows,), add a trailing axis.
        if a.ndim > 0 and a.ndim < x.ndim and a.shape == x.shape[: a.ndim]:
            a = a.reshape(a.shape + (1,) * (x.ndim - a.ndim))
        return a

    dx = x - align(origin_x)
    dy = y - align(origin_y)
    theta = align(theta)
    cos, sin = np.cos(theta), np.sin(theta)
    along = dx * cos + dy * sin
    side = -dx * sin + dy * cos
    return along, side
