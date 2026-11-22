"""Road heading from the official lane lines, not from the cars.

theta is the direction of the nearest line at the car's position,
measured over a 15 m chord. The long chord is needed because the DC
lines are traced pixel by pixel and would otherwise zigzag like a
staircase. No car data is used to build this.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

DATA = Path(__file__).resolve().parent.parent / "data"
CHI_GEOM = DATA / "chicago_extras"  # one centerline file per run
DC_GEOM = DATA / "dc_extras"  # lane boundary file
DC_PX = 0.3  # meters per pixel in the DC boundary file
HALF_CHORD = 7.5  # meters; heading uses a 15 m chord


def _chicago_polylines(run: int) -> list[np.ndarray]:
    path = CHI_GEOM / f"I-90-stationary-Run_{run}-geometry-with-ramps.csv"
    df = pd.read_csv(path)
    lanes = [c.split("_")[1] for c in df.columns if c.startswith("x_")]
    lines = []
    for lane in lanes:
        pts = df[[f"x_{lane}", f"y_{lane}"]].dropna().to_numpy(dtype=np.float64)
        if len(pts) >= 2:
            lines.append(pts)
    return lines


def _dc_polylines() -> list[np.ndarray]:
    """Lane boundaries in meters, with y flipped to match the cleaned DC file."""
    df = pd.read_csv(DC_GEOM / "I395_boundaries_updated.csv")
    y = -df["y"].to_numpy(dtype=np.float64) * DC_PX
    lines = []
    for i in range(1, 6):
        x = df[f"x{i}"].to_numpy(dtype=np.float64) * DC_PX
        lines.append(np.column_stack([x, y]))
    # midlines between adjacent boundaries, so a car in a lane is close to a line
    for i in range(1, 5):
        x = (
            0.5
            * (df[f"x{i}"].to_numpy(dtype=np.float64) + df[f"x{i + 1}"].to_numpy(dtype=np.float64))
            * DC_PX
        )
        lines.append(np.column_stack([x, y]))
    return lines


def _end_heading(line: np.ndarray) -> float:
    """Direction from the first point of a line to the last, in radians."""
    return float(np.arctan2(line[-1, 1] - line[0, 1], line[-1, 0] - line[0, 0]))


def assert_lines_same_direction(lines: list[np.ndarray], name: str = "road") -> None:
    """Raise if any line points the opposite way from the others.

    The files already store points in travel order, so we don't flip them.
    """
    if not lines:
        raise ValueError(f"{name}: no lane lines")
    ref = _end_heading(lines[0])
    for i, line in enumerate(lines):
        heading = _end_heading(line)
        if np.cos(heading - ref) <= 0:
            raise ValueError(
                f"{name} line {i} points {np.degrees(heading):.1f} deg, "
                f"opposite the others ({np.degrees(ref):.1f} deg)"
            )


def heading_lookup(lines, half_chord: float = HALF_CHORD):
    """Return f(x, y) -> theta from the nearest point on any of the lines.

    At each stored point, theta is the direction from 7.5 m behind that
    point to 7.5 m ahead (clipped at the ends of the line).
    """
    lines = [np.asarray(line, dtype=np.float64) for line in lines if len(line) >= 2]
    if not lines:
        raise ValueError("no lane lines to build a heading lookup")
    assert_lines_same_direction(lines)

    pts = []
    headings = []
    for line in lines:
        step = np.hypot(np.diff(line[:, 0]), np.diff(line[:, 1]))
        s = np.concatenate([[0.0], np.cumsum(step)])
        # index of the point at s + half and s - half, clipped to the line
        ahead = np.searchsorted(s, s + half_chord).clip(max=len(line) - 1)
        behind = np.searchsorted(s, s - half_chord)
        nxt, prv = line[ahead], line[behind]
        pts.append(line)
        headings.append(np.arctan2(nxt[:, 1] - prv[:, 1], nxt[:, 0] - prv[:, 0]))

    tree = cKDTree(np.concatenate(pts, axis=0))
    heading = np.concatenate(headings, axis=0)

    def lookup(x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        _, idx = tree.query(np.column_stack([x.ravel(), y.ravel()]))
        theta = heading[idx].reshape(x.shape)
        return float(theta) if theta.ndim == 0 else theta

    return lookup


def chicago_heading(run: int):
    """Heading lookup for one Chicago run."""
    return heading_lookup(_chicago_polylines(run))


def dc_heading():
    """Heading lookup for DC (boundaries plus midlines)."""
    return heading_lookup(_dc_polylines())
