import numpy as np
import pytest

from road_heading import (
    DC_GEOM,
    _chicago_polylines,
    _dc_polylines,
    assert_lines_same_direction,
    heading_lookup,
)


def test_straight_line_gives_the_line_heading():
    # An east-pointing line should give theta = 0, even a few meters off the line.
    east = np.column_stack([np.linspace(0.0, 200.0, 201), np.zeros(201)])
    lookup = heading_lookup([east])
    theta = lookup([10.0, 100.0, 190.0], [0.0, 2.0, -3.0])
    np.testing.assert_allclose(theta, 0.0, atol=1e-9)
    # A line along +y should give pi/2.
    north = np.column_stack([np.zeros(201), np.linspace(0.0, 200.0, 201)])
    lookup = heading_lookup([north])
    theta = lookup(1.0, 50.0)
    assert theta == pytest.approx(np.pi / 2, abs=1e-9)


def test_lookup_picks_the_nearest_line():
    east = np.column_stack([np.linspace(0.0, 100.0, 101), np.zeros(101)])
    north = np.column_stack([np.full(101, 80.0), np.linspace(10.0, 110.0, 101)])
    lookup = heading_lookup([east, north])
    assert lookup(20.0, 1.0) == pytest.approx(0.0, abs=1e-9)
    assert lookup(81.0, 70.0) == pytest.approx(np.pi / 2, abs=1e-9)


def test_stairstep_line_stays_smooth_with_a_15m_chord():
    # 0.3 m axis-aligned stairs going south, with a one-pixel jog every 3 m
    # (the pattern in the DC boundary file). Heading must stay near south.
    pts = []
    x, y = 0.0, 0.0
    for i in range(80):
        y -= 0.3
        pts.append([x, y])
        if i % 10 == 9:
            x += 0.3
            pts.append([x, y])
    line = np.array(pts, dtype=np.float64)
    lookup = heading_lookup([line], half_chord=7.5)
    # skip the very ends, where the chord is clipped
    mid = line[15:-15]
    err = np.abs(np.degrees(lookup(mid[:, 0], mid[:, 1])) + 90.0)
    assert np.percentile(err, 90) < 15
    assert np.median(err) < 8


def test_mixed_direction_lines_are_rejected():
    # Mixed forward/backward lines should raise, not get flipped quietly.
    east = np.column_stack([np.linspace(0.0, 100.0, 11), np.zeros(11)])
    west = east[::-1].copy()
    with pytest.raises(ValueError, match="opposite"):
        heading_lookup([east, west])
    with pytest.raises(ValueError, match="opposite"):
        assert_lines_same_direction([east, west], name="test")


@pytest.mark.skipif(
    not (DC_GEOM / "I395_boundaries_updated.csv").exists(),
    reason="geometry files not present",
)
def test_real_geometry_files_store_points_in_one_direction():
    # The official files already point one way per road, so we never flip them.
    for run in range(1, 7):
        assert_lines_same_direction(_chicago_polylines(run), name=f"chicago run {run}")
    assert_lines_same_direction(_dc_polylines(), name="dc")
