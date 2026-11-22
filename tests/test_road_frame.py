import numpy as np
import pytest

from road_frame import circular_mean, to_road_frame


def test_along_x_axis_is_just_x():
    # Heading due east (theta = 0): along should equal dx, side should equal dy.
    along, side = to_road_frame(x=[0.0, 3.0], y=[0.0, 2.0], origin_x=0.0, origin_y=0.0, theta=0.0)
    np.testing.assert_allclose(along, [0.0, 3.0])
    np.testing.assert_allclose(side, [0.0, 2.0])


def test_along_y_axis_is_just_y():
    # Heading due north (theta = pi/2): along is dy, and left is -x.
    along, side = to_road_frame(
        x=[0.0, 2.0], y=[0.0, 3.0], origin_x=0.0, origin_y=0.0, theta=np.pi / 2
    )
    np.testing.assert_allclose(along, [0.0, 3.0], atol=1e-12)
    np.testing.assert_allclose(side, [0.0, -2.0], atol=1e-12)


def test_now_is_the_origin():
    along, side = to_road_frame(x=5.0, y=-2.0, origin_x=5.0, origin_y=-2.0, theta=0.7)
    assert along == pytest.approx(0.0, abs=1e-12)
    assert side == pytest.approx(0.0, abs=1e-12)


def test_circular_mean_of_similar_headings():
    # Two moves slightly off due east average to about 0.
    ang = circular_mean(dx=[1.0, 1.0], dy=[0.1, -0.1])
    assert ang == pytest.approx(0.0, abs=1e-12)


def test_y_down_flip_makes_plus_side_driver_left():
    """In a y-down image, travel is +y and the driver's left is +x.

    After flipping y, travel is -y (theta = -pi/2) and a +x offset
    should have positive side.
    """
    # without the flip, the usual formula calls +x "right" of a +y heading
    along0, side0 = to_road_frame(x=13.0, y=50.0, origin_x=10.0, origin_y=50.0, theta=np.pi / 2)
    assert along0 == pytest.approx(0.0, abs=1e-12)
    assert side0 == pytest.approx(-3.0, abs=1e-12)  # wrong for a y-down image

    # with the flip, the same +x offset is to the driver's left
    along, side = to_road_frame(x=13.0, y=-50.0, origin_x=10.0, origin_y=-50.0, theta=-np.pi / 2)
    assert along == pytest.approx(0.0, abs=1e-12)
    assert side == pytest.approx(3.0, abs=1e-12)
