import numpy as np
import pandas as pd
import pytest

from windows import (
    HIST,
    WIN,
    _windows_from_track,
    assert_forward_travel,
    car_split_table,
    load_windows,
    run4_cut_time,
    save_windows,
    split_of_car,
    sustained_lane_change,
)


def _track(n=80, x0=0.0, y0=0.0, vx=5.0, vy=0.0, dt=0.1, frame0=0):
    t = np.arange(n) * dt
    x = x0 + vx * t
    y = y0 + vy * t
    frame = frame0 + np.arange(n)
    return x, y, frame


def test_window_length_and_stride():
    # 80 steps, 60-step windows, stride 10 -> starts at 0, 10, 20 -> 3 windows.
    x, y, frame = _track(n=80, vx=8.0)
    out = _windows_from_track(x, y, frame, theta=0.0)
    assert out["X"].shape == (3, 30, 3)
    assert out["Y"].shape == (3, 30, 2)
    assert out["Y_h"].shape == (3, 3, 2)
    np.testing.assert_array_equal(out["start_frame"], [0, 10, 20])
    np.testing.assert_array_equal(out["now_frame"], [29, 39, 49])


def test_window_refuses_to_span_a_frame_gap():
    x, y, frame = _track(n=80, vx=8.0)
    # Punch a hole in the middle so no 60-step run is consecutive.
    frame[40:] = frame[40:] + 5
    out = _windows_from_track(x, y, frame, theta=0.0)
    assert out is None


def test_short_track_makes_no_window():
    x, y, frame = _track(n=WIN - 1, vx=8.0)
    assert _windows_from_track(x, y, frame, theta=0.0) is None


def test_now_is_zero_and_future_along_is_positive():
    x, y, frame = _track(n=80, vx=8.0, vy=0.0)
    out = _windows_from_track(x, y, frame, theta=0.0)
    np.testing.assert_allclose(out["X"][:, HIST - 1, 0], 0.0, atol=1e-5)
    np.testing.assert_allclose(out["X"][:, HIST - 1, 1], 0.0, atol=1e-5)
    assert np.all(out["Y"][:, :, 0] > 0)


def test_split_rules_on_tiny_run4():
    cut = 100.0
    assert split_of_car("chicago", 1, 0, 50, cut) == "train"
    assert split_of_car("chicago", 2, 0, 50, cut) == "train"
    assert split_of_car("chicago", 3, 0, 50, cut) == "train"
    # Run 4: ends before the cut, enters at/after the cut, or straddles it.
    assert split_of_car("chicago", 4, 0.0, 99.9, cut) == "train"
    assert split_of_car("chicago", 4, 100.0, 200.0, cut) == "val"
    assert split_of_car("chicago", 4, 50.0, 150.0, cut) == "drop"
    assert split_of_car("chicago", 5, 0, 50, cut) == "run5"
    assert split_of_car("chicago", 6, 0, 50, cut) == "test_chi"
    assert split_of_car("dc", 0, 0, 50, cut) == "test_dc"


def test_run4_cut_is_last_three_minutes():
    chi = pd.DataFrame({"run_index": [4, 4, 1], "time": [10.0, 200.0, 999.0]})
    assert run4_cut_time(chi) == pytest.approx(20.0)


def test_car_split_table_counts():
    # One car in each bucket, plus a DC car.
    chi = pd.DataFrame(
        {
            "run_index": [1, 4, 4, 4, 5, 6],
            "id": [10, 20, 21, 22, 30, 40],
            "time": [1.0, 10.0, 50.0, 25.0, 1.0, 1.0],
        }
    )
    # Need min and max per car. Add a second row so tmax can differ.
    extra = pd.DataFrame(
        {
            "run_index": [1, 4, 4, 4, 5, 6],
            "id": [10, 20, 21, 22, 30, 40],
            "time": [2.0, 19.0, 80.0, 80.0, 2.0, 2.0],
        }
    )
    chi = pd.concat([chi, extra], ignore_index=True)
    # cut = max(run 4) - 180. max is 80, so cut is -100, which would put
    # everyone in val or drop. Build a realistic run-4 clock instead.
    chi.loc[chi.id == 20, "time"] = [0.0, 10.0]  # ends before cut
    chi.loc[chi.id == 21, "time"] = [50.0, 80.0]  # enters after cut=20 if max=200
    chi.loc[chi.id == 22, "time"] = [10.0, 80.0]  # straddles
    # Raise run-4 max time so cut = 200-180 = 20.
    chi = pd.concat(
        [chi, pd.DataFrame({"run_index": [4], "id": [99], "time": [200.0]})],
        ignore_index=True,
    )
    dc = pd.DataFrame({"id": [1, 1], "time": [0.0, 1.0]})
    cut = run4_cut_time(chi)
    assert cut == pytest.approx(20.0)
    cars = car_split_table(chi, dc, cut)
    got = dict(zip(zip(cars.site, cars.run, cars.car), cars.split, strict=True))
    assert got[("chicago", 1, 10)] == "train"
    assert got[("chicago", 4, 20)] == "train"
    assert got[("chicago", 4, 21)] == "val"
    assert got[("chicago", 4, 22)] == "drop"
    assert got[("chicago", 5, 30)] == "run5"
    assert got[("chicago", 4, 99)] == "val"  # only appears at t=200, after the cut
    assert got[("chicago", 6, 40)] == "test_chi"
    assert got[("dc", 0, 1)] == "test_dc"


def test_road_heading_preserves_lateral_velocity():
    # Road is +x (theta = 0). The car also drifts left at 1 m/s (increasing y).
    # In a road-direction frame, that 1 m/s must still be visible at "now".
    n = 80
    t = np.arange(n) * 0.1
    x = 10.0 * t
    y = 2.0 + 1.0 * t
    frame = np.arange(n)
    out = _windows_from_track(x, y, frame, theta=0.0)
    np.testing.assert_allclose(out["v_side"], 1.0, atol=1e-5)
    np.testing.assert_allclose(out["v_along"], 10.0, atol=1e-5)
    # If we had used the car's own heading, v_side would be near 0
    # and the drift would be hidden.
    assert np.all(np.abs(out["v_side"]) > 0.5)


def test_sustained_lane_change_ignores_flicker():
    # 30 hist in lane 10, 30 fut in lane 11: a real change.
    lane = np.concatenate([np.full(30, 10), np.full(30, 11)])
    assert sustained_lane_change(lane[None, :])[0]
    # a one-frame flicker in the future is not a sustained change
    flick = np.concatenate([np.full(30, 10), np.full(30, 10)])
    flick[35] = 11
    assert not sustained_lane_change(flick[None, :])[0]
    # no change at all
    assert not sustained_lane_change(np.full((1, 60), 10))[0]


def _lane_track(lanes):
    n = len(lanes)
    x, y, frame = _track(n=n, vx=8.0)
    return x, y, frame, np.asarray(lanes)


def test_lc_step_is_the_future_step_of_a_sustained_crossing():
    # 50 steps in lane 1, then 40 in lane 2: crossing at index 50.
    x, y, frame, lanes = _lane_track([1] * 50 + [2] * 40)
    out = _windows_from_track(x, y, frame, theta=0.0, lane=lanes)
    # windows have now = 29, 39, 49, 59 -> crossing is 21, 11, 1 steps ahead,
    # then already in the past
    np.testing.assert_array_equal(out["lc_step"], [21, 11, 1, 0])


def test_lc_step_ignores_flicker_and_crossings_too_close_to_the_end():
    flicker = [1] * 45 + [2] + [1] * 44
    x, y, frame, lanes = _lane_track(flicker)
    out = _windows_from_track(x, y, frame, theta=0.0, lane=lanes)
    assert np.all(out["lc_step"] == 0)
    # new lane held only 0.5 s before the track ends: not a sustained change
    late = [1] * 75 + [2] * 5
    x, y, frame, lanes = _lane_track(late)
    out = _windows_from_track(x, y, frame, theta=0.0, lane=lanes)
    assert np.all(out["lc_step"] == 0)


def test_lc_step_needs_two_steady_seconds_before_the_crossing():
    # 3 s in lane 3, 1 s in lane 1, then lane 2. The 3->1 crossing (index 30)
    # is sustained; the 1->2 crossing (index 40) has only 1 s in the old lane.
    x, y, frame, lanes = _lane_track([3] * 30 + [1] * 10 + [2] * 50)
    out = _windows_from_track(x, y, frame, theta=0.0, lane=lanes)
    # windows have now = 29, 39, 49, 59
    np.testing.assert_array_equal(out["lc_step"], [1, 0, 0, 0])


def test_forward_travel_check_fails_when_theta_is_flipped():
    # Cars drive east on an east-pointing road. The check should pass.
    x, y, frame = _track(n=80, vx=8.0, vy=0.0)
    ok = _windows_from_track(x, y, frame, theta=0.0)
    meta = pd.DataFrame({"run": np.zeros(len(ok["X"]), dtype=int)})
    medians = assert_forward_travel(ok, meta)
    assert medians["dc"] > 0

    # Same cars, but theta is flipped 180 degrees. along and v_along
    # change sign, while plain speed (distance over 0.5 s) stays the same,
    # so the check should fail instead of passing.
    flipped = _windows_from_track(x, y, frame, theta=np.pi)
    with pytest.raises(ValueError, match="median v_along"):
        assert_forward_travel(flipped, meta)

    assert_forward_travel(ok, meta)


def test_forward_travel_check_raises_if_a_run_has_no_movers():
    # A parked car has no moving windows, so there is nothing to check.
    x, y, frame = _track(n=80, vx=0.0, vy=0.0)
    out = _windows_from_track(x, y, frame, theta=0.0)
    meta = pd.DataFrame({"run": np.zeros(len(out["X"]), dtype=int)})
    with pytest.raises(ValueError, match="no moving windows"):
        assert_forward_travel(out, meta)


def test_forward_travel_check_is_per_run():
    # Two groups of windows: run 1 going east (ok) and run 2 with theta flipped.
    x, y, frame = _track(n=80, vx=8.0, vy=0.0)
    ok = _windows_from_track(x, y, frame, theta=0.0)
    bad = _windows_from_track(x, y, frame, theta=np.pi)
    arrays = {k: np.concatenate([ok[k], bad[k]], axis=0) for k in ("X", "v_along")}
    meta = pd.DataFrame({"run": [1] * len(ok["X"]) + [2] * len(bad["X"])})
    with pytest.raises(ValueError, match="run 2"):
        assert_forward_travel(arrays, meta)


def test_history_speed_is_causal_and_matches_step_distances():
    # Changing future positions must leave the history X bit-identical.
    t = np.arange(80) * 0.1
    x = 5.0 * t + 0.4 * t**2
    y = 0.2 * np.sin(0.5 * t)
    frame = np.arange(80)
    out1 = _windows_from_track(x, y, frame, theta=0.0)
    x_fut = x.copy()
    y_fut = y.copy()
    x_fut[HIST:] += 20.0
    y_fut[HIST:] -= 5.0
    out2 = _windows_from_track(x_fut, y_fut, frame, theta=0.0)
    np.testing.assert_array_equal(out1["X"][0], out2["X"][0])
    step_v = (
        np.hypot(np.diff(out1["X"][:, :, 0], axis=1), np.diff(out1["X"][:, :, 1], axis=1)) / 0.1
    )
    np.testing.assert_allclose(out1["X"][:, 1:, 2], step_v, rtol=1e-5, atol=1e-5)


def test_load_windows_refuses_a_file_with_future_speed(tmp_path):
    # A windows.npz built before the fix took speed from speed_kf, which in
    # Chicago is |p[t+1] - p[t]| / 0.1, so it already saw the next position.
    # Loading one should stop and say to rebuild, not hand out leaked inputs.
    t = np.arange(80) * 0.1
    x = 5.0 * t + 0.4 * t**2  # speeding up, so the next step is faster
    out = _windows_from_track(x, np.zeros(80), np.arange(80), theta=0.0)
    meta = pd.DataFrame({"split": ["test_dc"] * len(out["X"])})
    cars = pd.DataFrame({"site": ["dc"], "run": [0], "car": [1], "split": ["test_dc"]})
    save_windows(out, meta, cars, dest=tmp_path)
    load_windows(tmp_path)  # a fresh build loads fine

    old = dict(out)
    old["X"] = out["X"].copy()
    old["X"][:, :-1, 2] = out["X"][:, 1:, 2]  # speed[t] = |p[t+1] - p[t]| / 0.1
    old["X"][:, -1, 2] = np.hypot(out["Y"][:, 0, 0], out["Y"][:, 0, 1]) / 0.1  # next point
    save_windows(old, meta, cars, dest=tmp_path)
    with pytest.raises(ValueError, match="build.py"):
        load_windows(tmp_path)
