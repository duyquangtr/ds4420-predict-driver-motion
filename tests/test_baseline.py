import numpy as np
import pandas as pd
import pytest

from baseline import (
    error_grows_with_horizon,
    errors,
    fit_damped_tau,
    predict,
    predict_damped_acc,
    score_splits,
    summarize,
    synthetic_constant_velocity_window,
)


def test_perfect_constant_velocity_has_near_zero_error():
    _X, _Y, Y_h, v_along, v_side = synthetic_constant_velocity_window(v_along=12.0, v_side=0.0)
    pred = predict(v_along, v_side, side_mode="zero")
    d_along, d_side, dist = errors(Y_h, pred)
    assert np.max(np.abs(d_along)) < 1e-10
    assert np.max(np.abs(d_side)) < 1e-10
    assert np.max(dist) < 1e-10
    # The 0.5 s speed estimate should match the true speed.
    assert v_along[0] == pytest.approx(12.0)


def test_const_side_variant_also_perfect_on_a_diagonal():
    _X, _Y, Y_h, v_along, v_side = synthetic_constant_velocity_window(v_along=8.0, v_side=1.5)
    pred = predict(v_along, v_side, side_mode="const_side")
    _, _, dist = errors(Y_h, pred)
    assert np.max(dist) < 1e-10


def test_error_grows_with_horizon_when_the_car_brakes():
    # True future is stopped; baseline keeps going at 10 m/s, so miss = 10 * h.
    Y_h = np.zeros((1, 3, 2))
    pred = predict(np.array([10.0]), side_mode="zero")
    _, _, dist = errors(Y_h, pred)
    np.testing.assert_allclose(dist[0], [10.0, 20.0, 30.0])
    table = pd.DataFrame([{"mean_m_1s": 10.0, "mean_m_2s": 20.0, "mean_m_3s": 30.0}])
    assert error_grows_with_horizon(table)


def test_score_splits_labels_and_counts():
    # Two train windows at 10 m/s (true also 10 m/s) and one val window that brakes.
    v = np.array([10.0, 10.0, 10.0])
    Y_h = np.stack(
        [
            np.stack([10.0 * np.array([1, 2, 3]), np.zeros(3)], axis=-1),
            np.stack([10.0 * np.array([1, 2, 3]), np.zeros(3)], axis=-1),
            np.zeros((3, 2)),
        ],
        axis=0,
    )
    arrays = {"Y_h": Y_h, "v_along": v, "v_side": np.zeros(3)}
    meta = pd.DataFrame({"split": ["train", "train", "val"]})
    table = score_splits(arrays, meta, side_mode="zero")
    train = table.loc[table.split == "train"].iloc[0]
    val = table.loc[table.split == "val"].iloc[0]
    assert train.windows == 2
    assert train.mean_m_1s == pytest.approx(0.0, abs=1e-12)
    assert val.mean_m_1s == pytest.approx(10.0)
    assert val.mean_m_3s == pytest.approx(30.0)
    assert val.rmse_along_2s == pytest.approx(20.0)
    assert error_grows_with_horizon(table.loc[table.split == "val"])


def test_summarize_rmse_penalizes_a_big_miss():
    # Distances 0.3, 0.4, 1.2 at 1 s only (one window each, stacked as 3 rows).
    dist = np.array([[0.3, 0.0, 0.0], [0.4, 0.0, 0.0], [1.2, 0.0, 0.0]])
    d_along = dist.copy()
    d_side = np.zeros_like(dist)
    stats = summarize(d_along, d_side, dist)
    expected = float(np.sqrt((0.3**2 + 0.4**2 + 1.2**2) / 3))
    assert stats["rmse_along_1s"] == pytest.approx(expected)
    assert stats["mean_m_1s"] == pytest.approx((0.3 + 0.4 + 1.2) / 3)


def test_damped_acc_matches_cv_when_accel_is_zero():
    X, _Y, Y_h, v_along, _v_side = synthetic_constant_velocity_window(v_along=12.0, v_side=0.0)
    cv = predict(v_along, side_mode="zero")
    damped = predict_damped_acc(X, v_along, tau=0.8)
    np.testing.assert_allclose(damped, cv, atol=1e-10)
    _, _, dist = errors(Y_h, damped)
    assert np.max(dist) < 1e-10


def test_fit_damped_tau_ignores_val_and_test():
    # Build two accelerating train tracks so tau has a clear optimum, plus garbage val/test.
    t_hist = (np.arange(30) - 29) * 0.1
    t_fut = np.array([1.0, 2.0, 3.0])
    a0, v0, tau_true = 2.0, 10.0, 1.0
    along_h = v0 * t_hist + 0.5 * a0 * t_hist**2
    X_tr = np.zeros((2, 30, 3))
    X_tr[:, :, 0] = along_h
    v_tr = (X_tr[:, 29, 0] - X_tr[:, 24, 0]) / 0.5
    y_true_along = v0 * t_fut + a0 * (tau_true**2) * (
        t_fut / tau_true - 1.0 + np.exp(-t_fut / tau_true)
    )
    Yh_tr = np.stack([np.tile(y_true_along, (2, 1)), np.zeros((2, 3))], axis=-1)

    X = np.concatenate([X_tr, X_tr], axis=0)
    v = np.concatenate([v_tr, v_tr])
    Yh_clean = np.concatenate([Yh_tr, Yh_tr], axis=0)
    Yh_corrupt = Yh_clean.copy()
    Yh_corrupt[2:] = 9999.0
    split = np.array(["train", "train", "val", "test_chi"])

    tau_a = fit_damped_tau(X, v, Yh_clean, split)
    tau_b = fit_damped_tau(X, v, Yh_corrupt, split)
    assert tau_a == tau_b
