"""Build windows from the cleaned data, score the baseline, and save figures."""

from pathlib import Path

import numpy as np
import pandas as pd

from baseline import (
    FIGURES,
    error_grows_with_horizon,
    fit_damped_tau,
    plot_examples,
    plot_examples_vs_time,
    predict_damped_acc,
    save_tables,
    score_predictions,
    score_splits,
)
from windows import DATA, build_all, save_windows, split_counts, sustained_lane_change

ROOT = Path(__file__).resolve().parent.parent


def unit_ratio(df: pd.DataFrame, key: list[str]) -> float:
    """Median of speed_kf / (step distance / dt) on moving 0.1 s steps."""
    d = df.sort_values(key + ["time"])
    dx = d.groupby(key, sort=False)["xloc_kf"].diff()
    dy = d.groupby(key, sort=False)["yloc_kf"].diff()
    dt = d.groupby(key, sort=False)["time"].diff()
    fd = np.hypot(dx, dy) / dt
    ok = dt.between(0.09, 0.11) & (d["speed_kf"] > 1) & (fd > 1e-3)
    return float((d.loc[ok, "speed_kf"] / fd[ok]).median())


def main():
    chi = pd.read_parquet(DATA / "chicago_clean.parquet")
    dc = pd.read_parquet(DATA / "dc_clean.parquet")
    print(f"loaded chicago {len(chi):,}  dc {len(dc):,}")

    chi_ratio = unit_ratio(chi, ["run_index", "id"])
    dc_ratio = unit_ratio(dc, ["id"])
    print(
        f"position scale (speed_kf / finite-diff speed): chicago {chi_ratio:.4f}, dc {dc_ratio:.4f}"
    )
    if abs(dc_ratio - 1.0) < 0.05:
        print("DC x/y are already in meters. No 0.3 m/px conversion applied.")
    elif abs(dc_ratio - 0.3) < 0.05:
        print("DC x/y look like pixels. Converting by 0.3 m/px.")
        dc = dc.copy()
        dc["xloc_kf"] = dc["xloc_kf"] * 0.3
        dc["yloc_kf"] = dc["yloc_kf"] * 0.3
    else:
        raise ValueError(f"unexpected DC scale ratio {dc_ratio}")

    ramp_cols = [c for c in list(chi.columns) + list(dc.columns) if "ramp" in c.lower()]
    if ramp_cols:
        print("ramp columns found:", ramp_cols)
    else:
        print("no ramp flag in these CSVs; not inventing one.")

    print("building windows...")
    arrays, meta, cars, cut, medians = build_all(chi, dc)
    save_windows(arrays, meta, cars)
    counts = split_counts(meta, cars)
    counts.to_csv(DATA / "split_counts.csv", index=False)

    print(f"run 4 cut_time = {cut:.1f} s")
    print(
        "median v_along for moving cars (m/s):",
        {k: round(v, 2) for k, v in medians.items()},
    )
    print(counts.to_string(index=False))
    n = len(meta)
    assert n == 712_400, n
    assert int(counts.loc[counts.split == "val", "cars"].iloc[0]) == 370
    assert int(counts.loc[counts.split == "val", "windows"].iloc[0]) == 16_100

    zero = score_splits(arrays, meta, side_mode="zero")
    side = score_splits(arrays, meta, side_mode="const_side")
    if not error_grows_with_horizon(zero):
        raise ValueError("baseline mean error did not grow with horizon (possible bug)")
    save_tables(zero, side)
    print("\nbaseline (side predicted = 0), mean Euclidean m (not RMSE):")
    cols = [
        "split",
        "windows",
        "mean_m_1s",
        "mean_m_2s",
        "mean_m_3s",
        "median_m_1s",
        "median_m_2s",
        "median_m_3s",
        "rmse_along_1s",
        "rmse_along_2s",
        "rmse_along_3s",
        "rmse_side_1s",
        "rmse_side_2s",
        "rmse_side_3s",
    ]
    print(zero[cols].round(3).to_string(index=False))
    print("\nbaseline variant (constant sideways speed), mean Euclidean m:")
    print(side[["split", "mean_m_1s", "mean_m_2s", "mean_m_3s"]].round(3).to_string(index=False))

    tau = fit_damped_tau(arrays["X"], arrays["v_along"], arrays["Y_h"], meta["split"].to_numpy())
    damped_pred = predict_damped_acc(arrays["X"], arrays["v_along"], tau)
    damped = score_predictions(
        damped_pred, arrays["Y_h"], meta, side_mode=f"damped_acc_tau_{tau:g}"
    )
    damped.to_csv(DATA / "baseline_damped_acc.csv", index=False)
    print(f"\ndamped constant-acceleration baseline (train-fit tau={tau:g} s, side=0):")
    print(damped[cols].round(3).to_string(index=False))

    lc = sustained_lane_change(arrays["lane"])
    print(f"\nsustained lane-change windows: {int(lc.sum()):,} / {len(lc):,}")
    lc_zero = score_splits(arrays, meta, side_mode="zero", mask=lc)
    lc_side = score_splits(arrays, meta, side_mode="const_side", mask=lc)
    lc_zero.to_csv(DATA / "baseline_zero_side_lanechange.csv", index=False)
    lc_side.to_csv(DATA / "baseline_const_side_lanechange.csv", index=False)
    print("lane-change subset, side=0:")
    print(lc_zero[cols].round(3).to_string(index=False))
    print("lane-change subset, constant sideways speed, mean Euclidean m and side RMSE:")
    print(
        lc_side[
            [
                "split",
                "windows",
                "mean_m_1s",
                "mean_m_2s",
                "mean_m_3s",
                "rmse_side_1s",
                "rmse_side_2s",
                "rmse_side_3s",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )

    # Lane changes grouped by when the crossing happens in the next 3 s.
    # The subset above only keeps crossings in about the first 1 s.
    step = arrays["lc_step"]
    bands = {"0-1 s": (1, 10), "1-2 s": (11, 20), "2-3 s": (21, 30), "any 0-3 s": (1, 30)}
    rows = []
    for band, (lo, hi) in bands.items():
        mask = (step >= lo) & (step <= hi)
        for mode in ("zero", "const_side"):
            t = score_splits(arrays, meta, side_mode=mode, mask=mask)
            rows.append(t.assign(crossing=band))
    by_time = pd.concat(rows, ignore_index=True)
    by_time.to_csv(DATA / "baseline_lanechange_by_time.csv", index=False)
    show = by_time[by_time.split.isin(["test_chi", "test_dc", "run5"])]
    print("\nlane changes by time until the crossing (mean Euclidean m, side RMSE m):")
    print(
        show[
            [
                "split",
                "crossing",
                "side_mode",
                "windows",
                "mean_m_1s",
                "mean_m_2s",
                "mean_m_3s",
                "rmse_side_1s",
                "rmse_side_2s",
                "rmse_side_3s",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )

    fig1 = FIGURES / "road_frame_examples.png"
    plot_examples(arrays, meta, fig1, seed=1)
    fig2 = FIGURES / "road_frame_vs_time.png"
    plot_examples_vs_time(arrays, meta, fig2, seed=1)
    print("saved", fig1, fig2)
    print("done.")


if __name__ == "__main__":
    main()
