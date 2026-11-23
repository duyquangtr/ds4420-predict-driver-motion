"""Constant-speed baseline and error metrics.

The main guess is that the car keeps its current along-road speed and
doesn't drift sideways. Current along speed is the last 0.5 s of
displacement in the road frame (already forward, with a sign). A
second variant also keeps the current sideways speed.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from windows import DATA, HIST

HORIZONS_S = np.array([1.0, 2.0, 3.0])
SPLIT_ORDER = ["train", "val", "test_chi", "test_dc", "run5"]
FIGURES = Path(__file__).resolve().parent.parent / "figures"


def predict(v_along, v_side=None, side_mode="zero"):
    """Predicted (along, side) at 1, 2, and 3 s. Shape (N, 3, 2)."""
    v_along = np.asarray(v_along, dtype=np.float64)[:, None]
    along = v_along * HORIZONS_S
    if side_mode == "zero":
        side = np.zeros_like(along)
    elif side_mode == "const_side":
        if v_side is None:
            raise ValueError("const_side needs v_side")
        side = np.asarray(v_side, dtype=np.float64)[:, None] * HORIZONS_S
    else:
        raise ValueError(f"unknown side_mode {side_mode}")
    return np.stack([along, side], axis=-1)


def predict_damped_acc(X, v_along, tau: float):
    """Damped constant-acceleration predictor (along only, side = 0). Shape (N, 3, 2)."""
    X = np.asarray(X, dtype=np.float64)
    v_along = np.asarray(v_along, dtype=np.float64)
    # v_along covers [-0.5, 0] s; v_old covers [-1.0, -0.5] s (steps 19 to 24).
    v_old = (X[:, 24, 0] - X[:, 19, 0]) / 0.5
    acc = (v_along - v_old) / 0.5
    v_now = v_along + 0.25 * acc
    t = HORIZONS_S[None, :]
    along = v_now[:, None] * t + acc[:, None] * (tau**2) * (t / tau - 1.0 + np.exp(-t / tau))
    side = np.zeros_like(along)
    return np.stack([along, side], axis=-1)


def fit_damped_tau(X, v_along, Y_h, split, grid=None) -> float:
    """Pick damping tau (s) with the lowest 3 s mean miss on train only."""
    if grid is None:
        grid = np.round(np.arange(0.2, 2.01, 0.1), 2)
    tr = np.asarray(split) == "train"
    if not np.any(tr):
        raise ValueError("no train rows to fit tau")
    X_tr, v_tr, y_tr = X[tr], v_along[tr], Y_h[tr]
    best_tau, best_miss = float(grid[0]), float("inf")
    for tau in grid:
        pred = predict_damped_acc(X_tr, v_tr, float(tau))
        _, _, dist = errors(y_tr, pred)
        miss3 = float(np.mean(dist[:, 2]))
        if miss3 < best_miss:
            best_miss, best_tau = miss3, float(tau)
    return best_tau


def errors(Y_h, pred):
    """Along error, side error, and Euclidean distance at each horizon."""
    Y_h = np.asarray(Y_h, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    d_along = pred[..., 0] - Y_h[..., 0]
    d_side = pred[..., 1] - Y_h[..., 1]
    dist = np.hypot(d_along, d_side)
    return d_along, d_side, dist


def summarize(d_along, d_side, dist) -> dict:
    """Mean/median Euclidean error and along/side RMSE, at 1, 2, 3 s."""
    out = {}
    empty = dist.size == 0
    for i, h in enumerate((1, 2, 3)):
        if empty:
            out[f"mean_m_{h}s"] = float("nan")
            out[f"median_m_{h}s"] = float("nan")
            out[f"rmse_along_{h}s"] = float("nan")
            out[f"rmse_side_{h}s"] = float("nan")
            continue
        out[f"mean_m_{h}s"] = float(np.mean(dist[:, i]))
        out[f"median_m_{h}s"] = float(np.median(dist[:, i]))
        out[f"rmse_along_{h}s"] = float(np.sqrt(np.mean(d_along[:, i] ** 2)))
        out[f"rmse_side_{h}s"] = float(np.sqrt(np.mean(d_side[:, i] ** 2)))
    return out


def score_predictions(pred, Y_h, meta: pd.DataFrame, side_mode: str, mask=None) -> pd.DataFrame:
    """One row of metrics per split for any (N, 3, 2) prediction array."""
    d_along, d_side, dist = errors(Y_h, pred)
    if mask is None:
        mask = np.ones(len(meta), dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
    rows = []
    for split in SPLIT_ORDER:
        sel = (meta["split"] == split).to_numpy() & mask
        row = {"split": split, "windows": int(sel.sum()), "side_mode": side_mode}
        row.update(summarize(d_along[sel], d_side[sel], dist[sel]))
        rows.append(row)
    return pd.DataFrame(rows)


def score_splits(arrays: dict, meta: pd.DataFrame, side_mode="zero", mask=None) -> pd.DataFrame:
    """One row of metrics per split. Optional mask selects a subset of windows."""
    pred = predict(arrays["v_along"], arrays["v_side"], side_mode=side_mode)
    return score_predictions(pred, arrays["Y_h"], meta, side_mode=side_mode, mask=mask)


def error_grows_with_horizon(table: pd.DataFrame) -> bool:
    """True if mean Euclidean error increases from 1 s to 2 s to 3 s."""
    return bool(
        (table["mean_m_1s"] <= table["mean_m_2s"]).all()
        and (table["mean_m_2s"] <= table["mean_m_3s"]).all()
    )


def synthetic_constant_velocity_window(v_along=10.0, v_side=0.0, n=HIST, dt=0.1):
    """A perfect constant-velocity track in the road frame (sanity test).

    History ends at the origin. Future is v * t, so the baseline
    should get essentially zero error.
    """
    t_hist = (np.arange(n) - (n - 1)) * dt
    t_fut = (np.arange(n) + 1) * dt
    hist_along = v_along * t_hist
    hist_side = v_side * t_hist
    speed = np.full(n, np.hypot(v_along, v_side), dtype=np.float64)
    X = np.stack([hist_along, hist_side, speed], axis=-1)[None, ...]
    Y = np.stack([v_along * t_fut, v_side * t_fut], axis=-1)[None, ...]
    Y_h = Y[:, [9, 19, 29], :]
    # last 0.5 s average displacement (same rule as the real baseline)
    v_hat_along = (hist_along[-1] - hist_along[-1 - 5]) / 0.5
    v_hat_side = (hist_side[-1] - hist_side[-1 - 5]) / 0.5
    return X, Y, Y_h, np.array([v_hat_along]), np.array([v_hat_side])


def _example_indices(arrays, meta, seed=0):
    """A straight Chicago test window, a lane change if possible, and a DC window."""
    rng = np.random.default_rng(seed)
    picks = []
    side_end = np.abs(arrays["Y"][:, -1, 1])
    chi6 = (meta["split"] == "test_chi").to_numpy()
    dc = (meta["split"] == "test_dc").to_numpy()
    if "lane" in arrays:
        from windows import sustained_lane_change

        lc = sustained_lane_change(arrays["lane"])
    else:
        lc = side_end > 2.0

    def _pick(mask, prefer):
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return
        sub = idx[prefer[idx]]
        idx = sub if len(sub) else idx
        picks.append(int(rng.choice(idx)))

    _pick(chi6, side_end < 0.5)
    _pick(chi6, lc)
    _pick(dc, side_end < 0.5)
    return picks


def plot_examples(arrays, meta, out_path: Path, n_each=1, seed=0):
    """Plot a few windows in the road frame: history, future, and baseline."""
    del n_each  # unused; we always draw the same three examples
    picks = _example_indices(arrays, meta, seed=seed)
    if not picks:
        return None
    pred = predict(arrays["v_along"], arrays["v_side"], side_mode="zero")
    fig, axes = plt.subplots(1, len(picks), figsize=(4.2 * len(picks), 3.8), squeeze=False)
    for ax, i in zip(axes[0], picks, strict=True):
        X, Y = arrays["X"][i], arrays["Y"][i]
        ax.plot(X[:, 0], X[:, 1], color="C0", lw=2, label="history (3 s)")
        ax.plot(Y[:, 0], Y[:, 1], color="black", lw=2, label="true future (3 s)")
        ax.plot(
            pred[i, :, 0],
            pred[i, :, 1],
            color="C1",
            ls="--",
            lw=2,
            marker="o",
            ms=5,
            label="baseline 1/2/3 s",
        )
        ax.scatter([0], [0], color="C3", zorder=5, label="now")
        row = meta.iloc[i]
        ax.set_title(f"{row.site} run {int(row.run)}  car {int(row.car)}")
        ax.set_xlabel("along (m)")
        ax.set_ylabel("side (m)")
        side_vals = np.concatenate([X[:, 1], Y[:, 1], pred[i, :, 1]])
        half = max(4.0, 1.4 * float(np.max(np.abs(side_vals))))
        ax.set_ylim(-half, half)
        ax.axhline(0, color="0.7", lw=0.8)
        ax.axvline(0, color="0.7", lw=0.8)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="best")
    fig.suptitle(
        "Road frame: +along is forward along the road, +side is the driver's left", fontsize=10
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def plot_examples_vs_time(arrays, meta, out_path: Path, seed=0):
    """Same example windows vs time, so the 1/2/3 s marks are easier to see."""
    picks = _example_indices(arrays, meta, seed=seed)
    if not picks:
        return None
    pred = predict(arrays["v_along"], arrays["v_side"], side_mode="zero")
    t_hist = (np.arange(HIST) - (HIST - 1)) * 0.1
    t_fut = (np.arange(30) + 1) * 0.1
    fig, axes = plt.subplots(
        2, len(picks), figsize=(4.2 * len(picks), 6.0), squeeze=False, sharex=True
    )
    for col, i in enumerate(picks):
        X, Y = arrays["X"][i], arrays["Y"][i]
        row = meta.iloc[i]
        axes[0, col].set_title(f"{row.site} run {int(row.run)}  car {int(row.car)}")
        for ax, k, name in ((axes[0, col], 0, "along (m)"), (axes[1, col], 1, "side (m)")):
            ax.plot(t_hist, X[:, k], color="C0", lw=2, label="history")
            ax.plot(t_fut, Y[:, k], color="black", lw=2, label="true future")
            ax.plot(
                HORIZONS_S,
                pred[i, :, k],
                color="C1",
                ls="--",
                lw=2,
                marker="o",
                ms=5,
                label="baseline",
            )
            ax.axvline(0, color="0.7", lw=0.8)
            ax.grid(True, alpha=0.3)
            ax.set_ylabel(name)
        axes[1, col].set_xlabel("time from now (s)")
        axes[0, col].legend(fontsize=7, loc="best")
    fig.suptitle(
        "Same windows vs time. Baseline: constant along speed, no sideways drift.", fontsize=10
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def save_tables(zero: pd.DataFrame, side: pd.DataFrame, dest: Path | None = None):
    dest = dest or DATA
    zero.to_csv(dest / "baseline_zero_side.csv", index=False)
    side.to_csv(dest / "baseline_const_side.csv", index=False)
    # combined table for the report
    keep = ["split", "windows"] + [
        c for c in zero.columns if c.startswith(("mean_", "median_", "rmse_"))
    ]
    a = zero[keep].copy()
    b = (
        side[keep]
        .copy()
        .rename(columns={c: f"lat_{c}" for c in keep if c not in ("split", "windows")})
    )
    # only the mean-miss columns, which are the ones that change for this variant
    combined = a.merge(b[["split", "lat_mean_m_1s", "lat_mean_m_2s", "lat_mean_m_3s"]], on="split")
    combined.to_csv(dest / "baseline_metrics.csv", index=False)
    return combined
