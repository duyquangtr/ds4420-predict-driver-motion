"""Cut cleaned tracks into 3 s history + 3 s future windows, and assign splits.

A window stays inside one (car, segment). Heading is the road direction
at "now", not the car's own heading.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from road_frame import DT, to_road_frame
from road_heading import chicago_heading, dc_heading

DATA = Path(__file__).resolve().parent.parent / "data"

HIST = 30  # 3 s of input
FUT = 30  # 3 s to predict
WIN = HIST + FUT
STRIDE = 10  # 1 s between window starts
VEL_STEPS = 5  # 0.5 s used to estimate current speed
VAL_SECONDS = 180  # last 3 minutes of Chicago run 4 are validation
HORIZON_STEPS = (10, 20, 30)  # 1 s, 2 s, 3 s into the future
LC_HOLD_BEFORE = 20  # a real lane change: 2 s in the old lane before crossing
LC_HOLD_AFTER = 10  # ... and at least 1 s in the new lane after (on the full track)


def car_keys(site: str) -> list[str]:
    return ["run_index", "id"] if site == "chicago" else ["id"]


def run4_cut_time(chicago: pd.DataFrame) -> float:
    """Last 3 minutes of run 4 start here (seconds)."""
    return float(chicago.loc[chicago["run_index"] == 4, "time"].max()) - VAL_SECONDS


def split_of_car(site: str, run: int, tmin: float, tmax: float, cut: float) -> str:
    """Assign one car to a split. Run-4 cars that cross the cut are 'drop'."""
    if site == "dc":
        return "test_dc"
    if run in (1, 2, 3):
        return "train"
    if run == 4:
        if tmax < cut:
            return "train"
        if tmin >= cut:
            return "val"
        return "drop"
    if run == 5:
        return "run5"
    if run == 6:
        return "test_chi"
    raise ValueError(f"unexpected run {run}")


def _windows_from_track(x, y, frame, theta, lane=None):
    """Build every valid window on one segment. Returns None if none fit.

    theta is the road heading at each point, or one heading for the whole track.
    """
    n = len(x)
    if n < WIN:
        return None
    starts = np.arange(0, n - WIN + 1, STRIDE)
    if not np.all(np.diff(frame) == 1):
        ok = [s for s in starts if np.all(np.diff(frame[s : s + WIN]) == 1)]
        starts = np.asarray(ok, dtype=int)
        if len(starts) == 0:
            return None
    idx = starts[:, None] + np.arange(WIN)
    xx, yy = x[idx], y[idx]
    origin_x = xx[:, HIST - 1]
    origin_y = yy[:, HIST - 1]
    theta_arr = np.asarray(theta, dtype=np.float64)
    if theta_arr.ndim == 0:
        theta_win = np.full(len(starts), float(theta_arr))
    else:
        theta_win = theta_arr[idx[:, HIST - 1]]
    along, side = to_road_frame(xx, yy, origin_x, origin_y, theta_win)
    # Causal backward speed from history positions (step 0 copies step 1).
    step_speed = np.hypot(np.diff(along[:, :HIST], axis=1), np.diff(side[:, :HIST], axis=1)) / DT
    causal_speed = np.concatenate([step_speed[:, :1], step_speed], axis=1)
    X = np.stack([along[:, :HIST], side[:, :HIST], causal_speed], axis=-1)
    Y = np.stack([along[:, HIST:], side[:, HIST:]], axis=-1)
    # future steps 10, 20, 30 are 0-based indices 9, 19, 29
    Y_h = Y[:, [s - 1 for s in HORIZON_STEPS], :]
    dt = VEL_STEPS * DT
    v_along = (along[:, HIST - 1] - along[:, HIST - 1 - VEL_STEPS]) / dt
    v_side = (side[:, HIST - 1] - side[:, HIST - 1 - VEL_STEPS]) / dt
    out = {
        "X": X.astype("float32"),
        "Y": Y.astype("float32"),
        "Y_h": Y_h.astype("float32"),
        "v_along": v_along.astype("float32"),
        "v_side": v_side.astype("float32"),
        "theta": theta_win.astype("float32"),
        "start_frame": frame[idx[:, 0]].astype("int32"),
        "now_frame": frame[idx[:, HIST - 1]].astype("int32"),
    }
    if lane is not None:
        lane = np.asarray(lane)
        out["lane"] = lane[idx].astype("int16")
        out["lc_step"] = lane_change_step(lane, idx[:, HIST - 1])
    return out


def sustained_crossings(lane) -> np.ndarray:
    """True at i if the lane changes there and holds: 2 s in the old lane
    before, and at least 1 s in the new lane after.
    """
    lane = np.asarray(lane)
    n = len(lane)
    out = np.zeros(n, dtype=bool)
    for i in np.flatnonzero(lane[1:] != lane[:-1]) + 1:
        if i < LC_HOLD_BEFORE or i + LC_HOLD_AFTER > n:
            continue
        before = lane[i - LC_HOLD_BEFORE : i]
        after = lane[i : i + LC_HOLD_AFTER]
        out[i] = np.all(before == lane[i - 1]) and np.all(after == lane[i])
    return out


def lane_change_step(lane, now_idx) -> np.ndarray:
    """Future step (1..FUT) of the first sustained lane change, or 0.

    Uses the whole track, so a late crossing still counts if the new
    lane is held after the window ends.
    """
    lane = np.asarray(lane)
    real = sustained_crossings(lane)
    steps = np.zeros(len(now_idx), dtype=np.int8)
    for w, t in enumerate(np.asarray(now_idx)):
        future = lane[t + 1 : t + FUT + 1]
        moved = np.flatnonzero(future != lane[t])
        if len(moved) and real[t + 1 + moved[0]]:
            steps[w] = moved[0] + 1
    return steps


def sustained_lane_change(lane, hold: int = 20) -> np.ndarray:
    """True if a window stays in one lane for `hold` history steps and a
    different lane for the last `hold` future steps (ignores 1-frame flickers).
    `lane` has shape (N, 60) = 30 history + 30 future.
    """
    lane = np.asarray(lane)
    pre = lane[:, HIST - hold : HIST]
    post = lane[:, WIN - hold : WIN]
    pre_ok = np.all(pre == pre[:, -1:], axis=1)
    post_ok = np.all(post == post[:, -1:], axis=1)
    return pre_ok & post_ok & (pre[:, -1] != post[:, -1])


def car_split_table(chicago: pd.DataFrame, dc: pd.DataFrame, cut: float) -> pd.DataFrame:
    """One row per car with its time range and split label."""
    rows = []
    chi_cars = chicago.groupby(["run_index", "id"], sort=False)["time"].agg(tmin="min", tmax="max")
    for (run, car), r in chi_cars.iterrows():
        rows.append(
            {
                "site": "chicago",
                "run": int(run),
                "car": int(car),
                "tmin": float(r.tmin),
                "tmax": float(r.tmax),
                "split": split_of_car("chicago", int(run), float(r.tmin), float(r.tmax), cut),
            }
        )
    dc_cars = dc.groupby("id", sort=False)["time"].agg(tmin="min", tmax="max")
    for car, r in dc_cars.iterrows():
        rows.append(
            {
                "site": "dc",
                "run": 0,
                "car": int(car),
                "tmin": float(r.tmin),
                "tmax": float(r.tmax),
                "split": "test_dc",
            }
        )
    return pd.DataFrame(rows)


def build_site(df: pd.DataFrame, site: str, lookups, splits: pd.DataFrame):
    """Windows and metadata for one site. Dropped cars are skipped."""
    key = car_keys(site)
    split_map = {(int(r.run), int(r.car)): r.split for r in splits.itertuples() if r.site == site}
    chunks = []
    metas = []
    df = df.sort_values(key + ["seg", "frame"])
    for keys, g in df.groupby(key + ["seg"], sort=False):
        if site == "chicago":
            run, car, seg = int(keys[0]), int(keys[1]), int(keys[2])
            lookup = lookups[run]
        else:
            run, car, seg = 0, int(keys[0]), int(keys[1])
            lookup = lookups
        split = split_map[(run, car)]
        if split == "drop":
            continue
        x = g["xloc_kf"].to_numpy()
        y = g["yloc_kf"].to_numpy()
        theta = lookup(x, y)
        out = _windows_from_track(
            x,
            y,
            g["frame"].to_numpy(),
            theta,
            lane=g["lane_kf"].to_numpy() if "lane_kf" in g.columns else None,
        )
        if out is None:
            continue
        n = len(out["X"])
        chunks.append(out)
        metas.append(
            pd.DataFrame(
                {
                    "site": site,
                    "run": run,
                    "car": car,
                    "seg": seg,
                    "start_frame": out["start_frame"],
                    "now_frame": out["now_frame"],
                    "split": split,
                    "theta": out["theta"],
                }
            )
        )
        assert n == len(metas[-1])
    if not chunks:
        raise ValueError(f"no windows built for {site}")
    skip = {"theta"}
    arrays = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0] if k not in skip}
    arrays["theta"] = np.concatenate([c["theta"] for c in chunks], axis=0)
    meta = pd.concat(metas, ignore_index=True)
    return arrays, meta


def plain_speed(arrays: dict) -> np.ndarray:
    """Speed over the last 0.5 s from displacement size (doesn't use theta).

    "Now" is the origin, so the point 0.5 s earlier is already the
    displacement. Rotating the frame doesn't change its length, even
    if theta is backwards.
    """
    dt = VEL_STEPS * DT
    prev = arrays["X"][:, HIST - 1 - VEL_STEPS, :2]
    return np.hypot(prev[:, 0], prev[:, 1]) / dt


def assert_forward_travel(arrays: dict, meta: pd.DataFrame) -> dict[str, float]:
    """Moving cars should have positive along-road speed, checked per run.

    "Moving" means plain speed over the last 0.5 s is above 1 m/s. If we
    filtered on v_along instead, a backwards heading would drop every
    moving car and this check would pass by accident.
    """
    moving = plain_speed(arrays) > 1.0
    medians: dict[str, float] = {}
    runs = sorted(int(r) for r in meta["run"].unique())
    for run in runs:
        name = "dc" if run == 0 else f"run {run}"
        sel = moving & (meta["run"].to_numpy() == run)
        n = int(sel.sum())
        if n == 0:
            raise ValueError(f"{name}: no moving windows (speed > 1 m/s) to check travel direction")
        med = float(np.median(arrays["v_along"][sel]))
        medians[name] = med
        if med <= 0:
            raise ValueError(f"{name}: median v_along for moving cars is {med}, expected > 0")
    return medians


def assert_causal_speed(X: np.ndarray) -> None:
    """Raise if the speed at "now" isn't the speed over the 0.1 s before "now".

    Files built from speed_kf fail this, because in Chicago it already used
    the next position.
    """
    back = np.hypot(X[:, HIST - 2, 0], X[:, HIST - 2, 1]) / DT
    if not np.allclose(X[:, HIST - 1, 2], back, atol=1e-3):
        raise ValueError(
            "speed at 'now' doesn't match the last 0.1 s of positions, so this "
            "windows.npz was built before the speed fix. Rerun: uv run python src/build.py"
        )


def build_all(chicago: pd.DataFrame, dc: pd.DataFrame):
    """Build windows for both sites. Returns arrays, meta, and car splits."""
    cut = run4_cut_time(chicago)
    cars = car_split_table(chicago, dc, cut)
    print("building road headings from official lane lines...")
    chi_lookups = {run: chicago_heading(run) for run in range(1, 7)}
    dc_lookup = dc_heading()
    chi_arr, chi_meta = build_site(chicago, "chicago", chi_lookups, cars)
    dc_arr, dc_meta = build_site(dc, "dc", dc_lookup, cars)
    arrays = {k: np.concatenate([chi_arr[k], dc_arr[k]], axis=0) for k in chi_arr}
    meta = pd.concat([chi_meta, dc_meta], ignore_index=True)
    # At "now" the car should be at the origin, and moving cars should go forward.
    now_along = arrays["X"][:, HIST - 1, 0]
    now_side = arrays["X"][:, HIST - 1, 1]
    if not (np.nanmax(np.abs(now_along)) < 1e-4 and np.nanmax(np.abs(now_side)) < 1e-4):
        raise ValueError("road-frame origin is not (0, 0) at the last history step")
    assert_causal_speed(arrays["X"])
    medians = assert_forward_travel(arrays, meta)
    return arrays, meta, cars, cut, medians


def split_counts(meta: pd.DataFrame, cars: pd.DataFrame) -> pd.DataFrame:
    """Cars and windows in each split (dropped cars have no windows)."""
    order = ["train", "val", "test_chi", "test_dc", "run5", "drop"]
    car_n = cars.groupby("split").size()
    win_n = meta.groupby("split").size()
    win_cars = meta.groupby("split")[["site", "run", "car"]].apply(
        lambda g: g.drop_duplicates().shape[0]
    )
    rows = []
    for s in order:
        rows.append(
            {
                "split": s,
                "cars": int(car_n.get(s, 0)),
                "cars_with_windows": int(win_cars.get(s, 0)),
                "windows": int(win_n.get(s, 0)),
            }
        )
    return pd.DataFrame(rows)


def save_windows(arrays: dict, meta: pd.DataFrame, cars: pd.DataFrame, dest: Path | None = None):
    dest = dest or DATA
    dest.mkdir(parents=True, exist_ok=True)
    payload = {
        "X": arrays["X"],
        "Y": arrays["Y"],
        "Y_h": arrays["Y_h"],
        "v_along": arrays["v_along"],
        "v_side": arrays["v_side"],
        "theta": arrays["theta"],
    }
    if "lane" in arrays:
        payload["lane"] = arrays["lane"]
        payload["lc_step"] = arrays["lc_step"]
    np.savez_compressed(dest / "windows.npz", **payload)
    meta.to_parquet(dest / "windows_meta.parquet", index=False)
    cars.to_parquet(dest / "car_splits.parquet", index=False)


def load_windows(dest: Path | None = None):
    dest = dest or DATA
    data = np.load(dest / "windows.npz")
    arrays = {k: data[k] for k in data.files}
    assert_causal_speed(arrays["X"])
    meta = pd.read_parquet(dest / "windows_meta.parquet")
    cars = pd.read_parquet(dest / "car_splits.parquet")
    return arrays, meta, cars
