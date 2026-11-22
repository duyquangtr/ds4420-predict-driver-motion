"""Load the TGSIM CSVs, clean them, and save fast Parquet copies."""

from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
DT = 0.1  # seconds between readings


def shrink(df: pd.DataFrame) -> pd.DataFrame:
    """Use smaller number types and round time so comparisons are exact."""
    for col in df.select_dtypes("float64").columns:
        if col != "time":  # keep time at full precision so 8.2 stays 8.2
            df[col] = df[col].astype("float32")
    df["time"] = df["time"].round(1)
    return df


def flip_y(df: pd.DataFrame) -> pd.DataFrame:
    """Flip y so it points up like Chicago's (DC's picture has y pointing down)."""
    df["yloc_kf"] = -df["yloc_kf"]
    return df


def drop_ghosts(df: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    """Drop the speed-0 copy from each repeated (car, time) pair."""
    dup = df.duplicated(key + ["time"], keep=False)
    # Safety check: every repeat must be exactly 1 real row + 1 speed-0 copy.
    pairs = (
        df[dup]
        .groupby(key + ["time"])["speed_kf"]
        .agg(rows="size", zeros=lambda s: (s == 0).sum())
    )
    if not ((pairs["rows"] == 2) & (pairs["zeros"] == 1)).all():
        raise ValueError("Found repeats that aren't one real row + one speed-0 ghost.")
    ghost = dup & (df["speed_kf"] == 0)
    print(f"  ghosts dropped: {ghost.sum():,}")
    return df[~ghost]


def add_segments(df: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    """Start a new segment wherever a car's track skips time."""
    df = df.sort_values(key + ["time"]).reset_index(drop=True)
    gap = df.groupby(key)["time"].diff() > DT * 1.5
    df["seg"] = gap.groupby([df[k] for k in key]).cumsum().astype("int16")
    return df


def clean(name: str, key: list[str]) -> pd.DataFrame:
    df = shrink(pd.read_csv(DATA / f"{name}.csv"))
    if name == "dc":
        df = flip_y(df)  # so left means the driver's left in both cities
    before = len(df)
    df = add_segments(drop_ghosts(df, key), key)
    df["frame"] = (df["time"] * 10).round().astype("int32")
    left = df.duplicated(key + ["time"]).sum()
    n_segs = df.groupby(key)["seg"].max().sum()
    print(
        f"{name}: {before:,} -> {len(df):,} rows "
        f"(removed {before - len(df):,}); repeats left: {left}; extra segments from gaps: {n_segs}"
    )
    df.to_parquet(DATA / f"{name}_clean.parquet", index=False)
    return df


if __name__ == "__main__":
    clean("chicago", ["run_index", "id"])
    clean("dc", ["id"])
