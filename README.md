# DS4420: Predicting Driver Motion

We predict where a car on the highway will be (position and speed) 1 to 3 seconds ahead, using TGSIM vehicle trajectory data from Chicago (I-90/I-94) and Washington DC (I-395).

## 1. Install uv

We use [uv](https://docs.astral.sh/uv/getting-started/installation/) to manage Python and packages. Install it once:

- Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
- Mac/Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`

You don't need to install Python yourself; uv downloads the right version.

## 2. Get the code and packages

```
git clone https://github.com/duyquangtr/ds4420-predict-driver-motion.git
cd ds4420-predict-driver-motion
uv sync
```

`uv sync` creates a `.venv` folder with the same package versions everyone else has (from `uv.lock`). Run every command below from this project folder.

## 3. Download the data

The data isn't in git because the files are big. Download both CSVs into the `data/` folder with exactly these names:

| Save as | Dataset | Size |
|---|---|---|
| `data/chicago.csv` | [TGSIM I-90/I-94 Stationary](https://data.transportation.gov/Automobiles/Third-Generation-Simulation-Data-TGSIM-I-90-I-94-S/9uas-hf8b) | ~310 MB |
| `data/dc.csv` | [TGSIM I-395](https://data.transportation.gov/Automobiles/Third-Generation-Simulation-Data-TGSIM-I-395-Traje/97n2-kuqi) | ~230 MB |

On each page, click Export and download as CSV, then rename the file. Or download straight from the terminal:

Windows (PowerShell):
```
mkdir data -Force
curl.exe -L -o data/chicago.csv "https://data.transportation.gov/api/views/9uas-hf8b/rows.csv?accessType=DOWNLOAD"
curl.exe -L -o data/dc.csv "https://data.transportation.gov/api/views/97n2-kuqi/rows.csv?accessType=DOWNLOAD"
```

Mac/Linux:
```
mkdir -p data
curl -L -o data/chicago.csv "https://data.transportation.gov/api/views/9uas-hf8b/rows.csv?accessType=DOWNLOAD"
curl -L -o data/dc.csv "https://data.transportation.gov/api/views/97n2-kuqi/rows.csv?accessType=DOWNLOAD"
```

The first line of `chicago.csv` should start with `id,time,xloc_kf,yloc_kf,lane_kf,speed_kf` and end with `av,run_index`. `dc.csv` has the same columns without `av` and `run_index`.

## 4. Clean the data

```
uv run python src/load_data.py
```

This reads both CSVs, cleans them, and saves `data/chicago_clean.parquet` and `data/dc_clean.parquet`. It takes under a minute. You should see:

```
  ghosts dropped: 0
chicago: 4,023,022 -> 4,023,022 rows (removed 0); repeats left: 0; extra segments from gaps: 23
  ghosts dropped: 26,649
dc: 4,323,461 -> 4,296,812 rows (removed 26,649); repeats left: 0; extra segments from gaps: 0
```

If your numbers are different, your download is probably incomplete or a different version. Re-download before going further.

What the cleaning does:
- **Ghost rows (DC only):** 26,649 times a car has two rows at the same moment, one real and one with speed 0 and acceleration −20. We drop the speed-0 copy. Cars that are really stopped are kept. If a repeat ever doesn't match this pattern, the script stops with an error instead of guessing.
- **Car identity (Chicago):** car ids restart in each of the 6 runs, so a car is `run_index` + `id`, not `id` alone.
- **Gaps:** if a car's track skips time, the `seg` column starts a new segment so we never treat the jump as real motion (23 such gaps in Chicago).
- **New columns:** `seg` (segment number within a car) and `frame` (time × 10 as a whole number, so "10 steps ahead" is exact).
- **Smaller files:** measurements are stored as float32; `time` stays exact.

From here on, all code should load the Parquet files, not the raw CSVs:

```python
chi = pd.read_parquet("data/chicago_clean.parquet")   # use "../data/..." from inside notebooks/
dc = pd.read_parquet("data/dc_clean.parquet")
```

## 5. Run the tests

```
uv run pytest
```

Expect `3 passed`. These check the ghost rule on tiny made-up tables (ghost dropped, stopped car kept, unexpected repeat raises an error). Run them after changing `src/load_data.py`.

## 6. Open the notebook

Run step 4 first, because the notebook checks the cleaned files. Then open `notebooks/01_first_look.ipynb` in VS Code or Cursor, pick the `.venv` kernel, and Run All. Or from the terminal:

```
uv run jupyter lab
```

It shows the raw data, the ghost rows next to their real twins, and checks the cleaned row counts. Every check is an `assert`, so if it runs to the end with no error, you have the same data we do.

## Project layout

```
data/                     raw CSVs and cleaned Parquet files (not in git)
notebooks/01_first_look.ipynb
src/load_data.py          the cleaning script
tests/test_load_data.py
pyproject.toml, uv.lock   package list and exact versions
```
