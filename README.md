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

### Road line files

The road-frame code also needs the official lane line files from those same pages. Put them here, with these exact names:

```
data/chicago_extras/I-90-stationary-Run_1-geometry-with-ramps.csv
... through Run_6
data/dc_extras/I395_boundaries_updated.csv
```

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

## 5. Build the windows and score the baseline

```
uv run python src/build.py
```

This takes about 2 minutes. It puts each track into road coordinates (along the road and sideways, with +side = the driver's left), cuts 3 s history / 3 s future windows (computing the history speed channel from past positions so both cities match with no future leak), splits them by car, and scores the baselines. Training is Chicago runs 1-3 plus the earlier part of run 4, validation is the last 3 minutes of run 4, and the held-out sets are Chicago test (run 6), DC, and Chicago run 5. Windows are saved to `data/` and two plots to `figures/`. You should see 712,400 windows in total. The constant-speed baseline (side predicted = 0) has a mean miss at 3 s of 1.965 m on the Chicago test run and 2.061 m on DC (1.966 m and 1.945 m when keeping sideways speed). A stronger damped constant-acceleration baseline (tau = 0.8 s, fit on train only) gets 1.562 m on val, 1.338 m on Chicago test, 1.403 m on DC, and 1.046 m on run 5 at 3 s.

Heading comes from the official lane lines (nearest point, measured over 15 m so the DC lines don't zigzag). The script also checks that moving cars are going forward, and stops if they aren't. If your `data/windows.npz` was built before the speed fix, `load_windows()` stops and asks you to rerun `src/build.py`.

## 6. Run the tests

```
uv run pytest
```

Expect `38 passed`. These include the original cleaning tests plus checks for the road-coordinate math, windows and splits, the forward-travel and speed checks, and the baseline. One test reads the real lane line files and skips if they aren't downloaded.

## 7. Open the notebooks

Run steps 4 and 5 first, because the notebooks check the cleaned files and the built windows. Then open a notebook in VS Code or Cursor, pick the `.venv` kernel, and Run All. Or from the terminal:

```
uv run jupyter lab
```

`01_first_look.ipynb` shows the raw data, the ghost rows next to their real twins, and checks the cleaned row counts. `02_frame_windows_baseline.ipynb` checks the road coordinates, windows, split, and baseline results. Every check is an `assert`, so if a notebook runs to the end with no error, you have the same results we do.

The three prediction methods use those same windows:

- `notebooks/option_a_bayes_linreg_v2.ipynb`: Option A, Bayesian linear regression with a Metropolis sampler written in NumPy. Saves `figures/option_a_traces_shaped_v2.png` and `figures/option_a_val_miss_coverage_v2.png`.
- `notebooks/06_nn.ipynb`: Option C, a small MLP in PyTorch. Saves `figures/nn_training_curves.png`, `figures/nn_plot1_miss_by_horizon.png`, `figures/nn_plot2_lanechange_vs_stay.png`, and `results/nn_summary.md`. A full run takes about 15-30 minutes.
- `notebooks/05_time_series.ipynb`: a time-series AutoReg model. Saves `figures/autoreg_vs_baselines.png`.

## Project layout

```
data/                     raw CSVs, lane line files, cleaned Parquet, built windows (not in git)
figures/road_frame_examples.png
figures/road_frame_vs_time.png
figures/option_a_traces_shaped_v2.png
figures/option_a_val_miss_coverage_v2.png
figures/nn_plot1_miss_by_horizon.png
figures/nn_plot2_lanechange_vs_stay.png
figures/nn_training_curves.png
figures/autoreg_vs_baselines.png
notebooks/01_first_look.ipynb
notebooks/02_frame_windows_baseline.ipynb
notebooks/05_time_series.ipynb             AutoReg time series
notebooks/06_nn.ipynb                      MLP
notebooks/option_a_bayes_linreg_v2.ipynb   Bayesian linear regression
results/nn_summary.md     MLP score summary
src/load_data.py          cleaning
src/road_heading.py       road direction from the official lane lines
src/road_frame.py         turns x/y into forward and sideways distance
src/windows.py            3 s history / 3 s future windows and the splits
src/baseline.py           constant-speed and damped baselines and their scores
src/build.py              runs the steps above end to end
tests/                    pytest tests for each file in src/
pyproject.toml, uv.lock   package list and exact versions
```
