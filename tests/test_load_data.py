import pandas as pd
import pytest

from load_data import drop_ghosts


def test_ghost_dropped_real_row_kept():
    df = pd.DataFrame(
        {"id": [1, 1, 1], "time": [0.0, 0.1, 0.1], "speed_kf": [5.0, 0.0, 5.1]}
    )
    out = drop_ghosts(df, ["id"])
    assert out["speed_kf"].tolist() == [5.0, 5.1]


def test_stopped_car_kept():
    df = pd.DataFrame(
        {"id": [1, 1, 1], "time": [0.0, 0.1, 0.2], "speed_kf": [0.0, 0.0, 0.0]}
    )
    out = drop_ghosts(df, ["id"])
    assert len(out) == 3


def test_odd_repeat_raises():
    df = pd.DataFrame({"id": [1, 1], "time": [0.1, 0.1], "speed_kf": [5.0, 5.2]})
    with pytest.raises(ValueError):
        drop_ghosts(df, ["id"])
