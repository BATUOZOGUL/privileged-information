import numpy as np
import pandas as pd
import pytest

from privileged_information.data import (
    load_matches,
    load_trucks,
    split_truck_features,
    team_differences,
)


def matches(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    return pd.DataFrame(
        {
            "Unnamed: 0": range(n),
            "matchID": [f"M{i // 2}" for i in range(n)],
            "blueTotalGold": rng.integers(100, 200, n),
            "redTotalGold": rng.integers(100, 200, n),
            "blueFirstBlood": rng.random(n) > 0.5,
            "redFirstBlood": rng.random(n) > 0.5,
            "blueWin": [1, 0] * (n // 2),
            "redWin": [0, 1] * (n // 2),
        }
    )


def test_differences_leave_out_the_result():
    differences = team_differences(matches())
    assert list(differences) == ["TotalGold_diff"]


def test_no_match_is_in_both_sets(tmp_path):
    for moment in (40, 80):
        matches().to_csv(tmp_path / f"full_data_{moment}.csv", index=False)
    data = load_matches(tmp_path, one_row_per_match=False)
    assert not set(data.groups[data.train]) & set(data.groups[data.test])


def test_different_snapshots_are_refused(tmp_path):
    matches().to_csv(tmp_path / "full_data_40.csv", index=False)
    matches()[::-1].to_csv(tmp_path / "full_data_80.csv", index=False)
    with pytest.raises(ValueError, match="same matches"):
        load_matches(tmp_path, one_row_per_match=False)


def test_licence_text_above_the_header_is_skipped(tmp_path):
    rows = "\n".join(f"{'pos' if i % 5 == 0 else 'neg'},{i},na" for i in range(50))
    path = tmp_path / "aps_failure_training_set.csv"
    path.write_text(f"A licence text\nof two lines\nclass,a,b\n{rows}\n")
    data = load_trucks(tmp_path)
    assert (len(data.X_train), len(data.X_test)) == (35, 15)
    assert data.y_train.sum() + data.y_test.sum() == 10


def test_strongest_sensors_become_privileged_and_leave_the_regular_ones():
    rng = np.random.default_rng(1)
    y = np.tile([0, 1], 50)
    frame = pd.DataFrame({"noise": rng.normal(size=100), "signal": y + rng.normal(0, 0.1, 100)})
    regular, privileged, evaluation = split_truck_features(frame, y, frame[:10], 1)
    assert regular.shape == (100, 1)
    assert evaluation.shape == (10, 1)
    assert abs(np.corrcoef(privileged[:, 0], y)[0, 1]) > 0.9
    assert abs(np.corrcoef(regular[:, 0], y)[0, 1]) < 0.3


def test_evaluation_rows_do_not_influence_the_training_rows():
    rng = np.random.default_rng(2)
    y = np.tile([0, 1], 20)
    frame = pd.DataFrame(rng.normal(size=(40, 4)), columns=list("abcd"))
    first = split_truck_features(frame, y, frame[:5], 1)
    second = split_truck_features(frame, y, frame[:5] * 1000, 1)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])
