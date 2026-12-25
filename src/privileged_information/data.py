"""Loading and splitting the two datasets without leaking information."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42


@dataclass(frozen=True)
class TruckData:
    """Sensor readings of trucks. The label is 1 when the air pressure system failed."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray


@dataclass(frozen=True)
class MatchData:
    """The same matches at two moments: early for the student, late as privileged information."""

    early: np.ndarray
    late: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    train: np.ndarray
    test: np.ndarray


def load_trucks(folder: Path) -> TruckData:
    path = folder / "aps_failure_training_set.csv"
    with path.open(encoding="utf-8") as file:
        header = next(number for number, line in enumerate(file) if line.startswith("class,"))
    frame = pd.read_csv(path, na_values="na", skiprows=header)
    y = frame["class"].map({"neg": 0, "pos": 1}).to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        frame.drop(columns="class"), y, test_size=0.3, stratify=y, random_state=SEED
    )
    return TruckData(X_train, X_test, y_train, y_test)


def team_differences(frame: pd.DataFrame) -> pd.DataFrame:
    """Blue minus red for every measure that both teams have, without the result of the match."""
    differences = {}
    for column in frame.columns:
        measure = column.removeprefix("blue")
        if column == measure or measure == "Win" or f"red{measure}" not in frame:
            continue
        if np.issubdtype(frame[column].dtype, np.number):
            blue, red = frame[column].astype(float), frame[f"red{measure}"].astype(float)
            differences[f"{measure}_diff"] = blue - red
    return pd.DataFrame(differences, index=frame.index)


def load_matches(folder: Path, *, one_row_per_match: bool) -> MatchData:
    """Read the snapshots at 40% and 80% of each match.

    The split is made by match, so that no match is in both the training and the test set.
    """
    early = pd.read_csv(folder / "full_data_40.csv")
    late = pd.read_csv(folder / "full_data_80.csv")
    if one_row_per_match:
        early, late = (
            frame.drop_duplicates("matchID").sort_values("matchID") for frame in (early, late)
        )
        shared = np.intersect1d(early["matchID"], late["matchID"])
        early, late = (frame[frame["matchID"].isin(shared)] for frame in (early, late))
    if not np.array_equal(early["matchID"], late["matchID"]):
        raise ValueError("The two snapshots do not contain the same matches in the same order")

    X_early, X_late = team_differences(early), team_differences(late)
    columns = sorted(set(X_early) & set(X_late))
    y = early["blueWin"].astype(int).to_numpy()
    groups = early["matchID"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train, test = next(splitter.split(X_early, y, groups))
    return MatchData(
        X_early[columns].to_numpy(), X_late[columns].to_numpy(), y, groups, train, test
    )


def rank_by_correlation(X: pd.DataFrame, y: np.ndarray) -> list[str]:
    """Columns from the strongest to the weakest absolute correlation with the label."""
    correlation = X.corrwith(pd.Series(y, index=X.index)).abs()
    return correlation.sort_values(ascending=False).index.tolist()


def split_truck_features(
    X_train: pd.DataFrame, y_train: np.ndarray, X_eval: pd.DataFrame, n_privileged: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Make the strongest sensors privileged and return (regular, privileged, regular_eval).

    Medians, correlations and scales all come from the training rows only.
    """
    imputer = SimpleImputer(strategy="median").fit(X_train)
    train = pd.DataFrame(imputer.transform(X_train), columns=X_train.columns)
    evaluation = pd.DataFrame(imputer.transform(X_eval), columns=X_train.columns)

    ranking = rank_by_correlation(train, y_train)
    privileged, regular = ranking[:n_privileged], ranking[n_privileged:]
    scaler = StandardScaler().fit(train[regular].to_numpy())
    return (
        scaler.transform(train[regular].to_numpy()),
        StandardScaler().fit_transform(train[privileged].to_numpy()),
        scaler.transform(evaluation[regular].to_numpy()),
    )
