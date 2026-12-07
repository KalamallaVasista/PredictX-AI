
from pathlib import Path

import pandas as pd


# Locate the project root and FD001 dataset directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "CMAPSSData"

# FD001 contains 26 columns:
# 2 identifiers + 3 operating settings + 21 sensor measurements.
COLUMN_NAMES = [
    "engine_id",
    "cycle",
    "setting_1",
    "setting_2",
    "setting_3",
] + [f"sensor_{i}" for i in range(1, 22)]


def load_sensor_data(file_path: Path) -> pd.DataFrame:
    """Load a C-MAPSS sensor data file."""

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    data = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        usecols=range(26),
        names=COLUMN_NAMES,
    )

    return data


def load_train_data() -> pd.DataFrame:
    """Load FD001 training data."""

    return load_sensor_data(DATA_DIR / "train_FD001.txt")


def load_test_data() -> pd.DataFrame:
    """Load FD001 test data."""

    return load_sensor_data(DATA_DIR / "test_FD001.txt")


def load_test_rul() -> pd.Series:
    """Load the actual RUL values for FD001 test engines."""

    file_path = DATA_DIR / "RUL_FD001.txt"

    if not file_path.exists():
        raise FileNotFoundError(f"RUL file not found: {file_path}")

    rul = pd.read_csv(file_path, sep=r"\s+", header=None)

    return rul.iloc[:, 0].rename("RUL")


def load_fd001_data():
    """Load all three FD001 datasets."""

    train_data = load_train_data()
    test_data = load_test_data()
    test_rul = load_test_rul()

    if test_data["engine_id"].nunique() != len(test_rul):
        raise ValueError(
            "The number of test engines does not match the number of RUL labels."
        )

    return train_data, test_data, test_rul
