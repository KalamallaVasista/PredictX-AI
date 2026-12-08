
import pandas as pd


def build_features(
    data: pd.DataFrame,
    window_size: int = 5
) -> pd.DataFrame:
    """
    Generate time-series features for predictive maintenance.

    Features:
    1. Rolling mean
    2. Rolling standard deviation
    3. Sensor trend
    4. Engine age

    Missing values created at the first cycle of each engine
    are replaced with zero as an explicit feature convention.

    The original input DataFrame is not modified.
    """

    # Validate the window size.
    if window_size < 2:
        raise ValueError(
            "Window size must be at least 2."
        )

    # Validate required columns.
    required_columns = ["engine_id", "cycle"]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(
                f"Required column missing: {column}"
            )

    if data.empty:
        raise ValueError("Input dataset is empty.")

    # Validate identifiers.
    if data[required_columns].isnull().sum().sum() > 0:
        raise ValueError(
            "Engine ID and cycle cannot contain missing values."
        )

    if data.duplicated(
        subset=["engine_id", "cycle"]
    ).any():
        raise ValueError(
            "Duplicate engine-cycle records found."
        )

    # Identify available sensor columns.
    sensor_columns = [
        column
        for column in data.columns
        if column.startswith("sensor_")
    ]

    if not sensor_columns:
        raise ValueError(
            "No sensor columns found in the dataset."
        )

    # Work on a copy and sort chronologically.
    features = (
        data.copy()
        .sort_values(["engine_id", "cycle"])
        .reset_index(drop=True)
    )

    # Generate rolling mean features.
    for sensor in sensor_columns:
        features[f"{sensor}_rolling_mean"] = (
            features.groupby("engine_id")[sensor]
            .transform(
                lambda values: values.rolling(
                    window=window_size,
                    min_periods=1
                ).mean()
            )
        )

    # Generate rolling standard deviation features.
    for sensor in sensor_columns:
        features[f"{sensor}_rolling_std"] = (
            features.groupby("engine_id")[sensor]
            .transform(
                lambda values: values.rolling(
                    window=window_size,
                    min_periods=2
                ).std()
            )
        )

    # Generate sensor trend features.
    for sensor in sensor_columns:
        features[f"{sensor}_trend"] = (
            features.groupby("engine_id")[sensor].diff()
        )

    # Generate observed engine age.
    features["engine_age"] = (
        features.groupby("engine_id").cumcount() + 1
    )

    # Handle only missing values created by engineered features.
    engineered_columns = [
        column
        for column in features.columns
        if column.endswith("_rolling_std")
        or column.endswith("_trend")
    ]

    features[engineered_columns] = (
        features[engineered_columns].fillna(0)
    )

    return features
