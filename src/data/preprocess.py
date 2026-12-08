
import pandas as pd


# Columns that identify an engine and its operating cycle.
IDENTIFIER_COLUMNS = [
    "engine_id",
    "cycle"
]


def identify_constant_columns(
    train_data: pd.DataFrame
) -> list:
    """
    Identify columns with only one unique value.

    Engine identifiers and operating cycles are excluded
    because they must be preserved.
    """

    constant_columns = []

    for column in train_data.columns:

        if column in IDENTIFIER_COLUMNS:
            continue

        if train_data[column].nunique(dropna=False) <= 1:
            constant_columns.append(column)

    return constant_columns


def remove_constant_features(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame
):
    """
    Remove constant features identified from training data
    from both training and testing datasets.
    """

    if list(train_data.columns) != list(test_data.columns):
        raise ValueError(
            "Training and testing columns do not match."
        )

    constant_columns = identify_constant_columns(
        train_data
    )

    train_processed = train_data.copy()
    test_processed = test_data.copy()

    train_processed = train_processed.drop(
        columns=constant_columns
    )

    test_processed = test_processed.drop(
        columns=constant_columns
    )

    return (
        train_processed,
        test_processed,
        constant_columns
    )


def add_rul_labels(
    train_data: pd.DataFrame,
    cap: int = 125
) -> pd.DataFrame:
    """
    Generate uncapped and capped RUL labels for training data.

    RUL = Maximum engine cycle - Current engine cycle

    Capped RUL = Minimum of RUL and the specified cap.

    The original input DataFrame is not modified.
    """

    required_columns = ["engine_id", "cycle"]

    for column in required_columns:
        if column not in train_data.columns:
            raise ValueError(
                f"Required column missing: {column}"
            )

    if train_data.empty:
        raise ValueError("Training dataset is empty.")

    if train_data[required_columns].isnull().sum().sum() > 0:
        raise ValueError(
            "Engine ID and cycle columns cannot contain missing values."
        )

    if cap <= 0:
        raise ValueError("RUL cap must be greater than zero.")

    train_with_rul = train_data.copy()

    max_cycles = (
        train_with_rul.groupby("engine_id")["cycle"]
        .transform("max")
    )

    train_with_rul["RUL"] = (
        max_cycles - train_with_rul["cycle"]
    )

    train_with_rul["RUL_capped"] = (
        train_with_rul["RUL"].clip(upper=cap)
    )

    return train_with_rul
