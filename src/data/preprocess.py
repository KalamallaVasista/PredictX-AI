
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

    # Ensure both datasets have the same columns.
    if list(train_data.columns) != list(test_data.columns):
        raise ValueError(
            "Training and testing columns do not match."
        )

    # Identify constant columns using training data only.
    constant_columns = identify_constant_columns(
        train_data
    )

    # Preserve original datasets.
    train_processed = train_data.copy()
    test_processed = test_data.copy()

    # Remove the same columns from both datasets.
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
