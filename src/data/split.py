from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def create_speaker_disjoint_splits(
    input_csv: str,
    train_csv: str,
    val_csv: str,
    test_csv: str,
    random_state: int = 42,
):
    """
    Split a dataset so no speaker appears in more than one split.
    Train 80%, Validation 10%, Test 10%.
    """
    df = pd.read_csv(input_csv)

    if "speaker_id" not in df.columns:
        raise ValueError("speaker_id column is required.")

    # First: train 80%, temporary 20%
    first_split = GroupShuffleSplit(
        n_splits=1,
        train_size=0.80,
        random_state=random_state,
    )

    train_indices, temp_indices = next(
        first_split.split(df, groups=df["speaker_id"])
    )

    train_df = df.iloc[train_indices].copy()
    temp_df = df.iloc[temp_indices].copy()

    # Then split temporary data into validation 10% and test 10%
    second_split = GroupShuffleSplit(
        n_splits=1,
        train_size=0.50,
        random_state=random_state,
    )

    val_indices, test_indices = next(
        second_split.split(temp_df, groups=temp_df["speaker_id"])
    )

    val_df = temp_df.iloc[val_indices].copy()
    test_df = temp_df.iloc[test_indices].copy()

    Path(train_csv).parent.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    return train_df, val_df, test_df
