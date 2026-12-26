
import pandas as pd

from torch.utils.data import DataLoader

from config import (
    TRAIN_CSV,
    VALIDATION_CSV,
    BATCH_SIZE,
    TEST_CSV
)

from src.dataset import VehicleDataset, get_transforms

def create_test_loader():
    train_df = pd.read_csv(TRAIN_CSV)
    class_names = sorted(train_df["label"].unique())

    class_to_idx = {
        name: index
        for index, name in enumerate(class_names)
    }

    test_df = pd.read_csv(TEST_CSV)
    unknown_labels = set(test_df["label"].unique()) - set(class_to_idx)

    if unknown_labels:
        raise ValueError(f"Test set contains unknown labels: {unknown_labels}")

    test_dataset = VehicleDataset(
        TEST_CSV,
        class_to_idx,
        get_transforms()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return test_loader, class_to_idx
def create_data_loaders():

    # Read training labels
    df = pd.read_csv(TRAIN_CSV)

    # Create consistent class mapping
    classes = sorted(df["label"].unique())

    class_to_idx = {
        name: index
        for index, name in enumerate(classes)
    }

    # Create datasets
    train_dataset = VehicleDataset(
        TRAIN_CSV,
        class_to_idx,
        get_transforms()
    )

    validation_dataset = VehicleDataset(
        VALIDATION_CSV,
        class_to_idx,
        get_transforms()
    )

    # Create loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, validation_loader, class_to_idx
