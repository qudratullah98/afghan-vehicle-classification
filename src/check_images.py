
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
from PIL import Image

from config import (
    TRAIN_CSV,
    VALIDATION_CSV,
    TEST_CSV,
    OUTPUT_DIR
)


def check_dataset(csv_file, split_name):

    df = pd.read_csv(csv_file)

    bad_images = []

    print(f"\nChecking {split_name}: {len(df)} images")

    for index, row in df.iterrows():

        image_path = row["image_path"]

        try:
            # First verify the image file
            with Image.open(image_path) as img:
                img.verify()

            # Reopen and fully load the image
            with Image.open(image_path) as img:
                img.convert("RGB").load()

        except Exception as error:

            bad_images.append({
                "split": split_name,
                "csv_index": index,
                "image_path": image_path,
                "label": row["label"],
                "error": str(error)
            })

    print("Corrupted images:", len(bad_images))

    return bad_images


def main():

    all_bad_images = []

    datasets = [
        (TRAIN_CSV, "train"),
        (VALIDATION_CSV, "validation"),
        (TEST_CSV, "test")
    ]

    for csv_file, split_name in datasets:

        bad = check_dataset(csv_file, split_name)

        all_bad_images.extend(bad)

    result = pd.DataFrame(all_bad_images)

    output_file = OUTPUT_DIR / "bad_images.csv"

    result.to_csv(output_file, index=False)

    print("\n========== FINAL RESULTS ==========")
    print("Total corrupted images:", len(result))
    print("Report saved:", output_file)


if __name__ == "__main__":
    main()
