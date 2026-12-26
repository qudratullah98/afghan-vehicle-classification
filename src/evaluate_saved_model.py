
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import torch
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from config import (
    DEVICE,
    NUM_CLASSES,
    SAVE_DIR,
    MODEL_NAME
)

from src.data_loader import create_data_loaders
from src.models import build_model


def main():

    # Load validation dataset
    _, validation_loader, class_to_idx = create_data_loaders()

    # Build selected model
    model = build_model(
        name=MODEL_NAME,
        num_classes=NUM_CLASSES,
        pretrained=False
    ).to(DEVICE)

    # Load best saved model
    model_path = SAVE_DIR / f"{MODEL_NAME}_best.pth"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}"
        )

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    all_labels = []
    all_predictions = []

    print(f"\nEvaluating saved {MODEL_NAME} model...")
    print(f"Device: {DEVICE}")

    # Model evaluation
    with torch.no_grad():

        for images, labels in validation_loader:

            images = images.to(DEVICE)

            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    # Calculate evaluation metrics
    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    print(f"\n========== {MODEL_NAME.upper()} VALIDATION RESULTS ==========")

    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"Macro F1:  {f1:.4f}")

    # Convert class indexes to class names
    idx_to_class = {
        index: name
        for name, index in class_to_idx.items()
    }

    target_names = [
        idx_to_class[i]
        for i in range(NUM_CLASSES)
    ]

    # Classification report
    print("\n========== CLASSIFICATION REPORT ==========")

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        target_names=target_names,
        zero_division=0
    )

    print(report)

    # Save classification report
    report_path = SAVE_DIR / "validation_classification_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report)

    # Generate confusion matrix
    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES))
    )

    # Save confusion matrix
    cm_path = SAVE_DIR / "validation_confusion_matrix.csv"

    pd.DataFrame(
        cm,
        index=target_names,
        columns=target_names
    ).to_csv(
        cm_path,
        encoding="utf-8-sig"
    )

    print("\n========== FILES SAVED ==========")
    print(f"Classification report: {report_path}")
    print(f"Confusion matrix: {cm_path}")

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()
