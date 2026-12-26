import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config import DEVICE, MODEL_NAME, NUM_CLASSES, SAVE_DIR
from src.data_loader import create_test_loader
from src.models import build_model


def main():
    test_loader, class_to_idx = create_test_loader()

    model = build_model(
        name=MODEL_NAME,
        num_classes=NUM_CLASSES,
        pretrained=False
    ).to(DEVICE)

    model_path = SAVE_DIR / f"{MODEL_NAME}_best.pth"
    if not model_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")

    model.load_state_dict(
        torch.load(model_path, map_location=DEVICE, weights_only=True)
    )
    model.eval()

    labels_all = []
    predictions_all = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            labels_all.extend(labels.cpu().numpy())
            predictions_all.extend(predictions.cpu().numpy())

    accuracy = accuracy_score(labels_all, predictions_all)
    precision = precision_score(
        labels_all, predictions_all, average="macro", zero_division=0
    )
    recall = recall_score(
        labels_all, predictions_all, average="macro", zero_division=0
    )
    macro_f1 = f1_score(
        labels_all, predictions_all, average="macro", zero_division=0
    )

    idx_to_class = {index: name for name, index in class_to_idx.items()}
    target_names = [idx_to_class[i] for i in range(NUM_CLASSES)]
    class_ids = list(range(NUM_CLASSES))

    report = classification_report(
        labels_all,
        predictions_all,
        labels=class_ids,
        target_names=target_names,
        zero_division=0
    )

    cm = confusion_matrix(labels_all, predictions_all, labels=class_ids)

    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    report_path = SAVE_DIR / "test_classification_report.txt"
    cm_path = SAVE_DIR / "test_confusion_matrix.csv"
    metrics_path = SAVE_DIR / "test_metrics.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report)

    pd.DataFrame(
        cm,
        index=target_names,
        columns=target_names
    ).to_csv(cm_path, encoding="utf-8-sig")

    metrics_path.write_text(
        f"Model: {MODEL_NAME}\n"
        f"Test images: {len(labels_all)}\n"
        f"Accuracy: {accuracy:.4f}\n"
        f"Macro precision: {precision:.4f}\n"
        f"Macro recall: {recall:.4f}\n"
        f"Macro F1: {macro_f1:.4f}\n",
        encoding="utf-8"
    )

    print(f"\n========== {MODEL_NAME.upper()} TEST RESULTS ==========")
    print(f"Test images: {len(labels_all)}")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro precision: {precision:.4f}")
    print(f"Macro recall: {recall:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print("\nClassification report:\n")
    print(report)
    print(f"Saved report: {report_path}")
    print(f"Saved confusion matrix: {cm_path}")
    print(f"Saved summary: {metrics_path}")


if __name__ == "__main__":
    main()