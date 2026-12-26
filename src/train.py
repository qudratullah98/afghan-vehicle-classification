
import sys
import csv
import json
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import f1_score
from torch.optim import AdamW

from config import (
    DEVICE,
    NUM_CLASSES,
    LEARNING_RATE,
    WEIGHT_DECAY,
    SAVE_DIR,
    EPOCHS,
    MODEL_NAME,
    TRAIN_CSV
)

from src.data_loader import create_data_loaders
from src.models import build_model


# ==========================================
# 1. Calculate Class Weights
# ==========================================

def calculate_class_weights(class_to_idx):

    df = pd.read_csv(TRAIN_CSV)

    counts = df["label"].value_counts()

    total = len(df)
    num_classes = len(class_to_idx)

    weights = []

    for class_name, class_id in sorted(
        class_to_idx.items(),
        key=lambda item: item[1]
    ):

        count = counts[class_name]

        weight = total / (num_classes * count)

        weights.append(weight)

    return torch.tensor(
        weights,
        dtype=torch.float32
    ).to(DEVICE)


# ==========================================
# 2. Train One Epoch
# ==========================================

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # Clear old gradients
        optimizer.zero_grad()

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update model weights
        optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += batch_size

    avg_loss = total_loss / total

    accuracy = 100 * correct / total

    return avg_loss, accuracy


# ==========================================
# 3. Evaluate Model
# ==========================================

def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += batch_size

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

    avg_loss = total_loss / total

    accuracy = 100 * correct / total

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return avg_loss, accuracy, macro_f1


# ==========================================
# 4. Save Training Checkpoint
# ==========================================

def save_checkpoint(model, optimizer, epoch, best_f1):

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_f1": best_f1
    }

    checkpoint_path = SAVE_DIR / "last_checkpoint.pth"

    temporary_path = SAVE_DIR / "last_checkpoint.tmp"

    # Save temporary checkpoint first
    torch.save(checkpoint, temporary_path)

    # Replace old checkpoint after successful save
    temporary_path.replace(checkpoint_path)

    print("Training checkpoint saved!")


# ==========================================
# 5. Load Previous Training Checkpoint
# ==========================================

def load_checkpoint(model, optimizer):

    checkpoint_path = SAVE_DIR / "last_checkpoint.pth"

    if checkpoint_path.exists():

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=True
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        start_epoch = checkpoint["epoch"] + 1

        best_f1 = checkpoint["best_f1"]

        print(f"Resuming from Epoch {start_epoch}")

        return start_epoch, best_f1

    else:

        print("No checkpoint found. Starting from Epoch 1.")

        return 1, 0.0


# ==========================================
# 6. Main Training Function
# ==========================================

def main():

    # Load datasets
    train_loader, validation_loader, class_to_idx = (
        create_data_loaders()
    )

    # Save class mapping
    mapping_path = SAVE_DIR / "class_mapping.json"

    with open(mapping_path, "w", encoding="utf-8") as file:

        json.dump(
            class_to_idx,
            file,
            ensure_ascii=False,
            indent=4
        )

    # Build model
    model = build_model(
        name=MODEL_NAME,
        num_classes=NUM_CLASSES,
        pretrained=True
    ).to(DEVICE)

    # Calculate class weights
    class_weights = calculate_class_weights(class_to_idx)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # Create optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # Load previous training progress
    start_epoch, best_f1 = load_checkpoint(
        model,
        optimizer
    )

    # CSV history file
    history_path = SAVE_DIR / "training_history.csv"

    file_mode = "a" if start_epoch > 1 else "w"

    with open(
        history_path,
        file_mode,
        newline="",
        encoding="utf-8"
    ) as csvfile:

        writer = csv.writer(csvfile)

        # Write CSV header only for a new training run
        if start_epoch == 1:

            writer.writerow([
                "epoch",
                "train_loss",
                "train_accuracy",
                "validation_loss",
                "validation_accuracy",
                "validation_macro_f1"
            ])

        print("\nStarting training...")

        # Training loop
        for epoch in range(start_epoch - 1, EPOCHS):

            print(
                f"\n========== EPOCH {epoch + 1}/{EPOCHS} =========="
            )

            # Train
            train_loss, train_accuracy = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer
            )

            # Validate
            val_loss, val_accuracy, val_f1 = evaluate(
                model,
                validation_loader,
                criterion
            )

            # Display results
            print("\n---------- RESULTS ----------")

            print(f"Training Loss: {train_loss:.4f}")
            print(f"Training Accuracy: {train_accuracy:.2f}%")

            print(f"Validation Loss: {val_loss:.4f}")
            print(f"Validation Accuracy: {val_accuracy:.2f}%")

            print(f"Validation Macro F1: {val_f1:.4f}")

            # Save epoch results to CSV
            writer.writerow([
                epoch + 1,
                train_loss,
                train_accuracy,
                val_loss,
                val_accuracy,
                val_f1
            ])

            csvfile.flush()

            # Save best model
            if val_f1 > best_f1:

                best_f1 = val_f1

                torch.save(
                    model.state_dict(),
                    SAVE_DIR / f"{MODEL_NAME}_best.pth"
                )

                print("Best model saved!")

            # Save latest training progress
            save_checkpoint(
                model,
                optimizer,
                epoch + 1,
                best_f1
            )

    print("\n========== TRAINING COMPLETED ==========")

    print(f"Best Validation Macro F1: {best_f1:.4f}")

    print(f"History saved: {history_path}")


# ==========================================
# 7. Run Program
# ==========================================

if __name__ == "__main__":

    main()
