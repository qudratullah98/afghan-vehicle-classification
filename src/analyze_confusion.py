
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from config import SAVE_DIR, MODEL_NAME

# =================================
# 1. Load Confusion Matrix
# =================================

cm = pd.read_csv(
    SAVE_DIR / "validation_confusion_matrix.csv",
    index_col=0
)

matrix = cm.values
class_names = cm.index.tolist()

print("Confusion matrix loaded successfully.")
print(f"Output folder: {SAVE_DIR.resolve()}")


# =================================
# 2. Function to Draw Heatmap
# =================================

def draw_confusion_matrix(data, title, colorbar_label, filename, percentage=False):

    fig, ax = plt.subplots(figsize=(14, 11))

    image = ax.imshow(
        data,
        interpolation="nearest",
        cmap="Blues",
        vmin=0 if percentage else None,
        vmax=100 if percentage else None
    )

    ax.set_title(title, fontsize=16)

    fig.colorbar(
        image,
        ax=ax,
        label=colorbar_label
    )

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))

    ax.set_xticklabels(
        class_names,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(class_names)

    ax.set_xlabel("Predicted Vehicle Class", fontsize=12)
    ax.set_ylabel("Actual Vehicle Class", fontsize=12)

    threshold = data.max() / 2

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):

            value = data[i, j]

            if percentage:
                label = f"{value:.1f}%"
            else:
                label = f"{int(value)}"

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=8
            )

    fig.tight_layout()

    output_path = SAVE_DIR / filename

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Image saved: {output_path.resolve()}")

    return fig


# =================================
# 3. Original Confusion Matrix
# =================================

fig1 = draw_confusion_matrix(
    data=matrix,
    title=f"{MODEL_NAME.upper()} - Confusion Matrix",
    colorbar_label="Number of Images",
    filename="confusion_matrix.png"
)


# =================================
# 4. Normalized Confusion Matrix
# =================================

row_sums = matrix.sum(axis=1, keepdims=True)

normalized_matrix = np.divide(
    matrix,
    row_sums,
    out=np.zeros_like(matrix, dtype=float),
    where=row_sums != 0
) * 100

fig2 = draw_confusion_matrix(
    data=normalized_matrix,
    title=f"{MODEL_NAME.upper()} - Normalized Confusion Matrix",
    colorbar_label="Percentage (%)",
    filename="normalized_confusion_matrix.png",
    percentage=True
)


# =================================
# 5. Save Normalized CSV
# =================================

normalized_csv = SAVE_DIR / "normalized_confusion_matrix.csv"

pd.DataFrame(
    normalized_matrix,
    index=class_names,
    columns=class_names
).to_csv(
    normalized_csv,
    encoding="utf-8-sig"
)

print(f"Normalized CSV saved: {normalized_csv.resolve()}")


# =================================
# 6. Top 10 Classification Errors
# =================================

errors = cm.copy()

np.fill_diagonal(errors.values, 0)

top_errors = (
    errors.stack()
    .sort_values(ascending=False)
    .head(10)
)

print("\n========== TOP 10 CLASSIFICATION ERRORS ==========")

for (actual, predicted), count in top_errors.items():

    print(
        f"Actual: {actual} | "
        f"Predicted: {predicted} | "
        f"Errors: {count}"
    )


# =================================
# 7. Display Both Images
# =================================
print(f"Selected model: {MODEL_NAME}")
print(f"Output folder: {SAVE_DIR.resolve()}")
print(f"Matrix shape: {matrix.shape}")
print("\nDisplaying confusion matrices...")

plt.show()
