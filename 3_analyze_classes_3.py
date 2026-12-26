
import pandas as pd

PATH = r"F:\Vehicle Classification\uploads\final_vehicle_dataset.csv"

df = pd.read_csv(PATH, low_memory=False)

counts = df["label"].value_counts()

summary = pd.DataFrame({
    "image_count": counts,
    "percentage": (counts / len(df) * 100).round(2)
})

summary["status"] = summary["image_count"].apply(
    lambda x: "Very low" if x < 20
    else "Low" if x < 100
    else "Normal"
)

print("Total images:", len(df))
print("Total classes:", len(summary))

print("\nClass distribution:")
print(summary.to_string())

print("\nClasses below 100 images:")
print(summary[summary["image_count"] < 100].to_string())

summary.to_csv(
    r"F:\Vehicle Classification\uploads\class_distribution.csv",
    encoding="utf-8-sig"
)

print("\nSaved class_distribution.csv")
