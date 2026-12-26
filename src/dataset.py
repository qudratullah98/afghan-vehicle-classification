
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms

from config import IMAGE_SIZE


class VehicleDataset(Dataset):

    def __init__(self, csv_file, class_to_idx, transform=None):

        # Read CSV file
        self.data = pd.read_csv(csv_file)

        # Label mapping
        self.class_to_idx = class_to_idx

        # Image transformation
        self.transform = transform

        print("Loaded images:", len(self.data))


    def __len__(self):

        return len(self.data)


    def __getitem__(self, index):

        # Get one row
        row = self.data.iloc[index]

        # Load image
        image_path = row["image_path"]

        image = Image.open(image_path).convert("RGB")

        # Transform image
        if self.transform:
            image = self.transform(image)

        # Get label
        label = self.class_to_idx[row["label"]]

        return image, label


def get_transforms():

    return transforms.Compose([

        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    ])
