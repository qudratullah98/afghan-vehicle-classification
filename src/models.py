
import torch.nn as nn
from torchvision import models


def build_model(name, num_classes, pretrained=True):

    if name == "resnet50":

        if pretrained:
            model = models.resnet50(
                weights=models.ResNet50_Weights.DEFAULT
            )
        else:
            model = models.resnet50(weights=None)

        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

        return model

    elif name == "efficientnet_b0":

        if pretrained:
            model = models.efficientnet_b0(
                weights=models.EfficientNet_B0_Weights.DEFAULT
            )
        else:
            model = models.efficientnet_b0(weights=None)

        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(
            in_features, num_classes
        )

        return model

    
    elif name == "mobilenet_v3_large":

        if pretrained:
            model = models.mobilenet_v3_large(
                weights=models.MobileNet_V3_Large_Weights.DEFAULT
            )
        else:
            model = models.mobilenet_v3_large(weights=None)

        in_features = model.classifier[3].in_features

        model.classifier[3] = nn.Linear(
            in_features,
            num_classes
        )

        return model


    else:
        raise ValueError(f"Unknown model: {name}")
