import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet50_Weights


def get_resnet50_model(num_classes=2, freeze_base=True):
    # Load ResNet-50 with default pre-trained ImageNet weights
    weights = ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)

    # Optional: Freeze feature extractor layers if you only want to train the final classifier
    if freeze_base:
        for param in model.parameters():
            param.requires_grad = False

    # ResNet-50's final layer outputs 2048 features; replace it with your custom class count
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes)
    )

    return model