import torch
import torch.nn as nn
from torchvision import models

def get_model(num_classes=2, feature_extract=True):
    """
    load pre-trained ResNet-18.
    if feature_extract=True, freezes backbone layers (Feature Extractor mode).
    if feature_extract=False, unfreezes all layers (Fine-tuning mode).
    """
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    
    if feature_extract:
        for param in model.parameters():
            param.requires_grad = False

    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    return model