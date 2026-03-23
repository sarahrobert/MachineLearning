import ssl
import certifi
import torch
import torch.nn as nn
from torchvision import models

ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())
def get_model(num_classes, device):
    """
    Load pretrained MobileNetV2 and replace
    the final layer for our number of classes.
    """

    # Step 1 — load MobileNetV2 pretrained on ImageNet
    model = models.mobilenet_v2(weights="IMAGENET1K_V1")

    # Step 2 — freeze ALL pretrained layers
    # (keep what MobileNetV2 already learned)
    for param in model.parameters():
        param.requires_grad = False

    # Step 3 — replace final layer with OUR classifier
    # this is the only part that will be trained
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),                          # prevent overfitting
        nn.Linear(model.last_channel, num_classes), # 1280 → 2
    )

    # Step 4 — move to CPU or GPU
    model = model.to(device)

    # Print summary
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"Total parameters:     {total:,}")
    print(f"Trainable parameters: {trainable:,}  ← only these get updated")

    return model