import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Load images as tensors only — no normalization yet
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),          # pixels become 0.0 → 1.0
])

dataset = datasets.ImageFolder(
    root="./data/training_set",
    transform=transform,
)

loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

# Calculate mean and std across all images
mean = torch.zeros(3)   # one value per channel (R, G, B)
std  = torch.zeros(3)
total = 0

for images, _ in loader:
    # images shape: (batch, 3, 224, 224)
    for i in range(3):   # loop over R, G, B
        mean[i] += images[:, i, :, :].mean()
        std[i]  += images[:, i, :, :].std()
    total += 1

mean /= total
std  /= total

print(f"Mean: ({mean[0]:.4f}, {mean[1]:.4f}, {mean[2]:.4f})")
print(f"Std:  ({std[0]:.4f},  {std[1]:.4f},  {std[2]:.4f})")