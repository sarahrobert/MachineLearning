import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def compute_stats(data_dir):
    """Calculate mean and std from your training images."""

    # Step 1 — prepare images for measurement (no normalization yet)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),   # make all images same size
        transforms.ToTensor(),           # pixels → numbers 0.0 to 1.0
    ])

    # Read your cats/ and dogs/ folders automatically
    dataset = datasets.ImageFolder(
        root=f"{data_dir}/training_set",
        transform=transform,
    )

    # Load 32 images at a time, no shuffle needed (just measuring)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    # 3 empty slots for R, G, B — all starting at zero
    mean = torch.zeros(3)   # [0.0, 0.0, 0.0]
    std  = torch.zeros(3)   # [0.0, 0.0, 0.0]
    total = 0

    # Step 2 — loop through every batch and measure
    print("Computing mean and std from your images...")
    for images, _ in loader:        # _ = we dont need labels here
        for i in range(3):          # loop over R, G, B channels
            mean[i] += images[:, i, :, :].mean()   # add up means
            std[i]  += images[:, i, :, :].std()    # add up stds
        total += 1

    # Step 3 — divide by number of batches to get the average
    mean /= total
    std  /= total

    print(f"Mean: ({mean[0]:.4f}, {mean[1]:.4f}, {mean[2]:.4f})")
    print(f"Std:  ({std[0]:.4f}, {std[1]:.4f}, {std[2]:.4f})")

    # Step 4 — convert tensor → plain Python list for Normalize()
    return mean.tolist(), std.tolist()


def get_transforms(train: bool, mean, std):
    """Different transforms for training vs validation."""

    if train:
        # Training — random changes to help model generalize
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),   # randomly mirror image
            transforms.RandomRotation(15),       # tilt up to 15 degrees
            transforms.ColorJitter(              # slight color variation
                brightness=0.3,
                contrast=0.3,
            ),
            transforms.ToTensor(),               # pixels → numbers
            transforms.Normalize(mean, std),     # center using YOUR stats
        ])
    else:
        # Validation — no random changes, just clean measurement
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])


def get_dataloaders(data_dir="./data", batch_size=32, num_workers=0):
    """Main function — loads your cat/dog data and returns dataloaders."""

    # Step 1 — compute YOUR images mean and std automatically
    mean, std = compute_stats(data_dir)

    # Step 2 — build datasets with those stats
    train_dataset = datasets.ImageFolder(
        root=f"{data_dir}/training_set",        # reads cats/ and dogs/ folders
        transform=get_transforms(train=True, mean=mean, std=std),
    )
    val_dataset = datasets.ImageFolder(
        root=f"{data_dir}/test_set",
        transform=get_transforms(train=False, mean=mean, std=std),
    )

    # Step 3 — wrap in DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,        # randomize order every epoch ✅
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,       # no need to shuffle validation
        num_workers=num_workers,
    )

    print(f"Classes found: {train_dataset.classes}")
    print(f"Train images: {len(train_dataset)} | Val images: {len(val_dataset)}")
    return train_loader, val_loader, train_dataset.classes
