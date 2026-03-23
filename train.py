import os
import torch
import torch.nn as nn
import torch.optim as optim
from dotenv import load_dotenv

from model import get_model
from data import get_dataloaders

load_dotenv()

EPOCHS     = int(os.environ.get("EPOCHS", 20))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 32))
LR         = float(os.environ.get("LR", 1e-3))
DATA_DIR   = os.environ.get("DATA_DIR", "./data")
CHECKPOINT = os.environ.get("CHECKPOINT", "best_model.pth")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0.0
    correct    = 0
    total      = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss    = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds       = outputs.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    correct    = 0
    total      = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss    = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        preds       = outputs.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += images.size(0)

    return total_loss / total, correct / total


def main():
    train_loader, val_loader, classes = get_dataloaders(
        data_dir=DATA_DIR,
        batch_size=BATCH_SIZE,
    )

    model     = get_model(num_classes=len(classes), device=device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")
        print("-" * 30)

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer
        )
        val_loss, val_acc = evaluate(
            model, val_loader, criterion
        )

        print(f"Train — loss: {train_loss:.4f}  acc: {train_acc*100:.2f}%")
        print(f"Val   — loss: {val_loss:.4f}  acc: {val_acc*100:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "classes": classes,
            }, CHECKPOINT)
            print(f"  ✅ Best model saved! val acc: {val_acc*100:.2f}%")

    print(f"\nDone! Best val accuracy: {best_val_acc*100:.2f}%")


if __name__ == "__main__":
    main()