import sys
import torch
from torchvision import transforms
from PIL import Image
from dotenv import load_dotenv
import os

from model import get_model

load_dotenv()

CHECKPOINT = os.environ.get("CHECKPOINT", "best_model.pth")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(checkpoint_path):
    """Load trained model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    classes    = checkpoint["classes"]
    model      = get_model(num_classes=len(classes), device=device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Loaded model from epoch {checkpoint['epoch']}")
    print(f"Val accuracy: {checkpoint['val_acc']*100:.2f}%")
    print(f"Classes: {classes}")
    return model, classes


def preprocess(image_path):
    """Load and prepare image for the model."""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    image  = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0)  # add batch dim → (1, 3, 224, 224)
    return tensor


@torch.no_grad()
def predict(model, image_tensor, classes, top_k=2):
    """Run inference and return top predictions."""
    image_tensor = image_tensor.to(device)
    logits       = model(image_tensor)
    probs        = torch.softmax(logits, dim=1)[0]

    top_probs, top_indices = probs.topk(top_k)
    results = [
        (classes[idx.item()], prob.item() * 100)
        for prob, idx in zip(top_probs, top_indices)
    ]
    return results


def main():
    if len(sys.argv) < 2:
        print("Usage: python predict.py path/to/image.jpg")
        sys.exit(1)

    image_path  = sys.argv[1]
    model, classes = load_model(CHECKPOINT)
    image_tensor   = preprocess(image_path)
    predictions    = predict(model, image_tensor, classes)

    print(f"\nPredictions for: {image_path}")
    print("-" * 30)
    for rank, (class_name, confidence) in enumerate(predictions, 1):
        bar = "█" * int(confidence / 5)
        print(f"  {rank}. {class_name:<12} {confidence:5.1f}%  {bar}")


if __name__ == "__main__":
    main()