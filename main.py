def main():
    # 1. Load data
    train_loader, val_loader, classes = get_dataloaders(
        data_dir=DATA_DIR,
        batch_size=BATCH_SIZE,
    )

    # 2. Load model
    model = get_model(num_classes=len(classes), device=device)

    # 3. Loss function
    criterion = nn.CrossEntropyLoss()

    # 4. Optimizer
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # 5. Training loop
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