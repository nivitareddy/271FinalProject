import torch
import torch.nn as nn
import torch.optim as optim
from dataset import get_data_loaders
from model import get_resnet50_model

def train_model():
    # 1. Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Hyperparameters & Paths
    DATA_DIR = "./data"  # Path to your dataset root folder
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 10

    # 3. Load Data
    train_loader, val_loader, class_names = get_data_loaders(DATA_DIR, batch_size=BATCH_SIZE)
    num_classes = len(class_names)
    print(f"Classes found ({num_classes}): {class_names}")

    # 4. Initialize Model
    model = get_resnet50_model(num_classes=num_classes, freeze_base=True)
    model = model.to(device)

    # 5. Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    # If unfreezing layers later, use optimizer on model.parameters()
    optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)

    # 6. Training Loop
    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total_train += labels.size(0)
            correct_train += predicted.eq(labels).sum().item()

        epoch_loss = running_loss / total_train
        epoch_acc = correct_train / total_train

        # Validation phase
        model.eval()
        correct_val = 0
        total_val = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = outputs.max(1)
                total_val += labels.size(0)
                correct_val += predicted.eq(labels).sum().item()

        val_acc = correct_val / total_val

        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] "
              f"Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f} | "
              f"Val Acc: {val_acc:.4f}")

    # Save trained model weights
    torch.save(model.state_dict(), "resnet50_custom.pth")
    print("Training complete. Model saved as 'resnet50_custom.pth'.")

if __name__ == "__main__":
    train_model()