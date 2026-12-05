import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
import torchvision
import matplotlib.pyplot as plt
from tempfile import TemporaryDirectory

from download_data import download_kaggle_dataset
from dataset import get_data_loaders, imshow
from model import get_model

RESULTS_DIR = "transfer_cnn_results"


def plot_accuracies(train_accs, val_accs, save_path):
    epochs = range(1, len(train_accs) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_accs, marker='o', label='Train accuracy')
    ax.plot(epochs, val_accs, marker='o', label='Validation accuracy')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Train vs. Validation Accuracy')
    ax.set_xticks(list(epochs))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def evaluate_val_accuracy(model, loader, class_names, device):
    model.eval()
    correct = 0
    total = 0
    num_classes = len(class_names)
    class_correct = [0.0] * num_classes
    class_total = [0.0] * num_classes

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            matches = (predicted == labels)
            correct += matches.sum().item()

            for i in range(labels.size(0)):
                label = labels[i].item()
                class_correct[label] += matches[i].item()
                class_total[label] += 1

    val_acc = (100.0 * correct / total) if total > 0 else 0.0
    lines = [
        'Accuracy of the network on the validation images: %.2f %%' % val_acc,
        '',
        'Per-class validation accuracy:',
    ]
    for i, class_name in enumerate(class_names):
        acc = (100.0 * class_correct[i] / class_total[i]) if class_total[i] > 0 else 0.0
        lines.append('Accuracy of %5s : %.2f %%' % (class_name, acc))

    return lines


def train_model(model, criterion, optimizer, scheduler, dataloaders, dataset_sizes, device, num_epochs=25):
    since = time.time()
    train_accs = []
    val_accs = []

    with TemporaryDirectory() as tempdir:
        best_model_params_path = os.path.join(tempdir, 'best_model_params.pt')
        torch.save(model.state_dict(), best_model_params_path)
        best_acc = 0.0

        for epoch in range(num_epochs):
            print(f'Epoch {epoch}/{num_epochs - 1}')
            print('-' * 10)

            for phase in ['train', 'val']:
                if phase == 'train':
                    model.train()
                else:
                    model.eval()

                running_loss = 0.0
                running_corrects = 0

                for inputs, labels in dataloaders[phase]:
                    inputs = inputs.to(device)
                    labels = labels.to(device)

                    optimizer.zero_grad()

                    with torch.set_grad_enabled(phase == 'train'):
                        outputs = model(inputs)
                        _, preds = torch.max(outputs, 1)
                        loss = criterion(outputs, labels)

                        if phase == 'train':
                            loss.backward()
                            optimizer.step()

                    running_loss += loss.item() * inputs.size(0)
                    running_corrects += torch.sum(preds == labels.data)

                if phase == 'train':
                    scheduler.step()

                epoch_loss = running_loss / dataset_sizes[phase]
                epoch_acc = running_corrects.double() / dataset_sizes[phase]
                acc_pct = epoch_acc.item() * 100.0

                if phase == 'train':
                    train_accs.append(acc_pct)
                else:
                    val_accs.append(acc_pct)

                print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

                if phase == 'val' and epoch_acc > best_acc:
                    best_acc = epoch_acc
                    torch.save(model.state_dict(), best_model_params_path)

            print()

        time_elapsed = time.time() - since
        print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
        print(f'Best val Acc: {best_acc:4f}')

        model.load_state_dict(torch.load(best_model_params_path, weights_only=True))
    return model, train_accs, val_accs


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ensures to download data from Kaggle if needed
    download_kaggle_dataset()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # load Data
    dataloaders, dataset_sizes, class_names = get_data_loaders(data_dir='data', batch_size=4)
    print(f"Classes: {class_names}")

    # visualize a training batch
    inputs, classes = next(iter(dataloaders['train']))
    out = torchvision.utils.make_grid(inputs)
    plt.figure()
    imshow(out, title=[class_names[x] for x in classes])
    plt.show()

    # initialize the model
    FEATURE_EXTRACT = True  # set to False if need to fine-tune the full network
    model = get_model(num_classes=len(class_names), feature_extract=FEATURE_EXTRACT)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    # optimize only parameters requiring gradients
    params_to_optimize = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.SGD(params_to_optimize, lr=0.001, momentum=0.9)

    # learning rate scheduler Decay LR by a factor of 0.1 every 7 epochs
    exp_lr_scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    #train Model
    model, train_accs, val_accs = train_model(model, criterion, optimizer, exp_lr_scheduler, dataloaders, dataset_sizes, device, num_epochs=25) #default 25 epochs

    plot_path = os.path.join(RESULTS_DIR, 'train_val_accuracy.png')
    plot_accuracies(train_accs, val_accs, plot_path)
    print(f"Saved accuracy plot to {plot_path}")

    # save trained weights for future Captum integration and inference
    torch.save(model.state_dict(), "trained_model.pth")
    print("Model saved to trained_model.pth")

    # evaluate on validation set and save per-class accuracy report
    results_lines = evaluate_val_accuracy(model, dataloaders['val'], class_names, device)
    for line in results_lines:
        print(line)

    results_path = os.path.join(RESULTS_DIR, 'val_accuracies.txt')
    with open(results_path, 'w') as f:
        f.write('\n'.join(results_lines) + '\n')
    print(f"Saved validation accuracies to {results_path}")


if __name__ == "__main__":
    main()