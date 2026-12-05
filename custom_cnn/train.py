import os

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision

from dataset import get_data_loaders, imshow
from model import get_model

RESULTS_DIR = "custom_cnn_results"


def evaluate_accuracy(net, loader, device):
    """Return the accuracy (in %) of net on the given data loader."""
    net.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100 * correct / total


def plot_accuracies(train_accs, val_accs, save_path):
    epochs = range(1, len(train_accs) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_accs, marker='o', label='Train accuracy')
    ax.plot(epochs, val_accs, marker='o', label='Validation accuracy')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Custom CNN: Train vs. Validation Accuracy')
    ax.set_xticks(list(epochs))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(device)

    batch_size = 4
    trainloader, valloader, testloader, classes = get_data_loaders(
        data_dir='../data',
        batch_size=batch_size,
    )
    print("Classes:", classes)

    # get some random training images
    dataiter = iter(trainloader)
    images, labels = next(dataiter)
    n_preview = images.size(0)

    # show images
    imshow(torchvision.utils.make_grid(images))
    # print labels
    print(' '.join('%5s' % classes[labels[j]] for j in range(n_preview)))

    net = get_model(num_classes=len(classes), feature_extract=False)
    net.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=0.001, momentum=0.9)

    num_epochs = 10
    train_accs = []
    val_accs = []

    for epoch in range(num_epochs):  # loop over the dataset multiple times

        net.train()
        running_loss = 0.0
        train_correct = 0
        train_total = 0
        for i, data in enumerate(trainloader, 0):
            # get the inputs
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)

            # zero the parameter gradients
            optimizer.zero_grad()

            # forward + backward + optimize
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # track training accuracy
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

            # print statistics
            running_loss += loss.item()
            if i % 100 == 99:
                print('[%d, %5d] loss: %.3f' %
                      (epoch + 1, i + 1, running_loss / 100))
                running_loss = 0.0

        train_acc = 100 * train_correct / train_total
        val_acc = evaluate_accuracy(net, valloader, device)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        print('Epoch %d: train acc: %.2f %% | val acc: %.2f %%' %
              (epoch + 1, train_acc, val_acc))

    print('Finished Training')

    plot_path = os.path.join(RESULTS_DIR, 'train_val_accuracy.png')
    plot_accuracies(train_accs, val_accs, plot_path)
    print(f"Saved accuracy plot to {plot_path}")

    # Save weights so evaluate.py can load them by default
    torch.save(net.state_dict(), "trained_model_custom.pth")
    print("Saved trained weights to trained_model_custom.pth")

    dataiter = iter(testloader)
    images, labels = next(dataiter)
    n_test_preview = images.size(0)

    # print images
    imshow(torchvision.utils.make_grid(images))
    print('GroundTruth: ', ' '.join('%5s' % classes[labels[j]] for j in range(n_test_preview)))

    outputs = net(images.to(device))
    _, predicted = torch.max(outputs, 1)

    print('Predicted: ', ' '.join('%5s' % classes[predicted[j]]
                                  for j in range(n_test_preview)))

    test_acc = evaluate_accuracy(net, testloader, device)
    results_lines = [
        'Accuracy of the network on the test images: %.2f %%' % test_acc,
        '',
        'Per-class test accuracy:',
    ]
    print(results_lines[0])

    num_classes = len(classes)
    class_correct = list(0. for _ in range(num_classes))
    class_total = list(0. for _ in range(num_classes))
    with torch.no_grad():
        for data in testloader:
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            _, predicted = torch.max(outputs, 1)
            c = (predicted == labels).squeeze(0)
            for i in range(labels.size(0)):
                label = labels[i].item()
                pred_match = c[i].item() if c.ndim > 0 else c.item()
                class_correct[label] += pred_match
                class_total[label] += 1

    for i in range(num_classes):
        acc = (100 * class_correct[i] / class_total[i]) if class_total[i] > 0 else 0.0
        line = 'Accuracy of %5s : %.2f %%' % (classes[i], acc)
        print(line)
        results_lines.append(line)

    results_path = os.path.join(RESULTS_DIR, 'test_accuracies.txt')
    with open(results_path, 'w') as f:
        f.write('\n'.join(results_lines) + '\n')
    print(f"Saved test accuracies to {results_path}")


if __name__ == "__main__":
    main()