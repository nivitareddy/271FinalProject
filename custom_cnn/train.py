import torch
import torch.nn as nn
import torch.optim as optim
import torchvision

from dataset import get_data_loaders, imshow
from model import get_model


def main():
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

    for epoch in range(10):  # loop over the dataset multiple times

        running_loss = 0.0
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

            # print statistics
            running_loss += loss.item()
            if i % 100 == 99:
                print('[%d, %5d] loss: %.3f' %
                      (epoch + 1, i + 1, running_loss / 100))
                running_loss = 0.0

    print('Finished Training')

    # Save weights so evaluate.py can load them by default
    torch.save(net.state_dict(), "trained_model.pth")
    print("Saved trained weights to trained_model.pth")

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

    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader:
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print('Accuracy of the network on the test images: %d %%' % (
        100 * correct / total))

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
        print('Accuracy of %5s : %2d %%' % (classes[i], acc))


if __name__ == "__main__":
    main()