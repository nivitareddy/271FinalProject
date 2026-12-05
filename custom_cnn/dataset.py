import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np


def imshow(img):
    img = img / 2 + 0.5  
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))


def get_data_loaders(data_dir='../data', batch_size=4):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    train_dataset = datasets.ImageFolder(
        os.path.join(data_dir, 'training_set'),
        transform=transform,
    )
    val_dataset = datasets.ImageFolder(
        os.path.join(data_dir, 'val_set'),
        transform=transform,
    )
    test_dataset = datasets.ImageFolder(
        os.path.join(data_dir, 'test_set'),
        transform=transform,
    )

    trainloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
    )
    valloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
    )
    testloader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
    )

    classes = tuple(train_dataset.classes)
    return trainloader, valloader, testloader, classes