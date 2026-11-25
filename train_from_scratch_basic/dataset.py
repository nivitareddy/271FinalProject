import os
import torch
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt

def imshow(inp, title=None):
    """display image for Tensor."""
    inp = inp.numpy().transpose((1, 2, 0))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    inp = std * inp + mean
    inp = np.clip(inp, 0, 1)
    plt.imshow(inp)
    if title is not None:
        plt.title(title)
    plt.pause(0.001)

def get_data_loaders(data_dir='271FinalProject/data', batch_size=4):
    # data augmentation and normalization
    data_transforms = {
        'train': transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    ]),
        'val': transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    ])
    }

    # Split training_set into 60% train, 20% validation, and 20% unused.
    full_dataset = datasets.ImageFolder(
        os.path.join(data_dir, 'training_set'),
        data_transforms['train'],
    )
    train_size = int(0.6 * len(full_dataset))
    val_size = int(0.2 * len(full_dataset))
    unused_size = len(full_dataset) - train_size - val_size
    train_dataset, val_dataset, _ = torch.utils.data.random_split(
        full_dataset,
        [train_size, val_size, unused_size],
        generator=torch.Generator().manual_seed(42),
    )

    image_datasets = {
        'train': train_dataset,
        'val': val_dataset,
    }

    dataloaders = {
        x: DataLoader(
            image_datasets[x],
            batch_size=batch_size,
            shuffle=(x == 'train'),
            num_workers=2,
        )
        for x in ['train', 'val']
    }

    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = full_dataset.classes

    return dataloaders, dataset_sizes, class_names