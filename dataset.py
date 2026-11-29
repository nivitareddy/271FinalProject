import os
import torch
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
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
    #plt.pause(0.001)

def get_data_loaders(data_dir='271FinalProject/data', batch_size=4):
    # data augmentation and normalization
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }



    full_train = datasets.ImageFolder(os.path.join(data_dir, 'training_set'), data_transforms['train'])
    full_val   = datasets.ImageFolder(os.path.join(data_dir, 'training_set'), data_transforms['val'])

    
    # Shuffle the indices once, with a seed so the split is reproducible
    n = len(full_train)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(42)).tolist()
    n_train = int(0.75 * n)

    image_datasets = {
        'train': Subset(full_train, perm[:n_train]),
        'val':   Subset(full_val,   perm[n_train:]),
    }

    dataloaders = {
        x: DataLoader(image_datasets[x], batch_size=batch_size, shuffle=True, num_workers=2)
        for x in ['train', 'val']
    }

    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = full_train.classes

    return dataloaders, dataset_sizes, class_names