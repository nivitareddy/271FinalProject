# Imports
import random
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import torch
from skimage import color, feature

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


from dataset import get_data_loaders
from model import get_model


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def denormalize_rgb(tensor_chw):
    img = tensor_chw.detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)
    return np.clip(img * STD + MEAN, 0.0, 1.0)


def get_edge(image, h1=0.1, h2=0.3, sigma=2, as_image=False):
    """get edge map from image"""
    gray_image = color.rgb2gray(image)
    edge = feature.canny(gray_image, sigma=sigma, low_threshold=h1, high_threshold=h2)

    # format edge map as image
    if as_image:
        edge = 1.0 - np.float32(edge)
        edge = np.expand_dims(edge, axis=2)  # make HWC

    return edge


def plot_gradcam(rgb_image, visulaization, title='Input'):
    """display original image and GradCAM heatmap"""
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))

    ax[0].imshow(rgb_image)
    ax[0].set_title(title)

    ax[1].imshow(visulaization)
    ax[1].set_title("GradCAM Heatmap")

    for a in ax:
        a.set_xticks([])
        a.set_yticks([])

    plt.tight_layout()
    plt.show()


model = get_model(num_classes=2, feature_extract=False)

device = torch.device(
    'mps' if torch.backends.mps.is_built()
    else 'cuda' if torch.cuda.is_available()
    else 'cpu'
)
model.to(device)
model.eval()


base_path = "data"
dataloaders, dataset_sizes, class_names = get_data_loaders(data_dir=base_path, batch_size=4)
val_subset = dataloaders['val'].dataset
val_imagefolder = val_subset.dataset
val_transform = val_imagefolder.transform
num_classes = len(class_names)


# random instance
image, target = val_subset[3]
target_name = class_names[target]


# get prediction
input = image.unsqueeze(0).to(device)
with torch.no_grad():
    output = model(input)
pred = torch.argmax(output, dim=1).item()
pred_name = class_names[pred]

# display prediction
rgb_image = denormalize_rgb(image)
plt.imshow(rgb_image)
plt.title(f"Target: {target_name} ({target})\nPred: {pred_name} ({pred})")
plt.axis('off')
plt.show()


# setting target layer and class of interest
classes = [ClassifierOutputTarget(1)]
layers = [model.layer4[-1]]


# GradCAM heatmap
with GradCAM(model=model, target_layers=layers) as cam:
    heatmap = cam(input_tensor=input, targets=classes)

print(heatmap.shape)

# display the heatmap
plt.imshow(heatmap[0])
plt.axis('off')
plt.show()

# plot of heatmap
edge = get_edge(rgb_image, sigma=1, as_image=True)
visulaization = show_cam_on_image(edge, heatmap[0], use_rgb=True)
plot_gradcam(rgb_image, visulaization)


# all conv stages
layers = [model.layer2[-1], model.layer3[-1], model.layer4[-1]]

# combined heatmap for all layers
with GradCAM(model=model, target_layers=layers) as cam:
    heatmap = cam(input_tensor=input, targets=classes)

# plot of heatmap
edge = get_edge(rgb_image, sigma=1, as_image=True)
visulaization = show_cam_on_image(edge, heatmap[0], use_rgb=True)
plot_gradcam(rgb_image, visulaization)


# visualizations for each layer
maps = []
for layer in layers:
    with GradCAM(model=model, target_layers=[layer]) as cam:
        heatmap = cam(input_tensor=input, targets=classes)
    visulaization = show_cam_on_image(edge, heatmap[0], use_rgb=True)
    maps.append(visulaization)

fig, ax = plt.subplots(1, len(layers), figsize=(15, 5))

for i, vis in enumerate(maps):
    ax[i].imshow(vis)
    ax[i].set_title(f"Stage{i+1}")
    ax[i].set_xticks([])
    ax[i].set_yticks([])

plt.tight_layout()
plt.show()


# target classes
classes = [ClassifierOutputTarget(i) for i in range(num_classes)]

# GradCAM heatmap
with GradCAM(model=model, target_layers=layers) as cam:
    heatmap = cam(input_tensor=input, targets=classes)


# output scores
print(output)


paths_by_class = {idx: [] for idx in range(num_classes)}
for path, label_idx in val_dataset.samples:
    paths_by_class[label_idx].append(path)

for p in range(num_classes):
    paths = paths_by_class[p].copy()
    random.shuffle(paths)

    # get random instance
    pil_img = Image.open(paths[0]).convert("RGB")
    image = val_transform(pil_img)
    target = p

    # get prediction
    input = image.unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(input)
    pred = torch.argmax(output, dim=1).item()

    # prediction as target class
    classes = [ClassifierOutputTarget(pred)]
    layers = [model.layer4[-1]]

    # get heatmap
    with GradCAM(model=model, target_layers=layers) as cam:
        heatmap = cam(input_tensor=input, targets=classes)

    # display
    rgb_image = denormalize_rgb(image)
    edge = get_edge(rgb_image, sigma=1, as_image=True)
    visulaization = show_cam_on_image(edge, heatmap[0], use_rgb=True)

    title = f"Target: {class_names[target]} ({target})\nPred: {class_names[pred]} ({pred})"
    plot_gradcam(rgb_image, visulaization, title)