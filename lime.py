import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.segmentation import mark_boundaries, slic
import torch
from torchvision import transforms
from captum.attr import Lime

from model import get_model


def preprocess_imagenet_image(img_path, size=(224, 224)):
    img = Image.open(img_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    return transform(img).unsqueeze(0)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = get_model(num_classes=2, feature_extract=True)
model.to(device)
model.eval()

# load and resize image to model input dimensions
img_path = "./data/test_set/cats/cat.4002.jpg"
img_resized = Image.open(img_path).convert("RGB").resize((224, 224))
img_np = np.array(img_resized)

img_tensor = preprocess_imagenet_image(img_path, size=(224, 224)).to(device)

with torch.no_grad():
    predictions = model(img_tensor)

target_class = predictions.argmax(dim=1).item()
print(f"Predicted class index: {target_class}")

# SLIC superpixels on the 224x224 image
segments = slic(img_np, n_segments=20, compactness=30, sigma=1)
boundaries = mark_boundaries(img_np, segments)

fig, ax = plt.subplots(1, 2, figsize=(12, 6))
ax[0].imshow(img_np)
ax[0].set_title("Input Image")
ax[1].imshow(boundaries)
ax[1].set_title("SLIC Segmentation")
for a in ax:
    a.set_xticks([])
    a.set_yticks([])

feature_mask = torch.from_numpy(segments).unsqueeze(0).to(device)

lime = Lime(model)
attr = lime.attribute(
    img_tensor,
    target=target_class,
    feature_mask=feature_mask,
    n_samples=500,
)

processed_attr = attr.detach().cpu().numpy()[0]
processed_attr = np.mean(processed_attr, axis=0)
processed_attr = processed_attr - np.min(processed_attr)
denom = np.max(processed_attr)
if denom > 0:
    processed_attr = processed_attr / denom

fig, ax = plt.subplots(1, 2, figsize=(12, 6))
ax[0].imshow(img_np)
ax[0].set_title("Input Image")
ax[1].imshow(processed_attr, cmap="coolwarm")
ax[1].set_title("LIME Attribution")
for a in ax:
    a.set_xticks([])
    a.set_yticks([])

plt.show()