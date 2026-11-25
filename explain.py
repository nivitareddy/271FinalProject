import os
import csv
import random
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from skimage.segmentation import slic
from captum.attr import Saliency, IntegratedGradients, GradientShap, KernelShap, Lime, Occlusion
from captum.attr import LayerGradCam, LayerIntegratedGradients, LayerGradientXActivation, LayerActivation
from captum.attr import NeuronIntegratedGradients, LayerAttribution
from captum.attr import visualization as viz
from captum.attr._core.lime import get_exp_kernel_similarity_function
from captum._utils.models.linear_model import SkLearnLinearRegression

from model import get_model

IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IG_STEPS = 50
LIME_SAMPLES = 300
N_SEGMENTS = 20
TOP_CHANNELS = 3
PATCH = 32
N_PATCHES = (IMG_SIZE // PATCH) ** 2
RANDOM_REPEATS = 10
FRACTIONS = [0.1, 0.2, 0.3]

#validation preprocessing from dataset
data_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

def load_model(weights_path, num_classes, device):
    model = get_model(num_classes=num_classes, feature_extract=False)
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model

def tensor_to_img(img):
    img = to_hwc(img.unsqueeze(0))
    img = np.array(STD) * img + np.array(MEAN)
    return np.clip(img, 0, 1)

def to_hwc(attr):
    return attr[0].detach().cpu().permute(1, 2, 0).numpy()

def normalize_map(heatmap):
    heatmap = heatmap - heatmap.min()
    maximum = heatmap.max()
    if maximum > 0:
        heatmap = heatmap / maximum
    return heatmap

def pixel_heatmap(attr, absolute=False):
    #normalized map
    heatmap = attr[0].detach().cpu().numpy()
    if absolute:
        heatmap = np.abs(heatmap)
    heatmap = heatmap.sum(axis=0)
    if not absolute:
        heatmap[heatmap < 0] = 0
    return normalize_map(heatmap)

def layer_heatmap(t):
    t = LayerAttribution.interpolate(t, (IMG_SIZE, IMG_SIZE), "bilinear")
    heatmap = t[0, 0].detach().cpu().numpy()
    return normalize_map(heatmap)

def black_baseline(x):
    # 0 after normalization is the mean color
    baseline = torch.zeros_like(x)
    for c in range(3):
        baseline[:, c] = (0 - MEAN[c]) / STD[c]
    return baseline

def superpixel_mask(img):
    # SLIC settings from lime
    image = tensor_to_img(img)
    segments = slic(image, n_segments=N_SEGMENTS, compactness=30, sigma=1, start_label=0)
    # consecutive feature IDs
    mask = np.zeros_like(segments)
    for i, segment_id in enumerate(np.unique(segments)):
        mask[segments == segment_id] = i
    return torch.tensor(mask)

def choose_images(model, dataset, args, device):
    if args.indices:
        candidates = args.indices
        num = len(candidates)
    else:
        candidates = list(range(len(dataset)))
        random.seed(args.seed)
        random.shuffle(candidates)
        num = args.num

    chosen = []
    with torch.no_grad():
        for idx in candidates:
            img, label = dataset[idx]
            inputs = img.unsqueeze(0).to(device)
            output = model(inputs)
            probs = F.softmax(output, dim=1)[0]
            conf, pred = torch.max(probs, dim=0)
            conf = conf.item()
            pred = pred.item()
            if args.only_wrong and pred == label:
                continue
            item = {"index": idx, "img": img, "label": label,
                    "pred": pred, "conf": conf}
            chosen.append(item)
            if len(chosen) == num:
                break
    return chosen

def run_primary(model, x, img, target, baseline, skip_slow):
    attributions = {}
    attributions["Saliency"] = Saliency(model).attribute(x, target=target, abs=True)

    ig, delta = IntegratedGradients(model).attribute(
        x, baselines=baseline, target=target, n_steps=IG_STEPS,
        internal_batch_size=10, return_convergence_delta=True)
    attributions["IG"] = ig
    print(f"   IG convergence delta: {delta.abs().max().item():.4f}")

    attributions["GradientSHAP"] = GradientShap(model).attribute(
        x, baselines=baseline, target=target,
        n_samples=50, stdevs=0.0001)

    if not skip_slow:
        # One SLIC region is perturbed across all three color channels
        mask = superpixel_mask(img).to(x.device)
        mask = mask.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)

        attributions["KernelSHAP"] = KernelShap(model).attribute(
            x, target=target, feature_mask=mask, baselines=baseline,
            n_samples=LIME_SAMPLES, perturbations_per_eval=16)

        similarity = get_exp_kernel_similarity_function("euclidean", kernel_width=1000)
        lime = Lime(model, interpretable_model=SkLearnLinearRegression(),
                    similarity_func=similarity)
        attributions["LIME"] = lime.attribute(
            x, target=target, feature_mask=mask, baselines=baseline,
            n_samples=LIME_SAMPLES, perturbations_per_eval=16)

        attributions["Occlusion"] = Occlusion(model).attribute(
            x, target=target, strides=(3, 8, 8),
            sliding_window_shapes=(3, 15, 15), baselines=baseline,
            perturbations_per_eval=16)

    attrs = {}
    for name, attr in attributions.items():
        sign = "absolute_value" if name == "Saliency" else "positive"
        attrs[name] = (to_hwc(attr), sign)

    # Deletion uses signed tensors before display normalization
    raw = {"ig": ig, "gradient_shap": attributions["GradientSHAP"]}
    if not skip_slow:
        raw["kernel_shap"] = attributions["KernelSHAP"]
        raw["lime"] = attributions["LIME"]
    return attrs, raw

def run_layer(model, x, target, baseline):
    attrs = {}

    #Grad-CAM at three layers
    for name in ["layer2", "layer3", "layer4"]:
        layer = getattr(model, name)
        gradcam = LayerGradCam(model, layer)
        cam = gradcam.attribute(x, target=target)
        cam = LayerAttribution.interpolate(cam, x.shape[2:], "bilinear")
        attrs["Grad-CAM " + name] = (to_hwc(cam), "positive")
        if name == "layer4":
            cam4 = F.relu(cam)  #used in the deletion test

    layer_method = LayerIntegratedGradients(model, model.layer4)
    layer_ig = layer_method.attribute(
        x, baselines=baseline, target=target, n_steps=IG_STEPS, internal_batch_size=10)
    layer_ig = layer_ig.sum(dim=1, keepdim=True)
    layer_ig = LayerAttribution.interpolate(layer_ig, x.shape[2:], "bilinear")
    attrs["Layer4 IG"] = (to_hwc(layer_ig), "positive")

    #rank channels by summed gradient times activation
    channel_method = LayerGradientXActivation(model, model.layer4)
    gxa = channel_method.attribute(x, target=target)
    channel_scores = gxa[0].sum(dim=(1, 2))
    channel_scores = channel_scores.detach().cpu().numpy()

    return attrs, channel_scores, cam4

def run_neuron(model, x, channel_scores, baseline):
    top_channels = np.argsort(-channel_scores)[:TOP_CHANNELS]
    activation_method = LayerActivation(model, model.layer4)
    activations = activation_method.attribute(x)
    neuron_ig = NeuronIntegratedGradients(model, model.layer4)

    results = []
    for ch in top_channels:
        ch = int(ch)
        def channel_output(layer_out):
            return layer_out[:, ch].sum(dim=(1, 2))

        attr = neuron_ig.attribute(x, neuron_selector=channel_output, baselines=baseline,
            n_steps=IG_STEPS, internal_batch_size=10)
        channel_activation = activations[:, ch:ch + 1]
        act = LayerAttribution.interpolate(channel_activation, x.shape[2:], "bilinear")
        results.append({
            "channel": ch,
            "activation": (to_hwc(act), "positive"),
            "attribution": (to_hwc(attr), "absolute_value"),
        })
    return results

def remove_patches(x, baseline, patch_ids):
    n = IMG_SIZE // PATCH
    new_x = x.clone()
    for p in patch_ids:
        row = p // n
        col = p % n
        r0, r1 = row * PATCH, (row + 1) * PATCH
        c0, c1 = col * PATCH, (col + 1) * PATCH
        new_x[:, :, r0:r1, c0:c1] = baseline[:, :, r0:r1, c0:c1]
    return new_x

def deletion_test(model, x, target, baseline, raw, rng):
    # Compare the highest-ranked patches with random removal
    orders = {}
    for name, attribution in raw.items():
        attr = attribution.sum(dim=1, keepdim=True)
        patch_scores = F.avg_pool2d(attr, PATCH)
        patch_scores = patch_scores.flatten().detach().cpu().numpy()
        orders[name] = [np.argsort(-patch_scores)]

    orders["random"] = []
    for _ in range(RANDOM_REPEATS):
        orders["random"].append(rng.permutation(N_PATCHES))

    patch_counts = [max(1, round(frac * N_PATCHES)) for frac in FRACTIONS]
    drops = {}
    with torch.no_grad():
        prediction = model(x)
        original = prediction[0, target].item()

        for name, method_orders in orders.items():
            results = []
            for order in method_orders:
                drop = []
                for k in patch_counts:
                    new_x = remove_patches(x, baseline, order[:k])
                    prediction = model(new_x)
                    new_logit = prediction[0, target].item()
                    drop.append(original - new_logit)
                results.append(drop)
            drops[name] = np.mean(results, axis=0)

    return drops

def save_deletion_results(all_drops, out_dir):
    fig, ax = plt.subplots(figsize=(7, 4))
    csv_path = os.path.join(out_dir, "deletion_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "fraction", "patches_removed", "actual_fraction", "mean_logit_drop", "std", "n_images"])
        for method in sorted(all_drops):
            values = np.array(all_drops[method])
            fractions = [0]
            means = [0]
            for j, fraction in enumerate(FRACTIONS):
                image_drops = values[:, j]
                mean = image_drops.mean()
                std = image_drops.std(ddof=1) if len(values) > 1 else 0.0
                k = max(1, round(fraction * N_PATCHES))
                actual_fraction = k / N_PATCHES
                writer.writerow([method, fraction, k, actual_fraction, mean, std, len(values)])
                fractions.append(actual_fraction)
                means.append(mean)

            style = "--" if method == "random" else "-"
            ax.plot(fractions, means, style, marker="o", label=method)

    ax.set_xlabel("fraction of patches removed")
    ax.set_ylabel("mean drop in predicted logit")
    ax.set_title("Deletion test")
    ax.legend()
    fig.tight_layout()
    plot_path = os.path.join(out_dir, "deletion_results.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

def draw_original(ax, item, class_names):
    true_name = class_names[item["label"]]
    pred_name = class_names[item["pred"]]
    title = f"true: {true_name}\npred: {pred_name} ({item['conf']:.2f})"
    color = "black" if item["label"] == item["pred"] else "red"
    img = tensor_to_img(item["img"])
    ax.imshow(img)
    ax.set_title(title, fontsize=8, color=color)
    ax.axis("off")
    return img

def draw_overlay(fig, ax, img, attr_and_sign, title=None):
    attr, sign = attr_and_sign
    # skip overlays with no values for the requested sign
    summed = attr.sum(axis=2)
    if (sign == "positive" and summed.max() <= 0) or np.abs(summed).max() == 0:
        ax.imshow(img)
        ax.axis("off")
    else:
        viz.visualize_image_attr(
            attr, img, method="blended_heat_map", sign=sign, cmap="jet",
            alpha_overlay=0.5, show_colorbar=False, title=title,
            plt_fig_axis=(fig, ax), use_pyplot=False)
    if title:
        ax.set_title(title, fontsize=9)

def plot_heatmaps(items, key, class_names, title, save_path, show_channels=False):
    methods = list(items[0][key])
    n_cols = len(methods) + 1
    if show_channels:
        n_cols += 1
    n_rows = len(items)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.8 * n_rows), squeeze=False)

    for row, item in enumerate(items):
        img = draw_original(axes[row, 0], item, class_names)

        for col, method in enumerate(methods):
            name = method if row == 0 else None
            ax = axes[row, col + 1]
            attribution = item[key][method]
            draw_overlay(fig, ax, img, attribution, name)

        if show_channels:
            scores = item["channel_scores"]
            top10 = np.argsort(-scores)[:10]
            ax = axes[row, -1]
            ax.barh(range(9, -1, -1), scores[top10])
            ax.set_yticks(range(9, -1, -1))
            labels = ["ch " + str(c) for c in top10]
            ax.set_yticklabels(labels, fontsize=7)
            ax.tick_params(axis="x", labelsize=7)
            if row == 0:
                ax.set_title("top layer4 channels", fontsize=9)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)

def plot_neurons(items, class_names, save_path):
    n_cols = 1 + 2 * TOP_CHANNELS
    n_rows = len(items)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.8 * n_rows), squeeze=False)

    for row, item in enumerate(items):
        img = draw_original(axes[row, 0], item, class_names)

        for k, neuron in enumerate(item["neuron"]):
            ch = neuron["channel"]
            activation_ax = axes[row, 1 + 2 * k]
            attribution_ax = axes[row, 2 + 2 * k]
            draw_overlay(fig, activation_ax, img, neuron["activation"], f"ch {ch} activation")
            draw_overlay(fig, attribution_ax, img, neuron["attribution"], f"ch {ch} neuron IG")

    fig.suptitle("Neuron attribution (top layer4 channels)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="trained_model.pth")
    parser.add_argument("--data", default="data/test_set")
    parser.add_argument("--out", default="explanations")
    parser.add_argument("--num", type=int, default=4)
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--only-wrong", action="store_true")
    parser.add_argument("--skip-slow", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.num <= 0:
        parser.error("--num must be at least 1")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    dataset = datasets.ImageFolder(args.data, transform=data_transform)
    class_names = dataset.classes
    print(f"Classes: {class_names}")

    if args.indices:
        for idx in args.indices:
            if idx < 0 or idx >= len(dataset):
                parser.error(f"index {idx} is out of range (0 to {len(dataset) - 1})")

    model = load_model(args.weights, len(class_names), device)

    items = choose_images(model, dataset, args, device)
    if not items:
        print("No images found.")
        return

    os.makedirs(args.out, exist_ok=True)
    all_drops = {}

    for i, item in enumerate(items):
        print(f"[{i + 1}/{len(items)}] image {item['index']}: "
              f"true={class_names[item['label']]}, pred={class_names[item['pred']]}")

        # sampling seed for this image
        seed = args.seed + item["index"]
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)

        x = item["img"].unsqueeze(0).to(device)
        target = item["pred"]
        baseline = black_baseline(x)

        primary, raw = run_primary(model, x, item["img"], target, baseline, args.skip_slow)
        layers, channel_scores, cam4 = run_layer(model, x, target, baseline)
        neurons = run_neuron(model, x, channel_scores, baseline)

        item["primary"] = primary
        item["layer"] = layers
        item["channel_scores"] = channel_scores
        item["neuron"] = neurons

        if args.evaluate:
            raw["gradcam_layer4"] = cam4
            drops = deletion_test(model, x, target, baseline, raw, rng)
            for method, drop in drops.items():
                if method not in all_drops:
                    all_drops[method] = []
                all_drops[method].append(drop)

    prefix = "wrong_" if args.only_wrong else ""
    primary_path = os.path.join(args.out, prefix + "primary_attribution.png")
    layer_path = os.path.join(args.out, prefix + "layer_attribution.png")
    neuron_path = os.path.join(args.out, prefix + "neuron_attribution.png")

    plot_heatmaps(items, "primary", class_names, "Primary attribution", primary_path)
    plot_heatmaps(items, "layer", class_names, "Layer attribution", layer_path, show_channels=True)
    plot_neurons(items, class_names, neuron_path)

    if args.evaluate:
        save_deletion_results(all_drops, args.out)

    print(f"Results saved to {args.out}/")

if __name__ == "__main__":
    main()
