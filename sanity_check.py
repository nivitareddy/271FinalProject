import os
import csv
import copy
import random
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torchvision import datasets
from scipy.stats import spearmanr
from captum.attr import Saliency, IntegratedGradients, GradientShap, LayerGradCam

from explain import load_model, data_transform, tensor_to_img, black_baseline, pixel_heatmap, layer_heatmap, IG_STEPS

#cumulative randomization
STAGES = [
    ("fc", ["fc"]),
    ("+ layer4", ["layer4"]),
    ("+ layer3", ["layer3"]),
    ("+ layer2", ["layer2"]),
    ("+ layer1", ["layer1", "conv1", "bn1"]),
]
METHODS = ["Saliency", "IG", "GradientSHAP", "Grad-CAM"]
COLUMNS = ["original", "re-run"] + [s[0] for s in STAGES]

def randomize(model, layer_names):
    for name in layer_names:
        layer = getattr(model, name)
        for m in layer.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
    return model

def build_models(trained, seed):
    # initialize weights independently of attribution sampling
    torch.manual_seed(seed)
    models = []
    model = copy.deepcopy(trained)
    for _, layers in STAGES:
        model = randomize(model, layers)
        model.eval()
        models.append(copy.deepcopy(model))
    return models

def get_heatmaps(model, x, target, baseline, seed):
    #match attribution sampling across model stages
    torch.manual_seed(seed)
    np.random.seed(seed)
    maps = {}

    sal = Saliency(model).attribute(x, target=target, abs=True)
    maps["Saliency"] = pixel_heatmap(sal, absolute=True)

    ig = IntegratedGradients(model).attribute(x, baselines=baseline, target=target,
                                              n_steps=IG_STEPS, internal_batch_size=10)
    maps["IG"] = pixel_heatmap(ig, absolute=True)
    gshap = GradientShap(model).attribute(x, baselines=baseline, target=target,
                                          n_samples=50, stdevs=0.0001)
    maps["GradientSHAP"] = pixel_heatmap(gshap, absolute=True)
    cam = LayerGradCam(model, model.layer4).attribute(x, target=target)
    maps["Grad-CAM"] = layer_heatmap(F.relu(cam))

    return maps

def choose_correct_images(model, dataset, num, seed, device):
    candidates = list(range(len(dataset)))
    random.seed(seed)
    random.shuffle(candidates)

    chosen = []
    with torch.no_grad():
        for idx in candidates:
            img, label = dataset[idx]
            pred = model(img.unsqueeze(0).to(device)).argmax(dim=1).item()
            if pred == label:
                chosen.append((idx, img, label))
            if len(chosen) == num:
                break
    return chosen

def plot_example(img, maps_list, save_path):
    n_rows = len(COLUMNS)
    n_cols = len(METHODS) + 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.4 * n_cols, 2.4 * n_rows), squeeze=False)
    rgb = tensor_to_img(img)

    for row in range(n_rows):
        axes[row, 0].imshow(rgb)
        axes[row, 0].set_ylabel(COLUMNS[row], fontsize=10)
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])

        for col, method in enumerate(METHODS):
            ax = axes[row, col + 1]
            ax.imshow(maps_list[row][method], cmap="gray")
            if row == 0:
                ax.set_title(method, fontsize=10)
            ax.axis("off")

    fig.suptitle("Heatmaps as the model is randomized from the top down")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="trained_model.pth")
    parser.add_argument("--data", default="data/test_set")
    parser.add_argument("--out", default="explanations/sanity_check")
    parser.add_argument("--num", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-seeds", type=int, nargs="+", default=[0, 1, 2])  # one set of random weights per seed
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
    trained = load_model(args.weights, len(dataset.classes), device)
    images = choose_correct_images(trained, dataset, args.num, args.seed, device)
    if not images:
        print("No correctly classified images found.")
        return
    os.makedirs(args.out, exist_ok=True)

    # cache original and re-run maps
    original_maps = []
    rerun_maps = []
    for idx, img, label in images:
        x = img.unsqueeze(0).to(device)
        baseline = black_baseline(x)
        original_maps.append(get_heatmaps(trained, x, label, baseline, args.seed + idx))
        rerun_maps.append(get_heatmaps(trained, x, label, baseline, args.seed + idx + 1))

    corr = {}
    for method in METHODS:
        corr[method] = []
        for c in range(len(COLUMNS)):
            corr[method].append([])
            for i in range(len(images)):
                corr[method][c].append([])

    for i in range(len(images)):
        for method in METHODS:
            original = original_maps[i][method].flatten()
            corr[method][0][i].append(spearmanr(original, original)[0])
            corr[method][1][i].append(spearmanr(original, rerun_maps[i][method].flatten())[0])

    for model_seed in args.model_seeds:
        print(f"random weights with seed {model_seed}")
        random_models = build_models(trained, model_seed)

        for i, (idx, img, label) in enumerate(images):
            print(f"[{i + 1}/{len(images)}] image {idx}")

            x = img.unsqueeze(0).to(device)
            baseline = black_baseline(x)
            target = label
            attr_seed = args.seed + idx

            random_maps = []
            for model in random_models:
                random_maps.append(get_heatmaps(model, x, target, baseline, attr_seed))

            for method in METHODS:
                original = original_maps[i][method].flatten()
                for s, maps in enumerate(random_maps):
                    # constant maps give NaN
                    rho = spearmanr(original, maps[method].flatten())[0]
                    corr[method][s + 2][i].append(rho)

            if model_seed == args.model_seeds[0] and i < 2:
                maps_list = [original_maps[i], rerun_maps[i]] + random_maps
                plot_example(img, maps_list, os.path.join(args.out, f"example_{idx}.png"))

    # average seeds within each image before averaging images
    summary = {}
    for method in METHODS:
        summary[method] = []
        for c in range(len(COLUMNS)):
            per_image = []
            n_pairs = 0
            n_nan = 0
            for i in range(len(images)):
                values = np.array(corr[method][c][i], dtype=float)
                n_pairs += len(values)
                n_nan += int(np.isnan(values).sum())
                if not np.isnan(values).all():
                    per_image.append(np.nanmean(values))
            summary[method].append((per_image, n_pairs, n_nan))

    with open(os.path.join(args.out, "sanity_check.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "stage", "mean_spearman", "std_across_images", "n_images",
                         "n_pairs", "n_pairs_nan"])
        for method in METHODS:
            for c in range(len(COLUMNS)):
                per_image, n_pairs, n_nan = summary[method][c]
                if per_image:
                    std = np.std(per_image, ddof=1) if len(per_image) > 1 else 0.0
                    writer.writerow([method, COLUMNS[c], np.mean(per_image), std, len(per_image), n_pairs, n_nan])
                else:
                    writer.writerow([method, COLUMNS[c], "", "", 0, n_pairs, n_nan])

    plt.figure(figsize=(8, 4.5))
    for method in METHODS:
        means = []
        for c in range(len(COLUMNS)):
            per_image = summary[method][c][0]
            if per_image:
                means.append(np.mean(per_image))
            else:
                means.append(np.nan)
        plt.plot(range(len(COLUMNS)), means, marker="o", label=method)
    plt.xticks(range(len(COLUMNS)), COLUMNS)
    plt.axhline(0, color="gray", linewidth=0.8)
    plt.ylim(-1, 1.05)
    plt.xlabel("layers randomized (cumulative, from the top)")
    plt.ylabel("rank correlation with original heatmap")
    plt.title("Sanity check: does the heatmap change when the model is randomized?")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "sanity_check.png"), dpi=150)
    plt.close()

    print(f"Results saved to {args.out}/")

if __name__ == "__main__":
    main()
