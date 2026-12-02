import os
import csv
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

from model import get_model

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# validation preprocessing from dataset.py
data_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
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

def get_predictions(model, dataset, batch_size, device):
    #preserve dataset indices
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    labels = []
    preds = []
    confs = []

    with torch.no_grad():
        for inputs, targets in loader:
            outputs = model(inputs.to(device))
            probs = F.softmax(outputs, dim=1)
            conf, pred = torch.max(probs, 1)
            labels.extend(targets.tolist())
            preds.extend(pred.cpu().tolist())
            confs.extend(conf.cpu().tolist())

    return labels, preds, confs

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="trained_model.pth")
    parser.add_argument("--data", default="data/test_set")
    parser.add_argument("--out", default="results/test")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be at least 1")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    dataset = datasets.ImageFolder(args.data, transform=data_transform)
    class_names = dataset.classes
    print(f"Classes: {class_names} ({len(dataset)} test images)")

    model = load_model(args.weights, len(class_names), device)
    labels, preds, confs = get_predictions(model, dataset, args.batch_size, device)
    accuracy = accuracy_score(labels, preds)
    print(f"\nAccuracy: {accuracy:.4f}\n")
    class_ids = list(range(len(class_names)))
    print(classification_report(labels, preds, labels=class_ids, target_names=class_names,
                                digits=4, zero_division=0))
    cm = confusion_matrix(labels, preds, labels=class_ids)
    print("Confusion matrix (rows = true, cols = predicted):")
    print(cm)

    os.makedirs(args.out, exist_ok=True)
    report = classification_report(labels, preds, labels=class_ids, target_names=class_names,
                                   output_dict=True, zero_division=0)
    with open(os.path.join(args.out, "metrics.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "precision", "recall", "f1", "support"])
        for name in class_names + ["macro avg", "weighted avg"]:
            scores = report[name]
            writer.writerow([name, scores["precision"], scores["recall"], scores["f1-score"], int(scores["support"])])
        writer.writerow(["accuracy", accuracy, "", "", len(labels)])

    # confusion matrix plot
    disp = ConfusionMatrixDisplay.from_predictions(labels, preds, labels=class_ids,
                                                   display_labels=class_names, cmap="Blues")
    disp.ax_.set_title("Confusion matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "confusion_matrix.png"), dpi=150)
    plt.close()

    #sort mistakes by confidence
    wrong = []
    for i, label in enumerate(labels):
        if label != preds[i]:
            wrong.append(i)
    wrong.sort(key=lambda i: confs[i], reverse=True)

    with open(os.path.join(args.out, "misclassified.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "path", "true", "pred", "confidence"])
        for i in wrong:
            path = dataset.samples[i][0]
            writer.writerow([i, path, class_names[labels[i]], class_names[preds[i]], round(confs[i], 4)])

    print(f"\n{len(wrong)} misclassified images, saved to {args.out}/misclassified.csv")
    if wrong:
        top5 = [str(i) for i in wrong[:5]]
        print("most confident mistakes:", " ".join(top5))

if __name__ == "__main__":
    main()
