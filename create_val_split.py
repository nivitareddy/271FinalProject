import argparse
import random
import shutil
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_images(class_dir: Path) -> list[Path]:
    return sorted(
        [
            p
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
    )


def split_class(
    train_class_dir: Path,
    val_class_dir: Path,
    val_fraction: float,
    rng: random.Random,
    dry_run: bool,
) -> tuple[int, int, int]:
    images = list_images(train_class_dir)
    total = len(images)
    val_count = max(1, round(total * val_fraction)) if total > 0 else 0
    val_count = min(val_count, total)

    selected = rng.sample(images, val_count)

    if not dry_run:
        val_class_dir.mkdir(parents=True, exist_ok=True)
        for src_path in selected:
            dst_path = val_class_dir / src_path.name
            if dst_path.exists():
                raise FileExistsError(f"Destination file already exists: {dst_path}")
            shutil.move(str(src_path), str(dst_path))

    remaining_train = total - val_count
    return total, val_count, remaining_train


def main():
    parser = argparse.ArgumentParser(
        description="Move a fraction of each class from training_set into val_set."
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Root data directory containing training_set (default: data)",
    )
    parser.add_argument(
        "--train-name",
        default="training_set",
        help="Name of training folder inside data-dir (default: training_set)",
    )
    parser.add_argument(
        "--val-name",
        default="val_set",
        help="Name of validation folder to create inside data-dir (default: val_set)",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=["cats", "dogs"],
        help="Class subdirectories to split (default: cats dogs)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.10,
        help="Fraction of images per class to move to val_set (default: 0.10)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splitting (default: 42)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview counts without moving or deleting any files",
    )
    args = parser.parse_args()

    if not (0.0 < args.val_ratio < 1.0):
        parser.error("--val-ratio must be between 0 and 1 (exclusive)")

    data_dir = Path(args.data_dir)
    train_dir = data_dir / args.train_name
    val_dir = data_dir / args.val_name

    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    rng = random.Random(args.seed)

    print(f"Mode: {'DRY RUN (no files moved)' if args.dry_run else 'LIVE MOVE'}")
    print(f"Source: {train_dir} -> Target: {val_dir} (ratio={args.val_ratio:.0%}, seed={args.seed})\n")

    for cls in args.classes:
        src_cls_dir = train_dir / cls
        dst_cls_dir = val_dir / cls
        if not src_cls_dir.exists():
            raise FileNotFoundError(f"Class folder not found: {src_cls_dir}")

        total, moved, remaining = split_class(
            src_cls_dir, dst_cls_dir, args.val_ratio, rng, args.dry_run
        )
        print(
            f"[{cls}] original: {total} | moved to {args.val_name}: {moved} | remaining in {args.train_name}: {remaining}"
        )


if __name__ == "__main__":
    main()