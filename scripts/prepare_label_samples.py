"""Copy shark/ray images from local datasets into data/to_label/images (no labels)."""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

AQUARIUM_ROOT = Path("data/marine")
MEGAFAUNA_ROOT = Path(
  "data/downloads/megafauna/extracted/notebooks/datasets/MegaFaunaSplit"
)


def _images_with_class(labels_dir: Path, class_id: int) -> list[Path]:
  hits: list[Path] = []
  if not labels_dir.exists():
    return hits
  for label_path in labels_dir.glob("*.txt"):
    try:
      lines = label_path.read_text(encoding="utf-8").strip().splitlines()
    except OSError:
      continue
    if any(line.split()[0] == str(class_id) for line in lines if line.strip()):
      hits.append(label_path)
  return hits


def _resolve_image(label_path: Path, images_dir: Path) -> Path | None:
  stem = label_path.stem
  for ext in (".jpg", ".jpeg", ".png", ".webp"):
    candidate = images_dir / f"{stem}{ext}"
    if candidate.exists():
      return candidate
  matches = list(images_dir.glob(f"{stem}.*"))
  return matches[0] if matches else None


def _copy_samples(
  label_files: list[Path],
  images_dir: Path,
  dest: Path,
  prefix: str,
  limit: int,
  seed: int,
) -> int:
  rng = random.Random(seed)
  chosen = label_files[:]
  rng.shuffle(chosen)
  saved = 0
  for label_path in chosen:
    if saved >= limit:
      break
    image_path = _resolve_image(label_path, images_dir)
    if image_path is None:
      continue
    out_name = f"{prefix}_{saved + 1:03d}_{image_path.name}"
    out_path = dest / out_name
    if out_path.exists():
      saved += 1
      continue
    shutil.copy2(image_path, out_path)
    saved += 1
    print(f"  copied {out_name}")
  return saved


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Prepare unlabeled shark/ray samples for manual labeling.")
  parser.add_argument("--dest", type=str, default="data/to_label/images")
  parser.add_argument("--per-class", type=int, default=20)
  parser.add_argument("--seed", type=int, default=42)
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  dest = Path(args.dest)
  dest.mkdir(parents=True, exist_ok=True)

  totals: dict[str, int] = {}

  print("=== Aquarium (shark, stingray -> ray) ===")
  for class_name, class_id in (("shark", 4), ("ray", 6)):
    labels = []
    for split in ("train", "val", "test"):
      labels_dir = AQUARIUM_ROOT / "labels" / split
      labels.extend(_images_with_class(labels_dir, class_id))
    images_dir_root = AQUARIUM_ROOT / "images"
    # labels reference images in images/{split}
    expanded: list[tuple[Path, Path]] = []
    for label_path in labels:
      split = label_path.parent.name
      img_dir = images_dir_root / split
      img = _resolve_image(label_path, img_dir)
      if img:
        expanded.append((label_path, img))
    # Re-use copy logic with pre-resolved paths
    rng = random.Random(args.seed + class_id)
    rng.shuffle(expanded)
    saved = 0
    for _, image_path in expanded:
      if saved >= args.per_class:
        break
      out_name = f"aquarium_{class_name}_{saved + 1:03d}_{image_path.name}"
      out_path = dest / out_name
      if not out_path.exists():
        shutil.copy2(image_path, out_path)
        print(f"  copied {out_name}")
      saved += 1
    totals[class_name] = totals.get(class_name, 0) + saved

  print("\n=== MegaFauna (shark, ray) ===")
  mf_names = {0: "ray", 1: "shark", 2: "turtle"}
  for class_id, class_name in ((1, "shark"), (0, "ray")):
    labels = []
    for split in ("train", "valid", "test"):
      labels_dir = MEGAFAUNA_ROOT / split / "labels"
      labels.extend(_images_with_class(labels_dir, class_id))
    saved = 0
    rng = random.Random(args.seed + class_id + 100)
    rng.shuffle(labels)
    for label_path in labels:
      if saved >= args.per_class:
        break
      split = label_path.parent.parent.name
      images_dir = MEGAFAUNA_ROOT / split / "images"
      image_path = _resolve_image(label_path, images_dir)
      if image_path is None:
        continue
      out_name = f"megafauna_{class_name}_{saved + 1:03d}_{image_path.name}"
      out_path = dest / out_name
      if not out_path.exists():
        shutil.copy2(image_path, out_path)
        print(f"  copied {out_name}")
      saved += 1
    totals[class_name] = totals.get(class_name, 0) + saved

  print("\nDone.")
  print(f"  shark images in folder: {len(list(dest.glob('*shark*')))}")
  print(f"  ray images in folder:   {len(list(dest.glob('*ray*')))}")
  print(f"  total files:            {len(list(dest.iterdir()))}")
  print(f"  folder: {dest.resolve()}")


if __name__ == "__main__":
  main()
