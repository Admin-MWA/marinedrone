"""Import a Roboflow YOLOv8 export ZIP into data/marine/."""

from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

import yaml


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _find_data_yaml(root: Path) -> Path | None:
  direct = root / "data.yaml"
  if direct.exists():
    return direct
  matches = list(root.rglob("data.yaml"))
  return matches[0] if matches else None


def _roboflow_split_dirs(root: Path) -> dict[str, Path]:
  """Map Roboflow split names to image directories."""
  mapping: dict[str, Path] = {}
  for split in ("train", "valid", "val", "test"):
    for candidate in (
      root / split / "images",
      root / f"{split}/images",
      root / "images" / split,
    ):
      if candidate.exists() and any(
        p.suffix.lower() in IMAGE_EXTENSIONS for p in candidate.iterdir()
      ):
        key = "val" if split == "valid" else split
        mapping[key] = candidate
        break
  return mapping


def _copy_split(src_images: Path, dest_root: Path, split: str) -> int:
  dest_images = dest_root / "images" / split
  dest_labels = dest_root / "labels" / split
  dest_images.mkdir(parents=True, exist_ok=True)
  dest_labels.mkdir(parents=True, exist_ok=True)

  src_labels = src_images.parent / "labels"
  if not src_labels.exists():
    src_labels = src_images.parent.parent / "labels" / src_images.name

  count = 0
  for image_path in src_images.iterdir():
    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
      continue
    shutil.copy2(image_path, dest_images / image_path.name)
    label_path = src_labels / f"{image_path.stem}.txt"
    if label_path.exists():
      shutil.copy2(label_path, dest_labels / label_path.name)
    count += 1
  return count


def import_roboflow_export(source: Path, dest: Path) -> Path:
  """Copy Roboflow YOLO export into dest and write data/marine/data.yaml."""
  if source.suffix.lower() == ".zip":
    tmp = tempfile.mkdtemp(prefix="roboflow_")
    with zipfile.ZipFile(source, "r") as zf:
      zf.extractall(tmp)
    root = Path(tmp)
  else:
    root = source
    if not root.is_dir():
      raise FileNotFoundError(f"Not a directory or zip: {source}")

  data_yaml_src = _find_data_yaml(root)
  if data_yaml_src is None:
    raise FileNotFoundError("No data.yaml found in Roboflow export")

  with open(data_yaml_src, encoding="utf-8") as f:
    roboflow_data = yaml.safe_load(f)

  names = roboflow_data.get("names", {})
  if isinstance(names, list):
    names = {i: n for i, n in enumerate(names)}

  if dest.exists():
    shutil.rmtree(dest)
  dest.mkdir(parents=True)

  split_dirs = _roboflow_split_dirs(data_yaml_src.parent)
  if not split_dirs:
    split_dirs = _roboflow_split_dirs(root)

  if not split_dirs:
    raise FileNotFoundError(
      "Could not find train/valid image folders in export. "
      "Ensure you exported YOLOv8 format from Roboflow."
    )

  totals: dict[str, int] = {}
  for split, images_dir in split_dirs.items():
    totals[split] = _copy_split(images_dir, dest, split)
    print(f"  {split}: {totals[split]} images")

  out_yaml = {
    "path": "data/marine",
    "train": "images/train",
    "val": "images/val" if "val" in totals else "images/valid",
    "names": names,
  }
  if "test" in totals:
    out_yaml["test"] = "images/test"

  dest_data_yaml = dest / "data.yaml"
  with open(dest_data_yaml, "w", encoding="utf-8") as f:
    yaml.dump(out_yaml, f, default_flow_style=False, sort_keys=False)

  print(f"\nImported dataset to {dest}")
  print(f"Classes: {list(names.values())}")
  print(f"data.yaml: {dest_data_yaml}")
  print("\nNext steps:")
  print("  python scripts/validate_dataset.py")
  print("  python scripts/train.py")

  return dest_data_yaml


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Import Roboflow YOLOv8 ZIP into data/marine/.")
  group = parser.add_mutually_exclusive_group(required=True)
  group.add_argument("--zip", type=str, help="Path to Roboflow YOLOv8 export ZIP")
  group.add_argument("--dir", type=str, help="Path to extracted Roboflow export folder")
  parser.add_argument(
    "--dest",
    type=str,
    default="data/marine",
    help="Destination dataset directory (default: data/marine)",
  )
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  source = Path(args.zip) if args.zip else Path(args.dir)
  dest = Path(args.dest)
  import_roboflow_export(source, dest)


if __name__ == "__main__":
  main()
