"""YOLO dataset validation utilities."""

from __future__ import annotations

from pathlib import Path

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def validate_dataset(data_yaml: Path) -> list[str]:
  """Return validation error messages (empty list if dataset is valid)."""
  issues: list[str] = []

  if not data_yaml.exists():
    return [f"data.yaml not found: {data_yaml}"]

  with open(data_yaml, encoding="utf-8") as f:
    data = yaml.safe_load(f)

  path_val = Path(data.get("path", "."))
  if path_val.is_absolute():
    data_dir = path_val.resolve()
  elif (data_yaml.parent / path_val).exists():
    data_dir = (data_yaml.parent / path_val).resolve()
  else:
    data_dir = (Path.cwd() / path_val).resolve()
  names: dict = data.get("names", {})
  if not names:
    issues.append("No class names defined under 'names' in data.yaml")
    return issues

  num_classes = len(names)
  splits = {"train": data.get("train"), "val": data.get("val")}
  if data.get("test"):
    splits["test"] = data.get("test")

  found_any_images = False

  for split_name, split_rel in splits.items():
    if not split_rel:
      if split_name == "val":
        issues.append("Missing required 'val' split in data.yaml")
      continue

    images_dir = (data_dir / split_rel).resolve()
    if not images_dir.exists():
      issues.append(f"{split_name} image directory not found: {images_dir}")
      continue

    images = [p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
    if not images:
      issues.append(f"No images in {split_name} split: {images_dir}")
      continue

    found_any_images = True
    labels_dir = images_dir.parent.parent / "labels" / images_dir.name
    if not labels_dir.exists():
      issues.append(f"Labels directory not found for {split_name}: {labels_dir}")
      continue

    for image_path in images:
      label_path = labels_dir / f"{image_path.stem}.txt"
      if not label_path.exists():
        issues.append(f"Missing label for {image_path.name} (expected {label_path})")
        continue

      lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
      for i, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) != 5:
          issues.append(f"{label_path.name}:{i} — expected 5 values, got {len(parts)}")
          continue
        try:
          class_id = int(parts[0])
          coords = [float(v) for v in parts[1:]]
        except ValueError:
          issues.append(f"{label_path.name}:{i} — non-numeric values")
          continue
        if class_id < 0 or class_id >= num_classes:
          issues.append(
            f"{label_path.name}:{i} — class_id {class_id} out of range (0–{num_classes - 1})"
          )
        if any(c < 0 or c > 1 for c in coords):
          issues.append(f"{label_path.name}:{i} — coordinates must be normalized 0–1")

  if not found_any_images:
    issues.append("No images found in any split — add data or import a Roboflow export")

  return issues
