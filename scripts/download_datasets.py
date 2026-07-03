"""Download public marine YOLO datasets (no Roboflow API key required)."""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.import_roboflow import import_roboflow_export

DATASETS = {
  "aquarium": {
    "description": "638 aquarium images — fish, jellyfish, penguin, puffin, shark, starfish, stingray (CC BY 4.0)",
    "source": "huggingface",
    "repo_id": "LibreYOLO/aquarium-qlnqy",
    "url": "https://huggingface.co/datasets/LibreYOLO/aquarium-qlnqy",
  },
  "megafauna": {
    "description": "Underwater megafauna — ray, shark, turtle (~2.3 GB download)",
    "source": "url",
    "size_gb": 2.3,
    "download_url": (
      "https://stpubtenakanclyw.blob.core.windows.net/marine-detect/MegaFauna-dataset.zip"
      "?sv=2022-11-02&ss=bf&srt=co&sp=rltf&se=2099-12-31T18:55:46Z"
      "&st=2025-02-03T10:55:46Z&spr=https,http"
      "&sig=w%2FTQzrECsYsjtkBXNnnuFtn%2BC06PkjgLxDgRw%2FaUUKI%3D"
    ),
    "url": "https://github.com/Orange-OpenSource/marine-detect",
  },
}


def _download_aquarium(dest: Path) -> Path:
  try:
    from huggingface_hub import snapshot_download
  except ImportError as exc:
    raise ImportError("Install huggingface_hub: pip install huggingface_hub") from exc

  dest.mkdir(parents=True, exist_ok=True)
  print("Downloading Aquarium Combined from Hugging Face...")
  snapshot_download(
    repo_id=DATASETS["aquarium"]["repo_id"],
    repo_type="dataset",
    local_dir=str(dest),
  )
  return dest


def _download_url(url: str, dest_file: Path, max_retries: int = 5) -> Path:
  dest_file.parent.mkdir(parents=True, exist_ok=True)
  print(f"Downloading to {dest_file} ...", flush=True)

  for attempt in range(1, max_retries + 1):
    downloaded = dest_file.stat().st_size if dest_file.exists() else 0
    headers = {}
    if downloaded > 0:
      headers["Range"] = f"bytes={downloaded}-"
      print(f"  Resuming from {downloaded // (1024 * 1024)} MB (attempt {attempt}/{max_retries})", flush=True)

    try:
      with requests.get(url, stream=True, headers=headers, timeout=(30, 300)) as response:
        if response.status_code == 416:
          print("  Download already complete.", flush=True)
          return dest_file
        if downloaded > 0 and response.status_code == 200:
          print("  Server did not resume; restarting download from scratch.", flush=True)
          downloaded = 0
          mode = "wb"
        elif response.status_code not in (200, 206):
          response.raise_for_status()
        else:
          mode = "ab" if response.status_code == 206 and downloaded > 0 else "wb"

        total_header = response.headers.get("content-length")
        if response.status_code == 206 and total_header:
          total = int(total_header) + downloaded
        elif total_header:
          total = int(total_header)
        else:
          total = 0

        with open(dest_file, mode) as f:
          if mode == "wb":
            downloaded = 0
          for chunk in response.iter_content(chunk_size=1024 * 1024):
            if not chunk:
              continue
            f.write(chunk)
            downloaded += len(chunk)
            if total:
              pct = downloaded * 100 // total
              print(
                f"\r  {downloaded // (1024 * 1024)} MB / {total // (1024 * 1024)} MB ({pct}%)",
                end="",
                flush=True,
              )

      if total and dest_file.stat().st_size != total:
        raise OSError(f"Download size mismatch: got {dest_file.stat().st_size}, expected {total}")
      print(flush=True)
      return dest_file
    except (requests.RequestException, OSError) as exc:
      print(f"\n  Download error: {exc}", flush=True)
      if attempt == max_retries:
        raise
      wait = min(30, 5 * attempt)
      print(f"  Retrying in {wait}s...", flush=True)
      time.sleep(wait)

  return dest_file


def _download_megafauna(dest: Path) -> Path:
  dest.mkdir(parents=True, exist_ok=True)
  zip_path = dest / "MegaFauna-dataset.zip"
  url = DATASETS["megafauna"]["download_url"]
  print("Downloading MegaFauna dataset...", flush=True)
  _download_url(url, zip_path)
  extract_dir = dest / "extracted"
  if extract_dir.exists():
    shutil.rmtree(extract_dir)
  extract_dir.mkdir(exist_ok=True)
  with zipfile.ZipFile(zip_path, "r") as zf:
    zf.extractall(extract_dir)
  print(f"Extracted to {extract_dir}", flush=True)
  return extract_dir


def download(name: str, dest_root: Path) -> Path:
  if name not in DATASETS:
    raise ValueError(f"Unknown dataset: {name}. Choose from: {', '.join(DATASETS)}")

  dest = dest_root / name
  meta = DATASETS[name]
  print(f"\n=== {name} ===")
  print(meta["description"])
  print(f"Source: {meta['url']}")

  if meta["source"] == "huggingface":
    return _download_aquarium(dest)
  if meta["source"] == "url":
    return _download_megafauna(dest)
  raise ValueError(f"Unsupported source type: {meta['source']}")


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Download public marine YOLO datasets.")
  parser.add_argument(
    "datasets",
    nargs="*",
    default=["aquarium"],
    choices=list(DATASETS.keys()),
    help="Dataset(s) to download (default: aquarium)",
  )
  parser.add_argument(
    "--dest",
    type=str,
    default="data/downloads",
    help="Download root directory (default: data/downloads)",
  )
  parser.add_argument(
    "--import-primary",
    type=str,
    default="aquarium",
    help="Copy this dataset into data/marine/ after download (default: aquarium)",
  )
  parser.add_argument(
    "--no-import",
    action="store_true",
    help="Only download; do not copy into data/marine/",
  )
  parser.add_argument(
    "--yes-large",
    action="store_true",
    help="Confirm downloading large datasets (e.g. megafauna ~2.3 GB)",
  )
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  dest_root = Path(args.dest)
  downloaded: dict[str, Path] = {}

  for name in args.datasets:
    meta = DATASETS[name]
    size_gb = meta.get("size_gb")
    if size_gb and not args.yes_large:
      print(
        f"Skipping {name}: ~{size_gb} GB download. "
        f"Re-run with --yes-large to confirm.",
        flush=True,
      )
      continue
    downloaded[name] = download(name, dest_root)

  if not args.no_import and args.import_primary:
    primary = args.import_primary
    if primary not in downloaded:
      raise ValueError(f"--import-primary {primary} was not downloaded")

    print(f"\nImporting {primary} into data/marine/ ...")
    import_roboflow_export(downloaded[primary], Path("data/marine"))

  print("\nDone.")
  print("Validate:  python scripts/validate_dataset.py")
  print("Train:     python scripts/train.py")


if __name__ == "__main__":
  main()
