"""Download CC-licensed shark and ray sample images for manual labeling."""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "marinedrone-labeling/1.0 (educational sample dataset)"

SEARCHES = {
  "shark": [
    "shark ocean aerial",
    "shark swimming surface water",
    "great white shark ocean",
    "shark from above water",
  ],
  "ray": [
    "stingray ocean",
    "manta ray ocean",
    "stingray underwater sand",
    "eagle ray ocean",
  ],
}


def _search_images(query: str, limit: int) -> list[str]:
  params = {
    "action": "query",
    "generator": "search",
    "gsrsearch": f"filetype:bitmap {query}",
    "gsrnamespace": 6,
    "gsrlimit": limit,
    "prop": "imageinfo",
    "iiprop": "url|mime|size",
    "iiurlwidth": 1280,
    "format": "json",
  }
  resp = requests.get(API, params=params, headers={"User-Agent": USER_AGENT}, timeout=30)
  resp.raise_for_status()
  pages = resp.json().get("query", {}).get("pages", {})
  urls: list[str] = []
  for page in pages.values():
    info = (page.get("imageinfo") or [{}])[0]
    mime = info.get("mime", "")
    if not mime.startswith("image/"):
      continue
    if info.get("size", 0) < 40_000:
      continue
    url = info.get("thumburl") or info.get("url")
    if url:
      urls.append(url)
  return urls


def _safe_name(url: str, class_name: str, index: int) -> str:
  path = unquote(urlparse(url).path)
  base = Path(path).stem
  base = re.sub(r"[^\w\-]+", "_", base)[:60].strip("_") or f"{class_name}_{index}"
  ext = Path(path).suffix.lower()
  if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
    ext = ".jpg"
  return f"{class_name}_{index:03d}_{base}{ext}"


def download_class(class_name: str, dest: Path, per_query: int, max_total: int) -> int:
  dest.mkdir(parents=True, exist_ok=True)
  seen_urls: set[str] = set()
  saved = 0

  for query in SEARCHES[class_name]:
    if saved >= max_total:
      break
    try:
      urls = _search_images(query, limit=per_query)
    except requests.RequestException as exc:
      print(f"  search failed ({query}): {exc}")
      continue

    for url in urls:
      if saved >= max_total or url in seen_urls:
        continue
      seen_urls.add(url)
      filename = _safe_name(url, class_name, saved + 1)
      out_path = dest / filename
      if out_path.exists():
        saved += 1
        continue
      try:
        r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
        r.raise_for_status()
        if len(r.content) < 40_000:
          continue
        out_path.write_bytes(r.content)
        saved += 1
        print(f"  saved {filename}")
      except requests.RequestException as exc:
        print(f"  skip {filename}: {exc}")
      time.sleep(0.3)

  return saved


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Download sample shark/ray images for labeling.")
  parser.add_argument(
    "--dest",
    type=str,
    default="data/to_label/images",
    help="Output folder for unlabeled images",
  )
  parser.add_argument("--per-class", type=int, default=25, help="Max images per class")
  parser.add_argument("--per-query", type=int, default=8, help="Search results per query")
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  dest = Path(args.dest)
  print(f"Downloading to {dest.resolve()}\n")

  totals: dict[str, int] = {}
  for class_name in ("shark", "ray"):
    print(f"=== {class_name} ===")
    totals[class_name] = download_class(class_name, dest, args.per_query, args.per_class)
    print(f"  total: {totals[class_name]}\n")

  print("Done.")
  print(f"  shark: {totals['shark']}")
  print(f"  ray:   {totals['ray']}")
  print(f"  folder: {dest.resolve()}")
  print("\nNext: label these images — see data/to_label/README.md")


if __name__ == "__main__":
  main()
