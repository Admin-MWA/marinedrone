# Manual labeling — shark & ray samples

Unlabeled images are in **`images/`**. After you draw boxes, export YOLO format and we'll import for training.

## Where to label

### Option A: Roboflow (recommended)

1. Go to [https://roboflow.com](https://roboflow.com) and create a free account.
2. **Create Project** → Object Detection.
3. **Upload** all files from:
   ```
   data/to_label/images/
   ```
4. Create two classes:
   - `shark`
   - `ray`
5. Draw a tight box around each animal in every image that has one.
6. **Generate** → **Export** → format **YOLOv8** → Download ZIP.
7. Tell the agent (or run yourself):
   ```bash
   python scripts/import_roboflow.py --zip path/to/download.zip --dest data/aerial
   ```

### Option B: labelImg (offline, on your PC)

1. Install: `pip install labelImg` then run `labelImg`.
2. Open `data/to_label/images/`.
3. Change save format to **YOLO** (not PascalVOC).
4. Create labels `shark` and `ray` (class IDs 0 and 1 must match your `data.yaml` later).
5. Save — produces `.txt` files next to each image.
6. When done, ask the agent to organize into `images/train`, `labels/train`, etc.

## Class names (use exactly)

| Class | Use for |
|-------|---------|
| `shark` | Sharks |
| `ray` | Stingrays, manta rays, eagle rays |

Keep names lowercase to match the rest of the project.

## How many to label

- **Minimum test:** 10–15 images per class with boxes drawn.
- **Better:** 25+ per class.

Skip images with no animal visible (or leave unlabeled).

## Test video (no labeling)

Use your sample clip for inference only:

```bash
python main.py --config config/marine.yaml --source data/sample/sharkdrone.mp4
```

## Image sources

Sample images were downloaded from [Wikimedia Commons](https://commons.wikimedia.org/) (various CC licenses). For a real drone product, replace with your own aerial footage later.
