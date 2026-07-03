# Marine Drone Detection

Real-time object detection on drone footage using **YOLO26n** (Ultralytics). Ingests a live RTSP stream (or local video file), runs inference on a laptop, and flags animal detections.

## Phase 1 Prototype

This prototype uses COCO pretrained `yolo26n.pt` weights. COCO detects general classes like `bird` but **does not** include dolphins, whales, turtles, fish, or sharks. The goal is to validate the full pipeline (RTSP → YOLO → display/log) before fine-tuning on a marine dataset in Phase 2.

## Requirements

- Python 3.10+
- Windows / macOS / Linux laptop
- Optional: NVIDIA GPU with CUDA for faster inference

## Setup

```bash
cd marinedrone
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

On first run, Ultralytics will auto-download `yolo26n.pt` weights.

## Configuration

Edit [`config/default.yaml`](config/default.yaml):

| Section | Key | Description |
|---------|-----|-------------|
| `stream` | `rtsp_url` | RTSP URL from your drone stream |
| `model` | `conf` / `iou` | Detection thresholds |
| `model` | `device` | `"cpu"` or `"0"` for CUDA GPU |
| `detection` | `class_whitelist` | COCO classes to flag (default: `bird`) |
| `detection` | `process_every_n` | Run inference every N frames (2 = every other frame) |

## Usage

**Live RTSP stream** (set `rtsp_url` in config first):

```bash
python main.py
```

**Custom config:**

```bash
python main.py --config my_drone.yaml
```

**Local video file** (for testing without a drone):

```bash
python main.py --source path/to/sample.mp4
```

**Override RTSP URL from CLI:**

```bash
python main.py --source rtsp://192.168.1.100:8554/live
```

Press **q** in the display window to quit.

## RTSP Setup Notes

Many DJI drones do not expose native RTSP. Common options:

1. **Third-party streaming apps** that relay the drone feed as RTSP
2. **Companion computer** (e.g. Raspberry Pi) forwarding the video stream
3. **Screen capture / HDMI capture card** — use a tool that exposes the feed as RTSP, or test with `--source` on a recorded file first

Verify your stream works before running detection:

```bash
ffplay rtsp://YOUR_DRONE_IP:PORT/stream
```

## Output

| Path | Contents |
|------|----------|
| `output/detections/YYYYMMDD.jsonl` | Timestamped detection log (one JSON object per line) |
| `output/detections/snapshots/` | Annotated frame snapshots when detections occur |
| `output/videos/annotated_*.mp4` | Full annotated recording (if `save_annotated_video: true`) |

Example log entry:

```json
{"ts": "2026-06-24T14:30:01+00:00", "class": "bird", "conf": 0.87, "bbox": [120, 80, 200, 160], "snapshot": "2026-06-24T14-30-01Z.jpg"}
```

## Performance Tuning

- Increase `process_every_n` if inference can't keep up on CPU
- Lower `imgsz` to `416` for faster inference at the cost of small-object accuracy
- Set `device: "0"` if you have a CUDA GPU
- RTSP latency: `buffer_size: 1` in config keeps the stream as live as possible

## Phase 2: Custom Marine Model

To detect actual marine creatures (dolphins, sharks, stingrays, etc.), fine-tune YOLO26n on labeled data.

### Quick start

```bash
# 0. Download datasets (Aquarium is already set up if you ran this)
python scripts/download_datasets.py aquarium

# 1. Validate dataset
python scripts/validate_dataset.py

# 2. Train (GPU recommended — set device in config/training.yaml)
python scripts/train.py

# 3. Run detection with trained weights
python main.py --config config/marine.yaml --source path/to/video.mp4
```

### Get datasets

```bash
python scripts/download_datasets.py aquarium          # imports into data/marine/
python scripts/download_datasets.py megafauna --no-import --yes-large   # ~2.3 GB, ray/shark/turtle
```

See [`data/marine/README.md`](data/marine/README.md) for dataset details and Roboflow alternatives.

### Label your own drone footage

```bash
# Extract frames for labeling in Roboflow or CVAT
python scripts/extract_frames.py --source drone.mp4 --every 30

# After labeling and exporting from Roboflow:
python scripts/import_roboflow.py --zip roboflow.zip
python scripts/train.py
```

### Training config

Edit [`config/training.yaml`](config/training.yaml) for epochs, batch size, device, and augmentations.

| Key | Default | Notes |
|-----|---------|-------|
| `epochs` | 100 | Reduce for quick tests |
| `batch` | 16 | Lower if GPU runs out of memory |
| `device` | `"0"` | Use `"cpu"` if no NVIDIA GPU |
| `data` | `data/marine/data.yaml` | Dataset class list and paths |

Best weights are saved to `runs/detect/marine_yolo26n/weights/best.pt`. [`config/marine.yaml`](config/marine.yaml) already points there for inference.

### Public datasets

See [`data/marine/README.md`](data/marine/README.md) for Roboflow Universe links (marine species, stingray/dolphin datasets, aquarium data). Note: most public sets are underwater or aquarium angles — add your own aerial drone labels for best results.

### Scripts reference

| Script | Purpose |
|--------|---------|
| `scripts/download_datasets.py` | Download Aquarium / MegaFauna datasets (no Roboflow API key) |
| `scripts/import_roboflow.py` | Import Roboflow YOLOv8 ZIP into `data/marine/` |
| `scripts/extract_frames.py` | Pull frames from video for manual labeling |
| `scripts/validate_dataset.py` | Check images, labels, and class IDs before training |
| `scripts/train.py` | Fine-tune YOLO26n on your marine dataset |

After training, update `detection.class_whitelist` in `config/marine.yaml` to match your dataset class names.

The capture, pipeline, and logging modules stay the same — only the model weights and class list change.

## Project Structure

```
marinedrone/
├── config/
│   ├── default.yaml       # Phase 1 COCO prototype inference
│   ├── marine.yaml        # Phase 2 fine-tuned model inference
│   └── training.yaml      # Training hyperparameters
├── data/marine/           # YOLO dataset (images, labels, data.yaml)
├── scripts/
│   ├── train.py           # Fine-tune YOLO26n
│   ├── import_roboflow.py # Import Roboflow export
│   ├── extract_frames.py  # Video → frames for labeling
│   └── validate_dataset.py
├── src/
│   ├── capture.py         # RTSP / file video ingest with reconnect
│   ├── detector.py        # YOLO26n wrapper + class filtering
│   ├── dataset.py         # Dataset validation helpers
│   ├── pipeline.py        # Main inference loop
│   └── utils.py           # Config, drawing, JSONL logging
├── main.py                # CLI entry point
├── runs/                  # Training outputs (gitignored)
└── output/                # Detection logs, snapshots, videos (gitignored)
```
