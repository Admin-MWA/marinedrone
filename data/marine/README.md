# Marine Training Dataset

## Current dataset: Aquarium Combined

Imported and ready to train. **638 images** with 7 classes:

| Class | ID |
|-------|-----|
| fish | 0 |
| jellyfish | 1 |
| penguin | 2 |
| puffin | 3 |
| shark | 4 |
| starfish | 5 |
| stingray | 6 |

- **Train:** 448 images
- **Val:** 127 images
- **Test:** 63 images
- **License:** CC BY 4.0 ([Hugging Face](https://huggingface.co/datasets/LibreYOLO/aquarium-qlnqy))

```bash
python scripts/validate_dataset.py
python scripts/train.py
```

## Download more datasets

```bash
# Re-download / refresh Aquarium
python scripts/download_datasets.py aquarium

# MegaFauna: ray, shark, turtle (saves to data/downloads/megafauna/)
python scripts/download_datasets.py megafauna --no-import
```

Train on MegaFauna after download:

```bash
python scripts/train.py --data data/downloads/megafauna/extracted/data.yaml
```

## Directory layout

```
data/marine/
├── data.yaml
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

## Label your own drone footage

```bash
python scripts/extract_frames.py --source drone.mp4 --every 30
```

Upload frames to Roboflow or CVAT, label, export YOLOv8, then:

```bash
python scripts/import_roboflow.py --zip roboflow.zip
```

## Roboflow Universe (manual, requires free account)

- [Marine species](https://universe.roboflow.com/college-qmj03/marine-species-wxtzy) — shark, dolphin, turtle, whale
- [Marine Life in Saros Gulf 2](https://universe.roboflow.com/marmara-university-5ezoj/marine-life-in-saros-gulf-2) — stingray, dolphin

Export as YOLOv8 and run `python scripts/import_roboflow.py --zip path/to/export.zip`
