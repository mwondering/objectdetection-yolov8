# YOLOv8 Object Detection - PASCAL VOC 2007

Enhanced YOLOv8 implementation with Multi-Scale Deformable Attention and Deformable Cross-Attention for object detection on PASCAL VOC 2007 dataset.

## Dataset Replacement

Replace a VOC class with a COCO class and convert to COCO format:

```bash
python VOC_replace_coco.py \
    --voc-root /path/to/VOCdevkit \
    --voc-year 2007 \
    --voc-split train \
    --coco-ann /path/to/instances_train2017.json \
    --coco-img-dir /path/to/train2017 \
    --output-json ./data/mixed_dataset.json \
    --output-img-dir ./data/images \
    --voc-class aeroplane \
    --coco-class orange
```

After creating the mixed dataset, update `config/newdataset.yaml` with your specific paths and class names.

## Quick Start

```bash
# Standard training
python train.py

# Enhanced training (two-stage) - VOC 2007
python train_enhanced.py --model yolov8n.pt --data ./config/voc2007.yaml

# Enhanced training (two-stage) - Mixed dataset
python train_enhanced.py --model yolov8n.pt --data ./config/newdataset.yaml

# Evaluation
python evaluate.py --model runs/train/*/weights/best.pt --data ./config/newdataset.yaml
```
