# YOLOv8 目标检测项目 - PASCAL VOC 2007

基于YOLOv8的目标检测项目，使用PASCAL VOC 2007数据集进行训练和评估。

## 项目要求

根据作业要求，本项目实现以下功能：

1. **数据集构建**：将VOC 2007中的`sofa`类别替换为自定义类别`custom`
2. **方法实现**：使用YOLOv8进行目标检测训练
3. **实验评估**：计算mAP及各类别AP指标
4. **可视化**：显示检测结果，带有边界框和类别标签

## 项目结构

```
objectdetection/
├── config/                     # 配置文件
│   ├── voc2007.yaml           # 数据集配置（类别已替换）
│   └── voc2007_original.yaml  # 原始VOC配置
├── scripts/                    # 工具脚本
│   ├── download_voc.py        # 下载VOC数据集
│   ├── convert_voc_to_yolo.py # VOC转YOLO格式
│   └── replace_class.py       # 类别替换脚本
├── data/                       # 数据目录
│   ├── VOCdevkit/             # 原始VOC数据
│   └── VOC2007_YOLO/          # YOLO格式数据
├── runs/                       # 训练输出
│   ├── train/                 # 训练结果
│   └── evaluate/              # 评估结果
├── outputs/                    # 可视化输出
├── train.py                    # 训练脚本
├── evaluate.py                 # 评估脚本
├── visualize.py               # 可视化脚本
├── requirements.txt           # 依赖文件
└── README.md                  # 项目说明
```

## 环境配置

### 1. 安装依赖

```bash
# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. GPU支持

确保已安装CUDA和对应版本的PyTorch：

```bash
# 检查CUDA版本
nvcc --version

# 安装对应PyTorch（示例为CUDA 11.8）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## 快速开始

### 1. 下载数据集

```bash
# 下载PASCAL VOC 2007数据集
python scripts/download_voc.py --data-dir ./data

# 验证数据集
python scripts/download_voc.py --data-dir ./data --verify-only
```

### 2. 转换数据格式

```bash
# 将VOC格式转换为YOLO格式
python scripts/convert_voc_to_yolo.py \
    --voc-root ./data/VOCdevkit/VOC2007 \
    --output-dir ./data/VOC2007_YOLO \
    --create-yaml
```

### 3. 替换类别（可选）

根据作业要求，将`sofa`类别替换为`custom`：

```bash
# 重命名类别
python scripts/replace_class.py \
    --dataset-dir ./data/VOC2007_YOLO \
    --original-class sofa \
    --new-class custom \
    --mode rename
```

### 4. 训练模型

```bash
# 使用YOLOv8n进行训练（轻量级）
python train.py \
    --model yolov8n.pt \
    --data ./config/voc2007.yaml \
    --epochs 100 \
    --batch 16 \
    --imgsz 640

# 使用更大的模型（精度更高）
python train.py \
    --model yolov8s.pt \
    --data ./config/voc2007.yaml \
    --epochs 100 \
    --batch 8

# 指定GPU训练
python train.py \
    --model yolov8n.pt \
    --data ./config/voc2007.yaml \
    --device 0
```

### 5. 评估模型

```bash
# 在测试集上评估
python evaluate.py \
    --model ./runs/train/voc2007/weights/best.pt \
    --data ./config/voc2007.yaml \
    --split test \
    --save-json \
    --save-csv

# 在验证集上评估
python evaluate.py \
    --model ./runs/train/voc2007/weights/best.pt \
    --data ./config/voc2007.yaml \
    --split val
```

### 6. 可视化结果

```bash
# 可视化单张图像
python visualize.py \
    --model ./runs/train/voc2007/weights/best.pt \
    --source ./data/VOC2007_YOLO/images/test/000001.jpg \
    --output ./outputs/visualizations \
    --conf 0.5

# 批量可视化
python visualize.py \
    --model ./runs/train/voc2007/weights/best.pt \
    --source ./data/VOC2007_YOLO/images/test \
    --output ./outputs/visualizations \
    --max-images 50

# 创建检测网格图
python visualize.py \
    --model ./runs/train/voc2007/weights/best.pt \
    --source ./data/VOC2007_YOLO/images/test \
    --output ./outputs/visualizations \
    --grid \
    --grid-rows 2 \
    --grid-cols 2
```

## 训练参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | yolov8n.pt | 模型变体 (n/s/m/l/x) |
| `--epochs` | 100 | 训练轮数 |
| `--batch` | 16 | 批次大小 |
| `--imgsz` | 640 | 输入图像大小 |
| `--lr0` | 0.01 | 初始学习率 |
| `--patience` | 50 | 早停耐心值 |
| `--optimizer` | auto | 优化器 (SGD/Adam/AdamW) |
| `--mosaic` | 1.0 | Mosaic数据增强概率 |
| `--mixup` | 0.0 | Mixup数据增强概率 |

## 评估指标

本项目使用以下评估指标：

- **mAP@0.5**: IoU阈值为0.5时的平均精度
- **mAP@0.5:0.95**: IoU阈值从0.5到0.95的平均精度
- **Precision**: 精确率
- **Recall**: 召回率
- **Per-class AP**: 各类别的平均精度

## VOC 2007 类别

原始20个类别（本项目将`sofa`替换为`custom`）：

| ID | 类别 | ID | 类别 |
|----|------|----|----- |
| 0 | aeroplane | 10 | diningtable |
| 1 | bicycle | 11 | dog |
| 2 | bird | 12 | horse |
| 3 | boat | 13 | motorbike |
| 4 | bottle | 14 | person |
| 5 | bus | 15 | pottedplant |
| 6 | car | 16 | sheep |
| 7 | cat | 17 | **custom** (原sofa) |
| 8 | chair | 18 | train |
| 9 | cow | 19 | tvmonitor |

## 预期结果

使用YOLOv8n在VOC 2007上的预期性能：

| 模型 | mAP@0.5 | mAP@0.5:0.95 | 参数量 |
|------|---------|--------------|--------|
| YOLOv8n | ~0.75 | ~0.55 | 3.2M |
| YOLOv8s | ~0.78 | ~0.58 | 11.2M |
| YOLOv8m | ~0.80 | ~0.60 | 25.9M |

## 参考文献

1. Ultralytics YOLOv8: https://github.com/ultralytics/ultralytics
2. PASCAL VOC: http://host.robots.ox.ac.uk/pascal/VOC/
3. PASCAL VOC Mirror: https://pjreddie.com/projects/pascal-voc-dataset-mirror/

## 常见问题

### Q: 训练时内存不足？
A: 减小batch size或使用更小的模型（如yolov8n）

### Q: 如何使用多GPU训练？
A: 使用`--device 0,1,2,3`指定多个GPU

### Q: 如何恢复训练？
A: 使用`--resume ./runs/train/voc2007/weights/last.pt`

## License

MIT License






```bash
# 可视化单张图像
python train.py 
yolo val model=runs/detect/train/weights/best.pt data=VOC.yaml
```