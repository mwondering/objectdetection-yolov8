#!/usr/bin/env python3
"""
YOLOv8 目标检测可视化脚本
Visualization script for YOLOv8 object detection results
显示检测结果，带有边界框和类别标签
"""

import os
import cv2
import argparse
import random
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patches
from ultralytics import YOLO


# 类别颜色映射（RGB格式）
CLASS_COLORS = {
    'aeroplane': (255, 0, 0),      # 红
    'bicycle': (0, 255, 0),         # 绿
    'bird': (0, 0, 255),            # 蓝
    'boat': (255, 255, 0),          # 黄
    'bottle': (255, 0, 255),        # 品红
    'bus': (0, 255, 255),           # 青
    'car': (255, 128, 0),           # 橙
    'cat': (128, 0, 255),           # 紫
    'chair': (0, 128, 255),         # 天蓝
    'cow': (255, 128, 128),         # 浅红
    'diningtable': (128, 255, 128), # 浅绿
    'dog': (128, 128, 255),         # 浅蓝
    'horse': (255, 255, 128),       # 浅黄
    'motorbike': (255, 128, 255),   # 浅品红
    'person': (128, 255, 255),      # 浅青
    'pottedplant': (0, 128, 0),     # 深绿
    'sheep': (128, 0, 0),           # 深红
    'custom': (0, 0, 128),          # 深蓝（替换sofa）
    'train': (128, 128, 0),         # 橄榄
    'tvmonitor': (0, 128, 128),     # 蓝绿
}


def get_class_color(class_name: str) -> Tuple[int, int, int]:
    """
    获取类别对应的颜色
    
    Args:
        class_name: 类别名称
        
    Returns:
        Tuple: BGR颜色值
    """
    if class_name in CLASS_COLORS:
        rgb = CLASS_COLORS[class_name]
        return (rgb[2], rgb[1], rgb[0])  # RGB -> BGR for OpenCV
    else:
        # 随机生成颜色
        random.seed(hash(class_name))
        return (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))


def draw_detections(
    image: np.ndarray,
    boxes: np.ndarray,
    classes: np.ndarray,
    scores: np.ndarray,
    class_names: Dict[int, str],
    conf_threshold: float = 0.5,
    line_thickness: int = 2,
    font_scale: float = 0.6
) -> np.ndarray:
    """
    在图像上绘制检测结果
    
    Args:
        image: 输入图像 (BGR格式)
        boxes: 边界框数组 [[x1, y1, x2, y2], ...]
        classes: 类别索引数组
        scores: 置信度数组
        class_names: 类别名称字典 {index: name}
        conf_threshold: 置信度阈值
        line_thickness: 边框线宽
        font_scale: 字体大小
        
    Returns:
        np.ndarray: 绘制后的图像
    """
    img_draw = image.copy()
    
    for box, cls, score in zip(boxes, classes, scores):
        if score < conf_threshold:
            continue
        
        # 获取边界框坐标
        x1, y1, x2, y2 = map(int, box)
        
        # 获取类别名称和颜色
        class_name = class_names.get(int(cls), f'class_{int(cls)}')
        color = get_class_color(class_name)
        
        # 绘制边界框
        cv2.rectangle(img_draw, (x1, y1), (x2, y2), color, line_thickness)
        
        # 准备标签文本
        label = f'{class_name}: {score:.3f}'
        
        # 计算文本大小
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, line_thickness
        )
        
        # 绘制标签背景
        cv2.rectangle(
            img_draw,
            (x1, y1 - text_height - baseline - 5),
            (x1 + text_width, y1),
            color,
            -1  # 填充
        )
        
        # 绘制标签文本
        cv2.putText(
            img_draw,
            label,
            (x1, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),  # 白色文字
            line_thickness
        )
    
    return img_draw


def visualize_predictions(
    model: YOLO,
    image_path: str,
    output_path: Optional[str] = None,
    conf_threshold: float = 0.5,
    show: bool = True,
    save: bool = True
) -> Tuple[np.ndarray, list]:
    """
    可视化单张图像的检测结果
    
    Args:
        model: YOLOv8模型
        image_path: 输入图像路径
        output_path: 输出图像路径
        conf_threshold: 置信度阈值
        show: 是否显示图像
        save: 是否保存图像
        
    Returns:
        Tuple: (绘制后的图像, 检测结果列表)
    """
    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    # 推理
    results = model(image, verbose=False)[0]
    
    # 提取检测结果
    boxes = results.boxes.xyxy.cpu().numpy()
    classes = results.boxes.cls.cpu().numpy()
    scores = results.boxes.conf.cpu().numpy()
    class_names = results.names
    
    # 绘制检测结果
    img_draw = draw_detections(
        image, boxes, classes, scores, class_names, conf_threshold
    )
    
    # 显示图像
    if show:
        cv2.imshow('Detection Result', img_draw)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    # 保存图像
    if save and output_path:
        cv2.imwrite(output_path, img_draw)
        print(f"Result saved to: {output_path}")
    
    # 整理检测结果
    detections = []
    for box, cls, score in zip(boxes, classes, scores):
        if score >= conf_threshold:
            detections.append({
                'class': class_names[int(cls)],
                'confidence': float(score),
                'bbox': [float(x) for x in box]
            })
    
    return img_draw, detections


def visualize_batch(
    model: YOLO,
    image_dir: str,
    output_dir: str,
    conf_threshold: float = 0.5,
    max_images: int = 50,
    image_extensions: List[str] = ['.jpg', '.jpeg', '.png']
) -> Dict:
    """
    批量可视化检测结果
    
    Args:
        model: YOLOv8模型
        image_dir: 输入图像目录
        output_dir: 输出目录
        conf_threshold: 置信度阈值
        max_images: 最大处理图像数
        image_extensions: 图像扩展名列表
        
    Returns:
        Dict: 处理统计
    """
    from tqdm import tqdm
    
    input_path = Path(image_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 收集图像文件
    image_files = []
    for ext in image_extensions:
        image_files.extend(input_path.glob(f'*{ext}'))
        image_files.extend(input_path.glob(f'*{ext.upper()}'))
    
    image_files = sorted(image_files)[:max_images]
    
    stats = {
        'total_images': len(image_files),
        'total_detections': 0,
        'per_class': {}
    }
    
    print(f"\nProcessing {len(image_files)} images...")
    
    for img_file in tqdm(image_files, desc='Visualizing'):
        output_file = output_path / f'det_{img_file.name}'
        
        try:
            _, detections = visualize_predictions(
                model, str(img_file), str(output_file),
                conf_threshold=conf_threshold,
                show=False, save=True
            )
            
            # 更新统计
            for det in detections:
                stats['total_detections'] += 1
                cls = det['class']
                stats['per_class'][cls] = stats['per_class'].get(cls, 0) + 1
                
        except Exception as e:
            print(f"Error processing {img_file}: {e}")
    
    print(f"\nVisualization completed!")
    print(f"Total images: {stats['total_images']}")
    print(f"Total detections: {stats['total_detections']}")
    print(f"Results saved to: {output_path}")
    
    return stats


def create_detection_grid(
    model: YOLO,
    image_paths: List[str],
    output_path: str,
    conf_threshold: float = 0.5,
    grid_size: Tuple[int, int] = (2, 2),
    fig_size: Tuple[int, int] = (16, 16)
):
    """
    创建检测结果网格图
    
    Args:
        model: YOLOv8模型
        image_paths: 图像路径列表
        output_path: 输出路径
        conf_threshold: 置信度阈值
        grid_size: 网格大小 (行, 列)
        fig_size: 图像大小
    """
    rows, cols = grid_size
    fig, axes = plt.subplots(rows, cols, figsize=fig_size)
    
    if rows == 1 and cols == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]
    elif cols == 1:
        axes = [[ax] for ax in axes]
    
    for idx, img_path in enumerate(image_paths[:rows * cols]):
        row = idx // cols
        col = idx % cols
        
        # 读取并处理图像
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 推理
        results = model(img_path, verbose=False)[0]
        
        # 绘制检测框
        boxes = results.boxes.xyxy.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()
        class_names = results.names
        
        ax = axes[row][col]
        ax.imshow(image)
        ax.axis('off')
        
        for box, cls, score in zip(boxes, classes, scores):
            if score < conf_threshold:
                continue
            
            x1, y1, x2, y2 = box
            class_name = class_names[int(cls)]
            
            # 获取颜色
            color = np.array(CLASS_COLORS.get(class_name, (128, 128, 128))) / 255.0
            
            # 绘制边界框
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2, edgecolor=color, facecolor='none'
            )
            ax.add_patch(rect)
            
            # 添加标签
            ax.text(
                x1, y1 - 5,
                f'{class_name}: {score:.2f}',
                fontsize=8,
                color='white',
                bbox=dict(boxstyle='round', facecolor=color, alpha=0.8)
            )
        
        ax.set_title(Path(img_path).name, fontsize=10)
    
    # 隐藏空白子图
    for idx in range(len(image_paths), rows * cols):
        row = idx // cols
        col = idx % cols
        axes[row][col].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Grid saved to: {output_path}")


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Visualize YOLOv8 detection results')
    
    # 模型参数
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model weights (.pt)')
    
    # 输入参数
    parser.add_argument('--source', type=str, required=True,
                        help='Input image path or directory')
    
    # 输出参数
    parser.add_argument('--output', type=str, default='./outputs/visualizations',
                        help='Output directory')
    parser.add_argument('--conf', type=float, default=0.5,
                        help='Confidence threshold')
    
    # 显示参数
    parser.add_argument('--show', action='store_true',
                        help='Show detection results')
    parser.add_argument('--no-save', action='store_true',
                        help='Do not save results')
    parser.add_argument('--max-images', type=int, default=50,
                        help='Maximum number of images to process')
    
    # 网格图参数
    parser.add_argument('--grid', action='store_true',
                        help='Create detection grid')
    parser.add_argument('--grid-rows', type=int, default=2,
                        help='Grid rows')
    parser.add_argument('--grid-cols', type=int, default=2,
                        help='Grid columns')
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    # 检查模型文件
    if not os.path.exists(args.model):
        print(f"Error: Model not found: {args.model}")
        return
    
    # 加载模型
    print(f"Loading model: {args.model}")
    model = YOLO(args.model)
    
    # 创建输出目录
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)
    
    source_path = Path(args.source)
    
    if source_path.is_file():
        # 单张图像
        output_file = output_path / f'det_{source_path.name}'
        visualize_predictions(
            model, str(source_path), str(output_file),
            conf_threshold=args.conf,
            show=args.show,
            save=not args.no_save
        )
        
    elif source_path.is_dir():
        # 目录
        if args.grid:
            # 创建网格图
            image_files = sorted(source_path.glob('*.jpg'))[:args.grid_rows * args.grid_cols]
            grid_output = output_path / 'detection_grid.png'
            create_detection_grid(
                model,
                [str(f) for f in image_files],
                str(grid_output),
                conf_threshold=args.conf,
                grid_size=(args.grid_rows, args.grid_cols)
            )
        else:
            # 批量处理
            visualize_batch(
                model, str(source_path), str(output_path),
                conf_threshold=args.conf,
                max_images=args.max_images
            )
    else:
        print(f"Error: Source not found: {args.source}")


if __name__ == '__main__':
    main()
