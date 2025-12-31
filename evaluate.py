#!/usr/bin/env python3
"""
YOLOv8 目标检测评估脚本
Evaluation script for YOLOv8 object detection on PASCAL VOC 2007
计算mAP及各类别AP指标
"""

import os
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from ultralytics import YOLO


# VOC 2007 类别（可根据配置修改）
VOC_CLASSES = [
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
    'bus', 'car', 'cat', 'chair', 'cow',
    'diningtable', 'dog', 'horse', 'motorbike', 'person',
    'pottedplant', 'sheep', 'custom', 'train', 'tvmonitor'  # sofa替换为custom
]


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Evaluate YOLOv8 on PASCAL VOC 2007')
    
    # 模型参数
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model weights (.pt)')
    
    # 数据参数
    parser.add_argument('--data', type=str, default='./config/voc2007.yaml',
                        help='Path to dataset YAML config')
    parser.add_argument('--split', type=str, default='test',
                        choices=['train', 'val', 'test'],
                        help='Dataset split to evaluate')
    
    # 评估参数
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Input image size')
    parser.add_argument('--batch', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--conf', type=float, default=0.001,
                        help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.6,
                        help='IoU threshold for NMS')
    parser.add_argument('--max-det', type=int, default=300,
                        help='Maximum detections per image')
    
    # 输出参数
    parser.add_argument('--device', type=str, default='',
                        help='Device to use (e.g., 0, 0,1, cpu)')
    parser.add_argument('--project', type=str, default='./runs/evaluate',
                        help='Project directory')
    parser.add_argument('--name', type=str, default='voc2007_eval',
                        help='Experiment name')
    parser.add_argument('--save-json', action='store_true',
                        help='Save results to JSON')
    parser.add_argument('--save-csv', action='store_true',
                        help='Save results to CSV')
    parser.add_argument('--verbose', action='store_true',
                        help='Verbose output')
    
    return parser.parse_args()


def evaluate(args) -> Dict:
    """
    评估YOLOv8模型
    
    Args:
        args: 命令行参数
        
    Returns:
        Dict: 评估结果
    """
    print("=" * 60)
    print("YOLOv8 Evaluation Configuration")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Dataset: {args.data}")
    print(f"Split: {args.split}")
    print(f"Image size: {args.imgsz}")
    print(f"Confidence threshold: {args.conf}")
    print(f"IoU threshold: {args.iou}")
    print("=" * 60)
    
    # 检查模型文件
    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")
    
    # 加载模型
    print(f"\nLoading model: {args.model}")
    model = YOLO(args.model)
    
    # 构建评估参数
    val_args = {
        'data': args.data,
        'imgsz': args.imgsz,
        'batch': args.batch,
        'conf': args.conf,
        'iou': args.iou,
        'max_det': args.max_det,
        'split': args.split,
        'project': args.project,
        'name': args.name,
        'verbose': args.verbose,
    }
    
    if args.device:
        val_args['device'] = args.device
    
    # 开始评估
    print("\nStarting evaluation...")
    start_time = datetime.now()
    
    results = model.val(**val_args)
    
    end_time = datetime.now()
    eval_time = end_time - start_time
    
    # 提取评估指标
    metrics = {
        'mAP50': float(results.box.map50),
        'mAP50-95': float(results.box.map),
        'precision': float(results.box.mp),
        'recall': float(results.box.mr),
        'eval_time': str(eval_time),
    }
    
    # 提取各类别AP
    class_names = results.names if hasattr(results, 'names') else VOC_CLASSES
    per_class_ap50 = results.box.ap50
    per_class_ap = results.box.ap
    
    class_metrics = {}
    for i, (ap50, ap) in enumerate(zip(per_class_ap50, per_class_ap)):
        class_name = class_names[i] if i < len(class_names) else f'class_{i}'
        class_metrics[class_name] = {
            'AP50': float(ap50),
            'AP50-95': float(ap)
        }
    
    metrics['per_class'] = class_metrics
    
    # 打印结果
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"\nOverall Metrics:")
    print(f"  mAP@0.5: {metrics['mAP50']:.4f}")
    print(f"  mAP@0.5:0.95: {metrics['mAP50-95']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  Evaluation time: {eval_time}")
    
    print(f"\nPer-class AP@0.5:")
    print("-" * 40)
    
    # 按AP排序显示
    sorted_classes = sorted(class_metrics.items(), key=lambda x: x[1]['AP50'], reverse=True)
    for class_name, class_ap in sorted_classes:
        print(f"  {class_name:15s}: {class_ap['AP50']:.4f}")
    
    # 创建输出目录
    output_dir = Path(args.project) / args.name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存结果
    if args.save_json:
        json_path = output_dir / 'evaluation_results.json'
        with open(json_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"\nResults saved to: {json_path}")
    
    if args.save_csv:
        # 创建DataFrame
        csv_data = []
        for class_name, class_ap in class_metrics.items():
            csv_data.append({
                'Class': class_name,
                'AP50': class_ap['AP50'],
                'AP50-95': class_ap['AP50-95']
            })
        
        # 添加平均值行
        csv_data.append({
            'Class': 'Mean',
            'AP50': metrics['mAP50'],
            'AP50-95': metrics['mAP50-95']
        })
        
        df = pd.DataFrame(csv_data)
        csv_path = output_dir / 'evaluation_results.csv'
        df.to_csv(csv_path, index=False, float_format='%.4f')
        print(f"CSV results saved to: {csv_path}")
    
    return metrics


def generate_report(metrics: Dict, output_path: str):
    """
    生成评估报告（Markdown格式）
    
    Args:
        metrics: 评估指标
        output_path: 输出路径
    """
    report = []
    report.append("# YOLOv8 Object Detection Evaluation Report\n")
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    report.append("\n## Overall Metrics\n")
    report.append("| Metric | Value |")
    report.append("|--------|-------|")
    report.append(f"| mAP@0.5 | {metrics['mAP50']:.4f} |")
    report.append(f"| mAP@0.5:0.95 | {metrics['mAP50-95']:.4f} |")
    report.append(f"| Precision | {metrics['precision']:.4f} |")
    report.append(f"| Recall | {metrics['recall']:.4f} |")
    report.append(f"| Evaluation Time | {metrics['eval_time']} |")
    
    report.append("\n## Per-class AP\n")
    report.append("| Class | AP@0.5 | AP@0.5:0.95 |")
    report.append("|-------|--------|-------------|")
    
    sorted_classes = sorted(metrics['per_class'].items(), 
                           key=lambda x: x[1]['AP50'], reverse=True)
    for class_name, class_ap in sorted_classes:
        report.append(f"| {class_name} | {class_ap['AP50']:.4f} | {class_ap['AP50-95']:.4f} |")
    
    # 写入文件
    with open(output_path, 'w') as f:
        f.write('\n'.join(report))
    
    print(f"\nReport saved to: {output_path}")


def compare_models(model_paths: List[str], data_config: str, output_dir: str):
    """
    比较多个模型的性能
    
    Args:
        model_paths: 模型路径列表
        data_config: 数据集配置
        output_dir: 输出目录
    """
    results = []
    
    for model_path in model_paths:
        print(f"\nEvaluating: {model_path}")
        model = YOLO(model_path)
        
        val_results = model.val(data=data_config, verbose=False)
        
        results.append({
            'model': Path(model_path).name,
            'mAP50': float(val_results.box.map50),
            'mAP50-95': float(val_results.box.map),
            'precision': float(val_results.box.mp),
            'recall': float(val_results.box.mr),
        })
    
    # 创建比较表
    df = pd.DataFrame(results)
    
    print("\n" + "=" * 60)
    print("Model Comparison Results")
    print("=" * 60)
    print(df.to_string(index=False))
    
    # 保存结果
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    csv_path = output_path / 'model_comparison.csv'
    df.to_csv(csv_path, index=False, float_format='%.4f')
    print(f"\nComparison saved to: {csv_path}")
    
    return df


def main():
    """主函数"""
    args = parse_args()
    
    # 检查数据集配置
    if not os.path.exists(args.data):
        print(f"Error: Dataset config not found: {args.data}")
        return
    
    # 执行评估
    metrics = evaluate(args)
    
    # 生成报告
    output_dir = Path(args.project) / args.name
    report_path = output_dir / 'evaluation_report.md'
    generate_report(metrics, str(report_path))


if __name__ == '__main__':
    main()
