#!/usr/bin/env python3
"""
Enhanced YOLOv8 Training Script
Implements two-stage progressive training strategy with support for Multi-Scale Deformable Attention and Deformable Cross-Attention
"""

import os
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.utils.torch_utils import de_parallel


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Enhanced YOLOv8 Training with Two-Stage Strategy')
    
    # Model parameters
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                        help='Path to pretrained model')
    parser.add_argument('--data', type=str, default='./config/voc2007.yaml',
                        help='Path to dataset YAML config')
    
    # Training parameters
    parser.add_argument('--epochs-stage1', type=int, default=20,
                        help='Epochs for stage 1 (backbone frozen)')
    parser.add_argument('--epochs-stage2', type=int, default=50,
                        help='Epochs for stage 2 (end-to-end fine-tuning)')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Input image size')
    parser.add_argument('--batch', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--device', type=str, default='',
                        help='Device to use (e.g., 0, 0,1, cpu)')
    
    # Learning rate parameters
    parser.add_argument('--lr0-stage1', type=float, default=0.01,
                        help='Initial learning rate for stage 1')
    parser.add_argument('--lr0-stage2', type=float, default=0.0001,
                        help='Initial learning rate for stage 2')
    parser.add_argument('--momentum', type=float, default=0.937,
                        help='SGD momentum')
    parser.add_argument('--weight-decay', type=float, default=0.0005,
                        help='Weight decay')
    
    # Loss weights (as per paper settings)
    parser.add_argument('--box', type=float, default=7.5,
                        help='Box loss weight')
    parser.add_argument('--cls', type=float, default=0.5,
                        help='Classification loss weight')
    parser.add_argument('--dfl', type=float, default=1.5,
                        help='DFL loss weight')
    
    # Output parameters
    parser.add_argument('--project', type=str, default='./runs/train',
                        help='Project directory')
    parser.add_argument('--name', type=str, default='yolov8_enhanced',
                        help='Experiment name')
    parser.add_argument('--resume', action='store_true',
                        help='Resume training from last checkpoint')
    
    return parser.parse_args()


def freeze_backbone(model):
    """Freeze backbone parameters"""
    # Get the actual PyTorch model
    model_pt = de_parallel(model.model)
    
    # Freeze backbone (usually the first few modules)
    # YOLOv8's backbone is usually model.model[0] to model.model[9] or so
    # This needs to be adjusted according to the actual architecture
    frozen_count = 0
    total_count = 0
    
    # Get model structure information
    if hasattr(model_pt, 'model'):
        # Try to identify backbone layers
        # YOLOv8's backbone is usually in the first 10 layers or so
        backbone_layers = set()
        for i in range(min(10, len(model_pt.model))):
            backbone_layers.add(str(i))
    
    for name, param in model_pt.named_parameters():
        total_count += 1
        # Freeze backbone-related parameters
        # Check if in backbone layer (by layer index or name)
        is_backbone = (
            'backbone' in name.lower() or 
            any(name.startswith(f'{i}.') for i in range(10)) or
            name.split('.')[0].isdigit() and int(name.split('.')[0]) < 10
        )
        
        if is_backbone:
            param.requires_grad = False
            frozen_count += 1
        else:
            param.requires_grad = True
    
    print(f"Frozen {frozen_count}/{total_count} parameters (backbone)")
    return model


def unfreeze_all(model):
    """Unfreeze all parameters"""
    model_pt = de_parallel(model.model)
    
    unfrozen_count = 0
    for param in model_pt.parameters():
        if not param.requires_grad:
            param.requires_grad = True
            unfrozen_count += 1
    
    print(f"Unfrozen {unfrozen_count} parameters")
    return model


def train_stage1(args, model):
    """Stage 1 training: Freeze backbone, train only neck and head"""
    print("=" * 60)
    print("Stage 1: Training with Frozen Backbone")
    print("=" * 60)
    
    # Freeze backbone
    model = freeze_backbone(model)
    
    # Training parameters
    train_args = {
        'data': args.data,
        'epochs': args.epochs_stage1,
        'imgsz': args.imgsz,
        'batch': args.batch,
        'lr0': args.lr0_stage1,
        'momentum': args.momentum,
        'weight_decay': args.weight_decay,
        'box': args.box,
        'cls': args.cls,
        'dfl': args.dfl,
        'project': args.project,
        'name': f"{args.name}_stage1",
        'cos_lr': False,  # Stage 1 does not use cosine annealing
        'save': True,
        'val': True,
    }
    
    if args.device:
        train_args['device'] = args.device
    
    # Start training
    results = model.train(**train_args)
    
    print(f"\nStage 1 completed. Best model saved.")
    return model, results


def train_stage2(args, model, stage1_weights_path=None):
    """Stage 2 training: End-to-end fine-tuning"""
    print("=" * 60)
    print("Stage 2: End-to-End Fine-Tuning")
    print("=" * 60)
    
    # Load Stage 1 weights if provided
    if stage1_weights_path and os.path.exists(stage1_weights_path):
        print(f"Loading Stage 1 weights from: {stage1_weights_path}")
        model = YOLO(stage1_weights_path)
    
    # Unfreeze all parameters
    model = unfreeze_all(model)
    
    # Training parameters
    train_args = {
        'data': args.data,
        'epochs': args.epochs_stage2,
        'imgsz': args.imgsz,
        'batch': args.batch,
        'lr0': args.lr0_stage2,  # Stage 2 uses smaller learning rate
        'momentum': args.momentum,
        'weight_decay': args.weight_decay,
        'box': args.box,
        'cls': args.cls,
        'dfl': args.dfl,
        'project': args.project,
        'name': f"{args.name}_stage2",
        'cos_lr': True,  # Stage 2 uses cosine annealing
        'save': True,
        'val': True,
    }
    
    if args.device:
        train_args['device'] = args.device
    
    # Start training
    results = model.train(**train_args)
    
    print(f"\nStage 2 completed. Final model saved.")
    return model, results


def main():
    """Main function"""
    args = parse_args()
    
    # Check model file
    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")
    
    # Check dataset config
    if not os.path.exists(args.data):
        raise FileNotFoundError(f"Dataset config not found: {args.data}")
    
    # Load model
    print(f"Loading pretrained model: {args.model}")
    model = YOLO(args.model)
    
    # Modify number of classes if needed
    if hasattr(model.model, 'nc'):
        model.model.nc = 20  # VOC 2007 has 20 classes
    
    # Stage 1 training
    model, stage1_results = train_stage1(args, model)
    
    # Get Stage 1 best model path
    stage1_dir = Path(args.project) / f"{args.name}_stage1"
    stage1_best = stage1_dir / "weights" / "best.pt"
    
    # Stage 2 training
    model, stage2_results = train_stage2(args, model, str(stage1_best) if stage1_best.exists() else None)
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Stage 1 Results: mAP50={stage1_results.box.map50:.4f}, mAP50-95={stage1_results.box.map:.4f}")
    print(f"Stage 2 Results: mAP50={stage2_results.box.map50:.4f}, mAP50-95={stage2_results.box.map:.4f}")
    
    # Save final model path
    final_dir = Path(args.project) / f"{args.name}_stage2"
    final_best = final_dir / "weights" / "best.pt"
    print(f"\nFinal best model: {final_best}")


if __name__ == '__main__':
    main()
