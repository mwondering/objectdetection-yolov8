#!/usr/bin/env python3
"""
Usage Example: Demonstrates how to use enhanced YOLOv8 model components
"""

import torch
import torch.nn as nn
from models.deformable_attention import MSDeformAttn, DeformableCrossAttn


def example_ms_deform_attn():
    """Example: Using Multi-Scale Deformable Attention"""
    print("=" * 60)
    print("Example: Multi-Scale Deformable Attention")
    print("=" * 60)
    
    # Create module
    d_model = 256
    n_levels = 3
    n_heads = 8
    n_points = 4
    
    ms_deform_attn = MSDeformAttn(
        d_model=d_model,
        n_levels=n_levels,
        n_heads=n_heads,
        n_points=n_points
    )
    
    # Create simulated multi-scale features
    batch_size = 2
    features = [
        torch.randn(batch_size, d_model, 80, 80),   # P3
        torch.randn(batch_size, d_model, 40, 40),   # P4
        torch.randn(batch_size, d_model, 20, 20),   # P5
    ]
    
    # Prepare inputs
    N = batch_size
    input_flatten = []
    input_spatial_shapes = []
    for feat in features:
        N, C, H, W = feat.shape
        input_flatten.append(feat.flatten(2).transpose(1, 2))
        input_spatial_shapes.append((H, W))
    
    input_flatten = torch.cat(input_flatten, dim=1)
    input_spatial_shapes = torch.tensor(input_spatial_shapes, dtype=torch.long)
    input_level_start_index = torch.cat([
        torch.tensor([0]),
        torch.cumsum(input_spatial_shapes.prod(dim=1), dim=0)[:-1]
    ])
    
    # Use P4 as query
    query = features[1].flatten(2).transpose(1, 2)  # (N, 1600, 256)
    H_q, W_q = 40, 40
    
    # Generate reference points
    y_coords, x_coords = torch.meshgrid(
        torch.arange(H_q, dtype=torch.float32),
        torch.arange(W_q, dtype=torch.float32),
        indexing='ij'
    )
    ref_points = torch.stack([x_coords / (W_q - 1), y_coords / (H_q - 1)], dim=-1)
    ref_points = ref_points.flatten(0, 1).unsqueeze(0).repeat(N, 1, 1, 1)  # (N, 1600, 3, 2)
    
    # Forward pass
    output = ms_deform_attn(
        query, ref_points, input_flatten,
        input_spatial_shapes, input_level_start_index
    )
    
    print(f"Input query shape: {query.shape}")
    print(f"Output shape: {output.shape}")
    print(f"✓ MSDeformAttn forward pass successful!")


def example_deformable_cross_attn():
    """Example: Using Deformable Cross-Attention"""
    print("\n" + "=" * 60)
    print("Example: Deformable Cross-Attention")
    print("=" * 60)
    
    # Create module
    d_model = 256
    n_heads = 8
    n_points = 4
    top_k = 64
    
    deform_cross_attn = DeformableCrossAttn(
        d_model=d_model,
        n_heads=n_heads,
        n_points=n_points
    )
    
    # Create simulated inputs
    batch_size = 2
    H, W = 40, 40
    num_classes = 20
    
    # Feature map
    features = torch.randn(batch_size, d_model, H, W)
    
    # Preliminary classification scores (for selecting top-k)
    cls_scores = torch.randn(batch_size, num_classes, H, W)
    
    # Select top-k regions
    max_scores = cls_scores.max(dim=1)[0]  # (N, H, W)
    max_scores_flat = max_scores.flatten(1)  # (N, H*W)
    _, topk_indices = torch.topk(max_scores_flat, k=min(top_k, H*W), dim=1)
    
    # Extract query features
    features_flat = features.flatten(2).transpose(1, 2)  # (N, H*W, C)
    query = features_flat.gather(1, topk_indices.unsqueeze(-1).expand(-1, -1, d_model))
    
    # Generate reference points
    y_coords, x_coords = torch.meshgrid(
        torch.arange(H, dtype=torch.float32),
        torch.arange(W, dtype=torch.float32),
        indexing='ij'
    )
    ref_points = torch.stack([x_coords / (W - 1), y_coords / (H - 1)], dim=-1)
    ref_points_flat = ref_points.flatten(0, 1).unsqueeze(0).repeat(batch_size, 1, 1)
    ref_points_query = ref_points_flat.gather(1, topk_indices.unsqueeze(-1).expand(-1, -1, 2))
    
    # Forward pass
    output = deform_cross_attn(
        query, ref_points_query, features_flat,
        (H, W)
    )
    
    print(f"Input query shape: {query.shape}")
    print(f"Output shape: {output.shape}")
    print(f"✓ DeformableCrossAttn forward pass successful!")


def main():
    """Main function"""
    print("\n" + "=" * 60)
    print("Enhanced YOLOv8 Components - Usage Examples")
    print("=" * 60)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    try:
        example_ms_deform_attn()
        example_deformable_cross_attn()
        
        print("\n" + "=" * 60)
        print("All examples completed successfully!")
        print("=" * 60)
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
