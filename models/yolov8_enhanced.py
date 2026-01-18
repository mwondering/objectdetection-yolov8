"""
Enhanced YOLOv8 Model
Integrates Multi-Scale Deformable Attention and Deformable Cross-Attention
"""

import torch
import torch.nn as nn
from typing import List, Tuple, Optional
from ultralytics.nn.modules import Conv, C2f, SPPF, Detect
from ultralytics.utils.torch_utils import fuse_conv_and_bn

from .deformable_attention import MSDeformAttn, DeformableCrossAttn


class MSDeformAttnBlock(nn.Module):
    """Wrapper module for MSDeformAttn, used for integration into YOLOv8 neck"""
    def __init__(self, c1, c2, n_levels=3, n_heads=8, n_points=4):
        super().__init__()
        self.d_model = c1
        self.ms_deform_attn = MSDeformAttn(
            d_model=c1, 
            n_levels=n_levels, 
            n_heads=n_heads, 
            n_points=n_points
        )
        self.norm = nn.LayerNorm(c1)
        
    def forward(self, features: List[torch.Tensor], reference_points: Optional[torch.Tensor] = None):
        """
        Args:
            features: List of feature maps [P3, P4, P5], each of shape (N, C, H, W)
            reference_points: Optional reference points, shape (N, H*W, n_levels, 2)
        """
        N = features[0].shape[0]
        n_levels = len(features)
        
        # Flatten features and prepare inputs
        input_flatten = []
        input_spatial_shapes = []
        for feat in features:
            N, C, H, W = feat.shape
            input_flatten.append(feat.flatten(2).transpose(1, 2))  # (N, H*W, C)
            input_spatial_shapes.append((H, W))
        
        input_flatten = torch.cat(input_flatten, dim=1)  # (N, Sum(Hi*Wi), C)
        input_spatial_shapes = torch.tensor(input_spatial_shapes, dtype=torch.long, device=features[0].device)
        input_level_start_index = torch.cat([torch.tensor([0], device=features[0].device),
                                           torch.cumsum(input_spatial_shapes.prod(dim=1), dim=0)[:-1]])
        
        # Generate query features (use P4 as query)
        if len(features) >= 2:
            query_feat = features[1]  # P4
        else:
            query_feat = features[0]
        
        N, C, H_q, W_q = query_feat.shape
        query = query_feat.flatten(2).transpose(1, 2)  # (N, H_q*W_q, C)
        
        # Generate reference points (if not provided)
        if reference_points is None:
            y_coords, x_coords = torch.meshgrid(
                torch.arange(H_q, dtype=torch.float32, device=query_feat.device),
                torch.arange(W_q, dtype=torch.float32, device=query_feat.device),
                indexing='ij'
            )
            ref_points = torch.stack([x_coords / (W_q - 1), y_coords / (H_q - 1)], dim=-1)  # (H_q, W_q, 2)
            ref_points = ref_points.flatten(0, 1).unsqueeze(0).repeat(N, 1, 1, 1)  # (N, H_q*W_q, n_levels, 2)
        else:
            ref_points = reference_points
        
        # Apply MSDeformAttn
        output = self.ms_deform_attn(
            query, ref_points, input_flatten, 
            input_spatial_shapes, input_level_start_index
        )
        
        # Reshape output
        output = output.transpose(1, 2).view(N, C, H_q, W_q)
        output = self.norm(output.transpose(1, 3)).transpose(1, 3)
        
        return output


class DeformableCrossAttnBlock(nn.Module):
    """Wrapper module for DeformableCrossAttn, used before detection head"""
    def __init__(self, c1, n_heads=8, n_points=4, top_k=64):
        super().__init__()
        self.d_model = c1
        self.top_k = top_k
        self.deform_cross_attn = DeformableCrossAttn(
            d_model=c1,
            n_heads=n_heads,
            n_points=n_points
        )
        self.norm = nn.LayerNorm(c1)
        
    def forward(self, features: torch.Tensor, cls_scores: torch.Tensor):
        """
        Args:
            features: (N, C, H, W) Feature map
            cls_scores: (N, num_classes, H, W) Preliminary classification scores
        """
        N, C, H, W = features.shape
        
        # Select top-k high-confidence regions
        # cls_scores: (N, num_classes, H, W) -> (N, H, W)
        max_scores = cls_scores.max(dim=1)[0]  # (N, H, W)
        max_scores_flat = max_scores.flatten(1)  # (N, H*W)
        
        # Get top-k indices
        _, topk_indices = torch.topk(max_scores_flat, k=min(self.top_k, H*W), dim=1)  # (N, k)
        
        # Extract query features
        features_flat = features.flatten(2).transpose(1, 2)  # (N, H*W, C)
        query = features_flat.gather(1, topk_indices.unsqueeze(-1).expand(-1, -1, C))  # (N, k, C)
        
        # Generate reference points
        y_coords, x_coords = torch.meshgrid(
            torch.arange(H, dtype=torch.float32, device=features.device),
            torch.arange(W, dtype=torch.float32, device=features.device),
            indexing='ij'
        )
        ref_points = torch.stack([x_coords / (W - 1), y_coords / (H - 1)], dim=-1)  # (H, W, 2)
        ref_points_flat = ref_points.flatten(0, 1).unsqueeze(0).repeat(N, 1, 1)  # (N, H*W, 2)
        ref_points_query = ref_points_flat.gather(1, topk_indices.unsqueeze(-1).expand(-1, -1, 2))  # (N, k, 2)
        
        # Apply DeformableCrossAttn
        output = self.deform_cross_attn(
            query, ref_points_query, features_flat,
            (H, W)
        )
        
        # Put output back to original positions
        refined_features_flat = features_flat.clone()
        refined_features_flat.scatter_(1, topk_indices.unsqueeze(-1).expand(-1, -1, C), output)
        
        # Reshape
        refined_features = refined_features_flat.transpose(1, 2).view(N, C, H, W)
        refined_features = self.norm(refined_features.transpose(1, 3)).transpose(1, 3)
        
        return refined_features


class ReferencePointDetect(Detect):
    """
    Reference point-based detection head
    Modifies bounding box regression to use relative offsets from grid cell centers
    """
    def __init__(self, nc=80, ch=(), inplace=True):
        super().__init__(nc, ch, inplace)
        # Keep original structure, but modify regression in forward
        
    def forward(self, x):
        """Forward pass using reference point-based regression"""
        # Get classification and regression outputs
        p = self.proto(x[0]) if self.proto is not None else None  # If segmentation head exists
        
        # Process outputs at each scale
        outputs = []
        for i in range(self.nl):
            cls_output = self.cv2[i](x[i])  # Classification output
            reg_output = self.cv3[i](x[i])  # Regression output
            
            # Get feature map dimensions
            bs, _, ny, nx = cls_output.shape
            
            # Generate reference points (grid centers)
            y_coords, x_coords = torch.meshgrid(
                torch.arange(ny, dtype=torch.float32, device=cls_output.device),
                torch.arange(nx, dtype=torch.float32, device=cls_output.device),
                indexing='ij'
            )
            # Reference points are grid centers, normalized to [0, 1]
            ref_y = (y_coords + 0.5) / ny
            ref_x = (x_coords + 0.5) / nx
            
            # Treat regression output as offsets relative to reference points
            # reg_output: (bs, 4, ny, nx) -> (bs, ny, nx, 4)
            reg = reg_output.permute(0, 2, 3, 1)  # (bs, ny, nx, 4)
            
            # Decode: reference point + offset
            # Assume first two channels of reg are center offsets, last two are width/height
            cx_offset = torch.sigmoid(reg[..., 0]) - 0.5  # Normalized to [-0.5, 0.5]
            cy_offset = torch.sigmoid(reg[..., 1]) - 0.5
            w_offset = reg[..., 2]  # Width/height offset
            h_offset = reg[..., 3]
            
            # Compute absolute coordinates
            cx = ref_x + cx_offset / nx
            cy = ref_y + cy_offset / ny
            w = torch.exp(w_offset)  # Use exp to ensure positive values
            h = torch.exp(h_offset)
            
            # Reshape back to (bs, 4, ny, nx)
            reg_decoded = torch.stack([cx, cy, w, h], dim=-1).permute(0, 3, 1, 2)
            
            # Concatenate classification and regression
            output = torch.cat([cls_output, reg_decoded], dim=1)
            outputs.append(output)
        
        return outputs if self.training else (torch.cat([x.view(x[0].shape[0], self.no, -1) for x in outputs], 2), p)


def create_enhanced_yolov8_model(model_path: str, num_classes: int = 20):

    from ultralytics import YOLO

    model = YOLO(model_path)

    cfg = model.model.yaml if hasattr(model.model, 'yaml') else None

    
    return model
