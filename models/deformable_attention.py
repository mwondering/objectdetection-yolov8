"""
Deformable Attention Module Implementation
Contains Multi-Scale Deformable Attention and Deformable Cross-Attention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import xavier_uniform_, constant_


def _get_clones(module, N):
    return nn.ModuleList([module for _ in range(N)])


def _get_activation_fn(activation):
    """Return activation function"""
    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        return F.gelu
    elif activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu/glu, not {activation}")


class MSDeformAttn(nn.Module):
    """
    Multi-Scale Deformable Attention Module
    
    Implements MSDeformAttn as described in the paper, used for multi-scale feature fusion in the neck section
    """
    def __init__(self, d_model=256, n_levels=3, n_heads=8, n_points=4):
        """
        Args:
            d_model: Feature dimension
            n_levels: Number of feature levels (P3, P4, P5)
            n_heads: Number of attention heads
            n_points: Number of sampling points per attention head
        """
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        
        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.n_points = n_points
        
        self.im2col_step = 64
        
        # Linear projection layers
        self.sampling_offsets = nn.Linear(d_model, n_heads * n_levels * n_points * 2)
        self.attention_weights = nn.Linear(d_model, n_heads * n_levels * n_points)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        """Initialize parameters"""
        constant_(self.sampling_offsets.weight.data, 0.)
        # Initialize offsets to be evenly distributed around reference points
        thetas = torch.arange(self.n_heads, dtype=torch.float32) * (2.0 * 3.141592653589793 / self.n_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init / grid_init.abs().max(-1, keepdim=True)[0]).view(
            self.n_heads, 1, 1, 2).repeat(1, self.n_levels, self.n_points, 1)
        for i in range(self.n_points):
            grid_init[:, :, i, :] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias = nn.Parameter(grid_init.view(-1))
        constant_(self.attention_weights.weight.data, 0.)
        constant_(self.attention_weights.bias.data, 0.)
        xavier_uniform_(self.value_proj.weight.data)
        constant_(self.value_proj.bias.data, 0.)
        xavier_uniform_(self.output_proj.weight.data)
        constant_(self.output_proj.bias.data, 0.)
    
    def forward(self, query, reference_points, input_flatten, input_spatial_shapes, input_level_start_index, input_padding_mask=None):
        """
        Args:
            query: (N, Length_q, C) Query features
            reference_points: (N, Length_q, n_levels, 2) Normalized reference point coordinates [0, 1]
            input_flatten: (N, Sum(Hi*Wi), C) Flattened multi-scale features
            input_spatial_shapes: (n_levels, 2) Spatial shape of each level [(H_i, W_i), ...]
            input_level_start_index: (n_levels,) Start index of each level in input_flatten
            input_padding_mask: (N, Sum(Hi*Wi)) Optional padding mask
        """
        N, Len_q, _ = query.shape
        N, Len_in, _ = input_flatten.shape
        
        assert (input_spatial_shapes[:, 0] * input_spatial_shapes[:, 1]).sum() == Len_in
        
        # Generate sampling offsets and attention weights
        value = self.value_proj(input_flatten)
        if input_padding_mask is not None:
            value = value.masked_fill(input_padding_mask[..., None], float(0))
        value = value.view(N, Len_in, self.n_heads, self.d_model // self.n_heads)
        
        sampling_offsets = self.sampling_offsets(query).view(N, Len_q, self.n_heads, self.n_levels, self.n_points, 2)
        attention_weights = self.attention_weights(query).view(N, Len_q, self.n_heads, self.n_levels * self.n_points)
        attention_weights = F.softmax(attention_weights, -1).view(N, Len_q, self.n_heads, self.n_levels, self.n_points)
        
        # Compute sampling locations
        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.stack([input_spatial_shapes[..., 1], input_spatial_shapes[..., 0]], -1)
            sampling_locations = reference_points[:, :, None, :, None, :] \
                + sampling_offsets / offset_normalizer[None, None, None, :, None, :]
        else:
            raise ValueError(f"Last dim of reference_points must be 2, but get {reference_points.shape[-1]}")
        
        # Bilinear interpolation sampling
        output = self._ms_deform_attn_core(value, input_spatial_shapes, sampling_locations, attention_weights)
        
        output = self.output_proj(output)
        return output
    
    def _ms_deform_attn_core(self, value, value_spatial_shapes, sampling_locations, attention_weights):
        """Core deformable attention computation"""
        N, Len_in, M, D = value.shape
        N, Lq, M, L, P, _ = sampling_locations.shape
        
        # Group value by level
        value_list = value.split([H_ * W_ for H_, W_ in value_spatial_shapes], dim=1)
        sampling_grids = 2 * sampling_locations - 1  # Normalize to [-1, 1]
        sampling_value_list = []
        
        for lid, (H_, W_) in enumerate(value_spatial_shapes):
            # value_l: [N, H_*W_, M, D]
            value_l = value_list[lid]
            # Reshape to [N*M, D, H_, W_]
            value_l = value_l.permute(0, 2, 3, 1).reshape(N * M, D, H_, W_)
            
            # sampling_grid_l: [N, Lq, M, P, 2] -> [N*M*Lq, P, 2]
            sampling_grid_l = sampling_grids[:, :, :, lid].reshape(N * Lq * M, P, 2)
            
            # sampling_value_l: [N*M*Lq, D, P]
            sampling_value_l = F.grid_sample(
                value_l.unsqueeze(0).expand(N * Lq, -1, -1, -1).contiguous().view(N * Lq * M, D, H_, W_),
                sampling_grid_l,
                mode='bilinear', padding_mode='zeros', align_corners=False)
            
            # Reshape to [N, Lq, M, P, D]
            sampling_value_l = sampling_value_l.view(N, Lq, M, P, D)
            sampling_value_list.append(sampling_value_l)
        
        # Stack all levels: [N, Lq, M, L, P, D]
        sampling_value = torch.stack(sampling_value_list, dim=3)
        
        # Apply attention weights: [N, Lq, M, L, P]
        attention_weights = attention_weights.unsqueeze(-1)  # [N, Lq, M, L, P, 1]
        
        # Weighted sum: [N, Lq, M, D]
        output = (sampling_value * attention_weights).sum(dim=[3, 4])  # sum over L and P
        
        # Reshape: [N, Lq, M*D]
        output = output.reshape(N, Lq, M * D)
        
        return output


class DeformableCrossAttn(nn.Module):
    """
    Deformable Cross-Attention Module
    
    Used before the detection head to enhance contextual information in high-confidence regions
    """
    def __init__(self, d_model=256, n_heads=8, n_points=4):
        """
        Args:
            d_model: Feature dimension
            n_heads: Number of attention heads
            n_points: Number of sampling points per attention head
        """
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_points = n_points
        
        # Linear projection layers
        self.sampling_offsets = nn.Linear(d_model, n_heads * n_points * 2)
        self.attention_weights = nn.Linear(d_model, n_heads * n_points)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        """Initialize parameters"""
        constant_(self.sampling_offsets.weight.data, 0.)
        # Initialize offsets
        thetas = torch.arange(self.n_heads, dtype=torch.float32) * (2.0 * 3.141592653589793 / self.n_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init / grid_init.abs().max(-1, keepdim=True)[0]).view(
            self.n_heads, 1, 2).repeat(1, self.n_points, 1)
        for i in range(self.n_points):
            grid_init[:, i, :] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias = nn.Parameter(grid_init.view(-1))
        constant_(self.attention_weights.weight.data, 0.)
        constant_(self.attention_weights.bias.data, 0.)
        xavier_uniform_(self.value_proj.weight.data)
        constant_(self.value_proj.bias.data, 0.)
        xavier_uniform_(self.output_proj.weight.data)
        constant_(self.output_proj.bias.data, 0.)
    
    def forward(self, query, reference_points, value, value_spatial_shape, padding_mask=None):
        """
        Args:
            query: (N, Length_q, C) Query features (high-confidence regions)
            reference_points: (N, Length_q, 2) Normalized reference point coordinates [0, 1]
            value: (N, H*W, C) Feature map
            value_spatial_shape: (H, W) Spatial shape of the feature map
            padding_mask: (N, H*W) Optional padding mask
        """
        N, Len_q, _ = query.shape
        N, Len_in, _ = value.shape
        H, W = value_spatial_shape
        assert Len_in == H * W
        
        # Generate sampling offsets and attention weights
        value = self.value_proj(value)
        if padding_mask is not None:
            value = value.masked_fill(padding_mask[..., None], float(0))
        value = value.view(N, Len_in, self.n_heads, self.d_model // self.n_heads)
        
        sampling_offsets = self.sampling_offsets(query).view(N, Len_q, self.n_heads, self.n_points, 2)
        attention_weights = self.attention_weights(query).view(N, Len_q, self.n_heads, self.n_points)
        attention_weights = F.softmax(attention_weights, -1)
        
        # Compute sampling locations (normalized to feature map size)
        offset_normalizer = torch.tensor([W, H], dtype=torch.float32, device=query.device)
        sampling_locations = reference_points[:, :, None, None, :] \
            + sampling_offsets / offset_normalizer[None, None, None, None, :]
        
        # Reshape value to spatial format
        value = value.view(N, H, W, self.n_heads, self.d_model // self.n_heads)
        value = value.permute(0, 3, 4, 1, 2).contiguous()  # (N, n_heads, D, H, W)
        
        # Normalize sampling locations to [-1, 1] for grid_sample
        sampling_grids = 2 * sampling_locations - 1  # (N, Len_q, n_heads, n_points, 2)
        
        # Batch sampling
        # Reshape to [N*Len_q*n_heads, n_points, 2]
        sampling_grids_flat = sampling_grids.view(N * Len_q * self.n_heads, self.n_points, 2)
        
        # Expand value to match query number
        # value: (N, n_heads, D, H, W) -> (N*Len_q, n_heads, D, H, W) -> (N*Len_q*n_heads, D, H, W)
        value_expanded = value.unsqueeze(1).expand(-1, Len_q, -1, -1, -1, -1).contiguous()
        value_expanded = value_expanded.view(N * Len_q * self.n_heads, self.d_model // self.n_heads, H, W)
        
        # Sample
        sampled = F.grid_sample(
            value_expanded, sampling_grids_flat,
            mode='bilinear', padding_mode='zeros', align_corners=False)  # (N*Len_q*n_heads, D, n_points)
        
        # Apply attention weights
        # attention_weights: (N, Len_q, n_heads, n_points)
        attn_flat = attention_weights.view(N * Len_q * self.n_heads, self.n_points, 1)
        weighted = (sampled * attn_flat).sum(dim=2)  # (N*Len_q*n_heads, D)
        
        # Reshape back to original shape
        output = weighted.view(N, Len_q, self.n_heads, self.d_model // self.n_heads)
        output = output.permute(0, 2, 1, 3).contiguous().view(N, Len_q, self.d_model)
        
        output = self.output_proj(output)
        return output
