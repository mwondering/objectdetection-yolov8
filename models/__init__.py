"""
自定义 YOLOv8 模型模块
包含 Multi-Scale Deformable Attention 和 Deformable Cross-Attention
"""

from .deformable_attention import MSDeformAttn, DeformableCrossAttn
from .yolov8_enhanced import YOLOv8Enhanced

__all__ = ['MSDeformAttn', 'DeformableCrossAttn', 'YOLOv8Enhanced']
