## 4. Method

To enhance the performance of YOLOv8—particularly in handling multi-scale features, small objects, and complex scenes—we propose a novel attention-augmented architecture inspired by sparse, adaptive sampling mechanisms. Our design integrates learnable, content-aware feature aggregation into the YOLOv8 pipeline while preserving its real-time inference capability. The core modifications are applied to the neck and detection head modules.

### 4.1. Neck Enhancement with Multi-Scale Deformable Attention

The standard YOLOv8 neck employs a Path Aggregation Network with Feature Pyramid Network (PAN-FPN) structure for multi-scale feature fusion. To improve cross-scale alignment and reduce reliance on fixed interpolation paths, we replace selected convolutional and up/down-sampling operations with lightweight **Multi-Scale Deformable Attention (MSDeformAttn)** blocks. Specifically, an MSDeformAttn module is inserted immediately after each feature concatenation in both the upsampling and downsampling pathways.

Given multi-scale feature maps $\{x_l\}_{l=1}^L$ extracted from the backbone (e.g., CSPDarknet), where $x_l \in \mathbb{R}^{C \times H_l \times W_l}$ and $L = 3$ (corresponding to P3, P4, P5 levels), the MSDeformAttn output for a query feature $z_q$ at normalized reference point $\hat{p}_q \in [0, 1]^2$ is defined as:

$$
\text{MSDeformAttn}(z_q, \hat{p}_q, \{x_l\}_{l=1}^L) = 
\sum_{m=1}^{M} W_m \left[ \sum_{l=1}^{L} \sum_{k=1}^{K} A_{mlqk} \cdot W'_m x_l(\phi_l(\hat{p}_q) + \Delta p_{mlqk}) \right],
$$

where:
- $m$ indexes the attention head ($M = 8$),
- $l$ the feature level,
- $k$ the sampling point ($K = 4$).

The attention weights $A_{mlqk}$ are normalized, and the offsets $\Delta p_{mlqk}$ are dynamically predicted from $z_q$. The function $\phi_l(\cdot)$ rescales the normalized coordinates to the spatial resolution of level $l$, and bilinear interpolation handles non-integer positions.

This design enables automatic, content-driven feature fusion across scales without hand-crafted routing. It particularly benefits small object detection by adaptively focusing on informative regions in high-resolution feature maps, while mitigating the information loss commonly introduced by fixed bilinear upsampling. To maintain efficiency, we deploy MSDeformAttn only at critical fusion junctions, resulting in a modest computational overhead (approximately 5–10% increase in FLOPs).

### 4.2. Deformable Cross-Attention Before the Detection Head

To enrich local predictions with contextual cues beyond fixed receptive fields, we introduce a lightweight **deformable cross-attention** module directly before the decoupled detection head. This module treats spatial grid points in the fused neck features as queries and selectively gathers information from relevant regions across the feature map.

Let $F_{\text{neck}} \in \mathbb{R}^{C \times H \times W}$ denote the enhanced neck output. For each query position $q$ with feature $z_q$ and reference location $p_q$ (e.g., the center of a grid cell), the refined feature is computed as:

$$
\text{DeformCrossAttn}(z_q, p_q, F_{\text{neck}}) = 
\sum_{m=1}^{M} W_m \left[ \sum_{k=1}^{K} A_{mqk} \cdot W'_m F_{\text{neck}}(p_q + \Delta p_{mqk}) \right],
$$

where both the sampling offsets $\Delta p_{mqk}$ and attention weights $A_{mqk}$ are generated from $z_q$ via small linear projections. The resulting refined features $F_{\text{refined}}$ are then fed into the detection head.

Since YOLOv8 performs dense prediction over all spatial locations, applying this module globally would be computationally prohibitive. Instead, we restrict it to **high-confidence regions**—specifically, the top-$k$ grid points per scale (with $k = 64$)—based on preliminary classification scores. This selective application significantly improves localization robustness in crowded or partially occluded scenes, as each prediction can attend to semantically relevant, non-local context.

### 4.3. Reference Point-Based Bounding Box Regression

We reformulate the bounding box regression task to operate on relative offsets from a well-defined spatial anchor—the center of the corresponding grid cell, denoted $p_{\text{ref}}$. Instead of regressing absolute box coordinates $(c_x, c_y, w, h)$, the model predicts normalized offsets:

$$
\hat{b} = p_{\text{ref}} + \Delta b,
$$

where $\Delta b = (\Delta c_x, \Delta c_y, \Delta w, \Delta h)$ are outputs of the regression branch. This parameterization simplifies optimization by reducing the dynamic range of regression targets, leading to more stable gradients during training. Moreover, it provides a natural geometric foundation for the deformable sampling mechanisms used in both the neck and head modules.

The overall training objective remains a weighted combination of three components:

$$
\mathcal{L}_{\text{total}} = \lambda_1 \mathcal{L}_{\text{box}} + \lambda_2 \mathcal{L}_{\text{cls}} + \lambda_3 \mathcal{L}_{\text{dfl}},
$$

where $\mathcal{L}_{\text{box}}$ is now computed on the relative offsets $\Delta b$, and the loss weights are set to $\lambda_1 = 7.5$, $\lambda_2 = 0.5$, $\lambda_3 = 1.5$.

### 4.4. Training Strategy

We adopt a **two-stage progressive training scheme** to ensure stable convergence. The backbone is initialized with COCO-pretrained weights.

- **Stage 1 (20 epochs):** The backbone is frozen, and only the modified neck and detection head are trained on the target dataset.
- **Stage 2 (50 epochs):** End-to-end fine-tuning with a reduced learning rate of $10^{-4}$, using cosine annealing scheduling and SGD with momentum 0.937.

Standard data augmentation techniques—including Mosaic, MixUp, and random affine transformations—are employed to improve generalization.

