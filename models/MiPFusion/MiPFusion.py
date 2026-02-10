import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ========= 1. Sobel Edge Extractor =========
class SobelEdgeExtractor(nn.Module):
    def __init__(self, channels):
        super().__init__()
        kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        kernel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('kernel_x', kernel_x.repeat(channels, 1, 1, 1))
        self.register_buffer('kernel_y', kernel_y.repeat(channels, 1, 1, 1))

    def forward(self, x):
        grad_x = F.conv2d(x, self.kernel_x, padding=1, groups=x.shape[1])
        grad_y = F.conv2d(x, self.kernel_y, padding=1, groups=x.shape[1])
        return torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)


# ========= 2. Multi-Scale Proxy Generator =========
class ProxyScaleGenerator(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.local_streams = nn.ModuleList([
            nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.ReLU(inplace=True)),
            nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.ReLU(inplace=True)),
            nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.ReLU(inplace=True))
        ])
        self.global_streams = nn.ModuleList([
            nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.ReLU(inplace=True)),
            nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.ReLU(inplace=True)),
            nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.ReLU(inplace=True))
        ])
        self.downsample = nn.AvgPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

    def forward(self, lr_hsi_feat, hr_msi_feat):
        # Local stream (bottom-up): LRHSI → high-res features
        f_local = [lr_hsi_feat]
        for i in range(3):
            f_local.append(self.local_streams[i](self.downsample(f_local[-1])))

        # Global stream (top-down): HRMSI → multi-scale proxies
        f_global = [self.upsample(hr_msi_feat)]
        for i in range(2, -1, -1):
            fused = f_global[-1] + f_local[i + 1]  # Cross-scale fusion
            f_global.append(self.global_streams[i](self.upsample(fused)))

        # Return multi-scale pairs (local, global-proxy)
        return [(f_local[i], f_global[3 - i]) for i in range(4)]


# ========= 3. MiPSEF: Mixed Proxy-Scale Expert Fusion =========
class MiPSEF(nn.Module):
    def __init__(self, dim=64, num_experts=4, top_k=2):
        super().__init__()
        self.top_k = top_k
        self.experts_local = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
                nn.Conv2d(dim, dim, 1),
                nn.GELU()
            ) for _ in range(num_experts)
        ])
        self.experts_global = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dim, dim, 5, padding=2, groups=dim),
                nn.Conv2d(dim, dim, 1),
                nn.GELU()
            ) for _ in range(num_experts)
        ])
        self.gate_local = nn.Linear(dim, num_experts)
        self.gate_global = nn.Linear(dim, num_experts)
        self.fuse_conv = nn.Conv2d(dim * 2, dim, 1)

    def forward(self, f_local, f_global, prev_feat=None):
        # Stage 1: Global-Local Balanced Experts
        B, C, H, W = f_local.shape
        gate_input = F.adaptive_avg_pool2d(f_local + f_global, 1).view(B, C)

        # Local expert routing
        logits_local = self.gate_local(gate_input)
        weights_local = torch.softmax(logits_local, dim=-1)
        topk_local = torch.topk(weights_local, self.top_k, dim=-1)
        mask_local = torch.zeros_like(weights_local).scatter_(-1, topk_local.indices, 1.0)
        weights_local = weights_local * mask_local

        # Global expert routing
        logits_global = self.gate_global(gate_input)
        weights_global = torch.softmax(logits_global, dim=-1)
        topk_global = torch.topk(weights_global, self.top_k, dim=-1)
        mask_global = torch.zeros_like(weights_global).scatter_(-1, topk_global.indices, 1.0)
        weights_global = weights_global * mask_global

        # Expert fusion
        fused_local = sum(w * expert(f_local) for w, expert in zip(weights_local.unbind(-1), self.experts_local))
        fused_global = sum(w * expert(f_global) for w, expert in zip(weights_global.unbind(-1), self.experts_global))

        # Stage 2: Spatial-Spectral Refinement (if prev_feat available)
        if prev_feat is not None:
            fused = torch.cat([fused_local, fused_global], dim=1)
            fused = self.fuse_conv(fused) + prev_feat
        else:
            fused = self.fuse_conv(torch.cat([fused_local, fused_global], dim=1))

        return fused


# ========= 4. EG-SpaMoE: Edge-Guided Spatial MoE =========
class EG_SpaMoE(nn.Module):
    def __init__(self, dim=64, num_experts=4, top_k=2):
        super().__init__()
        self.top_k = top_k
        self.edge_extractor = SobelEdgeExtractor(dim)
        self.edge_conv = nn.Conv2d(1, dim, 7, padding=3, groups=1)  # Edge modulation

        # Spatial experts (texture recovery)
        self.spatial_experts = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
                nn.Conv2d(dim, dim, 1),
                nn.GELU()
            ) for _ in range(num_experts // 2)
        ])
        # Spectral experts (fidelity preservation)
        self.spectral_experts = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dim, dim, 5, padding=2, groups=dim),
                nn.Conv2d(dim, dim, 1),
                nn.GELU()
            ) for _ in range(num_experts // 2)
        ])
        self.gate = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1),
            nn.GELU(),
            nn.Conv2d(dim, num_experts, 1)
        )

    def forward(self, f_spatial, f_spectral, edge_map=None):
        if edge_map is None:
            edge_map = self.edge_extractor(f_spatial)

        # Edge modulation
        edge_feat = self.edge_conv(edge_map.mean(dim=1, keepdim=True))
        f_spatial_mod = f_spatial * (1 + edge_feat)
        f_spectral_mod = f_spectral * (1 + edge_feat)

        # Gating with edge-aware features
        gate_input = torch.cat([f_spatial_mod, f_spectral_mod], dim=1)
        logits = self.gate(gate_input).mean(dim=[2, 3])  # Global pooling
        weights = torch.softmax(logits, dim=-1)

        # Top-k routing
        topk = torch.topk(weights, self.top_k, dim=-1)
        mask = torch.zeros_like(weights).scatter_(-1, topk.indices, 1.0)
        weights = weights * mask

        # Expert fusion (first half spatial, second half spectral)
        output = 0
        for i, w in enumerate(weights.unbind(-1)):
            if i < len(self.spatial_experts):
                output += w.view(-1, 1, 1, 1) * self.spatial_experts[i](f_spatial_mod)
            else:
                idx = i - len(self.spatial_experts)
                output += w.view(-1, 1, 1, 1) * self.spectral_experts[idx](f_spectral_mod)

        return output + f_spatial  # Residual connection


# ========= 5. HSSF-FFN: Hybrid Spatial-Spectral Fusion FFN =========
class HSSF_FFN(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.spatial_branch = nn.Sequential(
            nn.Conv2d(dim, dim, 7, padding=3, groups=dim),
            nn.Conv2d(dim, dim, 1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
            nn.Conv2d(dim, dim, 1)
        )
        self.spectral_branch = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1)
        )
        self.channel_shuffle = nn.Conv2d(dim * 2, dim, 1)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 4, dim, 1),
            nn.Sigmoid()
        )
        self.mask_ratio = 0.1  # 10% spatial masking during training

    def forward(self, x):
        # Spatial enhancement
        spatial_feat = self.spatial_branch(x)

        # Spectral refinement
        spectral_feat = self.spectral_branch(x)

        # Cross-domain fusion
        fused = torch.cat([spatial_feat, spectral_feat], dim=1)
        fused = self.channel_shuffle(fused)

        # Channel attention
        scale = self.se(fused)
        fused = fused * scale

        # Spatial masking (training only)
        if self.training and self.mask_ratio > 0:
            mask = torch.rand_like(fused[:, :1]) > self.mask_ratio
            fused = fused * mask.float() / (1 - self.mask_ratio)

        return fused + x  # Residual connection


# ========= 6. MiPFusion Main Architecture =========
class MiPFusion(nn.Module):
    def __init__(self, hsi_bands=128, msi_bands=4, scale_factor=4, dim=64):
        super().__init__()
        self.scale_factor = scale_factor

        # Input projection heads
        self.hsi_head = nn.Sequential(
            nn.Conv2d(hsi_bands, dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1)
        )
        self.msi_head = nn.Sequential(
            nn.Conv2d(msi_bands, dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1)
        )

        # Core components
        self.proxy_generator = ProxyScaleGenerator(dim)
        self.mipsef_blocks = nn.ModuleList([MiPSEF(dim) for _ in range(3)])
        self.eg_spamoe_blocks = nn.ModuleList([EG_SpaMoE(dim) for _ in range(3)])
        self.hssf_ffn_blocks = nn.ModuleList([HSSF_FFN(dim) for _ in range(3)])

        # Output reconstruction
        self.tail = nn.Sequential(
            nn.Conv2d(dim, dim * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim * 4, 3, padding=1),
            nn.PixelShuffle(2) if scale_factor == 4 else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, hsi_bands, 3, padding=1)
        )

        # Loss components (for training guidance)
        self.load_balance_weight = 0.025

    def forward(self, lr_hsi, hr_msi):
        # Input projection
        hsi_feat = self.hsi_head(lr_hsi)
        msi_feat = self.msi_head(hr_msi)

        # Generate multi-scale proxy representations
        proxy_pairs = self.proxy_generator(hsi_feat, msi_feat)

        # Initial feature fusion
        x = F.interpolate(hsi_feat, scale_factor=self.scale_factor, mode='bilinear', align_corners=False)
        x = x + msi_feat  # Initial guidance

        # Cascaded MiPSEF → EG-SpaMoE → HSSF-FFN stages
        prev_feat = None
        for i in range(3):
            # MiPSEF: Multi-scale proxy fusion
            f_local, f_global = proxy_pairs[i]
            f_local_up = F.interpolate(f_local, size=x.shape[2:], mode='bilinear', align_corners=False)
            f_global_up = F.interpolate(f_global, size=x.shape[2:], mode='bilinear', align_corners=False)
            x = self.mipsef_blocks[i](f_local_up, f_global_up, prev_feat)

            # EG-SpaMoE: Edge-guided spatial refinement
            edge_map = self.eg_spamoe_blocks[i].edge_extractor(x)
            x = self.eg_spamoe_blocks[i](x, x, edge_map)

            # HSSF-FFN: Spatial-spectral refinement
            x = self.hssf_ffn_blocks[i](x)
            prev_feat = x

        # Output reconstruction
        output = self.tail(x)
        return output

    def compute_load_balance_loss(self, router_logits_list):
        """Compute auxiliary load balancing loss for MoE routers"""
        loss = 0.0
        for logits in router_logits_list:
            # Expert utilization entropy maximization
            probs = torch.softmax(logits, dim=-1)
            avg_probs = probs.mean(dim=0)
            loss += (avg_probs * torch.log(avg_probs + 1e-8)).sum()
        return loss * self.load_balance_weight