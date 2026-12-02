import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class SunFadedShadingModule(nn.Module):
    """
    SunFaded: Image-Space Tile-Based Shading Scheme for Active Lighting.
    Reference: 'SunFaded: Illumination-Aware Gaussian Splatting for Dark Scenes
               with Camera-Mounted Active Lighting' (CVPR 2026, Chang et al.)

    Decouples active camera-mounted lighting from intrinsic scene albedo.
    Operates on rendered albedo and depth maps to predict a physically-grounded,
    spatially smooth illumination field and specular highlights.
    """
    def __init__(
        self,
        num_frames: int,
        embed_dim: int = 16,
        tile_size: int = 16,
        hidden_dim: int = 64,
        light_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        standoff_ref: float = 0.10, # 10 cm reference distance
    ):
        super().__init__()
        self.num_frames = num_frames
        self.embed_dim = embed_dim
        self.tile_size = tile_size
        self.standoff_ref = standoff_ref
        
        # Learnable / nominal active light position in camera frame
        self.light_pos = nn.Parameter(torch.tensor(light_offset, dtype=torch.float32))
        
        # Per-frame exposure & flashlight power latent embedding
        self.embeds = nn.Embedding(num_frames, embed_dim)
        nn.init.normal_(self.embeds.weight, std=0.01)
        
        # Input features per tile:
        # [norm_u, norm_v, radius, inv_depth, dist_atten, cone_angle, albedo_rgb (3)] = 9 dims + embed_dim
        in_dim = 9 + embed_dim
        
        # Lightweight convolutional tile shading network
        self.net = nn.Sequential(
            nn.Conv2d(in_dim, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(hidden_dim, 6, kernel_size=1) # 3 for diffuse shading S, 3 for specular highlight H
        )
        
        # Initialize output layer so initial shading is ~1.0 and specular highlight is ~0.0
        with torch.no_grad():
            nn.init.normal_(self.net[-1].weight, std=1e-3)
            # Initial bias: first 3 (diffuse S) to 0.5413 (so softplus(bias) ≈ 1.0)
            # last 3 (specular H) to -4.0 (so softplus(bias) ≈ 0.018 ~ 0)
            self.net[-1].bias[:3].fill_(0.5413)
            self.net[-1].bias[3:].fill_(-4.0)

    def forward(
        self,
        albedo: torch.Tensor,       # [B, H, W, 3] in [0, 1]
        depth: torch.Tensor,        # [B, H, W, 1] in meters
        Ks: torch.Tensor,           # [B, 3, 3] camera intrinsics
        embed_ids: Optional[torch.Tensor] = None, # [B] or floating-point [B, embed_dim]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            rendered_rgb: [B, H, W, 3] illuminated image
            shading_map:  [B, H, W, 3] diffuse shading field S
            specular_map: [B, H, W, 3] specular highlight field H
        """
        B, H, W, _ = albedo.shape
        device = albedo.device
        
        # 1. Compute pixel ray coordinates and physical active lighting features
        fx = Ks[:, 0, 0].view(B, 1, 1, 1)
        fy = Ks[:, 1, 1].view(B, 1, 1, 1)
        cx = Ks[:, 0, 2].view(B, 1, 1, 1)
        cy = Ks[:, 1, 2].view(B, 1, 1, 1)
        
        y_coords, x_coords = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32) + 0.5,
            torch.arange(W, device=device, dtype=torch.float32) + 0.5,
            indexing="ij"
        )
        x_grid = x_coords.unsqueeze(0).unsqueeze(-1).expand(B, -1, -1, 1) # [B, H, W, 1]
        y_grid = y_coords.unsqueeze(0).unsqueeze(-1).expand(B, -1, -1, 1) # [B, H, W, 1]
        
        norm_u = (x_grid - cx) / fx # tan(theta_x)
        norm_v = (y_grid - cy) / fy # tan(theta_y)
        ray_dir_norm = torch.sqrt(norm_u**2 + norm_v**2 + 1.0)
        
        # 3D coordinates in camera space: X_cam = D * [norm_u, norm_v, 1]
        depth_safe = torch.clamp(depth, min=1e-3, max=10.0)
        X_cam = norm_u * depth_safe
        Y_cam = norm_v * depth_safe
        Z_cam = depth_safe
        
        # Distance from camera-mounted light source
        lx, ly, lz = self.light_pos[0], self.light_pos[1], self.light_pos[2]
        dist_sq = (X_cam - lx)**2 + (Y_cam - ly)**2 + (Z_cam - lz)**2 + 1e-6
        dist = torch.sqrt(dist_sq)
        
        # Physical inverse-square falloff prior: (d_ref / d)^2
        dist_atten = (self.standoff_ref**2) / (dist_sq + 1e-4)
        dist_atten = torch.clamp(dist_atten, 0.0, 10.0)
        
        # Spotlight cone angle relative to optical axis [0, 0, 1]
        cone_cos = torch.clamp((Z_cam - lz) / (dist + 1e-6), 0.0, 1.0)
        
        # Normalized screen space coordinates in [-1, 1]
        norm_x = (x_grid / W) * 2.0 - 1.0
        norm_y = (y_grid / H) * 2.0 - 1.0
        radius = torch.sqrt(norm_x**2 + norm_y**2)
        inv_depth = 1.0 / depth_safe
        
        # Combine image-space pixel features: [B, C, H, W]
        pix_feats = torch.cat([
            norm_x, norm_y, radius, inv_depth, dist_atten, cone_cos, albedo
        ], dim=-1).permute(0, 3, 1, 2) # [B, 9, H, W]
        
        # 2. Tile-level pooling: downsample by tile_size
        tile_feats = F.adaptive_avg_pool2d(
            pix_feats,
            (H // self.tile_size, W // self.tile_size)
        ) # [B, 9, H_tile, W_tile]
        H_t, W_t = tile_feats.shape[2:]
        
        # 3. Incorporate per-frame latent embedding
        if embed_ids is None:
            embed = torch.zeros(B, self.embed_dim, device=device)
        elif embed_ids.is_floating_point():
            embed = embed_ids
        else:
            embed = self.embeds(embed_ids)
            
        embed_tile = embed.view(B, self.embed_dim, 1, 1).expand(-1, -1, H_t, W_t)
        tile_input = torch.cat([tile_feats, embed_tile], dim=1) # [B, 9 + embed_dim, H_tile, W_tile]
        
        # 4. Neural tile shading network
        out = self.net(tile_input) # [B, 6, H_tile, W_tile]
        
        # Upsample shading maps smoothly to full resolution
        out_full = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)
        out_full = out_full.permute(0, 2, 3, 1) # [B, H, W, 6]
        
        # S: diffuse shading multiplier (strictly positive)
        # H: additive specular highlight on shiny metal
        raw_shading = out_full[..., :3]
        raw_specular = out_full[..., 3:]
        
        shading_map = F.softplus(raw_shading) # positive smooth shading
        specular_map = F.softplus(raw_specular) # positive specular highlight
        
        # 5. SunFaded composite active illumination model:
        # I_rendered = I_albedo * S + H
        rendered_rgb = torch.clamp(albedo * shading_map + specular_map, 0.0, 1.0)
        
        return rendered_rgb, shading_map, specular_map


class SunFadedLoss(nn.Module):
    """
    SunFaded Illumination-Weighted Loss with Shading TV Smoothness and Mask Support.
    Reference: Section 3.2, 'SunFaded' (CVPR 2026).
    """
    def __init__(
        self,
        ssim_lambda: float = 0.2,
        tv_weight: float = 0.01,
        weight_gamma: float = 0.5,
        eps: float = 1e-2,
    ):
        super().__init__()
        self.ssim_lambda = ssim_lambda
        self.tv_weight = tv_weight
        self.weight_gamma = weight_gamma
        self.eps = eps

    def forward(
        self,
        pred_rgb: torch.Tensor,     # [B, H, W, 3]
        gt_rgb: torch.Tensor,       # [B, H, W, 3]
        shading_map: torch.Tensor,  # [B, H, W, 3]
        ssim_metric_fn,             # torchmetrics SSIM instance
        mask: Optional[torch.Tensor] = None, # [B, H, W, 1] or [1, H, W, 1]
    ) -> Tuple[torch.Tensor, dict]:
        """
        Computes the illumination-weighted loss with optional spatial masking.
        """
        # Illumination weighting map: balances bright center flash vs dark periphery
        # W(p) = 1 / (mean(S(p)) + eps)^gamma
        shading_lum = shading_map.mean(dim=-1, keepdim=True).detach() # [B, H, W, 1]
        weights = 1.0 / (shading_lum + self.eps).pow(self.weight_gamma)
        weights = weights / (weights.mean() + 1e-6) # Normalize mean weight to 1.0
        
        # Weighted L1 Loss
        l1_diff = torch.abs(pred_rgb - gt_rgb)
        if mask is not None:
            weights = weights * mask
            denom = mask.sum() * 3.0 + 1e-6
            weighted_l1 = (l1_diff * weights).sum() / denom
        else:
            weighted_l1 = (l1_diff * weights).mean()
        
        # SSIM Loss
        if mask is not None:
            mask_p = mask.permute(0, 3, 1, 2)
            pred_p = pred_rgb.permute(0, 3, 1, 2) * mask_p
            gt_p = gt_rgb.permute(0, 3, 1, 2) * mask_p
        else:
            pred_p = pred_rgb.permute(0, 3, 1, 2)
            gt_p = gt_rgb.permute(0, 3, 1, 2)

        ssim_val = ssim_metric_fn(pred_p, gt_p)
        ssim_loss = 1.0 - ssim_val
        
        # Total Variation Loss on Shading Map (forces flashlight beam to be spatially smooth)
        tv_h = torch.abs(shading_map[:, 1:, :, :] - shading_map[:, :-1, :, :]).mean()
        tv_w = torch.abs(shading_map[:, :, 1:, :] - shading_map[:, :, :-1, :]).mean()
        tv_loss = tv_h + tv_w
        
        total_loss = (1.0 - self.ssim_lambda) * weighted_l1 + self.ssim_lambda * ssim_loss + self.tv_weight * tv_loss
        
        loss_dict = {
            "total_loss": total_loss,
            "weighted_l1": weighted_l1,
            "ssim_loss": ssim_loss,
            "tv_loss": tv_loss,
        }
        return total_loss, loss_dict
