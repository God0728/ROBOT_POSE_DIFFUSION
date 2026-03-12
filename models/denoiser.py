"""
Robot Pose Diffusion - Denoiser Networks

Two architectures for the noise prediction network epsilon_theta(x_t, t, c):
  1. TransformerDenoiser: Treats each end-effector as a token
  2. MLPDenoiser: Simple MLP baseline

Both take:
  - x_t: (B, 28) noisy pose data
  - t: (B,) diffusion timestep
  - contacts: (B, 4) contact flags
  - mask: (B, 4) condition mask (1 = this effector is given as condition, 0 = to generate)

And predict:
  - epsilon: (B, 28) noise prediction
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal positional embedding for diffusion timestep."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: (B,) integer timesteps
        Returns:
            emb: (B, dim) sinusoidal embeddings
        """
        device = t.device
        half_dim = self.dim // 2
        emb_scale = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device, dtype=torch.float32) * -emb_scale)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class AdaLayerNorm(nn.Module):
    """Adaptive Layer Normalization conditioned on time embedding."""

    def __init__(self, hidden_dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.proj = nn.Linear(cond_dim, hidden_dim * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, ..., D)
            cond: (B, cond_dim)
        """
        scale_shift = self.proj(cond)
        while scale_shift.dim() < x.dim():
            scale_shift = scale_shift.unsqueeze(1)
        scale, shift = scale_shift.chunk(2, dim=-1)
        return self.norm(x) * (1 + scale) + shift


class FeedForward(nn.Module):
    """Simple feed-forward block with GELU activation."""

    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mult, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """Single transformer block with adaptive layer norm."""

    def __init__(self, hidden_dim: int, num_heads: int, cond_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = AdaLayerNorm(hidden_dim, cond_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = AdaLayerNorm(hidden_dim, cond_dim)
        self.ff = FeedForward(hidden_dim, dropout=dropout)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, D) — N tokens
            cond: (B, cond_dim) — conditioning vector
        """
        # Self-attention with adaptive norm
        h = self.norm1(x, cond)
        h, _ = self.attn(h, h, h)
        x = x + h
        # Feed-forward with adaptive norm
        h = self.norm2(x, cond)
        h = self.ff(h)
        x = x + h
        return x


# ---------------------------------------------------------------------------
# Condition Encoder
# ---------------------------------------------------------------------------

class ConditionEncoder(nn.Module):
    """
    Encode the conditioning information:
      - contact flags: (B, 4) -> embedded
      - condition mask: (B, 4) -> embedded (which effectors are given)

    The condition mask is used for classifier-free guidance:
      - mask[i] = 1 means effector i's pose is given as condition
      - mask[i] = 0 means effector i needs to be generated
    During CFG training, the entire mask is randomly set to zeros (unconditional).
    """

    def __init__(self, contact_dim: int = 4, mask_dim: int = 4, embed_dim: int = 64):
        super().__init__()
        self.contact_embed = nn.Sequential(
            nn.Linear(contact_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.mask_embed = nn.Sequential(
            nn.Linear(mask_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.combine = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
        )

    def forward(self, contacts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            contacts: (B, 4) float — contact flags
            mask: (B, 4) float — condition mask
        Returns:
            cond: (B, embed_dim)
        """
        c_emb = self.contact_embed(contacts)
        m_emb = self.mask_embed(mask)
        return self.combine(torch.cat([c_emb, m_emb], dim=-1))


# ---------------------------------------------------------------------------
# Transformer Denoiser
# ---------------------------------------------------------------------------

class TransformerDenoiser(nn.Module):
    """
    Transformer-based denoiser that treats each end-effector as a token.

    Input tokens: 4 end-effectors, each 7D (position + quaternion)
    Conditioning: time embedding + contact flags + condition mask
    Output: 4 tokens of 7D = 28D noise prediction
    """

    def __init__(
        self,
        pose_dim: int = 7,
        num_effectors: int = 4,
        hidden_dim: int = 256,
        num_layers: int = 6,
        num_heads: int = 8,
        time_embed_dim: int = 128,
        contact_embed_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.pose_dim = pose_dim
        self.num_effectors = num_effectors
        self.hidden_dim = hidden_dim
        total_cond_dim = time_embed_dim + contact_embed_dim

        # Time embedding
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_embed_dim),
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.GELU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        # Condition encoder
        self.cond_encoder = ConditionEncoder(
            contact_dim=num_effectors,
            mask_dim=num_effectors,
            embed_dim=contact_embed_dim,
        )

        # Input projection: per-effector 7D -> hidden_dim
        self.input_proj = nn.Linear(pose_dim, hidden_dim)

        # Learnable effector-type embeddings (like positional encoding for which limb)
        self.effector_embed = nn.Embedding(num_effectors, hidden_dim)

        # Per-effector contact/mask token embedding
        self.per_effector_cond = nn.Sequential(
            nn.Linear(2, hidden_dim),  # 2 = contact_flag + mask_flag per effector
            nn.GELU(),
        )

        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerBlock(hidden_dim, num_heads, total_cond_dim, dropout)
            for _ in range(num_layers)
        ])

        # Final layer norm and output projection
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, pose_dim)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights with small values for stable training."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

        # Zero-init the output projection for stable start
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        contacts: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x_t: (B, 28) noisy pose data
            t: (B,) diffusion timestep
            contacts: (B, 4) contact flags
            mask: (B, 4) condition mask (1 = given, 0 = to generate)

        Returns:
            noise_pred: (B, 28) predicted noise
        """
        B = x_t.shape[0]
        device = x_t.device

        # Reshape to per-effector tokens: (B, 4, 7)
        tokens = x_t.view(B, self.num_effectors, self.pose_dim)

        # Project to hidden dim: (B, 4, D)
        tokens = self.input_proj(tokens)

        # Add effector type embeddings
        eff_ids = torch.arange(self.num_effectors, device=device)
        tokens = tokens + self.effector_embed(eff_ids).unsqueeze(0)

        # Add per-effector condition info
        per_eff_cond = torch.stack([contacts, mask], dim=-1)  # (B, 4, 2)
        tokens = tokens + self.per_effector_cond(per_eff_cond)

        # Global conditioning: time + contact/mask
        t_emb = self.time_embed(t)  # (B, time_embed_dim)
        c_emb = self.cond_encoder(contacts, mask)  # (B, contact_embed_dim)
        global_cond = torch.cat([t_emb, c_emb], dim=-1)  # (B, total_cond_dim)

        # Transformer layers
        for layer in self.layers:
            tokens = layer(tokens, global_cond)

        # Output projection
        tokens = self.final_norm(tokens)
        out = self.output_proj(tokens)  # (B, 4, 7)

        return out.view(B, -1)  # (B, 28)


# ---------------------------------------------------------------------------
# MLP Denoiser (simpler baseline)
# ---------------------------------------------------------------------------

class MLPDenoiser(nn.Module):
    """
    MLP-based denoiser. Simpler but less expressive than transformer.
    Processes the full 28D pose vector directly.
    """

    def __init__(
        self,
        pose_dim: int = 7,
        num_effectors: int = 4,
        hidden_dim: int = 256,
        num_layers: int = 6,
        time_embed_dim: int = 128,
        contact_embed_dim: int = 64,
        dropout: float = 0.1,
        **kwargs,  # absorb unused kwargs
    ):
        super().__init__()
        total_pose_dim = pose_dim * num_effectors  # 28
        total_cond_dim = time_embed_dim + contact_embed_dim

        # Time embedding
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_embed_dim),
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.GELU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        # Condition encoder
        self.cond_encoder = ConditionEncoder(
            contact_dim=num_effectors,
            mask_dim=num_effectors,
            embed_dim=contact_embed_dim,
        )

        # Input projection
        input_dim = total_pose_dim + total_cond_dim
        layers = [nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)]

        for _ in range(num_layers - 1):
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])

        layers.append(nn.Linear(hidden_dim, total_pose_dim))
        self.net = nn.Sequential(*layers)

        # Zero-init last layer
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        contacts: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x_t: (B, 28) noisy pose data
            t: (B,) diffusion timestep
            contacts: (B, 4) contact flags
            mask: (B, 4) condition mask

        Returns:
            noise_pred: (B, 28) predicted noise
        """
        t_emb = self.time_embed(t)
        c_emb = self.cond_encoder(contacts, mask)
        cond = torch.cat([t_emb, c_emb], dim=-1)
        x = torch.cat([x_t, cond], dim=-1)
        return self.net(x)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_denoiser(config: dict) -> nn.Module:
    """Build denoiser network from config dict."""
    arch = config.get("architecture", "transformer")
    kwargs = {
        "pose_dim": config.get("pose_dim", 7),
        "num_effectors": config.get("num_effectors", 4),
        "hidden_dim": config.get("hidden_dim", 256),
        "num_layers": config.get("num_layers", 6),
        "num_heads": config.get("num_heads", 8),
        "time_embed_dim": config.get("time_embed_dim", 128),
        "contact_embed_dim": config.get("contact_embed_dim", 64),
        "dropout": config.get("dropout", 0.1),
    }

    if arch == "transformer":
        return TransformerDenoiser(**kwargs)
    elif arch == "mlp":
        return MLPDenoiser(**kwargs)
    else:
        raise ValueError(f"Unknown architecture: {arch}")
