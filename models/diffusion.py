"""
Robot Pose Diffusion - Diffusion Model

Combines the noise schedule and denoiser into a complete diffusion model
with training loss computation and sampling (DDPM + DDIM).
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .noise_schedule import DiffusionSchedule
from .denoiser import build_denoiser


class PoseDiffusionModel(nn.Module):
    """
    Complete diffusion model for robot end-effector pose generation.

    Supports:
      - Training with simple MSE loss on noise prediction
      - Classifier-free guidance (CFG) via random condition dropping
      - DDPM and DDIM sampling
      - Partial conditioning: fix some effectors, generate others
    """

    def __init__(self, config: dict):
        super().__init__()

        # Build components
        diff_cfg = config.get("diffusion", {})
        model_cfg = config.get("model", {})
        data_cfg = config.get("data", {})

        # Merge data config into model config for denoiser construction
        denoiser_cfg = {**model_cfg}
        denoiser_cfg["pose_dim"] = data_cfg.get("pose_dim", 7)
        denoiser_cfg["num_effectors"] = data_cfg.get("num_effectors", 4)

        self.schedule = DiffusionSchedule(
            num_timesteps=diff_cfg.get("num_timesteps", 1000),
            schedule_type=diff_cfg.get("beta_schedule", "cosine"),
            beta_start=diff_cfg.get("beta_start", 1e-4),
            beta_end=diff_cfg.get("beta_end", 0.02),
            cosine_s=diff_cfg.get("cosine_s", 0.008),
        )

        self.denoiser = build_denoiser(denoiser_cfg)

        # Store config
        self.num_timesteps = diff_cfg.get("num_timesteps", 1000)
        self.num_effectors = data_cfg.get("num_effectors", 4)
        self.pose_dim = data_cfg.get("pose_dim", 7)
        self.total_pose_dim = self.num_effectors * self.pose_dim

    def training_loss(
        self,
        x_0: torch.Tensor,
        contacts: torch.Tensor,
        mask: torch.Tensor,
        cfg_drop_prob: float = 0.1,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute training loss.

        Args:
            x_0: (B, 28) clean normalized pose data
            contacts: (B, 4) contact flags
            mask: (B, 4) condition mask (which effectors are conditioned on)
            cfg_drop_prob: probability of dropping all conditions (for CFG)

        Returns:
            dict with 'loss' and optional diagnostics
        """
        B = x_0.shape[0]
        device = x_0.device

        # Sample random timesteps
        t = torch.randint(0, self.num_timesteps, (B,), device=device, dtype=torch.long)

        # Sample noise
        noise = torch.randn_like(x_0)

        # Forward diffusion
        x_t = self.schedule.q_sample(x_0, t, noise)

        # --- Classifier-Free Guidance: randomly drop conditions ---
        # With probability cfg_drop_prob, set mask to all zeros (unconditional)
        if cfg_drop_prob > 0 and self.training:
            drop_mask = torch.rand(B, device=device) < cfg_drop_prob
            mask = mask.clone()
            mask[drop_mask] = 0.0

        # For conditioned effectors, replace x_t with clean x_0 (inpainting-style)
        # This helps the model learn to use the conditioned values
        if mask.any():
            mask_expanded = mask.unsqueeze(-1).expand(-1, -1, self.pose_dim)  # (B, 4, 7)
            mask_flat = mask_expanded.reshape(B, -1)  # (B, 28)
            x_t = torch.where(mask_flat.bool(), x_0, x_t)

        # Predict noise
        noise_pred = self.denoiser(x_t, t, contacts, mask)

        # MSE loss (only on non-conditioned dimensions for masked training)
        if mask.any():
            # Weight loss: full loss on unconditioned, reduced on conditioned
            weight = 1.0 - 0.9 * mask_flat  # conditioned dims get 0.1 weight
            loss = (weight * (noise_pred - noise) ** 2).mean()
        else:
            loss = F.mse_loss(noise_pred, noise)

        return {
            "loss": loss,
            "noise_mse": F.mse_loss(noise_pred, noise).detach(),
        }

    @torch.no_grad()
    def sample_ddpm(
        self,
        batch_size: int,
        contacts: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        x_cond: Optional[torch.Tensor] = None,
        guidance_scale: float = 1.0,
        device: torch.device = torch.device("cpu"),
    ) -> torch.Tensor:
        """
        DDPM sampling (full chain).

        Args:
            batch_size: number of samples
            contacts: (B, 4) contact flags
            mask: (B, 4) condition mask (optional)
            x_cond: (B, 28) conditioned pose values (optional, needed if mask is set)
            guidance_scale: CFG scale (1.0 = no guidance)
            device: target device

        Returns:
            x_0: (B, 28) generated poses
        """
        if mask is None:
            mask = torch.zeros(batch_size, self.num_effectors, device=device)

        # Start from pure noise
        x_t = torch.randn(batch_size, self.total_pose_dim, device=device)

        for i in reversed(range(self.num_timesteps)):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)

            # Predict noise (with optional CFG)
            noise_pred = self._guided_noise_pred(x_t, t, contacts, mask, guidance_scale)

            # DDPM reverse step
            x_0_pred = self.schedule.predict_x0_from_noise(x_t, t, noise_pred)
            mean, variance, log_variance = self.schedule.q_posterior_mean_variance(x_0_pred, x_t, t)

            # Add noise (except at t=0)
            if i > 0:
                noise = torch.randn_like(x_t)
                x_t = mean + torch.exp(0.5 * log_variance) * noise
            else:
                x_t = mean

            # Inpainting: replace conditioned dimensions with clean values
            if x_cond is not None and mask.any():
                mask_expanded = mask.unsqueeze(-1).expand(-1, -1, self.pose_dim).reshape(batch_size, -1)
                # At each step, replace conditioned dims
                # Noise the condition to match current noise level, then denoise together
                if i > 0:
                    x_cond_noisy = self.schedule.q_sample(x_cond, t)
                    x_t = torch.where(mask_expanded.bool(), x_cond_noisy, x_t)
                else:
                    x_t = torch.where(mask_expanded.bool(), x_cond, x_t)

        return x_t

    @torch.no_grad()
    def sample_ddim(
        self,
        batch_size: int,
        contacts: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        x_cond: Optional[torch.Tensor] = None,
        guidance_scale: float = 1.0,
        num_steps: int = 50,
        eta: float = 0.0,
        device: torch.device = torch.device("cpu"),
    ) -> torch.Tensor:
        """
        DDIM sampling (accelerated).

        Args:
            batch_size: number of samples
            contacts: (B, 4) contact flags
            mask: (B, 4) condition mask
            x_cond: (B, 28) conditioned values
            guidance_scale: CFG scale
            num_steps: number of DDIM steps
            eta: DDIM stochasticity (0 = deterministic)
            device: target device

        Returns:
            x_0: (B, 28) generated poses
        """
        if mask is None:
            mask = torch.zeros(batch_size, self.num_effectors, device=device)

        # Create DDIM timestep subsequence
        step_size = self.num_timesteps // num_steps
        timesteps = list(range(0, self.num_timesteps, step_size))
        timesteps = list(reversed(timesteps))

        # Start from pure noise
        x_t = torch.randn(batch_size, self.total_pose_dim, device=device)

        for i, curr_t in enumerate(timesteps):
            t = torch.full((batch_size,), curr_t, device=device, dtype=torch.long)

            # Predict noise with CFG
            noise_pred = self._guided_noise_pred(x_t, t, contacts, mask, guidance_scale)

            # Predict x_0
            x_0_pred = self.schedule.predict_x0_from_noise(x_t, t, noise_pred)

            if i < len(timesteps) - 1:
                prev_t = timesteps[i + 1]
            else:
                prev_t = 0

            # DDIM update
            alpha_t = self.schedule.alphas_cumprod[curr_t]
            alpha_prev = self.schedule.alphas_cumprod[prev_t] if prev_t > 0 else torch.tensor(1.0, device=device)

            sigma = eta * torch.sqrt(
                (1 - alpha_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_prev)
            )

            # Direction pointing to x_t
            pred_dir = torch.sqrt(1 - alpha_prev - sigma ** 2) * noise_pred

            x_t = torch.sqrt(alpha_prev) * x_0_pred + pred_dir

            if sigma > 0:
                x_t = x_t + sigma * torch.randn_like(x_t)

            # Inpainting for conditioned dimensions
            if x_cond is not None and mask.any():
                mask_expanded = mask.unsqueeze(-1).expand(-1, -1, self.pose_dim).reshape(batch_size, -1)
                if i < len(timesteps) - 1:
                    t_prev = torch.full((batch_size,), prev_t, device=device, dtype=torch.long)
                    x_cond_noisy = self.schedule.q_sample(x_cond, t_prev)
                    x_t = torch.where(mask_expanded.bool(), x_cond_noisy, x_t)
                else:
                    x_t = torch.where(mask_expanded.bool(), x_cond, x_t)

        return x_t

    def _guided_noise_pred(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        contacts: torch.Tensor,
        mask: torch.Tensor,
        guidance_scale: float,
    ) -> torch.Tensor:
        """
        Compute noise prediction with classifier-free guidance.

        epsilon_guided = epsilon_uncond + s * (epsilon_cond - epsilon_uncond)
        """
        if guidance_scale == 1.0 or not mask.any():
            return self.denoiser(x_t, t, contacts, mask)

        # Conditional prediction
        noise_cond = self.denoiser(x_t, t, contacts, mask)

        # Unconditional prediction (mask = 0)
        mask_uncond = torch.zeros_like(mask)
        noise_uncond = self.denoiser(x_t, t, contacts, mask_uncond)

        # CFG combination
        return noise_uncond + guidance_scale * (noise_cond - noise_uncond)

    def sample(
        self,
        batch_size: int,
        contacts: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        x_cond: Optional[torch.Tensor] = None,
        guidance_scale: float = 3.0,
        sampler: str = "ddim",
        num_steps: int = 50,
        eta: float = 0.0,
        device: torch.device = torch.device("cpu"),
    ) -> torch.Tensor:
        """
        Unified sampling interface.

        Args:
            batch_size: number of samples to generate
            contacts: (B, 4) contact flags for desired configuration
            mask: (B, 4) which effectors are given as conditions
            x_cond: (B, 28) normalized pose values for conditioned effectors
            guidance_scale: classifier-free guidance scale
            sampler: "ddpm" or "ddim"
            num_steps: DDIM steps (ignored for DDPM)
            eta: DDIM stochasticity
            device: target device

        Returns:
            samples: (B, 28) generated pose data (normalized)
        """
        self.eval()
        if sampler == "ddpm":
            return self.sample_ddpm(batch_size, contacts, mask, x_cond, guidance_scale, device)
        elif sampler == "ddim":
            return self.sample_ddim(batch_size, contacts, mask, x_cond, guidance_scale, num_steps, eta, device)
        else:
            raise ValueError(f"Unknown sampler: {sampler}")
