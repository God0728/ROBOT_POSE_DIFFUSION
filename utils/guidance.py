"""
Robot Pose Diffusion - Guidance Utilities

Provides high-level interfaces for conditional pose generation using
classifier-free guidance (CFG).

Key use cases:
  1. Unconditional generation: Generate full balanced poses from scratch
  2. Foot-conditioned: Given foot poses, generate balanced hand poses
  3. Hand-conditioned: Given hand poses, generate balanced foot poses
  4. Partial conditioning: Any subset of effectors as condition
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from data.dataset import PoseNormalizer, RobotPoseSample, EndEffectorPose


EFFECTOR_NAMES = ["left_foot", "right_foot", "left_hand", "right_hand"]
EFFECTOR_INDICES = {name: i for i, name in enumerate(EFFECTOR_NAMES)}


def build_condition(
    given_effectors: Dict[str, np.ndarray],
    contacts: List[bool],
    normalizer: PoseNormalizer,
    batch_size: int = 1,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build conditioning tensors from user-specified effector poses.

    Args:
        given_effectors: Dict mapping effector name -> 7D pose vector (position + quaternion).
                         Only include effectors you want to condition on.
                         Example: {"left_foot": [0,0,0, 1,0,0,0], "right_foot": [0,0.3,0, 1,0,0,0]}
        contacts: List of 4 bools [LF, RF, LH, RH] — desired contact pattern
        normalizer: Fitted PoseNormalizer for the dataset
        batch_size: Number of samples to generate
        device: Target device

    Returns:
        x_cond: (B, 28) normalized conditioned pose (zeros for unconditioned effectors)
        mask: (B, 4) condition mask
        contacts_tensor: (B, 4) contact flags
    """
    # Build full pose vector (28D) with zeros for unconditioned
    pose_vec = np.zeros(28, dtype=np.float32)
    mask_vec = np.zeros(4, dtype=np.float32)

    for name, pose_7d in given_effectors.items():
        idx = EFFECTOR_INDICES[name]
        pose_vec[idx * 7 : (idx + 1) * 7] = np.array(pose_7d, dtype=np.float32)
        mask_vec[idx] = 1.0

    # Normalize the full pose vector
    pose_normalized = normalizer.normalize(pose_vec.reshape(1, -1)).flatten().astype(np.float32)

    # Zero out unconditioned dimensions (they'll be replaced by noise anyway)
    for i in range(4):
        if mask_vec[i] == 0:
            pose_normalized[i * 7 : (i + 1) * 7] = 0.0

    # Convert to tensors and expand to batch
    x_cond = torch.tensor(pose_normalized, dtype=torch.float32, device=device).unsqueeze(0).expand(batch_size, -1)
    mask = torch.tensor(mask_vec, dtype=torch.float32, device=device).unsqueeze(0).expand(batch_size, -1)
    contacts_tensor = torch.tensor(contacts, dtype=torch.float32, device=device).unsqueeze(0).expand(batch_size, -1)

    return x_cond, mask, contacts_tensor


def decode_samples(
    samples: torch.Tensor,
    contacts: torch.Tensor,
    normalizer: PoseNormalizer,
) -> List[RobotPoseSample]:
    """
    Decode generated samples back to RobotPoseSample objects.

    Args:
        samples: (B, 28) normalized generated poses
        contacts: (B, 4) contact flags
        normalizer: Fitted PoseNormalizer

    Returns:
        List of RobotPoseSample objects
    """
    samples_np = normalizer.denormalize(samples.cpu().numpy())
    contacts_np = contacts.cpu().numpy() > 0.5

    results = []
    for i in range(len(samples_np)):
        # Normalize quaternions to unit length
        pose = samples_np[i].copy()
        for j in range(4):
            quat = pose[j * 7 + 3 : j * 7 + 7]
            norm = np.linalg.norm(quat)
            if norm > 1e-6:
                pose[j * 7 + 3 : j * 7 + 7] = quat / norm
            else:
                pose[j * 7 + 3 : j * 7 + 7] = [1, 0, 0, 0]  # identity quaternion

        sample = RobotPoseSample.from_flat(pose, contacts_np[i])
        results.append(sample)

    return results


class ConditionalPoseGenerator:
    """
    High-level interface for conditional pose generation.

    Usage:
        generator = ConditionalPoseGenerator(model, normalizer, device)

        # Unconditional generation
        samples = generator.generate_unconditional(
            contacts=[True, True, False, False],
            num_samples=10,
        )

        # Given feet, generate hands
        samples = generator.generate_hands_from_feet(
            left_foot_pose=[0, 0, 0, 1, 0, 0, 0],
            right_foot_pose=[0, 0.3, 0, 1, 0, 0, 0],
            contacts=[True, True, False, False],
            num_samples=10,
        )

        # Custom partial conditioning
        samples = generator.generate_conditional(
            given={"left_foot": [...], "right_hand": [...]},
            contacts=[True, True, False, True],
            num_samples=10,
        )
    """

    def __init__(
        self,
        model,
        normalizer: PoseNormalizer,
        device: torch.device = torch.device("cpu"),
        default_guidance_scale: float = 3.0,
        default_sampler: str = "ddim",
        default_ddim_steps: int = 50,
    ):
        self.model = model
        self.normalizer = normalizer
        self.device = device
        self.default_guidance_scale = default_guidance_scale
        self.default_sampler = default_sampler
        self.default_ddim_steps = default_ddim_steps

    def generate_unconditional(
        self,
        contacts: List[bool],
        num_samples: int = 10,
        guidance_scale: Optional[float] = None,
    ) -> List[RobotPoseSample]:
        """Generate poses without any effector conditioning."""
        gs = guidance_scale or self.default_guidance_scale
        contacts_tensor = torch.tensor(
            [contacts], dtype=torch.float32, device=self.device
        ).expand(num_samples, -1)

        samples = self.model.sample(
            batch_size=num_samples,
            contacts=contacts_tensor,
            mask=None,
            x_cond=None,
            guidance_scale=1.0,  # No guidance for unconditional
            sampler=self.default_sampler,
            num_steps=self.default_ddim_steps,
            device=self.device,
        )

        return decode_samples(samples, contacts_tensor, self.normalizer)

    def generate_hands_from_feet(
        self,
        left_foot_pose: List[float],
        right_foot_pose: List[float],
        contacts: List[bool],
        num_samples: int = 10,
        guidance_scale: Optional[float] = None,
    ) -> List[RobotPoseSample]:
        """Given foot poses, generate balanced hand poses."""
        gs = guidance_scale or self.default_guidance_scale
        given = {
            "left_foot": left_foot_pose,
            "right_foot": right_foot_pose,
        }
        return self.generate_conditional(given, contacts, num_samples, gs)

    def generate_feet_from_hands(
        self,
        left_hand_pose: List[float],
        right_hand_pose: List[float],
        contacts: List[bool],
        num_samples: int = 10,
        guidance_scale: Optional[float] = None,
    ) -> List[RobotPoseSample]:
        """Given hand poses, generate balanced foot poses."""
        gs = guidance_scale or self.default_guidance_scale
        given = {
            "left_hand": left_hand_pose,
            "right_hand": right_hand_pose,
        }
        return self.generate_conditional(given, contacts, num_samples, gs)

    def generate_conditional(
        self,
        given: Dict[str, List[float]],
        contacts: List[bool],
        num_samples: int = 10,
        guidance_scale: Optional[float] = None,
    ) -> List[RobotPoseSample]:
        """
        General conditional generation.

        Args:
            given: Dict mapping effector name -> 7D pose vector
            contacts: List of 4 bools
            num_samples: Number of samples
            guidance_scale: CFG scale

        Returns:
            List of RobotPoseSample
        """
        gs = guidance_scale or self.default_guidance_scale

        x_cond, mask, contacts_tensor = build_condition(
            given_effectors={k: np.array(v) for k, v in given.items()},
            contacts=contacts,
            normalizer=self.normalizer,
            batch_size=num_samples,
            device=self.device,
        )

        samples = self.model.sample(
            batch_size=num_samples,
            contacts=contacts_tensor,
            mask=mask,
            x_cond=x_cond,
            guidance_scale=gs,
            sampler=self.default_sampler,
            num_steps=self.default_ddim_steps,
            device=self.device,
        )

        return decode_samples(samples, contacts_tensor, self.normalizer)
