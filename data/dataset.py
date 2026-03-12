"""
Robot Pose Diffusion - Dataset Module

Defines the data representation and PyTorch Dataset for robot end-effector poses.

Data Convention:
    Each sample consists of:
      - poses: (4, 7) tensor — 4 end-effectors, each with [px, py, pz, qw, qx, qy, qz]
      - contacts: (4,) bool tensor — whether each effector is in contact (support)

    Effector ordering: [left_foot, right_foot, left_hand, right_hand]
"""

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class EndEffectorPose:
    """Single end-effector pose."""
    position: np.ndarray  # (3,) — x, y, z
    quaternion: np.ndarray  # (4,) — w, x, y, z
    is_contact: bool  # whether this effector is a support contact

    def to_vector(self) -> np.ndarray:
        """Flatten to 7D vector [px, py, pz, qw, qx, qy, qz]."""
        return np.concatenate([self.position, self.quaternion])

    @staticmethod
    def from_vector(vec: np.ndarray, is_contact: bool = False) -> "EndEffectorPose":
        """Reconstruct from 7D vector."""
        return EndEffectorPose(
            position=vec[:3].copy(),
            quaternion=vec[3:7].copy(),
            is_contact=is_contact,
        )


@dataclass
class RobotPoseSample:
    """A complete robot pose sample with 4 end-effectors."""
    left_foot: EndEffectorPose
    right_foot: EndEffectorPose
    left_hand: EndEffectorPose
    right_hand: EndEffectorPose

    EFFECTOR_NAMES = ["left_foot", "right_foot", "left_hand", "right_hand"]

    def get_effector(self, name: str) -> EndEffectorPose:
        return getattr(self, name)

    def to_flat(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns:
            poses: (28,) float array — concatenated 7D poses
            contacts: (4,) bool array
        """
        poses = np.concatenate([self.get_effector(n).to_vector() for n in self.EFFECTOR_NAMES])
        contacts = np.array([self.get_effector(n).is_contact for n in self.EFFECTOR_NAMES], dtype=bool)
        return poses, contacts

    @staticmethod
    def from_flat(poses: np.ndarray, contacts: np.ndarray) -> "RobotPoseSample":
        """Reconstruct from flat arrays."""
        effectors = {}
        for i, name in enumerate(RobotPoseSample.EFFECTOR_NAMES):
            vec = poses[i * 7 : (i + 1) * 7]
            effectors[name] = EndEffectorPose.from_vector(vec, bool(contacts[i]))
        return RobotPoseSample(**effectors)

    def to_dict(self) -> dict:
        """Serialize to JSON-compatible dict."""
        d = {}
        for name in self.EFFECTOR_NAMES:
            ee = self.get_effector(name)
            d[name] = {
                "position": ee.position.tolist(),
                "quaternion": ee.quaternion.tolist(),
                "is_contact": ee.is_contact,
            }
        return d

    @staticmethod
    def from_dict(d: dict) -> "RobotPoseSample":
        effectors = {}
        for name in RobotPoseSample.EFFECTOR_NAMES:
            entry = d[name]
            effectors[name] = EndEffectorPose(
                position=np.array(entry["position"], dtype=np.float32),
                quaternion=np.array(entry["quaternion"], dtype=np.float32),
                is_contact=bool(entry["is_contact"]),
            )
        return RobotPoseSample(**effectors)


# ---------------------------------------------------------------------------
# Normalizer — per-dimension statistics for data normalization
# ---------------------------------------------------------------------------

class PoseNormalizer:
    """Compute and apply per-dimension normalization to pose data."""

    def __init__(self):
        self.mean: Optional[np.ndarray] = None  # (28,)
        self.std: Optional[np.ndarray] = None   # (28,)
        self._fitted = False

    def fit(self, all_poses: np.ndarray):
        """
        Fit normalizer on dataset.
        Args:
            all_poses: (N, 28) array of all pose samples
        """
        self.mean = all_poses.mean(axis=0)
        self.std = all_poses.std(axis=0)
        # Avoid division by zero for constant dimensions
        self.std[self.std < 1e-8] = 1.0
        self._fitted = True

    def normalize(self, poses: np.ndarray) -> np.ndarray:
        assert self._fitted, "Normalizer not fitted yet."
        return (poses - self.mean) / self.std

    def denormalize(self, poses: np.ndarray) -> np.ndarray:
        assert self._fitted, "Normalizer not fitted yet."
        return poses * self.std + self.mean

    def normalize_torch(self, poses: torch.Tensor) -> torch.Tensor:
        assert self._fitted
        mean = torch.tensor(self.mean, dtype=poses.dtype, device=poses.device)
        std = torch.tensor(self.std, dtype=poses.dtype, device=poses.device)
        return (poses - mean) / std

    def denormalize_torch(self, poses: torch.Tensor) -> torch.Tensor:
        assert self._fitted
        mean = torch.tensor(self.mean, dtype=poses.dtype, device=poses.device)
        std = torch.tensor(self.std, dtype=poses.dtype, device=poses.device)
        return poses * std + mean

    def save(self, path: str):
        np.savez(path, mean=self.mean, std=self.std)

    def load(self, path: str):
        data = np.load(path)
        self.mean = data["mean"]
        self.std = data["std"]
        self._fitted = True


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class RobotPoseDataset(Dataset):
    """
    PyTorch Dataset for robot balance poses.

    Each item returns:
        poses: (28,) float32 tensor — normalized concatenated end-effector poses
        contacts: (4,) float32 tensor — contact flags (0.0 or 1.0)
    """

    def __init__(
        self,
        data_path: str,
        normalizer: Optional[PoseNormalizer] = None,
        fit_normalizer: bool = True,
    ):
        """
        Args:
            data_path: Path to .json or .npz data file
            normalizer: Optional pre-fitted normalizer. If None, a new one is created.
            fit_normalizer: Whether to fit the normalizer on this data (only for training set).
        """
        super().__init__()

        # Load raw data
        self.raw_poses, self.raw_contacts = self._load_data(data_path)
        self.num_samples = len(self.raw_poses)

        # Normalizer
        if normalizer is not None:
            self.normalizer = normalizer
        else:
            self.normalizer = PoseNormalizer()
            if fit_normalizer:
                self.normalizer.fit(self.raw_poses)

        # Normalize poses
        self.poses = self.normalizer.normalize(self.raw_poses).astype(np.float32)
        self.contacts = self.raw_contacts.astype(np.float32)

    def _load_data(self, path: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load data from JSON or NPZ file."""
        ext = os.path.splitext(path)[1].lower()

        if ext == ".json":
            with open(path, "r") as f:
                records = json.load(f)
            all_poses = []
            all_contacts = []
            for rec in records:
                sample = RobotPoseSample.from_dict(rec)
                p, c = sample.to_flat()
                all_poses.append(p)
                all_contacts.append(c)
            return np.array(all_poses, dtype=np.float64), np.array(all_contacts, dtype=bool)

        elif ext == ".npz":
            data = np.load(path)
            return data["poses"].astype(np.float64), data["contacts"].astype(bool)

        else:
            raise ValueError(f"Unsupported data format: {ext}. Use .json or .npz")

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "poses": torch.tensor(self.poses[idx], dtype=torch.float32),
            "contacts": torch.tensor(self.contacts[idx], dtype=torch.float32),
        }


def create_dataloader(
    data_path: str,
    batch_size: int = 256,
    shuffle: bool = True,
    normalizer: Optional[PoseNormalizer] = None,
    fit_normalizer: bool = True,
    num_workers: int = 0,
) -> Tuple[DataLoader, RobotPoseDataset]:
    """
    Convenience function to create a DataLoader.

    Returns:
        (dataloader, dataset) tuple
    """
    dataset = RobotPoseDataset(
        data_path=data_path,
        normalizer=normalizer,
        fit_normalizer=fit_normalizer,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    return loader, dataset
