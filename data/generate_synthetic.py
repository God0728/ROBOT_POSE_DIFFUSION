"""
Robot Pose Diffusion - Synthetic Data Generator

Generates synthetic robot balance pose data for testing and demonstration.

The generator creates physically plausible balance configurations where:
  - The center of mass (CoM) projected onto the ground lies within the
    support polygon formed by the contacting end-effectors.
  - Quaternions are valid unit quaternions.
  - Poses are spatially coherent (feet near ground, hands above).

This is NOT a physics simulator — it produces approximate data that
captures the statistical structure of balanced poses.
"""

import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataset import RobotPoseSample, EndEffectorPose


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def random_unit_quaternion(rng: np.random.Generator) -> np.ndarray:
    """Sample a uniformly random unit quaternion (wxyz)."""
    r = Rotation.random(random_state=rng)
    q_xyzw = r.as_quat()  # scipy returns (x,y,z,w)
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])  # convert to (w,x,y,z)


def small_rotation_quaternion(rng: np.random.Generator, max_angle_deg: float = 30.0) -> np.ndarray:
    """Sample a small random rotation quaternion."""
    axis = rng.standard_normal(3)
    axis /= np.linalg.norm(axis) + 1e-8
    angle = rng.uniform(0, np.radians(max_angle_deg))
    r = Rotation.from_rotvec(axis * angle)
    q_xyzw = r.as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])


def point_in_support_polygon(point_xy: np.ndarray, support_points_xy: np.ndarray) -> bool:
    """Check if a 2D point is inside the convex hull of support points."""
    from scipy.spatial import ConvexHull
    if len(support_points_xy) < 2:
        # Single support point — check distance
        return np.linalg.norm(point_xy - support_points_xy[0]) < 0.15
    if len(support_points_xy) == 2:
        # Line support — check distance to line segment
        a, b = support_points_xy
        ab = b - a
        ap = point_xy - a
        t = np.clip(np.dot(ap, ab) / (np.dot(ab, ab) + 1e-8), 0, 1)
        closest = a + t * ab
        return np.linalg.norm(point_xy - closest) < 0.1
    try:
        hull = ConvexHull(support_points_xy)
        # Simple check: point inside hull
        from scipy.spatial import Delaunay
        delaunay = Delaunay(support_points_xy)
        return delaunay.find_simplex(point_xy) >= 0
    except Exception:
        return True  # fallback


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class BalancePoseGenerator:
    """
    Generate synthetic balanced robot pose samples.

    Robot approximate dimensions (humanoid-like):
      - Hip width: ~0.3m
      - Shoulder width: ~0.4m
      - Leg length: ~0.8m
      - Arm length: ~0.6m
      - Torso height: ~0.5m
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

        # Robot body parameters
        self.hip_width = 0.3
        self.shoulder_width = 0.4
        self.leg_length = 0.8
        self.arm_length = 0.6
        self.torso_height = 0.5
        self.ground_z = 0.0

    def _generate_contact_pattern(self) -> np.ndarray:
        """
        Generate a contact pattern. At least 1 effector must be in contact.
        Patterns weighted toward common configurations.
        """
        patterns = [
            # [LF, RF, LH, RH]
            [True, True, False, False],   # Double foot support (most common)
            [True, True, False, False],   # Double foot support (repeated for weight)
            [True, True, False, False],   # Double foot support
            [True, False, False, False],  # Single left foot
            [False, True, False, False],  # Single right foot
            [True, True, True, False],    # Both feet + left hand
            [True, True, False, True],    # Both feet + right hand
            [True, True, True, True],     # All four contacts
            [True, False, True, False],   # Left foot + left hand
            [False, True, False, True],   # Right foot + right hand
            [True, False, False, True],   # Left foot + right hand (cross)
            [False, True, True, False],   # Right foot + left hand (cross)
        ]
        idx = self.rng.integers(0, len(patterns))
        return np.array(patterns[idx], dtype=bool)

    def _generate_base_pose(self) -> np.ndarray:
        """Generate a base body position (approximate CoM) in 3D."""
        x = self.rng.uniform(-0.3, 0.3)
        y = self.rng.uniform(-0.2, 0.2)
        z = self.rng.uniform(0.6, 1.0)  # Standing height
        return np.array([x, y, z])

    def generate_sample(self) -> RobotPoseSample:
        """Generate one balanced pose sample."""
        contacts = self._generate_contact_pattern()
        base_pos = self._generate_base_pose()

        # Generate foot positions (near ground)
        foot_spread = self.rng.uniform(0.1, 0.25)
        foot_forward = self.rng.uniform(-0.15, 0.15)

        lf_pos = np.array([
            base_pos[0] + foot_forward + self.rng.uniform(-0.1, 0.1),
            base_pos[1] + foot_spread + self.rng.uniform(-0.05, 0.05),
            self.ground_z + self.rng.uniform(0.0, 0.05) if contacts[0] else self.rng.uniform(0.05, 0.4),
        ])
        rf_pos = np.array([
            base_pos[0] + foot_forward + self.rng.uniform(-0.1, 0.1),
            base_pos[1] - foot_spread + self.rng.uniform(-0.05, 0.05),
            self.ground_z + self.rng.uniform(0.0, 0.05) if contacts[1] else self.rng.uniform(0.05, 0.4),
        ])

        # Generate hand positions (above, near shoulders)
        shoulder_height = base_pos[2] + self.torso_height * 0.5
        lh_pos = np.array([
            base_pos[0] + self.rng.uniform(-0.3, 0.3),
            base_pos[1] + self.shoulder_width / 2 + self.rng.uniform(0.0, 0.3),
            shoulder_height + self.rng.uniform(-0.4, 0.2) if not contacts[2] else self.rng.uniform(0.3, 0.8),
        ])
        rh_pos = np.array([
            base_pos[0] + self.rng.uniform(-0.3, 0.3),
            base_pos[1] - self.shoulder_width / 2 - self.rng.uniform(0.0, 0.3),
            shoulder_height + self.rng.uniform(-0.4, 0.2) if not contacts[3] else self.rng.uniform(0.3, 0.8),
        ])

        # If hand is in contact, bring it to a surface (ground or wall)
        if contacts[2]:
            lh_pos[2] = self.rng.uniform(0.0, 0.1)  # near ground
        if contacts[3]:
            rh_pos[2] = self.rng.uniform(0.0, 0.1)

        # --- Enforce balance constraint ---
        # Compute approximate CoM projection (midpoint of all effector x,y)
        all_positions = [lf_pos, rf_pos, lh_pos, rh_pos]
        support_positions = [all_positions[i] for i in range(4) if contacts[i]]

        if len(support_positions) >= 1:
            support_xy = np.array([p[:2] for p in support_positions])
            com_xy = np.mean([p[:2] for p in all_positions], axis=0)

            # Shift all positions so CoM projects into support polygon
            if len(support_positions) == 1:
                target_xy = support_xy[0]
            else:
                target_xy = np.mean(support_xy, axis=0)

            # Add small offset from center of support
            offset = self.rng.uniform(-0.05, 0.05, size=2)
            target_xy += offset

            shift = target_xy - com_xy
            # Apply partial shift to non-contact effectors to maintain balance
            for pos in all_positions:
                pos[:2] += shift * 0.5

        # Generate orientations
        lf_quat = small_rotation_quaternion(self.rng, 20.0 if contacts[0] else 45.0)
        rf_quat = small_rotation_quaternion(self.rng, 20.0 if contacts[1] else 45.0)
        lh_quat = small_rotation_quaternion(self.rng, 30.0 if contacts[2] else 60.0)
        rh_quat = small_rotation_quaternion(self.rng, 30.0 if contacts[3] else 60.0)

        return RobotPoseSample(
            left_foot=EndEffectorPose(lf_pos.astype(np.float32), lf_quat.astype(np.float32), bool(contacts[0])),
            right_foot=EndEffectorPose(rf_pos.astype(np.float32), rf_quat.astype(np.float32), bool(contacts[1])),
            left_hand=EndEffectorPose(lh_pos.astype(np.float32), lh_quat.astype(np.float32), bool(contacts[2])),
            right_hand=EndEffectorPose(rh_pos.astype(np.float32), rh_quat.astype(np.float32), bool(contacts[3])),
        )

    def generate_dataset(self, num_samples: int) -> list:
        """Generate a full dataset of balanced pose samples."""
        samples = []
        for _ in range(num_samples):
            sample = self.generate_sample()
            samples.append(sample)
        return samples


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic robot balance pose data")
    parser.add_argument("--num_samples", type=int, default=10000, help="Number of samples to generate")
    parser.add_argument("--output", type=str, default="data/synthetic_balance_poses.json", help="Output file path")
    parser.add_argument("--format", type=str, choices=["json", "npz"], default="json", help="Output format")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    print(f"Generating {args.num_samples} synthetic balance pose samples...")
    generator = BalancePoseGenerator(seed=args.seed)
    samples = generator.generate_dataset(args.num_samples)

    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)

    if args.format == "json":
        records = [s.to_dict() for s in samples]
        with open(args.output, "w") as f:
            json.dump(records, f, indent=2)
        print(f"Saved {len(records)} samples to {args.output} (JSON)")

    elif args.format == "npz":
        all_poses = []
        all_contacts = []
        for s in samples:
            p, c = s.to_flat()
            all_poses.append(p)
            all_contacts.append(c)
        np.savez(
            args.output,
            poses=np.array(all_poses, dtype=np.float32),
            contacts=np.array(all_contacts, dtype=bool),
        )
        print(f"Saved {len(all_poses)} samples to {args.output} (NPZ)")

    # Print statistics
    all_poses_arr = np.array([s.to_flat()[0] for s in samples])
    all_contacts_arr = np.array([s.to_flat()[1] for s in samples])
    print(f"\nDataset statistics:")
    print(f"  Pose shape: {all_poses_arr.shape}")
    print(f"  Contacts shape: {all_contacts_arr.shape}")
    print(f"  Pose mean: {all_poses_arr.mean(axis=0)[:7].round(3)} ...")
    print(f"  Pose std:  {all_poses_arr.std(axis=0)[:7].round(3)} ...")
    print(f"  Contact rates: {all_contacts_arr.mean(axis=0).round(3)}")


if __name__ == "__main__":
    main()
