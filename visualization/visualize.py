"""
Robot Pose Diffusion - Visualization Tools

Visualize generated robot poses using matplotlib 3D plots.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import RobotPoseSample


# Colors for each effector
COLORS = {
    "left_foot": "#2196F3",   # Blue
    "right_foot": "#4CAF50",  # Green
    "left_hand": "#FF9800",   # Orange
    "right_hand": "#E91E63",  # Pink
}

CONTACT_MARKER = "s"  # Square for contact
FREE_MARKER = "o"     # Circle for free


def plot_single_pose(
    ax: plt.Axes,
    sample: RobotPoseSample,
    title: str = "",
    alpha: float = 1.0,
):
    """Plot a single robot pose on a 3D axes."""
    for name in RobotPoseSample.EFFECTOR_NAMES:
        ee = sample.get_effector(name)
        color = COLORS[name]
        marker = CONTACT_MARKER if ee.is_contact else FREE_MARKER
        size = 120 if ee.is_contact else 80

        ax.scatter(
            ee.position[0], ee.position[1], ee.position[2],
            c=color, marker=marker, s=size, alpha=alpha,
            edgecolors="black", linewidths=0.5,
            label=f"{name} ({'C' if ee.is_contact else 'F'})",
        )

        # Draw orientation arrow from quaternion
        # Simple: draw a short arrow in the "forward" direction of the quaternion
        from scipy.spatial.transform import Rotation
        quat_xyzw = [ee.quaternion[1], ee.quaternion[2], ee.quaternion[3], ee.quaternion[0]]
        try:
            rot = Rotation.from_quat(quat_xyzw)
            forward = rot.apply([0.05, 0, 0])
            ax.quiver(
                ee.position[0], ee.position[1], ee.position[2],
                forward[0], forward[1], forward[2],
                color=color, alpha=alpha * 0.7, arrow_length_ratio=0.3,
            )
        except Exception:
            pass

    # Draw approximate body connections
    positions = {}
    for name in RobotPoseSample.EFFECTOR_NAMES:
        ee = sample.get_effector(name)
        positions[name] = ee.position

    # Connect feet to approximate hip
    hip = (positions["left_foot"] + positions["right_foot"]) / 2
    hip[2] = max(positions["left_foot"][2], positions["right_foot"][2]) + 0.4

    # Connect hands to approximate shoulder
    shoulder = (positions["left_hand"] + positions["right_hand"]) / 2
    shoulder[2] = hip[2] + 0.3

    for name in ["left_foot", "right_foot"]:
        p = positions[name]
        ax.plot([p[0], hip[0]], [p[1], hip[1]], [p[2], hip[2]],
                color="gray", alpha=alpha * 0.3, linewidth=1)

    for name in ["left_hand", "right_hand"]:
        p = positions[name]
        ax.plot([p[0], shoulder[0]], [p[1], shoulder[1]], [p[2], shoulder[2]],
                color="gray", alpha=alpha * 0.3, linewidth=1)

    # Torso
    ax.plot([hip[0], shoulder[0]], [hip[1], shoulder[1]], [hip[2], shoulder[2]],
            color="gray", alpha=alpha * 0.3, linewidth=1.5)

    if title:
        ax.set_title(title, fontsize=10)


def plot_poses_grid(
    samples: List[RobotPoseSample],
    title: str = "Generated Robot Poses",
    max_plots: int = 16,
    save_path: Optional[str] = None,
):
    """Plot multiple poses in a grid."""
    n = min(len(samples), max_plots)
    cols = min(4, n)
    rows = (n + cols - 1) // cols

    fig = plt.figure(figsize=(5 * cols, 5 * rows))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    for i in range(n):
        ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
        plot_single_pose(ax, samples[i], title=f"Sample {i}")

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_xlim(-0.8, 0.8)
        ax.set_ylim(-0.8, 0.8)
        ax.set_zlim(-0.1, 1.5)

        if i == 0:
            ax.legend(fontsize=6, loc="upper right")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved plot to {save_path}")

    plt.close()


def plot_conditional_comparison(
    condition_sample: RobotPoseSample,
    generated_samples: List[RobotPoseSample],
    conditioned_effectors: List[str],
    title: str = "Conditional Generation",
    save_path: Optional[str] = None,
):
    """
    Plot conditioned vs generated poses side by side.
    Shows the conditioned effectors highlighted and generated ones overlaid.
    """
    n_gen = min(len(generated_samples), 8)

    fig = plt.figure(figsize=(18, 6))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # Plot 1: Condition only
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    ax1.set_title("Condition (given effectors)", fontsize=10)
    for name in conditioned_effectors:
        ee = condition_sample.get_effector(name)
        ax1.scatter(
            ee.position[0], ee.position[1], ee.position[2],
            c=COLORS[name], marker="*", s=200, edgecolors="black", linewidths=1,
            label=f"{name} (given)",
        )
    ax1.legend(fontsize=7)
    ax1.set_xlabel("X"); ax1.set_ylabel("Y"); ax1.set_zlabel("Z")
    ax1.set_xlim(-0.8, 0.8); ax1.set_ylim(-0.8, 0.8); ax1.set_zlim(-0.1, 1.5)

    # Plot 2: All generated samples overlaid
    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    ax2.set_title(f"Generated ({n_gen} samples overlaid)", fontsize=10)
    for i, sample in enumerate(generated_samples[:n_gen]):
        alpha = 0.3 + 0.7 * (i == 0)
        plot_single_pose(ax2, sample, alpha=alpha)
    ax2.set_xlabel("X"); ax2.set_ylabel("Y"); ax2.set_zlabel("Z")
    ax2.set_xlim(-0.8, 0.8); ax2.set_ylim(-0.8, 0.8); ax2.set_zlim(-0.1, 1.5)

    # Plot 3: Best sample with condition highlighted
    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    ax3.set_title("Best sample + condition", fontsize=10)
    if generated_samples:
        plot_single_pose(ax3, generated_samples[0])
        # Highlight conditioned effectors
        for name in conditioned_effectors:
            ee = condition_sample.get_effector(name)
            ax3.scatter(
                ee.position[0], ee.position[1], ee.position[2],
                c="yellow", marker="*", s=300, edgecolors="red", linewidths=2,
                zorder=10,
            )
    ax3.set_xlabel("X"); ax3.set_ylabel("Y"); ax3.set_zlabel("Z")
    ax3.set_xlim(-0.8, 0.8); ax3.set_ylim(-0.8, 0.8); ax3.set_zlim(-0.1, 1.5)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved plot to {save_path}")

    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Visualize robot poses")
    parser.add_argument("--input", type=str, required=True, help="JSON file with pose samples")
    parser.add_argument("--output", type=str, default="outputs/poses_plot.png", help="Output image path")
    parser.add_argument("--max_plots", type=int, default=16, help="Maximum number of poses to plot")
    parser.add_argument("--title", type=str, default="Robot Poses", help="Plot title")
    args = parser.parse_args()

    with open(args.input, "r") as f:
        records = json.load(f)

    samples = [RobotPoseSample.from_dict(r) for r in records]
    print(f"Loaded {len(samples)} samples from {args.input}")

    plot_poses_grid(samples, title=args.title, max_plots=args.max_plots, save_path=args.output)


if __name__ == "__main__":
    main()
