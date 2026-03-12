"""
Robot Pose Diffusion - Sampling / Inference Script

Generate new balanced robot poses using a trained diffusion model.

Supports:
  1. Unconditional generation
  2. Foot-conditioned generation (given feet, generate hands)
  3. Hand-conditioned generation (given hands, generate feet)
  4. Custom partial conditioning (any subset of effectors)

Usage:
    # Unconditional generation
    python scripts/sample.py --checkpoint checkpoints/checkpoint_best.pt \
        --mode unconditional --contacts 1 1 0 0 --num_samples 20

    # Given feet, generate hands
    python scripts/sample.py --checkpoint checkpoints/checkpoint_best.pt \
        --mode feet_to_hands \
        --left_foot "0.0, 0.15, 0.0, 1.0, 0.0, 0.0, 0.0" \
        --right_foot "0.0, -0.15, 0.0, 1.0, 0.0, 0.0, 0.0" \
        --contacts 1 1 0 0 \
        --guidance_scale 3.0 --num_samples 10

    # Custom conditioning from JSON
    python scripts/sample.py --checkpoint checkpoints/checkpoint_best.pt \
        --mode custom --condition_file condition.json \
        --guidance_scale 5.0
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import PoseNormalizer, RobotPoseSample
from models.diffusion import PoseDiffusionModel
from utils.guidance import ConditionalPoseGenerator, build_condition, decode_samples


def load_model(checkpoint_path: str, device: torch.device):
    """Load trained model and normalizer from checkpoint."""
    print(f"Loading checkpoint from {checkpoint_path}...")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    config = ckpt["config"]

    # Build model
    model = PoseDiffusionModel(config).to(device)

    # Load EMA weights (preferred) or regular weights
    if "ema_model_state_dict" in ckpt:
        model.load_state_dict(ckpt["ema_model_state_dict"])
        print("Loaded EMA model weights")
    else:
        model.load_state_dict(ckpt["model_state_dict"])
        print("Loaded model weights")

    model.eval()

    # Load normalizer
    ckpt_dir = os.path.dirname(checkpoint_path)
    normalizer_path = os.path.join(ckpt_dir, "normalizer.npz")
    normalizer = PoseNormalizer()
    normalizer.load(normalizer_path)
    print("Loaded normalizer")

    return model, normalizer, config


def parse_pose_string(s: str) -> list:
    """Parse a comma-separated pose string into a list of floats."""
    return [float(x.strip()) for x in s.split(",")]


def print_sample(sample: RobotPoseSample, idx: int = 0):
    """Pretty-print a pose sample."""
    print(f"\n--- Sample {idx} ---")
    for name in RobotPoseSample.EFFECTOR_NAMES:
        ee = sample.get_effector(name)
        contact_str = "CONTACT" if ee.is_contact else "free"
        pos_str = ", ".join(f"{v:7.4f}" for v in ee.position)
        quat_str = ", ".join(f"{v:7.4f}" for v in ee.quaternion)
        print(f"  {name:12s} [{contact_str:7s}]  pos=({pos_str})  quat=({quat_str})")


def main():
    parser = argparse.ArgumentParser(description="Sample from Robot Pose Diffusion Model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--mode", type=str, required=True,
                        choices=["unconditional", "feet_to_hands", "hands_to_feet", "custom"],
                        help="Generation mode")
    parser.add_argument("--contacts", type=int, nargs=4, default=[1, 1, 0, 0],
                        help="Contact flags [LF RF LH RH] (0 or 1)")
    parser.add_argument("--num_samples", type=int, default=10, help="Number of samples to generate")
    parser.add_argument("--guidance_scale", type=float, default=3.0, help="CFG guidance scale")
    parser.add_argument("--sampler", type=str, default="ddim", choices=["ddpm", "ddim"])
    parser.add_argument("--ddim_steps", type=int, default=50, help="DDIM sampling steps")
    parser.add_argument("--eta", type=float, default=0.0, help="DDIM eta (0=deterministic)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--output", type=str, default="outputs/generated_poses.json", help="Output file")

    # Conditioning inputs
    parser.add_argument("--left_foot", type=str, default=None, help="Left foot pose: px,py,pz,qw,qx,qy,qz")
    parser.add_argument("--right_foot", type=str, default=None, help="Right foot pose")
    parser.add_argument("--left_hand", type=str, default=None, help="Left hand pose")
    parser.add_argument("--right_hand", type=str, default=None, help="Right hand pose")
    parser.add_argument("--condition_file", type=str, default=None, help="JSON file with conditions")

    args = parser.parse_args()

    # Seed
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model, normalizer, config = load_model(args.checkpoint, device)

    # Create generator
    generator = ConditionalPoseGenerator(
        model=model,
        normalizer=normalizer,
        device=device,
        default_guidance_scale=args.guidance_scale,
        default_sampler=args.sampler,
        default_ddim_steps=args.ddim_steps,
    )

    contacts = [bool(c) for c in args.contacts]

    # Generate based on mode
    if args.mode == "unconditional":
        print(f"\nGenerating {args.num_samples} unconditional samples...")
        print(f"Contacts: {contacts}")
        samples = generator.generate_unconditional(
            contacts=contacts,
            num_samples=args.num_samples,
        )

    elif args.mode == "feet_to_hands":
        assert args.left_foot is not None and args.right_foot is not None, \
            "Must provide --left_foot and --right_foot for feet_to_hands mode"

        lf = parse_pose_string(args.left_foot)
        rf = parse_pose_string(args.right_foot)

        print(f"\nGenerating hands from given feet (guidance_scale={args.guidance_scale})...")
        print(f"Left foot:  {lf}")
        print(f"Right foot: {rf}")
        print(f"Contacts: {contacts}")

        samples = generator.generate_hands_from_feet(
            left_foot_pose=lf,
            right_foot_pose=rf,
            contacts=contacts,
            num_samples=args.num_samples,
            guidance_scale=args.guidance_scale,
        )

    elif args.mode == "hands_to_feet":
        assert args.left_hand is not None and args.right_hand is not None, \
            "Must provide --left_hand and --right_hand for hands_to_feet mode"

        lh = parse_pose_string(args.left_hand)
        rh = parse_pose_string(args.right_hand)

        print(f"\nGenerating feet from given hands (guidance_scale={args.guidance_scale})...")
        print(f"Left hand:  {lh}")
        print(f"Right hand: {rh}")
        print(f"Contacts: {contacts}")

        samples = generator.generate_feet_from_hands(
            left_hand_pose=lh,
            right_hand_pose=rh,
            contacts=contacts,
            num_samples=args.num_samples,
            guidance_scale=args.guidance_scale,
        )

    elif args.mode == "custom":
        # Build conditions from CLI args or file
        given = {}
        if args.condition_file:
            with open(args.condition_file, "r") as f:
                cond_data = json.load(f)
            given = cond_data.get("given", {})
            if "contacts" in cond_data:
                contacts = [bool(c) for c in cond_data["contacts"]]
        else:
            if args.left_foot:
                given["left_foot"] = parse_pose_string(args.left_foot)
            if args.right_foot:
                given["right_foot"] = parse_pose_string(args.right_foot)
            if args.left_hand:
                given["left_hand"] = parse_pose_string(args.left_hand)
            if args.right_hand:
                given["right_hand"] = parse_pose_string(args.right_hand)

        print(f"\nCustom conditional generation (guidance_scale={args.guidance_scale})...")
        print(f"Given effectors: {list(given.keys())}")
        print(f"Contacts: {contacts}")

        samples = generator.generate_conditional(
            given=given,
            contacts=contacts,
            num_samples=args.num_samples,
            guidance_scale=args.guidance_scale,
        )

    # Print results
    for i, sample in enumerate(samples[:5]):  # Print first 5
        print_sample(sample, i)

    if len(samples) > 5:
        print(f"\n... and {len(samples) - 5} more samples")

    # Save results
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)
    records = [s.to_dict() for s in samples]
    with open(args.output, "w") as f:
        json.dump(records, f, indent=2)
    print(f"\nSaved {len(records)} samples to {args.output}")


if __name__ == "__main__":
    main()
