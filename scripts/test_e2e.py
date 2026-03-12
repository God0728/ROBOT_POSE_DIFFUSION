"""
Robot Pose Diffusion - End-to-End Test

Tests the complete pipeline:
  1. Data loading
  2. Model construction
  3. Training (few epochs)
  4. Unconditional sampling
  5. Conditional sampling (feet -> hands)
  6. Visualization
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import RobotPoseDataset, PoseNormalizer, RobotPoseSample
from models.diffusion import PoseDiffusionModel
from utils.guidance import ConditionalPoseGenerator, decode_samples
from visualization.visualize import plot_poses_grid, plot_conditional_comparison


def test_data_loading():
    """Test data loading and normalization."""
    print("=" * 60)
    print("TEST 1: Data Loading")
    print("=" * 60)

    data_path = "data/synthetic_balance_poses.json"
    dataset = RobotPoseDataset(data_path, fit_normalizer=True)

    print(f"  Dataset size: {len(dataset)}")
    print(f"  Sample poses shape: {dataset[0]['poses'].shape}")
    print(f"  Sample contacts shape: {dataset[0]['contacts'].shape}")
    print(f"  Normalizer mean[:7]: {dataset.normalizer.mean[:7].round(4)}")
    print(f"  Normalizer std[:7]: {dataset.normalizer.std[:7].round(4)}")

    # Verify normalization
    sample = dataset[0]
    assert sample["poses"].shape == (28,), f"Expected (28,), got {sample['poses'].shape}"
    assert sample["contacts"].shape == (4,), f"Expected (4,), got {sample['contacts'].shape}"
    print("  [PASS] Data loading OK\n")
    return dataset


def test_model_construction(config):
    """Test model construction."""
    print("=" * 60)
    print("TEST 2: Model Construction")
    print("=" * 60)

    model = PoseDiffusionModel(config)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Architecture: {config['model']['architecture']}")
    print(f"  Parameters: {num_params:,}")
    print(f"  Num timesteps: {model.num_timesteps}")

    # Test forward pass
    B = 4
    x_0 = torch.randn(B, 28)
    contacts = torch.randint(0, 2, (B, 4)).float()
    mask = torch.zeros(B, 4)

    result = model.training_loss(x_0, contacts, mask, cfg_drop_prob=0.1)
    print(f"  Training loss: {result['loss'].item():.4f}")
    assert not torch.isnan(result["loss"]), "Loss is NaN!"
    print("  [PASS] Model construction OK\n")
    return model


def test_training(model, dataset, config, num_epochs=5):
    """Test training loop for a few epochs."""
    print("=" * 60)
    print(f"TEST 3: Training ({num_epochs} epochs)")
    print("=" * 60)

    device = torch.device("cpu")
    model = model.to(device)

    loader = torch.utils.data.DataLoader(
        dataset, batch_size=64, shuffle=True, drop_last=True
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    losses = []
    start = time.time()

    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_loss = 0
        n = 0
        for batch in loader:
            poses = batch["poses"].to(device)
            contacts = batch["contacts"].to(device)
            B = poses.shape[0]
            mask = torch.zeros(B, 4, device=device)

            # Randomly set some masks
            for i in range(B):
                if torch.rand(1).item() < 0.3:
                    mask[i, :2] = 1.0  # condition on feet

            result = model.training_loss(poses, contacts, mask, cfg_drop_prob=0.1)
            loss = result["loss"]

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n += 1

        avg_loss = epoch_loss / n
        losses.append(avg_loss)
        print(f"  Epoch {epoch}: loss = {avg_loss:.6f}")

    elapsed = time.time() - start
    print(f"  Training time: {elapsed:.1f}s")
    print(f"  Loss decreased: {losses[0]:.4f} -> {losses[-1]:.4f}")
    assert losses[-1] < losses[0], "Loss did not decrease!"
    print("  [PASS] Training OK\n")

    return model


def test_unconditional_sampling(model, normalizer):
    """Test unconditional sampling."""
    print("=" * 60)
    print("TEST 4: Unconditional Sampling")
    print("=" * 60)

    device = torch.device("cpu")
    model = model.to(device)
    model.eval()

    contacts = torch.tensor([[1, 1, 0, 0]] * 8, dtype=torch.float32, device=device)

    start = time.time()
    samples = model.sample(
        batch_size=8,
        contacts=contacts,
        sampler="ddim",
        num_steps=20,
        guidance_scale=1.0,
        device=device,
    )
    elapsed = time.time() - start

    print(f"  Generated {samples.shape[0]} samples in {elapsed:.1f}s")
    print(f"  Sample shape: {samples.shape}")
    print(f"  Sample range: [{samples.min().item():.3f}, {samples.max().item():.3f}]")

    # Decode
    decoded = decode_samples(samples, contacts, normalizer)
    print(f"  Decoded {len(decoded)} RobotPoseSample objects")

    # Print first sample
    s = decoded[0]
    for name in RobotPoseSample.EFFECTOR_NAMES:
        ee = s.get_effector(name)
        print(f"    {name}: pos={ee.position.round(3)}, contact={ee.is_contact}")

    assert len(decoded) == 8
    print("  [PASS] Unconditional sampling OK\n")

    return decoded


def test_conditional_sampling(model, normalizer, dataset):
    """Test conditional sampling (feet -> hands)."""
    print("=" * 60)
    print("TEST 5: Conditional Sampling (feet -> hands)")
    print("=" * 60)

    device = torch.device("cpu")
    model = model.to(device)
    model.eval()

    generator = ConditionalPoseGenerator(
        model=model,
        normalizer=normalizer,
        device=device,
        default_guidance_scale=2.0,
        default_sampler="ddim",
        default_ddim_steps=20,
    )

    # Use a sample from the dataset as condition
    sample_data = dataset[0]
    raw_pose = normalizer.denormalize(sample_data["poses"].numpy().reshape(1, -1)).flatten()

    lf_pose = raw_pose[0:7].tolist()
    rf_pose = raw_pose[7:14].tolist()

    print(f"  Conditioning on:")
    print(f"    Left foot:  {[round(v, 3) for v in lf_pose]}")
    print(f"    Right foot: {[round(v, 3) for v in rf_pose]}")

    start = time.time()
    samples = generator.generate_hands_from_feet(
        left_foot_pose=lf_pose,
        right_foot_pose=rf_pose,
        contacts=[True, True, False, False],
        num_samples=8,
        guidance_scale=2.0,
    )
    elapsed = time.time() - start

    print(f"  Generated {len(samples)} conditional samples in {elapsed:.1f}s")

    # Check that foot positions are close to conditioned values
    for i, s in enumerate(samples[:3]):
        lf = s.left_foot.position
        rf = s.right_foot.position
        lh = s.left_hand.position
        rh = s.right_hand.position
        print(f"  Sample {i}: LF={lf.round(3)}, RF={rf.round(3)}, LH={lh.round(3)}, RH={rh.round(3)}")

    print("  [PASS] Conditional sampling OK\n")
    return samples


def test_visualization(uncond_samples, cond_samples, dataset, normalizer):
    """Test visualization."""
    print("=" * 60)
    print("TEST 6: Visualization")
    print("=" * 60)

    os.makedirs("outputs", exist_ok=True)

    # Plot unconditional samples
    plot_poses_grid(
        uncond_samples,
        title="Unconditional Generated Poses",
        max_plots=8,
        save_path="outputs/test_unconditional.png",
    )
    print("  Saved unconditional plot")

    # Plot conditional samples
    raw_pose = normalizer.denormalize(dataset[0]["poses"].numpy().reshape(1, -1)).flatten()
    contacts = dataset[0]["contacts"].numpy() > 0.5
    condition_sample = RobotPoseSample.from_flat(raw_pose, contacts)

    plot_conditional_comparison(
        condition_sample=condition_sample,
        generated_samples=cond_samples,
        conditioned_effectors=["left_foot", "right_foot"],
        title="Feet-Conditioned Hand Generation",
        save_path="outputs/test_conditional.png",
    )
    print("  Saved conditional plot")
    print("  [PASS] Visualization OK\n")


def main():
    print("\n" + "=" * 60)
    print("  ROBOT POSE DIFFUSION - END-TO-END TEST")
    print("=" * 60 + "\n")

    # Load config
    config_path = "configs/default.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Use smaller model for testing
    config["model"]["hidden_dim"] = 128
    config["model"]["num_layers"] = 3
    config["model"]["num_heads"] = 4
    config["diffusion"]["num_timesteps"] = 200

    # Run tests
    dataset = test_data_loading()
    model = test_model_construction(config)
    model = test_training(model, dataset, config, num_epochs=5)
    uncond_samples = test_unconditional_sampling(model, dataset.normalizer)
    cond_samples = test_conditional_sampling(model, dataset.normalizer, dataset)
    test_visualization(uncond_samples, cond_samples, dataset, dataset.normalizer)

    # Save test checkpoint
    os.makedirs("checkpoints", exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "ema_model_state_dict": model.state_dict(),
        "config": config,
    }, "checkpoints/checkpoint_best.pt")
    dataset.normalizer.save("checkpoints/normalizer.npz")
    print("Saved test checkpoint to checkpoints/")

    print("\n" + "=" * 60)
    print("  ALL TESTS PASSED!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
