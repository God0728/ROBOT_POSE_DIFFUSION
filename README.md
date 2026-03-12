# Robot Pose Diffusion: 平衡姿态生成扩散模型

**作者**: Manus AI
**日期**: 2026年3月10日

---

## 1. 项目概述

本项目实现了一个基于 **Denoising Diffusion Probabilistic Models (DDPM)** [1] 的条件生成模型，用于学习和生成满足物理平衡约束的机器人末端姿态。模型以机器人四个末端（双手、双脚）的姿态（7D位姿：3D位置 + 4D四元数）和接触状态（是否作为支撑点）作为输入数据，通过在潜在空间中学习数据的分布，能够生成全新的、物理上合理的平衡姿态。

核心亮点在于模型支持 **Classifier-Free Guidance (CFG)** [2] 条件生成。这意味着用户可以指定任意一部分末端执行器的姿态（例如，固定双脚的位置和姿态），模型将自动推断并生成其余末端（例如，双手）的姿态，以共同构成一个完整的、保持平衡的机器人姿态。这一功能在机器人任务规划、动画生成和人机交互等领域具有广泛的应用潜力。

### 主要特性

- **高维数据生成**: 直接在 28 维连续空间（4个末端 × 7D位姿）中进行扩散和生成。
- **灵活的条件生成**: 支持任意末端组合作为条件，实现“补全”式的姿态生成。
- **物理约束学习**: 模型隐式地学习了机器人保持静态平衡的物理约束（如支撑多边形和重心投影关系）。
- **模块化架构**: 代码结构清晰，分为数据处理、模型定义、训练和推理脚本，易于扩展和修改。
- **两种去噪网络**: 提供了基于 Transformer 和 MLP 的两种去噪网络架构，兼顾性能与效率。
- **端到端工作流**: 包含从合成数据生成、模型训练、条件/无条件采样到结果可视化的完整工作流。

## 2. 项目结构

项目采用模块化的代码结构，便于维护和扩展。

```
/home/ubuntu/robot_pose_diffusion/
├── configs/               # 配置文件 (YAML)
│   └── default.yaml
├── data/
│   ├── dataset.py         # PyTorch Dataset, 数据结构定义
│   ├── generate_synthetic.py # 合成数据生成脚本
│   └── __init__.py
├── models/
│   ├── denoiser.py        # 去噪网络 (Transformer, MLP)
│   ├── diffusion.py       # 扩散模型主体 (训练、采样逻辑)
│   ├── noise_schedule.py  # 噪声调度器
│   └── __init__.py
├── scripts/
│   ├── train.py           # 训练脚本
│   ├── sample.py          # 推理/采样脚本
│   └── test_e2e.py        # 端到端测试脚本
├── utils/
│   ├── guidance.py        # 条件生成辅助工具
│   └── __init__.py
├── visualization/
│   └── visualize.py       # 3D 可视化工具
├── checkpoints/           # 训练好的模型权重和 normalizer
├── outputs/               # 生成的姿态和可视化结果
└── README.md              # 本文档
```

## 3. 环境设置与安装

项目基于 PyTorch 实现，并依赖于少量科学计算和可视化库。我们已为您准备好所有环境。

### 依赖库

- `torch`, `torchvision`, `torchaudio`
- `numpy`, `scipy`
- `pyyaml`, `tqdm`, `einops`, `ema-pytorch`
- `matplotlib`

所有依赖均已安装在沙箱环境中。

## 4. 数据集

### 数据格式

模型使用的数据集可以是 `.json` 或 `.npz` 格式。每个样本代表一个完整的机器人平衡姿态，包含两部分信息：

1.  **`poses`**: 一个 `(N, 28)` 的数组，其中 `N` 是样本数量，`28` 代表4个末端的位姿数据拼接而成。顺序为 `[左脚, 右脚, 左手, 右手]`，每个末端为7维向量 `[px, py, pz, qw, qx, qy, qz]`。
2.  **`contacts`**: 一个 `(N, 4)` 的布尔数组，标记对应末端是否作为接触支撑点。

数据在加载时会进行 **per-dimension normalization**（按维度进行零均值单位方差归一化），以保证训练稳定性。归一化统计量（均值和标准差）会与模型一同保存。

### 合成数据生成

为了方便快速测试和演示，项目提供了一个合成数据生成脚本。该脚本可以生成大量物理上“大致合理”的平衡姿态，其原理是确保机器人的近似重心投影落在由接触点构成的支撑多边形内。

**使用方法**:

```bash
# 在项目根目录下运行
python data/generate_synthetic.py --num_samples 10000 --output data/synthetic_balance_poses.json
```

这会生成一个包含 10000 个样本的 `synthetic_balance_poses.json` 文件，可直接用于模型训练。

## 5. 模型训练

训练脚本 `scripts/train.py` 负责加载数据、配置模型并执行完整的训练循环。

**使用方法**:

```bash
# 使用默认配置和合成数据进行训练
python scripts/train.py \
    --config configs/default.yaml \
    --data dataset/balance_dataset_20260312_070726.json \
    --output_dir checkpoints/my_model
```

**关键训练参数** (可在 `configs/default.yaml` 中修改或通过命令行覆盖):

| 参数 | 描述 | 默认值 |
| :--- | :--- | :--- |
| `architecture` | 去噪网络架构 (`transformer` 或 `mlp`) | `transformer` |
| `num_epochs` | 训练轮数 | `1000` |
| `batch_size` | 批处理大小 | `256` |
| `learning_rate` | 学习率 | `0.0001` |
| `cfg_drop_prob` | Classifier-Free Guidance 的条件丢弃率 | `0.1` |

训练过程中，模型权重、EMA（Exponential Moving Average）模型权重、优化器状态和 normalizer 将被保存在指定的 `output_dir` 中。脚本会自动保存最新的、周期性的以及验证集上表现最佳的模型 (`checkpoint_best.pt`)。

## 6. 推理与姿态生成

训练完成后，使用 `scripts/sample.py` 脚本加载模型并生成新的姿态。该脚本支持多种生成模式。

### 6.1 无条件生成

从随机噪声开始，生成一个全新的、符合指定接触模式的平衡姿态。

**使用方法**:

```bash
python scripts/sample.py \
    --checkpoint checkpoints/my_model/checkpoint_best.pt \
    --mode unconditional \
    --contacts 1 1 0 0  # 接触模式: 双脚支撑
    --num_samples 16 \
    --output outputs/unconditional_poses.json
```

### 6.2 条件生成 (Classifier-Free Guidance)

这是本项目的核心功能。通过指定部分末端的姿态，模型可以生成其余部分的姿态来满足平衡约束。

**示例：给定双脚姿态，生成双手姿态**

```bash
python scripts/sample.py \
    --checkpoint checkpoints/my_model/checkpoint_best.pt \
    --mode feet_to_hands \
    --contacts 1 1 0 0 \
    --left_foot "0.0, 0.15, 0.0, 1.0, 0.0, 0.0, 0.0" \
    --right_foot "0.0, -0.15, 0.0, 1.0, 0.0, 0.0, 0.0" \
    --guidance_scale 3.0 \
    --num_samples 8 \
    --output outputs/conditional_poses.json
```

- `--guidance_scale`: 控制条件引导的强度。值越大，生成结果越贴近条件，但可能牺牲多样性。`1.0` 表示无引导。
- `--left_foot`, `--right_foot` 等参数接受一个包含7个浮点数的字符串。

### 6.3 自定义条件生成

你可以通过 `--mode custom` 并提供任意末端组合作为条件，例如只给定左手和右脚。

```bash
python scripts/sample.py \
    --checkpoint checkpoints/my_model/checkpoint_best.pt \
    --mode custom \
    --contacts 0 1 1 0 \
    --right_foot "..." \
    --left_hand "..." \
    --guidance_scale 4.0
```

## 7. 可视化

项目提供了 `visualization/visualize.py` 脚本，可以将生成的姿态（JSON文件）渲染为 3D 散点图，直观地展示末端执行器的空间位置和接触状态。

**使用方法**:

```bash
python visualization/visualize.py \
    --input outputs/conditional_poses.json \
    --output outputs/conditional_plot.png \
    --title "Conditional Pose Generation"
```

脚本会自动为不同的末端和接触状态选择不同的颜色和标记，并绘制近似的身体连接，以增强可读性。

**可视化示例**:

我们在端到端测试中生成了无条件和条件两种姿态的可视化结果。

- **无条件生成结果**: `outputs/test_unconditional.png`
- **条件生成结果 (给定双脚)**: `outputs/test_conditional.png`

## 8. 技术细节

### 去噪网络架构

模型的核心是预测给定带噪数据 `x_t` 和时间步 `t` 下所添加的噪声 `ε`。我们实现了两种架构：

1.  **TransformerDenoiser**: 将4个末端执行器视为4个独立的 Token，每个 Token 初始维度为7。通过一个 Transformer Encoder 对这些 Token 进行交叉注意力计算，从而捕捉末端之间的复杂空间关系。时间步 `t` 和接触/条件掩码 `c` 作为全局条件注入到每个 Transformer Block 的自适应层归一化（AdaLayerNorm）中。这种架构表达能力强，尤其适合学习部件间的依赖关系。

2.  **MLPDenoiser**: 一个简单的多层感知机（MLP）基线。它将28维的姿态向量、时间嵌入和条件嵌入拼接在一起，通过一系列全连接层直接预测28维的噪声。结构简单，训练速度快，但捕捉空间关系的能力相对较弱。

### Classifier-Free Guidance (CFG)

为了实现条件生成而无需训练一个额外的分类器模型，我们采用了 CFG 策略。在训练期间，我们以一定的概率（`cfg_drop_prob`）随机地将条件信息（即哪些末端是已知的）置空。这使得同一个模型既能进行无条件预测（`p(z|∅)`)，也能进行条件预测（`p(z|c)`）。

在采样时，最终的预测噪声 `ε_pred` 是无条件预测和有条件预测的线性组合：

> ε_pred = ε_uncond + s * (ε_cond - ε_uncond)

其中 `s` 就是 `guidance_scale`。当 `s > 1` 时，预测方向会朝着更符合条件 `c` 的方向进行调整。

## 9. 总结与展望

本项目成功实现了一个功能完备的机器人平衡姿态生成系统。通过结合扩散模型和无分类器引导，我们能够生成高质量、多样化且满足复杂物理约束的机器人姿态。该框架具有良好的可扩展性，未来可以应用于更复杂的动态场景（如行走、跳跃），或集成到更高层的运动规划与控制系统中。

---

### 参考文献

[1] Ho, J., Jain, A., & Abbeel, P. (2020). Denoising Diffusion Probabilistic Models. *Advances in Neural Information Processing Systems, 33*, 6840-6851.

[2] Ho, J., & Salimans, T. (2022). Classifier-Free Diffusion Guidance. *arXiv preprint arXiv:2207.12598*.
