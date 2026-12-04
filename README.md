<div align="center">

# Next-WAM

<h3>Any-to-any World Action Model for Robotic Manipulation</h3>

<p>
  Dongming Wu, Xilin He, Yijia Fan, Hangjian Ye, Jiaxu Wang, Ryan Ji, Shuo Jiang,<br/>
  Runwei Guan, Peiwen Sun, Fei Zhou, Chuang Yu, Mingxing Wen, Xiangyu Yue
</p>

<p>
  <a href="https://arxiv.org/abs/2612.05971"><img src="https://img.shields.io/badge/arXiv-2612.05971-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://huggingface.co/wudongming/NextWAM-LIBERO"><img src="https://img.shields.io/badge/Hugging%20Face-NextWAM--LIBERO-FFD21E?logo=huggingface&logoColor=FFD21E" alt="Hugging Face"></a>
</p>

</div>

---

**Next-WAM** is an any-to-any World Action Model for robotic manipulation that unifies multimodal understanding, future visual prediction, and continuous action generation. This repository provides the LIBERO training code and recipe behind our **98.4%** success rate—trained without additional embodied pretraining.

## News

- **[2026/12]** Released our [paper](https://arxiv.org/abs/2612.05971), LIBERO training code, and [checkpoint](https://huggingface.co/wudongming/NextWAM-LIBERO).

## Overview

<div align="center">
  <img src="docs/assets/architecture.png" alt="Unified Three-Expert MoT Architecture of Next-WAM." width="96%">
</div>

Next-WAM adopts a **Unified Three-Expert Mixture-of-Transformers (MoT)** architecture:

- **Understanding Expert** (`Lance 3B` + frozen `Qwen2.5-VL-ViT`): encodes language instructions and observed images, and supports subtask text reasoning.
- **Generation Expert** (`Lance 3B` + frozen `Wan2.2 VAE`): predicts future visual latents via flow matching as auxiliary world-model supervision.
- **Action Expert** (`ActionDiT`, 382M params): denoises continuous action chunks conditioned on observed context and robot proprioception.

The three experts communicate through layer-wise **Masked Joint Attention**. Because future-image tokens are masked out of the action stream (`mot_action_attends=condition`), visual prediction supervises control representations during training without requiring future image generation during closed-loop inference.

## Repository Structure

```text
NextWAM/
├── configs/
│   ├── train.yaml                     # Base Hydra training configuration
│   ├── data/libero_2cam.yaml          # Dual-camera LIBERO LeRobot dataset config
│   ├── model/
│   │   ├── nextwam.yaml               # Next-WAM (Lance 3B + 382M ActionDiT) model config
│   │   └── fastwam*.yaml              # FastWAM baseline model configs
│   └── task/
│       ├── nextwam_libero_984.yaml    # Official Next-WAM LIBERO training recipe (98.4%)
│       └── libero_*_2cam224_1e-4.yaml # FastWAM baseline task recipes
├── docs/
│   ├── assets/architecture.png        # Model architecture diagram
│   └── training.md                    # Detailed training & reproduction notes
├── scripts/
│   ├── train.py                       # Hydra training entrypoint
│   ├── train_nextwam_libero.sh        # 8-GPU launcher for Next-WAM on LIBERO
│   ├── train_zero1.sh                 # Generic single/multi-node DeepSpeed ZeRO-1 launcher
│   ├── accelerate_configs/            # Accelerate DeepSpeed ZeRO-1 config
│   └── ds_configs/                    # DeepSpeed ZeRO-1 JSON config
└── src/
    ├── nextwam/                       # Next-WAM model, runtime, and Lance MoT integration
    └── fastwam/                       # Trainer, LeRobot data pipeline, ActionDiT, and FastWAM baselines
```

## Getting Started

### 1. Installation

```bash
git clone https://github.com/wudongming97/NextWAM.git
cd NextWAM

uv venv --python 3.10
source .venv/bin/activate

uv pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match -e .
uv pip install ninja setuptools wheel
uv pip install 'flash-attn>=2.7,<3' --no-build-isolation
```

### 2. Prepare LIBERO Demonstrations

Download and extract the four LIBERO LeRobot suites from [`yuanty/LIBERO-fastwam`](https://huggingface.co/datasets/yuanty/LIBERO-fastwam) under `data/libero_mujoco3.3.2/` (configured in [`configs/data/libero_2cam.yaml`](configs/data/libero_2cam.yaml)):

```text
data/libero_mujoco3.3.2/
├── libero_spatial_no_noops_lerobot/
├── libero_object_no_noops_lerobot/
├── libero_goal_no_noops_lerobot/
└── libero_10_no_noops_lerobot/
```

### 3. Download Pretrained Weights

Download the `Lance 3B` backbone, `Qwen2.5-VL-ViT`, and `Wan2.2` VAE from [`bytedance-research/Lance`](https://huggingface.co/bytedance-research/Lance) (matching [`configs/model/nextwam.yaml`](configs/model/nextwam.yaml)):

```bash
huggingface-cli download bytedance-research/Lance \
  --include 'Lance_3B/*' 'Qwen2.5-VL-ViT/*' 'Wan2.2_VAE.pth' \
  --local-dir ./checkpoints/Lance
```

```text
checkpoints/Lance/
├── Lance_3B/
├── Qwen2.5-VL-ViT/
└── Wan2.2_VAE.pth
```

The 382M-parameter action expert is initialized automatically during training.

## Training

Run from the repository root:

```bash
# Launch 8-GPU BF16 + DeepSpeed ZeRO-1 training (disable W&B for local logging)
bash scripts/train_nextwam_libero.sh wandb.enabled=false

# Or keep the recipe's default Weights & Biases logging (project: NextWAM)
bash scripts/train_nextwam_libero.sh
```

Each run saves `config.yaml`, `dataset_stats.json` (keep paired with weights for evaluation), `train.log`, and `checkpoints/` (`weights/` and `state/`) to `runs/nextwam_libero_984/<RUN_ID>/`. See [`configs/task/nextwam_libero_984.yaml`](configs/task/nextwam_libero_984.yaml) and [`docs/training.md`](docs/training.md) for full recipe details and reproduction notes.

## Results

Success rates (%) on **LIBERO** across 40 tasks (50 trials per task, 2,000 rollouts total), without additional embodied pretraining:

| Method | Spatial | Object | Goal | Long | Average | Checkpoint | Recipe |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **Next-WAM** | 98.6 | 99.8 | 98.2 | 97.0 | **98.4** | [ckpt](https://huggingface.co/wudongming/NextWAM-LIBERO) | [`nextwam_libero_984.yaml`](configs/task/nextwam_libero_984.yaml) |

## Citation

```bibtex
@misc{wu2026nextwam,
  title         = {Next-WAM: Any-to-any World Action Model for Robotic Manipulation},
  author        = {Dongming Wu and Xilin He and Yijia Fan and Hangjian Ye and
                   Jiaxu Wang and Ryan Ji and Shuo Jiang and Runwei Guan and
                   Peiwen Sun and Fei Zhou and Chuang Yu and Mingxing Wen and Xiangyu Yue},
  year          = {2026},
  eprint        = {2612.05971},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.05971}
}
```

## Acknowledgements

This project builds on the following open-source works—we sincerely thank the authors for their contributions:

- [FastWAM](https://github.com/yuantianyuan01/FastWAM)
- [Lance](https://github.com/bytedance/Lance)
