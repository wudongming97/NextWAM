# Training NextWAM on LIBERO

## 1. Install

Use Linux, Python 3.10, and BF16-capable NVIDIA GPUs. Building FlashAttention 2 requires a CUDA toolkit and C++ compiler compatible with the installed PyTorch build.

```bash
conda create -n nextwam python=3.10 -y
conda activate nextwam
python -m pip install -U pip setuptools wheel
python -m pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
python -m pip install ninja
python -m pip install 'flash-attn>=2.7,<3' --no-build-isolation
```

## 2. Prepare data and weights

Extract the four [LIBERO LeRobot archives](https://huggingface.co/datasets/yuanty/LIBERO-fastwam) under `data/libero_mujoco3.3.2/`. The loader expects one directory per suite.

```text
data/libero_mujoco3.3.2/
├── libero_spatial_no_noops_lerobot/
├── libero_object_no_noops_lerobot/
├── libero_goal_no_noops_lerobot/
└── libero_10_no_noops_lerobot/
```

Fetch the pretrained image backbone, vision encoder, and VAE. Training initializes the action expert separately. [Lance weights](https://huggingface.co/bytedance-research/Lance)

```bash
huggingface-cli download bytedance-research/Lance \
  --include 'Lance_3B/*' 'Qwen2.5-VL-ViT/*' 'Wan2.2_VAE.pth' \
  --local-dir ./checkpoints/Lance
```

## 3. Launch

Run from the repository root. The first command previews the resolved configuration. The second starts single-node training on eight GPUs with local logging. To enable the recipe’s default Weights & Biases logging, omit `wandb.enabled=false`.

```bash
python scripts/train.py task=nextwam_libero_984 --cfg job --resolve
bash scripts/train_nextwam_libero.sh wandb.enabled=false
```

The policy reads two 224 × 224 camera views and an 8-D proprioceptive state. It predicts 32 steps of 7-D actions. The recipe uses a global batch of 128 (8 GPUs × 8 samples × 2 accumulation steps) and trains for 10 epochs. Each run saves its resolved configuration, normalization statistics, and checkpoints under `runs/nextwam_libero_984/<RUN_ID>/`. [Model](../configs/model/nextwam.yaml) · [Training recipe](../configs/task/nextwam_libero_984.yaml)

<details>
<summary>Reproducing the reported score</summary>

The reported result comes from the August 25 run at step 21,700. Evaluation used 10 denoising steps and replanned after every 10 executed actions. This repository contains the reconstructed training recipe. The original trained weights and normalization statistics are separate artifacts. The historical runtime sets the training seed after model construction, so fresh runs with seed 42 can start from different action-expert weights.

</details>

## Code and weights

NextWAM builds on the FastWAM training framework and ActionDiT implementation by Tianyuan Yuan, Zibin Dong, Yicheng Liu, and Hang Zhao. Please cite their paper when using the baseline. The NextWAM image backbone and vision components come from ByteDance’s Lance. [FastWAM repository](https://github.com/yuantianyuan01/FastWAM) · [Fast-WAM paper](https://arxiv.org/abs/2603.16666) · [Lance repository](https://github.com/bytedance/Lance)

The [repository license file](../LICENSE) contains the MIT license and the Apache 2.0 terms for the corresponding third-party components. Datasets and external weights carry their respective providers’ terms.
