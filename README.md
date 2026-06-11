# Toward Embodied Traffic Intelligence: Modeling the Evolution of Vehicle Interactions for UAV-Based Traffic Accident Detection

Research implementation for the manuscript **"Toward Embodied Traffic Intelligence: Modeling the Evolution of Vehicle Interactions for UAV-Based Traffic Accident Detection"**.

This repository implements an attention-enhanced dynamic spatio-temporal graph learning framework for traffic accident detection from UAV and surveillance videos. The method represents tracked vehicles as a time-evolving graph, models their interaction patterns with spatio-temporal graph convolutional learning, and uses spatial and temporal attention to focus on accident-relevant vehicles and moments.


## Highlights

- Dynamic vehicle interaction graph for time-varying traffic relations.
- Progressive ST-GCN backbone with temporal modeling, spatial interaction, and spatio-temporal fusion blocks.
- Spatial attention for critical traffic participants and temporal attention for key frames.
- Two-stage training strategy for accident-aware pretraining and cross-view adaptation.
- Reported result in the manuscript: F1-score 0.90, AUC 0.96, Recall 0.93.

## Repository Structure

```text
.
├── model.py                    # ProgressiveSTGCN and attention modules
├── train_common.py             # Dataset loader, metrics, train/eval helpers
├── train_stage1.py             # Stage-1 accident-aware pretraining
├── train_stage2.py             # Stage-2 metric-driven fine-tuning and test
├── evaluate.py                 # Checkpoint-only evaluation
├── profile_model.py            # Parameter, FLOPs, and latency profiling
├── requirements.txt
├── docs/
│   └── PAPER_SUMMARY.md        # Short paper-method summary
└── legacy/                     # Earlier experimental scripts
```

## Installation

Create an environment with Python 3.8 or newer, then install dependencies:

```bash
pip install -r requirements.txt
```

For CUDA builds, install the PyTorch wheel that matches your CUDA version from the official PyTorch installation guide before running the command above.

## Data Format

The training scripts expect processed `.pt` samples under split folders:

```text
data_root/
├── train/
│   ├── sample_0001.pt
│   └── ...
├── val/
└── test/
```

Each sample can be a dictionary or tuple/list. Dictionary samples should contain:

- `node_features` or `X` or `features` or `feat` or `input`
- `label` or `y` or `target`

Node features are converted to `[C, T, N]`, where `C` is the feature dimension, `T` is the temporal window length, and `N` is the number of tracked vehicles. The default node count is 40; shorter samples are zero-padded and longer samples are truncated.

Typical features are normalized vehicle coordinates and motion features extracted from detection/tracking pipelines such as YOLO + DeepSORT.

## Training

Stage 1 learns accident-sensitive interaction patterns from labeled accident data, such as TUM:

```bash
python train_stage1.py \
  --data_root ./data/tum \
  --num_nodes 40 \
  --batch_size 8 \
  --epochs 30 \
  --save_path checkpoints/stage1_loss_only.pth
```

Stage 2 fine-tunes from the Stage-1 checkpoint and selects the best model by validation F1-score:

```bash
python train_stage2.py \
  --data_root ./data/tum \
  --stage1_checkpoint checkpoints/stage1_loss_only.pth \
  --num_nodes 40 \
  --batch_size 8 \
  --epochs 50 \
  --save_path checkpoints/stage2_best_f1.pth
```

If a `test/` split exists, `train_stage2.py` automatically reports final test metrics after training.

## Evaluation

Evaluate an existing checkpoint without retraining:

```bash
python evaluate.py \
  --data_root ./data/tum \
  --checkpoint checkpoints/stage2_best_f1.pth \
  --split test
```

Metrics include Accuracy, Precision, Recall, F1-score, AUC, and BCE loss.

## Model Profiling

```bash
python profile_model.py \
  --checkpoint checkpoints/stage2_best_f1.pth \
  --batch_size 1 \
  --in_channels 3 \
  --frames 20 \
  --num_nodes 40
```

## Datasets

The paper uses:

- TUM Traffic Accid3nD dataset for accident-aware learning.
- VisDrone normal UAV traffic data for UAV-view distribution adaptation.
- SOTAD surveillance-view accident data for cross-view generalization.

Please download datasets from their official sources and follow their licenses. This repository does not include raw videos or processed data.

## Legacy Scripts

The `legacy/` directory contains earlier experiments and utility scripts kept for reference. The recommended reproducible path is:

```text
model.py -> train_stage1.py -> train_stage2.py -> evaluate.py
```

<!-- ## Citation

If this code helps your research, please cite the paper once it is published.

```bibtex
@article{he2026embodiedtraffic,
  title = {Toward Embodied Traffic Intelligence: Modeling the Evolution of Vehicle Interactions for UAV-Based Traffic Accident Detection},
  author = {He, Yue and Zhang, Xiaodong and Li, Leixiao and Wan, Jianxiong},
  journal = {Under review},
  year = {2026}
}

## License

This project is released under the MIT License.
