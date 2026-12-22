# PW-II — RL-Based Dynamic Defense Against Adversarial Attacks

> **PSG Research Conclave 2026 — Best Paper**  
> *Reinforcement Learning Based Framework for Dynamic Defense in Adversarial Environments*

A PyTorch research framework that trains a **Double Dueling DQN** agent (with Prioritized Experience Replay) to dynamically select defensive image transformations per input image—preserving clean accuracy on medical ultrasound classification while significantly improving robustness against iterative adversarial attacks (BIM and PGD).

---

## How It Works

```
Input Image (Fetal Planes Ultrasound)
   │
   ├──► Base Classifier (EfficientNetB0_GCBAM, frozen during RL training)
   │
   ├──► State Extractor (defense/entropy.py) ──► 12-dim feature vector
   │      (pixel entropy, softmax confidence, prediction entropy,
   │       gradient magnitude, Laplacian noise/L∞, Sobel edge energy,
   │       local spatial variance, top-2 margin, top-3 cum. prob,
   │       global pixel std, DCT high/low frequency energy ratio)
   │
   ├──► Dueling Double DQN Agent (rl/dqn_agent.py)
   │      selects 1 of 10 defensive actions per image
   │
   └──► Dynamic Defense Execution (defense/rl_defense.py)
          (GPU-native filters + ThreadPoolExecutor JPEG)
          ──► Defended Image ──► Classifier Prediction
          ──► Dense Reward: 2 * P(correct_class) - 1
```

---

## Architecture & Modules

### 1. Core Classifier (`models/base_classifier.py`)
- **`EfficientNetB0_GCBAM`**: EfficientNet-B0 backbone enhanced with a **`GhostModule`** (lightweight feature generation) and a **`CBAM`** (Channel + Spatial Attention) block before classification.
- **Dataset**: HuggingFace `qingyuyang/Fetal_Planes_DB` via custom `HFFetalPlanesDataset` (grayscale conversion, RGB reconstruction, resizing, `[0, 1]` normalization, train/val/test split).
- **Training**: Adam optimizer, Cross-Entropy loss, `ReduceLROnPlateau` scheduler, checkpointing/resumption.

### 2. Adversarial Attacks (`attacks/`)
Built on `torchattacks`:
- `attacks/fgsm.py` — **FGSM** (single-step, `eps`)
- `attacks/bim.py` — **BIM** (iterative, no random start, `eps`, `alpha`, `steps`)
- `attacks/pgd.py` — **PGD** (iterative with random start, `eps`, `alpha`, `steps`, `random_start`)
- Each script supports clean Epoch 0 warm-up, AMP mixed precision, TensorBoard logging, and checkpointing.

### 3. Defense Space & State Extraction (`defense/`)
- **`defense/entropy.py`**: Computes a 12-dimensional batched state vector (`STATE_DIM=12`) capturing uncertainty, gradient sensitivity, noise, edges, and frequency content.
- **`defense/rl_defense.py`**: 10 discrete transformations (`DEFENSE_NAMES`):
  `none`, `gaussian_blur`, `gaussian_blur_5`, `jpeg_75`, `jpeg_50`, `median_blur`, `bit_depth_4`, `bit_depth_5`, `randomized_smoothing`, `adaptive_jpeg`.  
  GPU-native operations run batched on CUDA; CPU-bound JPEG operations run in parallel via `ThreadPoolExecutor`.

### 4. Reinforcement Learning Agent (`rl/`)
- **`DuelingDQN`**: Splits Q-value estimation into value `V(s)` and advantage `A(s, a)` streams.
- **`Double DQN` + `PrioritizedReplayBuffer` (PER)**: Samples high-TD-error transitions with importance-sampling weights, weighted Huber loss, gradient clipping, and cosine-annealed epsilon and learning-rate schedules.
- **`RLDefenseTrainer`** (`rl/train_rl.py`): Uses **multi-attack batching** (FGSM, BIM, PGD segments in the same step), an **FGSM warm-up phase**, and a **continuous softmax reward** (`2 * P(correct_class) - 1`).

### 5. Evaluation Suite (`evaluate.py`)
`FullEvaluator` benchmarks `clean`, `fgsm`, `bim`, and `pgd` against static defenses and the dynamic RL agent, computing:
- Overall & per-class accuracy, confusion matrices, and defense selection frequencies
- McNemar statistical significance tests (`rl` vs. each static defense)
- L₂ and L∞ perturbation statistics
- Plots saved to `eval_results/` (heatmaps, bar charts, attention maps, DQN loss, reward, epsilon decay) and structured metrics in `eval_results/summary_results.json`.

---

## Key Evaluation Results

From the local evaluation run recorded in `eval_results/summary_results.json`:

| Condition | No Defense | Gaussian | JPEG | Median | Bit-Depth | **RL Defense** |
|---|---:|---:|---:|---:|---:|---:|
| **Clean** | 71.11% | 72.69% | 71.56% | 70.65% | 71.11% | **71.78%** |
| **FGSM** (L∞ ≈ 0.0314) | 5.42% | 0.23% | 0.23% | 0.45% | 5.42% | 4.51% |
| **BIM** (L∞ ≈ 0.0313) | 0.23% | 0.23% | 0.23% | 0.23% | 0.23% | **24.83%** |
| **PGD** (L∞ ≈ 0.0314) | 0.23% | 0.45% | 0.45% | 0.23% | 0.23% | **29.57%** |

- **Statistical significance (McNemar's test, α = 0.05)**:
  - **BIM**: RL vs. all static baselines — χ² = 109.0, p < 0.001 (significant)
  - **PGD**: RL vs. all static baselines — χ² = 129.0–130.0, p < 0.001 (significant)
  - **FGSM**: RL significantly outperforms Gaussian/JPEG/Median (χ² = 18.0–19.0, p < 0.001); not significantly different from none/bit-depth (p = 0.206)
- **Adaptive behavior**: Under clean inputs the agent favors lighter transformations (`adaptive_jpeg` 46.7%, `bit_depth_5` 26.2%, `bit_depth_4` 16.9%); under FGSM it shifts to `randomized_smoothing` (58.9%); under BIM/PGD it combines `adaptive_jpeg` (67–70%) and `gaussian_blur_5` (29–32%).

> **Note**: This is research code evaluated on a specific ultrasound dataset and classifier configuration; it is not a clinical product.

---

## Project Structure

```
PW-II/
├── models/base_classifier.py    # EfficientNetB0_GCBAM + Fetal Planes HF loader
├── attacks/                     # fgsm.py, bim.py, pgd.py adversarial training scripts
├── defense/                     # entropy.py (12-dim state), rl_defense.py (10 actions)
├── rl/                          # dqn_agent.py, replay_buffer.py, train_rl.py
├── train_classifier.py          # Step 1: train base classifier
├── train_rl_defense.py          # Step 2: train Double Dueling DQN agent
├── evaluate.py                  # Step 3: benchmark & plot results
├── eval_results/                # Plots, TensorBoard logs, summary_results.json
├── rl_defense_out/              # Saved RL checkpoints & logs
├── project_summary.md           # Detailed module notes
├── report.txt                   # Module implementation report (Feb 2026)
└── requirements.txt
```

---

## Quick Start

```bash
pip install -r requirements.txt

# Step 1 — Train the base classifier (saves model_weights.pt)
python train_classifier.py --epochs 15

# (Optional) Adversarially train with PGD / BIM / FGSM via scripts in attacks/

# Step 2 — Train the RL defense agent (requires model_weights.pt)
python train_rl_defense.py --classifier_weights model_weights.pt --epochs 30

# Step 3 — Evaluate against static defenses across clean/FGSM/BIM/PGD
python evaluate.py --classifier_weights model_weights.pt --rl_agent_path rl_defense_out/rl_agent_final.pth
```

See [`project_summary.md`](./project_summary.md) and [`report.txt`](./report.txt) for additional module-level notes.
