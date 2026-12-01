# PoseDiff, re-examined

A self-contained, careful re-implementation of
[PoseDiff](docs/PoseDiff_arXiv2509.24591v1.pdf) (arXiv 2509.24591), a conditional diffusion model that
predicts 3D robot keypoints from a single RGB image, and a set of controlled experiments on where it
fails.

The paper was withdrawn by its authors on 30 Oct 2025 with the comment *"The experimental setup and
metrics lacks rigor, affecting the fairness of the comparisons."* Reading the paper, the likely issues
are a random 80/20 frame split of video sequences (near-duplicate frames in train and test) and
comparison against baselines that were trained on synthetic data and tested sim-to-real, while
PoseDiff trained on the real test distribution. This repository therefore trains only on DREAM's
synthetic training set and evaluates on the held-out synthetic test sets and the four real sets.

## Question 1: is depth (Z) ill-posed, or is it the global average pooling?

Earlier experiments found X and Y well constrained and Z not. The robot's morphology is fixed, so
depth should be recoverable from a single image with known intrinsics. Three explanations compete:

1. **Geometry.** Depth is inherently less observable than image-plane position.
2. **Representation.** Global average pooling of a frozen ImageNet ResNet discards the spatial layout
   (apparent size, foreshortening) that carries the depth signal.
3. **Cross-camera ambiguity.** Without intrinsics, the same image is consistent with a robot at
   different depths for different focal lengths.

What is measured:

| Diagnostic | What it separates |
|---|---|
| `scripts/geometry_floor.py` | Learning-free: bone-length rigidity, and the rigid-shape PnP floor (depth/lateral error ratio under 2D noise with the exact shape known). |
| Per-axis and ray-decomposed error | Depth error along the camera ray vs perpendicular to it. |
| `z_excess` | Model depth/lateral ratio divided by the geometric floor. Near 1: depth is as good as 2D accuracy allows. Well above 1: the model is not using shape and scale cues. |
| Best-fit ray scale `scale*`, `ADD@scale*` | The perspective size/distance ambiguity: a skeleton right in the image but at the wrong distance. |
| Bone-length error | Whether predictions respect the fixed morphology. |

Experiments (`configs/exp/`) vary one factor at a time on the same ResNet-50 feature map:

| Experiment | Pooling | Backbone | Head |
|---|---|---|---|
| `gap_frozen_diff` (paper) | global average | frozen | DDPM |
| `gap_ft_diff` | global average | fine-tuned | DDPM |
| `attn_frozen_diff` | per-keypoint attention + 2D pos. enc. | frozen | DDPM |
| `attn_ft_diff` | per-keypoint attention + 2D pos. enc. | fine-tuned | DDPM |
| `flatten_ft_diff` | none (grid flattened) | fine-tuned | DDPM |
| `gap_ft_reg`, `attn_ft_reg` | as above | fine-tuned | same U-Net, direct regression |

Results: see [docs/results.md](docs/results.md).

## Layout

```
src/posediff/
  config.py           typed config, YAML + dotted overrides
  data/dream.py       DREAM loader (NDDS format), cached index, letterboxing with exact intrinsics
  models/encoder.py   ResNet trunk + gap / flatten / attn pooling
  models/unet.py      FiLM-conditioned 1D U-Net
  models/diffusion.py DDPM (cosine schedule, epsilon prediction)
  models/posediff.py  the model; diffusion or regression head
  metrics.py          ADD, AUC, ray decomposition, scale ambiguity, PnP floor
  train.py, evaluate.py
scripts/              download, geometry floor, experiment queue, summary table
tests/                diffusion math, metrics, model shapes
```

## Usage

```bash
uv venv && uv pip install -e ".[dev]"
scripts/download_dream.sh ~/data/dream            # Panda subsets, ~11 GB (needs gdown)
pytest
python scripts/geometry_floor.py ~/data/dream
python -m posediff.train configs/base.yaml configs/exp/gap_frozen_diff.yaml
python -m posediff.evaluate runs/gap_frozen_diff/last.pt --max-frames 6000
python scripts/summarize.py runs
```
