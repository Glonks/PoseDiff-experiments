# PoseDiff, re-examined

A re-implementation of
[PoseDiff](docs/PoseDiff_arXiv2509.24591v1.pdf) (arXiv 2509.24591), a conditional diffusion model that
predicts 3D robot keypoints from a single RGB image, and a set of controlled experiments on where it
fails.

The paper was withdrawn by its authors on 30 Oct 2025 with the comment *"The experimental setup and
metrics lacks rigor, affecting the fairness of the comparisons."* Likely issues for this can be
the random 80/20 frame split of video sequences (near-duplicate frames in train and test) and
comparison against baselines that were trained on synthetic data and tested sim-to-real, while
PoseDiff trained on the real test distribution. This repository therefore trains only on DREAM's
synthetic training set and evaluates on the held-out synthetic test sets and the four real sets.

![RealSense, as captured and resampled to the training camera](docs/videos/realsense_captured_vs_resampled.gif)

The best model (DINOv2 with its last 4 blocks trained, predicting joint angles and the camera pose) on a real RealSense
sequence. The predicted arm is in orange. As captured, it sits about half a metre too close to the camera: its sideways
and vertical position is right, so it matches the real arm in the head-on view, but in the image the nearer arm is drawn
too large and misses. Resampled to the training camera's focal length, it lands on the real arm in every view.
Full results are in [docs/results.md](docs/results.md).

## Question 1: is depth (Z) ill-posed?

Earlier experiments found X and Y well constrained, but not Z. The robot's morphology is fixed, so
depth should be recoverable from a single image with known intrinsics. There are three possible explanations:

1. **Geometry.** Depth is inherently less observable than image-plane position.
2. **Representation.** Global average pooling of a frozen ImageNet ResNet discards the spatial layout
   that carries the depth signal.
3. **Cross-camera ambiguity.** Without intrinsics, the same image is consistent with a robot at
   different depths for different focal lengths.

What is measured:

| Diagnostic | What it separates |
|---|---|
| `scripts/geometry_floor.py` | Learning-free: bone-length rigidity, and the rigid-shape PnP floor (depth/lateral error ratio under 2D noise with the exact shape known). |
| Per-axis and ray-decomposed error | Depth error along the camera ray vs perpendicular to it. |
| `depth_excess` | Model depth/lateral ratio divided by the geometric floor. Near 1: depth is as good as 2D accuracy allows. Well above 1: the model is not using shape and scale cues. |
| Best-fit ray scale `scale*`, `ADD@scale*` | The perspective size/distance ambiguity: a skeleton right in the image but at the wrong distance. |
| Bone-length error | Whether predictions respect the fixed morphology. |
| `evaluate.py --canonical-camera` | Resamples test images into the training camera: separates a focal-length mismatch from a real depth failure. |
| `scripts/probe_position.py` | Whether pooled features know where the robot is: image-shift test, linear probe of 2D position, saliency through the sampler. |

Experiments (`configs/experiment/`) vary one factor at a time on the same ResNet-50 feature map:

| Experiment | Pooling | Backbone | Head |
|---|---|---|---|
| `gap_frozen_diff` (paper) | global average | frozen | DDPM |
| `gap_ft_diff` | global average | fine-tuned | DDPM |
| `attention_frozen_diff` | per-keypoint attention + 2D pos. enc. | frozen | DDPM |
| `attention_ft_diff` | per-keypoint attention + 2D pos. enc. | fine-tuned | DDPM |
| `flatten_ft_diff` | none (grid flattened) | fine-tuned | DDPM |
| `gap_ft_reg`, `attention_ft_reg` | as above | fine-tuned | same U-Net, direct regression |

Results: see [docs/results.md](docs/results.md).

## Layout

```
configs/
  train.yaml                         Hydra entry config (defaults list, run directories)
  encoder/{gap,flatten,attention}.yaml
  head/{diffusion,regression}.yaml
  experiment/*.yaml                  one file per experiment in the table above
src/posediff/
  config.py                          typed schema for the YAML configs (Hydra structured configs)
  datasets/dream_dataset.py          DREAM loader (NDDS format), cached index, letterboxing with exact intrinsics
  models/pose_diff.py                the model, with a diffusion or a regression head
  models/components/image_encoder.py ResNet trunk with gap / flatten / attention pooling
  models/components/conditional_unet.py, film_residual_block.py, timestep_embedder.py, ddpm.py
  metrics.py                         ADD, AUC, ray decomposition, scale ambiguity, PnP floor
  train.py, evaluate.py
scripts/                             download, geometry floor, experiment queue, summary table
tests/                               diffusion math, metrics, model shapes, config composition
```

## Usage

### Setup

```bash
uv venv && uv pip install -e ".[dev]"
scripts/download_dream.sh ~/data/dream    # Panda subsets of DREAM, ~11 GB (needs gdown)
pytest
```

The data is read from `~/data/dream`. Elsewhere, add `data.root=<path>` to any training command.

### Train

Each experiment is a Hydra config in `configs/experiment/`. The run goes to `runs/<experiment>/`, with its config in `.hydra/`.

```bash
# the best model: DINOv2 (last 4 blocks trained), joint angles and camera pose, regression
python -m posediff.train experiment=attention_frozen_dinov2_top4_kin_fk_window_reg

# any setting can be overridden
python -m posediff.train experiment=attention_ft_diff train.num_epochs=4

# several seeds -> runs/<experiment>_seed1, _seed2
python -m posediff.train -m experiment=attention_ft_diff train.seed=1,2
```

To train and evaluate several experiments in a row (`@seed` is optional):

```bash
scripts/run_queue.sh gap_frozen_diff attention_ft_reg@1 attention_ft_reg@2
```

### Evaluate

```bash
# test sets as captured -> runs/<run>/eval/
python -m posediff.evaluate --checkpoint runs/<run>/last.pt

# real images resampled to the training camera -> runs/<run>/eval_canonical/
python -m posediff.evaluate --checkpoint runs/<run>/last.pt --canonical-camera
```

### Summaries and figures

```bash
python scripts/summarize.py [--eval-dir eval_canonical]   # one table over all runs -> runs/summary.md
python scripts/summarize_seeds.py                         # mean ± std over seeds -> runs/summary_seeds.md
python scripts/geometry_floor.py                          # depth error a rigid PnP fit would give
python scripts/probe_position.py                          # position probes and saliency -> docs/figures/
```

### Clips

These render the Panda's meshes at the true and predicted poses, for models that predict joint angles.

```bash
uv pip install -e ".[render]"
scripts/download_panda_model.sh ~/assets
python scripts/render_video.py \
    --checkpoint runs/attention_frozen_dinov2_top4_kin_fk_window_reg/last.pt \
    --output docs/videos/clip.mp4 \
    --start-frame 3136 \
    --compare-captured
```
