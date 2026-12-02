# Results

Seed 0 unless stated (section 6 has three seeds), 8 epochs on `panda_synth_train_dr`, evaluated on up to 6000 evenly spaced frames per test set.
Errors in mm. "depth" is the error along the camera ray, "lateral" the error across it (medians).
`scale*` is the median per-frame scale along the rays that best fits the ground truth (1 = no size/distance bias).

## 1. Synthetic test set (`panda_synth_test_dr`)

| run | ADD | AUC | depth | lateral | bone error |
|---|---|---|---|---|---|
| gap_frozen_diff (paper setup) | 354.5 | 0.002 | 121 | 246 | 4.6 |
| attention_frozen_diff | 141.2 | 0.103 | 61 | 66 | 4.1 |
| gap_ft_diff | 46.3 | 0.559 | 20 | 21 | 4.3 |
| attention_ft_diff | 47.6 | 0.547 | 20 | 22 | 3.6 |
| flatten_ft_diff | 42.8 | 0.590 | 19 | 17 | 3.8 |
| gap_ft_reg | 43.7 | 0.579 | 19 | 23 | 9.4 |
| attention_ft_reg | 42.3 | 0.592 | 18 | 22 | 8.9 |

The mean training pose scores 388 mm. With a fine-tuned backbone, the pooling choice moves ADD by about 5 mm.
Depth error is no larger than lateral error, while a rigid-shape PnP fit with the same 2D noise would give depth
1.7 times lateral (`depth_excess` about 0.5, see `scripts/geometry_floor.py`). On the training camera, Z is not ill-posed.

## 2. Where position information lives

`scripts/probe_position.py`, on held-out `panda_synth_test_dr` frames:

![position probe](figures/position_probe.png)

- **Shift test**: shift the image right by dx and measure how far the predicted keypoints move when projected.
  1 means the prediction follows the robot, 0 means it ignores where the robot is.
- **Linear probe**: ridge regression from pooled features to the 2D keypoints. Fitted on 2000 frames, scored on another 2000.
  For comparison, always predicting the mean position gives 70 px.

| run | shift slope | probe, trunk GAP (px) | probe, head input (px) | saliency on hand (x uniform) |
|---|---|---|---|---|
| gap_frozen_diff | 0.06 | 67 | 62 | 1.9 |
| attention_frozen_diff | 0.84 | 67 | 38 | 3.5 |
| gap_ft_diff | 0.85 | 25 | 25 | 5.6 |
| attention_ft_diff | 0.81 | 26 | 26 | 5.7 |
| flatten_ft_diff | 0.93 | 41 | 26 | 6.1 |
| gap_frozen_dinov2_diff | 0.15 | 63 | 58 | 1.7 |
| attention_frozen_dinov2_diff | 0.85 | 63 | 31 | 5.2 |

- **Frozen ImageNet trunk with GAP:** position cannot be read linearly from the pooled features, and the prediction does not move when the robot moves.
  The saliency still lands on the robot, so the model reads the arm's appearance but not where it is.
  It samples skeletons from the prior.
- **Same frozen trunk with attention pooling:** the prediction follows the image (slope 0.84). The information is in the
  spatial feature map, and GAP is what throws it away.
- **Fine-tuned trunks:** they write position into their channel values, so it survives GAP (probe 25 px).
  This happens even when the pooling has its own position encoding (attention_ft).
  The flatten trunk relies on this less (41 px), because its pooling keeps the grid.

![saliency](figures/saliency.png)

The saliency is SmoothGrad of the predicted hand position. It is backpropagated through all 100 sampler steps with the sampler noise fixed.
The attention_ft "hand" query attends mid-arm, not at the hand: nothing in the training forces the queries to be specific to a keypoint.

## 3. Real cameras: the depth error is a focal-length mismatch

Training renders use fx = 320 px at 640 x 480. The real cameras use 400 px (azure), 525 px (kinect360) and 615 px (realsense, orb).
The network never sees the intrinsics, so it learns how big the arm looks at each distance for one lens only.
`evaluate.py --canonical-camera` resamples each test image into the training camera before inference: the image is scaled and shifted, and the border is padded black.

ADD (mm) and `scale*` as captured, and resampled to the training camera:

| run | camera | ADD as captured | ADD resampled | scale* as captured | scale* resampled |
|---|---|---|---|---|---|
| gap_ft_diff | azure | 181.5 | 57.9 | 1.19 | 1.01 |
| gap_ft_diff | kinect360 | 382.8 | 78.7 | 1.41 | 1.02 |
| gap_ft_diff | realsense | 554.8 | 89.1 | 1.63 | 1.04 |
| gap_ft_diff | orb | 575.1 | 189.6 | 1.63 | 1.04 |
| attention_ft_diff | azure | 174.3 | 55.6 | 1.18 | 1.00 |
| attention_ft_diff | kinect360 | 395.1 | 82.9 | 1.43 | 1.02 |
| attention_ft_diff | realsense | 558.7 | 82.6 | 1.64 | 1.02 |
| attention_ft_diff | orb | 573.6 | 164.4 | 1.62 | 1.01 |
| flatten_ft_diff | realsense | 580.6 | 92.1 | 1.69 | 1.02 |
| gap_ft_reg | realsense | 552.7 | 92.7 | 1.63 | 1.04 |

The full tables are in `runs/summary.md` and `runs/summary_canonical.md` (`scripts/summarize.py --eval-dir eval_canonical`).
Resampling removes the size/distance bias (`scale*` goes to about 1) and cuts real-camera ADD by 3–7 times, with no retraining.
After resampling, depth and lateral errors are comparable again (`depth_excess` 0.3–0.6).
What remains is mostly a 2D sim-to-real gap (3–9 px median reprojection error against about 4 px on synthetic data), and it is largest on orb.

## 4. A frozen DINOv2 backbone

Frozen DINOv2 ViT-B/14 with registers. Its patch tokens (a 17 x 23 grid at 238 x 322 input) go through the same pooling options.
ADD in mm. The real cameras are resampled to the training camera (`--canonical-camera`).

| run | test_dr | test_photo | azure | kinect360 | realsense | orb |
|---|---|---|---|---|---|---|
| gap_frozen_diff (ResNet-50) | 354.5 | 347.8 | 424.9 | 494.9 | 574.1 | 645.0 |
| gap_frozen_dinov2_diff | 329.1 | 318.8 | 391.3 | 492.1 | 472.6 | 488.4 |
| attention_frozen_diff (ResNet-50) | 141.2 | 123.4 | 189.8 | 324.0 | 273.8 | 333.9 |
| **attention_frozen_dinov2_diff** | 74.0 | 65.6 | 61.2 | 112.7 | 122.7 | **121.3** |
| attention_ft_diff (ResNet-50, fine-tuned) | 47.6 | 56.1 | 55.6 | 82.9 | 82.6 | 164.4 |
| gap_ft_diff (ResNet-50, fine-tuned) | 46.3 | 52.9 | 57.9 | 78.7 | 89.1 | 189.6 |
| flatten_ft_diff (ResNet-50, fine-tuned) | 42.8 | 47.9 | 53.5 | 79.6 | 92.1 | 147.0 |

- **DINOv2 averaged with GAP is as blind to position as averaged ResNet** (shift slope 0.15, 329 mm). Swapping the backbone does not fix the pooling problem.
- **Frozen DINOv2 with attention pooling halves the frozen-backbone error** (141 to 74 mm on synthetic), but it is still about 1.6 times worse than a fine-tuned ResNet there.
  The validation curve was still falling slowly at epoch 8 (78.0 to 77.5 mm).
- **On real images it transfers better.** Real-to-synthetic ADD ratio: 0.8 to 1.7 for frozen DINOv2, against 1.2 to 4.1 for fine-tuned ResNets.
  It is the best model on orb (121 mm against 147 to 190 mm), and orb is the set with the largest synthetic-to-real gap.
  On the other three cameras it is 3 to 40 mm behind, because of its weaker synthetic accuracy.
- **Cost:** training is no faster (about 180 img/s against 214 for fine-tuning ResNet-50 on the 4060).
  It would be faster only with cached features, which rules out per-step colour jitter.

DINOv3 (which has 2D RoPE inside the backbone) was not tried: its weights are gated on Hugging Face.

### Training the last 4 DINOv2 blocks

`attention_frozen_dinov2_top4_diff` trains the last 4 of the 12 blocks and the final layernorm at the backbone learning rate. The rest stays frozen.

| run | test_dr | test_photo | azure | kinect360 | realsense | orb |
|---|---|---|---|---|---|---|
| attention_frozen_dinov2_diff | 74.0 | 65.6 | 61.2 | 112.7 | 122.7 | 121.3 |
| **attention_frozen_dinov2_top4_diff** | **37.6** | **36.4** | **36.5** | **69.6** | **78.3** | **76.6** |
| flatten_ft_diff (ResNet-50, fine-tuned) | 42.8 | 47.9 | 53.5 | 79.6 | 92.1 | 147.0 |

It is the best keypoint model on every set. It keeps the frozen model's transfer to real images and closes the gap on synthetic data.

## 5. Predicting joint angles and the camera pose

`head.output=kinematics` swaps the 21 keypoint coordinates for a 16-dim vector:
the 7 joint angles, the base rotation in the camera frame (6D) and the base translation.
Keypoints come out of Panda forward kinematics (`src/posediff/kinematics`). Every prediction is therefore a valid arm with the right bone lengths.
The ground-truth base pose is a Kabsch fit of FK(joint angles) to the camera-frame keypoints.
`head.keypoint_loss_weight=1` adds a loss on the keypoints that FK produces ("+ FK loss"). For diffusion it is applied to the denoised estimate and weighted by alpha_bar_t.

ADD (mm; real cameras resampled to the training camera) and the errors on `test_dr` (seed 0; section 6 has three seeds).
Joint errors are taken modulo a full turn, since angles 360° apart give the same arm:

| run | test_dr | azure | kinect360 | realsense | orb | j1–j4 (deg) | j5 / j6 / j7 (deg) | base rot / trans |
|---|---|---|---|---|---|---|---|---|
| attention_ft_reg (keypoints) | 42.3 | 53.1 | 84.4 | 86.0 | 149.2 | | | |
| attention_ft_kin_reg | 56.9 | 89.4 | 98.9 | 96.5 | 155.9 | 5–8 | 16 / 15 / 71 | 4.2° / 29 mm |
| attention_ft_kin_fk_reg | 43.9 | 52.6 | 94.0 | 93.5 | 143.4 | 6–14 | 23 / 22 / 70 | 6.5° / 30 mm |
| attention_ft_diff (keypoints) | 47.6 | 55.6 | 82.9 | 82.6 | 164.4 | | | |
| attention_ft_kin_diff | 65.9 | 90.9 | 106.8 | 117.8 | 204.1 | 5–11 | 48 / 35 / 85 | 3.9° / 26 mm |
| attention_ft_kin_fk_diff | 62.7 | 78.0 | 101.6 | 103.7 | 175.8 | 8–21 | 46 / 34 / 84 | 8.8° / 44 mm |
| attention_frozen_dinov2_top4_diff (keypoints) | 37.6 | 36.5 | 69.6 | 78.3 | 76.6 | | | |
| **attention_frozen_dinov2_top4_kin_fk_reg** | **34.9** | 38.0 | **67.6** | **72.6** | 78.5 | 5–12 | 20 / 26 / 70 | 4.6° / 22 mm |
| attention_frozen_dinov2_top4_kin_fk_diff | 48.3 | 53.0 | 72.9 | 84.3 | 90.6 | 6–20 | 48 / 34 / 84 | 5.7° / 28 mm |

- **The FK loss brings regression back to keypoint accuracy** (56.9 to 43.9 mm against 42.3), and the output is now a valid arm with joint angles and a camera pose.
  Without it, the loss treats all 16 numbers alike, so it underweights the wrist joints that move the arm least.
- **Best model: DINOv2 top-4, joint-angle regression with the FK loss.** 34.9 mm on synthetic data, with the best or near-best real-camera ADD.
  It also gives the base pose to 4.6° / 22 mm (median).
- **Joint 7 is not learned** (70° for regression, about 84° for diffusion). It spins the hand about an axis through the hand keypoint,
  so no keypoint constrains it. Only the gripper's appearance could, and nothing in the loss asks for that.
- **The FK loss trades joints 1 and 3 for keypoint accuracy** (8 to 13–14°). When joint 2 is near zero the axes of joints 1 and 3 line up,
  and only their sum is visible in the keypoints.
- **Diffusion is worse at every setting**, mainly on the wrist (joint 5: 46–48° against 16–23°). The FK loss barely helps it (65.9 to 62.7 mm).
  The alpha_bar weighting gives the noisy steps little FK signal. The sampler then commits to one wrist configuration where regression averages.
  This explanation is a guess and has not been tested.

## 6. Three seeds

Seeds 0, 1 and 2 (`scripts/run_queue.sh experiment@seed`, `scripts/summarize_seeds.py`). ADD in mm, mean ± standard deviation over seeds.
Real cameras are resampled to the training camera. Joint and base errors are on `test_dr`.

| run | test_dr | azure | kinect360 | realsense | orb | joints (deg) | base rot / trans |
|---|---|---|---|---|---|---|---|
| attention_ft_reg (ResNet-50, keypoints) | 41.5 ± 0.6 | 50.2 ± 2.5 | 82.2 ± 9.4 | 84.9 ± 5.3 | 136.0 ± 9.9 | | |
| attention_ft_kin_fk_reg (ResNet-50, joint angles) | 43.6 ± 0.5 | 54.5 ± 2.1 | 88.1 ± 5.2 | 90.0 ± 4.9 | 135.2 ± 5.9 | 21.9 ± 0.2 | 6.4° / 30 mm |
| attention_frozen_dinov2_top4_diff (keypoints) | 38.1 ± 0.4 | **38.6** ± 1.6 | 69.9 ± 1.9 | 77.2 ± 2.9 | 78.2 ± 2.2 | | |
| attention_frozen_dinov2_top4_kin_fk_diff | 49.2 ± 0.7 | 54.0 ± 1.4 | 71.7 ± 2.0 | 85.5 ± 1.0 | 92.9 ± 2.1 | 31.0 ± 0.2 | 5.7° / 29 mm |
| **attention_frozen_dinov2_top4_kin_fk_reg** | **34.7** ± 0.1 | 39.3 ± 1.0 | 62.0 ± 4.1 | 70.9 ± 1.4 | 79.1 ± 1.0 | **21.3** ± 0.1 | **4.6° / 21 mm** |
| **attention_frozen_dinov2_top4_kin_fk_window_reg** | 37.0 ± 0.1 | 41.0 ± 1.3 | **57.6** ± 0.9 | **62.7** ± 2.0 | **78.6** ± 0.5 | 22.3 ± 0.1 | 5.2° / 24 mm |

Seed 0 of attention_ft_reg was trained on the other machine; its test_photo number is not in the table.

- **The rankings from single seeds hold.** The spread on synthetic data is 0.1 to 0.7 mm. On the real cameras it is 1 to 10 mm, largest for the fine-tuned ResNets.
- **DINOv2 with joint-angle regression is the best on synthetic data** (34.7 mm), ahead of DINOv2 keypoints (38.1) and the ResNet models (41.5 and 43.6).
- **Diffusion loses to regression** for the same backbone and output: 49.2 against 34.7 mm, and 31° against 21° mean joint error.

## 7. Training with the camera window

A real camera with a longer focal length, resampled into the training camera (section 3), fills only a centred window of the image.
The rest is black. `data.camera_window_probability=0.5` blacks out everything outside such a window on half the training frames.
The window is between 1 and 1/2.2 of the image (fx up to 700 px), and its centre moves by up to 3%. The labels do not change:
it is the same camera, seeing less.

Against the same model without it (section 6, three seeds each):

- **RealSense and Orb's camera (fx 615 px, the smallest window):** RealSense improves from 70.9 to 62.7 mm, beyond the seed spread. Orb is unchanged (79.1 and 78.6).
- **Kinect360 (fx 525 px):** 62.0 to 57.6 mm.
- **Azure (fx 400 px, nearly the training view):** 39.3 to 41.0 mm, within the spread.
- **Synthetic:** 34.7 to 37.0 mm, because half the training frames lose part of the image.

Orb shares RealSense's camera but does not improve. Its remaining error is the synthetic-to-real gap in appearance, not the camera.

## 8. Clips

`scripts/render_video.py` renders a sequence with the Panda's meshes (MuJoCo Menagerie, `scripts/download_panda_model.sh`).
The predicted arm is drawn over the image, and both arms are drawn head-on and isometric next to the camera.
The joint angles are plotted alongside. It needs a model with joint-angle output.

- `realsense_captured_vs_resampled.mp4`: the camera-window model, as captured and resampled. As captured, the predicted arm's
  sideways and vertical position in metres is about right, so it matches head-on. The isometric view shows it about half a metre
  too close to the camera, and in the image that nearer arm projects too large and misses the real one.
  The network assumes the training focal length: the arm looks bigger than it expects, so it puts it closer, and that keeps
  its metric x and y about right (section 3).
- `orb_best.mp4`: joints 1 to 5 follow the motion. Joint 6 follows it in part, and joint 7 stays flat while the real joint swings 80°.
- `realsense_diffusion_samples.mp4`: DINOv2 joint-angle diffusion with 10 samples per frame. The samples spread mostly at the wrist, and they change from frame to frame.

## Answer to "is Z ill-posed, and is it GAP?"

- **On the training camera, Z is not ill-posed.** Fine-tuned models get depth as accurately as lateral position.
- **GAP matters only with a frozen backbone (the paper's setup).** There it removes the robot's position entirely.
  Fine-tuning teaches the trunk to encode position in its channels, after which the pooling hardly matters.
- **The large Z error on real images is a focal-length mismatch.** Resampling to the training camera fixes most of it.
  A proper fix would normalise the camera at training time as well, or condition the model on the intrinsics.
- **Best overall:** DINOv2 with its last 4 blocks trained, predicting joint angles and the camera pose by regression with the FK loss
  (sections 5 and 6). Adding camera-window training (section 7) makes it the best on the narrow-lens real cameras.
  Diffusion never beat regression in these runs.

Caveats: one seed per run. The shift test fills the uncovered strip with black.
The canonical resampling adds a black border the network never saw in training. Despite that it helps a lot,
so the remaining real-camera error is probably slightly overstated.
