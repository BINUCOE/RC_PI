---
venue: IROS
year: 2026
repo: BINUCOE__RC_PI
url: https://github.com/BINUCOE/RC_PI
commit: 9da2430
paper: Learning Attractor Dynamics via Reservoir Computing for Efficient and Robust Path Integration
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/ (run_demo.sh, common.py, evaluate.py, timing.py, smoke_main.py, variants.py, suggested_change.patch)
base_image: python:3.11-slim-bookworm
gpu_required: "no"
data: bundled recordings (KITTI_00, KITTI_07, Self); synthetic images for the start-up test only
demo: tests the released reservoir networks on the bundled recordings, times them against the bundled attractor networks, and starts main.py on synthetic images
run_command: docker build -t osrr/binucoe__rc_pi:demo . && docker run --rm --init --network none -e NVIDIA_VISIBLE_DEVICES=void osrr/binucoe__rc_pi:demo
result: partial
result_detail: "Table I (ATE) not testable (no images). main.py as published stops at the first frame (imresize undefined); it ends on synthetic images with our stand-in. Released networks: held-out R2 0.67-0.9999 against the attractor states, 0/12 cases meet our criterion; the deployed classes do not track heading or position (0/9, median error 31-87 deg after the best rotation). Both networks together take 0.39-0.50 of the attractor networks' time per step, but the heading network alone is about 2 times slower"
fixes: "reservoirpy 0.3.13.post1 instead of the pinned 0.4.1 (released pickles do not load); jax 0.8.1 pinned for brainpy 2.7.6; scikit-learn added; torch.load mapped to the CPU; stand-in for the undefined imresize (start-up test only)"
image_size: 1.9 GB
build_minutes: 2
work_minutes: 20
date: "2026-12-27"
---

## Summary

RC_PI replaces the head-direction (HDC) and grid-cell (GC) attractor networks (CANN) of NeuroSLAM with echo state networks (ESN) and a small MLP decoder. The accuracy table of the paper cannot be tested: the images are not available. We tested the released networks on the recordings bundled with the code, without any training. The networks load and run, and together they are faster than the bundled CANNs. In the published code, however, their decoded output does not follow the heading or position given to them. The label `partial` rests on the timing and on a start-up test that needed a function written by us.

## Repository

- `main.py` runs the pipeline from images and reports only time. It has no ATE code, no NeuroSLAM baseline and no robustness (noise) test.
- `model/reservoir.py`, `model/reservoir_mlp.py`: training scripts (not run). `model/<dataset>/`: released weights.
- `Data/`: recorded yaw and position, CANN states, decoder targets.
- Not available: KITTI images (the official page asks for a login; not fetched) and the self-collected images (no link in the repository or in the organisation's repository list). We found no open copy of the paper, so its text was not read; the tables are those in `images/`.

## Steps

1. Read the code and the bundled text files. The criterion was written at 23:16, before any run of the networks.
2. `requirements.txt` installs, but the released ESN files fail with the pinned reservoirpy 0.4.1: `Can't get attribute 'forward' on <module 'reservoirpy.model'>`. They load with 0.3.13.post1.
3. brainpy 2.7.6 does not import with the current JAX (`jax.numpy.fix was deprecated`), nor with 0.8.3; 0.8.1 works.
4. The MLP weights are stored for `cuda:0` and the classes call `torch.load` without `map_location` inside a `try` that only prints the error. By reading the code, without a GPU they would go on with random weights. Our scripts map the weights to the CPU; the loaded weights were compared with the files.
5. `main.py` stops at the first frame: `NameError: name 'imresize' is not defined`. No file defines or imports it; both odometry and both template modules call it. For the start-up test we supplied an equivalent of the old `scipy.misc.imresize`.

## Result

Criterion C1: released ESN on the last 20 % of each recording (the authors' held-out part), against the CANN states. Pass = R2 >= 0.99 and RMSE below both baselines.

| Dataset | HDC R2 | GC x | GC y | GC z (input constant) |
|---|---|---|---|---|
| KITTI_00 | 0.991 | 0.983 | 0.991 | 0.9999 |
| KITTI_07 | 0.671 | 0.929 | 0.954 | 0.9998 |
| Self | 0.9999 | 0.981 | 0.974 | 0.993 |

R2 >= 0.99 in 6 of 12. The RMSE is below that of the input times a constant in 7 of 12, and never below that of persistence, so 0 of 12 pass. Persistence is a hard baseline: it uses the true previous CANN state, which the ESN does not get. Without it, 4 of 12 would pass. `CANN1D` regenerates the bundled KITTI_07 heading states to 1.3e-5, so the HDC input we rebuilt is right.

C2: released MLP on the authors' random 20 % split (neighbouring samples are in the training part). Pass = median error <= 10 deg.
- Inputs standardised as in training: only Self heading passes (5.2 deg; constant output 21.3). Many targets are vectors close to zero, whose angle means little. R2 of the sin/cos values is 0.72, 0.88, 0.70 for heading and 0.14, 0.57, 0.21 for position (KITTI_00, KITTI_07, Self).
- Raw inputs, as in the deployed classes: 0 of 12 pass, and R2 is between -10 and -2060. The scaler was not released and the classes do not apply one.

C3: the deployed classes driven step by step with the recorded motion, whole sequence, no visual correction. Median circular error after the best constant rotation, in degrees (one cell = 10 deg); in brackets, the best constant output. Pure summation of the inputs is exact here by definition.

| Dataset | heading | grid x | grid y |
|---|---|---|---|
| KITTI_00 | 57 (70) | 87 (87) | 62 (48) |
| KITTI_07 | 47 (59) | 85 (85) | 31 (32) |
| Self | 60 (72) | 85 (87) | 67 (79) |

0 of 9 pass. On the last 20 % some errors are small (for example 0.6 deg for KITTI_07 heading), but there the motion is almost nil and a constant does about as well. Likely causes, read in the code (tested later, see "Test of this branch"):
- the MLP gets raw instead of standardised inputs;
- the classes feed radians to an encoder in degrees with cells 10 deg apart and width 0.5. Its largest activation (of 10) is below 0.01 in 41-58 % of the heading steps and 85 % of the grid x steps;
- the GC network was trained on 36 cells of one axis but gets 12 cells for each of three axes;
- the recorded KITTI yaw used for training is in degrees, while `main.py` passes radians.

C4: median time per step on two CPUs, load about 1.7 (two runs).

| | reservoir | CANN | ratio |
|---|---|---|---|
| HDC | 0.98 / 0.67 ms | 0.43 / 0.34 ms | 2.26 / 1.98 |
| GC | 0.95 / 0.77 ms | 3.46 / 3.34 ms | 0.28 / 0.23 |
| both | | | 0.50 / 0.39 |

The CANNs are the authors' brainpy versions, compiled with JAX, not the NeuroSLAM baseline of the paper. Table II (whole frame, 32-60 % less time on the PC) is therefore only context.

C5: with our `imresize`, `main.py` ended on 24 synthetic images per dataset, 5 runs each. This says nothing about accuracy.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/BINUCOE__RC_PI.git
cd BINUCOE__RC_PI
docker build -t osrr/binucoe__rc_pi:demo .
docker run --rm --init --network none -e NVIDIA_VISIBLE_DEVICES=void osrr/binucoe__rc_pi:demo
```

Add `-e AS_PUBLISHED=1` and the command `python docker/smoke_main.py` to see `main.py` fail without the stand-in.

## Limitations / notes

- Table I, the robustness claim and the edge-device times were not tested.
- In the full pipeline, visual templates correct the networks, and the experience map also uses the odometry directly. C3 therefore does not show that the trajectories of the paper are wrong; it shows that these networks, as published, do not integrate the path by themselves.
- Height and z are always zero in the recordings, so they were not judged in C3.
- The criterion asks that `main.py` starts and ends; this holds only with our stand-in. C4 holds for GC and for the sum, not for HDC. A stricter reading would give `failed`.
- The ESN files are Python pickles: load them only in a container without network.

## Reviewer note (2026-12-27)

all C1 R2 values and all C3 errors were recomputed with separate code from the saved outputs and the bundled recordings, and agree with the tables. Confirmed in the source: `imresize` is never defined or imported, the encoder works in degrees while `main.py` passes radians, and the training scripts standardise the MLP input while the deployed classes do not. `partial` follows the rule written beforehand; it only means that the released networks load, run after small repairs and are together faster than the bundled attractor networks. No accuracy result of the paper is confirmed.

## Test of this branch (2026-12-28)

Second computer, CPU only, 2 cores, no network, load about 10. Upstream was still at 9da2430. C1, C2, C3 and C5 gave the values above. The criteria were not changed; the demo now prints how many cases pass: C1 0 of 12, C2 1 of 12, C3 0 of 9, all NOT MET.

**C4 here:** HDC 0.36 against 0.20 ms (ratio 1.84), GC 0.41 against 2.56 ms (0.16), both 0.28. A second run, from a fresh clone of this branch, gave 2.07, 0.15 and 0.27, and the same values for C1, C2 and C3.

**Causes, tested one by one without training** (`docker/variants.py`, written after the criteria; the scaler is recomputed from the bundled states and the split of the training script). Median heading error in degrees over the whole recording, without any rotation:

| Encoder | Decoder | KITTI_00 | KITTI_07 |
|---|---|---|---|
| radians, width 0.5 (as published) | released MLP | 109.5 | 118.9 |
| radians, width 0.5 | MLP with scaler | 119.0 | 97.5 |
| degrees, width 0.5 | released MLP | 86.4 | 108.6 |
| degrees, width 10 (as in training) | released MLP | 115.0 | 129.8 |
| degrees, width 10 | MLP with scaler | 53.0 | 48.0 |
| degrees, width 10 | `decoder_in_math` of `utils/func.py` | 2.1 | 2.1 |

- No single change is enough. The units, the width and the decoder must change together.
- The MLP does learn its targets: with the training units and the scaler it is 6.5 and 2.2 degrees from the target angle, where the target vector is longer than 0.5. But the targets in `yaw_sum_sin_cos.txt` only cover about -44 to 49 degrees there, and are zero in 41 % (KITTI_00), 73 % (KITTI_07) and 15 % (Self) of the samples. So this MLP cannot give the heading of a full turn.
- Self: its network was trained with the yaw in radians given to the encoder in degrees (1.6 to 13.4). Used in the same way (width 10, `decoder_in_math`, output read as radians) the error is 2.3 degrees.

**With `docker/suggested_change.patch`**, which also gives each grid axis its own copy of the network with 36 cells, the test C3 becomes (median error; in brackets after the best rotation):

| Recording | Networks | heading | grid x | grid y |
|---|---|---|---|---|
| KITTI_00 | KITTI_00 | 2.1 (2.1) | 62.6 (2.3) | 9.2 (5.2) |
| KITTI_07 | KITTI_07 | 2.1 (2.1) | 60.0 (19.9) | 10.8 (8.8) |
| Self | Self | 44.6 (44.0) | 43.7 (3.0) | 4.0 (1.5) |
| Self | KITTI_00 | 3.2 (3.2) | 43.5 (3.0) | 3.8 (1.5) |

The position is followed with a delay (about 6 cells in the median for KITTI x). After the best rotation, 8 of the 9 cases of C3 would be within its limit if Self takes the heading network of KITTI_00; grid x of KITTI_07 is not. With this change the reservoir needs 0.41 to 0.44 of the time of the bundled attractor networks (0.27 to 0.28 before). These tests only show that the networks keep the value given to them; the summation is done outside the networks and is exact here by definition.

**Heading unit in `main.py`:** `curYawTheta` is a cell index (0 to 36), but it is multiplied by pi/180. The MATLAB NeuroSLAM multiplies it by the size of a cell (`YAW_HEIGHT_HDC_Y_TH_SIZE`). In all three bundled grid recordings the direction of motion stays between 0 and 36 degrees, so they were probably recorded in this way.

**Other checks**
- Without a GPU and without our `map_location`, the class prints the loading error and goes on with random weights: they differ from the file, and two seeds give different outputs.
- reservoirpy 0.4.1 fails on the released file as described. A new installation takes jax 0.10.2, with which brainpy 2.7.6 does not import.
- `imresize.py` of the authors' repository OpenNeuroSLAM is probably the missing file. With it and one import line in four files, `main.py` ended on the synthetic images.
- The paper is published (doi 10.1109/iros61738.2026.11776238), but we found no open copy. We read only the abstract and the tables in `images/`.
