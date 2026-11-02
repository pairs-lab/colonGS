# SC16_v4_clean rebuild validation

Validated on 2026-11-02 using two NVIDIA RTX A4000 GPUs, Python 3.9.23,
Torch 2.6.0+cu126, and the locally built simple-knn and RaDe-GS CUDA extensions.
Source baseline: `M2_nearest16`, commit `7ab5f5f`.

## Result: PASS preflight

- 17 unit tests passed: independent NumPy SC16 formula comparison, duplicate
  points, finite gradients, coarse/M2 gradients, EMA ordering, all-16 G3 edges,
  K4 repair, J8 prior ramp, and U8 strain/zero-shock.
- Synthetic production-step preflight passed: Tri-Head has 23,177 parameters;
  both Micro schedules, Adam-before-EMA order, duplicate-step rejection,
  tensor-exact serialized next update, U8 handshake, and legacy KNN99 hard-fails.
- Both fresh dataset smoke runs completed concurrently on GPU 0 and GPU 1.
  Each performed 100 coarse forward/backward passes, 99 coarse Adam steps,
  preserved the final gradient handoff, and completed 12 fine Adam/EMA updates.
  G3/J8/U8 event schedules were compressed into those 12 updates.
- Both checkpoints cold-loaded in fresh processes with exact saved model,
  Adam, SC16 graph, U8, `x_ema`, and update count. Rendering produced finite
  outputs and left EMA and Adam unchanged.

| Check | DynamicColon transverse | C3VDv2 sigmoid2 |
|---|---:|---:|
| GPU | 0 | 1 |
| TRAIN / TEST views | 200 / 200 | 252 / 36 |
| Initial Gaussians | 200,000 | 364,500 |
| Main geometry nodes | 2,000 | 2,400 |
| Fixed appearance nodes | 2,000 | 2,000 |
| Tri-Head parameters | 23,177 | 23,177 |
| SC16 builds | 1 | 1 |
| G3 trajectory TRAIN views | 16 | 16 |
| J8 maximum new prior mass | 0.092785 | 0.143282 |
| U8 controllers admitted | 150 | 150 |
| U8 insertion max RGB/depth/alpha/XYZ error | 0 | 0 |
| Final `ema_updates` | 12 | 12 |
| SC16 unchanged after all events | yes | yes |
| Cold checkpoint `x_ema` exact | yes | yes |

Main geometry counts exclude the 150 U8 harmonic controllers. The selector
used all TRAIN views, preserving existing model/Adam state. C3VD collected
visible-XYZ gradient statistics for its extra 400 importance nodes.

## Evidence

Run root:
`/home/robot/colongraph/experiments/sc16_v4_clean_preflight/rebuild_20261102`

- `environment.json`, `isolated_cuda_checks.json`, `synthetic_preflight.json`
- `transverse.log`, `sigmoid2.log`
- `transverse_cold.json`, `sigmoid2_cold.json` and their logs
- Each scene: `setup/*_audit.json`, `setup/sc16.json`,
  `setup/harmonic_selector.json`, `setup/harmonic_zero_shock.json`,
  `training_metrics.jsonl`, `runtime.json`, and `fine_state_12.pth`
- Source summary: `docs/verification.json`; source hashes: `SOURCE_MANIFEST.json`

These checks establish implementation and checkpoint integrity. Full 30,000-step
training and quality benchmarking have not run. Historical metrics in the
supplied architecture description are not measurements of this rebuild.

## Start the full two-GPU pilots

Choose a new output directory, then run:

```bash
cd /home/robot/colongraph/ColonGraph-Stage18B-SC16-v4-clean
bash scripts/train_two_gpus.sh /home/robot/colongraph/experiments/sc16_v4_clean/run_01
```

The launcher trains transverse on GPU 0 and sigmoid2 on GPU 1, writing separate
logs and native checkpoints at 10k, 20k and 30k. It does not render evaluation
videos or compute final quality metrics. See `README.md` for the single-scene
train/render/metrics workflow.
