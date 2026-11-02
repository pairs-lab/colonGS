# ColonGraph — SC16_v4_clean

Rebuilt from `M2_nearest16` commit `7ab5f5f` using the supplied SC16-v4 specification.
Fresh training: Coarse100 (100 backward passes, 99 Adam steps), then 30,000 fine
updates. Original source at `/home/robot/colongraph_experiments/ColonGraph` is preserved.

## Runtime and data

```bash
cd /home/robot/colongraph/ColonGraph-Stage18B-SC16-v4-clean
source activate.sh
python scripts/check_environment.py
```

Local environment: `/home/robot/colongraph/.env`, Python 3.9, Torch 2.6/CUDA12.6.
For a new machine: create `environment.yml`, activate `colongraph_sc16`, then run
`bash scripts/install.sh`. Native extensions: simple-knn for initial scale and
RaDe-GS rasterization. RAPIDS IVF and the texture rasterizer are not used.

Datasets remain separate in `/home/robot/colongraph_experiments/datasets`:

- `DynamicColon/data_transverse`: 200 TRAIN + 200 supplied TEST views; 200,000
  Gaussians from first TRAIN RGB/depth. GT `ply/` is evaluation-only.
- `coloncrafter/c1_sigmoid2_t4_v4`: native C3VDv2 reader and input `points3d.ply`;
  252 TRAIN + 36 TEST views, 364,500 Gaussians.

## Architecture

| Stage | Behavior |
|---|---|
| Before coarse | Exact CPU cKDTree Euc16; legacy KNN99 entry points hard-fail |
| Coarse100 | RGB/depth + Euc16 centroid smoothing; final backward handed to fine |
| After coarse | Geometry K4: 2000 FPS, +400 importance on C3VD; appearance: fixed2000 K4 |
| SC16 setup | KD-tree48, PCA16 normals, soft K4 overlap, ranked16, selected eighth-distance bandwidth |
| Fine1 | Standalone Tri-Head 37→64→64 with gain/additive/micro; 23,177 parameters; EMA M2 |
| After 2k | ALL16 SC16 → shared K4 filter → Dijkstra6 → symmetric G3, 16-TRAIN motion gate, K4 repair |
| After 5k | Spatial connected-growth J8, ramp to6k, new prior mass≤0.2, KL0.01 |
| After10k | Frozen all-TRAIN selector, ≤150 zero-init U8 controllers; handshake to10.5k |
| Every fine update | Backward/finite/clip → opacity policy → Adam → EMA exactly once |
| Checkpoints | 10k/20k/30k: raw model, Adam, graph, Tri-Head, U8, EMA and update count |

SC16 indices, weights and bandwidth stay fixed throughout. M2 is
`0.01*(E_node + E_micro + E_canon)`, with weighted barycentric canonical drift
relative to EMA (rate0.005). No static edge reference, frame-0 ray, CovTransport
or EyeLight. Appearance and existing Adam parameters are never replaced at10k.

Dynamic Micro is zero through10k, ramps to `0.002*a` at12k, and is masked at the
boundary determined at10k. C3VD Micro is zero through6k and ramps to `0.005*a`
at10k. `a` is the fixed scalar maximum bbox half-extent inherited from NodeMLP;
the bound applies to each coordinate. Raw Micro penalty0.001, U8 penalty0.0001.

## Preflight and training

```bash
python -B -m unittest discover -s tests -v
python -B scripts/preflight_sc16.py --output /tmp/sc16_preflight.json

CUDA_VISIBLE_DEVICES=0 python -B train.py \
  -s /home/robot/colongraph_experiments/datasets/DynamicColon/data_transverse \
  -m /tmp/sc16_transverse_smoke --smoke
python -B scripts/preflight_sc16.py --cold-only \
  --run-dir /tmp/sc16_transverse_smoke \
  --dataset /home/robot/colongraph_experiments/datasets/DynamicColon/data_transverse \
  --output /tmp/sc16_transverse_cold.json

# Full30k pilots on GPU0 and GPU1; output directory must be new.
bash scripts/train_two_gpus.sh /home/robot/colongraph/experiments/sc16_v4_clean/run_01
```

Smoke runs100 coarse backward passes and12 actual fine optimizer updates with
compressed event schedules. It is not a30k quality benchmark. Native preflight
checks tensor-exact EMA/Adam cold reload, finite rendering, immutable SC16,
U8 zero-shock and no evaluation-time EMA update. See `SC16_PILOT.md` for actual
validation. Historical metrics from the supplied description are not results
of this rebuild.

Single scene train→render→metrics→lookat:

```bash
CUDA_VISIBLE_DEVICES=0 bash run.sh /path/to/scene /path/to/new/output
```

Add `--geometry` only for DynamicColon GT geometry evaluation. `train.py` alone
ends after checkpoint saving. Configuration: `configs/sc16_v4_clean.json`.
Experiments and environment files stay outside this source directory.
