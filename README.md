<p align="center">
  <h1 align="center">ColonGraph<br>Surface-Structured Deformation Graphs for Dynamic 3D Gaussian Splatting in Colonoscopy</h1>
  <p align="center">
    Van Bang Nguyen<sup>1</sup>, Duc Manh Do<sup>1</sup>, Xiem HoangVan<sup>1,*</sup>, Thanh Nguyen Canh<sup>1,2,*</sup>
  </p>
  <p align="center">
    <sup>1</sup>VNU University of Engineering and Technology &nbsp;
    <sup>2</sup>JAIST &nbsp;
    <sup>*</sup>Corresponding authors
  </p>
  <p align="center"><strong>Submitted to IEEE Transactions on Medical Imaging (TMI), 2026</strong></p>
  <h3 align="center"><a href="https://arxiv.org/abs/2612.11546">Paper</a> | <a href="https://thanhnguyencanh.github.io/colon-graph/">Project Page</a> | <a href="https://youtu.be/vrp7L0tk-c4">Video</a> | <a href="#results">Results</a> | <a href="#data-preparation">Data</a> | <a href="#citation">Citation</a></h3>
</p>

<p align="center">
  <img src="assets/colongraph_reconstruction_three_scenes.gif" alt="ColonGraph reconstruction on three scenes" width="100%">
</p>

<p align="center">
ColonGraph reconstructs deforming colon walls by sharing motion along the mucosal surface through a sparse deformation graph.
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.11546"><img src="https://img.shields.io/badge/arXiv-2612.11546-b31b1b" alt="arXiv"></a>
  <a href="https://thanhnguyencanh.github.io/colon-graph/"><img src="https://img.shields.io/badge/Project-Page-2ea44f" alt="Project Page"></a>
  <a href="https://youtu.be/vrp7L0tk-c4"><img src="https://img.shields.io/badge/YouTube-Video-ff0000?logo=youtube" alt="YouTube video"></a>
  <img src="https://img.shields.io/badge/Python-3.9-blue" alt="Python 3.9">
  <img src="https://img.shields.io/badge/PyTorch-2.6.0-ee4c2c" alt="PyTorch 2.6.0">
  <img src="https://img.shields.io/badge/CUDA-12.6-76b900" alt="CUDA 12.6">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-see%20LICENSE-lightgrey" alt="License"></a>
</p>

<details open="open" style='padding: 10px; border-radius:5px 30px 30px 5px; border-style: solid; border-width: 1px;'>
  <summary>Table of Contents</summary>
  <ol>
    <li><a href="#video">Video</a></li>
    <li><a href="#overview">Overview</a></li>
    <li><a href="#results">Results</a></li>
    <li><a href="#installation">Installation</a></li>
    <li><a href="#data-preparation">Data preparation</a></li>
    <li><a href="#training-evaluation-and-rendering">Training, evaluation and rendering</a></li>
    <li><a href="#outputs">Outputs</a></li>
    <li><a href="#tests">Tests</a></li>
    <li><a href="#repository-structure">Repository structure</a></li>
    <li><a href="#acknowledgement">Acknowledgement</a></li>
    <li><a href="#citation">Citation</a></li>
  </ol>
</details>

## Video

<p align="center">
  <a href="https://youtu.be/vrp7L0tk-c4"><img src="assets/video_thumbnail.jpg" alt="ColonGraph video on YouTube" width="80%"></a>
</p>

## Overview

Existing dynamic Gaussian Splatting methods predict a deformation for every Gaussian and regularize it over Euclidean neighbors. In a narrow colon this is costly, and it couples opposite walls. ColonGraph instead predicts motion at a few thousand control nodes that are connected along the colon surface, then blends it to the Gaussians.

<p align="center">
  <img src="assets/deformation_models.jpg" alt="Per-Gaussian deformation versus a sparse deformation graph" width="75%">
</p>

<p align="center">
  <img src="assets/overview.jpg" alt="ColonGraph pipeline" width="100%">
</p>

| Module | What it does | Default |
|---|---|---|
| Surface-aware graph | Links Gaussians by surface orientation and shared node support, then lifts the links to a geodesic control-node graph | 16 neighbors per Gaussian |
| Sparse deformation | A shared position–time MLP predicts translation, rotation and scale at each node; message passing refines node translations | 2,000 control nodes |
| Learned blending | Each Gaussian blends motion from its nodes with trainable weights | 4 nodes, grows to 8 |
| Adaptive local nodes | Extra nodes and bounded residuals recover fine local deformation | added only where node motion underfits |
| Decoupled appearance | A time-conditioned network predicts RGB gain, RGB bias and a bounded micro displacement | 2,000 appearance nodes |

Surface-aware neighbors follow the mucosa, whereas Euclidean neighbors cross the lumen and folds.

<p align="center">
  <img src="assets/surface_neighbors.jpg" alt="Euclidean versus surface-aware neighbors" width="70%">
</p>

## Results

Averages over all sequences of each dataset, taken from the paper. CH is the DynamicColon Chamfer distance. Train time, FPS and memory are averaged over the three datasets.

| Method | C3VDv2 PSNR ↑ | DynamicColon PSNR ↑ | DynamicColon CH ↓ | EndoMapper PSNR ↑ | Train (min) ↓ | FPS ↑ | Memory (GiB) ↓ |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Deform3DGS | 28.02 | 28.58 | 0.449 | 26.19 | 53.37 | 49.64 | 5.06 |
| Endo-4DGS | 27.79 | 32.01 | 0.354 | 28.43 | 62.93 | 47.80 | 2.59 |
| SurgicalGS | 27.54 | 28.65 | 0.451 | 23.27 | 68.82 | 14.35 | 5.39 |
| Endo-4DGX | 26.52 | 30.87 | 0.390 | 28.27 | 154.33 | 16.54 | 6.79 |
| ColonSplat | 28.31 | 33.47 | 0.163 | 27.30 | 105.82 | 34.05 | 6.56 |
| **ColonGraph (ours)** | **28.80** | **35.34** | **0.039** | **29.05** | **46.82** | **72.44** | **1.76** |

Endo-4DGS is averaged over the sequences it completed. SSIM, LPIPS, HD95 and depth error are in the paper.

**C3VDv2 and EndoMapper** test frames with per-frame PSNR.

<p align="center">
  <img src="assets/results_c3vdv2_endomapper.jpg" alt="Qualitative results on C3VDv2 and EndoMapper" width="100%">
</p>

**DynamicColon** renders from the unseen test trajectory (top) and exterior 3D views next to the ground-truth geometry (bottom).

<p align="center">
  <img src="assets/results_dynamiccolon.jpg" alt="Qualitative results on DynamicColon" width="100%">
</p>

**C3VDv2** interior renders (top) and exterior 3D views (bottom).

<p align="center">
  <img src="assets/results_interior_exterior.jpg" alt="Interior and exterior views on C3VDv2" width="80%">
</p>

## Installation

Tested on Linux with Miniconda, Python 3.9, PyTorch 2.6.0, CUDA 12.6 and an NVIDIA RTX A4000. An NVIDIA GPU and a CUDA compiler are required.

1. Clone the repository.
```bash
git clone https://github.com/pairs-lab/colonGS.git
cd colonGS
```

2. Create the environment and build the CUDA extensions.
```bash
conda env create -f environment.yml
conda activate colongraph
bash scripts/install.sh
```
The installer builds the bundled [RaDe-GS](https://github.com/HKUST-SAIL/RaDe-GS) rasterizer and `simple-knn`. Their sources and the GLM headers are included, so a recursive clone is not needed.

3. Check the installation.
```bash
python -B scripts/check_environment.py
```

To reuse an existing Conda environment, activate it first or set `COLONGRAPH_CONDA_PREFIX` to its absolute path. See [docs/installation.md](docs/installation.md) for CUDA and compiler troubleshooting, and [docs/tested_environment.json](docs/tested_environment.json) for exact package versions.

## Data preparation

ColonGraph supports C3VDv2, DynamicColon and prepared EndoMapper sequences. The C3VDv2 and DynamicColon data used by ColonSplat is on [Zenodo](https://zenodo.org/records/18763383). Download each dataset separately and follow its license.

```text
datasets/
├── C3VDv2/<scene>/
│   ├── color/  depth/  pose.txt
│   └── points3d.ply                 # optional initialization cloud
├── DynamicColon/<scene>/
│   ├── img/  depth/  ply/  transforms.json
│   └── test/  img/  depth/  transforms.json
└── EndoMapper/<scene>/
    ├── color/  depth/  pose.txt
    └── dataset.json
```

The entry point picks the dataset adapter from the input files.

| Dataset | Initialization | Evaluation split |
|---|---|---|
| C3VDv2 | Supplied point cloud, or first-frame RGB-D back-projection | Every eighth frame held out |
| DynamicColon | All vertices of the first ground-truth PLY | 160 train frames, separate 200-frame test trajectory |
| EndoMapper | First train RGB-D back-projection with prepared camera metadata | Train and test assignment in `dataset.json` |

EndoMapper needs calibrated, rectified images, camera poses and prepared depth priors. Raw recordings cannot be passed to training directly. See [docs/datasets.md](docs/datasets.md) for the exact formats and validation commands.

## Training, evaluation and rendering

Run the full pipeline with a new output directory, one scene per GPU.

```bash
# C3VDv2
CUDA_VISIBLE_DEVICES=0 bash run.sh datasets/C3VDv2/c1_sigmoid2_t4_v4 outputs/c1_sigmoid2

# DynamicColon
CUDA_VISIBLE_DEVICES=0 bash run.sh datasets/DynamicColon/data_transverse outputs/transverse

# EndoMapper (prepared)
CUDA_VISIBLE_DEVICES=0 bash run.sh datasets/EndoMapper/seq033_cluster07 outputs/seq033
```

Each run trains from scratch (seed 0, 100 coarse and 30,000 fine steps), verifies the saved checkpoints, computes the test metrics and exports train and test RGB and depth renders. An existing output directory is rejected, so results are never overwritten. Shared settings are in [configs/colongraph.json](configs/colongraph.json).

<details>
<summary>Run each phase separately</summary>

```bash
source activate.sh
S=datasets/DynamicColon/data_transverse
M=outputs/transverse

python -B tools/entry.py train   -s $S -m $M
python -B tools/entry.py cold    -s $S -m $M --iteration 30000   # restore and check the checkpoint
python -B tools/entry.py metrics -s $S -m $M --iteration 30000
python -B tools/entry.py render  -s $S -m $M --iteration 30000   # add --skip_train for test only
```

Always use `tools/entry.py` for dataset-aware commands. More options are in [docs/training.md](docs/training.md).
</details>

## Outputs

```text
outputs/<scene>/
├── fine_state_1000.pth, fine_state_30000.pth   # checkpoints
├── point_cloud/  setup/
├── status.json  runtime.json
├── evaluation/iteration_30000_colongraph/
│   ├── summary.json  per_view.jsonl  timing.json
├── train/ours_30000/
└── test/ours_30000/
```

| Metric group | Reported values |
|---|---|
| Image | PSNR, fold-region PSNR, SSIM, LPIPS (AlexNet and VGG), train PSNR |
| Depth | Normalized depth error, fold depth error |
| Geometry (DynamicColon) | Raw depth MSE, Chamfer distance, directional HD95 |
| Efficiency | Rendering FPS, peak allocated GPU memory |

Depth priors of real sequences are not metric ground truth, and DynamicColon geometry is reported in native scene coordinates. See [docs/evaluation.md](docs/evaluation.md) for masks, metric definitions and timing scope.

## Tests

```bash
source activate.sh
python -B scripts/verify_source.py               # source checksum manifest
python -B -m unittest discover -s tests -v       # graphs, blending, depth loss, schedules
```

## Repository structure

| Path | Content |
|---|---|
| [run.sh](run.sh) | Full train, verify, evaluate and render pipeline |
| [tools/](tools/) | Dataset-aware entry point and dataset adapters |
| [scene/](scene/) | Gaussian model, deformation graph and data loaders |
| [baseline/](baseline/) | Graph construction, training loop, evaluation and rendering |
| [gaussian_renderer/](gaussian_renderer/) | Differentiable rendering |
| [submodules/](submodules/) | RaDe-GS rasterizer and `simple-knn` CUDA extensions |
| [configs/](configs/) | Shared hyperparameters |
| [scripts/](scripts/) | Install, environment check and source verification |
| [tests/](tests/) | Unit tests |
| [docs/](docs/) | Installation, datasets, training and evaluation notes |

## Acknowledgement

This code builds on [ColonSplat](https://github.com/wMito/ColonSplat), [RaDe-GS](https://github.com/HKUST-SAIL/RaDe-GS) and [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting). We thank their authors and the providers of C3VDv2, DynamicColon and EndoMapper. Please cite their work when you use their methods or data.

## Citation

If you find this work useful, please cite

```bibtex
@article{nguyen2026colongraph,
  title         = {Surface-Structured Deformation Graphs for Dynamic {3D} Gaussian Splatting in Colonoscopy},
  author        = {Nguyen, Van Bang and Do, Duc Manh and HoangVan, Xiem and Canh, Thanh Nguyen},
  journal       = {arXiv preprint arXiv:2612.11546},
  eprint        = {2612.11546},
  archivePrefix = {arXiv},
  year          = {2026}
}
```

## License

See [LICENSE](LICENSE). Bundled third-party components keep their own licenses, listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Datasets, pretrained weights and experiment outputs are distributed separately.
