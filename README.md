# Automated Truck Parking Detection using Multi-Camera 3D Perception

A comparative study of **VGGT** (Visual Geometry Grounded Transformer) and **Depth Anything V3 (DA3)** for automated truck parking occupancy detection from multi-camera imagery.

---

## Authors

| Name | Role |
|---|---|
| Ammar Attaalla | Depth Anything pipeline, point cloud construction |
| Mohammed Jassim Jahubar Ali | VGGT pipeline, 3D reconstruction |
| Rochak Badyal | Segmentation (RANSAC/DBSCAN), NOH plane removal |
| Samrug Narayanan | Depth Anything pipeline, camera parameter handling |
| Tarun Mudaliar | VGGT pipeline, ICP alignment |

**Course:** EE 5271 — University of Minnesota  
**Advisors:** Professor Vassilios Morellas, Ted Morris

---

## Project Overview

Truck parking availability is a persistent issue in long-haul transportation. Drivers subject to Hours-of-Service (HOS) regulations need reliable real-time parking information. This project explores using modern 3D computer vision models — **VGGT** and **Depth Anything V3** — to reconstruct parking facilities as 3D point clouds from multi-camera images, then infer stall occupancy from the geometry.

### Key Findings

- **VGGT outperformed DA3** as a complete multi-view reconstruction pipeline. Its internal cross-view geometric reasoning produces spatially consistent outputs without a separate registration step.
- **DA3** suffers from per-image scale ambiguity when used across multiple cameras, causing ground plane misalignment that ICP cannot recover from.
- Adding more cameras does not automatically improve results — registration quality is the limiting factor.

---

## Repository Structure

```
truck-parking-3d/
├── README.md
├── requirements.txt
├── notebooks/
│   └── Robot_Vision_Project.ipynb   # Original Colab exploration notebook
├── src/
│   ├── vggt_pipeline.py             # Full VGGT inference + point cloud pipeline
│   ├── da3_pipeline.py              # Depth Anything V3 inference + point cloud pipeline
│   ├── segmentation_ransac.py       # RANSAC + DBSCAN ground plane removal & truck clustering
│   ├── segmentation_noh.py          # Normal Orientation Histogram plane removal
│   └── utils.py                     # Shared utilities (device setup, camera loading, PLY I/O)
└── scripts/
    └── run_all.sh                   # Convenience script to run both pipelines
```

---

## Installation

### Prerequisites

- Python 3.12+
- CUDA-capable GPU recommended (CPU fallback supported)
- Git

### 1. Clone this repository

```bash
git clone https://github.com/YOUR_USERNAME/truck-parking-3d.git
cd truck-parking-3d
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows
pip install --upgrade pip
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install VGGT

```bash
# CPU (Linux)
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# GPU (CUDA 12.1)
# pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu121

git clone https://github.com/facebookresearch/vggt.git
pip install -e vggt/
```

### 5. Install Depth Anything V3

```bash
pip install depth-anything-3
```

---

## Data Setup

Place your camera images and TSAI-calibrated parameter files in the following layout:

```
data/
├── images/
│   └── Paxico_EB/
│       ├── C3/   ← centre-facing camera images (.jpg)
│       ├── E1/   ← east-facing camera images (.jpg)
│       └── W1/   ← west-facing camera images (.jpg)
└── camera_params/
    ├── Cam_Para_WP_Paxico_EB_C3_21.npz
    ├── Cam_Para_WP_Paxico_EB_E1_21.npz
    └── Cam_Para_WP_Paxico_EB_W1_31.npz
```

Each `.npz` file must contain:
- `intrinsic` — shape `(N, 3, 3)` camera intrinsic matrices (Tsai-calibrated)
- `extrinsic` — shape `(N, 3, 4)` camera extrinsic matrices
- `distortion` — radial distortion coefficients

---

## Usage

### VGGT Pipeline

Runs multi-view 3D reconstruction using VGGT-1B, applies metric rescaling via the TSAI baseline ratio, aligns views with ICP, and saves a merged `.ply` point cloud.

```bash
python src/vggt_pipeline.py \
  --images  data/images/Paxico_EB/C3/image.jpg \
            data/images/Paxico_EB/E1/image.jpg \
            data/images/Paxico_EB/W1/image.jpg \
  --params  data/camera_params/Cam_Para_WP_Paxico_EB_C3_21.npz \
            data/camera_params/Cam_Para_WP_Paxico_EB_E1_21.npz \
            data/camera_params/Cam_Para_WP_Paxico_EB_W1_31.npz \
  --output  outputs/vggt_paxico_eb.ply
```

**Options:**

| Flag | Default | Description |
|---|---|---|
| `--images` | — | One or more image paths (1–3 cameras) |
| `--params` | — | Matching `.npz` calibration files |
| `--output` | `output.ply` | Output `.ply` path |
| `--conf-threshold` | `0.1` | Point confidence filter threshold |
| `--icp-distance` | `100` | Max ICP correspondence distance |
| `--icp-iterations` | `100` | Max ICP iterations |

---

### Depth Anything V3 Pipeline

Runs per-image depth estimation, back-projects to 3D using TSAI extrinsics, merges views, and saves a `.ply`.

```bash
python src/da3_pipeline.py \
  --images  data/images/Paxico_EB/C3/image.jpg \
            data/images/Paxico_EB/E1/image.jpg \
            data/images/Paxico_EB/W1/image.jpg \
  --params  data/camera_params/Cam_Para_WP_Paxico_EB_C3_21.npz \
  --output  outputs/da3_paxico_eb.ply \
  --save-depthmaps outputs/depthmaps/
```

**Options:**

| Flag | Default | Description |
|---|---|---|
| `--images` | — | One or more image paths |
| `--params` | — | Single `.npz` with stacked camera params |
| `--output` | `output.ply` | Output `.ply` path |
| `--save-depthmaps` | `None` | Directory to save PNG depth maps |
| `--model` | `DA3NESTED-GIANT-LARGE` | Model checkpoint name |

---

### Segmentation — RANSAC + DBSCAN

Fits a ground plane with RANSAC, removes it, and clusters remaining foreground points into individual vehicle volumes.

```bash
python src/segmentation_ransac.py \
  --input-ply outputs/vggt_paxico_eb.ply \
  --outdir    outputs/segmentation/
```

**Options:**

| Flag | Default | Description |
|---|---|---|
| `--input-ply` | — | Input `.ply` point cloud |
| `--outdir` | `segmentation_results/` | Output directory |
| `--plane-threshold` | `0.02` | RANSAC plane thickness tolerance (m) |
| `--height-above-plane` | `0.03` | Minimum height above ground to keep (m) |
| `--dbscan-eps` | `0.035` | DBSCAN neighbourhood radius (m) |
| `--dbscan-min-samples` | `80` | DBSCAN minimum core-point neighbours |
| `--min-cluster-size` | `500` | Minimum points to keep a cluster |

Outputs per-cluster `.ply` files and a `summary.txt` with bounding boxes and centroids.

---

### Segmentation — Normal Orientation Histogram (NOH)

Alternative ground plane removal using surface normals and spherical binning — no explicit plane model required.

```bash
python src/segmentation_noh.py \
  --input-ply outputs/vggt_paxico_eb.ply \
  --output    outputs/noh_vehicles_only.ply
```

**Options:**

| Flag | Default | Description |
|---|---|---|
| `--input-ply` | — | Input `.ply` point cloud |
| `--output` | `planes_removed.ply` | Output `.ply` without ground |
| `--radius` | `0.08` | Normal estimation search radius |
| `--max-nn` | `50` | Max neighbours for normal estimation |
| `--min-bin-points` | `1000` | Min votes for a bin to be a plane candidate |
| `--planes-to-remove` | `1` | Number of dominant planes to strip |

---

### Run Everything

```bash
bash scripts/run_all.sh
```

Edit the paths at the top of `run_all.sh` to match your data layout.

---

## Output Files

| File | Description |
|---|---|
| `*.ply` | 3D point cloud coloured by depth (viridis) |
| `*_depth.png` | Depth map visualisation (inferno colormap) |
| `*_raw_depth.npy` | Raw float32 depth array for downstream use |
| `summary.txt` | Cluster count, centroids, and bounding boxes |
| `cluster_N.ply` | Individual segmented vehicle volumes |

---

## Model Details

### VGGT (Visual Geometry Grounded Transformer)
- Presented at **CVPR 2025** by Meta AI
- Checkpoint: `facebook/VGGT-1B` (via Hugging Face)
- Single forward pass — predicts depth maps, point maps, and camera extrinsics/intrinsics simultaneously
- Architecture: DINOv2 backbone + alternating frame-wise / global self-attention + DPT head + CoTracker2

### Depth Anything V3
- Developed by **ByteDance-Seed** (2025)
- Checkpoint: `depth-anything/DA3NESTED-GIANT-LARGE`
- Per-image monocular depth estimation with optional multi-image input
- Architecture: DINOv2 + Dual DPT head outputting depth and ray maps

---

## References

1. D. J. Cook, T. Morris, V. Morellas, N. Papanikolopoulos, "An Automated System for Persistent Real-Time Truck Parking Detection and Information Dissemination," *ICRA 2014*.
2. T. L. Morris, V. Morellas, N. Papanikolopoulos, M. Gallagher, "A Region-wide Deployment of an Automated Real-time Truck Parking Availability Detection and Information Dissemination System," Minneapolis, 2024.
3. R. Y. Tsai, "A Versatile Camera Calibration Technique for High-Accuracy 3D Machine Vision Metrology," *IEEE Journal of Robotics and Automation*, 1987.
4. VGGT: https://github.com/facebookresearch/vggt
5. Depth Anything V3: https://github.com/DepthAnything/Depth-Anything-V3

---

## License

This project was developed for academic purposes as part of EE 5271 at the University of Minnesota. Dataset access is subject to the terms provided by the project supervisors.
