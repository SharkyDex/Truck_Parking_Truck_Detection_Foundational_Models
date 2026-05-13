"""
utils.py — Shared utility functions for the truck parking 3D perception pipeline.

Authors: Ammar Attaalla, Mohammed Jassim Jahubar Ali, Rochak Badyal,
         Samrug Narayanan, Tarun Mudaliar
Course:  EE 5271, University of Minnesota
"""

import numpy as np
import open3d as o3d
import torch
import matplotlib.pyplot as plt
from pathlib import Path


# ---------------------------------------------------------------------------
# Device / dtype helpers
# ---------------------------------------------------------------------------

def get_device_and_dtype():
    """Return the best available device and matching floating-point dtype."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability()[0]
        dtype = torch.bfloat16 if cap >= 8 else torch.float16
    else:
        dtype = torch.float32
    return device, dtype


def print_device_info():
    device, dtype = get_device_and_dtype()
    print(f"Using device : {device}")
    print(f"Using dtype  : {dtype}")
    if torch.cuda.is_available():
        print(f"GPU          : {torch.cuda.get_device_name(0)}")
    return device, dtype


# ---------------------------------------------------------------------------
# Camera parameter loading
# ---------------------------------------------------------------------------

def load_camera_params(npz_path: str):
    """
    Load Tsai-calibrated camera parameters from a .npz file.

    Returns
    -------
    extrinsic   : np.ndarray  shape (N, 3, 4)
    intrinsic   : np.ndarray  shape (N, 3, 3)
    distortion  : np.ndarray  radial distortion coefficients
    """
    data = np.load(npz_path)
    extrinsic = data["extrinsic"]
    intrinsic = data["intrinsic"]
    distortion = data.get("distortion", np.zeros(5))

    # Ensure batch dimension exists
    if extrinsic.ndim == 2:
        extrinsic = extrinsic[np.newaxis]
    if intrinsic.ndim == 2:
        intrinsic = intrinsic[np.newaxis]

    return extrinsic, intrinsic, distortion


def stack_camera_params(npz_paths: list):
    """
    Load and concatenate camera parameters from multiple .npz files.

    Returns
    -------
    extrinsic_all : np.ndarray  shape (total_N, 3, 4)
    intrinsic_all : np.ndarray  shape (total_N, 3, 3)
    distortion    : np.ndarray  from the first file
    """
    exts, ints, dist = [], [], None
    for path in npz_paths:
        ext, intr, d = load_camera_params(path)
        exts.append(ext)
        ints.append(intr)
        if dist is None:
            dist = d
    return np.concatenate(exts, axis=0), np.concatenate(ints, axis=0), dist


# ---------------------------------------------------------------------------
# Intrinsic rescaling
# ---------------------------------------------------------------------------

def rescale_intrinsics(intrinsic: np.ndarray,
                       orig_w: int, orig_h: int,
                       new_w: int, new_h: int) -> np.ndarray:
    """
    Scale a batch of 3×3 intrinsic matrices to a new image resolution.

    Parameters
    ----------
    intrinsic : np.ndarray  shape (N, 3, 3)
    orig_w, orig_h : original image width and height
    new_w, new_h   : target image width and height

    Returns
    -------
    rescaled : np.ndarray  shape (N, 3, 3)
    """
    sx = new_w / orig_w
    sy = new_h / orig_h
    rescaled = intrinsic.copy()
    rescaled[:, 0, 0] *= sx   # fx
    rescaled[:, 1, 1] *= sy   # fy
    rescaled[:, 0, 2] *= sx   # cx
    rescaled[:, 1, 2] *= sy   # cy
    return rescaled


# ---------------------------------------------------------------------------
# Point cloud helpers
# ---------------------------------------------------------------------------

def color_by_depth(points: np.ndarray, cmap: str = "viridis") -> np.ndarray:
    """
    Return per-point RGB colors mapped from the z-coordinate.

    Parameters
    ----------
    points : np.ndarray  shape (N, 3)
    cmap   : matplotlib colormap name

    Returns
    -------
    colors : np.ndarray  shape (N, 3), values in [0, 1]
    """
    z = points[:, 2]
    z_norm = (z - z.min()) / (z.max() - z.min() + 1e-8)
    return plt.get_cmap(cmap)(z_norm)[:, :3]


def save_point_cloud(points: np.ndarray, out_path: str,
                     colors: np.ndarray = None, cmap: str = "viridis") -> None:
    """
    Save an (N, 3) point array as a coloured .ply file via Open3D.

    Parameters
    ----------
    points   : np.ndarray  shape (N, 3)
    out_path : str         output file path (must end in .ply)
    colors   : np.ndarray  optional shape (N, 3) RGB in [0, 1]
    cmap     : colormap used when colors is None
    """
    if colors is None:
        colors = color_by_depth(points, cmap)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(out_path, pcd)
    print(f"Saved point cloud → {out_path}  ({len(points):,} points)")


def load_point_cloud(ply_path: str) -> np.ndarray:
    """Load a .ply file and return its points as an (N, 3) numpy array."""
    pcd = o3d.io.read_point_cloud(ply_path)
    if pcd.is_empty():
        raise ValueError(f"Empty point cloud: {ply_path}")
    return np.asarray(pcd.points)


def filter_finite_points(points: np.ndarray) -> np.ndarray:
    """Remove rows containing NaN or ±inf."""
    mask = np.isfinite(points).all(axis=1)
    return points[mask]


# ---------------------------------------------------------------------------
# Depth map visualisation
# ---------------------------------------------------------------------------

def save_depth_map(depth: np.ndarray, out_path: str,
                   cmap: str = "inferno") -> None:
    """
    Normalise a float depth map and save as a coloured PNG.

    Parameters
    ----------
    depth    : np.ndarray  shape (H, W)
    out_path : str         output PNG path
    cmap     : matplotlib colormap name
    """
    import cv2

    valid = np.isfinite(depth) & (depth > 0)
    if valid.sum() == 0:
        print(f"  [warn] No valid depth pixels — skipping {out_path}")
        return

    d_min = depth[valid].min()
    d_max = depth[valid].max()

    depth_vis = np.zeros_like(depth)
    depth_vis[valid] = (depth[valid] - d_min) / (d_max - d_min + 1e-8)
    depth_uint8 = (depth_vis * 255).astype(np.uint8)

    depth_color = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_INFERNO)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out_path, depth_color)
    print(f"Saved depth map  → {out_path}")
