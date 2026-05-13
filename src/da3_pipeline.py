"""
da3_pipeline.py — Per-image depth estimation and 3D reconstruction using
Depth Anything V3 (DA3) for truck parking occupancy detection.

Pipeline
--------
1. Load camera images and Tsai-calibrated parameters.
2. Run DA3 inference to produce per-image depth maps.
3. Back-project each depth map to camera-space 3D points.
4. Transform to world coordinates using TSAI extrinsics.
5. Merge all views, filter invalid points, and export as .ply.

Note
----
DA3 estimates depth independently per image with no cross-view geometric
reasoning. This makes multi-view merging sensitive to scale ambiguity;
each image's depth scale is unconstrained relative to others. For best
results, supply a single calibrated camera or apply external scale
normalisation before merging.

Authors: Ammar Attaalla, Samrug Narayanan
         (integration: Rochak Badyal)
Course:  EE 5271, University of Minnesota
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
import matplotlib.pyplot as plt

# Depth Anything 3 — install with: pip install depth-anything-3
from depth_anything_3.api import DepthAnything3

from utils import (
    get_device_and_dtype,
    load_camera_params,
    filter_finite_points,
    save_point_cloud,
    color_by_depth,
    save_depth_map,
)


# ---------------------------------------------------------------------------
# Back-projection helpers
# ---------------------------------------------------------------------------

def backproject_depth(depth: np.ndarray, K: np.ndarray,
                      valid_mask: np.ndarray) -> np.ndarray:
    """
    Back-project a depth map to 3D camera-space points.

    Parameters
    ----------
    depth      : np.ndarray  shape (H, W), float32
    K          : np.ndarray  shape (3, 3)  intrinsic matrix
    valid_mask : np.ndarray  shape (H, W), bool

    Returns
    -------
    pts_cam : np.ndarray  shape (M, 3)
    """
    H, W = depth.shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    u, v = np.meshgrid(np.arange(W), np.arange(H))
    z = depth
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    pts_cam = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    return pts_cam[valid_mask.reshape(-1)]


def cam_to_world(pts_cam: np.ndarray, ext: np.ndarray) -> np.ndarray:
    """
    Transform camera-space points to world coordinates.

    Parameters
    ----------
    pts_cam : np.ndarray  shape (M, 3)
    ext     : np.ndarray  shape (3, 4)  [R | t]

    Returns
    -------
    pts_world : np.ndarray  shape (M, 3)
    """
    R = ext[:, :3]   # (3, 3)
    t = ext[:, 3]    # (3,)
    return (pts_cam @ R.T) + t


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def run_da3_pipeline(
    image_paths: list,
    params_path: str,
    output_ply: str,
    model_name: str = "DA3NESTED-GIANT-LARGE",
    save_depth_dir: str = None,
) -> None:
    """
    Run the full DA3 reconstruction pipeline.

    Parameters
    ----------
    image_paths    : list of str  Paths to input images.
    params_path    : str          Path to a single .npz with stacked camera params.
    output_ply     : str          Output .ply path.
    model_name     : str          Hugging Face checkpoint name.
    save_depth_dir : str or None  If set, save depth PNGs and raw .npy files here.
    """
    device, dtype = get_device_and_dtype()
    print(f"Device: {device} | dtype: {dtype}")

    # ------------------------------------------------------------------
    # 1. Load camera parameters
    # ------------------------------------------------------------------
    extrinsics, intrinsics, _ = load_camera_params(params_path)
    print(f"Camera params loaded: extrinsic {extrinsics.shape}, "
          f"intrinsic {intrinsics.shape}")

    # ------------------------------------------------------------------
    # 2. Load DA3 model
    # ------------------------------------------------------------------
    print(f"Loading DA3 model: {model_name} …")
    model = DepthAnything3.from_pretrained(
        f"depth-anything/{model_name}"
    ).to(device).eval()

    # ------------------------------------------------------------------
    # 3. Inference
    # ------------------------------------------------------------------
    print(f"Running DA3 inference on {len(image_paths)} image(s) …")
    with torch.no_grad():
        if torch.cuda.is_available():
            with torch.cuda.amp.autocast(dtype=dtype):
                prediction = model.inference(image=image_paths)
        else:
            prediction = model.inference(image=image_paths)

    depths = prediction.depth
    if torch.is_tensor(depths):
        depths = depths.detach().cpu().numpy()
    else:
        depths = np.array(depths)
    print(f"Depth output shape: {depths.shape}")

    # ------------------------------------------------------------------
    # 4. Per-image: save depth maps, back-project, transform to world
    # ------------------------------------------------------------------
    all_points = []

    for idx in range(len(depths)):
        depth = depths[idx].astype(np.float32)

        # Camera parameters — fall back to first camera if not enough entries
        K   = intrinsics[idx]  if idx < len(intrinsics)  else intrinsics[0]
        ext = extrinsics[idx]  if idx < len(extrinsics)  else extrinsics[0]

        # Validity mask
        valid_mask = np.isfinite(depth) & (depth > 0)
        if valid_mask.sum() == 0:
            print(f"  [warn] No valid depth pixels for image {idx}, skipping.")
            continue

        # Save depth visualisation
        if save_depth_dir:
            depth_png = str(Path(save_depth_dir) / f"da3_depth_cam{idx}.png")
            depth_npy = str(Path(save_depth_dir) / f"da3_depth_cam{idx}_raw.npy")
            save_depth_map(depth, depth_png)
            np.save(depth_npy, depth)

        # Back-project to camera space then world space
        pts_cam   = backproject_depth(depth, K, valid_mask)
        pts_world = cam_to_world(pts_cam, ext)
        all_points.append(pts_world)

        print(f"  Image {idx}: {pts_world.shape[0]:,} valid points")

    # ------------------------------------------------------------------
    # 5. Merge views and export
    # ------------------------------------------------------------------
    if not all_points:
        print("No valid points across all images. Aborting.")
        sys.exit(1)

    merged = np.concatenate(all_points, axis=0)
    merged = filter_finite_points(merged)
    print(f"\nMerged point cloud: {merged.shape[0]:,} points")

    save_point_cloud(merged, output_ply)
    print(f"Done. Cloud saved to: {output_ply}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Depth Anything V3 truck parking reconstruction pipeline."
    )
    p.add_argument(
        "--images", nargs="+", required=True,
        help="Input image paths.",
    )
    p.add_argument(
        "--params", required=True,
        help="Single .npz with stacked Tsai camera parameters.",
    )
    p.add_argument(
        "--output", default="output_da3.ply",
        help="Output .ply path (default: output_da3.ply).",
    )
    p.add_argument(
        "--model", default="DA3NESTED-GIANT-LARGE",
        help="DA3 Hugging Face checkpoint name.",
    )
    p.add_argument(
        "--save-depthmaps", default=None,
        help="Directory to save coloured depth map PNGs (optional).",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_da3_pipeline(
        image_paths=args.images,
        params_path=args.params,
        output_ply=args.output,
        model_name=args.model,
        save_depth_dir=args.save_depthmaps,
    )
