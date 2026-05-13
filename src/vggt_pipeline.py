"""
vggt_pipeline.py — Multi-view 3D reconstruction using VGGT (Visual Geometry
Grounded Transformer) for truck parking occupancy detection.

Pipeline
--------
1. Load and preprocess input images (resized to 518 × 294 for VGGT).
2. Run a single VGGT forward pass to predict:
   - Camera extrinsics & intrinsics
   - Per-pixel depth maps (+ confidence)
   - 3D point maps
3. Rescale predicted depth to metric units using the TSAI-calibrated baseline.
4. Unproject depth maps to 3D point clouds using TSAI intrinsics and
   VGGT-predicted extrinsics.
5. Transform all point clouds to the world frame using TSAI extrinsics.
6. Align per-view clouds with ICP and merge into a single reconstruction.
7. Export the merged point cloud as a .ply file.

Authors: Mohammed Jassim Jahubar Ali, Tarun Mudaliar
         (integration: Ammar Attaalla, Rochak Badyal, Samrug Narayanan)
Course:  EE 5271, University of Minnesota
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
import matplotlib.cm as cm
from PIL import Image

# VGGT imports (must be installed via: pip install -e vggt/)
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map

from utils import (
    get_device_and_dtype,
    stack_camera_params,
    rescale_intrinsics,
    color_by_depth,
    save_point_cloud,
    filter_finite_points,
    save_depth_map,
)

# VGGT input resolution
VGGT_W, VGGT_H = 518, 294
ORIG_W, ORIG_H = 1920, 1080   # original camera frame size


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def run_vggt_pipeline(
    image_paths: list,
    param_paths: list,
    output_ply: str,
    conf_threshold: float = 0.1,
    icp_max_distance: float = 100.0,
    icp_max_iter: int = 100,
    save_depth_dir: str = None,
) -> None:
    """
    Run the full VGGT reconstruction pipeline.

    Parameters
    ----------
    image_paths    : list of str  Paths to input images (1–3 cameras).
    param_paths    : list of str  Matching .npz Tsai calibration files.
    output_ply     : str          Output .ply path.
    conf_threshold : float        Point confidence filter cutoff.
    icp_max_distance : float      Max ICP correspondence distance (world units).
    icp_max_iter   : int          Max ICP iterations.
    save_depth_dir : str or None  If set, save coloured depth maps here.
    """
    device, dtype = get_device_and_dtype()
    print(f"Device: {device} | dtype: {dtype}")

    # ------------------------------------------------------------------
    # 1. Load camera parameters & rescale intrinsics to VGGT resolution
    # ------------------------------------------------------------------
    extrinsic_calc, intrinsic_calc, distCoeffs = stack_camera_params(param_paths)
    intrinsic_calc = rescale_intrinsics(
        intrinsic_calc, ORIG_W, ORIG_H, VGGT_W, VGGT_H
    )
    print(f"Loaded {len(extrinsic_calc)} camera(s) from calibration files.")

    # ------------------------------------------------------------------
    # 2. Load and preprocess images
    # ------------------------------------------------------------------
    images = load_and_preprocess_images(image_paths).to(device)
    print(f"Preprocessed {len(image_paths)} image(s) → shape {images.shape}")

    # ------------------------------------------------------------------
    # 3. Load VGGT model
    # ------------------------------------------------------------------
    print("Loading VGGT-1B weights …")
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device)
    model.eval()

    # ------------------------------------------------------------------
    # 4. Single forward pass
    # ------------------------------------------------------------------
    print("Running VGGT forward pass …")
    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=dtype):
            images_batch = images[None]                              # (1, N, C, H, W)
            aggregated_tokens, ps_idx = model.aggregator(images_batch)

        pose_enc = model.camera_head(aggregated_tokens)[-1]
        extrinsic_pred, intrinsic_pred = pose_encoding_to_extri_intri(
            pose_enc, images_batch.shape[-2:]
        )

        depth_map, depth_conf = model.depth_head(
            aggregated_tokens, images_batch, ps_idx
        )
        point_map, point_conf = model.point_head(
            aggregated_tokens, images_batch, ps_idx
        )

    # ------------------------------------------------------------------
    # 5. Metric rescaling: align VGGT predicted scale to real-world units
    # ------------------------------------------------------------------
    extrinsic_pred_np = extrinsic_pred.squeeze(0).cpu().numpy()  # (N, 3, 4)

    t0_real = extrinsic_calc[0, :3, 3]
    t1_real = extrinsic_calc[1, :3, 3]
    real_baseline = np.linalg.norm(t1_real - t0_real)

    t0_vggt = extrinsic_pred_np[0, :3, 3]
    t1_vggt = extrinsic_pred_np[1, :3, 3]
    vggt_baseline = np.linalg.norm(t1_vggt - t0_vggt)

    if vggt_baseline < 1e-8:
        raise RuntimeError(
            "VGGT predicted baseline is near-zero — cannot compute scale factor. "
            "Make sure at least two camera views are provided."
        )

    scale = real_baseline / vggt_baseline
    scaled_depth = depth_map * scale
    print(f"Metric scale factor: {scale:.4f}  "
          f"(real baseline {real_baseline:.1f} mm / "
          f"VGGT baseline {vggt_baseline:.4f})")

    # ------------------------------------------------------------------
    # 6. Optional: save depth map visualisations
    # ------------------------------------------------------------------
    if save_depth_dir:
        depth_np = scaled_depth.squeeze(0).cpu().numpy()  # (N, H, W)
        for i, dm in enumerate(depth_np):
            depth_path = str(Path(save_depth_dir) / f"vggt_depth_cam{i}.png")
            save_depth_map(dm, depth_path)
            raw_path = str(Path(save_depth_dir) / f"vggt_depth_cam{i}_raw.npy")
            np.save(raw_path, dm)

    # ------------------------------------------------------------------
    # 7. Unproject depth to 3D (TSAI intrinsics + VGGT extrinsics)
    # ------------------------------------------------------------------
    intrinsic_torch = torch.from_numpy(intrinsic_calc).float().to(device)
    extrinsic_pred_sq = extrinsic_pred.squeeze(0)   # (N, 3, 4)

    point_map_unproj = unproject_depth_map_to_point_map(
        scaled_depth.squeeze(0),
        extrinsic_pred_sq,
        intrinsic_torch,
    )                                                # (N, H, W, 3)

    # ------------------------------------------------------------------
    # 8. Transform to world coordinate frame (TSAI reference camera)
    # ------------------------------------------------------------------
    R_world = extrinsic_calc[0, :3, :3]
    t_world = extrinsic_calc[0, :3, 3]

    pts_flat = point_map_unproj.reshape(-1, 3).cpu().numpy()
    pts_world = (R_world @ pts_flat.T).T + t_world
    point_map_world = pts_world.reshape(point_map_unproj.shape[0],
                                        point_map_unproj.shape[1],
                                        point_map_unproj.shape[2], 3)

    # ------------------------------------------------------------------
    # 9. Build per-view Open3D point clouds
    # ------------------------------------------------------------------
    pcds = []
    for i in range(point_map_world.shape[0]):
        pts = point_map_world[i].reshape(-1, 3)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcds.append(pcd)

    # ------------------------------------------------------------------
    # 10. ICP alignment — register views 1..N → view 0
    # ------------------------------------------------------------------
    icp_params = dict(
        max_correspondence_distance=icp_max_distance,
        estimation_method=o3d.pipelines.registration
                            .TransformationEstimationPointToPoint(),
        criteria=o3d.pipelines.registration
                   .ICPConvergenceCriteria(max_iteration=icp_max_iter),
    )
    merged = pcds[0]
    for i in range(1, len(pcds)):
        result = o3d.pipelines.registration.registration_icp(
            pcds[i], pcds[0], **icp_params
        )
        pcds[i].transform(result.transformation)
        print(f"  ICP cam{i} → cam0 | fitness {result.fitness:.4f} "
              f"| RMSE {result.inlier_rmse:.4f}")
        merged = merged + pcds[i]

    # ------------------------------------------------------------------
    # 11. Apply confidence mask on the raw point map
    # ------------------------------------------------------------------
    conf_flat = point_conf.squeeze(0).reshape(-1).cpu().numpy()
    mask = conf_flat > conf_threshold

    merged_pts = np.asarray(merged.points)
    if len(merged_pts) > len(mask):
        # Trim to match (can happen when N views × H × W > conf map size)
        merged_pts = merged_pts[:len(mask)]
        mask = mask[:len(merged_pts)]
    merged_pts = merged_pts[mask[:len(merged_pts)]]
    merged_pts = filter_finite_points(merged_pts)

    # ------------------------------------------------------------------
    # 12. Save merged point cloud
    # ------------------------------------------------------------------
    save_point_cloud(merged_pts, output_ply)
    print(f"\nDone. Merged cloud saved to: {output_ply}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="VGGT multi-view truck parking reconstruction pipeline."
    )
    p.add_argument(
        "--images", nargs="+", required=True,
        help="Input image paths (1–3 cameras).",
    )
    p.add_argument(
        "--params", nargs="+", required=True,
        help="Matching Tsai .npz calibration files (one per camera).",
    )
    p.add_argument(
        "--output", default="output_vggt.ply",
        help="Output .ply path (default: output_vggt.ply).",
    )
    p.add_argument(
        "--conf-threshold", type=float, default=0.1,
        help="Point confidence filter cutoff (default: 0.1).",
    )
    p.add_argument(
        "--icp-distance", type=float, default=100.0,
        help="Max ICP correspondence distance (default: 100).",
    )
    p.add_argument(
        "--icp-iterations", type=int, default=100,
        help="Max ICP iterations (default: 100).",
    )
    p.add_argument(
        "--save-depthmaps", default=None,
        help="Directory to save coloured depth map PNGs (optional).",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if len(args.images) != len(args.params):
        print("Error: --images and --params must have the same number of entries.")
        sys.exit(1)

    run_vggt_pipeline(
        image_paths=args.images,
        param_paths=args.params,
        output_ply=args.output,
        conf_threshold=args.conf_threshold,
        icp_max_distance=args.icp_distance,
        icp_max_iter=args.icp_iterations,
        save_depth_dir=args.save_depthmaps,
    )
