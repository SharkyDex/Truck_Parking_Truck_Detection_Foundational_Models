"""
segmentation_noh.py — Normal Orientation Histogram (NOH) ground plane removal.

Pipeline
--------
1. Load the reconstructed .ply point cloud.
2. Estimate per-point surface normals (hybrid KD-tree search).
3. Compute signed distance d = n · x for each point.
4. Convert normals to spherical coordinates (θ, ϕ).
5. Bin points into a 3D (θ, ϕ, d) accumulator with soft 3×3×3 voting.
6. Identify dense bins as plane candidates.
7. Remove the dominant plane cluster (ground surface).
8. Save the filtered (vehicle-only) cloud as a .ply file.

Author:  Rochak Badyal
Course:  EE 5271, University of Minnesota
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import open3d as o3d

from utils import filter_finite_points


# ---------------------------------------------------------------------------
# Normal estimation helpers
# ---------------------------------------------------------------------------

def estimate_normals(pcd: o3d.geometry.PointCloud,
                     radius: float = 0.08, max_nn: int = 50) -> o3d.geometry.PointCloud:
    """Estimate and orient surface normals using a hybrid KD-tree search."""
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius, max_nn=max_nn
        )
    )
    pcd.orient_normals_consistent_tangent_plane(max_nn)
    pcd.normalize_normals()
    return pcd


# ---------------------------------------------------------------------------
# Spherical coordinates
# ---------------------------------------------------------------------------

def normals_to_spherical(normals: np.ndarray):
    """
    Convert unit normals from Cartesian to spherical coordinates.

    Returns
    -------
    theta : azimuthal angle ∈ (−π, π)
    phi   : polar angle     ∈ [0, π]
    """
    x, y, z = normals[:, 0], normals[:, 1], normals[:, 2]
    theta = np.arctan2(y, x)
    phi   = np.arccos(np.clip(z, -1.0, 1.0))
    return theta, phi


# ---------------------------------------------------------------------------
# Accumulator binning
# ---------------------------------------------------------------------------

def build_accumulator(points: np.ndarray, normals: np.ndarray,
                      num_theta: int = 20, num_phi: int = 20,
                      num_d: int = 30) -> dict:
    """
    Soft-vote each point into its 3×3×3 neighbourhood of (θ, ϕ, d) bins.

    Returns
    -------
    bins : dict  mapping (θ_bin, ϕ_bin, d_bin) → list of point indices
    """
    # Signed distance d = n · x, then standardise
    d = np.einsum("ij,ij->i", points, normals)
    d = (d - np.mean(d)) / (np.std(d) + 1e-8)

    theta, phi = normals_to_spherical(normals)

    # Discretise into integer bin indices
    theta_bin = ((theta + np.pi) / (2 * np.pi) * num_theta).astype(int)
    phi_bin   = (phi / np.pi * num_phi).astype(int)
    d_min, d_max = d.min(), d.max()
    d_bin = ((d - d_min) / (d_max - d_min + 1e-8) * num_d).astype(int)

    theta_bin = np.clip(theta_bin, 0, num_theta - 1)
    phi_bin   = np.clip(phi_bin,   0, num_phi   - 1)
    d_bin     = np.clip(d_bin,     0, num_d     - 1)

    bins: dict = defaultdict(list)
    for i in range(len(points)):
        for dt in (-1, 0, 1):
            for dp in (-1, 0, 1):
                for dd in (-1, 0, 1):
                    key = (theta_bin[i] + dt,
                           phi_bin[i]   + dp,
                           d_bin[i]     + dd)
                    if (0 <= key[0] < num_theta and
                            0 <= key[1] < num_phi and
                            0 <= key[2] < num_d):
                        bins[key].append(i)
    return bins


# ---------------------------------------------------------------------------
# Main NOH segmentation function
# ---------------------------------------------------------------------------

def remove_ground_noh(
    input_ply: str,
    output_ply: str,
    normal_radius: float = 0.08,
    normal_max_nn: int = 50,
    min_bin_points: int = 1000,
    planes_to_remove: int = 1,
) -> None:
    """
    Remove ground plane(s) from a point cloud using Normal Orientation Histogram.

    Parameters
    ----------
    input_ply        : str   Input .ply file path.
    output_ply       : str   Output .ply file path (ground removed).
    normal_radius    : float KD-tree search radius for normal estimation (m).
    normal_max_nn    : int   Max neighbours for normal estimation.
    min_bin_points   : int   Minimum votes for a bin to be a plane candidate.
    planes_to_remove : int   Number of dominant plane clusters to strip.
    """
    # ------------------------------------------------------------------
    # 1. Load and prepare
    # ------------------------------------------------------------------
    print(f"Loading: {input_ply}")
    pcd = o3d.io.read_point_cloud(input_ply)
    if pcd.is_empty():
        raise ValueError(f"Empty point cloud: {input_ply}")

    print(f"  {len(pcd.points):,} points loaded")

    # ------------------------------------------------------------------
    # 2. Estimate normals
    # ------------------------------------------------------------------
    print("Estimating surface normals …")
    pcd = estimate_normals(pcd, radius=normal_radius, max_nn=normal_max_nn)

    points  = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)

    # ------------------------------------------------------------------
    # 3. Build (θ, ϕ, d) accumulator with soft voting
    # ------------------------------------------------------------------
    print("Building Normal Orientation Histogram …")
    bins = build_accumulator(points, normals)

    # ------------------------------------------------------------------
    # 4. Identify plane candidates
    # ------------------------------------------------------------------
    plane_clusters = sorted(
        [v for v in bins.values() if len(v) >= min_bin_points],
        key=len, reverse=True,
    )
    print(f"  Plane-like clusters found: {len(plane_clusters)}")
    for i, cluster in enumerate(plane_clusters[:5]):
        z_avg = np.mean(points[cluster][:, 2])
        print(f"    Plane {i}: {len(cluster):,} votes | avg z = {z_avg:.3f}")

    # ------------------------------------------------------------------
    # 5. Remove dominant plane(s)
    # ------------------------------------------------------------------
    removed_mask = np.zeros(len(points), dtype=bool)
    for i, cluster in enumerate(plane_clusters[:planes_to_remove]):
        removed_mask[cluster] = True
        print(f"  Removing plane {i}: {len(cluster):,} points")

    keep_mask = ~removed_mask
    print(f"  Remaining (non-ground) points: {keep_mask.sum():,}")

    # ------------------------------------------------------------------
    # 6. Build and save output point cloud
    # ------------------------------------------------------------------
    pcd_out = o3d.geometry.PointCloud()
    pcd_out.points  = o3d.utility.Vector3dVector(points[keep_mask])
    pcd_out.normals = o3d.utility.Vector3dVector(normals[keep_mask])

    # Neutral grey colour so downstream tools can apply their own mapping
    gray = np.full((keep_mask.sum(), 3), 0.6)
    pcd_out.colors = o3d.utility.Vector3dVector(gray)

    Path(output_ply).parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(output_ply, pcd_out)
    print(f"\nSaved ground-removed cloud → {output_ply}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="NOH-based ground plane removal for truck parking point clouds."
    )
    p.add_argument("--input-ply", required=True,
                   help="Input .ply point cloud.")
    p.add_argument("--output", default="planes_removed.ply",
                   help="Output .ply path (default: planes_removed.ply).")
    p.add_argument("--radius", type=float, default=0.08,
                   help="Normal estimation search radius (m, default 0.08).")
    p.add_argument("--max-nn", type=int, default=50,
                   help="Max neighbours for normal estimation (default 50).")
    p.add_argument("--min-bin-points", type=int, default=1000,
                   help="Min votes for a bin to be a plane candidate (default 1000).")
    p.add_argument("--planes-to-remove", type=int, default=1,
                   help="Number of dominant planes to strip (default 1).")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    remove_ground_noh(
        input_ply=args.input_ply,
        output_ply=args.output,
        normal_radius=args.radius,
        normal_max_nn=args.max_nn,
        min_bin_points=args.min_bin_points,
        planes_to_remove=args.planes_to_remove,
    )
