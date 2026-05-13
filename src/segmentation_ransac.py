"""
segmentation_ransac.py — Ground plane removal and truck clustering using
RANSAC plane fitting and DBSCAN spatial clustering.

Pipeline
--------
1. Load the reconstructed .ply point cloud.
2. Fit a ground plane with RANSAC (z = ax + by + c).
3. Compute signed distances from every point to the plane.
4. Keep only points above a height threshold (foreground).
5. Cluster foreground points with DBSCAN.
6. Reject clusters below a minimum point count.
7. Write per-cluster .ply files and a summary report.

Author:  Rochak Badyal
Course:  EE 5271, University of Minnesota
"""

import argparse
import math
from pathlib import Path

import numpy as np
import open3d as o3d
from sklearn.cluster import DBSCAN
from sklearn.linear_model import LinearRegression, RANSACRegressor

from utils import load_point_cloud

# ---------------------------------------------------------------------------
# Defaults  (can be overridden via CLI flags)
# ---------------------------------------------------------------------------
DEFAULTS = {
    "plane_threshold": 0.02,      # RANSAC plane thickness tolerance (m)
    "height_above_plane": 0.03,   # Min height above ground to keep (m)
    "keep_side": "positive",
    "dbscan_eps": 0.035,          # DBSCAN neighbourhood radius (m)
    "dbscan_min_samples": 80,     # Min neighbours for a core point
    "min_cluster_size": 500,      # Min points to keep a cluster
    "random_state": 0,
}


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def write_ply(path: Path, points: np.ndarray) -> None:
    """Write an (N, 3) float64 array as a binary-little-endian PLY file."""
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment Created by segmentation_ransac.py\n"
        f"element vertex {len(points)}\n"
        "property double x\nproperty double y\nproperty double z\n"
        "end_header\n"
    )
    with path.open("wb") as f:
        f.write(header.encode("ascii"))
        f.write(np.asarray(points, dtype="<f8").tobytes())
    print(f"  Saved → {path}  ({len(points):,} pts)")


# ---------------------------------------------------------------------------
# Ground plane estimation
# ---------------------------------------------------------------------------

def fit_plane(points: np.ndarray, residual_threshold: float,
              random_state: int) -> dict:
    """
    Fit a plane z = ax + by + c using RANSAC.

    Returns a dict with keys:
        a, b, c         — plane coefficients
        normal          — unit normal vector (3,)
        distances       — perpendicular distance of each point to the plane
        inlier_mask     — bool array (N,) marking plane inliers
    """
    xy = points[:, :2]
    z  = points[:, 2]

    model = RANSACRegressor(
        estimator=LinearRegression(),
        residual_threshold=residual_threshold,
        random_state=random_state,
        min_samples=max(3, int(0.01 * len(points))),
    )
    model.fit(xy, z)

    a, b = model.estimator_.coef_
    c    = model.estimator_.intercept_

    denom  = math.sqrt(a * a + b * b + 1.0)
    normal = np.array([-a, -b, 1.0]) / denom

    predicted  = a * points[:, 0] + b * points[:, 1] + c
    distances  = np.abs(points[:, 2] - predicted) / denom

    print(f"  Ground plane: z = {a:.4f}x + {b:.4f}y + {c:.4f} "
          f"| inliers {int(np.sum(model.inlier_mask_)):,} / {len(points):,}")

    return {
        "a": float(a), "b": float(b), "c": float(c),
        "normal": normal,
        "distances": distances,
        "inlier_mask": model.inlier_mask_,
    }


# ---------------------------------------------------------------------------
# Main segmentation function
# ---------------------------------------------------------------------------

def segment(
    input_ply: str,
    outdir: str,
    plane_threshold: float = DEFAULTS["plane_threshold"],
    height_above_plane: float = DEFAULTS["height_above_plane"],
    keep_side: str = DEFAULTS["keep_side"],
    dbscan_eps: float = DEFAULTS["dbscan_eps"],
    dbscan_min_samples: int = DEFAULTS["dbscan_min_samples"],
    min_cluster_size: int = DEFAULTS["min_cluster_size"],
    random_state: int = DEFAULTS["random_state"],
) -> None:

    input_path = Path(input_ply)
    base_outdir = Path(outdir) / input_path.stem
    base_outdir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load point cloud
    # ------------------------------------------------------------------
    print(f"Loading: {input_path}")
    points = load_point_cloud(str(input_path))
    print(f"  {len(points):,} points loaded")

    # ------------------------------------------------------------------
    # 2. Fit ground plane with RANSAC
    # ------------------------------------------------------------------
    print("Fitting ground plane (RANSAC) …")
    plane = fit_plane(points, plane_threshold, random_state)

    # ------------------------------------------------------------------
    # 3. Signed height above/below the plane
    # ------------------------------------------------------------------
    a, b, c = plane["a"], plane["b"], plane["c"]
    denom = math.sqrt(a * a + b * b + 1.0)
    signed_h = (points[:, 2] - (a * points[:, 0] + b * points[:, 1] + c)) / denom

    if keep_side == "positive":
        keep_mask = signed_h > height_above_plane
    else:
        keep_mask = signed_h < -height_above_plane

    foreground = points[keep_mask]
    print(f"  Foreground points (above {height_above_plane} m): {len(foreground):,}")

    # ------------------------------------------------------------------
    # 4. DBSCAN clustering
    # ------------------------------------------------------------------
    kept_clusters = []
    if len(foreground) > 0:
        print(f"Running DBSCAN (eps={dbscan_eps}, min_samples={dbscan_min_samples}) …")
        labels = DBSCAN(
            eps=dbscan_eps, min_samples=dbscan_min_samples
        ).fit_predict(foreground)

        unique_labels = sorted(set(labels))
        for cid in unique_labels:
            if cid < 0:
                continue                         # noise label
            cluster_pts = foreground[labels == cid]
            if len(cluster_pts) >= min_cluster_size:
                kept_clusters.append((cid, cluster_pts))

        print(f"  Clusters found: {sum(1 for l in unique_labels if l >= 0)} "
              f"→ kept (≥{min_cluster_size} pts): {len(kept_clusters)}")

    # ------------------------------------------------------------------
    # 5. Write outputs
    # ------------------------------------------------------------------
    write_ply(base_outdir / "foreground_points.ply", foreground)
    write_ply(base_outdir / "ground_inliers.ply", points[plane["inlier_mask"]])

    summary_lines = [
        f"input={input_path}",
        f"outdir={base_outdir}",
        f"point_count={len(points)}",
        f"plane_threshold={plane_threshold}",
        f"height_above_plane={height_above_plane}",
        f"keep_side={keep_side}",
        f"plane_normal={plane['normal'].tolist()}",
        f"plane_coeffs=[a={a:.6f}, b={b:.6f}, c={c:.6f}]",
        f"plane_inliers={int(np.sum(plane['inlier_mask']))}",
        f"foreground_points={len(foreground)}",
        f"dbscan_eps={dbscan_eps}",
        f"dbscan_min_samples={dbscan_min_samples}",
        f"min_cluster_size={min_cluster_size}",
        f"cluster_count={len(kept_clusters)}",
    ]

    for idx, (_, cluster_pts) in enumerate(kept_clusters):
        centroid = cluster_pts.mean(axis=0)
        bbox_min = cluster_pts.min(axis=0)
        bbox_max = cluster_pts.max(axis=0)
        summary_lines.append(
            f"cluster_{idx}: size={len(cluster_pts)} "
            f"centroid={centroid.tolist()} "
            f"bbox_min={bbox_min.tolist()} "
            f"bbox_max={bbox_max.tolist()}"
        )
        write_ply(base_outdir / f"cluster_{idx}.ply", cluster_pts)

    summary_text = "\n".join(summary_lines) + "\n"
    (base_outdir / "summary.txt").write_text(summary_text, encoding="ascii")
    print(f"\nSummary written → {base_outdir / 'summary.txt'}")
    print(summary_text)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="RANSAC + DBSCAN ground plane removal and truck clustering."
    )
    p.add_argument("--input-ply", required=True,
                   help="Input .ply point cloud path.")
    p.add_argument("--outdir", default="segmentation_results",
                   help="Root output directory (default: segmentation_results).")
    p.add_argument("--plane-threshold", type=float,
                   default=DEFAULTS["plane_threshold"],
                   help=f"RANSAC plane thickness (m, default {DEFAULTS['plane_threshold']}).")
    p.add_argument("--height-above-plane", type=float,
                   default=DEFAULTS["height_above_plane"],
                   help=f"Min height above ground (m, default {DEFAULTS['height_above_plane']}).")
    p.add_argument("--keep-side", choices=["positive", "negative"],
                   default=DEFAULTS["keep_side"])
    p.add_argument("--dbscan-eps", type=float,
                   default=DEFAULTS["dbscan_eps"],
                   help=f"DBSCAN eps (m, default {DEFAULTS['dbscan_eps']}).")
    p.add_argument("--dbscan-min-samples", type=int,
                   default=DEFAULTS["dbscan_min_samples"])
    p.add_argument("--min-cluster-size", type=int,
                   default=DEFAULTS["min_cluster_size"])
    p.add_argument("--random-state", type=int,
                   default=DEFAULTS["random_state"])
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    segment(
        input_ply=args.input_ply,
        outdir=args.outdir,
        plane_threshold=args.plane_threshold,
        height_above_plane=args.height_above_plane,
        keep_side=args.keep_side,
        dbscan_eps=args.dbscan_eps,
        dbscan_min_samples=args.dbscan_min_samples,
        min_cluster_size=args.min_cluster_size,
        random_state=args.random_state,
    )
