#!/usr/bin/env bash
# run_all.sh — Run the full truck parking 3D perception pipeline.
#
# Edit the variables in the CONFIGURATION section below to match your data
# layout, then run:
#
#   bash scripts/run_all.sh
#
# Authors: Ammar Attaalla, Mohammed Jassim Jahubar Ali, Rochak Badyal,
#          Samrug Narayanan, Tarun Mudaliar

set -euo pipefail

# ============================================================
# CONFIGURATION — edit these paths before running
# ============================================================

DATA_ROOT="data"

# Camera images (Paxico EB — daytime example)
IMG_C3="${DATA_ROOT}/images/Paxico_EB/C3/image_C3.jpg"
IMG_E1="${DATA_ROOT}/images/Paxico_EB/E1/image_E1.jpg"
IMG_W1="${DATA_ROOT}/images/Paxico_EB/W1/image_W1.jpg"

# Tsai calibration files (one per camera)
PARAM_C3="${DATA_ROOT}/camera_params/Cam_Para_WP_Paxico_EB_C3_21.npz"
PARAM_E1="${DATA_ROOT}/camera_params/Cam_Para_WP_Paxico_EB_E1_21.npz"
PARAM_W1="${DATA_ROOT}/camera_params/Cam_Para_WP_Paxico_EB_W1_31.npz"

# Output directories
OUT_DIR="outputs"
DEPTH_DIR="${OUT_DIR}/depthmaps"
SEG_DIR="${OUT_DIR}/segmentation"

VGGT_PLY="${OUT_DIR}/vggt_paxico_eb.ply"
DA3_PLY="${OUT_DIR}/da3_paxico_eb.ply"
NOH_PLY="${OUT_DIR}/vggt_noh_vehicles.ply"

# ============================================================
# PIPELINE
# ============================================================

echo "============================================"
echo " Step 1 — VGGT multi-view reconstruction"
echo "============================================"
python src/vggt_pipeline.py \
  --images "${IMG_C3}" "${IMG_E1}" "${IMG_W1}" \
  --params "${PARAM_C3}" "${PARAM_E1}" "${PARAM_W1}" \
  --output "${VGGT_PLY}" \
  --save-depthmaps "${DEPTH_DIR}"

echo ""
echo "============================================"
echo " Step 2 — Depth Anything V3 reconstruction"
echo "============================================"
python src/da3_pipeline.py \
  --images "${IMG_C3}" "${IMG_E1}" "${IMG_W1}" \
  --params "${PARAM_C3}" \
  --output "${DA3_PLY}" \
  --save-depthmaps "${DEPTH_DIR}"

echo ""
echo "============================================"
echo " Step 3 — RANSAC + DBSCAN segmentation"
echo "          (on VGGT cloud)"
echo "============================================"
python src/segmentation_ransac.py \
  --input-ply "${VGGT_PLY}" \
  --outdir "${SEG_DIR}"

echo ""
echo "============================================"
echo " Step 4 — NOH ground plane removal"
echo "          (on VGGT cloud)"
echo "============================================"
python src/segmentation_noh.py \
  --input-ply "${VGGT_PLY}" \
  --output "${NOH_PLY}"

echo ""
echo "All done. Outputs written to: ${OUT_DIR}/"
