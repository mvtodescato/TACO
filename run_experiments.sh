#!/bin/bash
# =============================================================================
# run_experiment.sh
#
# Runs the full pipeline: (1) extract/save logits, (2) run TACO from logits.
#
# USAGE:
#   ./run_experiment.sh
#
# This runs with the DEFAULT parameters below (imagenet200 vs. textures).
# To try different settings, just edit the variables in the CONFIG section —
# you don't need to touch anything below it. A few ready-made examples of
# other configs are commented out at the bottom of the CONFIG section.
# =============================================================================

set -e  # stop immediately if any command fails

# ------------------------------------------------------------------------- #
# CONFIG — edit these to change what gets run
# ------------------------------------------------------------------------- #

# --- Shared dataset / model settings (used by both scripts) ---
DATASET="imagenet200"            # ID dataset, e.g. imagenet200, ooddb_dtd_0
OOD_DATASET="textures"           # OOD dataset, e.g. ssb_hard, ooddb_dtd_0
CLIP="openai"                    # openai | openclip (CLIP library)
BACKBONE="ViT-B/16"              # e.g. ViT-B-16, ViT-L-14, RN50, EVA02-B-16 etc
SEED=1
ROOT_PATH="./datasets/"          # make sure this is updated to point to the datasets folder on your machine
ROOT_PATH_IMGLIST="./datasets/"
BATCH_SIZE=16
RESULTS_PATH="./results/"
USE_CACHE=true                   # true -> pass --cache, false -> don't. If it is true, the script will try to load cached CLIP features and labels if they exist (this avoids redundant computation).
ALREADY_SOFTMAXED=false          # true -> pass --already_softmaxed -> indicates that the loaded logits are already softmaxed, false -> don't pass the flag. If it is true, the script will skip softmaxing the loaded logits before running TACO.

# --- save_logits.py specific ---
OUTPUT_DIR="./logits/"
CUPL_FOLDER=""                   # leave empty to use basic prompt templates, or specify --cupl_folder ./cupl_descriptions to use LLM class descriptions

# --- run_from_logits.py specific ---
CLASSIFIER="zlap"                # zlap | inmap_only | inmap_zlap | transclip
# TACO parameters:
if [ "$DATASET" = "imagenet1k" ]
then
    LAMBDA_RATIO=0.1
    OMEGA=1000
else
    LAMBDA_RATIO=0.2
    OMEGA=200
fi
K=10                             # recommended default value
FPS="conventional"               # random | conventional (both perform well, but random has more variation in results, so conventional is recommended for reproducibility)

# -----------------------------------------------------------------------
# EXAMPLES — uncomment and tweak one of these blocks instead of the
# defaults above if you want to quickly switch setups.
# -----------------------------------------------------------------------

# Example: run TACO on TransCLIP logits instead of ZLAP, on the same dataset pair
# CLASSIFIER="transclip"

# Example: different dataset pair + openclip backbone
# DATASET="ooddb_dtd_0"
# OOD_DATASET="ooddb_dtd_0"
# CLIP="openclip"
# BACKBONE="coca_ViT-L-14"

# ------------------------------------------------------------------------- #
# Below this line: builds and runs the commands. No need to edit.
# ------------------------------------------------------------------------- #

# Build optional flags
CACHE_FLAG=""
[ "$USE_CACHE" = true ] && CACHE_FLAG="--cache"

CUPL_FLAG=""
[ -n "$CUPL_FOLDER" ] && CUPL_FLAG="--cupl_folder $CUPL_FOLDER"

ALREADY_SOFTMAXED_FLAG=""
[ "$ALREADY_SOFTMAXED" = true ] && ALREADY_SOFTMAXED_FLAG="--already_softmaxed"

echo "=============================================================="
echo "Step 1/2: Extracting logits for ${DATASET} vs. ${OOD_DATASET}"
echo "=============================================================="

python save_logits.py \
    --dataset "$DATASET" \
    --ood_dataset "$OOD_DATASET" \
    --clip "$CLIP" \
    --root_path "$ROOT_PATH" \
    --root_path_imglist "$ROOT_PATH_IMGLIST" \
    --seed "$SEED" \
    --backbone "$BACKBONE" \
    --batch_size "$BATCH_SIZE" \
    --results_path "$RESULTS_PATH" \
    --output_dir "$OUTPUT_DIR" \
    $CUPL_FLAG \
    $CACHE_FLAG

echo "=============================================================="
echo "Step 2/2: Running classifier '${CLASSIFIER}' from saved logits"
echo "=============================================================="

python run_from_logits.py \
    --logits_dir "$OUTPUT_DIR" \
    --classifier "$CLASSIFIER" \
    --dataset "$DATASET" \
    --ood_dataset "$OOD_DATASET" \
    --clip "$CLIP" \
    --root_path "$ROOT_PATH" \
    --root_path_imglist "$ROOT_PATH_IMGLIST" \
    --seed "$SEED" \
    --backbone "$BACKBONE" \
    --lambda_ratio "$LAMBDA_RATIO" \
    --omega "$OMEGA" \
    --k "$K" \
    --batch_size "$BATCH_SIZE" \
    --results_path "$RESULTS_PATH" \
    --fps "$FPS" \
    $CUPL_FLAG \
    $ALREADY_SOFTMAXED_FLAG \
    $CACHE_FLAG

echo "Done. Results saved under: ${RESULTS_PATH}"
