#!/usr/bin/env bash
set -euo pipefail

PROJECT="fathomnet-yolo-hierarchy"

# Use the runs directory configured in Ultralytics.
YOLO_RUNS_DIR="$(python -c 'from pathlib import Path; from ultralytics.utils import SETTINGS; print(Path(SETTINGS["runs_dir"]).expanduser().resolve())')"

TRAIN_ROOT="${YOLO_RUNS_DIR}/detect/${PROJECT}"
EVAL_ROOT="${YOLO_RUNS_DIR}/fathomnet-hierarchy"

# Use the original run if available, otherwise use its portable configuration.
BASE_ARGS="${TRAIN_ROOT}/yolo11s_hxe_a0p1_w1p0_seed42/args.yaml"

if [[ ! -f "$BASE_ARGS" ]]; then
    BASE_ARGS="baseline_configs/fgvc25/hxe_multiseed.yaml"
fi

DATA="prepared/fathomnet/data.yaml"
TAXONOMY="metadata/taxonomy_fathomnet2025.json"

SEEDS=(42 43 44)
ALPHAS=(0.1 0.2 0.4 0.6)

export WANDB_RUN_GROUP="multiseed_native_hxe_lambda1"

# Check required files before starting any training.
for FILE in "$BASE_ARGS" "$DATA" "$TAXONOMY"; do
    if [[ ! -f "$FILE" ]]; then
        printf 'Missing file: %s\n' "$FILE" >&2
        exit 1
    fi
done

python -m fathomnet_yolo.visualization --help >/dev/null

# Return one of: new, trained, evaluated.
# Stop if an existing training run is incomplete or incompatible.
run_status() {
    python - "$TRAIN_ROOT/$1" "$EVAL_ROOT" "$2" "$3" "$4" <<'PY'
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import yaml

folder = Path(sys.argv[1])
evaluations = Path(sys.argv[2])
seed = int(sys.argv[3])
alpha = float(sys.argv[4])
weight = float(sys.argv[5])

if not folder.exists():
    print("new")
    sys.exit(0)

required = [
    folder / "args.yaml",
    folder / "results.csv",
    folder / "weights/best.pt",
]

if not all(path.is_file() for path in required):
    sys.exit(
        f"Incomplete run: {folder}. "
        "Check it before restarting the campaign."
    )

cfg = yaml.safe_load(required[0].read_text())

with required[1].open() as stream:
    rows = list(csv.DictReader(stream))

if not rows or int(float(rows[-1]["epoch"])) != 100:
    sys.exit(
        f"Training has not reached epoch 100: {folder}. "
        "Resume this run separately."
    )

if (
    int(cfg["seed"]) != seed
    or int(cfg["epochs"]) != 100
    or not math.isclose(float(cfg.get("hxe_weight", 0)), weight)
    or (
        weight != 0
        and not math.isclose(float(cfg["hxe_alpha"]), alpha)
    )
):
    sys.exit(
        f"Existing configuration does not match the requested run: {folder}"
    )

digest = hashlib.sha256(required[2].read_bytes()).hexdigest()

for path in evaluations.glob(
    f"{folder.name}_val*/evaluation_summary.json"
):
    report = json.loads(path.read_text())

    if (
        report["checkpoint"]["sha256"] == digest
        and report["split"] == "val"
        and (path.parent / "hierarchy_matches.json").is_file()
    ):
        print("evaluated")
        sys.exit(0)

print("trained")
PY
}

run_one() {
    local SEED="$1"
    local ALPHA="$2"
    local WEIGHT="$3"
    local NAME="$4"
    local STATE

    STATE="$(run_status "$NAME" "$SEED" "$ALPHA" "$WEIGHT")"

    printf '\n%s: %s\n' "$NAME" "$STATE"

    # Training and evaluation already exist.
    if [[ "$STATE" == "evaluated" ]]; then
        return
    fi

    # Start a fresh training from the same pretrained checkpoint.
    if [[ "$STATE" == "new" ]]; then
        yolo detect train \
            cfg="$BASE_ARGS" \
            model=yolo11s.pt \
            pretrained=True \
            data="$DATA" \
            epochs=100 \
            patience=0 \
            resume=False \
            save_dir=None \
            exist_ok=False \
            seed="$SEED" \
            hxe_weight="$WEIGHT" \
            hxe_alpha="$ALPHA" \
            hxe_taxonomy="$TAXONOMY" \
            project="$PROJECT" \
            name="$NAME"

        STATE="$(run_status "$NAME" "$SEED" "$ALPHA" "$WEIGHT")"
    fi

    # Evaluate best.pt with the same protocol as previous runs.
    python -m fathomnet_yolo.evaluate_hierarchy \
        --model "${TRAIN_ROOT}/${NAME}/weights/best.pt" \
        --data "$DATA" \
        --taxonomy "$TAXONOMY" \
        --split val \
        --imgsz 640 \
        --batch 16 \
        --device 0 \
        --workers 4 \
        --diagnostic-conf 0.25 \
        --match-iou 0.5 \
        --iou 0.7 \
        --max-det 300 \
        --distance-mode edge_count \
        --project "$EVAL_ROOT" \
        --name "${NAME}_val"

    STATE="$(run_status "$NAME" "$SEED" "$ALPHA" "$WEIGHT")"

    if [[ "$STATE" != "evaluated" ]]; then
        printf 'Evaluation not confirmed: %s\n' "$NAME" >&2
        exit 1
    fi
}

for SEED in "${SEEDS[@]}"; do
    # Native baseline: the auxiliary HXE contribution is disabled.
    run_one \
        "$SEED" 0.0 0.0 \
        "yolo11s_native_seed${SEED}"

    # HXE variants: lambda remains fixed at 1.
    for ALPHA in "${ALPHAS[@]}"; do
        A_TAG="${ALPHA/./p}"

        run_one \
            "$SEED" "$ALPHA" 1.0 \
            "yolo11s_hxe_a${A_TAG}_w1p0_seed${SEED}"
    done
done

# Generate the English HTML report after all evaluations.
python -m fathomnet_yolo.visualization \
    --runs-dir "$YOLO_RUNS_DIR" \
    --taxonomy "$TAXONOMY" \
    --sweep alpha \
    --fixed-lambda 1 \
    --distance-mode edge_count \
    --output reports/multiseed_lambda1
