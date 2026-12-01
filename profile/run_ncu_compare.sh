#!/usr/bin/env bash
# Capture Nsight Compute reports and Markdown summaries for W4A16 MoE kernels on H100.
#
# Usage:
#   bash profile/run_ncu_compare.sh
#   TOKENS="1 8 64" OUT_DIR="profiles/ncu" bash profile/run_ncu_compare.sh
#   OURS_ONLY=1 TOKENS="1 8 64" bash profile/run_ncu_compare.sh
#   NCU_SET=detailed bash profile/run_ncu_compare.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

TOKENS="${TOKENS:-1 8 32}"
OUT_DIR="${OUT_DIR:-profiles/ncu}"
NCU_SET="${NCU_SET:-full}"
OURS_ONLY="${OURS_ONLY:-0}"
BLOCK_M="${BLOCK_M:-16}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "${OUT_DIR}"

if ! command -v ncu >/dev/null 2>&1; then
    echo "[Error] ncu not found in PATH." >&2
    exit 1
fi

echo "NCU capture config: TOKENS='${TOKENS}' OUT_DIR='${OUT_DIR}' NCU_SET='${NCU_SET}' OURS_ONLY=${OURS_ONLY} BLOCK_M=${BLOCK_M}"

for T in ${TOKENS}; do
    echo ""
    echo ">>> [T=${T}] Capturing NCU report..."

    REP_BASE="${OUT_DIR}/T${T}_all_gemms"
    CSV_FILE="${OUT_DIR}/T${T}_all_gemms.csv"
    MD_FILE="${OUT_DIR}/T${T}_summary.md"

    EXTRA_PY_ARGS=()
    NVTX_FLAGS=(
        --nvtx
        --nvtx-include "ours_gemm1/"
        --nvtx-include "ours_gemm1_fused/"
        --nvtx-include "ours_gemm2/"
    )
    PARSE_FLAGS=(--T "${T}")

    if [[ "${OURS_ONLY}" == "1" ]]; then
        EXTRA_PY_ARGS+=(--ours-only)
        PARSE_FLAGS+=(--ours-only)
    else
        NVTX_FLAGS+=(
            --nvtx-include "humming_gemm1/"
            --nvtx-include "humming_gemm2/"
        )
    fi

    ncu \
        --set "${NCU_SET}" \
        --profile-from-start off \
        --cache-control all \
        --clock-control base \
        --force-overwrite \
        "${NVTX_FLAGS[@]}" \
        -o "${REP_BASE}" \
        "${PYTHON_BIN}" profile/ncu_target.py \
            --mode all_gemms \
            --T "${T}" \
            --block-m "${BLOCK_M}" \
            "${EXTRA_PY_ARGS[@]}"

    ncu --import "${REP_BASE}.ncu-rep" --csv --page raw > "${CSV_FILE}"
    "${PYTHON_BIN}" profile/parse_ncu_csv.py "${CSV_FILE}" "${PARSE_FLAGS[@]}" | tee "${MD_FILE}"
done

echo ""
echo "NCU capture finished. Outputs written to ${OUT_DIR}/"
