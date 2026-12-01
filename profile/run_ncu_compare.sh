#!/usr/bin/env bash
# 一键在 H100 上抓取 Ours (Triton W4A16) vs Humming (W4A16) 的 NCU 报表 + 自动导出对比表
#
# 用法示例：
#   1. 完整对比（Ours vs Humming，默认测 T=1, 8, 32）：
#        bash profile/run_ncu_compare.sh
#   2. 自定义 Token 列表与输出目录：
#        TOKENS="1 8 32" OUT_DIR="ncu_results/v1" bash profile/run_ncu_compare.sh
#   3. 暂未装 Humming，只先抓 Ours 自己的 NCU：
#        OURS_ONLY=1 TOKENS="1 8 32" bash profile/run_ncu_compare.sh
#   4. 想要更轻量/更快的抓取（默认 full，含 Roofline + Source + Warp Stall）：
#        NCU_SET=detailed bash profile/run_ncu_compare.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/test:${PYTHONPATH:-}"

TOKENS="${TOKENS:-1 8 32}"
OUT_DIR="${OUT_DIR:-ncu_results/v1}"
NCU_SET="${NCU_SET:-full}"
OURS_ONLY="${OURS_ONLY:-0}"
BLOCK_M="${BLOCK_M:-16}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "${OUT_DIR}"

if ! command -v ncu >/dev/null 2>&1; then
    echo "[Error] 未找到 ncu 命令，请确认 CUDA Toolkit / Nsight Compute 已加入 PATH。"
    exit 1
fi

echo "========================================================================"
echo " NCU 对比抓取配置"
echo "   TOKENS    = ${TOKENS}"
echo "   OUT_DIR   = ${OUT_DIR}"
echo "   NCU_SET   = ${NCU_SET}"
echo "   OURS_ONLY = ${OURS_ONLY}"
echo "   BLOCK_M   = ${BLOCK_M}"
echo "========================================================================"

for T in ${TOKENS}; do
    echo ""
    echo ">>> [T=${T}] 开始 NCU 抓取 (cold L2 + --profile-from-start off)..."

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

    # 1. 一次抓取生成完整 .ncu-rep（可直接拖到 Nsight Compute GUI 看 Roofline / SASS / Baseline Compare）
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

    # 2. 从 .ncu-rep 瞬时导出 raw CSV（0 GPU 耗时）
    ncu --import "${REP_BASE}.ncu-rep" --csv --page raw > "${CSV_FILE}"

    # 3. 解析打印并保存 Markdown 对比表
    "${PYTHON_BIN}" profile/parse_ncu_csv.py "${CSV_FILE}" "${PARSE_FLAGS[@]}" | tee "${MD_FILE}"
done

echo ""
echo "========================================================================"
echo " 全部 NCU 抓取完成！产物位于: ${OUT_DIR}/"
echo "   - *.ncu-rep    : 拖入本地 Nsight Compute GUI 可做 Roofline / SASS 对比"
echo "   - *_summary.md : 直接贴回对话做逐项瓶颈诊断"
echo "========================================================================"
