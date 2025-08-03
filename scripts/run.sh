#!/usr/bin/env bash
# --------------------------------------------------------------
# Convenience wrapper to run ToT on a *single* dataset.
#
# 支持两种调用方式 (任选其一)：
#   1) bash scripts/run.sh biomedical  runs/out.json  [extra args]
#   2) bash scripts/run.sh tot/data/biomedical  runs/out.json  [extra args]
#
# 自动逻辑：
#   • 若 graph.json 缺失 → 调用 scripts/get_data.sh <dataset> 下载
#   • 其余参数完全透传给 python -m tot.run
# --------------------------------------------------------------
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "用法: bash scripts/run.sh <dataset|data_dir> <save_file> [extra args]" >&2
  exit 1
fi

FIRST_ARG=$1          # 可能是 'biomedical' 或 'tot/data/biomedical'
SAVE_FILE=$2
shift 2               # 剩余参数透传给 tot.run

# ---------- 判定路径 / 数据集名 ----------
if [[ -f "$FIRST_ARG/graph.json" ]]; then
  DATA_DIR="$FIRST_ARG"
  DATASET="$(basename "$DATA_DIR")"
else
  DATASET="$FIRST_ARG"
  DATA_DIR="tot/data/$DATASET"
fi
GRAPH_PATH="$DATA_DIR/graph.json"

# ---------- 自动下载 graph.json ----------
if [[ ! -f "$GRAPH_PATH" ]]; then
  echo "[i] $GRAPH_PATH 缺失，自动下载 ..."
  bash "$(dirname "$0")/get_data.sh" "$DATASET"
fi

# ---------- 运行 tot.run ----------
python -m tot.run \
  --data "$DATASET" \
  --save_file "$SAVE_FILE" \
  "$@"        # 把其余参数原样带过去

