#!/usr/bin/env bash
# 下载指定数据集的 graph.json 到 tot/data/<dataset>
set -e

# ---- 解析参数 --------------------------------------------------------------
DATASET=""
if [[ "$1" == "--data" || "$1" == "--dataset" ]]; then
    DATASET="$2"
else
    DATASET="$1"
fi

if [ -z "$DATASET" ]; then
    echo "用法: $0 [--data|--dataset] <dataset_name>" >&2
    exit 1
fi

DATA_DIR="tot/data/$DATASET"
mkdir -p "$DATA_DIR"

# ---- 选择对应的 Google Drive 文件 ID --------------------------------------
case "$DATASET" in
  amazon)
    FILE_ID="REPLACE_WITH_AMAZON_FILE_ID"    # TODO: 替换为真实文件 ID
    ;;
  biomedical)
    FILE_ID="REPLACE_WITH_BIOMEDICAL_FILE_ID"    # TODO: 替换为真实文件 ID
    ;;
  goodreads)
    FILE_ID="REPLACE_WITH_GOODREADS_FILE_ID"    # TODO: 替换为真实文件 ID
    ;;
  legal)
    FILE_ID="REPLACE_WITH_LEGAL_FILE_ID"    # TODO: 替换为真实文件 ID
    ;;
  maple)
    FILE_ID="REPLACE_WITH_MAPLE_FILE_ID"    # TODO: 替换为真实文件 ID
    ;;
  dblp)
    FILE_ID="REPLACE_WITH_DBLP_FILE_ID"    # TODO: 替换为真实文件 ID
    ;;
  *)
    echo "未知的数据集: $DATASET" >&2
    exit 1
    ;;
esac

# ---- 安装 gdown（若尚未安装） --------------------------------------------
python - <<'PY'
import importlib.util, subprocess, sys
if importlib.util.find_spec("gdown") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gdown"])
PY

echo "[↓] 正在下载 $DATASET 的 graph.json ..."
gdown --id "$FILE_ID" --output "$DATA_DIR/graph.json" --quiet --no-cookies
echo "[✓] $DATASET 的 graph.json 已保存至 $DATA_DIR/graph.json"
