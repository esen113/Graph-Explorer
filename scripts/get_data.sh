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

# 如已存在 graph.json 则跳过下载
if [ -f "$DATA_DIR/graph.json" ]; then
    echo "[✓] $DATASET 的 graph.json 已存在，跳过下载"
    exit 0
fi

# ---- 选择对应的 Google Drive 文件 ID --------------------------------------
case "$DATASET" in
  amazon)
    FILE_ID="1zurQvUaki_6jkIAmtt_LiGVC4WxK0Mm3"
    ;;
  biomedical)
    FILE_ID="19cD-rw2JD92wteQy3XkAFl-TTDO7GJB5"
    ;;
  goodreads)
    FILE_ID="1ODQXY8Izx2AGydvCz6-KY5ZfruQ0M0D_"
    ;;
  legal)
    FILE_ID="1rNiRLXcWaOSzvbIvFJMSlLRwOla-0XEr"
    ;;
  maple)
    FILE_ID="ZklsbF8PgB5bitYTaRNjss1kk81ixEDre"
    ;;
  dblp)
    FILE_ID="1FT5YKD-FxGPVx-A5-6d4ixkJKZ-sUZEp"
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
gdown --id "$FILE_ID" --output "$DATA_DIR/graph.json" --no-cookies --fuzzy --quiet
echo "[✓] $DATASET 的 graph.json 已保存至 $DATA_DIR/graph.json"
