#!/usr/bin/env bash
# 下载 Google Drive 文件夹里的所有数据到 tot/data
set -e

DATA_DIR="tot/data"
FOLDER_ID="1u-v2jZeWsGwNiDCG2ceoL9YNEAP74bVy"

mkdir -p "$DATA_DIR"

# 安装 gdown（若尚未装）
python - <<'PY'
import importlib.util, subprocess, sys
if importlib.util.find_spec("gdown") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gdown"])
PY

echo "[↓] Downloading data from Google Drive folder $FOLDER_ID ..."
gdown --folder --id "$FOLDER_ID" --output "$DATA_DIR" --quiet --no-cookies --recursive

echo "[✓] Data ready in $DATA_DIR"
