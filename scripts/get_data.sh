#!/usr/bin/env bash
# 下载 graph.json 到 tot/data/<dataset>，并从 GDrive 分片合并成 FAISS 索引
# 只用现成分片；不做在线 embedding
set -euo pipefail

# ---------------- 参数 ----------------
DATASET=""
OUT_ROOT="tot/data"
COSINE=0                # 0=点积(与你分片一致)；1=余弦(合并时做L2归一化)
KEEP_SHARDS=0           # 1=合并后保留分片

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data|--dataset) DATASET="$2"; shift 2 ;;
    --out-root)       OUT_ROOT="$2"; shift 2 ;;
    --cosine)         COSINE=1; shift ;;
    --keep-shards)    KEEP_SHARDS=1; shift ;;
    *)                DATASET="${1}"; shift ;;
  esac
done

if [[ -z "${DATASET}" ]]; then
  echo "用法: $0 --data <dataset>" >&2
  exit 1
fi

# --- graph.json 的文件ID（官方固定）
case "${DATASET}" in
  amazon)     FILE_ID="1zurQvUaki_6jkIAmtt_LiGVC4WxK0Mm3" ;;
  biomedical) FILE_ID="19cD-rw2JD92wteQy3XkAFl-TTDO7GJB5" ;;
  goodreads)  FILE_ID="1ODQXY8Izx2AGydvCz6-KY5ZfruQ0M0D_" ;;
  legal)      FILE_ID="1rNiRLXcWaOSzvbIvFJMSlLRwOla-0XEr" ;;
  maple)      FILE_ID="ZklsbF8PgB5bitYTaRNjss1kk81ixEDre" ;;
  dblp)       FILE_ID="1FT5YKD-FxGPVx-A5-6d4ixkJKZ-sUZEp" ;;
  *) echo "未知数据集: ${DATASET}" >&2; exit 1 ;;
esac

# --- 依赖（强制升级 gdown，避免旧版参数不兼容）
python - <<'PY'
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-qU", "gdown", "faiss-cpu", "numpy"])
PY

DATA_DIR="${OUT_ROOT}/${DATASET}"
INDEX_DIR="${DATA_DIR}/index"
SHARDS_DIR="${DATA_DIR}/shards"
mkdir -p "${DATA_DIR}" "${INDEX_DIR}" "${SHARDS_DIR}"

# --- 下载 graph.json（存在则跳过）
if [[ -f "${DATA_DIR}/graph.json" ]]; then
  echo "[✓] ${DATASET}/graph.json 已存在，跳过下载"
else
  echo "[↓] 下载 ${DATASET} 的 graph.json ..."
  gdown --id "${FILE_ID}" --output "${DATA_DIR}/graph.json" --no-cookies --fuzzy --quiet
  echo "[✓] 保存到 ${DATA_DIR}/graph.json"
fi

# --- 各数据集分片 Folder ID（占位都保留了；生医已填好）
case "${DATASET}" in
  amazon)     EMBEDS_FOLDER_ID="1I5HWYHaUjUSnybFAxIWc6C6TUxnPE384" ;;
  biomedical) EMBEDS_FOLDER_ID="1vPRM43gPdddHu0PCZ5dMhv7psi8oQQeR" ;;  # 你的 BIO 链接
  goodreads)  EMBEDS_FOLDER_ID="1So88mvJSLnFDPk_X64YRZ2_WsOJyd1gm" ;;
  legal)      EMBEDS_FOLDER_ID="FILL_ME_LEGAL_FOLDER_ID" ;;
  maple)      EMBEDS_FOLDER_ID="FILL_ME_MAPLE_FOLDER_ID" ;;
  dblp)       EMBEDS_FOLDER_ID="1ZbrPepGryb4y94vksYlAWpGwGtE3z9il" ;;
esac

if [[ "${EMBEDS_FOLDER_ID}" == FILL_ME_* ]]; then
  echo "[i] ${DATASET} 尚未配置分片 Folder ID。当前只下载了 graph.json。"
  echo "    需要时把脚本内该数据集的 FILL_ME_* 改成真实 Folder ID。"
  exit 0
fi

# --- 拉取分片文件夹（去掉了 --recursive）
echo "[↓] 从 Google Drive 文件夹拉取分片：${EMBEDS_FOLDER_ID}"
gdown --folder --id "${EMBEDS_FOLDER_ID}" -O "${SHARDS_DIR}" \
  || gdown --folder "https://drive.google.com/drive/folders/${EMBEDS_FOLDER_ID}" -O "${SHARDS_DIR}"

# --- 合并分片为索引
python - "${SHARDS_DIR}" "${INDEX_DIR}" "${COSINE}" <<'PY'
import sys, os, json, pickle, glob
import numpy as np, faiss

src   = sys.argv[1]
outd  = sys.argv[2]
cos   = int(sys.argv[3])==1

cands = glob.glob(os.path.join(src, "**", "manifest.json"), recursive=True)
if not cands:
    raise SystemExit("manifest.json 未找到，请检查分片目录")
man = json.load(open(cands[0], "r"))
dim = int(man["dim"])
shards = sorted([os.path.join(os.path.dirname(cands[0]), s)
                 for s in man.get("shards", []) if s.endswith(".pkl")])

index = faiss.IndexFlatIP(dim)
all_ids, all_types = [], []

for p in shards:
    vecs, ids, types = pickle.load(open(p, "rb"))
    if cos:
        faiss.normalize_L2(vecs)
    index.add(vecs.astype("float32"))
    all_ids.extend(ids); all_types.extend(types)

os.makedirs(outd, exist_ok=True)
faiss.write_index(index, os.path.join(outd, "flatip.index"))
pickle.dump((all_ids, all_types), open(os.path.join(outd, "meta.pkl"), "wb"))
print(f"[✓] 写出 {outd}/flatip.index 与 meta.pkl（共 {len(all_ids)} 条）")
PY

# --- 可选：清理分片
if [[ "${KEEP_SHARDS}" -eq 0 ]]; then
  rm -rf "${SHARDS_DIR}"
  echo "[i] 已删除分片目录以节省空间"
fi

echo "[DONE] ${DATASET} -> ${DATA_DIR}"

