#!/usr/bin/env bash
# 下载 graph.json 到 tot/data/<dataset> 并从 Google Drive 分片合并成 FAISS 索引
# 只用现成分片；不做在线 embedding 兜底
set -euo pipefail

# ---------------- 参数 ----------------
DATASET=""
EMBEDS_FOLDER_ID=""     # 可用 --embeds-folder <id> 覆盖
OUT_ROOT="tot/data"
COSINE=0                # 0=点积(与你分片一致)；1=余弦(合并时做L2归一化)
KEEP_SHARDS=0           # 1=合并后保留分片
EMBEDS_MAP_JSON="embeds_map.json"  # 可选：外部配置

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data|--dataset) DATASET="$2"; shift 2 ;;
    --embeds-folder)  EMBEDS_FOLDER_ID="$2"; shift 2 ;;
    --out-root)       OUT_ROOT="$2"; shift 2 ;;
    --cosine)         COSINE=1; shift ;;
    --keep-shards)    KEEP_SHARDS=1; shift ;;
    --map-json)       EMBEDS_MAP_JSON="$2"; shift 2 ;;
    *)                DATASET="${1}"; shift ;;
  esac
done

if [[ -z "${DATASET}" ]]; then
  echo "用法: $0 --dataset <name> [--embeds-folder <drive_folder_id>] [--map-json embeds_map.json] [--cosine] [--keep-shards]" >&2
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

# --- 依赖
python - <<'PY'
import importlib.util, subprocess, sys
for pkg in ("gdown","faiss-cpu","numpy"):
    if importlib.util.find_spec(pkg) is None:
        subprocess.check_call([sys.executable,"-m","pip","install","-q",pkg])
PY

DATA_DIR="${OUT_ROOT}/${DATASET}"
INDEX_DIR="${DATA_DIR}/index"
SHARDS_DIR="${DATA_DIR}/shards"
mkdir -p "${DATA_DIR}" "${INDEX_DIR}"

# --- 下载 graph.json（存在则跳过）
if [[ -f "${DATA_DIR}/graph.json" ]]; then
  echo "[✓] ${DATASET}/graph.json 已存在，跳过下载"
else
  echo "[↓] 下载 ${DATASET} 的 graph.json ..."
  gdown --id "${FILE_ID}" --output "${DATA_DIR}/graph.json" --no-cookies --fuzzy --quiet
  echo "[✓] 保存到 ${DATA_DIR}/graph.json"
fi

# ============ 选择分片 Folder ID（优先级：命令行 > JSON 映射 > 内置占位） ============
# 1) JSON 映射（可选）
if [[ -z "${EMBEDS_FOLDER_ID}" && -f "${EMBEDS_MAP_JSON}" ]]; then
  EMBEDS_FOLDER_ID="$(python - "$DATASET" "$EMBEDS_MAP_JSON" <<'PY'
import sys, json
ds, p = sys.argv[1], sys.argv[2]
m = json.load(open(p, "r"))
print(m.get(ds,""))
PY
)"
fi

# 2) 内置占位符（请把 FILL_ME 改成真实 Folder ID）
if [[ -z "${EMBEDS_FOLDER_ID}" ]]; then
  case "${DATASET}" in
    amazon)     EMBEDS_FOLDER_ID="FILL_ME_AMAZON_FOLDER_ID" ;;
    biomedical) EMBEDS_FOLDER_ID="1vPRM43gPdddHu0PCZ5dMhv7psi8oQQeR" ;;  # 你提供的生医ID
    goodreads)  EMBEDS_FOLDER_ID="FILL_ME_GOODREADS_FOLDER_ID" ;;
    legal)      EMBEDS_FOLDER_ID="FILL_ME_LEGAL_FOLDER_ID" ;;
    maple)      EMBEDS_FOLDER_ID="FILL_ME_MAPLE_FOLDER_ID" ;;
    dblp)       EMBEDS_FOLDER_ID="FILL_ME_DBLP_FOLDER_ID" ;;
  esac
fi
# ===========================================================================

# --- 如果仍然没有 ID，就仅下载 graph.json，跳过索引合并
if [[ -z "${EMBEDS_FOLDER_ID}" || "${EMBEDS_FOLDER_ID}" == FILL_ME_* ]]; then
  echo "[i] 未配置 ${DATASET} 的 embedding 分片 Folder ID。只下载了 graph.json；如需索引合并："
  echo "    1) 运行时加 --embeds-folder <folder_id>"
  echo "    2) 或在脚本内把 FILL_ME_* 替换为真实ID"
  echo "    3) 或提供 --map-json embeds_map.json（见示例）"
  exit 0
fi

# --- 下载分片文件夹并合并
echo "[↓] 从 Google Drive 文件夹拉取分片：${EMBEDS_FOLDER_ID}"
mkdir -p "${SHARDS_DIR}"
gdown --folder --id "${EMBEDS_FOLDER_ID}" -O "${SHARDS_DIR}" --recursive

echo "[*] 合并分片 -> FAISS 索引 ..."
python - "${SHARDS_DIR}" "${INDEX_DIR}" "${COSINE}" <<'PY'
import sys, os, json, pickle, glob
import numpy as np, faiss

src   = sys.argv[1]        # shards 根目录
outd  = sys.argv[2]        # 输出 index 目录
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
    vecs, ids, types = pickle.load(open(p, "rb"))  # 期望 float32
    if cos:
        faiss.normalize_L2(vecs)
    index.add(vecs.astype("float32"))
    all_ids.extend(ids); all_types.extend(types)

os.makedirs(outd, exist_ok=True)
faiss.write_index(index, os.path.join(outd, "flatip.index"))
pickle.dump((all_ids, all_types), open(os.path.join(outd, "meta.pkl"), "wb"))
print(f"[✓] 写出 {outd}/flatip.index 与 meta.pkl（共 {len(all_ids)} 条）")
PY

if [[ "${KEEP_SHARDS}" -eq 0 ]]; then
  rm -rf "${SHARDS_DIR}"
  echo "[i] 已删除分片目录以节省空间"
fi

echo "[DONE] ${DATASET} 设置完成 -> ${DATA_DIR}"
