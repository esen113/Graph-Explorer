#!/usr/bin/env bash
# 从 Hugging Face 下载 graph.json 与向量分片（*.pkl），合并成 FAISS 索引
# 只用现成分片；不做在线 embedding
set -euo pipefail

# ---------------- 参数 ----------------
DATASET=""
OUT_ROOT="tot/data"
COSINE=0                # 0=点积(与你分片一致)；1=余弦(合并时做L2归一化)
KEEP_SHARDS=0           # 1=合并后保留分片
HF_REPO=""              # 可选：手动指定 HF 仓库（默认按 dataset 映射）

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data|--dataset) DATASET="$2"; shift 2 ;;
    --out-root)       OUT_ROOT="$2"; shift 2 ;;
    --cosine)         COSINE=1; shift ;;
    --keep-shards)    KEEP_SHARDS=1; shift ;;
    --repo|--hf-repo) HF_REPO="$2"; shift 2 ;;
    *)                DATASET="${1}"; shift ;;
  esac
done

if [[ -z "${DATASET}" ]]; then
  echo "用法: $0 --data <amazon|biomedical|dblp|goodreads> [--out-root tot/data] [--cosine] [--keep-shards] [--repo <hf_dataset_repo>]" >&2
  exit 1
fi

# --- 每个数据集默认的 HF 仓库（按需改成你的命名）---
if [[ -z "${HF_REPO}" ]]; then
  case "${DATASET}" in
    amazon)     HF_REPO="YF0808/GRBench_amazon_shards" ;;
    biomedical) HF_REPO="YF0808/GRBench_biomedical_shards" ;;
    dblp)       HF_REPO="YF0808/GRBench_dblp_shards" ;;
    goodreads)  HF_REPO="YF0808/GRBench_goodreads_shards" ;;
    *) echo "未知数据集: ${DATASET}（或用 --repo 手动指定 HF 仓库）" >&2; exit 1 ;;
  esac
fi

DATA_DIR="${OUT_ROOT}/${DATASET}"
INDEX_DIR="${DATA_DIR}/index"
SHARDS_DIR="${DATA_DIR}/shards"
mkdir -p "${DATA_DIR}" "${INDEX_DIR}" "${SHARDS_DIR}"

echo "[i] DATASET=${DATASET}"
echo "[i] HF_REPO=${HF_REPO}"
echo "[i] DATA_DIR=${DATA_DIR}"
echo "[i] INDEX_DIR=${INDEX_DIR}"
echo "[i] SHARDS_DIR=${SHARDS_DIR}"
echo "[i] COSINE_MODE=$([[ ${COSINE} -eq 1 ]] && echo 'ON' || echo 'OFF')"

# --- 依赖（huggingface_hub + faiss + numpy）---
python - <<'PY'
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-qU",
                       "huggingface_hub>=0.20.0", "faiss-cpu", "numpy"])
PY

# --- 从 HF 下载 graph + 分片（兼容根目录 / shards/；manifest 可选）---
python - "${HF_REPO}" "${DATA_DIR}" "${SHARDS_DIR}" <<'PY'
import sys, os, shutil
from huggingface_hub import hf_hub_download, snapshot_download

repo_id   = sys.argv[1]
data_dir  = sys.argv[2]
shards_dir= sys.argv[3]

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")  # 并行/断点续传加速

def download_graph():
    # 依次尝试常见位置：根/graph/graph.json/graph_data/graph.json
    tried = []
    for cand in ["graph.json", "graph/graph.json", "graph_data/graph.json"]:
        try:
            p = hf_hub_download(repo_id=repo_id, filename=cand,
                                repo_type="dataset",
                                local_dir=data_dir, local_dir_use_symlinks=False)
            # 统一放到 data_dir/graph.json
            if os.path.basename(p) != "graph.json":
                shutil.copy2(p, os.path.join(data_dir, "graph.json"))
            print(f"[✓] graph -> {os.path.join(data_dir,'graph.json')}")
            return
        except Exception as e:
            tried.append((cand, str(e)))
            continue
    raise SystemExit(f"graph.json 未找到，尝试过：{tried}")

def download_shards():
    # 允许根目录 *.pkl、根 manifest.json、以及 shards/ 下的文件
    allow = ["*.pkl", "manifest.json", "shards/*.pkl", "shards/manifest.json"]
    local = snapshot_download(repo_id=repo_id, repo_type="dataset",
                              allow_patterns=allow,
                              local_dir=shards_dir,
                              local_dir_use_symlinks=False,
                              ignore_patterns=[".gitattributes"])
    print(f"[✓] shards downloaded to {local}")

download_graph()
download_shards()
PY

# --- 合并分片为索引（按图过滤未知 ID；无 manifest 也能跑；自动推断 dim）---
python - "${SHARDS_DIR}" "${INDEX_DIR}" "${COSINE}" "${DATA_DIR}" "${HF_REPO}" <<'PY'
import sys, os, json, pickle, glob
import numpy as np, faiss

src     = sys.argv[1]   # shards_dir
outd    = sys.argv[2]   # index_dir
use_cos = (sys.argv[3] == "1")
data_d  = sys.argv[4]   # DATA_DIR (含 graph.json)
repo_id = sys.argv[5]   # HF repo id (记录到 meta)

# 0) 读取 graph.json，构建图中合法 ID 集合（兼容两种结构）
graph_path = os.path.join(data_d, "graph.json")
with open(graph_path, "r", encoding="utf-8") as f:
    graph = json.load(f)

graph_ids = set()
for k, v in graph.items():
    if isinstance(v, dict) and "neighbors" in v:
        # 顶层就是 {node_id: {...}}
        graph_ids.add(str(k))
    elif isinstance(v, dict):
        # 顶层是 {type_nodes: {node_id: {...}}}
        for nid in v.keys():
            graph_ids.add(str(nid))

# 1) 找 manifest.json（根或子目录）
cands = glob.glob(os.path.join(src, "**", "manifest.json"), recursive=True)
shard_files, dim, metric, normalize = [], None, "ip", False
if cands:
    man = json.load(open(cands[0], "r"))
    dim = int(man.get("dim", 0) or 0) or None
    metric = (man.get("metric") or "ip").lower()
    normalize = bool(man.get("normalize", False))
    base   = os.path.dirname(cands[0])
    for s in man.get("shards", []):
        if s.endswith(".pkl"):
            shard_files.append(os.path.join(base, s))

# 2) 无 manifest 就直接收集所有 *.pkl
if not shard_files:
    shard_files = sorted(glob.glob(os.path.join(src, "**", "*.pkl"), recursive=True))
if not shard_files:
    raise SystemExit("未找到任何 .pkl 分片")

# 3) 推断 dim
if dim is None:
    arr, _, _ = pickle.load(open(shard_files[0], "rb"))
    dim = int(arr.shape[1])

# 4) 选择度量（点积 / 余弦）。三处之一为真则归一化：命令行 --cosine / manifest.metric=cosine / manifest.normalize=True
normalize_before_add = False
if use_cos or normalize or metric == "cosine":
    normalize_before_add = True
index = faiss.IndexFlatIP(dim)

all_ids, all_types = [], []
added = 0
dropped_total = 0

for p in shard_files:
    vecs, ids, types = pickle.load(open(p, "rb"))
    ids = [str(x) for x in ids]
    vecs = np.asarray(vecs, dtype="float32", copy=False)

    # 过滤掉“不在图中的 ID”
    keep_mask = np.array([i in graph_ids for i in ids], dtype=bool)
    dropped = int((~keep_mask).sum())
    dropped_total += dropped

    if keep_mask.any():
        vecs_keep = vecs[keep_mask]
        ids_keep  = [ids[i]   for i, k in enumerate(keep_mask) if k]
        typ_keep  = [types[i] for i, k in enumerate(keep_mask) if k]

        if normalize_before_add:
            faiss.normalize_L2(vecs_keep)

        index.add(vecs_keep)
        all_ids.extend(ids_keep)
        all_types.extend(typ_keep)
        added += vecs_keep.shape[0]
        print(f"[+] {os.path.basename(p)} -> kept {vecs_keep.shape}  dropped {dropped}")
    else:
        print(f"[!] {os.path.basename(p)} -> all dropped ({dropped})")

os.makedirs(outd, exist_ok=True)
faiss.write_index(index, os.path.join(outd, "flatip.index"))
pickle.dump((all_ids, all_types), open(os.path.join(outd, "meta.pkl"), "wb"))

total = added + dropped_total
drop_rate = (dropped_total / total) * 100 if total else 0.0
print(f"[✓] 写出 {outd}/flatip.index 与 meta.pkl（kept={added}, dim={dim}, dropped={dropped_total}, drop_rate={drop_rate:.2f}%）")

# 同时写出索引配置元数据，供运行阶段校验/复用
meta = {
    "metric": "cosine" if normalize_before_add else "ip",  # 运行时 --index_metric 需与此一致
    "dim": dim,
    "normalized": bool(normalize_before_add),
    "graph_node_count": len(graph_ids),
    "total_vectors_kept": int(added),
    "dropped_out_of_graph": int(dropped_total),
    "shard_count": len(shard_files),
    "source_repo": repo_id,
    "manifest_metric": metric,
    "manifest_normalize": bool(normalize),
}
with open(os.path.join(outd, "index_meta.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
print(f"[i] 写出 {outd}/index_meta.json -> {meta}")
PY

# --- 可选：清理分片
if [[ "${KEEP_SHARDS}" -eq 0 ]]; then
  rm -rf "${SHARDS_DIR}"
  echo "[i] 已删除分片目录以节省空间"
fi

echo "[DONE] ${DATASET} -> ${DATA_DIR}"



