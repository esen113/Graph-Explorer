#!/usr/bin/env bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

# ====== 可调参数 ======
TAG="${TAG:-v7.2.6}"                                # 优先 7.2.6；不行会回退
REPO_URL="${REPO_URL:-https://github.com/openlink/virtuoso-opensource.git}"

VOL="/workspace/freebase_virtuoso"                  # 卷上的“金本位”
STAGE="/root/freebase_virtuoso"                     # 本地运行目录
SRC_DIR="/opt/virt-src"
PREFIX="/opt/virtuoso"                              # 安装路径
mkdir -p "$STAGE" "$SRC_DIR" "$PREFIX"

fail(){ echo "[ERR] $*" >&2; exit 1; }
ok(){   echo "[OK]  $*"; }

echo "[STEP] 0) 预检：卷挂载 + DB 存在 + 空间充足"
findmnt -T /workspace >/dev/null 2>&1 || fail "/workspace 未挂卷；请在 Pod 部署时把 Network Volume 挂到 /workspace"
ok "/workspace 已挂载：$(df -h /workspace | awk 'NR==2{print $1, $2, $3, $4, $5}')"

DBF="$VOL/virtuoso.db"
[[ -f "$DBF" ]] || fail "未找到 $DBF（应为 ~139G；确认你已把快照解压到卷）"
DBSIZE=$(stat -c '%s' "$DBF"); (( DBSIZE >= 100*1024*1024*1024 )) || fail "$DBF 过小，疑似不完整"
ok "发现 DB：$(ls -lh "$DBF" | awk '{print $5, $9}')"

AVAIL=$(df -B1 / | awk 'NR==2{print $4}'); (( AVAIL >= 150*1024*1024*1024 )) || fail "系统盘剩余不足（需≥150G），当前：$(df -h / | awk 'NR==2{print $4}')"
ok "系统盘可用：$(df -h / | awk 'NR==2{print $4}')"

echo "[STEP] 1) 安装构建依赖（一次即可）"
apt-get update -y >/dev/null
apt-get install -y \
  build-essential git automake autoconf libtool \
  flex bison gperf gawk m4 pkg-config \
  libssl-dev libreadline-dev zlib1g-dev \
  ca-certificates rsync iproute2 >/dev/null

echo "[STEP] 2) 选不冲突端口"
pick_free(){ for p in "$@"; do ss -lnt "( sport = :$p )" | grep -q ":$p" || { echo "$p"; return; }; done; echo "$1"; }
HTTP_PORT="$(pick_free 3010 3011 3012 8890)"
SQL_PORT="$(pick_free 1111 1112 2111)"
echo "[PORT] HTTP=$HTTP_PORT  SQL=$SQL_PORT"

echo "[STEP] 3) 从 GitHub 拉源码并构建（$TAG → v7.2.7 → develop/7）"
cd "$SRC_DIR"
rm -rf virtuoso || true
git clone --depth 1 --branch "$TAG"      "$REPO_URL" virtuoso \
  || git clone --depth 1 --branch v7.2.7 "$REPO_URL" virtuoso \
  || git clone --depth 1 --branch develop/7 "$REPO_URL" virtuoso
cd virtuoso

./autogen.sh
CFLAGS="-O2" ./configure --prefix="$PREFIX" --with-readline --with-openssl
make -j"$(nproc)"
make install
VROOT="$PREFIX"
[[ -x "$VROOT/bin/virtuoso-t" ]] || fail "构建/安装失败；检查上方错误输出"

echo "[STEP] 4) 从卷 → 系统盘（避免在 FUSE 卷上跑 DB）"
pkill -f virtuoso-t >/dev/null 2>&1 || true
rsync -a --info=progress2 "$VOL/" "$STAGE/"

echo "[STEP] 5) 生成最小可用 virtuoso.ini"
cat > "$STAGE/virtuoso.ini" <<EOF
[Database]
DatabaseFile    = virtuoso.db
ErrorLogFile    = virtuoso.log
LockFile        = virtuoso.lck
TransactionFile = virtuoso.trx
[Parameters]
ServerPort      = ${SQL_PORT}
NumberOfBuffers = 1000000
MaxDirtyBuffers = 750000
DirsAllowed     = ., ${STAGE}, /tmp
[HTTPServer]
ServerPort      = ${HTTP_PORT}
EOF

echo "[STEP] 6) 启动 + 冒烟"
ulimit -n 1048576
( cd "$STAGE" && "$VROOT/bin/virtuoso-t" -c virtuoso.ini +wait ) &
sleep 2
echo "[LISTEN]"
ss -lntp | egrep ":${HTTP_PORT}|:${SQL_PORT}" || true

echo "[SMOKE] 任意三元组（应返回正常 URI 的 JSON，而非 iri_id_...）"
curl -s "http://localhost:${HTTP_PORT}/sparql" \
  -H 'Accept: application/sparql-results+json' \
  --data-urlencode 'query=SELECT * WHERE { ?s ?p ?o } LIMIT 1' | head -c 400; echo

echo
ok "Freebase SPARQL:  http://localhost:${HTTP_PORT}/sparql"
echo "[TIP] ToT 示例："
echo "python3 -m tot.run --dataset CWQ --split test --kg_backend freebase_sparql \\"
echo "  --freebase_sparql_url http://localhost:${HTTP_PORT}/sparql --llm_backend openai --llm_version gpt-3.5-turbo --temperature 0.0 \\"
echo "  --max_hops 4 --stage_budget 6 --max_steps 10 --save_file outputs/cwq_test_freebase_gpt35.jsonl"

