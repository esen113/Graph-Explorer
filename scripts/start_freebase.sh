#!/usr/bin/env bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

# ===== 可按需覆盖的参数（环境变量覆写即可） =====
REPO_URL="${REPO_URL:-https://github.com/openlink/virtuoso-opensource.git}"
TAG="${TAG:-develop/7}"                                # 构建分支/Tag：develop/7 最稳
DEFAULT_GRAPH="${DEFAULT_GRAPH:-http://freebase.com}"  # 这份库的默认图
VOL="${VOL:-/workspace/freebase_virtuoso}"             # 卷里的“金本位”目录
STAGE="${STAGE:-/root/freebase_virtuoso}"              # 系统盘运行目录
SRC_DIR="${SRC_DIR:-/opt/virt-src}"
PREFIX="${PREFIX:-/opt/virtuoso}"                      # 安装路径

mkdir -p "$STAGE" "$SRC_DIR" "$PREFIX"

fail(){ echo "[ERR] $*" >&2; exit 1; }
ok(){   echo "[OK]  $*"; }

echo "[STEP] 0) 预检"
findmnt -T /workspace >/dev/null 2>&1 || fail "/workspace 未挂 Network Volume（部署 Pod 时把卷挂到 /workspace）"
[[ -f "$VOL/virtuoso.db" ]] || fail "缺少 $VOL/virtuoso.db（应为 ~139G）"
(( $(stat -c '%s' "$VOL/virtuoso.db") >= 100*1024*1024*1024 )) || fail "virtuoso.db 体积异常（<100GB）"
(( $(df -B1 / | awk 'NR==2{print $4}') >= 150*1024*1024*1024 )) || fail "系统盘可用空间 <150GB"

echo "[STEP] 1) 安装构建依赖"
apt-get update -y >/dev/null
apt-get install -y build-essential git automake autoconf libtool \
  flex bison gperf gawk m4 pkg-config libreadline-dev zlib1g-dev \
  ca-certificates rsync iproute2 libgnutls28-dev jq >/dev/null

echo "[STEP] 2) 选择不冲突端口"
pick_free(){ for p in "$@"; do ss -lnt "( sport = :$p )" | grep -q ":$p" || { echo "$p"; return; }; done; echo "$1"; }
HTTP_PORT="$(pick_free 3010 3011 3012 8890)"
SQL_PORT="$(pick_free 1111 1112 2111)"
ok "HTTP=$HTTP_PORT  SQL=$SQL_PORT"

echo "[STEP] 3) 从 GitHub 拉源码并构建（$TAG）"
cd "$SRC_DIR"; rm -rf virtuoso || true
git clone --depth 1 --branch "$TAG" "$REPO_URL" virtuoso
cd virtuoso
./autogen.sh
# 优先 GNUTLS；如失败再彻底禁用 SSL（OpenSSL 3 与 7.2.x 不兼容）
CFLAGS="-O2" ./configure --prefix="$PREFIX" --with-readline --with-ssl=gnutls \
  || CFLAGS="-O2" ./configure --prefix="$PREFIX" --with-readline --with-ssl=none
make -j"$(nproc)"
make install
VROOT="$PREFIX"
[[ -x "$VROOT/bin/virtuoso-t" ]] || fail "构建/安装失败"

echo "[STEP] 4) 从卷同步到系统盘（避免在 FUSE 卷上跑 DB）"
pkill -f virtuoso-t >/dev/null 2>&1 || true
rsync -a --info=progress2 "$VOL/" "$STAGE/"

echo "[STEP] 5) 生成最小 virtuoso.ini"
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

echo "[STEP] 6) 启动服务 + 冒烟测试"
ulimit -n 1048576
( cd "$STAGE" && "$VROOT/bin/virtuoso-t" -c virtuoso.ini +wait ) &
sleep 2
ss -lntp | egrep ":${HTTP_PORT}|:${SQL_PORT}" || true

SPARQL_URL="http://localhost:${HTTP_PORT}/sparql?default-graph-uri=${DEFAULT_GRAPH}"
echo "[SMOKE] 任意三元组（默认图：${DEFAULT_GRAPH}）"
curl -s "$SPARQL_URL" -H 'Accept: application/sparql-results+json' \
  --data-urlencode 'query=SELECT * WHERE { ?s ?p ?o } LIMIT 1' | head -c 400; echo

echo
ok "Freebase SPARQL => $SPARQL_URL"
echo "ToT（CWQ / GPT-3.5）示例："
cat <<EOF
export OPENAI_API_KEY='<YOUR_OPENAI_KEY>'
python3 -m tot.run \\
  --dataset CWQ --split test \\
  --kg_backend freebase_sparql \\
  --freebase_sparql_url "$SPARQL_URL" \\
  --llm_backend openai --llm_version gpt-3.5-turbo --temperature 0.0 \\
  --max_hops 4 --stage_budget 6 --max_steps 10 \\
  --save_file outputs/cwq_test_freebase_gpt35.jsonl
EOF
