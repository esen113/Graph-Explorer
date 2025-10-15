#!/usr/bin/env bash
# scripts/start_freebase.sh
# 一键：在新 Pod 上构建并启动 Virtuoso + 加载 Freebase（默认图 http://freebase.com）
# - 自动预检（卷/空间）
# - 自动选端口（避开占用）
# - 从 GitHub 构建（develop/7），SSL 三级回退（gnutls → none → openssl）
# - 从 /workspace 同步 DB 到系统盘运行
# - 生成最小 ini、启动、冒烟并打印 SPARQL URL

set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

# ===== 可按需覆盖的参数（环境变量覆写即可） =====
REPO_URL="${REPO_URL:-https://github.com/openlink/virtuoso-opensource.git}"
TAG="${TAG:-develop/7}"                                 # develop/7 在新系统最稳
DEFAULT_GRAPH="${DEFAULT_GRAPH:-http://freebase.com}"  # 你的库默认图
VOL="${VOL:-/workspace/freebase_virtuoso}"             # 卷里的“金本位”目录（含 virtuoso.db）
STAGE="${STAGE:-/root/freebase_virtuoso}"              # 系统盘运行目录
SRC_DIR="${SRC_DIR:-/opt/virt-src}"                    # 源码目录
PREFIX="${PREFIX:-/opt/virtuoso}"                      # 安装路径

mkdir -p "$STAGE" "$SRC_DIR" "$PREFIX"

fail(){ echo "[ERR] $*" >&2; exit 1; }
ok(){   echo "[OK]  $*"; }

echo "[STEP] 0) 预检"
findmnt -T /workspace >/dev/null 2>&1 || fail "/workspace 未挂 Network Volume（部署 Pod 时把卷挂到 /workspace）"
[[ -f "$VOL/virtuoso.db" ]] || fail "缺少 $VOL/virtuoso.db（应为 ~139G）"
(( $(stat -c '%s' "$VOL/virtuoso.db") >= 100*1024*1024*1024 )) || fail "virtuoso.db 体积异常（<100GB）"
(( $(df -B1 / | awk 'NR==2{print $4}') >= 150*1024*1024*1024 )) || fail "系统盘可用空间 <150GB"
ok "/workspace + DB 就绪；系统盘空间充足"

echo "[STEP] 1) 安装构建依赖（含 gnutls 与 openssl 头，给 configure 回退用）"
apt-get update -y >/dev/null
apt-get install -y build-essential git automake autoconf libtool \
  flex bison gperf gawk m4 pkg-config libreadline-dev zlib1g-dev \
  ca-certificates rsync iproute2 libgnutls28-dev libssl-dev jq >/dev/null

echo "[STEP] 2) 选择不冲突端口"
pick_free(){ for p in "$@"; do ss -lnt "( sport = :$p )" | grep -q ":$p" || { echo "$p"; return; }; done; echo "$1"; }
HTTP_PORT="$(pick_free 3010 3011 3012 8890)"
SQL_PORT="$(pick_free 1111 1112 2111)"
ok "HTTP=$HTTP_PORT  SQL=$SQL_PORT"

echo "[STEP] 3) 拉源码并构建（$TAG），SSL 三级回退：gnutls → none → openssl"
cd "$SRC_DIR"; rm -rf virtuoso || true
git clone --depth 1 --branch "$TAG" "$REPO_URL" virtuoso
cd virtuoso
./autogen.sh

# 一些分支不认识 --with-ssl 选项；做三级回退
conf_try(){ set +e; eval "$*"; rc=$?; set -e; return $rc; }

if conf_try CFLAGS="-O2" ./configure --prefix="$PREFIX" --with-readline --with-ssl=gnutls; then
  ok "configure: 使用 GnuTLS"
elif conf_try CFLAGS="-O2" ./configure --prefix="$PREFIX" --with-readline --with-ssl=none; then
  ok "configure: 禁用 SSL"
else
  # 最终回退到系统 OpenSSL（已装 libssl-dev）
  CFLAGS="-O2" ./configure --prefix="$PREFIX" --with-readline
  ok "configure: 使用系统 OpenSSL"
fi

make -j"$(nproc)"
make install
VROOT="$PREFIX"
[[ -x "$VROOT/bin/virtuoso-t" ]] || fail "构建/安装失败（缺少 $VROOT/bin/virtuoso-t）"

echo "[STEP] 4) 从卷同步到系统盘（避免在 FUSE 卷 /workspace 上跑 DB）"
pkill -f virtuoso-t >/dev/null 2>&1 || true
rsync -a --info=progress2 "$VOL/" "$STAGE/"

echo "[STEP] 5) 生成最小 virtuoso.ini（HTTP=$HTTP_PORT，SQL=$SQL_PORT）"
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
  --save_file outputs/cwq_gpt35_freebase.jsonl
EOF

