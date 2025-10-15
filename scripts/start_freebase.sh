#!/usr/bin/env bash
# scripts/start_freebase.sh
# 一键：在新 Pod 上构建并启动 Virtuoso + 加载 Freebase（默认图 http://freebase.com）
# 再顺带：安装/注册 ODBC 驱动 + 校验 pyodbc + 写出 .env.freebase（RUN 即用）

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

# ---------- 预检 ----------
echo "[STEP] 0) 预检"
findmnt -T /workspace >/dev/null 2>&1 || fail "/workspace 未挂 Network Volume（部署 Pod 时把卷挂到 /workspace）"
[[ -f "$VOL/virtuoso.db" ]] || fail "缺少 $VOL/virtuoso.db（应为 ~139G）"
(( $(stat -c '%s' "$VOL/virtuoso.db") >= 100*1024*1024*1024 )) || fail "virtuoso.db 体积异常（<100GB）"
(( $(df -B1 / | awk 'NR==2{print $4}') >= 150*1024*1024*1024 )) || fail "系统盘可用空间 <150GB"
ok "/workspace + DB 就绪；系统盘空间充足"

# ---------- 基础依赖 + ODBC 运行时 ----------
echo "[STEP] 1) 安装构建依赖 + ODBC 运行时/开发头 + Virtuoso ODBC 驱动"
apt-get update -y >/dev/null
apt-get install -y \
  build-essential git automake autoconf libtool \
  flex bison gperf gawk m4 pkg-config libreadline-dev zlib1g-dev \
  ca-certificates rsync iproute2 jq \
  unixodbc unixodbc-dev libodbc2 libvirtodbc0 \
  >/dev/null

# ---------- 选不冲突端口 ----------
echo "[STEP] 2) 选择不冲突端口"
pick_free(){ for p in "$@"; do ss -lnt "( sport = :$p )" | grep -q ":$p" || { echo "$p"; return; }; done; echo "$1"; }
HTTP_PORT="$(pick_free 3010 3011 3012 8890)"
SQL_PORT="$(pick_free 1111 1112 2111)"
ok "HTTP=$HTTP_PORT  SQL=$SQL_PORT"

# ---------- 拉源码并构建 ----------
echo "[STEP] 3) 拉源码并构建（$TAG），SSL 三级回退：gnutls → none → openssl"
cd "$SRC_DIR"; rm -rf virtuoso || true
git clone --depth 1 --branch "$TAG" "$REPO_URL" virtuoso >/dev/null
cd virtuoso
./autogen.sh >/dev/null

conf_try(){ set +e; eval "$*"; rc=$?; set -e; return $rc; }
if conf_try CFLAGS="-O2" ./configure --prefix="$PREFIX" --with-readline --with-ssl=gnutls >/dev/null; then
  ok "configure: 使用 GnuTLS"
elif conf_try CFLAGS="-O2" ./configure --prefix="$PREFIX" --with-readline --with-ssl=none >/dev/null; then
  ok "configure: 禁用 SSL"
else
  CFLAGS="-O2" ./configure --prefix="$PREFIX" --with-readline >/dev/null
  ok "configure: 使用系统 OpenSSL（libssl-dev）"
fi

make -j"$(nproc)"  >/dev/null
make install       >/dev/null
VROOT="$PREFIX"
[[ -x "$VROOT/bin/virtuoso-t" ]] || fail "构建/安装失败（缺少 $VROOT/bin/virtuoso-t）"

# ---------- 从卷同步 DB 到系统盘 ----------
echo "[STEP] 4) 从卷同步到系统盘（避免在 FUSE 卷 /workspace 上跑 DB）"
pkill -f virtuoso-t >/dev/null 2>&1 || true
rsync -a --info=progress2 "$VOL/" "$STAGE/"

# ---------- 写 ini ----------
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

# ---------- 启动 ----------
echo "[STEP] 6) 启动服务 + HTTP 冒烟测试"
ulimit -n 1048576
( cd "$STAGE" && "$VROOT/bin/virtuoso-t" -c virtuoso.ini +wait ) &
sleep 2
ss -lntp | egrep ":${HTTP_PORT}|:${SQL_PORT}" || true

SPARQL_URL="http://localhost:${HTTP_PORT}/sparql?default-graph-uri=${DEFAULT_GRAPH}"
echo "[SMOKE-HTTP] 任意三元组（默认图：${DEFAULT_GRAPH}）"
curl -s "$SPARQL_URL" -H 'Accept: application/sparql-results+json' \
  --data-urlencode 'query=SELECT * WHERE { ?s ?p ?o } LIMIT 1' | head -c 400; echo

# ---------- 注册 ODBC 驱动并校验 pyodbc ----------
echo "[STEP] 7) 注册 ODBC 驱动 + 校验 pyodbc & ODBC 连通性"
DRV_SO="$(ls /usr/lib/*/odbc/virtodbc*.so 2>/dev/null | head -n1 || true)"
[[ -n "${DRV_SO}" ]] || fail "没找到 Virtuoso ODBC 驱动库（virtodbc*.so）"

# 写 /etc/odbcinst.ini（若已存在同名段落，覆盖）
cat >/etc/odbcinst.ini <<INI
[Virtuoso]
Description=OpenLink Virtuoso ODBC Driver
Driver=${DRV_SO}
Setup=${DRV_SO}
FileUsage=1
Threading=2
INI

# 安装 pyodbc（若系统 Python 找不到就用 pip 补）
if ! python3 - <<'PY' >/dev/null 2>&1
import pyodbc
PY
then
  apt-get install -y python3-pip >/dev/null || true
  python3 -m pip install --no-input --upgrade pip >/dev/null || true
  python3 -m pip install --no-input pyodbc >/dev/null
fi

# ODBC 冒烟（循环等待 SQL 口就绪）
python3 - <<PY
import time, pyodbc, sys
conn = None
for i in range(40):
    try:
        conn = pyodbc.connect("DRIVER=Virtuoso;HOST=localhost:${SQL_PORT};UID=dba;PWD=dba;CHARSET=UTF-8", autocommit=True)
        cur = conn.cursor()
        cur.execute("SPARQL SELECT 1 WHERE { ?s ?p ?o } LIMIT 1")
        print("[SMOKE-ODBC] ODBC SPARQL OK")
        break
    except Exception as e:
        time.sleep(1)
        last = e
else:
    print("[SMOKE-ODBC] 失败：", last, file=sys.stderr)
    sys.exit(1)
PY

# ---------- 导出环境（RUN 即用） ----------
echo "[STEP] 8) 写出环境文件（$STAGE/.env.freebase）"
cat > "$STAGE/.env.freebase" <<ENV
FREEBASE_SPARQL_URL=${SPARQL_URL}
FREEBASE_SQL_HOST=localhost
FREEBASE_SQL_PORT=${SQL_PORT}
FREEBASE_DBA_USER=dba
FREEBASE_DBA_PASSWORD=dba
ENV

ok "Freebase SPARQL => $SPARQL_URL"
echo "已生成环境文件：$STAGE/.env.freebase"
echo "使用前先执行：  source $STAGE/.env.freebase"
echo "（不再输出任何 ToT 示例命令，按你自己的流程运行即可）"

