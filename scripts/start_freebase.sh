#!/usr/bin/env bash
# scripts/start_freebase.sh
# 一键：构建并启动 Virtuoso + 加载 Freebase（默认图 http://freebase.com）
# 另外：安装/注册 ODBC 驱动 + 为 python3/python 安装 pyodbc + 校验连通
# 产物：/root/freebase_virtuoso/.env.freebase（RUN 即用）

set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

# ===== 可按需覆盖的参数 =====
REPO_URL="${REPO_URL:-https://github.com/openlink/virtuoso-opensource.git}"
TAG="${TAG:-develop/7}"
DEFAULT_GRAPH="${DEFAULT_GRAPH:-http://freebase.com}"
VOL="${VOL:-/workspace/freebase_virtuoso}"
STAGE="${STAGE:-/root/freebase_virtuoso}"
SRC_DIR="${SRC_DIR:-/opt/virt-src}"
PREFIX="${PREFIX:-/opt/virtuoso}"

mkdir -p "$STAGE" "$SRC_DIR" "$PREFIX"

fail(){ echo "[ERR] $*" >&2; exit 1; }
ok(){   echo "[OK]  $*"; }

# ---------- 预检 ----------
echo "[STEP] 0) 预检"
findmnt -T /workspace >/dev/null 2>&1 || fail "/workspace 未挂载（请把卷挂到 /workspace）"
[[ -f "$VOL/virtuoso.db" ]] || fail "缺少 $VOL/virtuoso.db（应 ~139G）"
(( $(stat -c '%s' "$VOL/virtuoso.db") >= 100*1024*1024*1024 )) || fail "virtuoso.db 体积异常（<100GB）"
(( $(df -B1 / | awk 'NR==2{print $4}') >= 150*1024*1024*1024 )) || fail "系统盘可用空间 <150GB"
ok "/workspace + DB 就绪；系统盘空间充足"

# ---------- 基础依赖 + ODBC 运行时 ----------
echo "[STEP] 1) 安装构建依赖 + ODBC 运行时/开发头 + Virtuoso ODBC 驱动"
apt-get update -y >/dev/null

# 按优先级挑选可用的 libodbc 运行时包（兼容不同 Ubuntu 版本）
ODBC_LIB_PKG=""
for candidate in libodbc2 libodbc1; do
  if apt-cache show "$candidate" >/dev/null 2>&1; then
    ODBC_LIB_PKG="$candidate"
    break
  fi
done
[[ -n "$ODBC_LIB_PKG" ]] || fail "未找到可用的 libodbc* 包（请检查 apt 源）"

apt-get install -y \
  build-essential git automake autoconf libtool \
  flex bison gperf gawk m4 pkg-config libreadline-dev zlib1g-dev \
  ca-certificates rsync iproute2 jq curl \
  unixodbc unixodbc-dev "$ODBC_LIB_PKG" libvirtodbc0 \
  libgnutls28-dev libssl-dev \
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
  ok "configure: 使用系统 OpenSSL"
fi

make -j"$(nproc)"  >/dev/null
make install       >/dev/null
VROOT="$PREFIX"
[[ -x "$VROOT/bin/virtuoso-t" ]] || fail "构建/安装失败（缺少 $VROOT/bin/virtuoso-t）"

# ---------- 从卷同步 DB 到系统盘 ----------
echo "[STEP] 4) 从卷同步到系统盘（避免在 FUSE 卷 /workspace 上跑 DB）"
pkill -f virtuoso-t >/dev/null 2>&1 || true
SRC_DB="$VOL/virtuoso.db"
DEST_DB="$STAGE/virtuoso.db"
if [[ -f "$DEST_DB" ]]; then
  SRC_SZ="$(stat -c '%s' "$SRC_DB")"
  DEST_SZ="$(stat -c '%s' "$DEST_DB")"
  if [[ "$DEST_SZ" -eq "$SRC_SZ" ]]; then
    ok "检测到本地副本已存在（$(numfmt --to=iec "$DEST_SZ" 2>/dev/null || echo "$DEST_SZ")），跳过 rsync"
  else
    echo "[SYNC] 本地副本尺寸与源不一致，重新同步"
    rsync -a --info=progress2 "$VOL/" "$STAGE/"
  fi
else
  rsync -a --info=progress2 "$VOL/" "$STAGE/"
fi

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
NumberOfBuffers = 12582912
MaxDirtyBuffers = 8808038
DirsAllowed     = ., ${STAGE}, /tmp
[HTTPServer]
ServerPort      = ${HTTP_PORT}
EOF

# ---------- 启动 ----------
echo "[STEP] 6) 启动服务"
ulimit -n 1048576
( cd "$STAGE" && "$VROOT/bin/virtuoso-t" -c virtuoso.ini +wait ) &

# --- 等 HTTP 端点就绪（避免 Connection refused）---
SPARQL_URL="http://localhost:${HTTP_PORT}/sparql?default-graph-uri=${DEFAULT_GRAPH}"
echo "[WAIT] 等待 SPARQL HTTP 就绪：$SPARQL_URL"
READY=0
for i in $(seq 1 240); do
  if curl -sf -m 2 "$SPARQL_URL" \
      -H 'Accept: application/sparql-results+json' \
      --data-urlencode 'query=SELECT (1 as ?x) WHERE {}' >/dev/null; then
    READY=1; break
  fi
  sleep 1
done
(( READY == 1 )) || fail "HTTP /sparql 长时间未就绪，请查看 $STAGE/virtuoso.log"

echo "[SMOKE-HTTP] 任意三元组"
curl -s "$SPARQL_URL" -H 'Accept: application/sparql-results+json' \
  --data-urlencode 'query=SELECT * WHERE { ?s ?p ?o } LIMIT 1' | head -c 400; echo

# ---------- 注册 ODBC 驱动并校验 pyodbc ----------
echo "[STEP] 7) 注册 ODBC 驱动 + 为 python3/python 分别安装/校验 pyodbc"
DRV_SO="$(find /usr/lib -maxdepth 3 -path '*/odbc/virtodbc*.so' -print 2>/dev/null | head -n1 || true)"
[[ -n "${DRV_SO}" ]] || fail "没找到 Virtuoso ODBC 驱动库（virtodbc*.so）"

cat >/etc/odbcinst.ini <<INI
[Virtuoso]
Description=OpenLink Virtuoso ODBC Driver
Driver=${DRV_SO}
Setup=${DRV_SO}
FileUsage=1
Threading=2
INI

# 为 python3 / python 两套解释器都装上 pyodbc（保证你用哪个命令跑都能 import）
ensure_pyodbc_for() {
  local BIN="$1"
  command -v "$BIN" >/dev/null 2>&1 || return 0
  if ! "$BIN" - <<'PY' >/dev/null 2>&1
import pyodbc, sys
print("ok", sys.version)
PY
  then
    apt-get install -y python3-pip >/dev/null || true
    "$BIN" -m pip install --no-input --upgrade pip >/dev/null || true
    "$BIN" -m pip install --no-input pyodbc >/dev/null || true
  fi
  "$BIN" - <<'PY'
import pyodbc, sys
print("[PYODBC] ok in", sys.executable)
PY
}

ensure_pyodbc_for python3
ensure_pyodbc_for python  # 兼容你用 `python -m tot.run` 的场景

# ODBC 冒烟（循环等 SQL 口 ready）
python3 - <<PY
import time, pyodbc, sys
for i in range(120):
    try:
        conn = pyodbc.connect("DRIVER=Virtuoso;HOST=localhost:${SQL_PORT};UID=dba;PWD=dba;CHARSET=UTF-8", autocommit=True)
        cur = conn.cursor()
        cur.execute("SPARQL SELECT 1 WHERE { ?s ?p ?o } LIMIT 1")
        print("[SMOKE-ODBC] ODBC SPARQL OK")
        break
    except Exception as e:
        last=e
        time.sleep(1)
else:
    print("[SMOKE-ODBC] 失败：", last, file=sys.stderr); sys.exit(1)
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


