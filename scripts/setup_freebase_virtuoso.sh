cat > scripts/setup_freebase_virtuoso.sh <<'SH'
#!/usr/bin/env bash
set -euo pipefail
# 一次性初始化（无 Docker）：下载/解压 Freebase 到本地目录，写 env/辅助脚本，按需启动 virtuoso-t

HTTP_PORT=3001
SQL_PORT=1111
DBA_PASSWORD="dba"
DB_DIR="/data/freebase_virtuoso"
REPO_ROOT=""
DB_SNAPSHOT_URL=""
ONTOLOGY_DIR="tot/ontology"
VIRT_NUM_BUFFERS=""
VIRT_MAX_DIRTY=""
START_NOW="yes"   # yes|no：是否立刻启动并做 HTTP 自检

while [[ $# -gt 0 ]]; do
  case "$1" in
    --http-port) HTTP_PORT="$2"; shift 2;;
    --sql-port) SQL_PORT="$2"; shift 2;;
    --dba-password) DBA_PASSWORD="$2"; shift 2;;
    --db-dir) DB_DIR="$2"; shift 2;;
    --repo-root) REPO_ROOT="$2"; shift 2;;
    --db-snapshot-url) DB_SNAPSHOT_URL="$2"; shift 2;;
    --ontology-dir) ONTOLOGY_DIR="$2"; shift 2;;
    --virt-num-buffers) VIRT_NUM_BUFFERS="$2"; shift 2;;
    --virt-max-dirty) VIRT_MAX_DIRTY="$2"; shift 2;;
    --start-now) START_NOW="$2"; shift 2;;
    -h|--help)
      echo "Usage: $0 --repo-root <path> --db-snapshot-url <url|file:///...> [--db-dir DIR] [--http-port 3001] [--sql-port 1111] [--ontology-dir tot/ontology] [--virt-num-buffers N] [--virt-max-dirty N] [--start-now yes|no]"
      exit 0;;
    *) echo "[ERR] Unknown arg: $1"; exit 1;;
  esac
done
[[ -z "${REPO_ROOT:-}" || -z "${DB_SNAPSHOT_URL:-}" ]] && { echo "[ERR] --repo-root 和 --db-snapshot-url 必填"; exit 1; }
REPO_ROOT="$(realpath "$REPO_ROOT")"

# 默认优先用 RunPod 持久卷
if [[ "$DB_DIR" == "/data/freebase_virtuoso" && -d /runpod-volume && -w /runpod-volume ]]; then
  DB_DIR="/runpod-volume/freebase_virtuoso"
fi

echo "[INFO] Repo root = $REPO_ROOT"
echo "[INFO] DB dir    = $DB_DIR"
echo "[INFO] Ports     = http:$HTTP_PORT sql:$SQL_PORT"
mkdir -p "$DB_DIR"

# SUDO（容器里通常为空）
SUDO=""
if command -v sudo >/dev/null 2>&1 && [[ "$(id -u)" -ne 0 ]]; then SUDO="sudo -n"; fi

# —— 1) 最小依赖（curl/unzip/virtuoso-t） ——
need_pkgs=()
command -v curl >/dev/null 2>&1 || need_pkgs+=(curl)
command -v unzip >/dev/null 2>&1 || need_pkgs+=(unzip)
command -v virtuoso-t >/dev/null 2>&1 || need_pkgs+=(virtuoso-opensource-7)
if (( ${#need_pkgs[@]} )); then
  echo "[STEP] 安装缺失的包: ${need_pkgs[*]}"
  $SUDO apt-get update -y
  $SUDO apt-get install -y "${need_pkgs[@]}" || $SUDO apt-get install -y virtuoso-opensource || true
fi

# —— 2) 下载/解压 快照 ——
download_snapshot () {
  local url="$1" out="$2"
  echo "[STEP] 下载快照: $url"
  if [[ "$url" == *"dropbox.com"* && "$url" != *"dl=1"* ]]; then
    if [[ "$url" == *\?* ]]; then url="${url}&dl=1"; else url="${url}?dl=1"; fi
  fi
  curl --fail --location --show-error --retry 5 --retry-delay 2 --retry-connrefused -o "$out" "$url"
}
extract_snapshot () {
  local file="$1" dest="$2"
  echo "[STEP] 解压 $file 到 $dest"
  mkdir -p "$dest"
  if unzip -t "$file" >/dev/null 2>&1; then
    unzip -o "$file" -d "$dest"
  elif tar -tzf "$file" >/dev/null 2>&1; then
    tar -xzf "$file" -C "$dest"
  elif tar -tf "$file" >/dev/null 2>&1; then
    tar -xf "$file" -C "$dest"
  else
    echo "[ERR] 无法识别或损坏的快照: $file"; exit 1
  fi
  # 若解压后多一层子目录，平铺
  if compgen -G "$dest/*/*.db" > /dev/null; then
    INNER_DIR="$(dirname "$(find "$dest" -name '*.db' | head -n1)")"
    rsync -a "$INNER_DIR"/ "$dest"/
  fi
}

TMP="$DB_DIR/_snapshot.bin"
if [[ "$DB_SNAPSHOT_URL" == file://* ]]; then
  SRC="${DB_SNAPSHOT_URL#file://}"
  echo "[STEP] 使用本地快照: $SRC"
  cp -f "$SRC" "$TMP"
else
  download_snapshot "$DB_SNAPSHOT_URL" "$TMP"
fi
extract_snapshot "$TMP" "$DB_DIR"
rm -f "$TMP"

# 校验
if ! compgen -G "$DB_DIR"/*.db > /dev/null; then
  echo "[ERR] 解压后未发现 *.db；可能下到了 HTML"; exit 1
fi

# —— 3) 调整 virtuoso.ini：端口 & 内存 ——
INI="$DB_DIR/virtuoso.ini"
if [[ -f "$INI" ]]; then
  echo "[STEP] 调整 $INI (端口/内存)"
  sed -i -E "s/^( *HTTPServerPort *= *).*/\1$HTTP_PORT/" "$INI" || true
  sed -i -E "s/^( *ServerPort *= *).*/\1$SQL_PORT/" "$INI" || true
  if [[ -z "${VIRT_NUM_BUFFERS:-}" || -z "${VIRT_MAX_DIRTY:-}" ]]; then
    if [[ -r /proc/meminfo ]]; then
      MEM_KB=$(awk '/MemTotal/ {print $2}' /proc/meminfo)
      CALC_BUF=$(( MEM_KB * 60 / 100 * 1024 / 8192 ))
      (( CALC_BUF < 500000 )) && CALC_BUF=500000
      (( CALC_BUF > 12000000 )) && CALC_BUF=12000000
      VIRT_NUM_BUFFERS="$CALC_BUF"
      VIRT_MAX_DIRTY=$(( CALC_BUF * 70 / 100 ))
    else
      VIRT_NUM_BUFFERS=500000
      VIRT_MAX_DIRTY=350000
    fi
  fi
  sed -i -E "s/^( *NumberOfBuffers *= *).*/\1$VIRT_NUM_BUFFERS/" "$INI" || true
  sed -i -E "s/^( *MaxDirtyBuffers *= *).*/\1$VIRT_MAX_DIRTY/" "$INI" || true
fi

# —— 4) 写 env & 辅助脚本 ——
mkdir -p "$REPO_ROOT/scripts" "$REPO_ROOT/$ONTOLOGY_DIR"
cat > "$REPO_ROOT/.env.freebase" <<ENV
# Auto-generated
FREEBASE_SPARQL_URL=http://localhost:$HTTP_PORT/sparql
FREEBASE_SQL_HOST=localhost
FREEBASE_SQL_PORT=$SQL_PORT
FREEBASE_DBA_USER=dba
FREEBASE_DBA_PASSWORD=$DBA_PASSWORD
FREEBASE_DB_DIR=$DB_DIR
ENV

cat > "$REPO_ROOT/scripts/freebase_env_export.sh" <<'SH2'
#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"
if [[ -f "$ROOT/.env.freebase" ]]; then set -a; source "$ROOT/.env.freebase"; set +a; echo "[OK] Loaded .env.freebase"; else echo "[ERR] $ROOT/.env.freebase 不存在" >&2; exit 1; fi
echo "FREEBASE_SPARQL_URL=$FREEBASE_SPARQL_URL"
SH2
chmod +x "$REPO_ROOT/scripts/freebase_env_export.sh"

# 本地启动/停止脚本
cat > "$REPO_ROOT/scripts/freebase_start_local.sh" <<SH3
#!/usr/bin/env bash
set -euo pipefail
ROOT="\$(cd "\$(dirname "\${BASH_SOURCE[0]}")"/.. && pwd)"
source "\$ROOT/scripts/freebase_env_export.sh" >/dev/null
cd "\$FREEBASE_DB_DIR"
if ss -lnt | awk '{print \$4}' | grep -q ":$HTTP_PORT\$"; then
  echo "[INFO] 端口 $HTTP_PORT 已占用，可能已在运行"; exit 0
fi
( virtuoso-t +wait ) &
echo "[OK] virtuoso-t started (HTTP $HTTP_PORT, SQL $SQL_PORT)"
SH3
chmod +x "$REPO_ROOT/scripts/freebase_start_local.sh"

cat > "$REPO_ROOT/scripts/freebase_stop_local.sh" <<'SH4'
#!/usr/bin/env bash
set -euo pipefail
pkill -f virtuoso-t && echo "[OK] stopped" || echo "[INFO] no virtuoso-t running"
SH4
chmod +x "$REPO_ROOT/scripts/freebase_stop_local.sh"

# 兼容 tot/ontology 的 .txt → .tsv 软链
pushd "$REPO_ROOT/$ONTOLOGY_DIR" >/dev/null
for base in fb_roles fb_types reverse_properties; do
  if [[ -f "${base}.txt" && ! -e "${base}.tsv" ]]; then ln -s "${base}.txt" "${base}.tsv"; fi
done
popd >/dev/null

# —— 5) 可选：立即启动 + HTTP 自检 ——
if [[ "$START_NOW" == "yes" ]]; then
  echo "[STEP] 启动本地 Virtuoso 并等待就绪"
  ( cd "$DB_DIR" && virtuoso-t +wait ) &
  for i in {1..150}; do
    code=$(curl -s -o /dev/null -w "%{http_code}" "http://localhost:$HTTP_PORT/sparql" || true)
    if [[ "$code" == "200" || "$code" == "400" || "$code" == "302" || "$code" == "404" ]]; then
      echo "[OK] HTTP /sparql is up ($code)"; break
    fi
    sleep 2
    [[ $i -eq 150 ]] && { echo "[ERR] Virtuoso /sparql 未就绪"; exit 1; }
  done
fi

echo
echo "=========== 完成 ==========="
echo "DB dir : $DB_DIR"
echo "SPARQL : http://localhost:$HTTP_PORT/sparql"
echo "启动   : scripts/freebase_start_local.sh / scripts/freebase_stop_local.sh"
echo "Env    : $REPO_ROOT/.env.freebase"
SH
chmod +x scripts/setup_freebase_virtuoso.sh

