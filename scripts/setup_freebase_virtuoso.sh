#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive  # 防止 apt 交互
# ===== 默认参数 =====
HTTP_PORT=3001
SQL_PORT=1111
DBA_PASSWORD="dba"
DB_DIR="/data/freebase_virtuoso"
REPO_ROOT=""
DB_SNAPSHOT_URL=""
ONTOLOGY_DIR="tot/ontology"
START_NOW="yes"      # yes|no
KEEP_SNAPSHOT="no"   # yes|no，是否保留压缩包

# ===== 参数解析 =====
while [[ $# -gt 0 ]]; do
  case "$1" in
    --http-port) HTTP_PORT="$2"; shift 2;;
    --sql-port)  SQL_PORT="$2"; shift 2;;
    --dba-password) DBA_PASSWORD="$2"; shift 2;;
    --db-dir) DB_DIR="$2"; shift 2;;
    --repo-root) REPO_ROOT="$2"; shift 2;;
    --db-snapshot-url) DB_SNAPSHOT_URL="$2"; shift 2;;
    --ontology-dir) ONTOLOGY_DIR="$2"; shift 2;;
    --start-now) START_NOW="$2"; shift 2;;
    --keep-snapshot) KEEP_SNAPSHOT="$2"; shift 2;;
    -h|--help)
      echo "Usage: $0 --repo-root PATH --db-snapshot-url <url|file:///...> [--db-dir DIR] [--http-port 3001] [--sql-port 1111] [--start-now yes|no] [--keep-snapshot no|yes]"
      exit 0;;
    *) echo "[ERR] Unknown arg: $1"; exit 1;;
  esac
done
[[ -z "${REPO_ROOT:-}" || -z "${DB_SNAPSHOT_URL:-}" ]] && { echo "[ERR] --repo-root 和 --db-snapshot-url 必填"; exit 1; }
REPO_ROOT="$(realpath "$REPO_ROOT")"

# 优先把 DB 放到 RunPod 持久卷
if [[ "$DB_DIR" == "/data/freebase_virtuoso" && -d /runpod-volume && -w /runpod-volume ]]; then
  DB_DIR="/runpod-volume/freebase_virtuoso"
fi
echo "[INFO] Repo root = $REPO_ROOT"
echo "[INFO] DB dir    = $DB_DIR"
echo "[INFO] Ports     = http:$HTTP_PORT sql:$SQL_PORT"
mkdir -p "$DB_DIR"

# ===== 最小依赖 =====
need=()
command -v curl >/dev/null 2>&1    || need+=(curl)
command -v unzip >/dev/null 2>&1   || need+=(unzip)
command -v virtuoso-t >/dev/null 2>&1 || need+=(virtuoso-opensource-7)
if (( ${#need[@]} )); then
  echo "[STEP] 安装缺失的包: ${need[*]}"
  apt-get update -y
  apt-get install -y "${need[@]}" || apt-get install -y virtuoso-opensource || true
fi

# ===== 下载 / 解压 =====
download_snapshot () {
  local url="$1" out="$2"
  echo "[STEP] 下载快照: $url"
  if [[ "$url" == *"dropbox.com"* && "$url" != *"dl=1"* ]]; then
    if [[ "$url" == *\?* ]]; then url="${url}&dl=1"; else url="${url}?dl=1"; fi
  fi
  # 断点续传 -C -
  curl --fail --location --show-error --retry 5 --retry-delay 2 --retry-connrefused -C - -o "$out" "$url"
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
  # 若解压到了一层子目录，采用“移动”平铺，避免复制造成爆盘
  if compgen -G "$dest/*/*.db" > /dev/null; then
    local inner; inner="$(dirname "$(find "$dest" -name '*.db' | head -n1)")"
    if [[ "$inner" != "$dest" ]]; then
      shopt -s dotglob nullglob
      mv -f "$inner"/* "$dest"/
      shopt -u dotglob nullglob
      rmdir "$inner" 2>/dev/null || true
    fi
  fi
}

SNAP="$DB_DIR/_snapshot.bin"   # 把压缩包直接放在目标盘（卷）上
if [[ "$DB_SNAPSHOT_URL" == file://* ]]; then
  SRC="${DB_SNAPSHOT_URL#file://}"
  echo "[STEP] 使用本地快照: $SRC"
  if [[ "$SRC" != "$SNAP" ]]; then
    cp -f "$SRC" "$SNAP"
  else
    echo "[INFO] 本地快照已在目标位置，跳过复制"
  fi
else
  download_snapshot "$DB_SNAPSHOT_URL" "$SNAP"
fi

extract_snapshot "$SNAP" "$DB_DIR"
[[ "$KEEP_SNAPSHOT" == "no" ]] && rm -f "$SNAP" || true

# 校验
if ! compgen -G "$DB_DIR"/*.db > /dev/null; then
  echo "[ERR] 解压后未发现 *.db；可能下到了 HTML"; exit 1
fi

# ===== 调整 virtuoso.ini：端口 =====
INI="$DB_DIR/virtuoso.ini"
if [[ -f "$INI" ]]; then
  echo "[STEP] 调整 $INI (端口)"
  sed -i -E "s/^( *HTTPServerPort *= *).*/\1$HTTP_PORT/" "$INI" || true
  sed -i -E "s/^( *ServerPort *= *).*/\1$SQL_PORT/" "$INI" || true
fi

# ===== 写 env & 启停脚本 =====
mkdir -p "$REPO_ROOT/scripts" "$REPO_ROOT/$ONTOLOGY_DIR"
cat > "$REPO_ROOT/.env.freebase" <<ENV
FREEBASE_SPARQL_URL=http://localhost:$HTTP_PORT/sparql
FREEBASE_SQL_HOST=localhost
FREEBASE_SQL_PORT=$SQL_PORT
FREEBASE_DBA_USER=dba
FREEBASE_DBA_PASSWORD=$DBA_PASSWORD
FREEBASE_DB_DIR=$DB_DIR
ENV

cat > "$REPO_ROOT/scripts/freebase_env_export.sh" <<'E'
#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"
if [[ -f "$ROOT/.env.freebase" ]]; then set -a; source "$ROOT/.env.freebase"; set +a; echo "[OK] Loaded .env.freebase"; else echo "[ERR] $ROOT/.env.freebase 不存在" >&2; exit 1; fi
echo "FREEBASE_SPARQL_URL=$FREEBASE_SPARQL_URL"
E
chmod +x "$REPO_ROOT/scripts/freebase_env_export.sh"

cat > "$REPO_ROOT/scripts/freebase_start_local.sh" <<S
#!/usr/bin/env bash
set -euo pipefail
ROOT="\$(cd "\$(dirname "\${BASH_SOURCE[0]}")"/.. && pwd)"
source "\$ROOT/scripts/freebase_env_export.sh" >/dev/null
cd "\$FREEBASE_DB_DIR"
( virtuoso-t +wait ) &
echo "[OK] virtuoso-t started (HTTP $HTTP_PORT, SQL $SQL_PORT)"
S
chmod +x "$REPO_ROOT/scripts/freebase_start_local.sh"

cat > "$REPO_ROOT/scripts/freebase_stop_local.sh" <<'S2'
#!/usr/bin/env bash
set -euo pipefail
pkill -f virtuoso-t && echo "[OK] stopped" || echo "[INFO] no virtuoso-t running"
S2
chmod +x "$REPO_ROOT/scripts/freebase_stop_local.sh"

# 兼容 tot/ontology：.txt → .tsv 软链
pushd "$REPO_ROOT/$ONTOLOGY_DIR" >/dev/null || true
for base in fb_roles fb_types reverse_properties; do
  if [[ -f "${base}.txt" && ! -e "${base}.tsv" ]]; then ln -s "${base}.txt" "${base}.tsv"; fi
done
popd >/dev/null || true

# ===== 启动 & 自检 =====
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

