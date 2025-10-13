#!/usr/bin/env bash
set -euo pipefail

# ====================== 默认参数 ======================
HTTP_PORT=3001          # Virtuoso HTTP(SPARQL)
SQL_PORT=1111           # Virtuoso SQL/ODBC
DBA_PASSWORD="dba"      # 注意：若 DB 快照里设置了别的密码，这里不会覆盖（仅对空库生效）
CONTAINER_NAME="freebase-virtuoso"
DB_DIR="/data/freebase_virtuoso"      # 宿主机 DB 目录 (mount 到容器 /database)
REPO_ROOT=""
DB_SNAPSHOT_URL=""
ONTOLOGY_DIR="tot/ontology"
VIRT_NUM_BUFFERS=6800000              # ~52GB cache; 按机器内存调整
VIRT_MAX_DIRTY=5000000                # ~38GB

# ====================== 解析参数 ======================
while [[ $# -gt 0 ]]; do
  case "$1" in
    --http-port) HTTP_PORT="$2"; shift 2;;
    --sql-port) SQL_PORT="$2"; shift 2;;
    --dba-password) DBA_PASSWORD="$2"; shift 2;;
    --container-name) CONTAINER_NAME="$2"; shift 2;;
    --db-dir) DB_DIR="$2"; shift 2;;
    --repo-root) REPO_ROOT="$2"; shift 2;;
    --db-snapshot-url) DB_SNAPSHOT_URL="$2"; shift 2;;
    --ontology-dir) ONTOLOGY_DIR="$2"; shift 2;;
    --virt-num-buffers) VIRT_NUM_BUFFERS="$2"; shift 2;;
    --virt-max-dirty) VIRT_MAX_DIRTY="$2"; shift 2;;
    -h|--help)
      echo "Usage: $0 --repo-root <path> --db-snapshot-url <url|file:///...> [--http-port 3001] [--sql-port 1111] [--db-dir /data/freebase_virtuoso] [--container-name NAME] [--dba-password dba] [--ontology-dir tot/ontology]"; exit 0;;
    *) echo "[ERR] Unknown arg: $1"; exit 1;;
  esac
done

if [[ -z "${REPO_ROOT}" || -z "${DB_SNAPSHOT_URL}" ]]; then
  echo "[ERR] --repo-root 与 --db-snapshot-url 必填"; exit 1
fi
REPO_ROOT="$(realpath "$REPO_ROOT")"

echo "[INFO] Repo root      = $REPO_ROOT"
echo "[INFO] DB dir         = $DB_DIR"
echo "[INFO] HTTP port      = $HTTP_PORT"
echo "[INFO] SQL  port      = $SQL_PORT"
echo "[INFO] Container name = $CONTAINER_NAME"

sudo mkdir -p "$DB_DIR"
sudo chown -R "$USER":"$USER" "$DB_DIR"

# ====================== 1) 安装依赖 ======================
echo "[STEP] 安装 Docker / unixODBC / ODBC 工具 / Python3"
sudo apt-get update -y
sudo apt-get install -y \
  docker.io \
  unixodbc unixodbc-dev odbcinst \
  python3 python3-pip python3-dev build-essential \
  curl wget unzip jq rsync
# 确保 docker 服务就绪（不要因为失败而全盘退出）
sudo systemctl enable --now docker >/dev/null 2>&1 || true

# 避免权限问题；升级 pip 失败不致命
python3 -m pip install --user --upgrade pip >/dev/null 2>&1 || true
python3 -m pip install --user pyodbc requests >/dev/null

# ====================== 2) 下载/解压 Virtuoso DB 快照 ======================
# 建议使用 Dropbox 强制直链 ?dl=1 以确保得到的是二进制文件
SNAP="$DB_DIR/freebase_db"
mkdir -p "$DB_DIR"

download_snapshot () {
  local url="$1"
  local out="$2"
  echo "[STEP] 下载快照: $url"
  # 统一追加 dl=1（正确处理已有 ? 的情况）
  if [[ "$url" == *"dropbox.com"* && "$url" != *"dl=1"* ]]; then
    if [[ "$url" == *\?* ]]; then url="${url}&dl=1"; else url="${url}?dl=1"; fi
  fi
  curl --fail --location --show-error --retry 5 --retry-delay 2 --retry-connrefused "$url" -o "$out"
}

extract_snapshot () {
  local file="$1"
  local dest="$2"
  echo "[STEP] 解压 $file 到 $dest"
  mkdir -p "$dest"
  # 尝试式解压（不依赖扩展名）
  if unzip -t "$file" >/dev/null 2>&1; then
    unzip -o "$file" -d "$dest" >/dev/null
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

TMPFILE="$DB_DIR/_snapshot_download.bin"
if [[ "$DB_SNAPSHOT_URL" == file://* ]]; then
  SRC="${DB_SNAPSHOT_URL#file://}"
  echo "[STEP] 使用本地快照: $SRC"
  cp -f "$SRC" "$TMPFILE"
else
  download_snapshot "$DB_SNAPSHOT_URL" "$TMPFILE"
fi
extract_snapshot "$TMPFILE" "$DB_DIR"
rm -f "$TMPFILE"

# 基本校验：应至少解出一个 *.db
if ! compgen -G "$DB_DIR"/*.db > /dev/null; then
  echo "[ERR] 解压后未发现 *.db 文件。很可能是下载到了 HTML（Dropbox 未加 dl=1 或链接失效）。"
  exit 1
fi

# ====================== 3) 启动 Virtuoso (Docker) ======================
echo "[STEP] 拉取/启动 Virtuoso 容器"
if sudo docker ps -a --format '{{.Names}}' | grep -w "$CONTAINER_NAME" >/dev/null; then
  sudo docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
fi

sudo docker pull openlink/virtuoso-opensource-7:latest >/dev/null

# 端口占用检测
if ss -lnt | awk '{print $4}' | grep -q ":$HTTP_PORT$"; then
  echo "[ERR] 端口 $HTTP_PORT 已被占用"; exit 1; fi
if ss -lnt | awk '{print $4}' | grep -q ":$SQL_PORT$"; then
  echo "[ERR] 端口 $SQL_PORT 已被占用"; exit 1; fi

# 动态内存参数（若用户未显式传参，且为默认值则按机器内存降配）
if [[ "$VIRT_NUM_BUFFERS" == "6800000" && -r /proc/meminfo ]]; then
  MEM_KB=$(awk '/MemTotal/ {print $2}' /proc/meminfo)
  # 取内存的 60% 给 buffers（8KB 页）
  CALC_BUF=$(( MEM_KB * 60 / 100 * 1024 / 8192 ))
  # 下限 500k，上限 12,000,000（约 96GB）
  if (( CALC_BUF < 500000 )); then CALC_BUF=500000; fi
  if (( CALC_BUF > 12000000 )); then CALC_BUF=12000000; fi
  VIRT_NUM_BUFFERS="$CALC_BUF"
  VIRT_MAX_DIRTY=$(( CALC_BUF * 70 / 100 ))
fi

sudo docker run -d --name "$CONTAINER_NAME" \
  --restart unless-stopped \
  -e DBA_PASSWORD="$DBA_PASSWORD" \
  -e SPARQL_UPDATE=true \
  -e VIRT_Parameters_NumberOfBuffers="$VIRT_NUM_BUFFERS" \
  -e VIRT_Parameters_MaxDirtyBuffers="$VIRT_MAX_DIRTY" \
  -p "$HTTP_PORT:8890" \
  -p "$SQL_PORT:1111" \
  -v "$DB_DIR":/database \
  openlink/virtuoso-opensource-7:latest >/dev/null

echo "[STEP] 等待 Virtuoso HTTP $HTTP_PORT 就绪"
for i in {1..150}; do
  code=$(curl -s -o /dev/null -w "%{http_code}" "http://localhost:$HTTP_PORT/sparql" || true)
  if [[ "$code" == "200" || "$code" == "400" || "$code" == "302" || "$code" == "404" ]]; then
    echo "[OK] HTTP /sparql is up ($code)"
    break
  fi
  sleep 2
  if [[ $i -eq 150 ]]; then
    echo "[ERR] Virtuoso /sparql 未就绪"; sudo docker logs "$CONTAINER_NAME" | tail -n 200; exit 1
  fi
done

# ====================== 4) 配置 ODBC 驱动与 DSN ======================
echo "[STEP] 配置 ODBC 驱动与 DSN"
DRIVER_SO=""
for p in /usr/lib/odbc/virtodbc.so /usr/lib/x86_64-linux-gnu/odbc/virtodbc.so; do
  [[ -f "$p" ]] && DRIVER_SO="$p" && break
done
if [[ -z "$DRIVER_SO" ]]; then
  echo "[INFO] 宿主机未找到 virtodbc.so，从容器拷贝"
  sudo docker cp "$CONTAINER_NAME":/opt/virtuoso-opensource/lib/virtodbc.so /tmp/virtodbc.so || true
  if [[ -f /tmp/virtodbc.so ]]; then
    sudo mkdir -p /usr/lib/odbc
    sudo mv /tmp/virtodbc.so /usr/lib/odbc/virtodbc.so
    DRIVER_SO="/usr/lib/odbc/virtodbc.so"
  fi
fi
[[ -z "$DRIVER_SO" ]] && { echo "[ERR] 未能获得 virtodbc.so，请手动安装 libvirtodbc0"; exit 1; }

# 先备份系统 ODBC 配置，避免覆盖污染
for f in /etc/odbcinst.ini /etc/odbc.ini; do
  if [[ -f "$f" ]]; then sudo cp "$f" "$f.bak.$(date +%s)"; fi
done

# 依赖自检（libssl 等），只告警不终止
if command -v ldd >/dev/null 2>&1; then
  MISSING=$(ldd "$DRIVER_SO" | awk '/not found/ {print $1}')
  if [[ -n "$MISSING" ]]; then
    echo "[WARN] ODBC 驱动缺少依赖: $MISSING （可在 20.04 装 libssl1.1；22.04/24.04 可能无此库，需要改用 HTTP 或手动装兼容包）"
  fi
fi

sudo tee /etc/odbcinst.ini >/dev/null <<EOF
[Virtuoso]
Description=Virtuoso OpenSource ODBC Driver
Driver=$DRIVER_SO
Setup=$DRIVER_SO
FileUsage=1
CPTimeout=0
CPReuse=0
EOF

sudo tee /etc/odbc.ini >/dev/null <<EOF
[FreebaseVirtuosoDSN]
Description=Freebase on Virtuoso (Docker)
Driver=Virtuoso
Address=localhost:$SQL_PORT
UserID=dba
# 出于安全考虑，不在系统 DSN 存密码；pyodbc 用连接串或环境变量传递
Charset=UTF-8
EOF

# ====================== 5) 在 ToT 仓库落地配置/脚本/本体兼容 ======================
mkdir -p "$REPO_ROOT/$ONTOLOGY_DIR" "$REPO_ROOT/scripts"

# 写 env
cat > "$REPO_ROOT/.env.freebase" <<ENV
# Auto-generated by setup_freebase_virtuoso.sh
FREEBASE_SPARQL_URL=http://localhost:$HTTP_PORT/sparql
FREEBASE_ODBC_DSN=FreebaseVirtuosoDSN
FREEBASE_SQL_HOST=localhost
FREEBASE_SQL_PORT=$SQL_PORT
FREEBASE_DBA_USER=dba
FREEBASE_DBA_PASSWORD=$DBA_PASSWORD
FREEBASE_DB_DIR=$DB_DIR
ENV

# 导出脚本
cat > "$REPO_ROOT/scripts/freebase_env_export.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"
if [[ -f "$ROOT/.env.freebase" ]]; then
  set -a; source "$ROOT/.env.freebase"; set +a
  echo "[OK] Loaded .env.freebase"
else
  echo "[ERR] $ROOT/.env.freebase 不存在" >&2; exit 1
fi
echo "FREEBASE_SPARQL_URL=$FREEBASE_SPARQL_URL"
echo "FREEBASE_ODBC_DSN=$FREEBASE_ODBC_DSN"
SH
chmod +x "$REPO_ROOT/scripts/freebase_env_export.sh"

# 自检脚本 (ODBC)
cat > "$REPO_ROOT/scripts/test_freebase_connection.py" <<'PY'
import os, pyodbc
dsn = os.getenv("FREEBASE_ODBC_DSN", "FreebaseVirtuosoDSN")
uid = os.getenv("FREEBASE_DBA_USER", "dba")
pwd = os.getenv("FREEBASE_DBA_PASSWORD", "dba")
cn = pyodbc.connect(f"DSN={dsn};UID={uid};PWD={pwd};CHARSET=UTF-8", autocommit=True)
cur = cn.cursor(); cur.execute("SELECT 1"); print("[OK] SQL:", cur.fetchone())
cur.execute("SPARQL SELECT * WHERE { ?s ?p ?o } LIMIT 1"); print("[OK] SPARQL over ODBC:", cur.fetchone())
cur.close(); cn.close()
PY

# 自检脚本 (HTTP)
cat > "$REPO_ROOT/scripts/test_freebase_http.py" <<'PY'
import os, requests
url = os.getenv("FREEBASE_SPARQL_URL", "http://localhost:3001/sparql")
r = requests.get(url, params={"query":"SELECT * WHERE { ?s ?p ?o } LIMIT 1"}, headers={"Accept":"application/sparql-results+json"})
r.raise_for_status(); print("[OK] HTTP rows:", len(r.json().get("results",{}).get("bindings",[])))
PY

# 兼容你已上传的 .txt 文件：如存在 .txt 则创建 .tsv 的软链，避免下游只认 .tsv
pushd "$REPO_ROOT/$ONTOLOGY_DIR" >/dev/null
for base in fb_roles fb_types reverse_properties; do
  if [[ -f "${base}.txt" && ! -e "${base}.tsv" ]]; then
    ln -s "${base}.txt" "${base}.tsv"
  fi
done
popd >/dev/null

# 示例：一键运行 ToT + Freebase 的脚本(占位)
cat > "$REPO_ROOT/scripts/run_tot_freebase_example.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"
# 加载到当前 shell，环境变量才能被下方命令使用
# shellcheck source=/dev/null
source "$ROOT/scripts/freebase_env_export.sh" >/dev/null
mkdir -p "$ROOT/outputs"
# 示例：按你的 run.py 入口，传入 --kg_backend freebase_sparql
# 你需要自行补齐 openai key / dataset / save_file 等参数
python3 -m tot.run \
  --dataset WebQSP \
  --kg_backend freebase_sparql \
  --freebase_sparql_url "${FREEBASE_SPARQL_URL}" \
  --freebase_odbc_host "${FREEBASE_SQL_HOST}" \
  --freebase_odbc_port "${FREEBASE_SQL_PORT}" \
  --openai_api_key YOUR_KEY \
  --save_file outputs/webqsp_freebase.jsonl
SH
chmod +x "$REPO_ROOT/scripts/run_tot_freebase_example.sh"

# 链接到 DB 目录（仅方便浏览，不建议提交）
ln -sfn "$DB_DIR" "$REPO_ROOT/freebase_db" || true

# ====================== 6) 即刻自检 ======================
echo "[STEP] 自检：ODBC / HTTP"
set +e
( cd "$REPO_ROOT" && source scripts/freebase_env_export.sh >/dev/null && python3 scripts/test_freebase_connection.py ); ODBC_RC=$?
( cd "$REPO_ROOT" && source scripts/freebase_env_export.sh >/dev/null && python3 scripts/test_freebase_http.py ); HTTP_RC=$?
set -e
[[ "$ODBC_RC" -ne 0 ]] && echo "[WARN] ODBC 自检失败，请手动执行 python3 scripts/test_freebase_connection.py"
[[ "$HTTP_RC" -ne 0 ]] && echo "[WARN] HTTP 自检失败，请手动执行 python3 scripts/test_freebase_http.py"

echo
echo "=========== 完成 ==========="
echo "SPARQL:  http://localhost:$HTTP_PORT/sparql"
echo "ODBC:    DSN=FreebaseVirtuosoDSN (host=localhost port=$SQL_PORT uid=dba pwd=****)"
echo "Env:     $REPO_ROOT/.env.freebase"
echo "Run TOT: scripts/run_tot_freebase_example.sh  (按需改参数)"
