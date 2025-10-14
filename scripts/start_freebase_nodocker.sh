#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive

# ==== 路线B：OpenLink 二进制（不依赖 apt 版 / 不用 Docker）====
# 可外部覆写：VER=7.2.6 ./start_freebase_nodocker.sh
VER="${VER:-7.2.7}"

VOL="/workspace/freebase_virtuoso"      # 卷上的“金本位”
STAGE="/root/freebase_virtuoso"         # 本地运行目录
mkdir -p /opt/virt "$STAGE"

fail() { echo "[ERR] $*" >&2; exit 1; }
ok()   { echo "[OK]  $*"; }

echo "[STEP] 0) 预检：卷挂载 + DB 存在 + 空间充足"

# 0.1 /workspace 必须是单独挂载的卷
if ! findmnt -T /workspace >/dev/null 2>&1; then
  fail "/workspace 未挂载为独立卷。请在 Pod 部署时把 Network Volume 挂到 /workspace。"
fi
ok "/workspace 已挂载：$(df -h /workspace | awk 'NR==2{print $1, $2, $3, $4, $5}')"

# 0.2 DB 文件存在且足够大（≥100G）
DBF="$VOL/virtuoso.db"
[[ -f "$DBF" ]] || fail "未找到 $DBF（请先把快照解压到卷：/workspace/freebase_virtuoso）"
DBSIZE=$(stat -c '%s' "$DBF")
MIN_DB=$((100*1024*1024*1024))
(( DBSIZE >= MIN_DB )) || fail "$DBF 过小：$DBSIZE 字节，疑似不完整。"
ok "发现 DB：$(ls -lh "$DBF" | awk '{print $5, $9}')"

# 0.3 系统盘可用空间 ≥150G（拉到本地跑）
AVAIL_ROOT=$(df -B1 / | awk 'NR==2{print $4}')
NEED=$((150*1024*1024*1024))
(( AVAIL_ROOT >= NEED )) || fail "系统盘剩余不足（需要≥150G）。当前：$(df -h / | awk 'NR==2{print $4}')"

ok "系统盘可用：$(df -h / | awk 'NR==2{print $4}')"

echo "[STEP] 1) 安装基础依赖"
apt-get update -y >/dev/null
apt-get install -y curl ca-certificates rsync iproute2 >/dev/null

echo "[STEP] 2) 自动选择空闲端口（避免冲突）"
pick_free() {
  for p in "$@"; do ss -lnt "( sport = :$p )" | grep -q ":$p" || { echo "$p"; return; }; done
  echo "$1"
}
HTTP_PORT="$(pick_free 3010 3011 3012 8890)"
SQL_PORT="$(pick_free 1111 1112 2111)"
echo "[PORT] HTTP=$HTTP_PORT  SQL=$SQL_PORT"

echo "[STEP] 3) 下载并解压 OpenLink Virtuoso 二进制（7.2.x）"
cd /opt/virt
ok_dl=0
for try in "$VER" 7.2.7 7.2.6 7.2.4; do
  echo "  - 尝试版本 $try"
  set +e
  curl -fsSL -o "virtuoso-${try}.tgz" \
    "https://download.openlinksw.com/virtuoso/${try}/virtuoso-opensource-${try}.x86_64-pc-linux-gnu.tar.gz"
  rc=$?
  set -e
  if [[ $rc -eq 0 ]]; then
    tar -xzf "virtuoso-${try}.tgz"
    VROOT="/opt/virt/virtuoso-opensource-${try}"
    if [[ -x "$VROOT/bin/virtuoso-t" ]]; then
      VER="$try"; ok_dl=1; break
    fi
  fi
done
(( ok_dl == 1 )) || fail "下载/解压 Virtuoso 失败，请联网后重试或手动更换版本。"
ok "使用版本：$VER（$VROOT）"

echo "[STEP] 4) 从卷 → 系统盘（仅本地运行）"
pkill -f virtuoso-t >/dev/null 2>&1 || true
rsync -a --info=progress2 "$VOL/" "$STAGE/"

echo "[STEP] 5) 生成最小可用 virtuoso.ini（端口/缓存/白名单）"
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

echo "[STEP] 6) 启动 + 健康检查"
ulimit -n 1048576
( cd "$STAGE" && "$VROOT/bin/virtuoso-t" -c virtuoso.ini +wait ) &
sleep 2
echo "[LISTEN]"
ss -lntp | egrep ":${HTTP_PORT}|:${SQL_PORT}" || true

echo "[SMOKE] 任意三元组（JSON）"
curl -s "http://localhost:${HTTP_PORT}/sparql" \
  -H 'Accept: application/sparql-results+json' \
  --data-urlencode 'query=SELECT * WHERE { ?s ?p ?o } LIMIT 1' | head -c 400; echo

echo
ok "Freebase SPARQL:  http://localhost:${HTTP_PORT}/sparql"
echo "[TIP] ToT 跑法示例："
echo "python3 -m tot.run --dataset CWQ --split test --kg_backend freebase_sparql \\"
echo "  --freebase_sparql_url http://localhost:${HTTP_PORT}/sparql --llm_backend openai --llm_version gpt-3.5-turbo --temperature 0.0 \\"
echo "  --max_hops 4 --stage_budget 6 --max_steps 10 --save_file outputs/cwq_test_freebase_gpt35.jsonl"
