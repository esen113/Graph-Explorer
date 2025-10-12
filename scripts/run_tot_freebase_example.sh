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
