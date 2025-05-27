#!/usr/bin/env bash
# Convenience script to run the ToT agent.
# Usage: bash scripts/run.sh [DATA_DIR] [SAVE_FILE] [extra args]
# Requires OPENAI_API_KEY environment variable.

set -euo pipefail

DATA_DIR=${1:-tot/data}
SAVE_FILE=${2:-runs/result.json}
shift $(( $# > 0 ? 1 : 0 ))
shift $(( $# > 0 ? 1 : 0 ))

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "OPENAI_API_KEY environment variable is not set" >&2
  exit 1
fi

python -m tot.run --path "$DATA_DIR" \
    --openai_api_key "$OPENAI_API_KEY" \
    --save_file "$SAVE_FILE" "$@"
