# Graph Explorer

Code for the ACL Findings 2026 paper:

**Graph Explorer: Training Faithful KG Agents with Visibility-Grounded Supervision**  
ACL Anthology: <https://aclanthology.org/2026.findings-acl.387/>

This repository contains a graph-based Tree-of-Thought agent for knowledge graph
question answering, with support for:

- JSON graph datasets and Freebase SPARQL backends.
- CWQ/WebQSP-style Freebase QA evaluation.
- Linear CWQ planning from SPARQL.
- Relation filtering with precomputed relation embeddings.
- Visibility-grounded SFT data generation.
- QLoRA SFT training and LoRA inference with HuggingFace models.

## Repository Layout

```text
tot/agent/        Graph agent, search nodes, Freebase graph functions
tot/planner/      Entity resolution, SQL-to-linear planning, plan driving
tot/sft/          SFT data generation, chat conversion, QLoRA training
tot/rl/           Experimental RL utilities
tot/data/         Small/example datasets and CWQ/WebQSP metadata
scripts/          Setup, Freebase, relation embeddings, evaluation helpers
tests/            Unit tests
```

## Installation

The core package requires Python 3.9+. The experiment commands below were run
with Python 3.11 and CUDA 12.4.

### Minimal CPU / API Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
pip install -e .
```

Command notes:

- `python3.11 -m venv .venv` creates an isolated Python environment.
- `source .venv/bin/activate` activates it for the current shell.
- `python -m pip install -U pip setuptools wheel` upgrades packaging tools.
- `pip install -e .` installs this repository in editable mode.

### RunPod / CUDA 12.4 Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
bash install_torch_cu124.sh
pip install -r requirements-runpod.txt
pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1.tar.gz
```

Command notes:

- `bash install_torch_cu124.sh` installs PyTorch 2.4.1 CUDA 12.4 wheels and
  checks CUDA availability.
- `pip install -r requirements-runpod.txt` installs the HuggingFace, PEFT,
  bitsandbytes, data, retrieval, and LangChain dependencies used by the
  training/evaluation scripts.
- The spaCy model command installs `en_core_web_sm`, which is used by parts of
  the planner/entity-processing pipeline.

If your temporary disk is larger than the system disk, redirect caches before
installing or downloading models:

```bash
TMP_DISK=/root/runpod-temp
mkdir -p "$TMP_DISK"/cache/{pip,hf,uv,virtualenv} "$TMP_DISK"/tmp
export TMPDIR="$TMP_DISK/tmp"
export XDG_CACHE_HOME="$TMP_DISK/cache"
export PIP_CACHE_DIR="$TMP_DISK/cache/pip"
export HF_HOME="$TMP_DISK/cache/hf"
export UV_CACHE_DIR="$TMP_DISK/cache/uv"
export VIRTUALENV_OVERRIDE_APP_DATA="$TMP_DISK/cache/virtualenv"
```

## Authentication

Use environment variables for credentials. Do not commit real tokens.

```bash
export OPENAI_API_KEY="YOUR_OPENAI_API_KEY"
export HF_TOKEN="YOUR_HUGGINGFACE_TOKEN"
huggingface-cli login --token "$HF_TOKEN" --add-to-git-credential
```

Command notes:

- `OPENAI_API_KEY` is required for OpenAI-backed inference/evaluation.
- `HF_TOKEN` is required for gated model downloads and private HF repos.
- `huggingface-cli login` stores the token for HuggingFace Hub commands.

## HuggingFace Assets

The experiment commands use the following HuggingFace model and data paths.
Some paths may be private, gated, or replaced by newer public releases; use
`HF_TOKEN` when access is required.

### Base Models

```text
Qwen/Qwen3-8B
Qwen/Qwen2.5-7B-Instruct
```

### Data / Artifact Repository

```text
YF0808/CWQ
```

This repo is used in the commands as both a dataset/artifact repo and, for the
merged checkpoint example, a model repo.

### CWQ Data Files

```text
ComplexWebQuestions_train.json
ComplexWebQuestions_dev.json
ComplexWebQuestions_test.json
```

Manual download example:

```bash
mkdir -p tot/data/CWQ
curl -L "https://huggingface.co/datasets/YF0808/CWQ/resolve/main/ComplexWebQuestions_train.json?download=1" \
  -o tot/data/CWQ/ComplexWebQuestions_train.json
```

### Training Data Patterns

These are the SFT data artifacts referenced by
`tot.sft.download_and_prepare_sft`:

```text
CWQ_test_all_diff_fix_graphfunction/cwq_train_plan.all.jsonl
CWQ_test_all_diff/cwq_train_plan.all.jsonl
WebQSP_train/webqsp_train_plan.gen*.jsonl
CWQ_test/cwq_train_plan.shard00.jsonl
```

Generated SFT shards in this README are uploaded to subdirectories such as:

```text
CWQ_test
CWQ_CP_test
WebQSP_train
```

### LoRA / Checkpoint Paths

```text
qwen3_with_evidencecheck_8k_data/cwq_qwen3_lora_r96_len16k_1of3/checkpoint-1082
qwen2.5with_evidence_check_27000_diff/cwq_qwen3_lora_r96_len16k/checkpoint-3277
runs/cwq_qwen3_lora_r96_len16k/checkpoint-1188
qwen3_withevidence_check_27000_diff/cwq_qwen3_lora_r96_len16k/checkpoint-3277
```

Merged model snapshot pattern:

```text
qwen3_cwq_ckpt3277_plus_webqsp_merged/*
```

### Relation Embedding Files

```text
relation_embeddings_mpnet.npz
relation_embeddings_meta.json
```

## Data

CWQ data can be downloaded automatically by `tot.run` when using the Freebase
backend. You can also download a split manually:

```bash
mkdir -p tot/data/CWQ
curl -L "https://huggingface.co/datasets/YF0808/CWQ/resolve/main/ComplexWebQuestions_train.json?download=1" \
  -o tot/data/CWQ/ComplexWebQuestions_train.json
```

The repository already includes small/example data files under `tot/data/`.
Large Freebase resources and model checkpoints are not stored in git.

## Freebase SPARQL Backend

The Freebase experiments expect a Virtuoso database containing Freebase. This
repository provides two setup paths:

- `scripts/setup_freebase_virtuoso.sh`: first-time setup from a downloaded or
  local DB snapshot. It extracts the snapshot, writes `.env.freebase`, and
  creates local start/stop helper scripts.
- `scripts/start_freebase.sh`: RunPod-style startup when a prepared
  `/workspace/freebase_virtuoso/virtuoso.db` already exists. It builds
  Virtuoso, copies the DB to local disk, starts the service, registers ODBC,
  checks HTTP/ODBC connectivity, and writes `/root/freebase_virtuoso/.env.freebase`.

### First-Time Setup From a Snapshot

Use this path when you have a compressed Freebase Virtuoso snapshot URL or a
local snapshot file:

```bash
chmod +x scripts/setup_freebase_virtuoso.sh

scripts/setup_freebase_virtuoso.sh \
  --repo-root "$PWD" \
  --db-snapshot-url "file:///path/to/freebase_virtuoso_snapshot.tar.gz" \
  --db-dir /runpod-volume/freebase_virtuoso \
  --http-port 3001 \
  --sql-port 1111 \
  --start-now yes \
  --keep-snapshot no

source scripts/freebase_env_export.sh
```

Command notes:

- `--repo-root "$PWD"` tells the script where to write `.env.freebase` and the
  generated helper scripts.
- `--db-snapshot-url` accepts a normal URL, Dropbox URL, or `file:///...` local
  path. The script uses resumable `curl` for remote downloads.
- `--db-dir` is where the extracted Virtuoso DB files live. On RunPod, prefer a
  persistent volume such as `/runpod-volume/freebase_virtuoso`.
- `--http-port` controls the SPARQL HTTP endpoint port.
- `--sql-port` controls the Virtuoso SQL/ODBC port.
- `--start-now yes` starts Virtuoso after extraction and checks `/sparql`.
- `--keep-snapshot no` deletes the compressed snapshot after extraction.
- `source scripts/freebase_env_export.sh` loads the generated `.env.freebase`.

The generated files are:

```text
.env.freebase
scripts/freebase_env_export.sh
scripts/freebase_start_local.sh
scripts/freebase_stop_local.sh
```

Use the generated start/stop scripts later:

```bash
scripts/freebase_start_local.sh
scripts/freebase_stop_local.sh
```

### RunPod Startup With an Existing DB

Use this path when the prepared DB already exists on a mounted workspace volume.
The helper assumes:

- `/workspace/freebase_virtuoso/virtuoso.db` exists.
- The database is roughly 100GB+.
- The machine has enough local disk to copy the DB into `/root/freebase_virtuoso`.

Start the service with default paths:

```bash
chmod +x scripts/start_freebase.sh
scripts/start_freebase.sh
ss -lntp | grep :3010 || true
source /root/freebase_virtuoso/.env.freebase
```

Command notes:

- `chmod +x scripts/start_freebase.sh` makes the script executable.
- `scripts/start_freebase.sh` builds/starts Virtuoso, registers ODBC, copies the
  DB from `/workspace`, and writes `/root/freebase_virtuoso/.env.freebase`.
- `ss -lntp | grep :3010 || true` checks whether the default SPARQL HTTP port is
  listening. The script may choose another port if 3010 is occupied; in that
  case use the URL written in `.env.freebase`.
- `source /root/freebase_virtuoso/.env.freebase` exports the SPARQL and ODBC
  connection variables generated by the script.

You can override the default locations and graph URI:

```bash
export VOL=/workspace/freebase_virtuoso
export STAGE=/root/freebase_virtuoso
export SRC_DIR=/opt/virt-src
export PREFIX=/opt/virtuoso
export DEFAULT_GRAPH=http://freebase.com

scripts/start_freebase.sh
source "$STAGE/.env.freebase"
```

Meaning:

- `VOL`: source directory containing `virtuoso.db` on the mounted volume.
- `STAGE`: local disk directory where the DB and generated `virtuoso.ini` are
  staged before running Virtuoso.
- `SRC_DIR`: source checkout directory for building Virtuoso.
- `PREFIX`: install prefix for the built Virtuoso binary.
- `DEFAULT_GRAPH`: default graph URI appended to the SPARQL endpoint.

### Freebase Runtime Environment

Use these variables before inference or SFT data generation:

```bash
export FREEBASE_SPARQL_URL='http://localhost:3010/sparql?default-graph-uri=http://freebase.com'
export FREEBASE_ODBC_TIMEOUT=5
export FREEBASE_HTTP_TIMEOUT=5
export FREEBASE_HTTP_MAX_RETRY=0
export FB_HOP_PER_STEP_LIMIT=500
export FB_MAX_TRIPLES_PER_NODE=500
export FB_LIST_PRED_LIMIT=500
```

Meaning:

- `FREEBASE_SPARQL_URL`: SPARQL HTTP endpoint used by `--freebase_sparql_url`.
- `FREEBASE_ODBC_TIMEOUT`: timeout for ODBC queries.
- `FREEBASE_HTTP_TIMEOUT`: timeout for HTTP SPARQL fallback queries.
- `FREEBASE_HTTP_MAX_RETRY`: retry count for HTTP SPARQL calls.
- `FB_HOP_PER_STEP_LIMIT`: cap on hop expansions per step.
- `FB_MAX_TRIPLES_PER_NODE`: cap on triples shown/processed per node.
- `FB_LIST_PRED_LIMIT`: cap on listed predicates.

For SFT data generation, the stricter timeout settings used in the experiments
were:

```bash
export FREEBASE_ODBC_TIMEOUT=3
export FREEBASE_HTTP_TIMEOUT=4
export FREEBASE_HTTP_MAX_RETRY=0
export FB_HOP_PER_STEP_LIMIT=500
export FB_MAX_TRIPLES_PER_NODE=500
export FB_LIST_PRED_LIMIT=500
```

## Runtime Switches Used in the Paper Experiments

These environment variables control prompt compression, planner display, and
relation filtering:

```bash
export TOT_PLAN_COLLAPSE_HELPERS=1
export TOT_ENABLE_REL_FILTER=1
export CONTEXT_COMPRESS_WINDOW=2
export CONTEXT_COMPRESS_TRIGGER=10
export TOT_REL_FILTER_FUTURE_HOPS=1
export TOT_HIDE_REPLAY_HINTS=1
export PLAN_RETRIEVE_USE_MID=1
export TOT_PLAN_SKIP_DIFF=1
export TOT_ANCHOR_POOL_IN_PROMPT=1
export PLAN_THOUGHT_MODE=recap_neutral
export TOT_STRICT_PLAN=1
export TOT_HIDE_PLAN_HINTS=1
export TOT_SET_ID_MODE=hybrid
export TOT_SET_REGISTRY_ALL_IN_PROMPT=1
export TOT_FINAL_GUESS_ON_BUDGET=0
export TOT_CANDIDATES_MAX_SHOW=200
export TOT_NEUTRAL_THOUGHT=1
export TOT_ENABLE_THINKING=0
export TOT_TOXIC_DROP_PLAN_RELS=0
```

Meaning:

- `TOT_PLAN_COLLAPSE_HELPERS`: condense helper plan details in prompts/logs.
- `TOT_ENABLE_REL_FILTER`: enable semantic relation filtering.
- `CONTEXT_COMPRESS_WINDOW`: number of recent observations kept before
  compression.
- `CONTEXT_COMPRESS_TRIGGER`: trigger threshold for context compression.
- `TOT_REL_FILTER_FUTURE_HOPS`: include future-hop relations in filtering.
- `TOT_HIDE_REPLAY_HINTS`: hide replay-specific hints from prompts.
- `PLAN_RETRIEVE_USE_MID`: use resolved Freebase MIDs for retrieval actions.
- `TOT_PLAN_SKIP_DIFF`: suppress plan-diff display.
- `TOT_ANCHOR_POOL_IN_PROMPT`: include anchor candidates in the prompt.
- `PLAN_THOUGHT_MODE`: controls planner thought rendering.
- `TOT_STRICT_PLAN`: enforce stricter planner-following behavior.
- `TOT_HIDE_PLAN_HINTS`: hide plan hints while keeping the planner active.
- `TOT_SET_ID_MODE`: controls how candidate set IDs are rendered.
- `TOT_SET_REGISTRY_ALL_IN_PROMPT`: show all registered sets in the prompt.
- `TOT_FINAL_GUESS_ON_BUDGET`: allow or disable final guessing at budget limit.
- `TOT_CANDIDATES_MAX_SHOW`: maximum number of displayed candidates.
- `TOT_NEUTRAL_THOUGHT`: neutralize thought style for training/inference.
- `TOT_ENABLE_THINKING`: enable/disable explicit model thinking mode.
- `TOT_TOXIC_DROP_PLAN_RELS`: drop relations flagged as toxic to the plan.

For long runs, the paper experiments also used:

```bash
export CONTEXT_COMPRESS_WINDOW=3
export CONTEXT_COMPRESS_TRIGGER=8000
export TOT_REL_FILTER_FUTURE_HOPS=0
```

## Relation Embeddings

Build relation embeddings once:

```bash
python scripts/build_relation_embeddings.py \
  --output-dir tot/data/CWQ \
  --repo-id YF0808/CWQ
```

Then enable them during inference:

```bash
python -m tot.run \
  --dataset cwq \
  --path tot/data/CWQ \
  --kg_backend freebase_sparql \
  --enable-relation-filter \
  --relation-embed-repo YF0808/CWQ \
  --relation-embed-filename relation_embeddings_mpnet.npz \
  --relation-embed-meta relation_embeddings_meta.json \
  --model_path Qwen/Qwen3-8B \
  --llm_backend hf_chat \
  --save_file outputs/example.jsonl
```

Command notes:

- `build_relation_embeddings.py` encodes Freebase relation strings with the
  configured sentence-transformer model.
- `--no-upload` can be added to keep the embeddings local.
- `--relation-embed-*` tells `tot.run` where to find or download the embedding
  files.

## Inference

Recommended environment for CWQ inference:

```bash
source /root/freebase_virtuoso/.env.freebase  # or source scripts/freebase_env_export.sh
export FREEBASE_ODBC_TIMEOUT=5
export FREEBASE_HTTP_TIMEOUT=5
export FREEBASE_HTTP_MAX_RETRY=0
export FB_HOP_PER_STEP_LIMIT=500
export FB_MAX_TRIPLES_PER_NODE=500
export FB_LIST_PRED_LIMIT=500
export TOT_PLAN_COLLAPSE_HELPERS=1
export TOT_ENABLE_REL_FILTER=1
export CONTEXT_COMPRESS_WINDOW=2
export CONTEXT_COMPRESS_TRIGGER=10
export TOT_REL_FILTER_FUTURE_HOPS=1
export TOT_HIDE_REPLAY_HINTS=1
export PLAN_RETRIEVE_USE_MID=1
export TOT_PLAN_SKIP_DIFF=1
export TOT_ANCHOR_POOL_IN_PROMPT=1
export PLAN_THOUGHT_MODE=recap_neutral
export TOT_STRICT_PLAN=1
export TOT_HIDE_PLAN_HINTS=1
export TOT_SET_ID_MODE=hybrid
export TOT_SET_REGISTRY_ALL_IN_PROMPT=1
export TOT_FINAL_GUESS_ON_BUDGET=0
export TOT_CANDIDATES_MAX_SHOW=200
export TOT_NEUTRAL_THOUGHT=1
export TOT_ENABLE_THINKING=0
export TOT_TOXIC_DROP_PLAN_RELS=0
```

### OpenAI Backend on CWQ

```bash
python -m tot.run \
  --dataset cwq \
  --path tot/data/CWQ \
  --qa_file tot/data/CWQ/ComplexWebQuestions_test.json \
  --kg_backend freebase_sparql \
  --freebase_sparql_url "$FREEBASE_SPARQL_URL" \
  --cwq_eval_from_sparql \
  --planner linear-cwq \
  --llm_backend openai \
  --llm_version gpt-4o-mini \
  --openai_api_key "$OPENAI_API_KEY" \
  --max_hops 4 \
  --stage_budget 10 \
  --max_steps 20 \
  --parallel-workers 4 \
  --save_file outputs/cwq_freebase_linear_openai.jsonl
```

Command notes:

- `--dataset cwq` selects the CWQ dataset conventions.
- `--qa_file` selects the split.
- `--kg_backend freebase_sparql` uses the live Freebase SPARQL backend.
- `--cwq_eval_from_sparql` computes gold answers from the dataset SPARQL when
  needed.
- `--planner linear-cwq` uses the linear CWQ planner.
- `--parallel-workers 4` splits the run across four local worker processes.
- `--save_file` writes JSONL predictions and traces.

### Qwen3 Base Model

```bash
export TOT_ENABLE_THINKING=0

python -m tot.run \
  --dataset cwq \
  --path tot/data/CWQ \
  --qa_file tot/data/CWQ/ComplexWebQuestions_dev.json \
  --kg_backend freebase_sparql \
  --freebase_sparql_url "$FREEBASE_SPARQL_URL" \
  --planner linear-cwq \
  --eval_mode gpt4 \
  --llm_backend hf_chat \
  --model_path Qwen/Qwen3-8B \
  --max_hops 10 \
  --stage_budget 10 \
  --max_steps 30 \
  --sample_size 1000 \
  --sample_seed 42 \
  --temperature 0.3 \
  --save_file outputs/cwq_freebase_linear_qwen3_base.jsonl
```

### Qwen3 With LoRA

Download a LoRA adapter:

```bash
hf download --repo-type dataset YF0808/CWQ \
  --local-dir loras/cwq-lora \
  --include "qwen3_with_evidencecheck_8k_data/cwq_qwen3_lora_r96_len16k_1of3/checkpoint-1082**"
```

Run inference:

```bash
python -m tot.run \
  --dataset cwq \
  --path tot/data/CWQ \
  --qa_file tot/data/CWQ/ComplexWebQuestions_dev.json \
  --kg_backend freebase_sparql \
  --freebase_sparql_url "$FREEBASE_SPARQL_URL" \
  --planner linear-cwq \
  --eval_mode gpt4 \
  --llm_backend hf_chat \
  --model_path Qwen/Qwen3-8B \
  --lora_dir loras/cwq-lora \
  --peft_subfolder qwen3_with_evidencecheck_8k_data/cwq_qwen3_lora_r96_len16k_1of3/checkpoint-1082 \
  --temperature 0.1 \
  --max_hops 10 \
  --stage_budget 10 \
  --max_steps 30 \
  --sample_size 1000 \
  --sample_seed 42 \
  --save_file outputs/cwq_freebase_linear_qwen3_lora.jsonl
```

### Qwen2.5 With LoRA

```bash
hf download --repo-type dataset YF0808/CWQ \
  --local-dir loras/cwq-lora \
  --include "qwen2.5with_evidence_check_27000_diff/cwq_qwen3_lora_r96_len16k/checkpoint-3277**"

python -m tot.run \
  --dataset cwq \
  --path tot/data/CWQ \
  --qa_file tot/data/CWQ/ComplexWebQuestions_dev.json \
  --kg_backend freebase_sparql \
  --freebase_sparql_url "$FREEBASE_SPARQL_URL" \
  --planner linear-cwq \
  --eval_mode gpt4 \
  --llm_backend hf_chat \
  --model_path Qwen/Qwen2.5-7B-Instruct \
  --lora_dir loras/cwq-lora \
  --peft_subfolder qwen2.5with_evidence_check_27000_diff/cwq_qwen3_lora_r96_len16k/checkpoint-3277 \
  --temperature 0.1 \
  --max_hops 10 \
  --stage_budget 10 \
  --max_steps 30 \
  --sample_size 1000 \
  --sample_seed 42 \
  --save_file outputs/cwq_freebase_linear_qwen25_lora.jsonl
```

### Other Checkpoint Downloads Used During Experiments

```bash
hf download --repo-type dataset YF0808/CWQ \
  --local-dir loras/cwq-lora \
  --include "runs/cwq_qwen3_lora_r96_len16k/checkpoint-1188/**"

hf download --repo-type dataset YF0808/CWQ \
  --local-dir loras/cwq-lora \
  --include "qwen3_withevidence_check_27000_diff/cwq_qwen3_lora_r96_len16k/checkpoint-3277**"
```

Command notes:

- `hf download` downloads selected files from a HuggingFace repo.
- `--repo-type dataset` is needed because these experiment artifacts were stored
  in a dataset repo.
- `--local-dir loras/cwq-lora` is the local root passed later as `--lora_dir`.
- `--include` restricts the download to the intended checkpoint folder.

To download a merged model snapshot instead of a LoRA adapter:

```bash
pip install hf_transfer

python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="YF0808/CWQ",
    repo_type="model",
    local_dir="models/YF0808_CWQ",
    allow_patterns=["qwen3_cwq_ckpt3277_plus_webqsp_merged/*"],
    local_dir_use_symlinks=False,
)
print("done")
PY

export MODEL_DIR="models/YF0808_CWQ/qwen3_cwq_ckpt3277_plus_webqsp_merged"
```

## Visibility-Grounded SFT Data Generation

Recommended environment for Freebase replay data generation:

```bash
source /root/freebase_virtuoso/.env.freebase  # or source scripts/freebase_env_export.sh
export FREEBASE_ODBC_TIMEOUT=3
export FREEBASE_HTTP_TIMEOUT=4
export FREEBASE_HTTP_MAX_RETRY=0
export FB_HOP_PER_STEP_LIMIT=500
export FB_MAX_TRIPLES_PER_NODE=500
export FB_LIST_PRED_LIMIT=500
export TOT_PLAN_COLLAPSE_HELPERS=1
export TOT_ENABLE_REL_FILTER=1
export CONTEXT_COMPRESS_WINDOW=3
export CONTEXT_COMPRESS_TRIGGER=8000
export TOT_REL_FILTER_FUTURE_HOPS=0
export PLAN_RETRIEVE_USE_MID=1
export TOT_HIDE_PLAN_HINTS=1
export TOT_NEUTRAL_THOUGHT=1
```

These values keep Freebase calls bounded, disable HTTP retries for faster
failure handling, and use a larger compression trigger so generated SFT traces
retain more visible context.

Prepare the CWQ train file in the expected local format:

```bash
DATA_DIR="$(python - <<'PY'
import pathlib

src = pathlib.Path('tot/data/CWQ/ComplexWebQuestions_train.json')
tmp = pathlib.Path('tot/sft/tmp_dataset_cwq_train')
tmp.mkdir(parents=True, exist_ok=True)
(tmp / 'CWQ.json').write_bytes(src.read_bytes())
print(tmp)
PY
)"
```

Command notes:

- The SFT generator expects a dataset directory containing `CWQ.json`.
- This snippet creates a temporary directory and copies
  `ComplexWebQuestions_train.json` to that expected name.
- `DATA_DIR` is set to the generated directory path.

Split question IDs into shards:

```bash
PYTHONPATH=. python scripts/split_dataset_qids.py \
  --dataset-name CWQ \
  --data-dir "$DATA_DIR" \
  --total-shards 2 \
  --output-dir "$DATA_DIR/qid_splits"
```

Generate shard 0:

```bash
PYTHONPATH=. python -m tot.sft.generate_freebase_plan_sft \
  --dataset-name CWQ \
  --data-dir "$DATA_DIR" \
  --plan-retrieve-use-mid \
  --hide-plan-in-prompt \
  --output tot/sft/outputs/cwq_train_plan.shard00.jsonl \
  --text-output tot/sft/outputs/cwq_train_plan_text/shard_00 \
  --warn-qids-output tot/sft/outputs/cwq_train_plan.shard00.warnings.jsonl \
  --parallel-workers 8 \
  --only-qids-file "$DATA_DIR/qid_splits/shard00.txt" \
  --hf-upload-repo YF0808/CWQ \
  --hf-upload-subdir CWQ_test \
  --hf-upload-batch-questions 500
```

Generate shard 1:

```bash
PYTHONPATH=. python -m tot.sft.generate_freebase_plan_sft \
  --dataset-name CWQ \
  --data-dir "$DATA_DIR" \
  --plan-retrieve-use-mid \
  --hide-plan-in-prompt \
  --output tot/sft/outputs/cwq_train_plan.shard01.jsonl \
  --text-output tot/sft/outputs/cwq_train_plan_text/shard_01 \
  --warn-qids-output tot/sft/outputs/cwq_train_plan.shard01.warnings.jsonl \
  --parallel-workers 10 \
  --only-qids-file "$DATA_DIR/qid_splits/shard01.txt" \
  --hf-upload-repo YF0808/CWQ \
  --hf-upload-subdir CWQ_CP_test \
  --hf-upload-batch-questions 500
```

Command notes:

- `PYTHONPATH=.` makes local package imports resolve without installing.
- `generate_freebase_plan_sft` replays planner actions against Freebase and
  writes JSONL supervision.
- `--plan-retrieve-use-mid` uses resolved MIDs for retrieval.
- `--hide-plan-in-prompt` hides the plan text from the prompt while preserving
  planner control.
- `--text-output` writes human-readable traces.
- `--warn-qids-output` records filtered/problematic examples.
- `--only-qids-file` restricts each job to one shard.
- `--hf-upload-*` periodically uploads outputs to HuggingFace for durability.

You can also let the generator shard internally:

```bash
PYTHONPATH=. python -m tot.sft.generate_freebase_plan_sft \
  --dataset-name CWQ \
  --data-dir "$DATA_DIR" \
  --plan-retrieve-use-mid \
  --hide-plan-in-prompt \
  --output tot/sft/outputs/cwq_train_plan.jsonl \
  --text-output tot/sft/outputs/cwq_train_plan_text \
  --warn-qids-output tot/sft/outputs/cwq_train_plan.warnings.jsonl \
  --parallel-workers 10 \
  --hf-upload-repo YF0808/CWQ \
  --hf-upload-subdir CWQ_CP_test \
  --hf-upload-batch-questions 500
```

For a small smoke test:

```bash
PYTHONPATH=. python -m tot.sft.generate_freebase_plan_sft \
  --dataset-name CWQ \
  --data-dir "$DATA_DIR" \
  --plan-retrieve-use-mid \
  --hide-plan-in-prompt \
  --output tot/sft/outputs/cwq_train_plan.debug.jsonl \
  --text-output tot/sft/outputs/cwq_train_plan_text_debug \
  --warn-qids-output tot/sft/outputs/cwq_train_plan.debug.warnings.jsonl \
  --parallel-workers 1 \
  --limit 20
```

WebQSP generation follows the same interface:

```bash
PYTHONPATH=. python -m tot.sft.generate_freebase_plan_sft \
  --dataset-name WebQSP \
  --data-dir "$DATA_DIR" \
  --plan-retrieve-use-mid \
  --hide-plan-in-prompt \
  --parallel-workers 10 \
  --output tot/sft/outputs/webqsp_train_plan.jsonl \
  --text-output tot/sft/outputs/webqsp_train_plan_text \
  --warn-qids-output tot/sft/outputs/webqsp_train_plan.warnings.jsonl \
  --hf-upload-repo YF0808/CWQ \
  --hf-upload-subdir WebQSP_train \
  --hf-upload-batch-questions 500
```

## Preparing Chat-Format SFT Data

Recommended environment for downloading and converting SFT data:

```bash
export HF_TOKEN="YOUR_HUGGINGFACE_TOKEN"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export PYTHONPATH=.
```

Use a HuggingFace token when the source repo is private or gated. `PYTHONPATH=.`
keeps local `tot.sft` imports stable when running from the repository root.

Convert generated raw JSONL into chat-format training data:

```bash
python -m pip install -U "jinja2>=3.1.0"

PYTHONPATH=. python -m tot.sft.download_and_prepare_sft \
  --repo-id YF0808/CWQ \
  --repo-type dataset \
  --allow-pattern "CWQ_test_all_diff_fix_graphfunction/cwq_train_plan.all.jsonl" \
  --download-dir data/downloads/cwq_test_002 \
  --merged-jsonl data/merged/cwq_test_002.raw.jsonl \
  --chat-jsonl data/merged/cwq_test_002.chat.jsonl \
  --system-text "" \
  --skip-merge \
  --skip-thoughts
```

Command notes:

- `download_and_prepare_sft` downloads SFT JSONL files, optionally merges them,
  and converts them into chat format.
- `--allow-pattern` downloads one matching artifact.
- `--skip-merge` is suitable when the downloaded file is already merged.
- `--skip-thoughts` removes records whose target action starts with `Thought:`.
- `--system-text ""` uses an empty system message.

Randomly sample from one or more sources:

```bash
PYTHONPATH=. python -m tot.sft.download_and_prepare_sft \
  --repo-id YF0808/CWQ \
  --repo-type dataset \
  --mix-source "CWQ_test_all_diff/cwq_train_plan.all.jsonl::0.5" \
  --mix-seed 42 \
  --download-dir data/downloads/cwq_test_002 \
  --merged-jsonl data/merged/cwq_test_002.raw.jsonl \
  --chat-jsonl data/merged/cwq_test_002.chat.jsonl \
  --system-text "" \
  --skip-thoughts
```

Mix CWQ and WebQSP:

```bash
PYTHONPATH=. python -m tot.sft.download_and_prepare_sft \
  --repo-id YF0808/CWQ \
  --repo-type dataset \
  --mix-source "WebQSP_train/webqsp_train_plan.gen*.jsonl::0.3" \
  --mix-source "CWQ_test/cwq_train_plan.shard00.jsonl::0.05" \
  --download-dir data/downloads/mix \
  --merged-jsonl data/merged/mix_5pct.raw.jsonl \
  --chat-jsonl data/merged/mix_5pct.chat.jsonl \
  --system-text "" \
  --mix-seed 42
```

`--mix-source` uses the format `PATTERN::SELECTOR`, where `SELECTOR` can be a
ratio such as `0.05`, `all`, `n=<count>`, or `match=<source_index>`.

## QLoRA Training

Recommended environment for QLoRA runs:

```bash
export HF_TOKEN="YOUR_HUGGINGFACE_TOKEN"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export PATH="$HOME/.local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256,garbage_collection_threshold:0.8
```

For RunPod or other hosts with a large temporary disk, set the cache variables
from the installation section before downloading models. `CUDA_VISIBLE_DEVICES`
is set per command below because it depends on the number of GPUs used.

Train Qwen3-8B on 4 GPUs:

```bash
export PATH="$HOME/.local/bin:$PATH"

CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 -m tot.sft.train_qlora_sft \
  --model Qwen/Qwen3-8B \
  --data data/merged/cwq_test_002.chat.jsonl \
  --out runs/cwq_qwen3_lora_r96_len16k \
  --epochs 1 \
  --batch 1 \
  --grad_accum 12 \
  --max_seq_len 16000 \
  --lr 1e-4 \
  --lora_r 96 \
  --lora_alpha 384 \
  --lora_dropout 0.05
```

Train Qwen3-8B on 8 GPUs:

```bash
export PATH="$HOME/.local/bin:$PATH"

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=8 -m tot.sft.train_qlora_sft \
  --model Qwen/Qwen3-8B \
  --data data/merged/cwq_test_002.chat.jsonl \
  --out runs/cwq_qwen3_lora_r96_len16k \
  --epochs 1 \
  --batch 1 \
  --grad_accum 6 \
  --max_seq_len 16000 \
  --lr 1e-4 \
  --lora_r 96 \
  --lora_alpha 384 \
  --lora_dropout 0.05
```

Train Qwen2.5-7B-Instruct:

```bash
export PATH="$HOME/.local/bin:$PATH"

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=8 -m tot.sft.train_qlora_sft \
  --model Qwen/Qwen2.5-7B-Instruct \
  --data data/merged/cwq_test_002.chat.jsonl \
  --out runs/cwq_qwen25_lora_r96_len16k \
  --epochs 1 \
  --batch 1 \
  --grad_accum 6 \
  --max_seq_len 16000 \
  --lr 1e-4 \
  --lora_r 96 \
  --lora_alpha 384 \
  --lora_dropout 0.05
```

Command notes:

- `torchrun --nproc_per_node=N` launches one training process per GPU.
- `CUDA_VISIBLE_DEVICES` selects which GPUs are visible.
- `--model` is the HuggingFace base model.
- `--data` is one or more chat-format JSONL files.
- `--out` is the LoRA adapter output directory.
- `--batch` is per-device batch size.
- `--grad_accum` controls gradient accumulation.
- `--max_seq_len 16000` enables long-context training.
- `--lora_r`, `--lora_alpha`, and `--lora_dropout` configure the LoRA adapter.

## Evaluation

### CWQ MID Label/Alias Hit@1

`scripts/eval_hit1_from_mid_labels.py` is the main deterministic CWQ evaluator
for label/alias-based answer matching. It does not generate synonyms. Instead,
it evaluates predictions by matching model answers against gold Freebase answer
MIDs through a cached label map:

- Read gold `answer_id` values from the CWQ file, such as `m.xxx`.
- Read `--mid_labels`, a JSON map like `{ "m.xxx": ["label", "alias", ...] }`.
- Normalize the prediction text and all labels.
- Count Hit@1 if the prediction matches any label/alias of any gold MID.
- Support `--metric hit1`, `--metric subset`, and `--metric f1`.

Relevant implementation points:

- `eval_hit1_from_mid_labels.py`: file-level description and input contract.
- `_contains_label`: boundary-aware substring matching for normalized labels.
- `_match_hit1`: exact candidate matching first, then substring fallback.

First build the CWQ MID label map:

```bash
export FREEBASE_SPARQL_URL='http://localhost:3010/sparql?default-graph-uri=http://freebase.com'
export FREEBASE_HTTP_TIMEOUT=5
export FREEBASE_HTTP_MAX_RETRY=0

python scripts/build_cwq_mid_label_map.py \
  --cwq_file tot/data/CWQ/ComplexWebQuestions_dev.json \
  --out outputs/cwq_dev_mid_labels.json
```

`build_cwq_mid_label_map.py` creates `{mid -> labels[]}` from two sources:

- CWQ dataset-provided answer strings and aliases.
- Freebase SPARQL labels from `type.object.name` and `common.topic.alias`.

Then evaluate a `tot.run` prediction JSONL:

```bash
python scripts/eval_hit1_from_mid_labels.py \
  --cwq_file tot/data/CWQ/ComplexWebQuestions_dev.json \
  --pred_jsonl outputs/your_predictions.jsonl \
  --mid_labels outputs/cwq_dev_mid_labels.json \
  --metric hit1 \
  --out_jsonl outputs/your_predictions.hit1.details.jsonl
```

Metric notes:

- `hit1`: answer is correct if there is any overlap with any gold MID label.
- `subset`: every extracted predicted item must match some gold MID label; extra
  unmatched items make the example wrong, but missing gold answers are allowed.
- `f1`: computes set-style precision/recall/F1 between extracted predicted
  items and gold answer MIDs using maximum bipartite matching.
- By default, unfinished predictions score as wrong. Add `--allow_unfinished`
  only for debugging or ablations.

### Related Evaluators

- `scripts/eval_hit1_from_cwq_plan_shard.py`: evaluates SFT plan-shard JSONL
  logs by extracting the final `Finish` answer and applying the same MID-label
  Hit@1 logic.
- `scripts/eval_hit1_webqsp_hybrid.py`: WebQSP evaluator. Literal answers
  such as years, numbers, and dates use exact-match style scoring; entity
  answers use label/alias matching with a map built by
  `scripts/build_webqsp_mid_label_map.py`.
- `scripts/generate_fb_synonyms.py`: generates relation/feature distractors for
  Freebase-style schema items. It is not the CWQ answer Hit@1 evaluator.

## Useful CLI Checks

```bash
python -m tot.run --help
python -m tot.sft.generate_freebase_plan_sft --help
python -m tot.sft.download_and_prepare_sft --help
python -m tot.sft.train_qlora_sft --help
```

## Testing

```bash
pytest
```

## Open-Source Release Checklist

Before making the repository public:

- Add a `LICENSE` file. Without it, others do not have a clear legal right to
  use, modify, or redistribute the code.
- Rotate any API tokens that were ever pasted into issues, docs, chat logs, or
  shell history.
- Run a secret scan on the full git history, not only the working tree.
- Decide whether large datasets/checkpoints should be linked from HuggingFace
  instead of stored in git.
- Confirm that third-party datasets, Freebase dumps, and model checkpoints are
  redistributed only under their own licenses/terms.
- Remove private branch names or machine-specific paths from public docs when
  they are no longer relevant.
- Keep generated outputs, caches, checkpoints, and local databases ignored by
  git.

## Citation

If you use this code, please cite the paper:

```bibtex
@inproceedings{graph-explorer-2026,
  title = {Graph Explorer: Training Faithful KG Agents with Visibility-Grounded Supervision},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2026},
  year = {2026},
  url = {https://aclanthology.org/2026.findings-acl.387/}
}
```
