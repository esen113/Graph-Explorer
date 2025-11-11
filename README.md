# ToT

A minimal Graph Tree-of-Thought agent framework.

## Installation

This project requires **Python 3.9+** and a recent version of **PyTorch**.
Ensure PyTorch >= 2.2 is installed in your environment before installing the
package:

```bash
pip install 'torch>=2.2'
```

Install the library itself with:

```bash
pip install -e .
```

To include extras for the HuggingFace backend and GPU acceleration:

```bash
pip install "tot-agent[hf,gpu]"  # or hf only
```

The command above uses the dependencies defined in `pyproject.toml`.

## Usage

After installation you can run the CLI entry point:

```bash
python -m tot.run --help
```

Provide your dataset path and either an OpenAI API key or a local model path to start a run.

## Quick Start

Download the graph data (about ~1GB) with the helper script:

```bash
bash scripts/get_data.sh
```

This will place `graph.json` and other files under `tot/data/`.
The embeddings will be generated automatically on first run.

Then run the example program. Using the OpenAI API:

```bash
python -m tot.run --path tot/data --openai_api_key YOUR_KEY --save_file result.json
```
The optional `--temperature` flag controls LLM sampling temperature (default `0.0`).

To run with a local Llama‑3 model:

```bash
python -m tot.run --path tot/data \
       --llm_backend hf_local \
       --model_path ~/models/Llama-3-8B \
       --save_file result.json
```

If your model provides a chat template, use the new `hf_chat` backend to
automatically apply it:

```bash
python -m tot.run --path tot/data \
       --llm_backend hf_chat \
       --model_path meta-llama/Llama-3.1-8B-Instruct \
       --save_file result.json
```

When the program requires JSON responses (the same places where the OpenAI
backend sets `expect_json=True`), the local model backend automatically adds
the line `(Respond in pure JSON only.)` to the prompt so that HuggingFace models
also return valid JSON.

## Relation Embeddings (CWQ + Freebase)

The CWQ/Freebase pipeline now supports precomputed relation embeddings so you
only need to encode question phrases at runtime:

1. Build (and optionally upload) the relation vectors once:
   ```bash
   python scripts/build_relation_embeddings.py \
     --output-dir tot/data/CWQ \
     --repo-id YF0808/CWQ
   ```
   This writes `relation_embeddings_mpnet.npz` and metadata JSON locally and
   pushes them to `YF0808/CWQ` unless `--no-upload` is provided.

2. Enable the semantic relation filter when running the agent:
   ```bash
   python -m tot.run \
     --data CWQ \
     --kg_backend freebase_sparql \
     --enable-relation-filter \
     --relation-embed-repo YF0808/CWQ \
     --relation-embed-filename relation_embeddings_mpnet.npz \
     --relation-embed-meta relation_embeddings_meta.json \
     …
   ```
   If the NPZ/JSON files are missing locally, `GraphAgent` automatically
   downloads them from the configured HuggingFace repo (defaults match CWQ).

## CWQ Data Auto-download

When running `tot.run` on CWQ with the Freebase backend, the runner now checks
for `ComplexWebQuestions_{train,dev,test}.json` under `tot/data/CWQ/` and, if
missing, fetches them from the HuggingFace dataset repo (defaults to
`YF0808/CWQ`). Use `--cwq-data-repo`, `--cwq-data-token`, or
`--skip-cwq-download` to customise this behaviour.

You may also use the convenience wrapper script which expects the
`OPENAI_API_KEY` environment variable:

```bash
bash scripts/run.sh
```

Pass `--test` to the script (or underlying Python program) to run in a
quick test mode on a single example.

## Stuck Detection

The agent uses a lightweight heuristic to detect when the search is stuck and
should trigger a reflection step:

* **union_repeat** – the union of retrieved nodes remains the same for several
  consecutive Hops while repeating the same action.
* **error_streak≥3** – ten or more error observations in a row.
* **repeat_obs** – the current observation already appeared recently.

When any of the above conditions occurs, the agent marks the node as stuck and
may attempt a self-reflection to get back on track.
