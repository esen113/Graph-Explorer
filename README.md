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

The command above uses the dependencies defined in `pyproject.toml`.

## Usage

After installation you can run the CLI entry point:

```bash
python -m tot.run --help
```

Provide your dataset path and OpenAI API key to start a run.

## Quick Start

Download the graph data and embeddings (about ~1GB) with the helper script:

```bash
bash scripts/get_data.sh
```

This will place `graph.json`, `my_precomputed_embeddings.pkl` and other files
under `tot/data/`.

Then run the example program:

```bash
python -m tot.run --path tot/data --openai_api_key YOUR_KEY --save_file result.json
```

You may also use the convenience wrapper script which expects the
`OPENAI_API_KEY` environment variable:

```bash
bash scripts/run.sh
```

Pass `--test` to the script (or underlying Python program) to run in a
quick test mode on a single example.
