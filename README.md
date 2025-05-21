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
