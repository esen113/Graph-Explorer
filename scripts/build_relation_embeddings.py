#!/usr/bin/env python3
"""
Build CWQ/Freebase relation embeddings once and optionally upload them to HuggingFace.

Collects relations from:
  • CWQ SPARQL files (default: tot/data/CWQ/ComplexWebQuestions_*.json)
  • fb_roles.tsv (relation column)
  • reverse_properties.tsv (both columns)
Then encodes unique relation strings with a SentenceTransformer model and writes:
  • <output_dir>/<filename>          compressed NPZ (relations + embeddings)
  • <output_dir>/<meta_name>.json    metadata (model name, counts, sources)
If --no-upload is not set, both files are pushed to the target Hub dataset repo.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Set

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None

REL_RE = re.compile(r"ns:([A-Za-z0-9_.-]+)")
SKIP_PREFIXES = ("m.", "g.")


def _read_json_items(path: Path) -> Iterable[dict]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)
        return
    data = json.loads(text)
    if isinstance(data, dict) and "data" in data:
        data = data["data"]
    if isinstance(data, list):
        for row in data:
            if isinstance(row, dict):
                yield row


def extract_relations_from_sparql(paths: List[Path]) -> Set[str]:
    rels: Set[str] = set()
    for path in paths:
        if not path.is_file():
            continue
        for row in _read_json_items(path):
            sparql = row.get("sparql") or row.get("SPARQL")
            if not sparql:
                continue
            for token in REL_RE.findall(sparql):
                if token.startswith(SKIP_PREFIXES):
                    continue
                rels.add(token)
    return rels


def load_roles(path: Path) -> Set[str]:
    rels: Set[str] = set()
    if not path.is_file():
        return rels
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t") if "\t" in line else line.split()
            if len(cols) >= 2:
                rels.add(cols[1].strip())
    return rels


def load_reverse_pairs(path: Path) -> Set[str]:
    rels: Set[str] = set()
    if not path.is_file():
        return rels
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t") if "\t" in line else line.split()
            if len(cols) >= 2:
                rels.add(cols[0].strip())
                rels.add(cols[1].strip())
    return rels


def encode_relations(relations: List[str], model_name: str, batch_size: int = 64, normalize: bool = True) -> np.ndarray:
    if SentenceTransformer is None:  # pragma: no cover
        raise RuntimeError("sentence-transformers is required. Install via `pip install sentence-transformers`.")
    model = SentenceTransformer(model_name)
    vectors = model.encode(
        relations,
        batch_size=batch_size,
        normalize_embeddings=normalize,
        show_progress_bar=True,
    )
    return np.asarray(vectors, dtype="float32")


def save_npz(relations: List[str], embeddings: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    max_len = max(len(rel) for rel in relations) if relations else 1
    rel_arr = np.array(relations, dtype=f"<U{max_len}")
    np.savez_compressed(out_path, relations=rel_arr, embeddings=embeddings.astype("float32"))


def save_meta(meta: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def upload_to_hf(repo_id: str, filename: str, local_path: Path, token: str | None) -> None:
    from huggingface_hub import HfApi  # lazy import

    api = HfApi()
    api.upload_file(
        repo_id=repo_id,
        repo_type="dataset",
        path_or_fileobj=str(local_path),
        path_in_repo=filename,
        token=token,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CWQ relation embeddings and upload to HuggingFace.")
    parser.add_argument(
        "--sparql-files",
        type=Path,
        nargs="+",
        default=[
            Path("tot/data/CWQ/ComplexWebQuestions_train.json"),
            Path("tot/data/CWQ/ComplexWebQuestions_dev.json"),
            Path("tot/data/CWQ/ComplexWebQuestions_test.json"),
        ],
        help="CWQ JSON/JSONL files containing SPARQL strings (train/dev/test by default).",
    )
    parser.add_argument(
        "--roles-file",
        type=Path,
        default=Path("tot/ontology/fb_roles.tsv"),
        help="fb_roles.tsv path (to add relation column).",
    )
    parser.add_argument(
        "--reverse-file",
        type=Path,
        default=Path("tot/ontology/reverse_properties.tsv"),
        help="reverse_properties.tsv path (adds both columns).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tot/data/CWQ"),
        help="Directory to write relation embeddings + metadata.",
    )
    parser.add_argument(
        "--filename",
        default="relation_embeddings_mpnet.npz",
        help="Output NPZ filename (also used for remote upload path).",
    )
    parser.add_argument(
        "--meta-name",
        default="relation_embeddings_meta.json",
        help="Metadata JSON filename (also uploaded).",
    )
    parser.add_argument(
        "--embed-model",
        default="sentence-transformers/all-mpnet-base-v2",
        help="SentenceTransformer model to encode relations.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--no-normalize", action="store_true", help="Disable embedding normalization.")
    parser.add_argument("--repo-id", default="YF0808/CWQ", help="HF dataset repo to upload.")
    parser.add_argument("--hf-token", default=os.getenv("HF_TOKEN"), help="Optional HuggingFace token.")
    parser.add_argument("--no-upload", action="store_true", help="Skip HuggingFace upload.")
    args = parser.parse_args()

    rel_set = set()
    rel_set.update(extract_relations_from_sparql(args.sparql_files))
    rel_set.update(load_roles(args.roles_file))
    rel_set.update(load_reverse_pairs(args.reverse_file))
    relations = sorted(rel_set)
    if not relations:
        print("No relations collected; abort.", file=sys.stderr)
        sys.exit(1)
    print(f"[i] Collected {len(relations)} unique relations.")

    vectors = encode_relations(
        relations,
        model_name=args.embed_model,
        batch_size=args.batch_size,
        normalize=not args.no_normalize,
    )
    if vectors.shape[0] != len(relations):
        raise RuntimeError("Embedding count mismatch.")
    out_npz = args.output_dir / Path(args.filename).name
    meta_path = args.output_dir / Path(args.meta_name).name
    save_npz(relations, vectors, out_npz)
    meta = {
        "model": args.embed_model,
        "normalized": not args.no_normalize,
        "dimension": int(vectors.shape[1]),
        "relation_count": len(relations),
        "created_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "sources": {
            "sparql": [str(p) for p in args.sparql_files],
            "roles": str(args.roles_file),
            "reverse": str(args.reverse_file),
        },
        "filename": args.filename,
        "meta_name": args.meta_name,
    }
    save_meta(meta, meta_path)
    print(f"[✓] Saved embeddings to {out_npz}")
    print(f"[✓] Saved metadata to {meta_path}")

    if not args.no_upload:
        if not args.repo_id:
            print("[!] --repo-id is empty; skip upload.", file=sys.stderr)
        else:
            upload_to_hf(args.repo_id, args.filename, out_npz, args.hf_token)
            upload_to_hf(args.repo_id, args.meta_name, meta_path, args.hf_token)
            print(f"[✓] Uploaded to {args.repo_id}:{args.filename} / {args.meta_name}")


if __name__ == "__main__":
    main()
