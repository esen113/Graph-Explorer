from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


def _coerce_strings(values: np.ndarray) -> Sequence[str]:
    if values.dtype.kind in {"U", "S", "O"}:
        return [str(x) for x in values.tolist()]
    return [str(x) for x in values]


@dataclass
class RelationEmbeddingStore:
    relations: Sequence[str]
    matrix: np.ndarray
    metadata: Dict[str, str]

    def __post_init__(self) -> None:
        self._matrix = np.asarray(self.matrix, dtype="float32", order="C")
        if self._matrix.ndim != 2:
            raise ValueError("relation embedding matrix must be 2-D")
        if len(self.relations) != self._matrix.shape[0]:
            raise ValueError("relations/matrix size mismatch")
        self._index = {str(rel): idx for idx, rel in enumerate(self.relations)}

    def vector(self, relation: str):
        idx = self._index.get(relation)
        if idx is None:
            return None
        return self._matrix[idx]

    def __contains__(self, relation: str) -> bool:
        return relation in self._index

    def __len__(self) -> int:
        return len(self.relations)


def load_relation_store(npz_path: str, *, meta_path: Optional[str] = None) -> Optional[RelationEmbeddingStore]:
    if not npz_path or not os.path.isfile(npz_path):
        return None
    try:
        data = np.load(npz_path, allow_pickle=False)
    except Exception as exc:
        logger.warning("Failed to load relation embeddings from %s: %s", npz_path, exc)
        return None
    try:
        relations_raw = data["relations"]
        matrix = data["embeddings"]
    except KeyError as exc:
        logger.warning("relation embedding npz missing key %s: %s", exc, npz_path)
        return None
    relations = _coerce_strings(relations_raw)
    metadata: Dict[str, str] = {}
    if meta_path and os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                raw_meta = json.load(f)
            if isinstance(raw_meta, dict):
                metadata = {str(k): str(v) for k, v in raw_meta.items()}
        except Exception as exc:  # pragma: no cover - metadata optional
            logger.warning("Failed to read relation embedding metadata %s: %s", meta_path, exc)
    return RelationEmbeddingStore(relations=relations, matrix=np.asarray(matrix, dtype="float32"), metadata=metadata)


def download_relation_asset(
    *,
    repo_id: str,
    filename: str,
    local_dir: str,
    token: Optional[str] = None,
) -> Optional[str]:
    if not repo_id or not filename or not local_dir:
        return None
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:  # pragma: no cover - optional dependency
        logger.warning("huggingface_hub is required to download %s:%s (%s)", repo_id, filename, exc)
        return None
    try:
        os.makedirs(local_dir, exist_ok=True)
        path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            token=token,
            local_dir=local_dir,
            local_dir_use_symlinks=False,
        )
        return path
    except Exception as exc:
        logger.warning("Failed to download %s:%s -> %s: %s", repo_id, filename, local_dir, exc)
        return None
