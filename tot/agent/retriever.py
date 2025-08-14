from __future__ import annotations

#retriever.py
# 只读 FAISS 索引：必须存在 index_dir/flatip.index 与 index_dir/meta.pkl
import os
import pickle
import logging
from typing import List, Dict, Tuple

import faiss
import numpy as np
import sentence_transformers
import torch

from tot.utils.json_fallback import safe_strip_quotes  # 你项目里已有

NODE_TEXT_KEYS: Dict[str, Dict[str, List[str]]] = {
    "maple": {
        "paper": ["title"],
        "author": ["name"],
        "venue": ["name"],
    },
    "amazon": {
        "item": ["title"],
        "brand": ["name"],
    },
    "biomedical": {
        "Anatomy": ["name"],
        "Biological_Process": ["name"],
        "Cellular_Component": ["name"],
        "Compound": ["name"],
        "Disease": ["name"],
        "Gene": ["name"],
        "Molecular_Function": ["name"],
        "Pathway": ["name"],
        "Pharmacologic_Class": ["name"],
        "Side_Effect": ["name"],
        "Symptom": ["name"],
    },
    "legal": {
        "opinion": ["plain_text"],
        "opinion_cluster": ["syllabus"],
        "docket": ["pacer_case_id", "case_name"],
        "court": ["full_name"],
    },
    "goodreads": {
        "book": ["title"],
        "author": ["name"],
        "publisher": ["name"],
        "series": ["title"],
    },
    "dblp": {
        "paper": ["title"],
        "author": ["name", "organization"],
        "venue": ["name"],
    },
}

MIN_SIM = 0.50
MAX_K   = 3

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class Retriever:
    """
    只读模式：
      - 必须提供 index_dir，且其中包含：
          flatip.index  (FAISS IndexFlatIP)
          meta.pkl      (tuple: (doc_ids, doc_types))
      - 不再读取 embedding_pkl
      - 不再在线做大图 embedding
    查询向量由 embed_model_name 生成。
    metric:
      - "ip"     —— 与你分片合并默认一致（不归一化 doc），查询也不归一化
      - "cosine" —— 若你合并时做了 L2 归一化，则把查询也归一化
    """

    def __init__(
        self,
        index_dir: str,
        graph: Dict,
        embed_model_name: str = "sentence-transformers/all-mpnet-base-v2",
        faiss_gpu: bool = False,
        metric: str = "ip",  # "ip" 或 "cosine"
        node_text_keys: Dict[str, list] | None = None,
        cache: bool | None = None,
    ):
        self.graph = graph
        self.metric = metric.lower().strip()
        assert self.metric in {"ip", "cosine"}, "metric 只能是 ip 或 cosine"
        self.doc_lookup = []
        self.doc_type = []
        self.embeds = []

        # Fallback: if index_dir is not a directory, build embeddings from graph directly
        if not os.path.isdir(index_dir):
            norm = self.metric == "cosine"
            self.query_model = sentence_transformers.SentenceTransformer(
                embed_model_name
            )
            if torch.cuda.is_available():
                self.query_model = self.query_model.to(torch.device("cuda"))
            for gkey, nodes in graph.items():
                t = gkey
                for suf in ("_nodes", "_node", " nodes", " node"):
                    if t.endswith(suf):
                        t = t[: -len(suf)]
                if len(t) > 1 and t.endswith("s"):
                    t = t[:-1]
                keys = (node_text_keys or {}).get(t, [])
                for nid, info in nodes.items():
                    text = " ".join(str(info.get(k, "")) for k in keys)
                    vec = self.query_model.encode(
                        text,
                        normalize_embeddings=norm,
                    )
                    self.embeds.append(vec)
                    self.doc_lookup.append(str(nid))
                    self.doc_type.append(t)
            self.index = None
            return

        # 1) 载入 FAISS 索引 + 元信息
        index_path = os.path.join(index_dir, "flatip.index")
        meta_path = os.path.join(index_dir, "meta.pkl")
        assert os.path.isfile(index_path), f"缺少 {index_path}"
        assert os.path.isfile(meta_path), f"缺少 {meta_path}"

        logger.info("Loading FAISS index from %s", index_path)
        self.index = faiss.read_index(index_path)

        if faiss_gpu:
            try:
                self.index = faiss.index_cpu_to_all_gpus(self.index)
                logger.info("FAISS index moved to GPU(s).")
            except Exception as e:
                logger.warning("Move index to GPU failed: %s; keep on CPU.", e)

        with open(meta_path, "rb") as f:
            self.doc_lookup, self.doc_type = pickle.load(f)
        logger.info("Loaded meta: %d docs.", len(self.doc_lookup))

        # 2) 查询模型（只用于把 query 编成向量）
        self.query_model = sentence_transformers.SentenceTransformer(embed_model_name)
        if torch.cuda.is_available():
            self.query_model = self.query_model.to(torch.device("cuda"))
        logger.info("Query encoder = %s", embed_model_name)

    # ---------- internal ----------
    def _embed_query(self, text: str) -> np.ndarray:
        norm = (self.metric == "cosine")
        vec = self.query_model.encode(
            [text],
            convert_to_numpy=True,
            normalize_embeddings=norm,  # 只有在 cosine 模式下归一化查询
            show_progress_bar=False,
        )
        try:
            vec = vec.astype("float32")
        except AttributeError:
            pass
        return vec  # shape (1, dim)

    def _idx_to_node(self, idx: int):
        if idx < 0 or idx >= len(self.doc_lookup):
            return None
        nid   = str(self.doc_lookup[idx])
        ntype = self.doc_type[idx]
        key   = f"{ntype}_nodes"
        node  = self.graph.get(key, {}).get(nid)
        if node is None:
            return None
        node = dict(node)
        node["id"]   = nid
        node["type"] = ntype
        # 填充 name（下游会用到）
        if not node.get("name"):
            feats = node.get("features", {})
            node["name"] = feats.get("name") or node.get("preferred_name") \
                           or (node.get("synonyms") or [""])[0] or nid
        return node

    # ---------- public ----------
    def search_single_score(self, query_text: str, top_k: int = 1):
        q = safe_strip_quotes(query_text)
        if not q:
            return None, None
        qv = self._embed_query(q)
        if self.index is None:
            scores = []
            for emb in self.embeds:
                scores.append(sum(qv[0][i] * emb[i] for i in range(len(emb))))
            if not scores:
                return None, None
            idx = max(range(len(scores)), key=lambda i: scores[i])
            node = {
                "id": self.doc_lookup[idx],
                "type": self.doc_type[idx],
            }
            return float(scores[idx]), node
        D, I = self.index.search(qv, top_k)
        if D.size == 0 or int(I[0][0]) < 0:
            return None, None
        score = float(D[0][0])
        node = self._idx_to_node(int(I[0][0]))
        return score, node

    def search_many_score(self, query_text: str, k: int = 4):
        q = safe_strip_quotes(query_text)
        if not q:
            return []
        qv = self._embed_query(q)
        if self.index is None:
            scores = []
            for emb in self.embeds:
                scores.append(sum(qv[0][i] * emb[i] for i in range(len(emb))))
            idxs = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
            out = []
            for idx in idxs:
                node = {
                    "id": self.doc_lookup[idx],
                    "type": self.doc_type[idx],
                }
                out.append((float(scores[idx]), node))
            return out
        D, I = self.index.search(qv, k)
        out = []
        for s, idx in zip(D[0], I[0]):
            idx = int(idx)
            if idx < 0:
                continue
            node = self._idx_to_node(idx)
            if node:
                out.append((float(s), node))
        return out

    def search_and_filter(self, query_text: str, k: int = MAX_K, min_score: float = MIN_SIM):
        pairs = self.search_many_score(query_text, k=k)
        return [(s, n) for (s, n) in pairs if s >= min_score]

    # 兼容老 API
    def search_single(self, query_text: str, top_k: int = 1):
        s, n = self.search_single_score(query_text, top_k)
        if n is None:
            return None, None
        return n.get("id"), n.get("type")

    def search_many(self, query_text: str, k: int = 4) -> List[Tuple[str, str]]:
        pairs = self.search_many_score(query_text, k)
        return [(n.get("id"), n.get("type")) for _, n in pairs]

