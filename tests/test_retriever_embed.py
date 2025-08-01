import os
import sys
import types
import pytest

os.environ["TOT_SKIP_DOWNLOAD"] = "1"

# --- minimal numpy stub ---

np_stub = types.ModuleType("numpy")

class Array(list):
    @property
    def shape(self):
        if len(self) == 0:
            return (0, 0)
        if isinstance(self[0], list):
            return (len(self), len(self[0]))
        return (len(self),)

    @property
    def size(self):
        if not self:
            return 0
        if isinstance(self[0], list):
            return len(self) * len(self[0])
        return len(self)

def asarray(x, dtype=None):
    if isinstance(x, list):
        return Array([list(r) if isinstance(r, (list, tuple)) else r for r in x])
    return Array(list(x))

np_stub.asarray = asarray
np_stub.array = asarray

def empty(shape, dtype=None):
    n, m = shape
    return [[0.0] * m for _ in range(n)]
np_stub.empty = empty
np_stub.float32 = "float32"

class linalg:
    @staticmethod
    def norm(x, axis=None, keepdims=False):
        if axis == 1:
            res = [(sum(v * v for v in row) ** 0.5) for row in x]
            return [[r] for r in res] if keepdims else res
        return sum(v * v for v in x) ** 0.5
np_stub.linalg = linalg

def allclose(a, b, atol=1e-08):
    return all(abs(x - y) <= atol for x, y in zip(a, b))
np_stub.allclose = allclose
np_stub.isscalar = lambda x: isinstance(x, (int, float))

tqdm_stub = types.ModuleType("tqdm")
tqdm_stub.tqdm = lambda x, **kw: x

# --- stub faiss ---
faiss_stub = types.ModuleType("faiss")
class FakeIndex:
    def __init__(self, dim):
        self.embeds = []
    def add(self, arr):
        self.embeds = arr
    def search(self, q, k):
        sims = []
        for row in self.embeds:
            sims.append(sum(q[0][i] * row[i] for i in range(len(row))))
        idx = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)[:k]
        d = Array([[sims[i] for i in idx]])
        return d, Array([idx])
faiss_stub.IndexFlatIP = FakeIndex

def norm_L2(x):
    for i, row in enumerate(x):
        n = (sum(v * v for v in row) ** 0.5) or 1.0
        x[i] = [v / n for v in row]
faiss_stub.normalize_L2 = norm_L2
faiss_stub.get_num_gpus = lambda: 0
faiss_stub.index_cpu_to_all_gpus = lambda idx: idx
faiss_stub.GpuClonerError = RuntimeError
sys.modules["faiss"] = faiss_stub

# --- stub sentence_transformers ---
class DummyModel:
    def to(self, device):
        return self
    def encode(self, inputs, normalize_embeddings=False, **kw):
        mapping = {
            "alpha": [1.0, 0.0],
            "beta": [0.0, 1.0],
        }
        def vec(text):
            arr = mapping.get(text, [0.0, 0.0])
            if normalize_embeddings:
                n = (sum(v * v for v in arr) ** 0.5) or 1.0
                arr = [v / n for v in arr]
            return arr
        if isinstance(inputs, list):
            return [vec(t) for t in inputs]
        return vec(inputs)

sentence_stub = types.ModuleType("sentence_transformers")
sentence_stub.SentenceTransformer = lambda *a, **k: DummyModel()

# --- stub torch ---
torch_stub = types.SimpleNamespace(
    cuda=types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None, ipc_collect=lambda: None),
    device=lambda x: x,
    float16=object(),
    bfloat16=object(),
)


def test_retriever_normalization_and_search(monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", np_stub)
    monkeypatch.setitem(sys.modules, "tqdm", tqdm_stub)
    monkeypatch.setitem(sys.modules, "faiss", faiss_stub)
    monkeypatch.setitem(sys.modules, "sentence_transformers", sentence_stub)
    monkeypatch.setitem(sys.modules, "torch", torch_stub)

    from tot.agent.retriever import Retriever
    graph = {"paper_nodes": {"1": {"title": "alpha"}, "2": {"title": "beta"}}}
    retr = Retriever("dummy.pkl", graph, node_text_keys={"paper": ["title"]}, cache=False)

    norms = linalg.norm(retr.embeds, axis=1)
    assert allclose(norms, [1.0, 1.0], atol=1e-5)

    score, node = retr.search_single_score("alpha", top_k=1)
    assert abs(score - 1.0) <= 1e-3
    assert node["id"] == "1" and node["type"] == "paper"
