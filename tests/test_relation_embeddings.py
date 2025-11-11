import json
import numpy as np

from tot.utils.relation_embeddings import load_relation_store


def test_load_relation_store(tmp_path):
    rels = np.array(["rel.one", "rel.two"], dtype="<U8")
    vecs = np.array([[1.0, 0.0], [0.5, 0.5]], dtype="float32")
    np.savez(tmp_path / "rels.npz", relations=rels, embeddings=vecs)
    meta_path = tmp_path / "rels_meta.json"
    meta_path.write_text(json.dumps({"model": "stub"}), encoding="utf-8")

    store = load_relation_store(tmp_path / "rels.npz", meta_path=meta_path)
    assert store is not None
    assert len(store) == 2
    assert np.allclose(store.vector("rel.one"), vecs[0])
    assert "model" in store.metadata
