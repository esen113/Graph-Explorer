import os
os.environ["TOT_SKIP_DOWNLOAD"] = "1"
from tot.utils.utils_branch import apply_spec


def test_old_and_new_spec():
    st = {}
    legacy = {"keyword": "TP53", "rel": "Gene-interacts-Gene", "reverse": False}
    apply_spec(st, legacy)
    assert st["last_action"]["name"] == "RetrieveNode"

    st2 = {}
    new = {"name": "Finish", "args": {"final answer": "42"}}
    apply_spec(st2, new)
    assert st2 == {}

