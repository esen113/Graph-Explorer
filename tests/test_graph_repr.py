import json
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from graph_agent.graph_repr import Node, SearchNode, NodeType

def test_node_to_json_enum_and_str():
    n1 = Node(id="A", node_type=NodeType.ENTITY, relations=["r"], features=["f"])
    j1 = json.loads(n1.to_json())
    assert j1 == {"id": "A", "type": "ENTITY", "relations": ["r"], "features": ["f"]}

    n2 = Node(id="B", node_type="custom", relations=[], features=[])
    j2 = json.loads(n2.to_json())
    assert j2 == {"id": "B", "type": "custom", "relations": [], "features": []}

def test_searchnode_clone_with():
    s1 = SearchNode(state={"a": 1}, delta="d", depth=0)
    s2 = s1.clone_with(delta="d2", depth=1)
    assert s2.delta == "d2"
    assert s2.depth == 1
    assert s2.state == {"a": 1}
    assert s2.parent == s1.parent
