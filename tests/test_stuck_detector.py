import copy
from collections import deque
import pytest
import tot.agent.GraphAgent as GA


@pytest.fixture
def agent():
    ag = GA.GraphAgent.__new__(GA.GraphAgent)
    ag.union_window = 3
    ag.root_state_tpl = {
        "retrieved": {},
        "last_relations": [],
        "last_features": [],
        "allow_multi_src": False,
        "retrieved_nodes": [],
        "union_hist": [],
        "retr_phase": "INIT",
        "retr_after_hop": False,
    }
    ag.allowed_relations = set()
    ag.reverse_map = {}
    ag.type_constraints = {}
    ag.undirected_relations = set()
    GA.GraphAgent._init_state(ag)
    return ag


def test_stuck_union_repeat(agent):
    st = copy.deepcopy(agent.root_state_tpl)
    st["union_hist"] = deque([42, 42, 42], maxlen=agent.union_window)

    parent = GA.SearchNode(st, "", 0, None)
    parent.last_action = {"name": "Hop", "args": {}}
    node = GA.SearchNode(st, "", 1, parent)
    node.last_action = parent.last_action

    agent._stuck_detector(node, "Observation: OK", progress=False)
    sd = node.state["stuck_detector"]
    assert sd["stuck"]
    assert "union_repeat" in sd["reasons"]


def test_not_stuck_when_union_changes(agent):
    """Same action but last union hash differs should not trigger union_repeat"""
    st = copy.deepcopy(agent.root_state_tpl)
    st["union_hist"] = deque([11, 11, 22], maxlen=agent.union_window)

    parent = GA.SearchNode(st, "", 0, None)
    parent.last_action = {"name": "Hop", "args": {"rel": "X"}}
    node = GA.SearchNode(st, "", 1, parent)
    node.last_action = parent.last_action

    agent._stuck_detector(node, "Observation: ok", progress=False)
    assert not node.state["stuck_detector"]["stuck"]


def test_progress_resets_state(agent):
    st = copy.deepcopy(agent.root_state_tpl)
    st["union_hist"] = deque([1, 1, 1], maxlen=agent.union_window)
    node = GA.SearchNode(st, "", 0, None)

    agent._stuck_detector(node, "ERROR: foo", progress=False)
    assert node.state["stuck_detector"]["error_streak"] == 1
    assert len(node.state["stuck_detector"]["union_hist"]) == 3

    agent._stuck_detector(node, "Observation: good", progress=True)
    sd = node.state["stuck_detector"]
    assert sd["error_streak"] == 0
    assert sd["neg_streak"] == 0
    assert list(sd["union_hist"]) == []
