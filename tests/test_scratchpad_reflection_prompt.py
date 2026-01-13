import os
import json
import pytest

os.environ["TOT_SKIP_DOWNLOAD"] = "1"

from types import SimpleNamespace

from tot.agent.search_node import SearchNode
from tot.agent.GraphAgent import GraphAgent, _prepend_question


def test_scratchpad_linear_growth():
    root = SearchNode({}, "", 0, None, backbone_log="")
    node = root
    tmpl = "Thought: {}\nAction: {}\nObservation: {}"
    n = 200
    for i in range(n):
        delta = tmpl.format(i, i, i)
        node = SearchNode({}, delta, node.depth + 1, node, backbone_log="")
    assert node.scratchpad.count("Observation:") == n
    base_len = len(tmpl.format(0, 0, 0))
    assert len(node.scratchpad) < base_len * n * 2
    assert len(node.scratchpad.splitlines()) == 3 * n


def test_reflection_context_kept():
    root = SearchNode({}, "", 0, None, backbone_log="")
    failed = SearchNode(
        {}, "Thought: t\nAction: a\nObservation: err", 1, root, backbone_log=""
    )
    refl = SearchNode(
        {}, "[Reflection] fix\nAction: {}\nObservation: ok", 2, failed, backbone_log=""
    )
    sp = refl.scratchpad
    assert "Thought: t" in sp
    assert "Observation: err" in sp
    assert "[Reflection] fix" in sp
    assert sp.count("Observation:") == 2


def test_render_prompt_question_moved_to_top():
    class DummyPrompt:
        def format_prompt(self, **kwargs):
            class DummyMsgs:
                def to_messages(self_inner):
                    class M:
                        pass

                    m = M()
                    m.content = (
                        "Intro\nQuestion: What is Q?\nMore" + kwargs.get("scratchpad", "")
                    )
                    return [m]

            return DummyMsgs()

    dummy = GraphAgent.__new__(GraphAgent)
    dummy.agent_prompt = DummyPrompt()
    dummy.examples = ""
    dummy.question = "What is Q?"
    dummy.graph_def = ""
    dummy.prompt_instruction_block = ""
    dummy.g_evidence = {}
    dummy.ban_edges = set()
    dummy.best_path_hint = None
    dummy.entity_hint = None
    dummy.detector = None
    dummy._fixed_head_cache = {}
    dummy.anchor_pool_in_prompt = False
    dummy._anchor_pool_prompt_block = ""

    result = GraphAgent._render_prompt(dummy, "", "")
    assert result.startswith("Question: What is Q?\n\nIntro\nMore")
    assert result.count("Question:") == 1


@pytest.mark.parametrize(
    "question, base, expected",
    [
        (
            "What is Q?",
            "Question: What is Q?\n\nA",
            "Question: What is Q?\n\nA",
        ),
        (
            "What is Q?",
            "Intro\nQuestion: What is Q?\n\nA",
            "Question: What is Q?\n\nIntro\nA",
        ),
        (
            "What is Q?",
            "Intro\nWhat is Q?\nA",
            "Question: What is Q?\n\nIntro\nWhat is Q?\nA",
        ),
        (
            "What is Q?",
            "Intro\nquestion :   What is Q? \nA",
            "Question: What is Q?\n\nIntro\nA",
        ),
        (
            "What (is) [Q]? +*",
            "Intro\nQuestion: What (is) [Q]? +*\nA",
            "Question: What (is) [Q]? +*\n\nIntro\nA",
        ),
        ("", "Intro\nA", "Intro\nA"),
        (
            "What is Q?",
            "Question: What is Q?\nIntro\nQuestion: What is Q?\nOutro",
            "Question: What is Q?\n\nIntro\nOutro",
        ),
    ],
)
def test_prepend_question(question, base, expected):
    assert _prepend_question(base, question) == expected


def test_reflection_attaches_to_failed_child():
    class DummyStageMgr:
        def __init__(self):
            self.stack = [SimpleNamespace(static_backbone="", dynamic_log="")]

        def tick(self):
            return 1

    class DummyGA:
        def __init__(self):
            self.stage_mgr = DummyStageMgr()

        def _reflection_text_prompt(self, *args, **kwargs):
            return "prompt"

        def _log(self, *args, **kwargs):
            pass

        def _log_checkpoint(self, *args, **kwargs):
            pass

        def _call_llm(self, *args, **kwargs):
            return '{"name": "Finish", "args": {"answer": "ok"}}'

        def _parse_action(self, s):
            return json.loads(s)

        def _exec_single(self, action, state):
            return "ok", True, "ans", None, 0.0, None

    root = SearchNode({}, "", 0, None, backbone_log="")
    failed = SearchNode(
        {}, "Thought: t\nAction: a\nObservation: err", 1, root, backbone_log=""
    )
    root.children.append(failed)
    ga = DummyGA()
    child = GraphAgent._reflection_and_retry(
        ga,
        root,
        {"name": "Thought", "args": {"text": "t"}},
        "err",
        failed_child=failed,
    )
    assert child.parent is failed
    assert failed.children == [child]
    assert root.children == [failed]
