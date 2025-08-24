import os
import json

os.environ["TOT_SKIP_DOWNLOAD"] = "1"

from types import SimpleNamespace

from tot.agent.search_node import SearchNode
from tot.agent.GraphAgent import GraphAgent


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


def test_render_prompt_question_dedup():
    class DummyPrompt:
        def format_prompt(self, **kwargs):
            class DummyMsgs:
                def to_messages(self_inner):
                    class M:
                        pass

                    m = M()
                    m.content = "Question: already?\n" + kwargs.get("scratchpad", "")
                    return [m]

            return DummyMsgs()

    dummy = SimpleNamespace(
        agent_prompt=DummyPrompt(),
        examples="",
        question="What is Q?",
        graph_def="",
        g_evidence={},
        ban_edges=set(),
        best_path_hint=None,
        entity_hint=None,
        detector=None,
    )

    result = GraphAgent._render_prompt(dummy, "", "")
    assert result.count("Question:") == 1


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

