from tot.agent.GraphAgent import GraphAgent


def test_sanitize_thought_qwen_tag_only():
    ag = GraphAgent.__new__(GraphAgent)
    out = GraphAgent._sanitize_thought_output(ag, "Thought: <think>")
    assert out == "…"
    assert "<think" not in out.lower()
    assert not out.lower().startswith("thought:")


def test_sanitize_thought_qwen_think_block_salvage():
    ag = GraphAgent.__new__(GraphAgent)
    resp = (
        "Thought: <think>\n"
        "Okay, let's do it.\n"
        "So the first action should be to RetrieveNode m.0c3xm.\n"
        "</think>\n"
    )
    out = GraphAgent._sanitize_thought_output(ag, resp)
    assert "RetrieveNode m.0c3xm" in out
    assert "<think" not in out.lower()
    assert not out.lower().startswith("thought:")


def test_sanitize_thought_cuts_off_inline_action():
    ag = GraphAgent.__new__(GraphAgent)
    resp = 'Thought: RetrieveNode m.0c3xm to ground. Action: {"name":"RetrieveNode","args":{"keyword":"m.0c3xm"}}'
    out = GraphAgent._sanitize_thought_output(ag, resp)
    assert out == "RetrieveNode m.0c3xm to ground."


def test_format_thought_line_is_single_line():
    line = GraphAgent._format_thought_line("RetrieveNode m.0c3xm to ground the entity.")
    assert line.startswith("Thought: ")
    assert "\n" not in line
