import types


class FakeLLM:
    """Simple LLM stub returning predefined responses."""

    def __init__(self, replies=None):
        self.replies = replies or []
        self.idx = 0
        self.enc = types.SimpleNamespace(encode=lambda s: list(s.encode()))

    def invoke(self, prompt, *, temperature=0.0, expect_json=False):
        if self.idx >= len(self.replies):
            raise IndexError("No more fake LLM replies")
        reply = self.replies[self.idx]
        self.idx += 1
        if isinstance(reply, dict) and expect_json:
            import json
            return json.dumps(reply)
        return reply

