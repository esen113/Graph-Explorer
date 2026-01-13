import importlib
import sys
import types


def test_chat_hf_wrapper_invoke(monkeypatch):
    # Provide a minimal torch stub so the module can be imported without PyTorch
    torch_stub = types.ModuleType("torch")
    torch_stub.bfloat16 = object()
    torch_stub.float16 = object()
    sys.modules.setdefault("torch", torch_stub)

    trans_stub = types.ModuleType("transformers")
    trans_stub.AutoTokenizer = object()
    trans_stub.AutoModelForCausalLM = object()
    trans_stub.BitsAndBytesConfig = lambda *a, **k: object()
    sys.modules.setdefault("transformers", trans_stub)

    chat_hf_wrapper = importlib.import_module("tot.chat_hf_wrapper")

    class DummyTensor:
        def __init__(self, data):
            self.data = [data]
            self.shape = (1, len(data))
        def to(self, device):
            return self
        def __getitem__(self, idx):
            return self.data[idx]

    class DummyTok:
        def apply_chat_template(self, messages, add_generation_prompt=True, return_tensors=None):
            return DummyTensor([1, 2])
        def decode(self, ids, skip_special_tokens=True):
            return "dummy"

    class DummyModel:
        device = "cpu"
        def generate(self, ids, max_new_tokens=256, do_sample=False, **kw):
            return DummyTensor([1, 2, 3, 4])
    monkeypatch.setattr(chat_hf_wrapper, "AutoTokenizer", types.SimpleNamespace(from_pretrained=lambda *a, **k: DummyTok()))
    monkeypatch.setattr(chat_hf_wrapper, "AutoModelForCausalLM", types.SimpleNamespace(from_pretrained=lambda *a, **k: DummyModel()))

    wrapper = chat_hf_wrapper.ChatHFWrapper("dummy")
    out = wrapper.invoke("hello")
    assert out


def test_chat_hf_wrapper_enable_thinking_env(monkeypatch):
    # Provide a minimal torch stub so the module can be imported without PyTorch
    torch_stub = types.ModuleType("torch")
    torch_stub.bfloat16 = object()
    torch_stub.float16 = object()
    sys.modules.setdefault("torch", torch_stub)

    trans_stub = types.ModuleType("transformers")
    trans_stub.AutoTokenizer = object()
    trans_stub.AutoModelForCausalLM = object()
    trans_stub.BitsAndBytesConfig = lambda *a, **k: object()
    sys.modules.setdefault("transformers", trans_stub)

    chat_hf_wrapper = importlib.import_module("tot.chat_hf_wrapper")

    class DummyTensor:
        def __init__(self, data):
            self.data = [data]
            self.shape = (1, len(data))

        def to(self, device):
            return self

        def __getitem__(self, idx):
            return self.data[idx]

    class DummyTok:
        def __init__(self):
            self.seen_enable_thinking = None

        def apply_chat_template(self, messages, add_generation_prompt=True, return_tensors=None, enable_thinking=True):
            self.seen_enable_thinking = enable_thinking
            return DummyTensor([1, 2])

        def decode(self, ids, skip_special_tokens=True):
            return "dummy"

    class DummyModel:
        device = "cpu"

        def generate(self, ids, max_new_tokens=256, do_sample=False, **kw):
            return DummyTensor([1, 2, 3, 4])

    tok = DummyTok()
    monkeypatch.setattr(chat_hf_wrapper, "AutoTokenizer", types.SimpleNamespace(from_pretrained=lambda *a, **k: tok))
    monkeypatch.setattr(chat_hf_wrapper, "AutoModelForCausalLM", types.SimpleNamespace(from_pretrained=lambda *a, **k: DummyModel()))

    monkeypatch.setenv("TOT_ENABLE_THINKING", "0")
    wrapper = chat_hf_wrapper.ChatHFWrapper("dummy")
    out = wrapper.invoke("hello")
    assert out
    assert tok.seen_enable_thinking is False
