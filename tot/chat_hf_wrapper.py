from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


class ChatHFWrapper:
    """Hugging Face 模型的对话版 Wrapper
    —— 用 tokenizer.chat_template 构造 prompt"""

    def __init__(self,
                 model_path: str,
                 dtype: str = "auto",
                 device_map: str = "auto",
                 max_new_tokens: int = 256):
        self.tok = AutoTokenizer.from_pretrained(model_path,
                                                 trust_remote_code=True)
        # attach tokenizer as encoder for token counting
        self.enc = self.tok
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
        self.max_new_tokens = max_new_tokens

    def invoke(self, prompt: str, *, expect_json=False, **gen_kw) -> str:
        if expect_json:
            prompt = prompt.rstrip() + "\n\n(Respond in pure JSON only.)"

        msgs = [{"role": "user", "content": prompt}]
        ids = self.tok.apply_chat_template(
            msgs,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(self.model.device)

        out = self.model.generate(
            ids,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            **gen_kw
        )
        reply = self.tok.decode(
            out[0][ids.shape[-1]:],
            skip_special_tokens=True
        )
        return reply.strip()
