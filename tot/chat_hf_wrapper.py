from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch


class ChatHFWrapper:
    """Hugging Face 模型的对话版 Wrapper
    —— 用 tokenizer.chat_template 构造 prompt"""

    def __init__(self,
                 model_path: str,
                 dtype: str = "auto",
                 device_map: str = "auto",
                 max_new_tokens: int = 256,
                 load_in_4bit: bool = False):
        self.tok = AutoTokenizer.from_pretrained(model_path,
                                                 trust_remote_code=True)
        # attach tokenizer as encoder for token counting
        self.enc = self.tok
        if load_in_4bit:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                quantization_config=bnb_cfg,
                device_map=device_map,
                trust_remote_code=True,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
                device_map=device_map,
                trust_remote_code=True,
            )
        if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = True
        # 权重按 channels_last 格式加载，可减碎片
        if hasattr(self.model, "to") and hasattr(torch, "channels_last"):
            self.model.to(memory_format=torch.channels_last)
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
            use_cache=True,         # ✅ 打开 KV‑cache
            **gen_kw
        )
        reply = self.tok.decode(
            out[0][ids.shape[-1]:],
            skip_special_tokens=True
        )

        # 及时释放生成阶段占用的张量，防碎片
        del ids, out
        if hasattr(torch, "cuda"):
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()

        return reply.strip()
