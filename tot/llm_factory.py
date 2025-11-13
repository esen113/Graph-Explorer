from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    pipeline,
)
# 顶层不强依赖 peft；只在需要挂 LoRA 时再导入，避免没装 peft 的环境也报错
from accelerate import init_empty_weights, infer_auto_device_map
import torch

from tot.chat_hf_wrapper import ChatHFWrapper

import os
import datetime
import pathlib
import tiktoken
import logging
from openai import BadRequestError, APIStatusError as HTTPStatusError

logger = logging.getLogger(__name__)


class OpenAIWrapper:
    def __init__(self, api_key, model="gpt-3.5-turbo"):
        import openai
        os.environ["OPENAI_API_KEY"] = api_key
        self.client = openai.OpenAI()
        self.model = model
        # ⭐ new: supply context length for GraphAgent
        if "gpt-4o" in model or "gpt-4o-mini" in model:
            self.max_len = 128_000      # 128k ctx
        elif "gpt-4" in model:
            self.max_len = 32_000       # 32k ctx
        else:                           # gpt-3.5-turbo series
            self.max_len = 16_000       # 16k ctx
        # 用 tiktoken 预先拿到对应 encoder；如果模型没专用编码器就退到 cl100k
        try:
            self.enc = tiktoken.encoding_for_model(model)
        except KeyError:
            self.enc = tiktoken.get_encoding("cl100k_base")

    # --------- ↓↓↓ 仅改动 invoke ↓↓↓ ---------
    def invoke(self, prompt, *, expect_json=False, json_object=None, **kw):
        extra = {}
        # 默认保持原行为：expect_json=True 时强制 json_object。
        # 仅当调用方显式传入 json_object=False 时跳过强制（用于关键词提取）。
        if expect_json and (json_object is None or json_object is True):
            extra["response_format"] = {"type": "json_object"}

        # 1) 统计 token 数
        n_tok = len(self.enc.encode(prompt))
        logger.debug("[OpenAIWrapper] prompt tokens=%d", n_tok)

        try:
            rsp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                **extra,
                **kw
            )
            return rsp.choices[0].message.content.strip()
        except HTTPStatusError as e:
            if e.status_code == 400 and "context length" in str(e):
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                dump_dir = pathlib.Path("oversize_prompts")
                dump_dir.mkdir(exist_ok=True)
                fname = dump_dir / f"ctxlen_{n_tok}_{ts}.txt"
                fname.write_text(prompt, encoding="utf-8")
                logger.warning(
                    "[OpenAIWrapper] context_length_exceeded! prompt saved to %s",
                    fname,
                )
            raise
        except BadRequestError as e:
            # 兼容旧 SDK
            if "context length" in str(e):
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                dump_dir = pathlib.Path("oversize_prompts")
                dump_dir.mkdir(exist_ok=True)
                fname = dump_dir / f"ctxlen_{n_tok}_{ts}.txt"
                fname.write_text(prompt, encoding="utf-8")
                logger.warning(
                    "[OpenAIWrapper] context_length_exceeded! prompt saved to %s",
                    fname,
                )
            raise   # 让上层逻辑决定怎么处理


class HFWrapper:
    def __init__(self, model_path, fp16=True, max_gpu_mem="24GiB",
                 load_in_4bit=False, lora_dir=None, merge_lora=False,
                 peft_revision=None, peft_subfolder=None,
                 save_merged_to=None):
        dtype = torch.float16 if fp16 else torch.bfloat16

        self.tok = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True
        )
        # attach tokenizer as encoder for token counting
        self.enc = self.tok

        with init_empty_weights():
            _tmp = AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=dtype, trust_remote_code=True
            )

        no_split = [
            "LlamaDecoderLayer",
            "Qwen2DecoderLayer",
            "QwenDecoderLayer",
            "QwenBlock",
        ]
        device_map = infer_auto_device_map(
            _tmp,
            max_memory={0: max_gpu_mem, "cpu": "48GiB"},
            no_split_module_classes=no_split,
        )
        del _tmp

        if load_in_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                quantization_config=bnb_config,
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

        # ---- 可选：挂载 LoRA 适配器（推理时使用）----
        if lora_dir is None:
            # 允许用环境变量不改命令即可切换
            lora_dir = os.getenv("LORA_ADAPTER") or os.getenv("PEFT_ADAPTER")
        if lora_dir:
            try:
                from peft import PeftModel
            except Exception as e:
                raise RuntimeError(
                    "LoRA requested but `peft` is not installed. "
                    "Please `pip install peft>=0.11`."
                ) from e
            print(f"[HFWrapper] attach LoRA adapter from {lora_dir}")
            # 直接把 LoRA 加到当前已加载好的基座（4bit 或全精都可）
            self.model = PeftModel.from_pretrained(
                self.model, lora_dir,
                revision=peft_revision, subfolder=peft_subfolder
            )
            # 如需导出整模，仅在非 4bit 时尝试 merge；默认不合并，仅推理即可
            if (not load_in_4bit) and bool(merge_lora):
                try:
                    self.model = self.model.merge_and_unload()
                    print("[HFWrapper] LoRA merged into base weights.")
                    if save_merged_to:
                        try:
                            os.makedirs(save_merged_to, exist_ok=True)
                            self.model.save_pretrained(save_merged_to)
                            self.tok.save_pretrained(save_merged_to)
                            print(f"[HFWrapper] merged model saved to: {save_merged_to}")
                        except Exception as e:
                            print(f"[HFWrapper][warn] save_merged_to failed: {e}")
                except Exception as e:
                    print("[HFWrapper][warn] merge failed; keep PEFT:", e)
        # 确保 KV‑cache 打开
        if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = True
        # 权重按 channels_last 格式，进一步减碎片
        if hasattr(self.model, "to") and hasattr(torch, "channels_last"):
            self.model.to(memory_format=torch.channels_last)

        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tok,
            max_new_tokens=256,
            do_sample=False,
            return_full_text=False,
        )

    def invoke(self, prompt, *, expect_json=False, json_object=None, **kw):
        # —— DEBUG 打印 prompt & 原始输出 —— #
        print(">>> [HFWrapper] prompt:", prompt.replace("\n", "\\n")[:200])
        # 本地模型无法像 OpenAI 那样强制 response_format，只能靠提示词约束
        if expect_json and (json_object is None or json_object is True):
            prompt = prompt.rstrip() + "\n\n(Respond in pure JSON only.)"
        out = self.pipe(
            prompt,
            use_cache=True,         # ✅ 重新打开
            **kw
        )[0]["generated_text"]
        print("<<< [HFWrapper] raw out:", out.replace("\n", "\\n")[:200])
        # —— end DEBUG —— #
        if hasattr(torch, "cuda"):
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
        return out.strip()


def get_llm(backend, **p):
    backends = {
        "openai": OpenAIWrapper,
        "hf_local": HFWrapper,
        "hf_chat": ChatHFWrapper,
    }
    return backends[backend](**p)
