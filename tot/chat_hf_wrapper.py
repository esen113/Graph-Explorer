# -*- coding: utf-8 -*-
# tot/chat_hf_wrapper.py
from __future__ import annotations

import os
import logging
from typing import Optional, Union, List, Dict

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
# 按需导入 peft；只有传了 lora_dir 才用到
try:
    from peft import PeftModel
except Exception:
    PeftModel = None

logger = logging.getLogger("tot.hf")


def _pick_dtype(user_dtype: str = "auto") -> torch.dtype:
    env = os.getenv("TOT_DTYPE", "").lower()
    val = (env or user_dtype or "auto").lower()
    if val in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if val in {"fp16", "float16"}:
        return torch.float16
    # auto
    cuda_mod = getattr(torch, "cuda", None)
    is_available = False
    if cuda_mod is not None:
        try:
            is_available = bool(cuda_mod.is_available())
        except Exception:
            is_available = False
    return torch.bfloat16 if is_available else torch.float16


def _auto_pick_attn_impl() -> str:
    """
    优先使用 FA2（若安装），否则退回 sdpa；允许 TOT_ATTN_IMPL 强制指定。
    """
    forced = os.getenv("TOT_ATTN_IMPL", "").strip()
    if forced:
        return forced
    try:
        import flash_attn  # noqa: F401
        return "flash_attention_2"
    except Exception:
        return "sdpa"


def _safe_load_model(model_path: str, **kw):
    """
    加载模型；若因 FA2 未安装报错，则自动回退到 sdpa 再试一次。
    """
    try:
        return AutoModelForCausalLM.from_pretrained(model_path, **kw)
    except Exception as e:
        msg = str(e).lower()
        wants_fa2 = (kw.get("attn_implementation") == "flash_attention_2")
        if wants_fa2 and ("flash_attn" in msg or "flashattention" in msg):
            logger.warning("FlashAttention-2 requested but unavailable; falling back to sdpa.")
            kw2 = dict(kw)
            kw2["attn_implementation"] = "sdpa"
            return AutoModelForCausalLM.from_pretrained(model_path, **kw2)
        raise


def _get_base_lm(m: torch.nn.Module) -> torch.nn.Module:
    """
    取得“底座 LM”：若是 TRL 的 ValueHead 包装，则为 m.pretrained_model；否则就是 m 本体。
    """
    return getattr(m, "pretrained_model", m)


class ChatHFWrapper:
    """
    Hugging Face 模型的对话包装（基于官方 chat_template）。
    关键改动：
      - 支持外部注入已构建的模型/分词器（含带价值头的策略：AutoModelForCausalLMWithValueHead）。
      - 生成永远调用“底座 LM”的 .generate()（避免误用 value head）。

    典型用法：
      # 训练/评测：已构建策略（带价值头）
      wrap = ChatHFWrapper(model=policy, tokenizer=tok)
      reply = wrap.invoke("你好")

      # 纯推理：内部自行加载
      wrap = ChatHFWrapper(model_path="meta-llama/Llama-3.1-8B-Instruct")
      reply = wrap.invoke("给个 JSON 示例", expect_json=True)
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        *,
        model: Optional[torch.nn.Module] = None,          # ★ 允许外部注入（可带价值头）
        tokenizer: Optional[AutoTokenizer] = None,        # ★ 允许外部注入
        dtype: str = "auto",
        device_map: str = "auto",
        max_new_tokens: int = 1000,
        load_in_4bit: bool = False,
        trust_remote_code: bool = True,
        lora_dir: Optional[str] = None,
        peft_subfolder: Optional[str] = None,
        peft_revision: Optional[str] = None,
        merge_lora: bool = False,
        save_merged_to: Optional[str] = None,
    ):
        # ---------- tokenizer ----------
        if tokenizer is not None:
            self.tok = tokenizer
        else:
            assert model_path, "Either `tokenizer` or `model_path` must be provided."
            self.tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        # 兼容其他组件可能访问的属性名
        self.tokenizer = self.tok
        self.enc = self.tok

        # 采样默认（可被 invoke 的 gen_kw 覆盖）
        self.do_sample = os.getenv("TOT_DO_SAMPLE", "0") == "1"
        self.temperature = float(os.getenv("TOT_TEMPERATURE", "0.7"))
        self.top_p = float(os.getenv("TOT_TOP_P", "0.95"))
        # Optional: toggle Qwen-style "thinking" in chat template if supported by tokenizer.
        # Priority: TOT_ENABLE_THINKING > QWEN_ENABLE_THINKING > default ON.
        thinking_env = os.getenv("TOT_ENABLE_THINKING")
        if thinking_env is None:
            thinking_env = os.getenv("QWEN_ENABLE_THINKING")
        if thinking_env is None:
            self.enable_thinking = True
        else:
            self.enable_thinking = str(thinking_env).strip().lower() in {"1", "true", "yes", "y", "on"}
        # Default generation length (override with env var if needed).
        # Priority: env TOT_MAX_NEW_TOKENS > ctor max_new_tokens.
        try:
            self.max_new_tokens = int(os.getenv("TOT_MAX_NEW_TOKENS", str(max_new_tokens)))
        except Exception:
            self.max_new_tokens = int(max_new_tokens)

        # 注意力实现（自动检测 FA2）
        self.attn_impl = _auto_pick_attn_impl()
        torch_dtype = _pick_dtype(dtype)
        common_kwargs = dict(trust_remote_code=trust_remote_code, device_map=device_map)

        # 只在 reflection 阶段用 eager（可选；需要有 model_path）
        self._eager_model = None
        self._eager_base = None
        if os.getenv("TOT_EAGER_REFLECTION", "0") == "1" and load_in_4bit:
            logger.warning("[hf_chat] TOT_EAGER_REFLECTION 在 4bit 下会额外占用显存，谨慎开启。")

        # ---------- model / base ----------
        if model is not None:
            # 复用外部模型（可能是带价值头的 TRL 包装器）
            self.model = model
        else:
            # 内部加载普通 CausalLM（推理场景）
            if load_in_4bit:
                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
                try:
                    self.model = _safe_load_model(
                        model_path, quantization_config=bnb_cfg,
                        attn_implementation=self.attn_impl, **common_kwargs
                    )
                except Exception:
                    self.model = _safe_load_model(
                        model_path, quantization_config=bnb_cfg,
                        attn_implementation="sdpa", **common_kwargs
                    )
            else:
                try:
                    self.model = _safe_load_model(
                        model_path, torch_dtype=torch_dtype,
                        low_cpu_mem_usage=True,
                        attn_implementation=self.attn_impl, **common_kwargs
                    )
                except Exception:
                    self.model = _safe_load_model(
                        model_path, torch_dtype=torch_dtype,
                        low_cpu_mem_usage=True,
                        attn_implementation="sdpa", **common_kwargs
                    )

        if os.getenv("TOT_EAGER_REFLECTION", "0") == "1":
            if model_path:
                eager_kwargs = dict(**common_kwargs)
                if load_in_4bit:
                    eager_kwargs["quantization_config"] = getattr(self.model, "quantization_config", None)
                else:
                    eager_kwargs["torch_dtype"] = torch_dtype
                    eager_kwargs["low_cpu_mem_usage"] = True
                try:
                    self._eager_model = AutoModelForCausalLM.from_pretrained(
                        model_path, attn_implementation="eager", **eager_kwargs
                    )
                    self._eager_base = _get_base_lm(self._eager_model)
                except Exception as e:
                    logger.warning("TOT_EAGER_REFLECTION eager model load failed: %s", e)
            else:
                logger.warning("TOT_EAGER_REFLECTION is on but `model_path` is None; skip eager model.")

        # ---- 新增：可选挂载 LoRA，并在非 4bit 下尝试合并 ----
        merged_ok = False
        if lora_dir:
            if PeftModel is None:
                raise RuntimeError("需要 LoRA，但未安装 peft；请 `pip install peft>=0.11`。")
            logger.warning(f"[hf_chat] attach LoRA: {lora_dir}" + (f"/{peft_subfolder}" if peft_subfolder else ""))
            self.model = PeftModel.from_pretrained(
                self.model, lora_dir,
                revision=peft_revision, subfolder=peft_subfolder
            )
            # TOT_EAGER_REFLECTION 打开且未合并时，也把 LoRA 挂到 eager 模型上，避免行为不一致
            if os.getenv("TOT_EAGER_REFLECTION", "0") == "1" and self._eager_model is not None:
                try:
                    self._eager_model = PeftModel.from_pretrained(
                        self._eager_model, lora_dir,
                        revision=peft_revision, subfolder=peft_subfolder
                    )
                    self._eager_base = _get_base_lm(self._eager_model)
                except Exception as e:
                    logger.warning("[hf_chat] attach LoRA to eager model failed: %s", e)
            if merge_lora:
                if load_in_4bit:
                    logger.warning("[hf_chat] 忽略 merge_lora：4bit 下无法合并。")
                else:
                    try:
                        self.model = self.model.merge_and_unload()
                        logger.warning("[hf_chat] LoRA merged into base weights.")
                        merged_ok = True
                        # 合并后 eager 备份没有必要，释放掉
                        self._eager_model = None
                        self._eager_base = None
                    except Exception as e:
                        logger.warning("[hf_chat] merge_lora 失败，保留 PEFT 形态：%s", e)

        # ★ 统一“底座 LM”（放在 LoRA/merge 之后）
        self.base = _get_base_lm(self.model)

        # KV cache / pad id 规范化
        try:
            if hasattr(self.base, "config") and hasattr(self.base.config, "use_cache"):
                self.base.config.use_cache = True
        except Exception:
            pass

        # 统一解析出一个合法的 int pad_id
        self.pad_id: int = self._resolve_pad_id(self.base)
        try:
            # 尽量把 pad 写回 generation_config
            self.base.generation_config.pad_token_id = self.pad_id
        except Exception:
            pass

        # channels_last（微优化）
        try:
            self.base.to(memory_format=torch.channels_last)
        except Exception:
            pass

        # (already set above; keep assignment for backward-compat if code path changes)
        self.max_new_tokens = int(self.max_new_tokens)

        # 可选：把合并后的整模落盘（只有在成功 merge 时才执行）
        if save_merged_to and merged_ok:
            try:
                import pathlib
                pathlib.Path(save_merged_to).mkdir(parents=True, exist_ok=True)
                self.base.save_pretrained(save_merged_to)
                try:
                    (tokenizer or self.tok).save_pretrained(save_merged_to)
                except Exception:
                    pass
                logger.warning("[hf_chat] merged model saved to: %s", save_merged_to)
            except Exception as e:
                logger.warning("[hf_chat] save_merged_to 失败：%s", e)
        logger.warning("[hf_chat] merge_lora=%s, merged_ok=%s, load_in_4bit=%s",
                       bool(merge_lora), bool(merged_ok), bool(load_in_4bit))

        attn_impl = getattr(getattr(self.base, "config", None), "_attn_implementation", None)
        torch_version = getattr(torch, "__version__", "0")
        cuda_version = getattr(getattr(torch, "version", None), "cuda", None)
        logger.warning(
            "LLM ready: attn=%s, dtype=%s, torch=%s cuda=%s, alloc_conf=%s, do_sample=%s, temp=%s, top_p=%s, pad_id=%s",
            attn_impl,
            str(getattr(self.base, "dtype", torch_dtype)),
            torch_version,
            cuda_version,
            os.getenv("PYTORCH_CUDA_ALLOC_CONF"),
            self.do_sample,
            self.temperature,
            self.top_p,
            self.pad_id,
        )

    # ---------- helpers ----------

    def _select_model(self, purpose: Optional[str]):
        """
        返回“用于本次生成”的模型对象（可能是 eager 版本），但最终都会被取底座。
        """
        if (
            os.getenv("TOT_EAGER_REFLECTION", "0") == "1"
            and (purpose or "").lower() in {"reflection", "reflect", "self_reflection"}
            and self._eager_model is not None
        ):
            return self._eager_model
        return self.model

    @staticmethod
    def _first_device_of_module(m: torch.nn.Module) -> torch.device:
        try:
            return next(m.parameters()).device
        except Exception:
            return torch.device("cpu")

    def _as_int_token_id(self, v: Union[int, List[int], tuple, None]) -> Optional[int]:
        if v is None:
            return None
        if isinstance(v, (list, tuple)):
            if not v:
                return None
            v = v[0]
        try:
            return int(v)
        except Exception:
            return None

    def _resolve_pad_id(self, mdl) -> int:
        """优先级：环境变量 TOT_PAD_ID -> gen_config.pad -> tokenizer.pad -> gen_config.eos（都转 int）"""
        env_pad = os.getenv("TOT_PAD_ID")
        if env_pad is not None:
            try:
                pad = int(env_pad)
                if pad >= 0:
                    return pad
            except Exception:
                pass

        gen_cfg = getattr(mdl, "generation_config", None)
        pad = self._as_int_token_id(getattr(gen_cfg, "pad_token_id", None))
        if pad is not None and pad >= 0:
            return pad

        tpad = self._as_int_token_id(getattr(self.tok, "pad_token_id", None))
        if tpad is not None and tpad >= 0:
            return tpad

        eos = self._as_int_token_id(getattr(gen_cfg, "eos_token_id", None))
        if eos is not None and eos >= 0:
            return eos
        # final fallback
        return 0

    def _model_ctx_len(self, mdl) -> int:
        cfg = getattr(mdl, "config", None)
        if cfg is None:
            return 16384
        return int(getattr(cfg, "max_position_embeddings", 16384))

    def _clip_input_ids(self, ids: torch.Tensor, mdl, guard_tokens: int) -> torch.Tensor:
        """
        在 token 级做滑窗软截断（默认 16k）：保留前 TOT_CLIP_HEAD + 末尾剩余，确保总长 ≤ 预算。
        - 预算 = min(TOT_CLIP_PROMPT_TOKENS, 模型ctx) - guard_tokens
        环境变量：
          * TOT_CLIP_PROMPT_TOKENS  (默认 16384)
          * TOT_CLIP_HEAD           (默认 2048；最多占预算一半)
          * TOT_GEN_GUARD_TOKENS    (默认 max_new_tokens + 64)
        """
        try:
            _, L = ids.shape
        except Exception:
            return ids

        budget_env = int(os.getenv("TOT_CLIP_PROMPT_TOKENS", "16384"))
        model_ctx = self._model_ctx_len(mdl)
        budget_total = max(1024, min(budget_env, model_ctx))
        max_prompt_tokens = max(512, budget_total - max(0, int(guard_tokens)))

        if L <= max_prompt_tokens:
            return ids  # 无需截断

        head_keep = max(0, int(os.getenv("TOT_CLIP_HEAD", "2048")))
        head_keep = min(head_keep, max_prompt_tokens // 2)
        tail_keep = max_prompt_tokens - head_keep

        head = ids[:, :head_keep] if head_keep > 0 else ids[:, :0]
        tail = ids[:, -tail_keep:] if tail_keep > 0 else ids[:, :0]
        clipped = torch.cat([head, tail], dim=-1)

        logger.warning(
            "Prompt clipped: %d -> %d tokens (head=%d, tail=%d, budget=%d, guard=%d, model_ctx=%d)",
            L, clipped.shape[-1], head_keep, tail_keep, budget_total, guard_tokens, model_ctx,
        )
        return clipped

    # ---------- core ----------

    def build_query_ids(
        self,
        messages: List[Dict[str, str]],
        device: Optional[torch.device] = None,
        *,
        add_generation_prompt: bool = True,
        clip_guard_tokens: Optional[int] = None,
    ) -> torch.Tensor:
        """
        仅做“官方 chat 模板 → token ids”（可选 head+tail 截断）。
        训练时建议使用它，再用 PPO/策略模型生成；推理也可直接用 invoke。
        """
        # 选择底座 LM 以获取设备/上下文
        base = self.base
        if device is None:
            try:
                device = getattr(base, "device", None) or self._first_device_of_module(base)
            except Exception:
                device = torch.device("cpu")

        # Some tokenizers (e.g., Qwen) support enable_thinking=... to toggle <think> blocks.
        # Keep a safe fallback for tokenizers that do not accept this kwarg.
        template_kw = dict(add_generation_prompt=add_generation_prompt)
        if getattr(self, "enable_thinking", None) is not None:
            template_kw["enable_thinking"] = bool(self.enable_thinking)

        try:
            try:
                ids = self.tok.apply_chat_template(
                    messages,
                    return_tensors="pt",
                    **template_kw,
                ).to(device)
            except TypeError as e:
                # Retry without enable_thinking for older tokenizers.
                if "enable_thinking" in str(e) and "enable_thinking" in template_kw:
                    template_kw.pop("enable_thinking", None)
                    ids = self.tok.apply_chat_template(
                        messages,
                        return_tensors="pt",
                        **template_kw,
                    ).to(device)
                else:
                    raise
        except TypeError:
            # Older apply_chat_template signatures: use tokenize=False path.
            try:
                text = self.tok.apply_chat_template(messages, tokenize=False, **template_kw)
            except TypeError as e:
                if "enable_thinking" in str(e) and "enable_thinking" in template_kw:
                    template_kw.pop("enable_thinking", None)
                    text = self.tok.apply_chat_template(messages, tokenize=False, **template_kw)
                else:
                    raise
            ids = self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)

        # 可选：滑窗软截断
        guard = int(os.getenv("TOT_GEN_GUARD_TOKENS",
                              str((clip_guard_tokens if clip_guard_tokens is not None else self.max_new_tokens) + 64)))
        ids = self._clip_input_ids(ids, base, guard_tokens=guard)
        return ids

    def invoke(
        self,
        prompt: str,
        purpose: Optional[str] = None,
        *,
        expect_json: bool = False,
        json_object: Optional[bool] = None,
        **gen_kw,
    ) -> str:
        """
        推理接口：走官方 chat 模板；生成**总用底座 LM**（避免 value head）。
        训练阶段不建议用本方法（请用 PPO/Trainer.generate）。
        """
        mdl = self._select_model(purpose)
        base = _get_base_lm(mdl)  # ★ 底座 LM

        # 设备
        device = getattr(base, "device", None) or self._first_device_of_module(base)

        # 构造对话 ids（只留一轮 user；有需要你可在外部传入 system/assistant 历史再用 build_query_ids）
        msgs = [{"role": "user", "content": prompt}]
        ids = self.build_query_ids(
            msgs, device=device, add_generation_prompt=True,
            clip_guard_tokens=int(gen_kw.get("max_new_tokens", self.max_new_tokens)) + 64
        )

        # 生成参数（默认不开采样，可由 env/调用方覆盖）
        gen = dict(
            max_new_tokens=self.max_new_tokens,
            pad_token_id=self.pad_id,
            use_cache=True,
        )
        do_sample_flag = bool(self.do_sample) or (os.getenv("TOT_DO_SAMPLE", "0") == "1")
        if do_sample_flag:
            gen.update(
                do_sample=True,
                temperature=float(self.temperature),
                top_p=float(self.top_p),
            )
        # 合并调用方参数
        gen.update(gen_kw)

        # 采样参数清洗
        t = gen.get("temperature", None)
        tp = gen.get("top_p", None)
        try:
            t = float(t) if t is not None else None
        except Exception:
            t = None
        try:
            tp = float(tp) if tp is not None else None
        except Exception:
            tp = None
        if not gen.get("do_sample", False):
            if (t is not None and t > 0.0) or (tp is not None and tp < 1.0):
                gen["do_sample"] = True
        if not gen.get("do_sample", False):
            if t is None or t <= 0.0:
                gen.pop("temperature", None)
            if tp is not None and tp < 1.0:
                gen.pop("top_p", None)
        else:
            if t is None or t <= 0.0:
                fallback_t = self.temperature if (self.temperature and self.temperature > 0) else 0.2
                gen["temperature"] = float(fallback_t)

        # 最后统一清洗 pad_token_id
        p = gen.get("pad_token_id", self.pad_id)
        p = self._as_int_token_id(p)
        gen["pad_token_id"] = p if p is not None else self.pad_id

        # attention mask
        try:
            attn_mask = torch.ones_like(ids, dtype=torch.long, device=ids.device)
        except Exception:
            pad_id = getattr(self, "pad_id", 0)
            try:
                attn_mask = (ids != pad_id).to(dtype=torch.long, device=getattr(ids, "device", None))
            except Exception:
                attn_mask = ids

        # 真正生成：★ 用底座 LM（与是否带 value head 无关）
        inf_ctx = getattr(torch, "inference_mode", None)
        from contextlib import nullcontext
        ctx = inf_ctx() if callable(inf_ctx) else nullcontext()
        with ctx:
            try:
                out = base.generate(input_ids=ids, attention_mask=attn_mask, **gen)
            except TypeError:
                out = base.generate(ids, attention_mask=attn_mask, **gen)

        reply = self.tok.decode(out[0][ids.shape[-1]:], skip_special_tokens=True).strip()

        if os.getenv("TOT_CUDA_GC_SINGLE", "0") == "1":
            try:
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
            except Exception:
                pass

        # 回收局部
        del ids, attn_mask, out
        return reply

