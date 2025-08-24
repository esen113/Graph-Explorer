# tot/chat_hf_wrapper.py
from __future__ import annotations

import os
import logging
from typing import Optional, Union

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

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


class ChatHFWrapper:
    """Hugging Face 模型的对话版 Wrapper（基于 chat_template），内置【可配置滑窗软截断，默认 16k】与 FA2 自动选择。"""

    def __init__(
        self,
        model_path: str,
        dtype: str = "auto",
        device_map: str = "auto",
        max_new_tokens: int = 256,
        load_in_4bit: bool = False,
    ):
        # tokenizer
        self.tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        # 兼容其他组件可能访问的属性名
        self.tokenizer = self.tok
        self.enc = self.tok

        # 采样控制（默认不开，自动逻辑见 invoke）
        self.do_sample = os.getenv("TOT_DO_SAMPLE", "0") == "1"
        self.temperature = float(os.getenv("TOT_TEMPERATURE", "0.7"))
        self.top_p = float(os.getenv("TOT_TOP_P", "0.95"))

        # 注意力实现（自动检测 FA2）
        self.attn_impl = _auto_pick_attn_impl()
        torch_dtype = _pick_dtype(dtype)

        common_kwargs = dict(trust_remote_code=True, device_map=device_map)

        if load_in_4bit:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            try:
                self.model = _safe_load_model(
                    model_path,
                    quantization_config=bnb_cfg,
                    attn_implementation=self.attn_impl,
                    **common_kwargs,
                )
            except Exception:
                # 4bit 兜底
                self.model = _safe_load_model(
                    model_path,
                    quantization_config=bnb_cfg,
                    attn_implementation="sdpa",
                    **common_kwargs,
                )
        else:
            try:
                self.model = _safe_load_model(
                    model_path,
                    torch_dtype=torch_dtype,
                    low_cpu_mem_usage=True,
                    attn_implementation=self.attn_impl,
                    **common_kwargs,
                )
            except Exception:
                # 非 4bit 兜底
                self.model = _safe_load_model(
                    model_path,
                    torch_dtype=torch_dtype,
                    low_cpu_mem_usage=True,
                    attn_implementation="sdpa",
                    **common_kwargs,
                )

        # 只在 reflection 阶段用 eager（可选）
        self._eager_model = None
        if os.getenv("TOT_EAGER_REFLECTION", "0") == "1" and self.attn_impl != "eager":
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
            except Exception as e:
                logger.warning("TOT_EAGER_REFLECTION eager model load failed: %s", e)

        # KV cache / pad id 规范化
        try:
            if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
                self.model.config.use_cache = True
        except Exception:
            pass

        # 统一解析出一个合法的 int pad_id
        self.pad_id: int = self._resolve_pad_id(self.model)
        try:
            self.model.generation_config.pad_token_id = self.pad_id
        except Exception:
            pass

        # channels_last（对 transformer 影响不大，但不伤身）
        try:
            self.model.to(memory_format=torch.channels_last)
        except Exception:
            pass

        self.max_new_tokens = max_new_tokens

        attn_impl = getattr(getattr(self.model, "config", None), "_attn_implementation", None)
        torch_version = getattr(torch, "__version__", "0")
        cuda_version = getattr(getattr(torch, "version", None), "cuda", None)
        logger.warning(
            "LLM ready: attn=%s, dtype=%s, torch=%s cuda=%s, alloc_conf=%s, do_sample=%s, temp=%s, top_p=%s, pad_id=%s",
            attn_impl,
            str(getattr(self.model, "dtype", torch_dtype)),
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
        if (
            os.getenv("TOT_EAGER_REFLECTION", "0") == "1"
            and (purpose or "").lower() in {"reflection", "reflect", "self_reflection"}
            and self._eager_model is not None
        ):
            return self._eager_model
        return self.model

    def _as_int_token_id(self, v: Union[int, list, tuple, None]) -> Optional[int]:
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
        在 'ids' 层面做滑窗软截断（默认 16k）：保留前 TOT_CLIP_HEAD + 末尾剩余，确保总长 ≤ 预算。
        - 预算 = min(TOT_CLIP_PROMPT_TOKENS, 模型ctx) - guard_tokens
        环境变量：
          * TOT_CLIP_PROMPT_TOKENS  (默认 16384)
          * TOT_CLIP_HEAD           (默认 2048；最多占预算一半)
          * TOT_GEN_GUARD_TOKENS    (默认 max_new_tokens + 64)
        """
        try:
            B, L = ids.shape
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

    def invoke(
        self,
        prompt: str,
        purpose: Optional[str] = None,
        *,
        expect_json: bool = False,
        json_object: Optional[bool] = None,
        **gen_kw,
    ) -> str:
        if expect_json and (json_object is None or json_object is True):
            # 本地 chat 模型同样依赖提示词约束纯 JSON 输出
            prompt = prompt.rstrip() + "\n\n(Respond in pure JSON only.)"

        mdl = self._select_model(purpose)

        msgs = [{"role": "user", "content": prompt}]
        # 用 chat_template 获取 ids，并与所选模型对齐到同一 device
        ids = self.tok.apply_chat_template(
            msgs, add_generation_prompt=True, return_tensors="pt"
        ).to(mdl.device)

        # 生成参数（默认不开采样）
        gen = dict(
            max_new_tokens=self.max_new_tokens,
            pad_token_id=self.pad_id,
            use_cache=True,
        )

        # 允许 run.py/外部覆盖 self.do_sample/temperature/top_p
        do_sample_flag = bool(self.do_sample) or (os.getenv("TOT_DO_SAMPLE", "0") == "1")
        if do_sample_flag:
            gen.update(
                do_sample=True,
                temperature=float(self.temperature),
                top_p=float(self.top_p),
            )

        # 合并调用方传入的生成参数（GraphAgent 会把 CLI 的 temperature 传进来）
        gen.update(gen_kw)

        # ---- 采样参数清洗：兼容 transformers 要求 temperature > 0 ----
        # 读取 t / tp 为浮点或 None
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

        # ⭐ 自动开启采样：只要显式给了 t>0 或 tp<1
        if not gen.get("do_sample", False):
            if (t is not None and t > 0.0) or (tp is not None and tp < 1.0):
                gen["do_sample"] = True

        # 不采样时，移除 temperature 与 top_p（避免 HF 仍注入 logits processors）
        if not gen.get("do_sample", False):
            if t is None or t <= 0.0:
                gen.pop("temperature", None)
            if tp is not None and tp < 1.0:
                gen.pop("top_p", None)
        else:
            # 采样但 t<=0 的话给一个正的回退温度（用 wrapper 的默认或 0.2）
            if t is None or t <= 0.0:
                fallback_t = self.temperature if (self.temperature and self.temperature > 0) else 0.2
                gen["temperature"] = float(fallback_t)

        # -------------------------------------------------------------

        # 最后统一清洗 pad_token_id，确保是 int
        p = gen.get("pad_token_id", self.pad_id)
        p = self._as_int_token_id(p)
        gen["pad_token_id"] = p if p is not None else self.pad_id

        # ===== 滑窗软截断（head+tail, 默认 16k）=====
        guard_tokens = int(os.getenv(
            "TOT_GEN_GUARD_TOKENS",
            str(int(gen.get("max_new_tokens", self.max_new_tokens)) + 64)
        ))
        pre_L = ids.shape[-1]
        ids = self._clip_input_ids(ids, mdl, guard_tokens)
        post_L = ids.shape[-1]

        logger.debug(
            "[LLM] phase=%s prompt_tokens=%s%s",
            purpose or "-", post_L, "" if post_L == pre_L else f" (clipped from {pre_L})"
        )
        logger.debug(
            "[LLM.gen] do_sample=%s temp=%s top_p=%s max_new_tokens=%s",
            gen.get("do_sample"), gen.get("temperature"),
            gen.get("top_p"), gen.get("max_new_tokens")
        )

        # 重新创建 mask（因 ids 可能被截断）
        try:
            attn_mask = torch.ones_like(ids, dtype=torch.long, device=ids.device)
        except Exception:
            pad_id = getattr(self, "pad_id", 0)
            try:
                attn_mask = (ids != pad_id).to(
                    dtype=torch.long, device=getattr(ids, "device", None)
                )
            except Exception:
                attn_mask = ids

        inf_ctx = getattr(torch, "inference_mode", None)
        from contextlib import nullcontext
        ctx = inf_ctx() if callable(inf_ctx) else nullcontext()
        with ctx:
            try:
                out = mdl.generate(input_ids=ids, attention_mask=attn_mask, **gen)
            except TypeError:
                out = mdl.generate(ids, attention_mask=attn_mask, **gen)

        reply = self.tok.decode(out[0][ids.shape[-1]:], skip_special_tokens=True).strip()

        # 可选：每次生成后轻清理（默认关）
        if os.getenv("TOT_CUDA_GC_SINGLE", "0") == "1":
            try:
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
            except Exception:
                pass

        # 显式释放局部对象
        del ids, attn_mask, out
        return reply


