# -*- coding: utf-8 -*-

import os, sys, argparse, random, torch, json, logging
from datetime import datetime
from typing import List, Optional, Dict

import torch.nn as nn
from torch.utils.data import Dataset
from transformers import AutoTokenizer, BitsAndBytesConfig, DataCollatorWithPadding, GenerationConfig
from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer
from peft import LoraConfig

# 让 "python -m tot.scripts.train_ppo" 能 import 包
THIS = os.path.abspath(__file__)
REPO_ROOT = os.path.dirname(os.path.dirname(THIS))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tot.env.rl_env import TotEnv
# 用别名确保兼容不同分支的 llm_factory 实现
from tot.llm_factory import get_llm as get_llm_backend


# ---------------- 工具：日志、随机、CUDA GC ----------------
def setup_logging(outdir: str, level: str):
    os.makedirs(outdir, exist_ok=True)
    lv = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=lv,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(os.path.join(outdir, "train.log"), encoding="utf-8"),
        ],
    )
    logging.info("Log level = %s", level.upper())


def set_seed(seed: int):
    random.seed(seed)
    try:
        import numpy as np; np.random.seed(seed)
    except Exception:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def maybe_cuda_gc(tag: str = ""):
    try:
        import gc as _gc
        flag = os.getenv("TOT_CUDA_GC", "auto").lower()
        if flag in {"0", "false", "off", ""}:
            return
        if flag in {"1", "true", "on"}:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); _gc.collect()
            logging.info("[GC] force GC %s", tag); return
        if torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated()
            reserv = torch.cuda.memory_reserved()
            frag = reserv - alloc
            if frag > 6 * 1024**3 or (reserv > 0 and frag / reserv > 0.40):
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); _gc.collect()
                logging.info("[GC] auto GC %s | alloc=%.1fG reserved=%.1fG frag=%.1fG",
                             tag, alloc/1e9, reserv/1e9, frag/1e9)
    except Exception as e:
        logging.debug("[GC] skipped (%s)", e)


# ---------------- 小工具 ----------------
def _maybe_trunc(s: str, max_chars: Optional[int], mark: str = " …[truncated]") -> str:
    if not isinstance(s, str):
        s = "" if s is None else str(s)
    if not max_chars or max_chars <= 0:
        return s
    return s if len(s) <= max_chars else (s[:max_chars] + mark)

def _count_tokens_safe(llm, text: str) -> int:
    try:
        enc = getattr(getattr(llm, "enc", None), "encode", None)
        if callable(enc):
            return len(enc(text or ""))
    except Exception:
        pass
    try:
        return len((text or "").split())
    except Exception:
        return len(text or "")

def _one_line(s: str) -> str:
    try:
        return " ".join((s or "").split())
    except Exception:
        return str(s)

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


# ---------------- (Q)LoRA/权重加载 ----------------
def build_peft_config(args) -> LoraConfig | None:
    if args.peft == "none":
        return None
    targets = [x.strip() for x in (args.lora_target or "").split(",") if x.strip()]
    if not targets:
        targets = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
    peft_cfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        bias="none", target_modules=targets, task_type="CAUSAL_LM",
    )
    logging.info("[PEFT] enabled=%s r=%d alpha=%d dropout=%.3f targets=%s",
                 args.peft, args.lora_r, args.lora_alpha, args.lora_dropout, ",".join(targets))
    return peft_cfg


def build_policy_and_tokenizer(model_path: str, load_in_4bit: bool, load_in_8bit: bool,
                               torch_dtype: str, peft_cfg: LoraConfig | None,
                               gradient_checkpointing: bool, attn_impl: str):
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    dtype = dtype_map.get(torch_dtype, torch.float16)
    qconf = None
    if load_in_4bit:
        qconf = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    elif load_in_8bit:
        qconf = BitsAndBytesConfig(load_in_8bit=True)

    model_kwargs = dict(device_map="auto")
    if qconf is not None:
        model_kwargs["quantization_config"] = qconf
    else:
        model_kwargs["torch_dtype"] = dtype

    policy = AutoModelForCausalLMWithValueHead.from_pretrained(
        model_path, peft_config=peft_cfg, **model_kwargs
    )
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = policy.pretrained_model if hasattr(policy, "pretrained_model") else policy
    try:
        base.config.use_cache = False
        if attn_impl == "flash2":
            base.config._attn_implementation = "flash_attention_2"
        elif attn_impl == "sdpa":
            base.config._attn_implementation = "sdpa"
    except Exception:
        pass
    if gradient_checkpointing:
        try:
            base.gradient_checkpointing_enable()
            logging.info("[Model] gradient checkpointing enabled.")
        except Exception as e:
            logging.warning("enable gradient checkpointing failed: %s", e)
    logging.info("[Model] loaded: %s | 4bit=%s 8bit=%s dtype=%s peft=%s",
                 model_path, bool(load_in_4bit), bool(load_in_8bit), str(dtype), "yes" if peft_cfg else "no")
    return policy, tok, qconf


def rebind_env_llm_to_policy(env: TotEnv, policy, tok):
    """让 env.agent.llm（hf_chat 包装器）共享 PPO 策略权重/分词器。"""
    llm = getattr(env.agent, "llm", None)
    if llm is None or not hasattr(llm, "invoke"):
        raise RuntimeError("env.agent.llm 不存在或不兼容。请确认 --llm_backend=hf_chat。")
    base = policy.pretrained_model if hasattr(policy, "pretrained_model") else policy
    if hasattr(llm, "model"):     llm.model = base
    if hasattr(llm, "tokenizer"): llm.tokenizer = tok
    if hasattr(llm, "tok"):       llm.tok = tok
    if hasattr(llm, "enc"):       llm.enc = tok
    if hasattr(llm, "temperature"): llm.temperature = 0.0
    logging.info("[Env] llm bound to policy: model=%s tok=%s", type(base).__name__, type(tok).__name__)


# ---------------- TRL 0.21 兼容层 ----------------
class _TinyRolloutDataset(Dataset):
    """最小占位数据集：满足 TRL 0.21 的签名需求，不参与真实训练。"""
    def __init__(self, tok, n=8):
        self.tok = tok
        self.n = n
        self._sample = tok("hello", return_tensors="pt")
    def __len__(self): return self.n
    def __getitem__(self, idx):
        return {
            "input_ids": self._sample["input_ids"][0],
            "attention_mask": self._sample["attention_mask"][0]
        }

class _PadCollator(DataCollatorWithPadding):
    pass

class _DummyRewardModel(nn.Module):
    """占位 RM：返回全 0；真实奖励仍由环境给出并传入 ppo.step。"""
    def __init__(self): super().__init__(); self.dummy = nn.Parameter(torch.zeros(1))
    def forward(self, *args, **kwargs):
        input_ids = kwargs.get("input_ids", None)
        bsz = (input_ids.shape[0] if input_ids is not None
               else (args[0].shape[0] if len(args)>0 and hasattr(args[0],"shape") else 1))
        return torch.zeros(bsz, device=self.dummy.device, dtype=torch.float32)

class _ValueModelWrapper(nn.Module):
    """
    让 value_model 看起来像一个 HuggingFace PreTrainedModel：
    - base_model_prefix = "model"
    - self.model 指向外部 backbone（冻结）
    - self.config 同步 backbone.config
    - 仅训练 v_head
    """
    base_model_prefix = "model"

    def __init__(self, policy):
        super().__init__()
        pm = policy.pretrained_model if hasattr(policy, "pretrained_model") else policy
        self.model = pm                              # 供 TRL 用于 getattr(value_model, value_model.base_model_prefix)
        self.config = getattr(pm, "config", None)    # 兼容性：有些地方会访问 .config
        hidden = int(getattr(self.config, "hidden_size", getattr(self.config, "hidden_dim", 4096)))
        # 冻结骨干，只训练 v_head
        for p in self.model.parameters():
            p.requires_grad = False
        self.v_head = nn.Linear(hidden, 1, bias=False)

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        values = self.v_head(out.last_hidden_state).squeeze(-1)  # (B, T)
        return values

    # 一些 HF 接口的薄封装，防止下游偶尔取用
    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, new_emb):
        return self.model.set_input_embeddings(new_emb)


def _ppo_generate(ppo, input_ids, **gen_kwargs):
    g = getattr(ppo, "generate", None)
    if callable(g): return g(input_ids, **gen_kwargs)
    base = ppo.model.pretrained_model if hasattr(ppo.model, "pretrained_model") else ppo.model
    return base.generate(input_ids=input_ids, **gen_kwargs)

def _ppo_step(ppo, queries, responses, rewards):
    try:
        return ppo.step(queries, responses, rewards)
    except TypeError:
        return ppo.step(query_tensors=queries, response_tensors=responses, rewards=rewards)


# ---------------- generation_config 兼容补丁 ----------------
def _ensure_generation_config_on_wrapper(wrapper_model, tok):
    """
    给 TRL 的 AutoModelForCausalLMWithValueHead 补上 .generation_config，
    指向其底层 pretrained_model 的 generation_config；若没有则基于 config 构造。
    """
    base = wrapper_model.pretrained_model if hasattr(wrapper_model, "pretrained_model") else wrapper_model
    gen_cfg = getattr(wrapper_model, "generation_config", None)
    if gen_cfg is None:
        gen_cfg = getattr(base, "generation_config", None)
    if gen_cfg is None and hasattr(base, "config"):
        try:
            gen_cfg = GenerationConfig.from_model_config(base.config)
        except Exception:
            gen_cfg = GenerationConfig()
    # 最后兜底补齐 eos/pad
    if tok is not None:
        if getattr(gen_cfg, "eos_token_id", None) is None and tok.eos_token_id is not None:
            gen_cfg.eos_token_id = tok.eos_token_id
        if getattr(gen_cfg, "pad_token_id", None) is None and tok.pad_token_id is not None:
            gen_cfg.pad_token_id = tok.pad_token_id
    wrapper_model.generation_config = gen_cfg


# ---------------- QA 文件加载 ----------------
def load_qa_file(path: str) -> List[Dict[str, str]]:
    if not path: return []
    if not os.path.isfile(path): raise FileNotFoundError(f"--qa-file not found: {path}")
    with open(path, "r", encoding="utf-8") as f: raw = f.read().strip()
    out: List[Dict[str, str]] = []
    try:
        if raw.startswith("["):
            for it in json.loads(raw):
                q = (it or {}).get("question",""); a = (it or {}).get("answer","")
                if q: out.append({"question": q, "answer": a})
            return out
    except Exception: pass
    for line in raw.splitlines():
        line = line.strip()
        if not line: continue
        try:
            it = json.loads(line); q = (it or {}).get("question",""); a = (it or {}).get("answer","")
            if q: out.append({"question": q, "answer": a})
        except Exception: continue
    return out


# ---------------- 主程序 ----------------
def main():
    ap = argparse.ArgumentParser("PPO training with TotEnv (TRL 0.21 兼容)")
    # —— 与 run.sh 风格一致：位置参数 dataset + 输出目录 ——
    ap.add_argument("dataset", help="数据集名（tot/data/<dataset>/ 下应有 graph.json、data.json|jsonl）")
    ap.add_argument("outdir",  help="输出目录（保存 checkpoint/日志）")
    # —— llm_factory 风格参数 ——
    ap.add_argument("--llm_backend", "--llm-backend", default="hf_chat", choices=["hf_chat","hf_local","openai"])
    ap.add_argument("--model_path", "--model-path", "--model", required=True)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max_steps", "--max-steps", type=int, default=None)
    # —— 精度/量化 ——
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--load-in-8bit", action="store_true")
    ap.add_argument("--torch-dtype", default="float16", choices=["float16","bfloat16","float32"])
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--attn-impl", default="auto", choices=["auto","flash2","sdpa"])
    # —— 环境与奖励 ——
    ap.add_argument("--use-planner", action="store_true")
    ap.add_argument("--stage-reward", type=float, default=0.0)
    ap.add_argument("--eval-mode", choices=["exact","gpt4"], default="exact")
    # —— PEFT/LoRA ——
    ap.add_argument("--peft", default="none", choices=["none","lora","qlora"])
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lora-target", type=str, default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    # —— PPO 超参 ——
    ap.add_argument("--max-episodes", type=int, default=200)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--ppo-epochs", type=int, default=1)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    # —— 反思阶段生成长度（往往长于纯 JSON） ——
    ap.add_argument("--max-new-tokens-reflection", type=int, default=None,
                    help="缺省=2×--max-new-tokens（且至少 96）")
    # —— 失败 shaping（轻微负奖励，可设 0 关闭） ——
    ap.add_argument("--fail-penalty", type=float, default=0.02,
                    help="当 info.last_err_code 存在且未 done 时，额外施加的负奖励幅度；设为 0 可关闭")
    # —— 调试/日志 —— 
    ap.add_argument("--loglevel", default="INFO")
    ap.add_argument("--debug-save", action="store_true")
    ap.add_argument("--prompt-max-chars", type=int, default=1200)
    ap.add_argument("--dump-prompts-full", action="store_true")
    ap.add_argument("--print-every-step", action="store_true")
    # —— 小训练集补丁 —— 
    ap.add_argument("--qa-file", type=str, default=None)
    ap.add_argument("--qa-mode", type=str, default="sequence", choices=["sequence","random"])
    # —— 训练轨迹 pretty 输出 —— 
    ap.add_argument("--save-train-traj", action="store_true")
    args = ap.parse_args()

    if args.llm_backend != "hf_chat":
        raise SystemExit("当前训练脚本仅支持 --llm_backend=hf_chat（本地可训练模型）。")

    set_seed(args.seed)
    setup_logging(args.outdir, args.loglevel)
    os.makedirs(args.outdir, exist_ok=True)

    # I/O：debug JSONL
    steps_fp = open(os.path.join(args.outdir, "train_steps.jsonl"), "a", encoding="utf-8") if args.debug_save else None
    epis_fp  = open(os.path.join(args.outdir, "train_episodes.jsonl"), "a", encoding="utf-8") if args.debug_save else None

    # 环境变量里的裁剪提示预算（如有）
    clip_ctx = os.environ.get("TOT_CLIP_PROMPT_TOKENS")
    clip_head = os.environ.get("TOT_CLIP_HEAD")
    logging.info("[PromptClip] TOKENS=%s HEAD=%s", clip_ctx, clip_head)

    # LoRA/QLoRA 处理：qlora 自动开启 4bit
    if args.peft == "qlora" and not args.load_in_4bit:
        logging.info("[PEFT] qlora -> auto enable 4bit quantization.")
        args.load_in_4bit = True
    peft_cfg = build_peft_config(args)

    # 1) 策略模型 & 分词器
    policy, tok, qconf = build_policy_and_tokenizer(
        model_path=args.model_path,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
        torch_dtype=args.torch_dtype,
        peft_cfg=peft_cfg,
        gradient_checkpointing=args.gradient_checkpointing,
        attn_impl=args.attn_impl,
    )

    # 2) PPO 配置（先默认构造，再按存在字段赋值，兼容 TRL 0.21 的 __init__）
    ppo_cfg = PPOConfig()
    desired = {
        "learning_rate": args.lr,
        "batch_size": 1,
        "mini_batch_size": 1,
        "forward_batch_size": 1,     # 某些小版本用这个
        "ppo_epochs": args.ppo_epochs,
        "num_ppo_epochs": args.ppo_epochs,  # 另一些小版本用这个
        "adap_kl_ctrl": True,
        "init_kl_coef": 0.02,
    }
    supported = []
    for k, v in desired.items():
        if hasattr(ppo_cfg, k):
            try:
                setattr(ppo_cfg, k, v); supported.append(k)
            except Exception:
                pass
    # 如果 TRL 读取 stop_token_id，则给它一个默认（通常设成 eos）
    try:
        if getattr(ppo_cfg, "stop_token_id", None) is None and tok.eos_token_id is not None:
            setattr(ppo_cfg, "stop_token_id", tok.eos_token_id)
    except Exception:
        pass
    logging.info("[PPOConfig] set fields: %s",
                 ", ".join(f"{k}={getattr(ppo_cfg,k)}" for k in supported) or "none")

    # 3) 参考模型（KL 约束）
    ref = AutoModelForCausalLMWithValueHead.from_pretrained(
        args.model_path,
        device_map="auto",
        torch_dtype=(policy.pretrained_model.dtype if hasattr(policy, "pretrained_model") else torch.float16)
                    if qconf is None else None,
        quantization_config=(qconf if qconf is not None
                             else getattr(policy.pretrained_model, "quantization_config", None)),
    )
    ref_base = ref.pretrained_model if hasattr(ref, "pretrained_model") else ref
    logging.info("[REF] dtype=%s quant=%s",
                 getattr(ref_base, "dtype", None),
                 "4/8bit" if qconf is not None else "fp")

    # 3.5) **关键补丁**：给 policy/ref 包装器补上 generation_config，避免 PPOTrainer 报错
    _ensure_generation_config_on_wrapper(policy, tok)
    _ensure_generation_config_on_wrapper(ref, tok)

    # 4) TRL 0.21 需要的占位对象
    train_ds  = _TinyRolloutDataset(tok, n=8)
    collator  = _PadCollator(tokenizer=tok, padding=True, return_tensors="pt")
    device    = next(policy.parameters()).device
    reward_m  = _DummyRewardModel().to(device)
    value_m   = _ValueModelWrapper(policy).to(device)
    # 冻结 policy 自带的 v_head（只训练 value_model 的 v_head）
    try:
        for p in policy.v_head.parameters():
            p.requires_grad_(False)
    except Exception:
        pass

    # 5) 初始化 PPOTrainer（TRL 0.21 固定签名）
    ppo = PPOTrainer(
        args=ppo_cfg,
        processing_class=tok,
        model=policy,
        ref_model=ref,
        reward_model=reward_m,
        train_dataset=train_ds,
        value_model=value_m,
        data_collator=collator,
    )
    logging.info("[PPO] ready (TRL=%s).", getattr(__import__("trl"), "__version__", "?"))

    # 6) 构建环境 & 绑定权重
    llm = get_llm_backend(args.llm_backend, model_path=args.model_path)
    env = TotEnv(
        dataset_name=args.dataset,
        llm=llm,
        eval_mode=args.eval_mode,
        stage_reward=args.stage_reward,
        use_planner=args.use_planner,
    )
    rebind_env_llm_to_policy(env, policy, tok)
    logging.info("[Env] dataset=%s stage_reward=%.3f planner=%s", args.dataset, args.stage_reward, args.use_planner)

    # 反思阶段最大生成长度：缺省 = 2×action，且至少 96
    max_new_ref = (args.max_new_tokens_reflection
                   if args.max_new_tokens_reflection is not None
                   else max(96, args.max_new_tokens * 2))

    # 7) 训练主循环（奖励/阶段逻辑保持不变）
    traj_dir = os.path.join(args.outdir, "train_traj")
    for ep in range(1, args.max_episodes + 1):
        if qa_list := (load_qa_file(args.qa_file) if args.qa_file else []):
            i = (ep - 1) % len(qa_list) if args.qa_mode == "sequence" else random.randint(0, len(qa_list) - 1)
            q = qa_list[i]["question"]; gt = qa_list[i].get("answer", "")
            obs, _, done, info0 = env.reset(question=q, answer=gt)
            logging.info("[Episode %d] start. (qa-file) idx=%d question=%s", ep, i, _one_line(q)[:160])
        else:
            obs, _, done, info0 = env.reset()
            logging.info("[Episode %d] start. init_stage=%s", ep, info0.get("stage_index", None))

        phase = info0.get("phase", "action")
        stage_prev = info0.get("stage_index", None)
        total_r, step = 0.0, 0

        traj_fp = None
        if args.save_train_traj:
            ensure_dir(traj_dir)
            traj_fp = open(os.path.join(traj_dir, f"ep{ep}_pretty.txt"), "w", encoding="utf-8")

        while not done:
            step += 1
            if args.max_steps and step > args.max_steps:
                break

            # 用 chat 模板构造输入（env._prompt 已含系统指令；此处仅作单轮 user 包装）
            msgs = [{"role": "user", "content": obs}]
            prompt_tensor = tok.apply_chat_template(
                msgs, add_generation_prompt=True, return_tensors="pt"
            ).to(ppo.accelerator.device)

            # 记录 input prompt
            prompt_in = obs or ""
            prompt_in_len = len(prompt_in)
            prompt_in_tok = _count_tokens_safe(env.agent.llm, prompt_in)
            prompt_log_text = (prompt_in if args.dump_prompts_full
                               else _maybe_trunc(prompt_in, args.prompt_max_chars))

            # 生成
            gen = _ppo_generate(
                ppo,
                prompt_tensor,
                max_new_tokens=(args.max_new_tokens if phase == "action" else max_new_ref),
                do_sample=True,
                temperature=args.temperature,
                pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
            )
            new_tokens = gen[0, prompt_tensor.shape[1]:]
            raw_text = tok.decode(new_tokens, skip_special_tokens=True).strip()

            # 与环境交互（奖励仍完全来自环境）
            action_payload = raw_text
            nxt, r, done, info = env.step(action_payload)

            # 失败 shaping（保持原逻辑）
            step_reward = float(r)
            if (not done) and info.get("last_err_code") and args.fail_penalty > 0:
                step_reward -= float(args.fail_penalty)
            total_r += step_reward

            # PPO 单步更新
            _ppo_step(
                ppo,
                [prompt_tensor[0]],
                [new_tokens],
                [torch.tensor(step_reward, device=new_tokens.device, dtype=torch.float32)],
            )

            # 训练侧逐步记录
            if args.debug_save and steps_fp:
                rec = {
                    "episode": ep, "step": step,
                    "phase_before": phase, "phase_after": info.get("phase"),
                    "stage_index": info.get("stage_index"), "stage_count": info.get("stage_count"),
                    "stage_hint": info.get("stage_hint"), "branch_idx": info.get("branch_idx"),
                    "branches": info.get("branches"), "last_err_code": info.get("last_err_code"),
                    "prompt_in": prompt_log_text, "prompt_in_len": prompt_in_len, "prompt_in_tok": prompt_in_tok,
                    "prompt_truncated": (not args.dump_prompts_full and prompt_in_len > (args.prompt_max_chars or 0)),
                    "action_text": action_payload, "reward": float(step_reward), "done": bool(done),
                }
                steps_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")

            # 控制台 pretty（可选）
            if args.print_every_step:
                logging.info("[EP=%d STEP=%d] REWARD=%.6f DONE=%s | PHASE %s->%s | STAGE %s->%s | ERR=%s",
                             ep, step, step_reward, bool(done), phase, info.get("phase"),
                             stage_prev, info.get("stage_index"), info.get("last_err_code"))
                logging.info("PROMPT: %s", prompt_log_text[:2000])
                logging.info("ACTION: %s", _one_line(action_payload)[:1000])

            # pretty 轨迹文件
            if traj_fp is not None:
                nxt_log_text = (nxt if args.dump_prompts_full else _maybe_trunc(nxt or "", args.prompt_max_chars))
                hdr = (f"### t={step} | reward={step_reward:.6f} | done={bool(done)} "
                       f"| phase={phase}->{info.get('phase')} | stage={stage_prev}->{info.get('stage_index')} "
                       f"| err={info.get('last_err_code')}")
                traj_fp.write(hdr + "\n")
                traj_fp.write("STATE:\n"); traj_fp.write(prompt_log_text + ("" if prompt_log_text.endswith("\n") else "\n"))
                traj_fp.write("ACTION: " + _one_line(action_payload) + "\n")
                traj_fp.write("NEXT_STATE: " + _one_line(nxt_log_text) + "\n")
                traj_fp.write("-" * 80 + "\n")

            # 下一轮
            obs = nxt
            stage_prev = info.get("stage_index", stage_prev)
            phase = info.get("phase", phase) or phase

        logging.info("[Episode %d] total_reward=%.3f finished=%s", ep, total_r, done)
        if args.debug_save and epis_fp:
            epis_fp.write(json.dumps({"episode": ep, "total_reward": float(total_r), "finished": bool(done)},
                                     ensure_ascii=False) + "\n")

        if traj_fp is not None:
            traj_fp.close()

        if ep % args.save_every == 0:
            ckpt = os.path.join(args.outdir, f"ppo_ep{ep}")
            ensure_dir(ckpt)
            ppo.save_pretrained(ckpt)
            logging.info("[SAVE] checkpoint -> %s", ckpt)
        maybe_cuda_gc(tag=f"[ep={ep}]")

    final_dir = os.path.join(args.outdir, f"ppo_final_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    ensure_dir(final_dir)
    ppo.save_pretrained(final_dir)
    logging.info("[DONE] saved to: %s", final_dir)
    # 关闭文件句柄
    try:
        if steps_fp: steps_fp.close()
        if epis_fp:  epis_fp.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
