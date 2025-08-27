# -*- coding: utf-8 -*-
"""
eval_rl_env.py — 统一评测脚本（本地模型 & API 都支持），对比 GraphAgent.run 与 RL 环境 TotEnv。

一行用法示例：
  # 1) 用 llm_factory 的本地预设（如 llama31）
  python -m tot.scripts.eval_rl_env \
    --dataset goodreads \
    --llm-preset llama31 \
    --stage-reward 0.25 \
    --n 100 \
    --use-planner \
    --seed 42

  # 2) 用 OpenAI 兼容 API
  python -m tot.scripts.eval_rl_env \
    --dataset goodreads \
    --api-base https://api.openai.com/v1 \
    --api-key  $OPENAI_API_KEY \
    --model    gpt-4o \
    --stage-reward 0.25 \
    --n 100 --use-planner --seed 42

  # 3) 用你贴的 backend 包装器（openai / hf_local / hf_chat）
  python -m tot.scripts.eval_rl_env \
    --dataset goodreads \
    --backend hf_chat \
    --model-path /path/to/Llama-3.1-8B-Instruct \
    --stage-reward 0.25 \
    --n 50

  # 4) 扫描所有数据集（满足 graph.json + data.json/JSONL 即认为是数据集）
  python -m tot.scripts.eval_rl_env --dataset all --llm-preset llama31 --stage-reward 0.25

说明：
- 对齐最新版 TotEnv：支持 external_thought（把 Thought 相位也交给 policy）与“Thought 奖励镜像”。
- 本脚本不引入新逻辑，只识别三种相位 thought/action/reflection 来决定是否解析 JSON，
  并把 env.info 中的 last_action_reward / mirrored_reward_for_last_thought 记录到日志/轨迹。
"""

import os
import sys
import json
import time
import glob
import math
import random
import argparse
from datetime import datetime
from typing import Any, Dict, List, Optional

# 让 "python -m tot.scripts.eval_rl_env" 能 import 包
THIS_FILE = os.path.abspath(__file__)
REPO_ROOT = os.path.dirname(os.path.dirname(THIS_FILE))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# ===== 你的核心模块（不改动） =====
from tot.env.rl_env import TotEnv
from tot.agent.GraphAgent import GraphAgent
from tot.planner.plan_driver_strong import plan_strong_for_question, inject_boot_log, _dlog

# ---------- 轻量 API 客户端（仅当选择 API 时使用） ----------
import requests

class _SimpleEncoder:
    def encode(self, text: str):
        return (text or "").split()

class SimpleChatLLM:
    """OpenAI 兼容 /chat/completions：提供 invoke() 与 enc.encode() 即可满足 GraphAgent。"""
    def __init__(self, api_base: str, api_key: str, model: str, max_len: int = 128_000, timeout: int = 120):
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.max_len = max_len
        self.timeout = timeout
        self.enc = _SimpleEncoder()
        self._headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def invoke(
        self,
        prompt: str,
        temperature: float = 0.0,
        expect_json: bool = False,
        json_object: Optional[bool] = None,
    ):
        url = f"{self.api_base}/chat/completions"
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": float(temperature),
            "max_tokens": 768,
        }
        if expect_json and (json_object is None or json_object is True):
            body["response_format"] = {"type": "json_object"}
        r = requests.post(url, headers=self._headers, json=body, timeout=self.timeout)
        if r.status_code != 200:
            raise RuntimeError(f"API {r.status_code}: {r.text[:500]}")
        data = r.json()
        msg = data["choices"][0]["message"]
        content = msg.get("content")
        if content is None and "parsed" in msg:
            content = json.dumps(msg["parsed"], ensure_ascii=False)
        if content is None:
            raise RuntimeError(f"Empty content: {data}")
        return content.strip()

# ---------- 通用工具 ----------
def set_global_seed(seed: int):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass

def discover_datasets(data_root: str) -> List[str]:
    out = []
    for d in sorted(os.listdir(data_root)):
        p = os.path.join(data_root, d)
        if not os.path.isdir(p):
            continue
        if os.path.isfile(os.path.join(p, "graph.json")) and (
            os.path.isfile(os.path.join(p, "data.json")) or glob.glob(os.path.join(p, "*.jsonl"))
        ):
            out.append(d)
    return out

def load_qa_list(data_dir: str) -> List[Dict[str, Any]]:
    path_json = os.path.join(data_dir, "data.json")
    if os.path.isfile(path_json):
        items = []
        with open(path_json, "r", encoding="utf-8") as f:
            raw = f.read().strip()
            if raw.startswith("["):
                return json.loads(raw)
            for line in raw.splitlines():
                line = line.strip()
                if line:
                    items.append(json.loads(line))
        return items
    cands = glob.glob(os.path.join(data_dir, "*.jsonl"))
    for fp in cands:
        try:
            import jsonlines
            with jsonlines.open(fp, "r") as reader:
                return [obj for obj in reader]
        except Exception:
            items = []
            with open(fp, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        items.append(json.loads(line))
            return items
    raise FileNotFoundError(f"No data.json or *.jsonl under {data_dir}")

# ---------- 解析与摘要辅助（与 TotEnv 行为对齐，最小复制，不依赖内部状态） ----------
def _maybe_trunc(s: str, max_chars: int, mark: str = " …[truncated]") -> str:
    if not isinstance(s, str):
        s = "" if s is None else str(s)
    if max_chars is None or max_chars <= 0:
        return s
    return s if len(s) <= max_chars else (s[:max_chars] + mark)

def _count_tokens_safe(llm, text: str) -> int:
    """尽力用 llm.enc.encode 估计 tokens；失败就按空格分词近似。"""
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

def _extract_json_block(txt: str) -> Optional[str]:
    stack, start = [], None
    for i, ch in enumerate(str(txt)):
        if ch == "{":
            if not stack:
                start = i
            stack.append("{")
        elif ch == "}":
            if stack:
                stack.pop()
            if not stack and start is not None:
                return txt[start : i + 1]
    return None

def _summarize_reflection(txt: str) -> str:
    if not isinstance(txt, str):
        return ""
    block = _extract_json_block(txt) or ""
    body = txt.replace(block, "").strip()
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    return "\n".join(lines[:2])

# ★ NEW: 把任意长文本压成单行（用于 pretty 日志中的非 state 字段）
def _one_line(s: str) -> str:
    try:
        return " ".join((s or "").split())
    except Exception:
        return str(s)

def _load_graph_cfg(base_path: Optional[str]):
    if not base_path:
        return None
    cfg_py = os.path.join(base_path, "graph_config.py")
    if not os.path.isfile(cfg_py):
        return None
    import importlib.util
    spec = importlib.util.spec_from_file_location("graph_config", cfg_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore
    return mod

# ---------- LLM 统一构造（preset / api / backend 三路） ----------
def build_llm(args):
    # 1) 明确给了 llm_factory 预设（推荐：llama31）
    if args.llm_preset:
        from tot.llm_factory import get_llm
        # 允许把温度等简单参数透传给 factory（按你 factory 的签名来，这里只传常见的）
        extra = {}
        if args.temperature is not None:
            extra["temperature"] = args.temperature
        return get_llm(args.llm_preset, **extra)

    # 2) 明确给了 OpenAI 兼容 API
    if args.api_base and args.api_key and args.model and not args.backend:
        return SimpleChatLLM(api_base=args.api_base, api_key=args.api_key, model=args.model, timeout=args.timeout)

    # 3) 走你贴的 backend 包装器（openai / hf_local / hf_chat）
    if args.backend:
        from tot.llm_factory import get_llm as get_llm_backend
        backend = args.backend.lower()
        if backend == "openai":
            if not args.api_key or not args.model:
                raise SystemExit("--backend openai 需要 --api-key 与 --model")
            return get_llm_backend("openai", api_key=args.api_key, model=args.model)
        elif backend == "hf_local":
            if not (args.model_path or args.model):
                raise SystemExit("--backend hf_local 需要 --model-path（或用 --model 传本地路径）")
            return get_llm_backend("hf_local", model_path=args.model_path or args.model)
        elif backend == "hf_chat":
            if not (args.model_path or args.model):
                raise SystemExit("--backend hf_chat 需要 --model-path（或用 --model 传本地路径）")
            # 你的 ChatHFWrapper 也支持温度等采样环境变量控制
            return get_llm_backend("hf_chat", model_path=args.model_path or args.model)
        else:
            raise SystemExit(f"未知 backend: {args.backend}")

    # 4) 默认退回 llm_factory: llama31
    from tot.llm_factory import get_llm
    return get_llm("llama31")

# ---------- 基线 & 环境运行 ----------
def build_baseline_agent(dataset: str, data_dir: str, llm, zero_shot: bool, eval_mode: str, use_planner: bool):
    class _Args: pass
    args = _Args()
    setattr(args, "dataset", dataset or "")
    setattr(args, "path", data_dir or "")
    setattr(args, "eval_mode", eval_mode)

    from tot.prompts.graph_prompts import graph_agent_prompt, graph_agent_prompt_zeroshot
    prompt_tmpl = graph_agent_prompt_zeroshot if zero_shot else graph_agent_prompt
    agent = GraphAgent(llm, args, prompt_tmpl)

    if not hasattr(agent, "args"):
        try:
            setattr(agent, "args", args)
        except Exception:
            pass

    # 注入检索器（如存在）
    try:
        from tot.agent.retriever import Retriever as IndexRetriever
        index_dir = os.path.join(data_dir, "index")
        if os.path.isdir(index_dir) and getattr(agent, "retriever", None) is None:
            agent.set_retriever(IndexRetriever(index_dir=index_dir, graph=agent.graph))
    except Exception:
        pass

    if use_planner:
        graph_cfg = _load_graph_cfg(data_dir)
        _dlog(
            agent,
            "[CFG] graph_cfg={} NODE_TYPES_n={} FEWSHOTS={}".format(
                "OK" if graph_cfg else "None",
                len(getattr(graph_cfg, "NODE_TYPES", [])) if graph_cfg else 0,
                "YES" if (graph_cfg and getattr(graph_cfg, "KEYWORD_FEWSHOTS", None)) else "NO",
            ),
        )
        bundle = plan_strong_for_question(
            question="",
            agent=agent,
            graph_cfg=graph_cfg,
            max_combo=getattr(agent, "max_combo", 2048),
            max_hops=getattr(agent, "max_hops", 8),
            temperature=getattr(agent, "temperature", 0.0),
        )
        agent.plan_linear = bundle.get("linear", []) or []
        setattr(agent, "_planner_injected", False)
    return agent

def run_baseline_once(agent: GraphAgent, question: str, answer: str, use_planner: bool) -> Dict[str, Any]:
    # ★★ 关键：每题开始前彻底清空运行态，避免 deepcopy RLock 错误与脏状态串题
    if hasattr(agent, "_hard_reset"):
        agent._hard_reset()
    # 若之前注入过 planner 日志，清理标记，保证每题都能正确注入
    if hasattr(agent, "_planner_injected"):
        delattr(agent, "_planner_injected")

    if use_planner:
        try:
            graph_cfg = _load_graph_cfg(agent.args.path)
        except Exception:
            graph_cfg = None
        bundle = plan_strong_for_question(
            question=question, agent=agent, graph_cfg=graph_cfg,
            max_combo=getattr(agent, "max_combo", 2048),
            max_hops=getattr(agent, "max_hops", 8),
            temperature=getattr(agent, "temperature", 0.0),
        )
        agent.plan_linear = bundle.get("linear", []) or []
        agent.entity_hint = bundle.get("resolved_entities", {}) or {}
        if not getattr(agent, "_planner_injected", False):
            inject_boot_log(agent=agent, qid=str(getattr(agent, "_qid", "baseline")),
                            question=question, bundle=bundle,
                            extra={"max_combo": getattr(agent, "max_combo", 2048),
                                   "max_hops": getattr(agent, "max_hops", 8)})
            setattr(agent, "_planner_injected", True)
    agent.run(question=question, answer=answer)
    return {
        "answer": getattr(agent, "answer", ""),
        "score": float(getattr(agent, "score", 0.0)),
        "finished": bool(getattr(agent, "finished", False)),
        "stopped": bool(getattr(agent, "stopped", False)),
        "debug_log": list(getattr(agent, "debug_log", [])),
    }

def run_env_once(
    env: TotEnv, question: str, answer: str, stage_reward_value: float,
    max_steps: Optional[int] = None, *, prompt_max_chars: int = 2000,
    dump_prompts_full: bool = False) -> Dict[str, Any]:

    obs, r0, done, info = env.reset(question=question, answer=answer)
    steps = []
    total_reward = 0.0
    prev_stage_idx = info.get("stage_index", None)
    step_no = 0

    # ★ NEW: 用于 PPO 的原始轨迹（不截断，不改写）
    ppo_traj: List[Dict[str, Any]] = []

    while not done:
        step_no += 1
        if max_steps and step_no > max_steps:
            break

        # ---- 本步将要送入 LLM 的输入提示（这就是你要看的 input prompt）----
        prompt_in = obs or ""
        prompt_in_len = len(prompt_in)
        prompt_in_tok = _count_tokens_safe(env.agent.llm, prompt_in)

        # ★ NEW: PPO 需要“原样 state”
        state_full = prompt_in  # 完整 obs，不做截断

        # ---- 相位感知：thought / action / reflection ----
        phase_before = info.get("phase", "action")
        if phase_before == "reflection":
            action_kind = "reflection"
        elif phase_before == "thought":     # ★ NEW
            action_kind = "thought"
        else:
            action_kind = "action"

        # 1) 让 Agent 依据相位生成输出：
        #    thought → 一行 Thought 文本
        #    action → 一个 JSON
        #    reflection → 两行摘要 + 一个纠正 JSON
        action_raw = env.agent._call_llm(obs, phase=phase_before)

        # ★ NEW: PPO 的 action（原样序列化）
        if isinstance(action_raw, str):
            action_serialized = action_raw
        else:
            try:
                action_serialized = json.dumps(action_raw, ensure_ascii=False)
            except Exception:
                action_serialized = str(action_raw)

        # 2) 解析模型输出（仅在 action/reflection 相位解析 JSON；thought 不解析）
        action_text = (
            action_raw if isinstance(action_raw, str) else json.dumps(action_raw, ensure_ascii=False)
        )
        action_json = None
        action_parse_error = None
        reflection_summary = ""
        try:
            if action_kind == "reflection":
                block = _extract_json_block(action_text) or action_text
                action_json = env.agent._parse_action(block)
                reflection_summary = _summarize_reflection(action_text)
            elif action_kind == "action":
                action_json = env.agent._parse_action(action_text)
            else:
                # thought：不做 JSON 解析
                pass
        except Exception as e:
            # 仅 action/reflection 情况下可能走到这里
            action_parse_error = str(e)

        # 3) 真正推进环境一步（TotEnv.step 会据相位消费 thought/执行 action/处理 reflection）
        obs, reward, done, info = env.step(action_raw)
        prompt_next_len = len(obs or "")

        # ★ NEW: PPO 的 next_state（原样）
        next_state_full = obs or ""

        cur_stage_idx = info.get("stage_index", None)
        stage_switched = (
            prev_stage_idx is not None and cur_stage_idx is not None and prev_stage_idx != cur_stage_idx
        )
        stage_reward = stage_reward_value if stage_switched else 0.0
        final_component = reward - stage_reward if done else 0.0

        # ★ NEW: 记录 PPO 轨迹（s, a, r, s', done）——完全取自环境输入输出
        ppo_traj.append({
            "t": step_no,
            "state": state_full,
            "action": action_serialized,
            "reward": float(reward),
            "next_state": next_state_full,
            "done": bool(done),
            "info": {
                "phase_before": phase_before,
                "phase_after": info.get("phase", None),
                "stage_before": prev_stage_idx,
                "stage_after": cur_stage_idx,
                "stage_reward": float(stage_reward),
                "last_err_code": info.get("last_err_code"),
                # ★ NEW: 记录 Thought 奖励镜像相关信息（来自 env.info）
                "last_action_reward": info.get("last_action_reward", 0.0),
                "mirrored_reward_for_last_thought": info.get("mirrored_reward_for_last_thought", 0.0),
            },
        })

        step_rec = {
            "step": step_no,
            "phase_before": phase_before,
            "phase_after": info.get("phase", None),
            "action_kind": action_kind,
            # ---- 本步输入提示（可裁剪）----
            "prompt_in": (
                prompt_in if dump_prompts_full else _maybe_trunc(prompt_in, prompt_max_chars)
            ),
            "prompt_in_len": prompt_in_len,
            "prompt_in_tok": prompt_in_tok,
            "prompt_truncated": (not dump_prompts_full and prompt_in_len > (prompt_max_chars or 0)),

            # ---- 方便对照的“下一步”提示长度（本步 step 后 env 返回的新 obs）----
            "prompt_next_len": prompt_next_len,

            # ---- 模型输出（文本 & 解析）----
            "action_text": action_text,                 # thought 时为 Thought 文本
            "action_json": action_json if action_kind != "thought" else None,
            "action_parse_error": action_parse_error if action_kind != "thought" else None,
            "reflection_summary": reflection_summary if action_kind == "reflection" else "",

            # ---- 奖励与阶段信息 ----
            "stage_before": prev_stage_idx,
            "stage_after": cur_stage_idx,
            "stage_switched": bool(stage_switched),
            "stage_reward": float(stage_reward),
            "reward_total": float(reward),
            "final_component_if_done": float(final_component) if done else 0.0,
            "done": bool(done),
            "last_err_code": info.get("last_err_code"),
            "branch_idx": info.get("branch_idx"),
            "branches": info.get("branches"),
            "budget_current": info.get("budget_current"),
            # ★ NEW: 显式标注“是否 Thought 步的奖励镜像”
            "reward_mirrored": True if action_kind == "thought" else False,
            "last_action_reward": info.get("last_action_reward", 0.0),
            "mirrored_reward_for_last_thought": info.get("mirrored_reward_for_last_thought", 0.0),
        }
        steps.append(step_rec)
        total_reward += reward
        prev_stage_idx = cur_stage_idx

        if done:
            break

    env_answer = getattr(env.agent, "answer", "")
    # 维持原行为：用 env._final_reward 计算分数（env 内部按 exact/gpt4 实现）
    em = float(env._final_reward(env_answer))
    return {
        "answer": env_answer,
        "score": em,
        "total_reward": float(total_reward),
        "steps": steps,
        # ★ NEW: 把 PPO 轨迹一并返回给上层去落盘
        "ppo_traj": ppo_traj,
        "finished": bool(getattr(env.agent, "finished", False)),
        "stopped": bool(getattr(env.agent, "stopped", False)),
        "debug_log": list(getattr(env.agent, "debug_log", [])),
    }

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser("Evaluate TotEnv (local & API LLM both supported)")
    ap.add_argument("--dataset", required=True, help="数据集名（如 goodreads）或 all")
    ap.add_argument("--data-root", default=None, help="数据根目录（默认：<repo>/tot/data）")
    ap.add_argument("--n", type=int, default=50, help="每个数据集评测条数")
    ap.add_argument("--seed", type=int, default=0)

    # LLM 选择（任选其一）：
    ap.add_argument("--llm-preset", type=str, default=None, help="走 llm_factory 预设（如 llama31）")
    # API
    ap.add_argument("--api-base", type=str, default=os.environ.get("OPENAI_API_BASE") or os.environ.get("OPENAI_BASE_URL"))
    ap.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY") or "")
    ap.add_argument("--model", type=str, default=None, help="API 模式下的服务端模型名，或 backend 模式下的模型名/路径")
    ap.add_argument("--timeout", type=int, default=120)
    # 你贴的 backend
    ap.add_argument("--backend", type=str, default=None, choices=["openai", "hf_local", "hf_chat"])
    ap.add_argument("--model-path", type=str, default=None, help="本地模型路径（backend=hf_* 时可用）")
    ap.add_argument("--temperature", type=float, default=None, help="可传给 llm_factory/部分 wrapper")

    # 行为选项
    ap.add_argument("--eval-mode", choices=["exact", "gpt4"], default="exact")
    ap.add_argument("--use-planner", action="store_true")
    ap.add_argument("--zero-shot", action="store_true")
    ap.add_argument("--stage-reward", type=float, default=0.0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--logdir", type=str, default=os.path.join(REPO_ROOT, "logs", "rl_env_eval"))
    ap.add_argument("--prompt-max-chars", type=int, default=2000,
                    help="每步写入 steps.jsonl 的 prompt_in 最大字符数（默认 2000）。")
    ap.add_argument("--dump-prompts-full", action="store_true", help="写入完整的 prompt_in（可能非常大）。")

    # ★ NEW: external_thought 开关（默认开启；提供关闭开关做回退）
    ap.add_argument("--external-thought", dest="external_thought", action="store_true", help="把 Thought 相位也交给 policy（默认开启）")
    ap.add_argument("--no-external-thought", dest="external_thought", action="store_false", help="回退为旧模式：环境内部生成 Thought")
    ap.set_defaults(external_thought=True)

    args = ap.parse_args()

    set_global_seed(args.seed)
    data_root = args.data_root or os.path.join(REPO_ROOT, "tot", "data")
    datasets = discover_datasets(data_root) if args.dataset == "all" else [args.dataset]

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_all = {
        "timestamp": ts,
        "datasets": {},
        "args": {**vars(args), "api_key": "***redacted***"}
    }

    # 统一构造 LLM（不改 TotEnv / GraphAgent）
    llm = build_llm(args)

    for ds in datasets:
        ds_dir = os.path.join(data_root, ds)
        try:
            qa_list = load_qa_list(ds_dir)
        except Exception as e:
            print(f"[WARN] dataset={ds} load QA failed: {e}; skip.")
            continue
        if not qa_list:
            print(f"[WARN] dataset={ds} has no QA, skip.")
            continue

        baseline_agent = build_baseline_agent(ds, ds_dir, llm, args.zero_shot, args.eval_mode, args.use_planner)

        # ★ CHANGED: 把 external_thought 传入 TotEnv（其余参数保持不变）
        env = TotEnv(dataset_name=ds, path=ds_dir, llm=llm,
                     zero_shot=args.zero_shot, use_planner=args.use_planner,
                     eval_mode=args.eval_mode, stage_reward=args.stage_reward,
                     external_thought=args.external_thought)

        out_dir = os.path.join(args.logdir, ds, ts)
        ensure_dir(out_dir)
        f_steps = open(os.path.join(out_dir, "steps.jsonl"), "w", encoding="utf-8")
        f_epis  = open(os.path.join(out_dir, "episodes.jsonl"), "w", encoding="utf-8")

        # ★ NEW: 存放 PPO 轨迹的目录
        ppo_dir = os.path.join(out_dir, "ppo_traj")
        ensure_dir(ppo_dir)

        idxs = list(range(len(qa_list)))
        random.shuffle(idxs)
        idxs = idxs[: args.n]

        ok_base = ok_env = same_answer = 0
        total_stage_reward = 0.0
        total_steps = 0

        for rank, i in enumerate(idxs, 1):
            qa = qa_list[i]
            q = qa.get("question", "")
            gt = qa.get("answer", "")

            # ----- 基线 -----
            base_agent = baseline_agent
            base_res = run_baseline_once(base_agent, q, gt, args.use_planner)
            base_ans, base_em = base_res["answer"], base_res["score"]
            ok_base += int(base_em >= 0.5)
            with open(os.path.join(out_dir, f"debug_baseline_{i}.log"), "w", encoding="utf-8") as fp:
                fp.write("\n".join(base_res.get("debug_log", [])))

            # ----- 环境 -----
            env_res = run_env_once(
                env, q, gt,
                stage_reward_value=args.stage_reward,
                max_steps=args.max_steps,
                prompt_max_chars=args.prompt_max_chars,
                dump_prompts_full=args.dump_prompts_full,
            )
            env_ans, env_em = env_res["answer"], env_res["score"]
            ok_env += int(env_em >= 0.5)
            ep_stage_reward = sum(s["stage_reward"] for s in env_res["steps"])
            total_stage_reward += ep_stage_reward
            total_steps += len(env_res["steps"])
            with open(os.path.join(out_dir, f"debug_env_{i}.log"), "w", encoding="utf-8") as fp:
                fp.write("\n".join(env_res.get("debug_log", [])))

            same = int(str(base_ans).strip() == str(env_ans).strip())
            same_answer += same

            # 步级日志
            for s in env_res["steps"]:
                rec = {
                    "dataset": ds, "qid": i, **s
                }
                f_steps.write(json.dumps(rec, ensure_ascii=False) + "\n")

            # ★ NEW: 单题 PPO 轨迹（严格的 s,a,r,s',done 序）
            ppo_path = os.path.join(ppo_dir, f"traj_q{i}.jsonl")
            with open(ppo_path, "w", encoding="utf-8") as fp:
                for tr in env_res.get("ppo_traj", []):
                    # 逐 transition 一行
                    fp.write(json.dumps(tr, ensure_ascii=False) + "\n")

            # ★ NEW: 人类可读的 pretty 版（state 多行，其它单行）
            ppo_pretty_path = os.path.join(ppo_dir, f"traj_q{i}_pretty.txt")
            with open(ppo_pretty_path, "w", encoding="utf-8") as fp:
                for tr in env_res.get("ppo_traj", []):
                    inf = tr.get("info", {}) or {}
                    hdr = (
                        f"### t={tr.get('t')} | reward={float(tr.get('reward',0.0)):.6f} "
                        f"| done={bool(tr.get('done'))} "
                        f"| phase={inf.get('phase_before')}→{inf.get('phase_after')} "
                        f"| stage={inf.get('stage_before')}→{inf.get('stage_after')} "
                        f"| err={inf.get('last_err_code')}"
                    )
                    fp.write(hdr + "\n")
                    fp.write("STATE:\n")
                    # state 原样多行
                    st = tr.get("state") or ""
                    fp.write(st + ("" if st.endswith("\n") else "\n"))
                    # 其它只写单行
                    fp.write("ACTION_KIND: " + _one_line(inf.get("phase_before") or "") + "\n")
                    fp.write("ACTION: " + _one_line(tr.get("action") or "") + "\n")
                    fp.write("NEXT_STATE: " + _one_line(tr.get("next_state") or "") + "\n")
                    # Thought 奖励镜像提示
                    fp.write(
                        "MIRROR: last_action_reward="
                        + str(inf.get("last_action_reward", 0.0))
                        + " mirrored_for_last_thought="
                        + str(inf.get("mirrored_reward_for_last_thought", 0.0))
                        + "\n"
                    )
                    fp.write("-" * 80 + "\n")

            # 题级日志
            epi = {
                "dataset": ds, "qid": i,
                "question": q, "answer_gt": gt,
                "answer_baseline": base_ans, "em_baseline": base_em,
                "answer_env": env_ans, "em_env": env_em,
                "same_answer": bool(same),
                "steps": len(env_res["steps"]),
                "stage_reward_sum": float(ep_stage_reward),
                "finished_env": env_res["finished"],
                "stopped_env": env_res["stopped"],
                # 方便下游索引到 PPO 轨迹文件
                "ppo_traj_file": os.path.relpath(ppo_path, start=out_dir),
                "ppo_traj_pretty": os.path.relpath(ppo_pretty_path, start=out_dir),
            }
            f_epis.write(json.dumps(epi, ensure_ascii=False) + "\n")

            print(f"[{ds}] {rank}/{len(idxs)} | EM(base/env)={base_em:.0f}/{env_em:.0f} "
                  f"| same={bool(same)} | steps={len(env_res['steps'])} | stageR={ep_stage_reward:.3f}")

        f_steps.close(); f_epis.close()

        tot = len(idxs)
        summary = {
            "dataset": ds,
            "total": tot,
            "baseline_acc": ok_base / tot if tot else 0.0,
            "env_acc": ok_env / tot if tot else 0.0,
            "reproduction_same_answer": same_answer / tot if tot else 0.0,
            "avg_steps": total_steps / tot if tot else 0.0,
            "stage_reward_total": total_stage_reward,
            "stage_reward_avg_per_ep": (total_stage_reward / tot) if tot else 0.0,
            "args": {
                "eval_mode": args.eval_mode, "use_planner": args.use_planner,
                "zero_shot": args.zero_shot, "stage_reward": args.stage_reward,
                "seed": args.seed, "n": args.n,
                "llm_preset": args.llm_preset, "backend": args.backend,
                "api_base": args.api_base, "model": args.model,
                "external_thought": args.external_thought,    # ★ NEW: 记录开关
            }
        }
        summary_all["datasets"][ds] = summary

        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fp:
            json.dump(summary, fp, ensure_ascii=False, indent=2)
        with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as fp:
            fp.write(
                f"Dataset: {ds}\n"
                f"Total: {tot}\n"
                f"Baseline Acc: {summary['baseline_acc']:.3f}\n"
                f"Env Acc: {summary['env_acc']:.3f}\n"
                f"Reproduction Same Answer: {summary['reproduction_same_answer']:.3f}\n"
                f"Avg Steps: {summary['avg_steps']:.2f}\n"
                f"Stage Reward (sum/avg): {summary['stage_reward_total']:.3f} / {summary['stage_reward_avg_per_ep']:.3f}\n"
                f"Args: {json.dumps(summary['args'], ensure_ascii=False)}\n"
            )

    os.makedirs(args.logdir, exist_ok=True)
    ts_path = os.path.join(args.logdir, f"summary_{ts}.json")
    with open(ts_path, "w", encoding="utf-8") as fp:
        json.dump(summary_all, fp, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()


