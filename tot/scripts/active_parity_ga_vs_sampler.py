# -*- coding: utf-8 -*-
"""
active_parity_ga_vs_sampler.py

在同一进程里主动运行 GraphAgent.run 与 TotEnv+sampler，收集两侧每一步的
full prompt 与 output，进行逐步对齐比对，输出布尔匹配结果与汇总。

依赖：
- 你的仓库 tot.* 模块（GraphAgent / TotEnv / ChatHFWrapper 等）
- transformers / peft / torch
- 数据目录: tot/data/<dataset>/{graph.json, graph_config.py, index/*, data.json}

用法示例（与 run.sh 语义一致）：
  python scripts/active_parity_ga_vs_sampler.py \
    --dataset biomedical \
    --model_path meta-llama/Llama-3.1-8B-Instruct \
    --max_steps 50 \
    --temperature 0.3 \
    --num_samples 3 \
    --gen-max-new 128 \
    --show-full

注意：
- 为了严格对齐采样，本脚本会在 GraphAgent 回合与 Sampler 回合“各自开始”前
  分别 set_seed 到相同的 (seed + qid*1000)，并让两条路线的 planner 都运行。
- 仅对 Thought/Action/Reflection 的 prompt & output 进行记录与比对（planner/关键词解析不记录）。
"""

from __future__ import annotations
import os, sys, json, re, argparse, random
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple, Optional

import torch
from transformers import AutoTokenizer

# === 你的工程模块 ===
from tot.chat_hf_wrapper import ChatHFWrapper, _get_base_lm
from tot.agent.GraphAgent import GraphAgent
from tot.agent.search_node import SearchNode
from tot.env.rl_env import TotEnv
from tot.rl.sampler import EnvCursor, PromptProvider, RewardComputer, generate_for_batch

# 规划器（与 TotEnv.reset/GraphAgent 外挂 planner 同源）
from tot.planner.plan_driver_strong import plan_strong_for_question, inject_boot_log
from tot.agent.stage_detector import StageDetectorSteps

# 尝试引入只读索引检索器
try:
    from tot.agent.retriever import Retriever as IndexRetriever
except Exception:
    IndexRetriever = None


# ------------------ 小工具 ------------------

def set_global_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass

def find_data_dir(dataset: str, explicit_dir: Optional[str]) -> str:
    if explicit_dir:
        return explicit_dir
    # 默认 tot/data/<dataset>
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default = os.path.join(base, "tot", "data", dataset)
    if not os.path.isdir(default):
        raise SystemExit(f"[FATAL] data dir not found: {default}")
    return default

def load_qa_list(data_dir: str, limit: int) -> List[Dict[str, str]]:
    path = os.path.join(data_dir, "data.json")
    if not os.path.isfile(path):
        raise SystemExit(f"[FATAL] missing data.json under {data_dir}")
    raw = open(path, "r", encoding="utf-8").read().strip()
    out: List[Dict[str, str]] = []
    if not raw:
        return out
    if raw.lstrip().startswith("["):
        out = json.loads(raw)
    else:
        out = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
    if limit > 0:
        out = out[:limit]
    return out

def norm_ws(s: str) -> str:
    if s is None:
        return ""
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join([ln.rstrip() for ln in s.split("\n")]).strip()

def canonical_json_text(s: str) -> str:
    """
    把文本中的第一段 JSON（或整段就是 JSON）解析为规范字符串；
    失败则回退到仅空白规范化。
    """
    if s is None:
        return ""
    t = s.strip()
    # 直接尝试
    try:
        obj = json.loads(t)
        return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except Exception:
        pass
    # 提取第一段平衡大括号
    stack, start = [], None
    for i, ch in enumerate(t):
        if ch == "{":
            if not stack:
                start = i
            stack.append("{")
        elif ch == "}":
            if stack:
                stack.pop()
            if not stack and start is not None:
                frag = t[start : i + 1]
                try:
                    obj = json.loads(frag)
                    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                except Exception:
                    break
    return norm_ws(t)

def looks_action_phase_from_prompt(prompt_text: str) -> bool:
    # 粗略判断 prompt 是否 Action 相位（包含相位契约强提示）
    p = (prompt_text or "")
    return ("PHASE‑CONTRACT – ACTION" in p) or ("Output exactly ONE Action JSON" in p)

def looks_reflection_phase_from_prompt(prompt_text: str) -> bool:
    p = (prompt_text or "")
    return ("PHASE‑CONTRACT – REFLECTION" in p) or ("Write exactly TWO lines" in p)


# ------------------ 记录器：拦截 LLM 调用，仅记录 ToT 三相 ------------------

@dataclass
class TraceItem:
    qid: str
    step: int
    phase: str   # thought | action | reflection | other(被过滤)
    prompt_full: str
    prompt_raw: str
    response_text: str

class TracingLLM:
    """
    包一层 ChatHFWrapper：仅在 ToT 三个相位（thought/action/reflection）时记录
    'prompt_full' 与 'response_text'，planner/解析等非 ToT 调用不记录。

    关键：用 helper.build_query_ids(...) 生成“真正送进生成器”的 chat 模板 ids，再 decode
    成和 sampler 一致的 prompt_full（skip_special_tokens=True）与 prompt_raw（False）。
    """
    def __init__(self, helper: ChatHFWrapper, tokenizer: AutoTokenizer):
        self.helper = helper
        self.tok = tokenizer
        self.records: List[TraceItem] = []
        self.current_qid = "NA"
        self._step_local = 0

    def set_qid(self, qid: str):
        self.current_qid = str(qid)
        self._step_local = 0

    def reset(self):
        self.records.clear()
        self._step_local = 0

    def _decide_phase(self, prompt: str, expect_json: bool | None) -> str:
        if bool(expect_json):
            return "action"
        if looks_reflection_phase_from_prompt(prompt):
            return "reflection"
        if "Respond with 'Thought:" in (prompt or "") or "PHASE‑CONTRACT – THOUGHT" in (prompt or ""):
            return "thought"
        # 非 ToT（例如 planner / resolver），不记录
        return "other"

    def invoke(self, prompt: str, *, expect_json: bool = False, **kw) -> str:
        # 1) 判相位（只记录 thought/action/reflection）
        phase = self._decide_phase(prompt, expect_json)

        # 2) 用 ChatHFWrapper 的模板生成 ids 来复现 sampler 的 prompt_full
        try:
            ids = self.helper.build_query_ids(
                [{"role": "user", "content": str(prompt)}],
                device=None,
                add_generation_prompt=True,
            )
            prompt_full = self.tok.decode(ids[0], skip_special_tokens=True)
            prompt_raw  = self.tok.decode(ids[0], skip_special_tokens=False)
        except Exception:
            prompt_full, prompt_raw = str(prompt), str(prompt)

        # 3) 真正调底座 LLM
        out = self.helper.invoke(prompt, expect_json=expect_json, **kw)

        # 4) 只在 ToT 三相记录
        if phase in ("thought", "action", "reflection"):
            self._step_local += 1
            self.records.append(
                TraceItem(
                    qid=self.current_qid,
                    step=self._step_local,
                    phase=phase,
                    prompt_full=prompt_full,
                    prompt_raw=prompt_raw,
                    response_text=str(out).strip(),
                )
            )
        return out


# ------------------ GraphAgent：单题运行（含 planner 注入，但不记录 planner） ------------------

def build_graph_agent_for_dataset(llm: Any, data_dir: str, dataset: str, temperature: float, max_steps: int):
    class _Args: pass
    args = _Args()
    args.dataset = dataset
    args.path = data_dir
    args.temperature = float(temperature)
    args.max_steps = int(max_steps)
    # 其它默认值按 GraphAgent 内部取
    agent = GraphAgent(llm, args, prompt_tmpl=None)  # GraphAgent 会从 prompts 加载模板
    # 尝试注入只读检索器
    if IndexRetriever is not None:
        index_dir = os.path.join(data_dir, "index")
        if os.path.isdir(index_dir):
            try:
                retriever = IndexRetriever(index_dir=index_dir, graph=agent.graph)
                if hasattr(agent, "set_retriever"):
                    agent.set_retriever(retriever)
                else:
                    agent.retriever = retriever
            except Exception as e:
                print("[warn] failed to attach retriever:", e)
    return agent

def prepare_plan_for_agent(agent: GraphAgent, question: str, data_dir: str):
    """与 TotEnv.reset 的 planner 注入逻辑对齐：先生成线性 steps，再放入 agent.plan_linear。"""
    # 加载图配置（包含 NODE_TYPES/REVERSE_MAP 等）
    graph_cfg = None
    try:
        import importlib.util
        cfg_py = os.path.join(data_dir, "graph_config.py")
        if os.path.isfile(cfg_py):
            spec = importlib.util.spec_from_file_location("graph_config", cfg_py)
            graph_cfg = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(graph_cfg)  # type: ignore
    except Exception:
        graph_cfg = None

    # 参数沿用 TotEnv.reset 的策略
    _max_combo = getattr(agent.args, "max_combo", 2048)
    _max_hops  = getattr(agent.args, "max_hops", 8)
    _temp      = getattr(agent, "temperature", 0.0)
    bundle = plan_strong_for_question(
        question=question,
        agent=agent,
        graph_cfg=graph_cfg,
        max_combo=_max_combo,
        max_hops=_max_hops,
        temperature=_temp,
    )
    agent.plan_linear = list(bundle.get("linear", []) or [])
    # 将 planner 日志注入 agent（行为与 TotEnv.reset 一致）
    try:
        if not getattr(agent, "_planner_injected", False):
            inject_boot_log(
                agent=agent,
                qid=str(getattr(agent, "_qid", "ga")),
                question=question,
                bundle=bundle,
                extra={"max_combo": _max_combo, "max_hops": _max_hops},
            )
            setattr(agent, "_planner_injected", True)
    except Exception:
        pass


def run_graphagent_one(helper: ChatHFWrapper, tokenizer: AutoTokenizer,
                       data_dir: str, dataset: str,
                       qid: int, question: str, answer: str,
                       temperature: float, max_steps: int,
                       gen_max_new: int) -> List[Dict[str, Any]]:
    """
    用 GraphAgent.run 跑一题；TracingLLM 只记录 thought/action/reflection 三相。
    返回：[{qid, step, phase, prompt_full, response_text}, ...]
    """
    # ① 给 ChatHFWrapper 统一 max_new_tokens，避免与 sampler 不同
    helper.max_new_tokens = int(gen_max_new)

    # ② 包装成 TracingLLM（只记录 ToT 三相）
    tracer = TracingLLM(helper, tokenizer)
    tracer.set_qid(qid)
    tracer.reset()

    # ③ 构造/配置 GraphAgent
    agent = build_graph_agent_for_dataset(tracer, data_dir, dataset, temperature, max_steps)
    setattr(agent, "_qid", str(qid))

    # ④ 提前生成 planner（两侧都跑一次，保持 RNG 对齐；TracingLLM 不会记录这些步骤）
    prepare_plan_for_agent(agent, question, data_dir)

    # ⑤ 运行 GA
    agent.run(question, answer)

    # ⑥ 抽取记录
    rows = []
    for r in tracer.records:
        rows.append({
            "qid": str(qid),
            "step": int(r.step),
            "phase": r.phase,
            "prompt_full": r.prompt_full,
            "response_text": r.response_text,
        })
    return rows


# ------------------ Sampler 路线：TotEnv + generate_for_batch ------------------

def run_sampler_one(helper: ChatHFWrapper, tokenizer: AutoTokenizer,
                    data_dir: str, dataset: str,
                    qid: int, question: str, answer: str,
                    temperature: float, max_steps: int,
                    gen_max_new: int) -> List[Dict[str, Any]]:
    """
    严格串行 rollout：每次取一条 prompt → 生成 → env.step()，直到 done 或 max_steps。
    返回：与上面一致的行格式（phase / prompt_full / response_text）。
    """
    # 为了与 GraphAgent 统一长度，把三相的 max_new 全设成同一个值
    max_new_thought = int(gen_max_new)
    max_new_action  = int(gen_max_new)
    max_new_refl    = int(gen_max_new)

    # 构建环境（注意：env 内部也会调用 planner；两侧 RNG 对齐）
    env = TotEnv(
        dataset_name=dataset,
        path=data_dir,
        llm=helper,
        external_thought=True,
        external_reflection=True,
        use_planner=True,
        stage_reward=0.0,    # 这里不关心奖励，保持 0 即可
        eval_mode="exact",
    )
    # 指定具体 Q/A
    env.reset(question=question, answer=answer, sample="sequence")

    cursor = EnvCursor(env, tokenizer, helper, chat_mode="auto")
    rewarder = RewardComputer(cursor)

    rows: List[Dict[str, Any]] = []
    steps = 0
    done = False

    while (not done) and steps < int(max_steps):
        steps += 1
        item = cursor.next_prompt()
        (resp_ids, resp_text) = generate_for_batch(
            actor_pretrained=_get_base_lm(helper.model),
            tokenizer=tokenizer,
            device=next(_get_base_lm(helper.model).parameters()).device if hasattr(helper.model, "parameters") else torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            prompts=[item],
            max_new_thought=max_new_thought,
            max_new_action=max_new_action,
            max_new_reflection=max_new_refl,
            temperature=float(temperature),
            top_p=0.95,
        )[0]
        # 写回 env 并拿日志（want_logs=True 时会收集 prompt_full/response_text 等）
        _, _, _, step_logs = rewarder.score_and_advance(
            [item], [(resp_ids, resp_text)],
            want_logs=True,
            prompt_max_chars=0,  # 文件里我们要完整 prompt
        )
        if step_logs:
            sl = step_logs[-1]
            rows.append({
                "qid": str(qid),
                "step": int(sl.get("t", steps)),
                "phase": str(sl.get("phase_before") or ""),
                "prompt_full": sl.get("prompt_full", sl.get("prompt_in", "")),
                "response_text": (sl.get("response_text") or "").strip(),
            })
            done = bool(sl.get("done", False))
        else:
            # 理论上不会走到；防御逻辑
            rows.append({
                "qid": str(qid),
                "step": steps,
                "phase": str(env.info.get("phase") or ""),
                "prompt_full": "<missing>",
                "response_text": str(resp_text).strip(),
            })
            done = cursor.done

    return rows


# ------------------ 比对与打印 ------------------

def cmp_text(a: str, b: str, mode: str, is_action: bool) -> bool:
    """
    mode: 'strict' | 'loose' | 'semantic'
    """
    if mode == "strict":
        return (a or "") == (b or "")
    if mode == "loose":
        return norm_ws(a) == norm_ws(b)
    # semantic
    if is_action:
        return canonical_json_text(a) == canonical_json_text(b)
    return norm_ws(a) == norm_ws(b)

def compare_and_report(ga_rows: List[Dict[str,Any]],
                       sp_rows: List[Dict[str,Any]],
                       normalize: str,
                       show_full: bool):
    n = min(len(ga_rows), len(sp_rows))
    match_p = match_r = 0
    print("\n===== STEP-BY-STEP PARITY =====")
    for i in range(n):
        A = ga_rows[i]; S = sp_rows[i]
        ph = str(A.get("phase") or S.get("phase") or "")
        is_action = (ph.lower() == "action")
        okp = cmp_text(A["prompt_full"], S["prompt_full"], normalize, is_action=False)
        okr = cmp_text(A["response_text"], S["response_text"], normalize, is_action=is_action)
        match_p += int(okp); match_r += int(okr)
        print(f"[{i+1:03d}] phase={ph:<10} prompt_equal={okp}  output_equal={okr}")
        if show_full and (not (okp and okr)):
            print("---- GA PROMPT ----\n" + A["prompt_full"])
            print("---- SP PROMPT ----\n" + S["prompt_full"])
            print("---- GA OUTPUT ----\n" + A["response_text"])
            print("---- SP OUTPUT ----\n" + S["response_text"])
            print("-"*80)

    print("\n===== SUMMARY =====")
    print(f"paired steps     : {n}")
    print(f"prompt matches   : {match_p}/{n}")
    print(f"output matches   : {match_r}/{n}")
    print(f"all match (both) : { (match_p==n and match_r==n) }")
    return (n, match_p, match_r)


# ------------------ 主逻辑 ------------------

def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--dataset", default="biomedical")
    ap.add_argument("--data_dir", default="", help="可选；默认为 tot/data/<dataset>")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--num_samples", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--gen-max-new", type=int, default=128, help="三相统一的生成长度（便于对齐）")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--normalize", choices=["strict","loose","semantic"], default="semantic")
    ap.add_argument("--show-full", action="store_true")
    ap.add_argument("--save-jsonl", default="", help="如给出，则把两侧配对后的行写入该 JSONL（字段: side, qid, step, phase, prompt_full, response_text）")
    ap.add_argument("--load-in-4bit", action="store_true", help="用 4bit 加载模型（省显存）")
    args = ap.parse_args()

    # 1) 统一环境参数，尽量消除“实现差异”
    os.environ["TOT_DO_SAMPLE"] = "1"                  # 与 sampler 一致：启用采样
    os.environ.setdefault("TOT_TEMPERATURE", str(args.temperature))
    os.environ.setdefault("TOT_TOP_P", "0.95")
    os.environ.setdefault("TOT_ATTN_IMPL", "sdpa")     # 或 flash_attention_2（两侧一致即可）
    os.environ.setdefault("TOT_CLIP_PROMPT_TOKENS", "16384")  # 软截断阈值调高，避免两侧截断差异
    # （可选）Pad id 若需要强行对齐（一般 tokenizer 有 pad/eos 即可）
    # os.environ.setdefault("TOT_PAD_ID", "2")  # 例如 Llama3 系 pad=2

    # 2) 数据与模型
    data_dir = find_data_dir(args.dataset, args.data_dir)
    qa = load_qa_list(data_dir, args.num_samples)
    if not qa:
        raise SystemExit("[FATAL] empty dataset")

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    helper = ChatHFWrapper(
        model_path=args.model_path,
        tokenizer=tok,
        max_new_tokens=int(args.gen_max_new),
        load_in_4bit=bool(args.load_in_4bit),
        trust_remote_code=True,
    )

    all_pairs_to_dump = []

    # 3) 逐题跑：先 GA，再重置种子跑 Sampler
    for idx, rec in enumerate(qa, 0):
        q = rec.get("question",""); a = rec.get("answer","")
        print(f"\n========== QID {idx} ==========\nQ: {q}\nA(gt): {a}")

        # -- GraphAgent 回合 --
        set_global_seed(args.seed + idx * 1000)
        ga_rows = run_graphagent_one(
            helper, tok, data_dir, args.dataset,
            qid=idx, question=q, answer=a,
            temperature=args.temperature, max_steps=args.max_steps,
            gen_max_new=args.gen_max_new,
        )

        # -- Sampler 回合（重置种子）--
        set_global_seed(args.seed + idx * 1000)
        sp_rows = run_sampler_one(
            helper, tok, data_dir, args.dataset,
            qid=idx, question=q, answer=a,
            temperature=args.temperature, max_steps=args.max_steps,
            gen_max_new=args.gen_max_new,
        )

        # 对齐比对
        n, mp, mr = compare_and_report(ga_rows, sp_rows, args.normalize, args.show_full)

        # 可选落盘
        if args.save_jsonl:
            with open(args.save_jsonl, "a", encoding="utf-8") as f:
                for r in ga_rows:
                    f.write(json.dumps({"side":"graph_agent", **r}, ensure_ascii=False) + "\n")
                for r in sp_rows:
                    f.write(json.dumps({"side":"sampler", **r}, ensure_ascii=False) + "\n")

    print("\n[done] active parity run finished.")

if __name__ == "__main__":
    main()
