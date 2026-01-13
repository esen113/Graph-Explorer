# -*- coding: utf-8 -*-
import json, re, textwrap
from pathlib import Path
import importlib.util

PHASE_CONTRACTS = {
    "thought": "Output exactly ONE line: 'Thought: ...'. No JSON/Action/Observation, no code fences.",
    "action": "Output exactly ONE JSON object on a single line (no prefixes, no code fences). Allowed names: RetrieveNode | ForwardHop | ReverseHop | Hop | NodeFeature | Finish.",
    "reflection_thought": "Output exactly ONE line Thought (reflection): why the last step failed and the smallest next fix. Do NOT output JSON.",
    "reflection_action": "Output exactly ONE corrected Action JSON on a single line (no prefixes, no code fences). Allowed names: RetrieveNode | ForwardHop | ReverseHop | Hop | NodeFeature | Finish.",
    "final_text": "Output ONLY the final answer as plain text (no explanation).",
    "final_action": "Output exactly ONE Finish JSON on a single line (no prefixes, no code fences), e.g. {\"name\":\"Finish\",\"args\":{\"final answer\":\"...\"}}."
}

# ---------------------- prompt loader ----------------------
def load_prompts(prompt_py):
    GRAPH_DEFINITION, GRAPH_AGENT_INSTRUCTION = {}, ""
    if prompt_py:
        spec = importlib.util.spec_from_file_location("graph_prompts_min", prompt_py)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore
        GRAPH_DEFINITION = getattr(mod, "GRAPH_DEFINITION", {})
        GRAPH_AGENT_INSTRUCTION = getattr(mod, "_GRAPH_AGENT_INSTRUCTION", "") or getattr(mod, "GRAPH_AGENT_INSTRUCTION", "")
    return GRAPH_DEFINITION, GRAPH_AGENT_INSTRUCTION

# ---------------------- small utils ----------------------
def sanitize_one_line_thought(s: str) -> str:
    if not isinstance(s, str): s = str(s)
    m = re.search(r'(?im)^\s*thought\s*:\s*(.*)$', s)
    core = m.group(1).strip() if m else s.strip()
    core = re.split(r'(?:\n|Action\s*:|Observation\s*:|Reflection\s*:)', core)[0].strip()
    return "Thought: " + core

def ensure_single_line_json(s: str) -> str:
    t = s.strip()
    t = re.sub(r'^\s*```[a-zA-Z0-9_-]*\s*', '', t)
    t = re.sub(r'\s*```\s*$', '', t)
    t = re.sub(r'^\s*(Action|动作|行动)\s*:\s*', '', t, flags=re.I)
    stack, start = [], None
    for i, ch in enumerate(t):
        if ch == '{':
            if not stack: start = i
            stack.append('{')
        elif ch == '}':
            if stack:
                stack.pop()
                if not stack and start is not None:
                    t = t[start:i+1]
                    break
    obj = json.loads(t)  # quick validation
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

def render_system(mode, full_instruction, include_graph_def, graph_def_text):
    parts = []
    if full_instruction:
        parts.append(full_instruction.strip())
    parts.append(PHASE_CONTRACTS[mode])
    if include_graph_def and graph_def_text:
        parts.append("Definition of the graph:\n" + graph_def_text.strip())
    return "\n\n".join(parts)

# ---------------------- context builders ----------------------
def gather_prev_obs(steps, upto_idx, n_prev_obs):
    obs = [s["observation"] for s in steps[:upto_idx] if "observation" in s]
    if n_prev_obs <= 0: return ""
    take = obs[-n_prev_obs:]
    if not take: return ""
    return "Latest Observation(s):\n" + "\n\n".join(take)

def gather_prev_ta(steps, upto_idx, n_prev_steps):
    if n_prev_steps <= 0:
        return ""
    start = max(0, upto_idx - n_prev_steps)
    lines = []
    for s in steps[start:upto_idx]:
        th = (s.get("thought") or "").strip()
        if th:
            lines.append(sanitize_one_line_thought(th))
        ac = (s.get("action") or "").strip()
        if ac:
            try:
                j = ensure_single_line_json(ac)
            except Exception:
                j = ac
            lines.append("Action: " + j)
    return "Recent Thought/Action:\n" + "\n".join(lines) if lines else ""

def gather_prev_interleaved(steps, upto_idx, n_prev_steps):
    """
    Strict chronological window of the last N steps BEFORE `upto_idx`,
    each step rendered as Thought -> Action -> Observation (if present).
    Also avoids duplicating the 'Observation:' prefix if it's already present.
    """
    start = max(0, upto_idx - n_prev_steps)
    rows = []
    for s in steps[start:upto_idx]:
        if s.get("thought"):
            rows.append(sanitize_one_line_thought(s["thought"]))
        if s.get("action"):
            try:
                j = ensure_single_line_json(s["action"])
            except Exception:
                j = s["action"].strip()
            rows.append("Action: " + j)
        if s.get("observation"):
            ob = (s["observation"] or "").strip()
            if ob.startswith("Observation:"):
                rows.append(ob)
            else:
                rows.append("Observation:\n" + ob)
    return "\n".join(rows).strip()

# ---------------------- failure detection ----------------------
_ERR_PATTERNS = [
    "error", "erro", "duplicate", "maybe_you_need_reverse", "invalid", "失败", "错误"
]

def _looks_like_error_text(text: str) -> bool:
    if not text: return False
    t = text.strip().lower()
    return any(p in t for p in _ERR_PATTERNS)

def _status_is_failed(s) -> bool:
    status = str(s.get("status", "")).lower()
    return status in {"failed", "error", "invalid"}

def is_failed_step(steps, idx: int) -> bool:
    """
    认为某一步是“失败步”的条件（任一满足）：
      1) 本步 observation 呈现错误提示（error/erro/duplicate/...）
      2) 下一步含 reflection / reflection_json（对上一动作进行反思/修正）
      3) 本步 status 显式为 failed/error/invalid
    """
    cur = steps[idx]
    if _status_is_failed(cur):
        return True
    if _looks_like_error_text(cur.get("observation", "")):
        return True
    if idx + 1 < len(steps):
        nxt = steps[idx + 1]
        if nxt.get("reflection") or nxt.get("reflection_json"):
            return True
    return False

# ---------------------- prompt assembly ----------------------
def build_user(question, prev_obs_block, prev_ta_block):
    parts = [f"Question: {question.strip()}"]
    if prev_obs_block:
        parts.append(prev_obs_block)
    if prev_ta_block:
        parts.append(prev_ta_block)
    return "\n\n".join(parts)

def build_user_interleaved(question, interleaved_block):
    parts = [f"Question: {question.strip()}"]
    if interleaved_block:
        parts.append(interleaved_block)
    return "\n\n".join(parts)

def extract_final(rec):
    finish_json = None
    final_answer_text = None
    for s in rec.get("steps", []):
        if "action" in s:
            try:
                obj = json.loads(ensure_single_line_json(s["action"]))
                if obj.get("name") == "Finish":
                    finish_json = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
                    args = obj.get("args", {})
                    if isinstance(args, dict) and "final answer" in args:
                        final_answer_text = str(args["final answer"])
            except Exception:
                pass
    return finish_json, final_answer_text

def redact_answer_leak(block: str, final_answer_text: str) -> str:
    if not block or not final_answer_text:
        return block or ""
    pat = re.compile(re.escape(final_answer_text), flags=re.I)
    safe_lines = [ln for ln in (block.splitlines() if block else []) if not pat.search(ln)]
    return "\n".join(safe_lines).strip()

def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as fp:
        for r in rows:
            fp.write(json.dumps(r, ensure_ascii=False) + "\n")

# ---------------------- main ----------------------
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True, help="NDJSON of trajectories with 'steps' list")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--prompt-py", required=False, default="", help="prompt module that defines GRAPH_DEFINITION and _GRAPH_AGENT_INSTRUCTION")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--modes", nargs="+", default=["thought","action","final_action"])
    ap.add_argument("--system-mode", choices=["thin","full"], default="thin")
    ap.add_argument("--include-graph-def", action="store_true")
    # windows
    ap.add_argument("--n-prev-obs", type=int, default=1, help="How many previous Observations to include when user-context=obs or obs+ta")
    ap.add_argument("--n-prev-ta", type=int, default=2, help="How many previous steps to include in Recent Thought/Action when user-context=obs+ta")
    ap.add_argument("--n-prev-steps", type=int, default=6, help="How many previous steps to include when user-context=interleaved")
    # user context mode
    ap.add_argument("--user-context", choices=["obs","obs+ta","interleaved"], default="obs")
    # leakage control
    ap.add_argument("--strict-anti-leak", action="store_true", help="Drop any sample whose assistant target or final answer appears in the user block")
    # NEW: 默认丢弃失败步的 thought/action 目标；想保留则传 --keep-failed
    ap.add_argument("--keep-failed", action="store_true", help="Keep failed steps' thought/action as training targets (NOT recommended).")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    GD, GAI = load_prompts(args.prompt_py)
    graph_def_text = GD.get(args.dataset, "")
    full_instruction = GAI if args.system_mode == "full" else ""

    buckets = {m: [] for m in args.modes}

    with open(args.traj, "r", encoding="utf-8") as fp:
        for line in fp:
            if not line.strip(): continue
            rec = json.loads(line)
            steps = rec.get("steps", [])
            if not isinstance(steps, list) or not steps: continue
            q = (rec.get("question") or "").strip()

            # -------- per-step samples --------
            for i, st in enumerate(steps):
                # build user context by mode（完全维持你原来的逻辑）
                if args.user_context == "interleaved":
                    prev_block = gather_prev_interleaved(steps, i, args.n_prev_steps)
                    user_for_thought = build_user_interleaved(q, prev_block)
                    user_for_action  = user_for_thought
                else:
                    prev_obs = gather_prev_obs(steps, i, args.n_prev_obs)
                    prev_ta  = gather_prev_ta(steps, i, args.n_prev_ta) if args.user_context == "obs+ta" else ""
                    user_for_thought = build_user(q, prev_obs, prev_ta)
                    user_for_action  = user_for_thought

                # 判定失败步（默认丢弃其 thought/action 目标）
                failed = is_failed_step(steps, i)

                # thought target（若是失败步，且未显式 --keep-failed，则跳过）
                if ("thought" in st) and ("thought" in args.modes) and (args.keep_failed or not failed):
                    sys_txt = render_system("thought", full_instruction, args.include_graph_def, graph_def_text)
                    tgt = sanitize_one_line_thought(st["thought"])
                    if not (args.strict_anti_leak and tgt in user_for_thought):
                        buckets["thought"].append({
                            "conversations":[
                                {"from":"system","value":sys_txt},
                                {"from":"user","value":user_for_thought},
                                {"from":"assistant","value":tgt}
                            ]
                        })

                # action target（若是失败步，且未显式 --keep-failed，则跳过）
                if ("action" in st) and ("action" in args.modes) and (args.keep_failed or not failed):
                    sys_txt = render_system("action", full_instruction, args.include_graph_def, graph_def_text)
                    try:
                        tgt = ensure_single_line_json(st["action"])
                    except Exception:
                        tgt = None
                    if tgt and not (args.strict_anti_leak and tgt in user_for_action):
                        buckets["action"].append({
                            "conversations":[
                                {"from":"system","value":sys_txt},
                                {"from":"user","value":user_for_action},
                                {"from":"assistant","value":tgt}
                            ]
                        })

                # reflection_thought 目标（上下文不变）
                if ("reflection" in st) and ("reflection_thought" in args.modes):
                    sys_txt = render_system("reflection_thought", full_instruction, args.include_graph_def, graph_def_text)
                    if args.user_context == "interleaved":
                        prev_block = gather_prev_interleaved(steps, i, args.n_prev_steps)
                        user_for_refl_th = build_user_interleaved(q, prev_block)
                    else:
                        prev_obs = gather_prev_obs(steps, i, args.n_prev_obs)
                        prev_ta  = gather_prev_ta(steps, i, args.n_prev_ta) if args.user_context == "obs+ta" else ""
                        user_for_refl_th = build_user(q, prev_obs, prev_ta)
                    tgt = "Thought: " + (st["reflection"] or "").strip()
                    if not (args.strict_anti_leak and tgt in user_for_refl_th):
                        buckets["reflection_thought"].append({
                            "conversations":[
                                {"from":"system","value":sys_txt},
                                {"from":"user","value":user_for_refl_th},
                                {"from":"assistant","value":tgt}
                            ]
                        })

                # reflection_action 目标（上下文不变）
                if ("reflection_json" in st) and ("reflection_action" in args.modes):
                    sys_txt = render_system("reflection_action", full_instruction, args.include_graph_def, graph_def_text)
                    if args.user_context == "interleaved":
                        prev_block = gather_prev_interleaved(steps, i, args.n_prev_steps)
                        user_for_refl_ac = build_user_interleaved(q, prev_block)
                    else:
                        prev_obs = gather_prev_obs(steps, i, args.n_prev_obs)
                        prev_ta  = gather_prev_ta(steps, i, args.n_prev_ta) if args.user_context == "obs+ta" else ""
                        user_for_refl_ac = build_user(q, prev_obs, prev_ta)
                    try:
                        rj = ensure_single_line_json(st["reflection_json"])
                    except Exception:
                        rj = None
                    if rj and not (args.strict_anti_leak and rj in user_for_refl_ac):
                        buckets["reflection_action"].append({
                            "conversations":[
                                {"from":"system","value":sys_txt},
                                {"from":"user","value":user_for_refl_ac},
                                {"from":"assistant","value":rj}
                            ]
                        })

            # -------- finals（单样本/记录） --------
            fin_json, fin_text = extract_final(rec)
            cutoff_idx = max(0, len(steps) - 2)

            if fin_text and "final_text" in args.modes:
                sys_txt = render_system("final_text", full_instruction, args.include_graph_def, graph_def_text)
                if args.user_context == "interleaved":
                    prev_block = gather_prev_interleaved(steps, cutoff_idx, args.n_prev_steps)
                    user_txt = build_user_interleaved(q, prev_block)
                else:
                    prev_obs = gather_prev_obs(steps, cutoff_idx, args.n_prev_obs)
                    prev_ta  = gather_prev_ta(steps, cutoff_idx, args.n_prev_ta) if args.user_context == "obs+ta" else ""
                    user_txt = build_user(q, prev_obs, prev_ta)
                user_txt = redact_answer_leak(user_txt, fin_text)
                tgt = fin_text
                leak = (tgt in user_txt) or re.search(re.escape(tgt), user_txt, re.I)
                if not (args.strict_anti_leak and leak):
                    buckets["final_text"].append({
                        "conversations":[
                            {"from":"system","value":sys_txt},
                            {"from":"user","value":user_txt},
                            {"from":"assistant","value":tgt}
                        ]
                    })

            if fin_json and "final_action" in args.modes:
                sys_txt = render_system("final_action", full_instruction, args.include_graph_def, graph_def_text)
                if args.user_context == "interleaved":
                    prev_block = gather_prev_interleaved(steps, cutoff_idx, args.n_prev_steps)
                    user_txt = build_user_interleaved(q, prev_block)
                else:
                    prev_obs = gather_prev_obs(steps, cutoff_idx, args.n_prev_obs)
                    prev_ta  = gather_prev_ta(steps, cutoff_idx, args.n_prev_ta) if args.user_context == "obs+ta" else ""
                    user_txt = build_user(q, prev_obs, prev_ta)
                fin_ans = ""
                try:
                    obj = json.loads(fin_json)
                    fin_ans = str(obj.get("args", {}).get("final answer", "")).strip()
                except Exception:
                    pass
                user_txt = redact_answer_leak(user_txt, fin_ans)
                tgt = fin_json
                leak = (tgt in user_txt) or (fin_ans and re.search(re.escape(fin_ans), user_txt, re.I))
                if not (args.strict_anti_leak and leak):
                    buckets["final_action"].append({
                        "conversations":[
                            {"from":"system","value":sys_txt},
                            {"from":"user","value":user_txt},
                            {"from":"assistant","value":tgt}
                        ]
                    })

    # -------- write out --------
    out_dir = Path(args.out_dir)
    for m, rows in buckets.items():
        if not rows: continue
        out = out_dir / f"sft_{m}.jsonl"
        with open(out, "w", encoding="utf-8") as fp:
            for r in rows:
                fp.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("Wrote modes:", {k: len(v) for k, v in buckets.items()})
    print("Out dir:", out_dir)

if __name__ == "__main__":
    main()
