
# -*- coding: utf-8 -*-
"""
Convert graph-agent trajectories into clean SFT datasets (ShareGPT format).

New in v2:
- Reflection is split into two phases: reflection_thought and reflection_action
- Final supports two outputs: final_text (plain-text final answer) and final_action (single-line Finish JSON)

Input:
- A "prompt" python file that defines:
    GRAPH_DEFINITION: Dict[str, str]
    _GRAPH_AGENT_INSTRUCTION: str   (optional; can be absent)
- NDJSON (one problem per line):
    {
      "dataset": "biomedical" | "maple" | ... (optional; can also be given by CLI --dataset)
      "question": "...",        # optional if can be parsed from trace
      "trace": "raw text with Question:/Thought:/Action:/Observation:/Reflection: ..."
        OR
      "steps": [ { "thought": "...",
                   "action": "{...}",
                   "observation": "...",
                   "reflection": "...",
                   "reflection_json": "{...}" }, ... ]
    }

CLI:
    python build_sft_from_traces.py \
      --prompt-py path/to/graph_prompts.py \
      --traj /path/to/traces.jsonl \
      --dataset biomedical \
      --out-dir ./out_sft \
      --modes action final_action reflection_thought reflection_action thought \
      --include-graph-def \
      --system-mode thin \
      --n-prev-obs 1

Outputs (depending on --modes):
    sft_thought.jsonl
    sft_action.jsonl
    sft_reflection_thought.jsonl
    sft_reflection_action.jsonl
    sft_final_text.jsonl
    sft_final_action.jsonl
"""

import os, json, re, sys, argparse, importlib.util
from typing import List, Dict, Any, Optional

ALLOWED_ACTIONS = {"RetrieveNode","Hop","NodeFeature","Finish"}

# ---------- utils ----------

def load_prompt_module(path: str):
    spec = importlib.util.spec_from_file_location("graph_prompts_module", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load prompt module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def as_one_line_json(js_text: str) -> str:
    """Strip code fences / prefixes and return canonical 1-line JSON string."""
    s = js_text.strip()
    # strip "Action:" or other prefixes
    if s.lower().startswith("action:"):
        s = s.split(":", 1)[1].strip()
    # strip backticks fences
    s = s.strip().strip("`").strip()
    # find first '{' and last '}'
    start = s.find("{"); end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        s = s[start:end+1]
    obj = json.loads(s)
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

def parse_trace_to_steps(raw: str) -> Dict[str, Any]:
    """Parse plain text trace into question/steps/final_answer."""
    lines = raw.splitlines()
    patt_q  = re.compile(r"^\s*Question:\s*(.*)$", re.I)
    patt_th = re.compile(r"^\s*Thought:\s*(.*)$", re.I)
    patt_ac = re.compile(r"^\s*Action:\s*(.*)$", re.I)
    patt_rf = re.compile(r"^\s*Reflection:\s*(.*)$", re.I)
    patt_ob = re.compile(r"^\s*Observation:\s*(.*)$", re.I)

    question = None
    steps = []
    cur = None
    i = 0
    while i < len(lines):
        line = lines[i]

        m = patt_q.match(line)
        if m and question is None:
            question = m.group(1).strip(); i+=1; continue

        m = patt_th.match(line)
        if m:
            if cur and any(cur.get(k) for k in ("thought","action","observation","reflection","reflection_json")):
                steps.append(cur)
            cur = {"thought": m.group(1).strip(), "action": None, "observation": None, "reflection": None, "reflection_json": None}
            i+=1; continue

        m = patt_ac.match(line)
        if m:
            if cur is None:
                cur = {"thought": None, "action": None, "observation": None, "reflection": None, "reflection_json": None}
            buf = m.group(1)
            # balance braces
            def bal(s): return s.count("{") - s.count("}")
            b = bal(buf); j = i+1
            while b>0 and j<len(lines):
                nxt = lines[j]
                if patt_th.match(nxt) or patt_ob.match(nxt) or patt_rf.match(nxt) or patt_q.match(nxt):
                    break
                buf += "\n"+nxt; b = bal(buf); j+=1
            try:
                cur["action"] = as_one_line_json(buf)
            except Exception:
                cur["action"] = None
            i = j; continue

        m = patt_ob.match(line)
        if m:
            obs_lines = [m.group(1)]; j=i+1
            while j<len(lines):
                nxt = lines[j]
                if patt_th.match(nxt) or patt_ac.match(nxt) or patt_rf.match(nxt) or patt_q.match(nxt):
                    break
                obs_lines.append(nxt); j+=1
            obs = "\n".join(obs_lines).strip()
            if cur is None: cur = {"thought": None, "action": None, "observation": obs, "reflection": None, "reflection_json": None}
            else: cur["observation"] = obs
            i = j; continue

        m = patt_rf.match(line)
        if m:
            if cur is None:
                cur = {"thought": None, "action": None, "observation": None, "reflection": None, "reflection_json": None}
            cur["reflection"] = m.group(1).strip()
            j = i+1
            # try take the next JSON line if present
            if j<len(lines):
                buf = lines[j]
                if "{" in buf and "}" in buf:
                    try:
                        cur["reflection_json"] = as_one_line_json(buf); j+=1
                    except Exception:
                        pass
            i = j; continue

        i+=1

    if cur and any(cur.get(k) for k in ("thought","action","observation","reflection","reflection_json")):
        steps.append(cur)

    # extract final answer and finish JSON
    final_ans = None
    final_json = None
    for st in reversed(steps):
        if st.get("action"):
            try:
                obj = json.loads(st["action"])
                if obj.get("name") == "Finish":
                    args = obj.get("args", {})
                    final_ans = args.get("final answer") or args.get("final_answer")
                    final_json = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
                    break
            except Exception:
                pass

    return {"question": question, "steps": steps, "final_answer": final_ans, "final_json": final_json}

# ---------- builders ----------

def build_system_text(phase: str, system_mode: str, include_graph_def: bool, graph_def: Optional[str], instruction: Optional[str]) -> str:
    """phase in: thought | action | reflection_thought | reflection_action | final_text | final_action"""
    base = []
    if system_mode == "full" and instruction:
        base.append(instruction.strip())
    elif system_mode == "medium" and instruction:
        lines = [ln for ln in instruction.strip().splitlines() if ln.strip()]
        base.append("\n".join(lines[:20]))

    if phase == "thought":
        base.append("Output exactly ONE line: 'Thought: <...>'. No JSON/Action/Observation, no code fences.")
    elif phase == "action":
        base.append("Output exactly ONE JSON object on a single line (no prefixes, no code fences). Allowed names: RetrieveNode | Hop | NodeFeature | Finish.")
    elif phase == "reflection_thought":
        base.append("Output exactly ONE line Thought (reflection): why the last step failed and the smallest next fix. Do NOT output JSON.")
    elif phase == "reflection_action":
        base.append("Output exactly ONE corrected Action JSON on a single line (no prefixes, no code fences). Allowed: RetrieveNode | Hop | NodeFeature | Finish. Make the smallest change; do not repeat any previous action signature.")
    elif phase == "final_text":
        base.append("Output ONLY the final answer as plain text (no explanation).")
    elif phase == "final_action":
        base.append("Output exactly ONE Finish JSON on a single line (no prefixes, no code fences), e.g. {\"name\":\"Finish\",\"args\":{\"final answer\":\"...\"}}.")

    if include_graph_def and graph_def:
        base.append("Definition of the graph:\n" + graph_def.strip())
    return "\n".join(base).strip()

def build_user_text(problem_q: str, ctx_obs: Optional[str], extra_ctx: Optional[str] = None) -> str:
    parts = []
    if problem_q: parts.append(f"Question: {problem_q.strip()}")
    if extra_ctx: parts.append(extra_ctx.strip())
    if ctx_obs: parts.append("Latest Observation:\n" + ctx_obs.strip())
    return "\n\n".join(parts).strip()

def make_sharegpt_record(system_text: str, user_text: str, assistant_text: str) -> Dict[str, Any]:
    return {"conversations": [
        {"from": "system", "value": system_text},
        {"from": "user", "value": user_text},
        {"from": "assistant", "value": assistant_text}
    ]}

def build_datasets_for_problem(
    prob: Dict[str, Any],
    sys_conf: Dict[str, Any]
) -> Dict[str, list]:
    out = {
        "thought": [],
        "action": [],
        "reflection_thought": [],
        "reflection_action": [],
        "final_text": [],
        "final_action": [],
    }
    question = prob.get("question") or ""
    steps = prob.get("steps") or []

    n_prev_obs = int(sys_conf.get("n_prev_obs", 1))
    prev_obs_buffer: List[str] = []

    # rolling steps
    for idx, st in enumerate(steps):
        # Thought
        if st.get("thought"):
            sys_text = build_system_text("thought", sys_conf["system_mode"], sys_conf["include_graph_def"], sys_conf["graph_def"], sys_conf["instruction"])
            ctx_obs = "\n\n".join(prev_obs_buffer[-n_prev_obs:]) if prev_obs_buffer and n_prev_obs>0 else None
            user_text = build_user_text(question, ctx_obs)
            asst_text = "Thought: " + st["thought"].strip()
            out["thought"].append(make_sharegpt_record(sys_text, user_text, asst_text))

        # Action
        if st.get("action"):
            try:
                obj = json.loads(st["action"])
                if obj.get("name") in ALLOWED_ACTIONS:
                    sys_text = build_system_text("action", sys_conf["system_mode"], sys_conf["include_graph_def"], sys_conf["graph_def"], sys_conf["instruction"])
                    ctx_obs = "\n\n".join(prev_obs_buffer[-n_prev_obs:]) if prev_obs_buffer and n_prev_obs>0 else None
                    user_text = build_user_text(question, ctx_obs)
                    asst_text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
                    out["action"].append(make_sharegpt_record(sys_text, user_text, asst_text))
            except Exception:
                pass

        # Reflection -> split into thought & action
        if st.get("reflection"):
            sys_text = build_system_text("reflection_thought", sys_conf["system_mode"], sys_conf["include_graph_def"], sys_conf["graph_def"], sys_conf["instruction"])
            ctx_obs = "\n\n".join(prev_obs_buffer[-n_prev_obs:]) if prev_obs_buffer and n_prev_obs>0 else None
            user_text = build_user_text(question, ctx_obs, extra_ctx="The last action failed; reflect and describe the minimal fix.")
            asst_text = "Thought: " + st["reflection"].strip()
            out["reflection_thought"].append(make_sharegpt_record(sys_text, user_text, asst_text))

        if st.get("reflection_json"):
            try:
                rj = json.loads(st["reflection_json"])
                if rj.get("name") in ALLOWED_ACTIONS:
                    sys_text = build_system_text("reflection_action", sys_conf["system_mode"], sys_conf["include_graph_def"], sys_conf["graph_def"], sys_conf["instruction"])
                    ctx_obs = "\n\n".join(prev_obs_buffer[-n_prev_obs:]) if prev_obs_buffer and n_prev_obs>0 else None
                    user_text = build_user_text(question, ctx_obs, extra_ctx="Now output the corrected Action JSON (single line).")
                    asst_text = json.dumps(rj, ensure_ascii=False, separators=(",", ":"))
                    out["reflection_action"].append(make_sharegpt_record(sys_text, user_text, asst_text))
            except Exception:
                pass

        # Update observation buffer
        if st.get("observation"):
            prev_obs_buffer.append(st["observation"].strip())

    # Final variants
    if prob.get("final_answer"):
        sys_text = build_system_text("final_text", sys_conf["system_mode"], sys_conf["include_graph_def"], sys_conf["graph_def"], sys_conf["instruction"])
        user_text = build_user_text(question, None)
        out["final_text"].append(make_sharegpt_record(sys_text, user_text, prob["final_answer"].strip()))

    if prob.get("final_json"):
        try:
            obj = json.loads(prob["final_json"])
            sys_text = build_system_text("final_action", sys_conf["system_mode"], sys_conf["include_graph_def"], sys_conf["graph_def"], sys_conf["instruction"])
            user_text = build_user_text(question, None)
            asst_text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
            out["final_action"].append(make_sharegpt_record(sys_text, user_text, asst_text))
        except Exception:
            pass

    return out

# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description="Convert graph-agent trajectories to ShareGPT SFT datasets (v2).")
    ap.add_argument("--prompt-py", required=True, help="Path to the prompt python file (defines GRAPH_DEFINITION, optional _GRAPH_AGENT_INSTRUCTION).")
    ap.add_argument("--traj", required=True, help="Path to NDJSON file. One problem per line; each line has 'dataset' and either 'trace' or 'steps'.")
    ap.add_argument("--dataset", default=None, help="Dataset key in GRAPH_DEFINITION (fallback if a record does not have dataset).")
    ap.add_argument("--out-dir", required=True, help="Output directory to save JSONLs.")
    ap.add_argument("--modes", nargs="+", default=["action","final_action"], choices=[
        "thought","action","reflection_thought","reflection_action","final_text","final_action","reflection"  # 'reflection' kept for backward compat (ignored)
    ], help="Which datasets to emit.")
    ap.add_argument("--n-prev-obs", type=int, default=1, help="How many previous Observation blocks to include in user context (0=none).")
    ap.add_argument("--include-graph-def", action="store_true", help="Include GRAPH_DEFINITION text into system.")
    ap.add_argument("--system-mode", choices=["thin","medium","full"], default="thin", help="How much instruction text to include into system (thin=short constraints).")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    mod = load_prompt_module(args.prompt_py)
    GRAPH_DEFINITION = getattr(mod, "GRAPH_DEFINITION", {})
    INSTRUCTION = getattr(mod, "_GRAPH_AGENT_INSTRUCTION", "").strip() or None

    sys_conf = {
        "include_graph_def": bool(args.include_graph_def),
        "system_mode": args.system_mode,
        "instruction": INSTRUCTION,
        "n_prev_obs": int(args.n_prev_obs),
        "graph_def": None,  # per sample fill
    }

    out_streams = {}
    def get_out(name: str):
        if name not in out_streams:
            path = os.path.join(args.out_dir, f"sft_{name}.jsonl")
            out_streams[name] = open(path, "w", encoding="utf-8")
        return out_streams[name]

    # read NDJSON
    with open(args.traj, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                rec = json.loads(line)
            except Exception:
                # assume raw trace (single record file)
                rec = {"dataset": args.dataset, "trace": line}

            dataset = rec.get("dataset") or args.dataset
            graph_def = GRAPH_DEFINITION.get(dataset or "", "")
            sys_conf["graph_def"] = graph_def

            # parse into steps if needed
            if "steps" in rec and isinstance(rec["steps"], list):
                prob = {"dataset": dataset, "question": rec.get("question"), "steps": rec["steps"]}
                # try fill final from steps
                final_ans = None; final_json = None
                for st in reversed(rec["steps"]):
                    a = st.get("action")
                    if not a: continue
                    try:
                        obj = json.loads(a)
                        if obj.get("name") == "Finish":
                            args_ = obj.get("args", {})
                            final_ans = args_.get("final answer") or args_.get("final_answer")
                            final_json = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
                            break
                    except Exception:
                        pass
                prob["final_answer"] = final_ans
                prob["final_json"] = final_json
            else:
                parsed = parse_trace_to_steps(rec.get("trace",""))
                prob = {"dataset": dataset, **parsed}

            built = build_datasets_for_problem(prob, sys_conf)

            # write
            for m in args.modes:
                if m == "reflection":  # deprecated two-line; ignore
                    continue
                for obj in built.get(m, []):
                    get_out(m).write(json.dumps(obj, ensure_ascii=False) + "\n")

    for fp in out_streams.values():
        fp.close()

if __name__ == "__main__":
    main()
