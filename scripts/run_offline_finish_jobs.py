#!/usr/bin/env python3
"""
Run "offline finish" jobs: feed final_prompt to an LLM and write a predictions JSONL.

Input JSONL rows are produced by `scripts/build_offline_finish_jobs.py` and must contain:
  - qid
  - question
  - final_prompt

Output JSONL is compatible with `scripts/eval_hit1_from_mid_labels.py`:
  - qid
  - question
  - model_answer   (stored as a JSON array string when possible)
  - finished       (True iff we extracted a non-empty answer)
  - is_fallback    (always True)

Example:
  python scripts/run_offline_finish_jobs.py \
    --in_jsonl outputs/qwen25_evidence_check_results/offline_finish_jobs.jsonl \
    --out_jsonl outputs/qwen25_evidence_check_results/offline_finish_preds_qwen25.jsonl \
    --backend hf_chat \
    --model_path /path/to/Qwen2.5-7B-Instruct \
    --lora_dir /path/to/lora --peft_subfolder step_000030_upload
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


def _iter_jsonl(path: Path) -> Iterable[Tuple[int, Dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                continue
            yield ln, obj


def _load_existing_qids(path: Path) -> Set[str]:
    if not path.is_file():
        return set()
    out: Set[str] = set()
    for _, obj in _iter_jsonl(path):
        qid = str(obj.get("qid") or "").strip()
        if qid:
            out.add(qid)
    return out


def _as_str_list(x: Any) -> List[str]:
    if x is None:
        return []
    if isinstance(x, str):
        s = x.strip()
        return [s] if s else []
    if isinstance(x, (list, tuple)):
        out: List[str] = []
        for it in x:
            if it is None:
                continue
            s = str(it).strip()
            if s:
                out.append(s)
        return out
    return [str(x).strip()] if str(x).strip() else []


def _dedup_preserve(xs: List[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for x in xs:
        k = x.strip()
        if not k:
            continue
        if k in seen:
            continue
        seen.add(k)
        out.append(k)
    return out


def _split_fallback_text(s: str) -> List[str]:
    # Used only when model didn't follow JSON-array instruction.
    if not s:
        return []
    s = s.strip()
    s = re.sub(r"^\\s*(Answer|答案)\\s*[:：]\\s*", "", s, flags=re.I).strip()
    if not s:
        return []
    # If it's one line with commas, split; else keep lines.
    if "\n" in s:
        parts = [p.strip() for p in s.splitlines() if p.strip()]
    else:
        parts = re.split(r"[,，;；\\|、]+", s)
        parts = [p.strip() for p in parts if p.strip()]
    return parts[:256]


def _extract_answer_list(raw: str) -> Tuple[List[str], str]:
    """
    Return (answers, mode).
    answers is a list[str] (possibly empty).
    """
    raw = str(raw or "").strip()
    if not raw:
        return [], "empty"

    # Import here so this script can be used for "dry_run" without transformers installed.
    from tot.utils.json_fallback import safe_json_loads  # type: ignore

    try:
        obj = safe_json_loads(raw)
    except Exception:
        obj = None

    # JSON array: preferred.
    if isinstance(obj, list):
        answers = _dedup_preserve(_as_str_list(obj))
        return answers, "json_array"

    # Finish JSON object.
    if isinstance(obj, dict) and str(obj.get("name") or "").strip() == "Finish":
        args = obj.get("args") or {}
        if isinstance(args, dict):
            ans = args.get("final answer") or args.get("final_answer") or args.get("answer")
        else:
            ans = args
        answers = _dedup_preserve(_split_fallback_text(str(ans or "")))
        return answers, "finish_json"

    # Generic dict with "A" (some templates).
    if isinstance(obj, dict):
        ans = obj.get("A") or obj.get("answer") or obj.get("final_answer") or obj.get("final answer")
        answers = _dedup_preserve(_as_str_list(ans))
        if answers:
            return answers, "dict_answer"

    # Text fallback.
    answers = _dedup_preserve(_split_fallback_text(raw))
    return answers, "text"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_jsonl", type=Path, required=True, help="Jobs JSONL from build_offline_finish_jobs.py")
    ap.add_argument("--out_jsonl", type=Path, required=True, help="Output predictions JSONL")
    ap.add_argument("--backend", choices=["hf_chat", "hf_local", "openai"], default="hf_chat")
    ap.add_argument("--model_path", type=str, default=None, help="HF model path (required for hf_* backends)")
    ap.add_argument("--openai_api_key", type=str, default=None, help="OpenAI API key (openai backend only)")
    ap.add_argument("--llm_version", type=str, default=None, help="OpenAI model name (openai backend only)")
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--lora_dir", type=str, default=None)
    ap.add_argument("--peft_subfolder", type=str, default=None)
    ap.add_argument("--peft_revision", type=str, default=None)
    ap.add_argument("--merge_lora", action="store_true")
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--do_sample", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--resume", action="store_true", default=True, help="Skip qids already in out_jsonl.")
    ap.add_argument("--no_resume", action="store_true", help="Disable resume mode.")
    ap.add_argument("--dry_run", action="store_true", help="Only print how many jobs, do not load model.")
    args = ap.parse_args()

    if args.no_resume:
        args.resume = False

    if args.backend in {"hf_chat", "hf_local"} and not args.model_path:
        raise SystemExit("--model_path is required for hf_chat/hf_local")
    if args.backend == "openai" and not args.openai_api_key:
        raise SystemExit("--openai_api_key is required for openai backend")

    jobs = list(_iter_jsonl(args.in_jsonl))
    print(f"jobs={len(jobs)} from {args.in_jsonl}")

    done_qids: Set[str] = set()
    if args.resume and args.out_jsonl.is_file():
        done_qids = _load_existing_qids(args.out_jsonl)
        print(f"resume: existing={len(done_qids)} in {args.out_jsonl}")

    if args.dry_run:
        remain = sum(1 for _, j in jobs if str(j.get("qid") or "").strip() and str(j.get("qid") or "").strip() not in done_qids)
        print(f"dry_run: remaining={remain}")
        return 0

    from tot.llm_factory import get_llm  # type: ignore

    if args.backend == "openai":
        llm = get_llm(
            "openai",
            api_key=args.openai_api_key,
            model=args.llm_version or os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        )
    elif args.backend == "hf_local":
        llm = get_llm(
            "hf_local",
            model_path=args.model_path,
            load_in_4bit=args.load_in_4bit,
            lora_dir=args.lora_dir,
            peft_subfolder=args.peft_subfolder,
            peft_revision=args.peft_revision,
            merge_lora=args.merge_lora,
            save_merged_to=None,
        )
    else:
        llm = get_llm(
            "hf_chat",
            model_path=args.model_path,
            load_in_4bit=args.load_in_4bit,
            lora_dir=args.lora_dir,
            peft_subfolder=args.peft_subfolder,
            peft_revision=args.peft_revision,
            merge_lora=args.merge_lora,
            save_merged_to=None,
        )

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    f_out = args.out_jsonl.open("a", encoding="utf-8")
    wrote = 0
    t0 = time.time()

    try:
        for ln, job in jobs:
            qid = str(job.get("qid") or "").strip()
            if not qid:
                continue
            if qid in done_qids:
                continue
            prompt = str(job.get("final_prompt") or "").strip()
            if not prompt:
                continue

            # Call LLM
            gen_kw = dict(max_new_tokens=int(args.max_new_tokens))
            if args.do_sample:
                gen_kw.update(do_sample=True, temperature=float(args.temperature), top_p=float(args.top_p))
            raw = llm.invoke(prompt, **gen_kw)  # type: ignore[arg-type]

            answers, mode = _extract_answer_list(raw)
            finished = bool(answers)
            model_answer = json.dumps(answers, ensure_ascii=False) if answers else ""

            out_row = {
                "qid": qid,
                "question": job.get("question", ""),
                "model_answer": model_answer,
                "finished": finished,
                "is_fallback": True,
                "extract_mode": mode,
                "raw_output": str(raw),
                "source_full_path": job.get("full_path", ""),
            }
            f_out.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            f_out.flush()
            wrote += 1

            if wrote % 20 == 0:
                dt = time.time() - t0
                print(f"done={wrote} elapsed={dt:.1f}s last_qid={qid} mode={mode} finished={finished}")
    finally:
        f_out.close()

    print(f"wrote={wrote} -> {args.out_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

