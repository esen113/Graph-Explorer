#!/usr/bin/env python3
"""
Build "offline finish" jobs from existing TOT logs (no graph needed).

For each selected qid, this script:
  1) reads `<qid>_analysis.json` to get (qid/question/finished/score),
  2) reads `<qid>_full.txt` and extracts the *last* `=== PROMPT (...) ===` block (optional),
  3) appends a suffix that instructs the model to answer directly,
  4) writes a JSONL of jobs containing the final_prompt.

Typical usage (unfinished only):
  python scripts/build_offline_finish_jobs.py \
    --logs_dir outputs/qwen25_evidence_check_results/logs \
    --filter unfinished \
    --out_jsonl outputs/qwen25_evidence_check_results/offline_finish_jobs.jsonl

Question-only mode without logs (e.g. WebQSP.test.json):
  python scripts/build_offline_finish_jobs.py \
    --qa_file WebQSP.test.json \
    --sample_size 1000 --sample_seed 42 \
    --out_jsonl outputs/webqsp_guess_jobs_question_only.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


_PROMPT_HEADER_RE = re.compile(r"^=== PROMPT.*?===$", flags=re.M)
_RESPONSE_MARKER = "=== RESPONSE ==="


_SUFFIX_JSON_ARRAY = """You have no remaining reasoning/retrieval budget.
Ignore any previous instructions about actions/tools/JSON-actions.
Answer the question directly.

Output ONLY a JSON array of final answer strings, and nothing else.
- If multiple answers, include all of them.
- If the context explicitly contains the answer, prioritize it; otherwise use your best guess.

Example: ["Standard Chinese"]
"""

_SUFFIX_FINISH_JSON = """You have no remaining reasoning/retrieval budget.
Ignore any previous instructions about actions/tools/JSON-actions.
Answer the question directly.

Output exactly ONE line and nothing else:
{"name":"Finish","args":{"final answer":"<your answer>"}}
"""


def _iter_analysis_files(logs_dir: Path) -> Iterable[Path]:
    return sorted(logs_dir.glob("*_analysis.json"))


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                yield obj


def _load_qa_pairs(qa_file: Path) -> List[Dict[str, Any]]:
    """
    Load QA pairs from a JSON or JSONL file.

    Supported:
      - WebQSP: {"Questions":[{"QuestionId":..., "RawQuestion":...}, ...]}
      - Generic JSON list/dict containing (qid/id, question/RawQuestion/ProcessedQuestion).
    """
    if not qa_file.is_file():
        raise FileNotFoundError(f"--qa_file not found: {qa_file}")

    if qa_file.suffix.lower() == ".jsonl":
        rows: List[Dict[str, Any]] = []
        for obj in _iter_jsonl(qa_file):
            rows.append(obj)
        return rows

    obj = json.loads(qa_file.read_text(encoding="utf-8", errors="replace"))
    if isinstance(obj, dict):
        for key in ("Questions", "questions", "data"):
            val = obj.get(key)
            if isinstance(val, list):
                return [x for x in val if isinstance(x, dict)]
        return [obj]
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]
    raise ValueError(f"Unsupported JSON structure in --qa_file: {qa_file}")


def _get_qid_and_question(row: Dict[str, Any]) -> Tuple[str, str]:
    qid = (
        row.get("qid")
        or row.get("QuestionId")
        or row.get("QuestionID")
        or row.get("questionId")
        or row.get("id")
        or row.get("_id")
        or ""
    )
    question = row.get("question") or row.get("RawQuestion") or row.get("ProcessedQuestion") or row.get("Query") or ""
    return str(qid or "").strip(), str(question or "").strip()


def _load_json(path: Path) -> Dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return obj


def _extract_last_prompt_block(full_text: str) -> Optional[Tuple[str, str]]:
    """
    Returns (prompt_header_line, prompt_text) for the last prompt block.
    """
    matches = list(_PROMPT_HEADER_RE.finditer(full_text))
    if not matches:
        return None
    m = matches[-1]
    header = (m.group(0) or "").strip()

    start = m.end()
    while start < len(full_text) and full_text[start] in "\r\n":
        start += 1

    end = full_text.find(_RESPONSE_MARKER, start)
    if end < 0:
        end = len(full_text)
    prompt = full_text[start:end].strip()
    return header, prompt


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _pick_suffix(mode: str, suffix_file: Optional[Path]) -> str:
    if suffix_file is not None:
        return suffix_file.read_text(encoding="utf-8", errors="replace").strip() + "\n"
    if mode == "finish_json":
        return _SUFFIX_FINISH_JSON
    return _SUFFIX_JSON_ARRAY


def _should_keep(summary: Dict[str, Any], filt: str) -> bool:
    finished = bool(summary.get("finished", False))
    score = summary.get("score", None)
    try:
        score_f = float(score) if score is not None else None
    except Exception:
        score_f = None

    if filt == "all":
        return True
    if filt == "unfinished":
        return not finished
    if filt == "wrong":
        return finished and (score_f is not None) and score_f < 0.5
    if filt == "need_fix":
        if not finished:
            return True
        return (score_f is not None) and score_f < 0.5
    raise ValueError(f"Unknown filter: {filt}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs_dir", type=Path, default=None, help="Directory containing *_analysis.json and *_full.txt.")
    ap.add_argument("--qa_file", type=Path, default=None, help="Optional: build jobs from a QA JSON/JSONL file (no logs needed).")
    ap.add_argument("--sample_size", type=int, default=None, help="Optional: sample N questions from --qa_file.")
    ap.add_argument("--sample_seed", type=int, default=42, help="Seed for --sample_size sampling.")
    ap.add_argument(
        "--filter",
        choices=["unfinished", "wrong", "need_fix", "all"],
        default="unfinished",
        help="Which samples to include (based on summary.finished/summary.score).",
    )
    ap.add_argument(
        "--prompt_mode",
        choices=["with_context", "question_only"],
        default="with_context",
        help=(
            "How to build final_prompt: "
            "'with_context' uses the last prompt extracted from *_full.txt; "
            "'question_only' ignores *_full.txt and uses only 'Question: ...'."
        ),
    )
    ap.add_argument(
        "--suffix_mode",
        choices=["json_array", "finish_json"],
        default="json_array",
        help="How to instruct the model to answer in offline finish.",
    )
    ap.add_argument(
        "--suffix_file",
        type=Path,
        default=None,
        help="Optional: override suffix from a text file.",
    )
    ap.add_argument(
        "--repeat_question",
        action="store_true",
        help="Repeat the question near the end (helps recency/clipping for long prompts).",
    )
    ap.add_argument(
        "--clip_chars",
        type=int,
        default=None,
        help="Optional: clip final_prompt to this many characters (keep head, drop tail of last_prompt; suffix stays).",
    )
    ap.add_argument("--out_jsonl", type=Path, required=True, help="Output JSONL path.")
    ap.add_argument("--max_items", type=int, default=None, help="Optional cap for debugging.")
    args = ap.parse_args()

    logs_dir: Optional[Path] = args.logs_dir
    qa_file: Optional[Path] = args.qa_file

    if logs_dir is None and qa_file is None:
        raise SystemExit("Provide either --logs_dir (logs mode) or --qa_file (QA mode).")
    if logs_dir is not None and not logs_dir.is_dir():
        raise SystemExit(f"--logs_dir is not a directory: {logs_dir}")

    # In QA mode, default to question_only (since *_full.txt does not exist).
    if qa_file is not None and args.prompt_mode == "with_context":
        args.prompt_mode = "question_only"

    suffix = _pick_suffix(args.suffix_mode, args.suffix_file)

    out_lines: List[Dict[str, Any]] = []
    missing_full = 0
    missing_prompt = 0
    missing_question = 0
    kept = 0
    total = 0

    if qa_file is not None:
        import random

        rows = _load_qa_pairs(qa_file)
        total = len(rows)
        if args.sample_size is not None and args.sample_size > 0 and len(rows) > args.sample_size:
            rnd = random.Random(int(args.sample_seed))
            rows = rnd.sample(rows, int(args.sample_size))

        for row in rows:
            qid, question = _get_qid_and_question(row)
            if not qid:
                continue
            if not question:
                missing_question += 1
                continue

            finished = False
            score = None
            header = "=== PROMPT (question_only) ==="
            last_prompt = f"Question: {question}"
            full_path = ""
            apath = ""

            question_tail = ""
            if args.repeat_question and question:
                question_tail = f"Question: {question}\n\n"

            tail = (question_tail + suffix.strip() + "\n").lstrip()

            clip_chars = int(args.clip_chars) if args.clip_chars is not None else None
            if clip_chars is not None and clip_chars > 0:
                if len(tail) >= clip_chars:
                    final_prompt = tail[:clip_chars]
                else:
                    keep = max(0, clip_chars - len(tail) - 2)
                    head = last_prompt.rstrip()[:keep].rstrip()
                    final_prompt = (head + "\n\n" if head else "") + tail
            else:
                final_prompt = last_prompt.rstrip() + "\n\n" + tail

            out_lines.append(
                {
                    "qid": qid,
                    "question": question,
                    "orig_finished": finished,
                    "orig_score": score,
                    "analysis_path": apath,
                    "full_path": full_path,
                    "qa_file": str(qa_file),
                    "last_prompt_header": header,
                    "last_prompt": last_prompt,
                    "suffix_mode": args.suffix_mode,
                    "suffix": suffix,
                    "repeat_question": bool(args.repeat_question),
                    "clip_chars": args.clip_chars,
                    "final_prompt": final_prompt,
                }
            )
            kept += 1
            if args.max_items and kept >= args.max_items:
                break
    else:
        assert logs_dir is not None

        for apath in _iter_analysis_files(logs_dir):
            total += 1
            try:
                obj = _load_json(apath)
            except Exception:
                continue
            summary = obj.get("summary") or {}
            if not isinstance(summary, dict):
                continue
            if not _should_keep(summary, args.filter):
                continue

            qid = str(summary.get("qid") or "").strip()
            if not qid:
                continue

            question = str(summary.get("question") or "").strip()
            finished = bool(summary.get("finished", False))
            score = summary.get("score", None)

            header = ""
            last_prompt = ""

            if args.prompt_mode == "with_context":
                full_path = logs_dir / f"{qid}_full.txt"
                if not full_path.is_file():
                    missing_full += 1
                    continue

                block = _extract_last_prompt_block(_read_text(full_path))
                if block is None:
                    missing_prompt += 1
                    continue
                header, last_prompt = block
                if not last_prompt.strip():
                    missing_prompt += 1
                    continue
            else:
                full_path = logs_dir / f"{qid}_full.txt"
                if not question:
                    missing_question += 1
                    continue
                header = "=== PROMPT (question_only) ==="
                last_prompt = f"Question: {question}"

            question_tail = ""
            if args.repeat_question and question:
                question_tail = f"Question: {question}\n\n"

            tail = (question_tail + suffix.strip() + "\n").lstrip()

            clip_chars = int(args.clip_chars) if args.clip_chars is not None else None
            if clip_chars is not None and clip_chars > 0:
                if len(tail) >= clip_chars:
                    final_prompt = tail[:clip_chars]
                else:
                    keep = max(0, clip_chars - len(tail) - 2)
                    head = last_prompt.rstrip()[:keep].rstrip()
                    final_prompt = (head + "\n\n" if head else "") + tail
            else:
                final_prompt = last_prompt.rstrip() + "\n\n" + tail
            out_lines.append(
                {
                    "qid": qid,
                    "question": question,
                    "orig_finished": finished,
                    "orig_score": score,
                    "analysis_path": str(apath),
                    "full_path": str(full_path),
                    "last_prompt_header": header,
                    "last_prompt": last_prompt,
                    "suffix_mode": args.suffix_mode,
                    "suffix": suffix,
                    "repeat_question": bool(args.repeat_question),
                    "clip_chars": args.clip_chars,
                    "final_prompt": final_prompt,
                }
            )
            kept += 1
            if args.max_items and kept >= args.max_items:
                break

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for row in out_lines:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if logs_dir is not None:
        print(f"logs_dir={logs_dir}")
        print(f"filter={args.filter} prompt_mode={args.prompt_mode} suffix_mode={args.suffix_mode}")
        print(f"analysis_total={total}")
    else:
        print(f"qa_file={qa_file}")
        print(f"prompt_mode={args.prompt_mode} suffix_mode={args.suffix_mode} sample_size={args.sample_size} sample_seed={args.sample_seed}")
        print(f"qa_total={total}")
    print(f"jobs_written={kept} -> {args.out_jsonl}")
    if missing_full:
        print(f"missing_full_txt={missing_full}")
    if missing_prompt:
        print(f"missing_prompt_block={missing_prompt}")
    if missing_question:
        print(f"missing_question={missing_question}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
