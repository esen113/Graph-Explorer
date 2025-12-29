#!/usr/bin/env python3
"""
Hybrid deterministic Hit@1 evaluation for WebQSP:

  1) For literal gold answers (years/numbers/dates), do EM-style matching.
  2) If no literal match, and the question has gold entity answers,
     match prediction text against any label/alias of any gold entity ID,
     using a cached {fb_id -> labels[]} map built by `build_webqsp_mid_label_map.py`.

This is intended to mirror CWQ's "mid-label" evaluation, while handling WebQSP
literal answers cleanly.

Example:
  export FREEBASE_SPARQL_URL='http://localhost:3010/sparql?default-graph-uri=http://freebase.com'
  python scripts/build_webqsp_mid_label_map.py \
    --webqsp_file WebQSP.test.json \
    --out outputs/webqsp_test_mid_labels.json

  python scripts/eval_hit1_webqsp_hybrid.py \
    --webqsp_file WebQSP.test.json \
    --pred_jsonl /path/to/webqsp_predictions.jsonl \
    --mid_labels outputs/webqsp_test_mid_labels.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


try:
    from scripts.eval_hit1_from_mid_labels import (  # type: ignore
        _contains_label,
        _match_hit1,
        _normalize_text,
    )
except Exception:
    from eval_hit1_from_mid_labels import (  # type: ignore
        _contains_label,
        _match_hit1,
        _normalize_text,
    )

_SPLIT_SEPS = ["\n", ";", "|", "；", "、", "•", "·"]


def _json_answer_candidates(obj: Dict[str, Any]) -> List[str]:
    def _strings_from(v: Any) -> List[str]:
        if isinstance(v, str):
            s = v.strip()
            return [s] if s else []
        if isinstance(v, list):
            out: List[str] = []
            for x in v:
                if isinstance(x, str) and x.strip():
                    out.append(x.strip())
            return out
        return []

    for k in ("final answer", "final_answer", "answer", "Answer", "final", "result"):
        out = _strings_from(obj.get(k))
        if out:
            return out

    args = obj.get("args")
    if isinstance(args, dict):
        for k in ("final answer", "final_answer", "answer", "Answer", "final", "result"):
            out = _strings_from(args.get(k))
            if out:
                return out

    a = obj.get("A")
    if isinstance(a, dict):
        for k in ("Answer", "answer", "final_answer", "final answer", "result"):
            out = _strings_from(a.get(k))
            if out:
                return out

    return []


def _extract_pred_candidates(pred: Any) -> List[str]:
    if pred is None:
        return []
    if isinstance(pred, list):
        out: List[str] = []
        for x in pred:
            if isinstance(x, str) and x.strip():
                out.append(x.strip())
        return out[:256]
    if isinstance(pred, dict):
        out = _json_answer_candidates(pred)
        return out[:256]

    text = str(pred).strip()
    if not text:
        return []
    # JSON array-of-strings
    if text.startswith("[") and text.endswith("]"):
        try:
            obj = json.loads(text)
            if isinstance(obj, list):
                out: List[str] = []
                for x in obj:
                    if isinstance(x, str) and x.strip():
                        out.append(x.strip())
                if out:
                    return out[:256]
        except Exception:
            pass
    # JSON object with answer fields
    if text.startswith("{") and text.endswith("}"):
        try:
            obj = json.loads(text)
        except Exception:
            obj = None
        if isinstance(obj, dict):
            out = _json_answer_candidates(obj)
            if out:
                return out[:256]
    # Split on safe separators (NOT comma).
    tmp = text
    for sep in _SPLIT_SEPS:
        tmp = tmp.replace(sep, "\n")
    parts: List[str] = []
    for line in tmp.split("\n"):
        seg = line.strip()
        if not seg:
            continue
        seg = seg.lstrip("-*•·").strip()
        if seg:
            parts.append(seg)
    return parts[:256]


def _coerce_pred_text_for_match(pred: Any) -> str:
    cands = _extract_pred_candidates(pred)
    if cands:
        return "\n".join(cands)
    return str(pred or "")


def _normalize_fb_id(val: str) -> Optional[str]:
    val = (val or "").strip()
    if not val:
        return None
    if val.startswith("http://") or val.startswith("https://"):
        tail = val.rsplit("/", 1)[-1]
        return tail if (tail.startswith("m.") or tail.startswith("g.")) else None
    if val.startswith("ns:"):
        val = val.split(":", 1)[1]
    return val if (val.startswith("m.") or val.startswith("g.")) else None


def _dedupe_preserve(xs: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for x in xs:
        s = str(x or "").strip()
        if not s:
            continue
        if s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _iter_pred_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                yield obj


def _load_mid_labels_any(path: Path) -> Dict[str, List[str]]:
    obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    if not isinstance(obj, dict):
        raise ValueError(f"mid_labels must be a JSON object: {path}")
    out: Dict[str, List[str]] = {}
    for k, v in obj.items():
        mid = _normalize_fb_id(str(k))
        if not mid:
            continue
        if isinstance(v, list):
            out[mid] = [str(x).strip() for x in v if str(x).strip()]
    return out


def _load_webqsp_gold(webqsp_file: Path) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """
    Returns:
      - qid_to_entity_ids: qid -> [m.xxx/g.xxx]
      - qid_to_literals:  qid -> [literal strings]
    """
    obj = json.loads(webqsp_file.read_text(encoding="utf-8", errors="replace"))
    if not isinstance(obj, dict):
        raise ValueError(f"WebQSP file must be a JSON object: {webqsp_file}")
    questions = obj.get("Questions")
    if not isinstance(questions, list):
        raise ValueError(f"Missing 'Questions' list in: {webqsp_file}")

    qid_to_ids: Dict[str, List[str]] = {}
    qid_to_lits: Dict[str, List[str]] = {}

    for q in questions:
        if not isinstance(q, dict):
            continue
        qid = str(q.get("QuestionId") or q.get("qid") or q.get("id") or "").strip()
        if not qid:
            continue
        ent: List[str] = []
        lits: List[str] = []
        parses = q.get("Parses") or []
        if not isinstance(parses, list):
            parses = []
        for p in parses:
            if not isinstance(p, dict):
                continue
            answers = p.get("Answers") or []
            if not isinstance(answers, list):
                continue
            for a in answers:
                if not isinstance(a, dict):
                    continue
                atype = str(a.get("AnswerType") or "").strip().casefold()
                arg = str(a.get("AnswerArgument") or "").strip()
                if not arg:
                    continue
                if atype == "entity":
                    fb_id = _normalize_fb_id(arg)
                    if fb_id:
                        ent.append(fb_id)
                    else:
                        # Some dumps might encode entity answers as strings; treat as literal fallback.
                        lits.append(arg)
                else:
                    lits.append(arg)
        qid_to_ids[qid] = _dedupe_preserve(ent)
        qid_to_lits[qid] = _dedupe_preserve(lits)

    return qid_to_ids, qid_to_lits


def _hit_literal_em(pred: Any, gold_literals: Sequence[str]) -> Tuple[bool, Optional[str], str]:
    """
    EM-ish literal hit:
      - exact match vs extracted candidates
      - boundary-aware substring match vs full prediction text (for dates/years embedded in longer strings)
    """
    pred_text = _coerce_pred_text_for_match(pred)
    pred_norm = _normalize_text(pred_text)
    cands = _extract_pred_candidates(pred)
    cand_norms = [_normalize_text(x) for x in cands if _normalize_text(x)]

    for gold in gold_literals:
        g = str(gold or "").strip()
        if not g:
            continue
        g_norm = _normalize_text(g)
        if not g_norm:
            continue
        if g_norm in cand_norms:
            return True, g, "literal_exact"
        if _contains_label(pred_norm, g_norm):
            return True, g, "literal_substring"
    return False, None, "literal_none"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--webqsp_file", type=Path, required=True, help="WebQSP JSON file (e.g. WebQSP.test.json).")
    ap.add_argument("--pred_jsonl", type=Path, required=True, help="Predictions JSONL from tot.run or offline jobs.")
    ap.add_argument("--mid_labels", type=Path, default=None, help="Optional: fb_id->labels JSON cache for entity matching.")
    ap.add_argument(
        "--require_finished",
        action="store_true",
        default=True,
        help="Strict: unfinished => hit=0 (default: true).",
    )
    ap.add_argument("--allow_unfinished", action="store_true", help="Allow unfinished samples to be evaluated.")
    ap.add_argument("--out_jsonl", type=Path, default=None, help="Optional: write per-qid details JSONL.")
    args = ap.parse_args()

    require_finished = bool(args.require_finished) and (not bool(args.allow_unfinished))

    qid_to_ids, qid_to_lits = _load_webqsp_gold(args.webqsp_file)
    mid_labels: Dict[str, List[str]] = {}
    if args.mid_labels is not None:
        mid_labels = _load_mid_labels_any(args.mid_labels)

    total = 0
    finished_cnt = 0
    hit = 0
    hit_given_finish = 0

    q_has_literal = 0
    q_has_entity = 0
    hit_via_literal = 0
    hit_via_entity = 0

    out_rows: List[Dict[str, Any]] = []

    for obj in _iter_pred_jsonl(args.pred_jsonl):
        qid = str(obj.get("qid") or "").strip()
        if not qid:
            continue
        pred = obj.get("model_answer")
        finished = bool(obj.get("finished", False))

        gold_literals = qid_to_lits.get(qid, [])
        gold_ids = qid_to_ids.get(qid, [])

        total += 1
        if finished:
            finished_cnt += 1

        has_lit = bool(gold_literals)
        has_ent = bool(gold_ids)
        if has_lit:
            q_has_literal += 1
        if has_ent:
            q_has_entity += 1

        if require_finished and (not finished):
            ok = False
            mode = "unfinished"
            matched = None
        else:
            ok_lit, matched_lit, mode_lit = _hit_literal_em(pred, gold_literals)
            if ok_lit:
                ok = True
                mode = mode_lit
                matched = matched_lit
            else:
                if gold_ids and mid_labels:
                    pred_text = _coerce_pred_text_for_match(pred)
                    ok_ent, matched_mid, matched_label, mode_ent = _match_hit1(
                        pred_text, gold_ids, mid_labels
                    )
                    ok = bool(ok_ent)
                    mode = mode_ent if ok_ent else mode_lit
                    matched = matched_label or matched_mid
                else:
                    ok = False
                    mode = mode_lit
                    matched = None

        if ok:
            hit += 1
            if finished:
                hit_given_finish += 1
            if mode.startswith("literal_"):
                hit_via_literal += 1
            else:
                hit_via_entity += 1

        if args.out_jsonl is not None:
            out_rows.append(
                {
                    "qid": qid,
                    "finished": finished,
                    "hit1": int(ok),
                    "match_mode": mode,
                    "matched": matched,
                    "gold_literals": gold_literals,
                    "gold_entity_ids": gold_ids,
                }
            )

    acc = (hit / total) if total else 0.0
    finish_rate = (finished_cnt / total) if total else 0.0
    acc_finish = (hit_given_finish / finished_cnt) if finished_cnt else 0.0

    print(f"N={total}")
    print(f"finish_rate={finish_rate:.4%} ({finished_cnt}/{total})")
    print(f"hit@1={acc:.4%} ({hit}/{total})")
    print(f"hit@1|finish={acc_finish:.4%} ({hit_given_finish}/{finished_cnt})")
    print(f"has_literal={q_has_literal} has_entity={q_has_entity}")
    print(f"hit_via_literal={hit_via_literal} hit_via_entity={hit_via_entity}")
    if args.mid_labels is None:
        print("WARNING: --mid_labels not provided; entity answers cannot be matched by alias.")

    if args.out_jsonl is not None:
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.out_jsonl.open("w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote per-qid details to: {args.out_jsonl}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
