#!/usr/bin/env python3
"""
Deterministic evaluation using gold answer_ids and a cached MID->labels map.

Hit@1 definition (recommended):
  hit = 1 if pred_text matches ANY label of ANY gold MID for this qid (after normalization).
  Optionally enforce strict mode: unfinished => hit=0.

Subset (no-extra) definition:
  hit = 1 iff ALL extracted answer items can be matched to SOME gold MID label
        (and at least one item is matched). Missing gold answers is allowed.

Inputs:
  - CWQ dev/test file (for qid -> gold answer_ids)
  - Predictions JSONL (tot.run outputs)
  - MID label map JSON (from build_cwq_mid_label_map.py)

Example:
  python scripts/eval_hit1_from_mid_labels.py \
    --cwq_file tot/data/CWQ/ComplexWebQuestions_dev.json \
    --pred_jsonl outputs/sft_1000/cwq_freebase_linear_qwen3_lora1662.jsonl.bak \
    --mid_labels outputs/cwq_dev_mid_labels.json
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


_SPLIT_SEPS = ["\n", ";", "|", "；", "、", "•", "·"]
_LIST_SEPS = [",", "，", "、", ";", "；", "|", "\n", "•", "·"]
_SUFFIX_TOKENS = {
    "jr",
    "jr.",
    "sr",
    "sr.",
    "ii",
    "iii",
    "iv",
    "v",
    "vi",
    "vii",
    "viii",
    "ix",
    "x",
}


def _normalize_text(s: str) -> str:
    s = str(s or "")
    s = unicodedata.normalize("NFKC", s)
    s = s.strip()
    # Remove wrapping quotes
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        s = s[1:-1].strip()
    # Collapse whitespace
    s = re.sub(r"\s+", " ", s)
    return s.casefold().strip()


def _extract_candidates(pred_text: str) -> List[str]:
    if pred_text is None:
        return []
    text = str(pred_text).strip()
    if not text:
        return []
    # If it's a JSON array of strings, parse it.
    if text.startswith("[") and text.endswith("]"):
        try:
            obj = json.loads(text)
            if isinstance(obj, list):
                out = []
                for x in obj:
                    if isinstance(x, str) and x.strip():
                        out.append(x.strip())
                if out:
                    return out
        except Exception:
            pass
    # Split on safe separators (NOT comma).
    tmp = text
    for sep in _SPLIT_SEPS:
        tmp = tmp.replace(sep, "\n")
    parts = []
    for line in tmp.split("\n"):
        seg = line.strip()
        if not seg:
            continue
        # Remove common bullet prefixes
        seg = re.sub(r"^[\-\*\u2022]+\s*", "", seg).strip()
        if seg:
            parts.append(seg)
    return parts[:256]  # cap


def _merge_suffix_tokens(parts: List[str]) -> List[str]:
    merged: List[str] = []
    for seg in parts:
        if not seg:
            continue
        key = _normalize_text(seg)
        if merged and key in _SUFFIX_TOKENS:
            merged[-1] = f"{merged[-1]}, {seg}"
        else:
            merged.append(seg)
    return merged


def _extract_list_items(pred_text: str) -> List[str]:
    if pred_text is None:
        return []
    text = str(pred_text).strip()
    if not text:
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            obj = json.loads(text)
            if isinstance(obj, list):
                out = []
                for x in obj:
                    if isinstance(x, str) and x.strip():
                        out.append(x.strip())
                if out:
                    return out[:256]
        except Exception:
            pass

    tmp = text
    for sep in _LIST_SEPS:
        if sep != ",":
            tmp = tmp.replace(sep, ",")
    parts: List[str] = []
    for raw in tmp.split(","):
        seg = raw.strip()
        if not seg:
            continue
        seg = re.sub(r"^[\-\*\u2022]+\s*", "", seg).strip()
        if seg:
            parts.append(seg)
    return _merge_suffix_tokens(parts)[:256]


def _contains_label(pred_norm: str, label_norm: str) -> bool:
    if not pred_norm or not label_norm:
        return False
    # For short labels, require exact match in candidates; substring match is too noisy.
    if len(label_norm) <= 2:
        return False
    # If label is ASCII-ish, enforce word-ish boundaries to avoid Angela <- Angel.
    if re.fullmatch(r"[a-z0-9][a-z0-9 ._\\-]*", label_norm):
        pat = re.compile(rf"(?<![a-z0-9]){re.escape(label_norm)}(?![a-z0-9])")
        return bool(pat.search(pred_norm))
    return label_norm in pred_norm


def _load_qid_to_gold_mids(cwq_file: Path) -> Dict[str, List[str]]:
    raw = json.loads(cwq_file.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"CWQ file must be a JSON array: {cwq_file}")
    out: Dict[str, List[str]] = {}
    for i, obj in enumerate(raw):
        if not isinstance(obj, dict):
            continue
        qid = str(obj.get("ID") or obj.get("qid") or f"cwq_{i}")
        answers = obj.get("answers") or []
        mids: List[str] = []
        if isinstance(answers, list):
            for a in answers:
                if not isinstance(a, dict):
                    continue
                mid = str(a.get("answer_id") or "").strip()
                if mid.startswith("m."):
                    mids.append(mid)
        # Dedup, preserve order
        seen = set()
        uniq: List[str] = []
        for m in mids:
            if m in seen:
                continue
            seen.add(m)
            uniq.append(m)
        out[qid] = uniq
    return out


def _load_mid_labels(path: Path) -> Dict[str, List[str]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"mid_labels must be a JSON object: {path}")
    out: Dict[str, List[str]] = {}
    for k, v in obj.items():
        mid = str(k).strip()
        if not mid.startswith("m."):
            continue
        if isinstance(v, list):
            out[mid] = [str(x).strip() for x in v if str(x).strip()]
    return out


def _match_hit1(
    pred_text: str,
    gold_mids: Sequence[str],
    mid_labels: Dict[str, List[str]],
) -> Tuple[bool, Optional[str], Optional[str], str]:
    pred_norm = _normalize_text(pred_text)
    cands = _extract_candidates(pred_text)
    cand_norms = [_normalize_text(x) for x in cands if _normalize_text(x)]

    # Pre-build per-mid label normalization maps.
    for mid in gold_mids:
        labels = mid_labels.get(mid, [])
        if not labels:
            continue
        norm2raw: Dict[str, str] = {}
        for lab in labels:
            n = _normalize_text(lab)
            if n and n not in norm2raw:
                norm2raw[n] = lab

        # Exact match vs candidates
        for cn in cand_norms:
            if cn in norm2raw:
                return True, mid, norm2raw[cn], "exact"

        # Substring fallback vs full pred text
        for ln, raw in norm2raw.items():
            if _contains_label(pred_norm, ln):
                return True, mid, raw, "substring"

    return False, None, None, "none"


def _match_subset(
    pred_text: str,
    gold_mids: Sequence[str],
    mid_labels: Dict[str, List[str]],
) -> Tuple[bool, List[str], List[str], str]:
    """
    Returns:
      ok: whether ALL extracted items map to some gold MID label (and at least one matched)
      matched_mids: mids matched (deduped, preserve order)
      extra_items: items that could not be mapped to gold mids
      mode: summary label
    """
    items = _extract_list_items(pred_text)
    if not items:
        return False, [], [], "empty"
    if not gold_mids:
        return False, [], list(items), "no_gold"

    # Pre-build per-mid label normalization maps (once per call).
    norm2raw_by_mid: Dict[str, Dict[str, str]] = {}
    for mid in gold_mids:
        labels = mid_labels.get(mid, [])
        norm2raw: Dict[str, str] = {}
        for lab in labels:
            n = _normalize_text(lab)
            if n and n not in norm2raw:
                norm2raw[n] = lab
        norm2raw_by_mid[mid] = norm2raw

    matched_mids: List[str] = []
    extra_items: List[str] = []
    seen_mid = set()

    for item in items:
        cand_norm = _normalize_text(item)
        if not cand_norm:
            continue

        found_mid: Optional[str] = None
        for mid in gold_mids:
            norm2raw = norm2raw_by_mid.get(mid) or {}
            if not norm2raw:
                continue
            if cand_norm in norm2raw:
                found_mid = mid
                break
            for ln in norm2raw.keys():
                if _contains_label(cand_norm, ln):
                    found_mid = mid
                    break
            if found_mid is not None:
                break

        if found_mid is None:
            extra_items.append(item)
            continue
        if found_mid not in seen_mid:
            matched_mids.append(found_mid)
            seen_mid.add(found_mid)

    if extra_items:
        return False, matched_mids, extra_items, "extra"
    if not matched_mids:
        return False, [], [], "empty_match"
    return True, matched_mids, [], "subset"


def _dedup_items(items: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for it in items:
        n = _normalize_text(it)
        if not n or n in seen:
            continue
        seen.add(n)
        out.append(it)
    return out


def _score_f1(
    pred_text: str,
    gold_mids: Sequence[str],
    mid_labels: Dict[str, List[str]],
) -> Tuple[float, float, float, List[str], List[str], List[str]]:
    """
    Set-style F1 between predicted items and gold answer entities (MIDs).

    Matching:
      - Extract predicted items via `_extract_list_items` (comma/sep splitting),
        then deduplicate by normalization.
      - A predicted item is considered matching a gold MID if it matches any label
        (exact or boundary/substring via `_contains_label`).
      - We compute a maximum bipartite matching between predicted items and gold MIDs
        to avoid double-counting when multiple items map to the same MID.

    Returns:
      f1, precision, recall, pred_items, matched_mids, extra_items
    """
    items = _dedup_items(_extract_list_items(pred_text))
    if not gold_mids:
        return 0.0, 0.0, 0.0, list(items), [], list(items)
    if not items:
        return 0.0, 0.0, 0.0, [], [], []

    # Build per-mid normalized labels.
    norm_labels_by_mid: Dict[str, List[str]] = {}
    for mid in gold_mids:
        labs = mid_labels.get(mid, []) or []
        norms: List[str] = []
        seen = set()
        for lab in labs:
            n = _normalize_text(lab)
            if n and n not in seen:
                norms.append(n)
                seen.add(n)
        norm_labels_by_mid[mid] = norms

    # Build adjacency: pred item i -> gold mid indices it can match.
    mids = list(gold_mids)
    adj: List[List[int]] = []
    for it in items:
        cn = _normalize_text(it)
        opts: List[int] = []
        if cn:
            for j, mid in enumerate(mids):
                labs = norm_labels_by_mid.get(mid) or []
                if not labs:
                    continue
                if cn in labs:
                    opts.append(j)
                    continue
                for ln in labs:
                    if _contains_label(cn, ln):
                        opts.append(j)
                        break
        adj.append(opts)

    # Kuhn's algorithm for maximum bipartite matching (pred items -> gold mids).
    match_mid_to_item: List[int] = [-1] * len(mids)  # mid_idx -> item_idx

    def _dfs(i: int, seen_mid: set[int]) -> bool:
        for mid_idx in adj[i]:
            if mid_idx in seen_mid:
                continue
            seen_mid.add(mid_idx)
            prev = match_mid_to_item[mid_idx]
            if prev == -1 or _dfs(prev, seen_mid):
                match_mid_to_item[mid_idx] = i
                return True
        return False

    matched = 0
    for i in range(len(items)):
        if not adj[i]:
            continue
        if _dfs(i, set()):
            matched += 1

    tp = matched
    pred_n = len(items)
    gold_n = len(mids)
    prec = (tp / pred_n) if pred_n else 0.0
    rec = (tp / gold_n) if gold_n else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    matched_mids: List[str] = []
    used_items = set()
    for mid_idx, item_idx in enumerate(match_mid_to_item):
        if item_idx >= 0:
            matched_mids.append(mids[mid_idx])
            used_items.add(item_idx)

    extra_items = [it for idx, it in enumerate(items) if idx not in used_items]
    return f1, prec, rec, list(items), matched_mids, extra_items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cwq_file",
        type=Path,
        default=Path("tot/data/CWQ/ComplexWebQuestions_dev.json"),
        help="CWQ dev/test JSON array file.",
    )
    ap.add_argument("--pred_jsonl", type=Path, required=True, help="Predictions JSONL from tot.run.")
    ap.add_argument("--mid_labels", type=Path, required=True, help="MID->labels JSON from build script.")
    ap.add_argument(
        "--metric",
        type=str,
        default="hit1",
        choices=["hit1", "subset", "f1"],
        help="Scoring metric: hit1 (any overlap), subset (no extra items; missing allowed), or f1 (set F1).",
    )
    ap.add_argument(
        "--require_finished",
        action="store_true",
        default=True,
        help="Strict: unfinished => hit=0 (default: true).",
    )
    ap.add_argument(
        "--allow_unfinished",
        action="store_true",
        help="Override: allow unfinished samples to be evaluated (hit may be 1 even if finished=false).",
    )
    ap.add_argument("--out_jsonl", type=Path, default=None, help="Optional: write per-qid hit details.")
    args = ap.parse_args()

    require_finished = bool(args.require_finished) and (not bool(args.allow_unfinished))

    qid2mids = _load_qid_to_gold_mids(args.cwq_file)
    mid_labels = _load_mid_labels(args.mid_labels)

    total = 0
    finished_cnt = 0
    hit = 0
    hit_given_finish = 0
    f1_sum = 0.0
    f1_sum_given_finish = 0.0

    out_lines: List[Dict[str, Any]] = []

    for ln, line in enumerate(args.pred_jsonl.open("r", encoding="utf-8"), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        qid = str(obj.get("qid") or "")
        if not qid:
            continue
        pred = obj.get("model_answer") or ""
        finished = bool(obj.get("finished", False))
        gold_mids = qid2mids.get(qid, [])
        total += 1
        if finished:
            finished_cnt += 1

        if require_finished and (not finished):
            ok = False
            matched_mid = None
            matched_label = None
            matched_mids = []
            extra_items = []
            mode = "unfinished"
            f1 = 0.0
            prec = 0.0
            rec = 0.0
            pred_items: List[str] = []
        else:
            if args.metric == "subset":
                ok, matched_mids, extra_items, mode = _match_subset(str(pred), gold_mids, mid_labels)
                matched_mid = matched_mids[0] if matched_mids else None
                matched_label = None
                f1 = 1.0 if ok else 0.0
                prec = 1.0 if ok else 0.0
                rec = 1.0 if ok else 0.0
                pred_items = _extract_list_items(str(pred))
            elif args.metric == "f1":
                f1, prec, rec, pred_items, matched_mids, extra_items = _score_f1(
                    str(pred), gold_mids, mid_labels
                )
                ok = f1 > 0.0
                matched_mid = matched_mids[0] if matched_mids else None
                matched_label = None
                mode = "f1"
            else:
                ok, matched_mid, matched_label, mode = _match_hit1(str(pred), gold_mids, mid_labels)
                matched_mids = [matched_mid] if matched_mid else []
                extra_items = []
                f1 = 1.0 if ok else 0.0
                prec = 1.0 if ok else 0.0
                rec = 1.0 if ok else 0.0
                pred_items = _extract_list_items(str(pred))

        if ok:
            hit += 1
            if finished:
                hit_given_finish += 1
        if args.metric == "f1":
            f1_sum += float(f1)
            if finished:
                f1_sum_given_finish += float(f1)

        if args.out_jsonl is not None:
            out_lines.append(
                {
                    "qid": qid,
                    "finished": finished,
                    args.metric: int(ok),
                    "match_mode": mode,
                    "matched_mid": matched_mid,
                    "matched_label": matched_label,
                    "matched_mids": matched_mids,
                    "extra_items": extra_items,
                    "pred_items": pred_items,
                    "precision": float(prec),
                    "recall": float(rec),
                    "f1": float(f1),
                    "gold_mids": gold_mids,
                }
            )

    acc = hit / total if total else 0.0
    finish_rate = finished_cnt / total if total else 0.0
    acc_finish = (hit_given_finish / finished_cnt) if finished_cnt else 0.0
    f1_avg = (f1_sum / total) if total else 0.0
    f1_avg_finish = (f1_sum_given_finish / finished_cnt) if finished_cnt else 0.0

    print(f"N={total}")
    print(f"finish_rate={finish_rate:.4%} ({finished_cnt}/{total})")
    if args.metric == "subset":
        print(f"subset_hit={acc:.4%} ({hit}/{total})")
        print(f"subset_hit|finish={acc_finish:.4%} ({hit_given_finish}/{finished_cnt})")
    elif args.metric == "f1":
        print(f"f1={f1_avg:.4%} ({f1_sum:.3f}/{total})")
        print(f"f1|finish={f1_avg_finish:.4%} ({f1_sum_given_finish:.3f}/{finished_cnt})")
    else:
        print(f"hit@1={acc:.4%} ({hit}/{total})")
        print(f"hit@1|finish={acc_finish:.4%} ({hit_given_finish}/{finished_cnt})")

    if args.out_jsonl is not None:
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.out_jsonl.open("w", encoding="utf-8") as f:
            for row in out_lines:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote per-qid details to: {args.out_jsonl}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
