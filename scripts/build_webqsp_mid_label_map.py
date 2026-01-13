#!/usr/bin/env python3
"""
Build a deterministic entity-ID -> label set cache for WebQSP.

WebQSP gold answers contain both:
  - Entities: AnswerType == "Entity", AnswerArgument is a Freebase ID (m.xxx / g.xxx)
  - Literals: years/numbers/dates/etc (we do NOT cache these here)

This script caches labels for gold entity IDs, so evaluation can match model outputs
to any alias/name of the gold entity, similar to CWQ.

Sources for labels:
  1) Dataset-provided EntityName (per gold entity answer).
  2) Freebase SPARQL:
       - type.object.name   (all languages)
       - common.topic.alias (all languages)

Output:
  A JSON file mapping: { "m.xxx": ["label1", ...], "g.xxx": [...] }

Example:
  export FREEBASE_SPARQL_URL='http://localhost:3010/sparql?default-graph-uri=http://freebase.com'
  python scripts/build_webqsp_mid_label_map.py \
    --webqsp_file WebQSP.test.json \
    --out outputs/webqsp_test_mid_labels.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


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


def _dedupe_preserve_order(items: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for x in items:
        s = str(x or "").strip()
        if not s:
            continue
        if s in seen:
            continue
        out.append(s)
        seen.add(s)
    return out


def _load_webqsp_gold_entities(webqsp_file: Path) -> Tuple[Dict[str, List[str]], List[str]]:
    """
    Returns:
      - id_to_dataset_labels: fb_id -> [EntityName]
      - all_ids: unique fb_ids present in gold entity answers
    """
    obj = json.loads(webqsp_file.read_text(encoding="utf-8", errors="replace"))
    if not isinstance(obj, dict):
        raise ValueError(f"WebQSP file must be a JSON object: {webqsp_file}")
    questions = obj.get("Questions")
    if not isinstance(questions, list):
        raise ValueError(f"Missing 'Questions' list in: {webqsp_file}")

    id_to_labels: Dict[str, List[str]] = {}
    all_ids: Set[str] = set()

    for q in questions:
        if not isinstance(q, dict):
            continue
        parses = q.get("Parses") or []
        if not isinstance(parses, list):
            continue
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
                if atype != "entity":
                    continue
                fb_id = _normalize_fb_id(str(a.get("AnswerArgument") or ""))
                if not fb_id:
                    continue
                all_ids.add(fb_id)
                labels: List[str] = []
                ename = str(a.get("EntityName") or "").strip()
                if ename:
                    labels.append(ename)
                # Include the ID itself (rarely predicted, but can help debugging / MID-output models).
                labels.append(fb_id)
                prev = id_to_labels.get(fb_id, [])
                id_to_labels[fb_id] = _dedupe_preserve_order([*prev, *labels])

    return id_to_labels, sorted(all_ids)


def _sparql_post_json(url: str, query: str, *, timeout: float) -> Dict[str, Any]:
    data = urllib.parse.urlencode({"query": query, "format": "application/sparql-results+json"}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Accept": "application/sparql-results+json",
            "Content-Type": "application/x-www-form-urlencoded; charset=utf-8",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = resp.read().decode("utf-8", errors="replace")
    return json.loads(payload)


def _query_labels_for_ids(
    sparql_url: str,
    fb_ids: List[str],
    *,
    timeout: float,
    max_retry: int,
    sleep_s: float,
) -> Dict[str, List[str]]:
    if not fb_ids:
        return {}

    values = " ".join(f"ns:{x}" for x in fb_ids)
    query = f"""\
PREFIX ns: <http://rdf.freebase.com/ns/>
SELECT ?mid ?label WHERE {{
  VALUES ?mid {{ {values} }}
  {{ ?mid ns:type.object.name ?label . }}
  UNION
  {{ ?mid ns:common.topic.alias ?label . }}
}}
"""
    last_err: Optional[Exception] = None
    for attempt in range(max_retry + 1):
        try:
            obj = _sparql_post_json(sparql_url, query, timeout=timeout)
            bindings = (((obj or {}).get("results") or {}).get("bindings") or [])
            out: Dict[str, List[str]] = {}
            for b in bindings:
                mid_val = _normalize_fb_id(((b.get("mid") or {}).get("value") or ""))
                label_val = str(((b.get("label") or {}).get("value") or "")).strip()
                if not mid_val or not label_val:
                    continue
                out.setdefault(mid_val, []).append(label_val)
            for mid in list(out.keys()):
                out[mid] = _dedupe_preserve_order(out[mid])
            return out
        except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError) as e:
            last_err = e
            if attempt < max_retry:
                time.sleep(sleep_s)
                continue
            break
    raise RuntimeError(f"SPARQL query failed after retries: {last_err}")


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--webqsp_file", type=Path, required=True, help="WebQSP JSON file (e.g. WebQSP.test.json).")
    ap.add_argument(
        "--sparql_url",
        type=str,
        default=os.getenv("FREEBASE_SPARQL_URL", ""),
        help="Freebase SPARQL endpoint URL (default from env FREEBASE_SPARQL_URL).",
    )
    ap.add_argument("--out", type=Path, required=True, help="Output JSON mapping: fb_id -> labels[].")
    ap.add_argument("--batch_size", type=int, default=200)
    ap.add_argument("--timeout", type=float, default=float(os.getenv("FREEBASE_HTTP_TIMEOUT", "10")))
    ap.add_argument("--max_retry", type=int, default=int(os.getenv("FREEBASE_HTTP_MAX_RETRY", "2")))
    ap.add_argument("--retry_sleep", type=float, default=0.5)
    ap.add_argument("--resume", action="store_true", help="Resume from existing --out if present.")
    ap.add_argument(
        "--no_freebase",
        action="store_true",
        help="Do not query SPARQL (build labels from dataset only).",
    )
    args = ap.parse_args()

    if not args.webqsp_file.is_file():
        raise SystemExit(f"Missing WebQSP file: {args.webqsp_file}")

    dataset_labels, all_ids = _load_webqsp_gold_entities(args.webqsp_file)
    print(f"[{_now()}] WebQSP gold entity ids={len(all_ids)}")

    merged: Dict[str, List[str]] = {}
    existing: Dict[str, List[str]] = {}
    if args.resume and args.out.is_file():
        try:
            existing = json.loads(args.out.read_text(encoding="utf-8", errors="replace"))
            if not isinstance(existing, dict):
                existing = {}
        except Exception:
            existing = {}

    for fb_id, labels in existing.items():
        fb_norm = _normalize_fb_id(str(fb_id))
        if not fb_norm:
            continue
        if isinstance(labels, list):
            merged[fb_norm] = _dedupe_preserve_order(labels)

    for fb_id, labels in dataset_labels.items():
        prev = merged.get(fb_id, [])
        merged[fb_id] = _dedupe_preserve_order([*prev, *labels])

    # NOTE: For WebQSP, dataset labels usually include {EntityName, fb_id}. That means "missing==0"
    # does NOT imply we have rich aliases. We still want to augment from Freebase unless disabled.
    print(f"[{_now()}] existing_mapped={len(merged)} total_ids={len(all_ids)}")

    if args.no_freebase:
        _atomic_write_json(args.out, merged)
        print(f"[{_now()}] wrote (dataset-only): {args.out}")
        return 0

    if not args.sparql_url:
        raise SystemExit("Missing --sparql_url (or env FREEBASE_SPARQL_URL).")

    def _needs_freebase_enrichment(fb_id: str) -> bool:
        """
        Decide whether we should query Freebase for this id.

        Goal:
          - On a fresh run: enrich ALL ids.
          - On --resume: skip ids that already contain labels beyond the dataset-provided ones.
        """
        base = set(dataset_labels.get(fb_id, []))
        cur = set(merged.get(fb_id, []))
        # If we have no labels, we obviously need enrichment.
        if not cur:
            return True
        # If current labels are a subset of dataset labels (usually {EntityName, fb_id}),
        # we still want to enrich from Freebase.
        return cur.issubset(base)

    bs = max(1, int(args.batch_size))
    for i in range(0, len(all_ids), bs):
        batch = all_ids[i : i + bs]
        need = [x for x in batch if _needs_freebase_enrichment(x)]
        if not need:
            continue
        fetched = _query_labels_for_ids(
            args.sparql_url,
            need,
            timeout=float(args.timeout),
            max_retry=int(args.max_retry),
            sleep_s=float(args.retry_sleep),
        )
        for fb_id, labels in fetched.items():
            prev = merged.get(fb_id, [])
            merged[fb_id] = _dedupe_preserve_order([*prev, *labels])
        print(f"[{_now()}] batch {i//bs+1}: fetched={len(fetched)} merged={len(merged)}")

    _atomic_write_json(args.out, merged)
    print(f"[{_now()}] wrote: {args.out} (mapped={len(merged)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
