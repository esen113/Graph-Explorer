#!/usr/bin/env python3
"""
Build a deterministic MID -> label set cache for CWQ.

Sources for labels:
  1) Dataset-provided answer + aliases (per answer_id).
  2) Freebase SPARQL:
       - type.object.name   (all languages)
       - common.topic.alias (all languages)

Output:
  A JSON file mapping: { "m.xxx": ["label1", "label2", ...], ... }

Example:
  export FREEBASE_SPARQL_URL='http://localhost:3010/sparql?default-graph-uri=http://freebase.com'
  python scripts/build_cwq_mid_label_map.py \
    --cwq_file tot/data/CWQ/ComplexWebQuestions_dev.json \
    --out outputs/cwq_dev_mid_labels.json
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


def _normalize_mid(val: str) -> Optional[str]:
    val = (val or "").strip()
    if not val:
        return None
    if val.startswith("http://") or val.startswith("https://"):
        # http://rdf.freebase.com/ns/m.03tt9p
        tail = val.rsplit("/", 1)[-1]
        return tail if tail.startswith("m.") else None
    if val.startswith("ns:"):
        val = val.split(":", 1)[1]
    return val if val.startswith("m.") else None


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


def _load_cwq_answers(cwq_file: Path) -> Tuple[Dict[str, List[str]], Set[str]]:
    """
    Returns:
      - mid_to_dataset_labels: mid -> [dataset answer + aliases]
      - all_mids: unique mids present in dataset answers
    """
    raw = json.loads(cwq_file.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"CWQ file must be a JSON array: {cwq_file}")

    mid_to_labels: Dict[str, List[str]] = {}
    all_mids: Set[str] = set()

    for obj in raw:
        if not isinstance(obj, dict):
            continue
        answers = obj.get("answers") or []
        if not isinstance(answers, list):
            continue
        for a in answers:
            if not isinstance(a, dict):
                continue
            mid = _normalize_mid(str(a.get("answer_id") or ""))
            if not mid:
                continue
            labels: List[str] = []
            ans = (a.get("answer") or "").strip()
            if ans:
                labels.append(ans)
            aliases = a.get("aliases") or []
            if isinstance(aliases, list):
                labels.extend([str(x).strip() for x in aliases if str(x).strip()])
            else:
                alias = str(aliases).strip()
                if alias:
                    labels.append(alias)
            all_mids.add(mid)
            prev = mid_to_labels.get(mid, [])
            mid_to_labels[mid] = _dedupe_preserve_order([*prev, *labels])

    return mid_to_labels, all_mids


def _sparql_post_json(
    url: str,
    query: str,
    *,
    timeout: float,
) -> Dict[str, Any]:
    data = urllib.parse.urlencode(
        {
            "query": query,
            "format": "application/sparql-results+json",
        }
    ).encode("utf-8")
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


def _query_labels_for_mids(
    sparql_url: str,
    mids: List[str],
    *,
    timeout: float,
    max_retry: int,
    sleep_s: float,
) -> Dict[str, List[str]]:
    """
    Returns mid -> labels collected from type.object.name + common.topic.alias.
    """
    if not mids:
        return {}

    values = " ".join(f"ns:{m}" for m in mids)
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
                mid_val = _normalize_mid(((b.get("mid") or {}).get("value") or ""))
                label_val = str(((b.get("label") or {}).get("value") or "")).strip()
                if not mid_val or not label_val:
                    continue
                out.setdefault(mid_val, []).append(label_val)
            # Deduplicate per mid
            for m in list(out.keys()):
                out[m] = _dedupe_preserve_order(out[m])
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
    ap.add_argument(
        "--cwq_file",
        type=Path,
        default=Path("tot/data/CWQ/ComplexWebQuestions_dev.json"),
        help="CWQ dev/test JSON array file.",
    )
    ap.add_argument(
        "--sparql_url",
        type=str,
        default=os.getenv("FREEBASE_SPARQL_URL", ""),
        help="Freebase SPARQL endpoint URL (default from env FREEBASE_SPARQL_URL).",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/cwq_dev_mid_labels.json"),
        help="Output JSON mapping file: mid -> labels[].",
    )
    ap.add_argument("--batch_size", type=int, default=200)
    ap.add_argument("--timeout", type=float, default=float(os.getenv("FREEBASE_HTTP_TIMEOUT", "10")))
    ap.add_argument("--max_retry", type=int, default=int(os.getenv("FREEBASE_HTTP_MAX_RETRY", "2")))
    ap.add_argument("--retry_sleep", type=float, default=0.5)
    ap.add_argument("--resume", action="store_true", help="Resume from existing --out file if present.")
    ap.add_argument(
        "--no_freebase",
        action="store_true",
        help="Do not query SPARQL (build labels from dataset only).",
    )
    args = ap.parse_args()

    if not args.cwq_file.is_file():
        raise SystemExit(f"Missing CWQ file: {args.cwq_file}")

    dataset_labels, mids = _load_cwq_answers(args.cwq_file)
    print(f"[{_now()}] CWQ answers mids={len(mids)}")

    merged: Dict[str, List[str]] = {}
    existing: Dict[str, List[str]] = {}
    if args.resume and args.out.is_file():
        try:
            existing = json.loads(args.out.read_text(encoding="utf-8"))
            if not isinstance(existing, dict):
                existing = {}
        except Exception:
            existing = {}

    # Start from existing, then overlay dataset labels.
    for mid, labels in existing.items():
        mid_norm = _normalize_mid(mid)
        if not mid_norm:
            continue
        if isinstance(labels, list):
            merged[mid_norm] = _dedupe_preserve_order(labels)

    for mid, labels in dataset_labels.items():
        prev = merged.get(mid, [])
        merged[mid] = _dedupe_preserve_order([*prev, *labels])

    missing = sorted(m for m in mids if m not in merged or not merged.get(m))
    print(f"[{_now()}] existing_mapped={len(merged)} missing={len(missing)}")

    if args.no_freebase:
        _atomic_write_json(args.out, merged)
        print(f"[{_now()}] wrote (dataset-only): {args.out}")
        return 0

    if not args.sparql_url:
        raise SystemExit("Missing --sparql_url (or env FREEBASE_SPARQL_URL).")

    # Query only mids that don't have any freebase-enriched labels yet (or missing altogether).
    # Even if dataset provided labels exist, we still want to enrich from Freebase; so query all mids.
    mids_all = sorted(mids)
    total = len(mids_all)
    bs = max(1, int(args.batch_size))

    for off in range(0, total, bs):
        batch = mids_all[off : off + bs]
        fb = _query_labels_for_mids(
            args.sparql_url,
            batch,
            timeout=args.timeout,
            max_retry=args.max_retry,
            sleep_s=args.retry_sleep,
        )
        for mid, labels in fb.items():
            prev = merged.get(mid, [])
            merged[mid] = _dedupe_preserve_order([*prev, *labels])
        if (off // bs) % 5 == 0 or (off + bs) >= total:
            print(f"[{_now()}] progress {min(off+bs, total)}/{total} mids; mapped={len(merged)}")
            _atomic_write_json(args.out, merged)

    _atomic_write_json(args.out, merged)
    print(f"[{_now()}] done. wrote: {args.out} (mids={len(merged)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

