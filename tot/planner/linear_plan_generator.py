
# -*- coding: utf-8 -*-
"""
linear_plan_generator.py

Read a ComplexWebQuestions-style JSON benchmark and emit a linear plan (a sequence of
procedural steps) per example by heuristically translating SPARQL clauses.

Usage:
    python linear_plan_generator.py --in ComplexWebQuestions_test.json --out plans.jsonl
    # optional: --limit 100

The output is a JSONL file, one object per line:
{
  "id": "...",
  "input": {
    "question": "...",
    "machine_question": "...",
    "webqsp_question": "...",
    "sparql": "..."
  },
  "plan": [
    "Step 1: ...",
    "Step 2: ...",
    ...
  ]
}
"""

import argparse
import json
import re
from typing import List, Dict, Any, Optional

TRIPLE_RE = re.compile(r'^\s*([^\s][^ ]*)\s+([^\s]+)\s+(.+?)\s*\.\s*$')
SELECT_RE = re.compile(r'^\s*SELECT\b(.*)$', re.IGNORECASE)
ORDER_RE  = re.compile(r'^\s*ORDER\s+BY\s+(ASC|DESC)?\s*\(?([^)]+)\)?', re.IGNORECASE)
LIMIT_RE  = re.compile(r'^\s*LIMIT\s+(\d+)\s*$', re.IGNORECASE)
FILTER_RE = re.compile(r'^\s*FILTER\s*\((.+)\)\s*$', re.IGNORECASE)

def _clean_prefixes(s: str) -> str:
    # remove common IRIs/prefix syntactic sugar for readability
    s = s.replace('ns:', '')
    s = s.replace('xsd:', '')
    s = s.replace('rdf:', '')
    return s

def _pretty_predicate(pred: str) -> str:
    pred = _clean_prefixes(pred)
    parts = pred.split('.')
    if len(parts) >= 2:
        # keep last 2 segments for a compact description
        parts = parts[-2:]
    phrase = ' '.join(p.replace('_', ' ') for p in parts)
    # small cleanups
    phrase = phrase.replace('time event', 'time/event')
    phrase = phrase.replace('government government', 'government')
    phrase = phrase.replace('sports sports', 'sports')
    phrase = phrase.replace('location location', 'location')
    return phrase.strip()

def _pretty_value(obj: str, question_fallback: str) -> str:
    obj = obj.strip()
    obj = _clean_prefixes(obj)
    if obj.startswith('?'):
        return f'variable {obj}'
    # String literal
    if obj.startswith('"') and obj.endswith('"'):
        return obj.strip('"')
    # Typed literal like "2015-08-10"^^dateTime
    if '^^' in obj:
        lit, _type = obj.split('^^', 1)
        lit = lit.strip('"')
        return lit
    # Freebase MID or other entity id
    if obj.startswith('m.') or obj.startswith('g.'):
        # We don't have a label dictionary here; hint that it's the entity mentioned in the question
        return f'the entity mentioned in the question ({obj})'
    # a QNAME like government.national_anthem_of_a_country.anthem
    if '.' in obj:
        return obj.replace('_', ' ')
    return obj

def _normalize_filter(text: str) -> str:
    text = _clean_prefixes(text)
    # Simplify whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    # Replace operators for readability
    text = text.replace('>=', '≥').replace('<=', '≤')
    text = text.replace('!=', '≠')
    return text

def _extract_select_vars(sparql: str) -> List[str]:
    vars_found: List[str] = []
    for line in sparql.splitlines():
        m = SELECT_RE.match(line)
        if m:
            body = m.group(1)
            vars_found += re.findall(r'(\?[A-Za-z_]\w*)', body)
            break
    return vars_found

def sparql_to_linear_plan(sparql: str, question: str, machine_question: str) -> List[str]:
    """
    Heuristically convert a SPARQL snippet into a compact 'linear plan' in natural language.
    """
    steps: List[str] = []
    if not sparql:
        return steps

    # Record select vars first to decide what we finally return.
    select_vars = _extract_select_vars(sparql)

    # We'll scan line by line.
    step_idx = 1
    for raw_line in sparql.splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#') or line.upper().startswith('PREFIX') or line.upper().startswith('SELECT') or line.upper().startswith('WHERE') or line in ('{', '}'):
            continue

        # TRIPLE
        m = TRIPLE_RE.match(line)
        if m:
            subj, pred, obj = m.groups()
            pred_ = _pretty_predicate(pred)
            obj_ = _pretty_value(obj, question or machine_question)
            # special patterns get a slightly nicer phrasing
            if pred_.endswith('start date'):
                steps.append(f"Step {step_idx}: Get the start date of {subj} into {obj_}.")
            elif pred_.endswith('end date'):
                steps.append(f"Step {step_idx}: Get the end date of {subj} into {obj_}.")
            elif pred_.endswith('team mascot'):
                steps.append(f"Step {step_idx}: Find {subj} such that its team mascot is {obj_}.")
            elif pred_.endswith('championships'):
                steps.append(f"Step {step_idx}: From {subj}, retrieve its championships into {obj_}.")
            elif pred_.endswith('languages spoken'):
                steps.append(f"Step {step_idx}: From {subj}, list its languages spoken into {obj_}.")
            elif pred_.endswith('currency used'):
                steps.append(f"Step {step_idx}: From {subj}, find its currency used into {obj_}.")
            elif pred_.endswith('capital'):
                steps.append(f"Step {step_idx}: From {subj}, get its capital into {obj_}.")
            elif pred_.endswith('owner s'):
                steps.append(f"Step {step_idx}: Restrict {subj} to those whose owner is {obj_}.")
            elif pred_.endswith('head coach'):
                steps.append(f"Step {step_idx}: Restrict {subj} to those whose head coach is {obj_}.")
            elif pred_.endswith('administrative divisions'):
                steps.append(f"Step {step_idx}: From {subj}, get its administrative divisions into {obj_}.")
            else:
                steps.append(f"Step {step_idx}: Apply constraint '{pred_}' with value {obj_} on {subj}.")
            step_idx += 1
            continue

        # FILTER
        fm = FILTER_RE.match(line)
        if fm:
            cond = _normalize_filter(fm.group(1))
            steps.append(f"Step {step_idx}: Apply filter: {cond}.")
            step_idx += 1
            continue

        # ORDER BY
        om = ORDER_RE.match(line)
        if om:
            order_dir = om.group(1) or ''
            key = _clean_prefixes(om.group(2)).strip()
            # clean ?var) trailing if came from datetime()
            key = re.sub(r'[\)\(]', '', key)
            # Try to beautify time expressions
            key = key.replace('datetime', '').strip()
            if order_dir:
                steps.append(f"Step {step_idx}: Sort results by {key} in {order_dir.upper()} order.")
            else:
                steps.append(f"Step {step_idx}: Sort results by {key}.")
            step_idx += 1
            continue

        # LIMIT
        lm = LIMIT_RE.match(line)
        if lm:
            steps.append(f"Step {step_idx}: Keep only the first {lm.group(1)} result(s).")
            step_idx += 1
            continue

        # UNION/OPTIONAL/Other keywords
        if line.upper().startswith('UNION'):
            steps.append(f"Step {step_idx}: Combine results from the previous pattern with an alternate pattern (UNION).")
            step_idx += 1
            continue
        if line.upper().startswith('OPTIONAL'):
            steps.append(f"Step {step_idx}: Optionally match the following pattern.")
            step_idx += 1
            continue

        # Fallback: keep line as a generic step (rare but safer)
        steps.append(f"Step {step_idx}: Process clause: {line}")
        step_idx += 1

    # Final return
    if select_vars:
        if len(select_vars) == 1:
            steps.append(f"Final: Return the value bound to {select_vars[0]}.")
        else:
            steps.append(f"Final: Return the values bound to {', '.join(select_vars)}.")
    else:
        steps.append("Final: Return the result of the last step.")
    return steps


def build_input_payload(item: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "ID": item.get("ID"),
        "question": item.get("question"),
        "machine_question": item.get("machine_question"),
        "webqsp_question": item.get("webqsp_question"),
        "sparql": item.get("sparql"),
        "meta": {
            "created": item.get("created"),
            "compositionality_type": item.get("compositionality_type")
        }
    }

def process_file(in_path: str, out_path: str, limit: Optional[int]=None) -> int:
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    n = 0
    with open(out_path, "w", encoding="utf-8") as w:
        for item in data:
            plan = sparql_to_linear_plan(item.get("sparql", ""), item.get("question",""), item.get("machine_question",""))
            payload = {
                "id": item.get("ID") or item.get("webqsp_ID"),
                "input": {
                    "question": item.get("question"),
                    "machine_question": item.get("machine_question"),
                    "webqsp_question": item.get("webqsp_question"),
                    "sparql": item.get("sparql")
                },
                "plan": plan
            }
            w.write(json.dumps(payload, ensure_ascii=False) + "\n")
            n += 1
            if limit is not None and n >= limit:
                break
    return n

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", required=True, help="Path to benchmark JSON (e.g., ComplexWebQuestions_test.json)")
    parser.add_argument("--out", dest="out_path", required=True, help="Path to write JSONL with plans")
    parser.add_argument("--limit", dest="limit", type=int, default=None, help="Optionally limit number of processed examples")
    args = parser.parse_args()
    total = process_file(args.in_path, args.out_path, args.limit)
    print(f"Wrote {total} examples to {args.out_path}")

if __name__ == "__main__":
    main()
