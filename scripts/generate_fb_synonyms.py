#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate GT-adjacent ambiguous candidates for Freebase relations/features.

The script asks a small LLM (default: Qwen/Qwen2.5-8B-Instruct) to provide
one alternative relation/feature that is semantically close but not identical,
staying within the same domain/prefix. Supports simple multiprocessing and
optional push to HF Hub.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from transformers import pipeline
from tot.llm_factory import get_llm


def load_relations(path: Path) -> List[str]:
    rels: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                rels.append(parts[1].strip())
    return rels


def load_features(path: Path) -> List[str]:
    feats: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            val = line.strip()
            if val:
                feats.append(val)
    return feats


def build_relation_prompt(rel_id: str) -> str:
    examples = [
        ("film.film.directed_by", "film.film.produced_by"),
        ("education.educational_institution.alumni", "education.educational_institution.students_graduates"),
        ("people.person.place_of_birth", "people.person.date_of_birth"),
    ]
    shots = "\n".join([f"Input: {src}\nOutput: {tgt}\n" for src, tgt in examples])
    return (
        "You are helping create ambiguous Freebase relations.\n"
        "Given a Freebase relation id, return ONE alternative relation id that is close in meaning, "
        "from the same domain/prefix, but not identical.\n"
        "Rules: keep the output as an existing Freebase-style id (domain.type.property); "
        "prefer a sibling property that could be confused; output only the id, no extra words.\n\n"
        f"{shots}"
        f"Input: {rel_id}\nOutput:"
    )


def build_feature_prompt(feat: str) -> str:
    examples = [
        ("person.date_of_birth", "person.place_of_birth"),
        ("film.film.release_date", "film.film.runtime"),
        ("location.location.area", "location.location.population"),
    ]
    shots = "\n".join([f"Input: {src}\nOutput: {tgt}\n" for src, tgt in examples])
    return (
        "You are helping create ambiguous Freebase attributes/features.\n"
        "Given an attribute name, return ONE alternative attribute that is close in meaning, "
        "from the same domain/prefix, but not identical.\n"
        "Rules: keep the output as a Freebase-style name (domain.property or property); "
        "prefer a sibling attribute that could be confused; output only the name, no extra words.\n\n"
        f"{shots}"
        f"Input: {feat}\nOutput:"
    )


def _first_token(text: str) -> str:
    if not isinstance(text, str):
        return ""
    clean = text.strip().split()
    return clean[0] if clean else ""


def worker_task(args: Tuple[str, str, str, str, Dict]) -> Tuple[str, str, str]:
    item, mode, model_name, device, gen_cfg = args
    prompt = build_relation_prompt(item) if mode == "relation" else build_feature_prompt(item)
    gen = pipeline("text-generation", model=model_name, device=device, **gen_cfg)
    out = gen(prompt, max_new_tokens=32, do_sample=False)[0]["generated_text"]
    alt = _first_token(out.replace(prompt, "", 1))
    return mode, item, alt


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ambiguous Freebase relation/feature alternatives with a small LLM.")
    parser.add_argument("--relations-file", type=Path, default=Path("tot/ontology/fb_roles.tsv"))
    parser.add_argument("--features-file", type=Path, help="Optional list of feature/attribute names (one per line).")
    parser.add_argument("--output", type=Path, default=Path("data/fb_synonyms.jsonl"))
    parser.add_argument("--model", default="Qwen/Qwen3-8B-Instruct")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto", help="transformers device arg (e.g., 'cuda:0', 'mps', or 'auto').")
    parser.add_argument("--use-llm-factory", action="store_true", help="Use tot.llm_factory (hf_local/hf_chat/openai) instead of raw pipeline.")
    parser.add_argument("--llm-backend", default="hf_local", choices=["hf_local", "hf_chat", "openai"], help="Backend for llm_factory when --use-llm-factory is set.")
    parser.add_argument("--load-in-4bit", action="store_true", help="Pass load_in_4bit to llm_factory hf_local backend.")
    parser.add_argument("--push-to-hub", action="store_true", help="Upload output to HF Hub after generation.")
    parser.add_argument("--hf-upload-repo", default="YF0808/CWQ")
    parser.add_argument("--hf-upload-path", default="fb_synonyms.jsonl")
    parser.add_argument("--hf-token", default=None)
    args = parser.parse_args()

    rels = load_relations(args.relations_file)
    feats: List[str] = []
    if args.features_file:
        feats = load_features(args.features_file)

    tasks: List[Tuple[str, str, str, str, Dict]] = []
    gen_cfg = {"model_kwargs": {"trust_remote_code": True}}
    results: List[Tuple[str, str, str]] = []

    if args.use_llm_factory:
        # Use shared model via llm_factory; run sequentially to avoid reloading per process.
        llm = get_llm(
            args.llm_backend,
            model_path=args.model,
            fp16=not args.load_in_4bit,
            load_in_4bit=args.load_in_4bit,
        )
        items = [(r, "relation") for r in rels] + [(f, "feature") for f in feats]
        for mode, item in items:
            prompt = build_relation_prompt(item) if mode == "relation" else build_feature_prompt(item)
            out = llm.invoke(prompt)
            alt = _first_token(out.replace(prompt, "", 1))
            results.append((mode, item, alt))
    else:
        for r in rels:
            tasks.append((r, "relation", args.model, args.device, gen_cfg))
        for f in feats:
            tasks.append((f, "feature", args.model, args.device, gen_cfg))
        with mp.Pool(processes=args.num_workers) as pool:
            for res in pool.imap_unordered(worker_task, tasks):
                results.append(res)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out_f:
        for mode, src, alt in results:
            out_f.write(json.dumps({"mode": mode, "source": src, "alt": alt}, ensure_ascii=False) + "\n")

    if args.push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi(token=args.hf_token)
        api.upload_file(
            repo_id=args.hf_upload_repo,
            path_or_fileobj=str(args.output),
            path_in_repo=args.hf_upload_path,
        )


if __name__ == "__main__":
    main()
