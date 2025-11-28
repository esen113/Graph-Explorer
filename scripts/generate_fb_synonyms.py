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

# vLLM is optional; only import when requested to avoid hard dependency.
try:
    from vllm import LLM, SamplingParams  # type: ignore
except Exception:
    LLM = None
    SamplingParams = None

def load_relations(path: Path) -> List[str]:
    rels: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            # Some ontology files are whitespace-separated instead of strict TSV.
            parts = line.strip().split()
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
        # Avoid trivial plural/singular or typos; pick a nearby sibling property.
        ("people.person.place_of_birth", "people.person.native_place"),
        ("people.person.place_lived", "people.person.residence_place"),
        ("film.film.directed_by", "film.film.written_by"),
        ("education.educational_institution.alumni", "education.educational_institution.ex_students"),
        ("location.location.contains", "location.location.adjoins"),
        ("organization.organization.founders", "organization.organization.founded_by"),
    ]
    shots = "\n".join([f"Input: {src}\nOutput: {tgt}\n" for src, tgt in examples])
    return (
        "You are helping create ambiguous Freebase relations.\n"
        "Given a Freebase relation id, return ONE alternative relation id that is close in meaning, "
        "from the same domain/prefix, but not identical.\n"
        "Do NOT just change singular/plural or tiny typos; choose a different sibling property.\n"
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


# Global cache for transformers pipeline to avoid reloading per item.
_PIPELINE_CACHE: Dict[Tuple[str, str], Any] = {}


def worker_task(args: Tuple[str, str, str, str, Dict]) -> Tuple[str, str, str]:
    item, mode, model_name, device, gen_cfg = args
    prompt = build_relation_prompt(item) if mode == "relation" else build_feature_prompt(item)
    cache_key = (model_name, str(device))
    gen = _PIPELINE_CACHE.get(cache_key)
    if gen is None:
        gen = pipeline("text-generation", model=model_name, device=device, **gen_cfg)
        _PIPELINE_CACHE[cache_key] = gen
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
    parser.add_argument("--use-vllm", action="store_true", help="Use vLLM for generation (overrides llm_factory/pipeline).")
    parser.add_argument("--vllm-tensor-parallel", type=int, default=1, help="Tensor parallel size for vLLM.")
    parser.add_argument("--vllm-max-tokens", type=int, default=32, help="Max new tokens per vLLM generation.")
    parser.add_argument("--push-to-hub", action="store_true", help="Upload output to HF Hub after generation.")
    parser.add_argument("--hf-upload-repo", default="YF0808/CWQ")
    parser.add_argument("--hf-upload-path", default="fb_synonyms.jsonl")
    parser.add_argument("--hf-token", default=None)
    args = parser.parse_args()

    rels = load_relations(args.relations_file)
    feats: List[str] = []
    if args.features_file:
        feats = load_features(args.features_file)
    print(f"[synonyms] loaded {len(rels)} relations and {len(feats)} features", flush=True)

    tasks: List[Tuple[str, str, str, str, Dict]] = []
    gen_cfg = {"trust_remote_code": True}
    written = 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_f = args.output.open("w", encoding="utf-8")

    def _dump(mode: str, src: str, alt: str) -> None:
        nonlocal written
        out_f.write(json.dumps({"mode": mode, "source": src, "alt": alt}, ensure_ascii=False) + "\n")
        written += 1
        if written % 200 == 0:
            out_f.flush()
            print(f"[synonyms] wrote {written} / {len(rels) + len(feats)}", flush=True)

    if args.use_vllm:
        if LLM is None or SamplingParams is None:
            raise RuntimeError("vllm is not installed; please `pip install vllm` or disable --use-vllm.")
        sampling = SamplingParams(
            max_tokens=args.vllm_max_tokens,
            temperature=0.0,
            top_p=1.0,
            stop=None,
        )
        llm = LLM(model=args.model, trust_remote_code=True, tensor_parallel_size=max(1, args.vllm_tensor_parallel))
        items = [(r, "relation") for r in rels] + [(f, "feature") for f in feats]
        # Simple batching to reduce overhead
        batch_size = 16
        for i in range(0, len(items), batch_size):
            batch = items[i : i + batch_size]
            prompts = [
                build_relation_prompt(it) if mode == "relation" else build_feature_prompt(it)
                for (it, mode) in batch
            ]
            outputs = llm.generate(prompts, sampling_params=sampling)
            for (mode, it), out in zip(batch, outputs):
                text = out.outputs[0].text if out.outputs else ""
                alt = _first_token(text)
                _dump(mode, it, alt)
    elif args.use_llm_factory:
        # Use shared model via llm_factory; run sequentially to avoid reloading per process.
        llm_kwargs = {"model_path": args.model}
        if args.llm_backend == "hf_local":
            llm_kwargs.update({"fp16": not args.load_in_4bit, "load_in_4bit": args.load_in_4bit})
        llm = get_llm(args.llm_backend, **llm_kwargs)
        items = [(r, "relation") for r in rels] + [(f, "feature") for f in feats]
        for mode, item in items:
            prompt = build_relation_prompt(item) if mode == "relation" else build_feature_prompt(item)
            out = llm.invoke(prompt)
            alt = _first_token(out.replace(prompt, "", 1))
            _dump(mode, item, alt)
    else:
        for r in rels:
            tasks.append((r, "relation", args.model, args.device, gen_cfg))
        for f in feats:
            tasks.append((f, "feature", args.model, args.device, gen_cfg))
        if args.num_workers and args.num_workers > 1:
            with mp.Pool(processes=args.num_workers) as pool:
                for res in pool.imap_unordered(worker_task, tasks):
                    _dump(*res)
        else:
            # Sequential fallback to avoid multiprocessing overhead/issues
            for t in tasks:
                _dump(*worker_task(t))

    out_f.flush()
    out_f.close()
    print(f"[synonyms] wrote {written} records to {args.output}", flush=True)

    if args.push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi(token=args.hf_token)
        api.upload_file(
            repo_id=args.hf_upload_repo,
            path_or_fileobj=str(args.output),
            path_in_repo=args.hf_upload_path,
        )


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        # start method may already be set
        pass
    main()
