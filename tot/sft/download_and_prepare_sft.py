#!/usr/bin/env python3
"""
Utility script to fetch planner SFT batches from Hugging Face, merge them into a
single JSONL, and optionally convert each record into the chat-style format
expected by `train_qlora_sft.py`.

Example:
    python -m tot.sft.download_and_prepare_sft \
        --repo-id YF0808/CWQ \
        --allow-pattern "CWQ/batches/*.jsonl" \
        --download-dir data/downloads/cwq_plan_batches \
        --merged-jsonl tot/sft/freebase_plan_sft_all.jsonl \
        --chat-jsonl tot/sft/freebase_plan_sft_compress/chat.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import logging
import shutil
import random
from pathlib import Path
from typing import Iterable, List, Optional, Set, Tuple

from huggingface_hub import snapshot_download


def download_batches(
    repo_id: str,
    *,
    download_dir: Path,
    repo_type: str = "dataset",
    allow_pattern: str | None = None,
) -> Path:
    """
    Download all files matching `allow_pattern` from Hugging Face and return the
    local directory path.
    """
    download_dir = download_dir.resolve()
    download_dir.mkdir(parents=True, exist_ok=True)
    logging.info(
        "Downloading from HF repo=%s repo_type=%s allow_pattern=%s -> %s",
        repo_id,
        repo_type,
        allow_pattern,
        download_dir,
    )
    snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        local_dir=str(download_dir),
        local_dir_use_symlinks=False,
        allow_patterns=allow_pattern,
    )
    return download_dir


def iter_jsonl_files(root: Path, pattern: str = "*.jsonl") -> List[Path]:
    """
    Return all JSONL files under `root`, sorted for deterministic merging.
    """
    files = sorted(root.rglob(pattern))
    logging.info("Found %d jsonl files under %s", len(files), root)
    return files


def merge_and_convert(
    files: Iterable[Path],
    *,
    merged_path: Path,
    chat_path: Path | None,
    system_text: str,
    write_merged: bool = True,
    skip_thoughts: bool = False,
) -> None:
    """
    Stream all JSONL lines from `files` into `merged_path`, while converting each
    record into the chat format and writing it to `chat_path` when provided.
    """
    merged_fp = None
    if write_merged:
        merged_path = merged_path.resolve()
        merged_path.parent.mkdir(parents=True, exist_ok=True)
        merged_fp = merged_path.open("w", encoding="utf-8")
    if chat_path is not None:
        chat_path = chat_path.resolve()
        chat_path.parent.mkdir(parents=True, exist_ok=True)

    total_lines = 0
    converted = 0
    skipped = 0

    chat_fp = chat_path.open("w", encoding="utf-8") if chat_path else None
    try:
        for jsonl_file in files:
            logging.info("Processing %s", jsonl_file)
            with jsonl_file.open("r", encoding="utf-8") as fp:
                for line in fp:
                    if not line.strip():
                        continue
                    if merged_fp:
                        merged_fp.write(line)
                    total_lines += 1
                    if not chat_fp:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        skipped += 1
                        continue
                    if skip_thoughts and (
                        record.get("step_kind") == "thought"
                        or record.get("phase") == "thought"
                    ):
                        skipped += 1
                        continue
                    user_text = record.get("state")
                    assistant_text = record.get("action")
                    if not user_text or not assistant_text:
                        skipped += 1
                        continue
                    atxt = str(assistant_text).strip()
                    convo = {
                        "conversations": [
                            {"from": "system", "value": system_text},
                            {"from": "user", "value": str(user_text)},
                            {"from": "assistant", "value": atxt},
                        ]
                    }
                    chat_fp.write(json.dumps(convo, ensure_ascii=False) + "\n")
                    converted += 1
    finally:
        if merged_fp:
            merged_fp.close()
        if chat_fp:
            chat_fp.close()

    if merged_fp:
        logging.info("Merged %d lines -> %s", total_lines, merged_path)
    if chat_path:
        logging.info(
            "Converted %d lines (skipped %d) -> %s", converted, skipped, chat_path
        )


def _collect_by_qid(files: Iterable[Path]) -> tuple[list[str], dict[str, list[str]]]:
    order: list[str] = []
    buckets: dict[str, list[str]] = {}
    for fp in files:
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                qid = str(obj.get("qid") or obj.get("id") or obj.get("question_id") or "")
                if not qid:
                    continue
                if qid not in buckets:
                    buckets[qid] = []
                    order.append(qid)
                buckets[qid].append(line)
    return order, buckets


def _extract_qid(obj: dict) -> Optional[str]:
    qid = obj.get("qid") or obj.get("id") or obj.get("question_id")
    if not qid:
        return None
    s = str(qid).strip()
    return s or None


def _collect_unique_qids(files: Iterable[Path]) -> list[str]:
    """
    Collect unique QIDs in first-occurrence order.

    This is intentionally streaming and memory-light compared to `_collect_by_qid`,
    which stores all lines (can OOM on very large JSONL).
    """
    order: list[str] = []
    seen: Set[str] = set()
    for fp in files:
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                qid = _extract_qid(obj)
                if not qid or qid in seen:
                    continue
                seen.add(qid)
                order.append(qid)
    return order


def _write_filtered_lines(files: Iterable[Path], *, keep_qids: Set[str], out_fp) -> int:
    """
    Stream lines from `files` and write those whose qid is in `keep_qids`.
    Returns number of lines written.
    """
    written = 0
    for fp in files:
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                qid = _extract_qid(obj)
                if not qid or qid not in keep_qids:
                    continue
                out_fp.write(line if line.endswith("\n") else (line + "\n"))
                written += 1
    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download HF Plan-SFT batches, merge them, and convert to chat format."
    )
    parser.add_argument("--repo-id", default="YF0808/CWQ", help="HF dataset repo id.")
    parser.add_argument(
        "--repo-type",
        default="dataset",
        choices=("dataset", "model", "space"),
        help="HF repo type.",
    )
    parser.add_argument(
        "--allow-pattern",
        default="CWQ_test/cwq_train_plan.shard00.jsonl",
        help="Glob passed to snapshot_download.allow_patterns.",
    )
    parser.add_argument(
        "--mix-source",
        action="append",
        default=[],
        help="Optional multi-source mode: each entry 'pattern::ratio'. Downloads that pattern, samples qids at ratio, appends to final merged/chat. Example: WebQSP_train/webqsp_train_plan.gen*.jsonl::0.05",
    )
    parser.add_argument(
        "--mix-seed",
        type=int,
        default=42,
        help="Random seed for qid sampling in --mix-source mode.",
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=Path("data/downloads/cwq_plan_batches"),
        help="Local directory for HF snapshot.",
    )
    parser.add_argument(
        "--merged-jsonl",
        type=Path,
        default=Path("tot/sft/freebase_plan_sft_compress/raw.jsonl"),
        help="Path to write the merged raw JSONL.",
    )
    parser.add_argument(
        "--chat-jsonl",
        type=Path,
        default=Path("tot/sft/freebase_plan_sft_compress/chat.jsonl"),
        help="Path to write chat-format SFT data.",
    )
    parser.add_argument(
        "--system-text",
        default="",
        help="System prompt to place in each conversation.",
    )
    parser.add_argument(
        "--skip-thoughts",
        action="store_true",
        help="Skip records whose action starts with 'Thought:' when converting to chat.",
    )
    parser.add_argument(
        "--skip-merge",
        dest="skip_merge",
        action="store_true",
        help="Assume downloaded file(s) are already merged; copy the single file to --merged-jsonl "
        "and only run chat conversion. Use --force-merge to rebuild merged output.",
    )
    parser.add_argument(
        "--force-merge",
        dest="skip_merge",
        action="store_false",
        help="Force rewriting the merged JSONL even if files already merged.",
    )
    parser.set_defaults(skip_merge=True)
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Python logging level (e.g. INFO, DEBUG).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )

    # -------- Mix mode: multiple sources with per-ratio sampling -----------
    if args.mix_source:
        rng = random.Random(args.mix_seed)
        final_raw = args.merged_jsonl.resolve()
        final_chat = args.chat_jsonl.resolve() if args.chat_jsonl else None
        final_raw.parent.mkdir(parents=True, exist_ok=True)
        if final_chat:
            final_chat.parent.mkdir(parents=True, exist_ok=True)

        with final_raw.open("w", encoding="utf-8") as fout:
            for idx, spec in enumerate(args.mix_source):
                if "::" not in spec:
                    raise ValueError(f"--mix-source entry must be 'pattern::ratio', got: {spec}")
                pattern, ratio_str = spec.split("::", 1)
                ratio = float(ratio_str)
                if ratio <= 0 or ratio > 1:
                    raise ValueError(f"ratio must be in (0,1], got {ratio}")
                sub_dir = args.download_dir / f"mix_{idx}"
                logging.info("Mix[%d] downloading pattern=%s ratio=%.3f -> %s", idx, pattern, ratio, sub_dir)
                dl_dir = download_batches(
                    args.repo_id,
                    download_dir=sub_dir,
                    repo_type=args.repo_type,
                    allow_pattern=pattern,
                )
                files = iter_jsonl_files(dl_dir)
                if not files:
                    raise FileNotFoundError(
                        f"No JSONL files found under {dl_dir}. Check pattern={pattern}"
                    )
                # Collect qids only (streaming) to avoid OOM on large JSONL.
                order = _collect_unique_qids(files)
                total_qids = len(order)
                keep_n = max(1, math.ceil(total_qids * ratio))
                keep_set = set(order if keep_n >= total_qids else rng.sample(order, keep_n))
                written = _write_filtered_lines(files, keep_qids=keep_set, out_fp=fout)
                logging.info(
                    "Mix[%d] kept %d/%d qids (%.1f%%), wrote %d lines",
                    idx,
                    len(keep_set),
                    total_qids,
                    100.0 * len(keep_set) / max(1, total_qids),
                    written,
                )

        if final_chat:
            merge_and_convert(
                [final_raw],
                merged_path=final_raw,
                chat_path=final_chat,
                system_text=args.system_text,
                write_merged=False,
                skip_thoughts=args.skip_thoughts,
            )
        logging.info("Mix mode done. raw=%s chat=%s", final_raw, final_chat)
        return

    # -------- Single-source legacy path ------------------------------------
    download_dir = download_batches(
        args.repo_id,
        download_dir=args.download_dir,
        repo_type=args.repo_type,
        allow_pattern=args.allow_pattern,
    )
    files = iter_jsonl_files(download_dir)
    if not files:
        raise FileNotFoundError(
            f"No JSONL files found under {download_dir}. Check --allow-pattern."
        )
    if args.skip_merge:
        if len(files) != 1:
            raise ValueError(
                f"--skip-merge expected a single file, found {len(files)} under {download_dir}"
            )
        src = files[0]
        merged_path = args.merged_jsonl.resolve()
        merged_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, merged_path)
        logging.info("Copied merged dataset %s -> %s", src, merged_path)
        if args.chat_jsonl:
            merge_and_convert(
                [src],
                merged_path=args.merged_jsonl,
                chat_path=args.chat_jsonl,
                system_text=args.system_text,
                skip_thoughts=args.skip_thoughts,
                write_merged=False,
            )
    else:
        merge_and_convert(
            files,
            merged_path=args.merged_jsonl,
            chat_path=args.chat_jsonl,
            system_text=args.system_text,
            skip_thoughts=args.skip_thoughts,
        )
    logging.info("All done.")


if __name__ == "__main__":
    main()
